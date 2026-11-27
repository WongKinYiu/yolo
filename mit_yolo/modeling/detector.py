"""Meta-architectures: backbone -> neck -> head, with the loss evaluator and post-processor attached."""

import torch
from torch import nn

from mit_yolo.utils.registry import Registry

from .backbone import Scaler, build_backbone
from .head import YOLO26Head
from .loss import YOLO26Loss
from .post_processor import PostProcessor

META_ARCH_REGISTRY = Registry()


@META_ARCH_REGISTRY.register("YOLO26")
class GeneralizedYOLO(nn.Module):
    """
    Training:  forward(images, targets) -> (total loss, dict of logged loss items)
    Inference: forward(images)          -> {branch: [dets per image]} for the branches of the head ("o2m" and "o2o";
               a deploy model has "o2o" only), dets are (n, 6) [x1, y1, x2, y2, score, class] in input pixels
               (+ mask coefficients for "segment", + K x (x, y, visibility) keypoints in input pixels for "pose";
               "obb": [x, y, w, h, score, class, theta] rotated boxes)
    deploy=True: the inference model only (the o2o head, no loss modules).
    """

    def __init__(self, cfg, deploy=False):
        super().__init__()
        self.backbone, self.neck = build_backbone(cfg)
        self.head = YOLO26Head(self.neck.out_channels, cfg.MODEL.NUM_CLASSES,
                               mask_coeffs=cfg.SEGMENT.NUM_MASKS if cfg.MODEL.TASK == "segment" else 0,
                               proto_channels=Scaler(cfg.MODEL.SCALE).channels(256),
                               num_keypoints=cfg.POSE.NUM_KEYPOINTS if cfg.MODEL.TASK == "pose" else 0,
                               angle=cfg.MODEL.TASK == "obb", deploy=deploy)
        self.task = cfg.MODEL.TASK
        self.branches = self.head.branches
        if not deploy:
            self.loss_evaluator = YOLO26Loss(cfg, self.head.strides)
            if self.task == "pose":
                self.loss_evaluator.flow = self.head.flow
        if self.task == "pose":
            self.fitness_key = "o2m/pose_mAP50-95"
        self.post_processor = PostProcessor(cfg.TEST.SCORE_THRESH, cfg.TEST.NMS_THRESH, cfg.TEST.DETECTIONS_PER_IMG,
                                            rotated=self.task == "obb")

    def forward_raw(self, images):
        return self.head(self.neck(self.backbone(images)))

    def forward(self, images, targets=None, branches=None):
        outputs = self.forward_raw(images)
        if self.training:
            return self.loss_evaluator(outputs, targets)
        results = {b: self.post_processor(self.head, outputs, b) for b in (branches or self.branches)}
        if "coeffs" in outputs["o2o"]:  # instance segmentation: prototypes for the mask decoding of the evaluator
            results["proto"] = outputs["o2o"]["proto"]
        return results


def build_detection_model(cfg, deploy=False):
    """MODEL.META_ARCHITECTURE selects the task model (YOLO26 detect / segment / pose / obb, YOLO26-SEM,
    YOLO26-DEPTH, YOLO26-CLS). deploy=True builds the inference model only (no o2m branch, no loss modules), whose
    state_dict is the one of a deploy weight file (tools/deploy.py)."""
    from . import classifier, depth, semantic  # noqa: F401  (registers the task meta-architectures)

    return META_ARCH_REGISTRY[cfg.MODEL.META_ARCHITECTURE](cfg, deploy=deploy)


def flip_dense(t, sizes, swap_lr=False):
    """map per-anchor outputs (B, K, A) of a horizontally flipped image back onto the anchors of the original
    (anchor grids are left-right symmetric for widths divisible by the largest stride); swap_lr exchanges the left
    and right box distances (ltrb channels 0 and 2)"""
    chunks = []
    for c, (h, w) in zip(t.split([h * w for h, w in sizes], -1), sizes):
        chunks.append(c.reshape(*c.shape[:2], h, w).flip(-1).reshape(*c.shape[:2], h * w))
    t = torch.cat(chunks, -1)
    return t[:, [2, 1, 0, 3]] if swap_lr else t


class TeacherEnsemble:
    """Several frozen teachers (and / or horizontal-flip TTA) behind one forward_raw: o2m class probabilities and
    box distances averaged per anchor. The o2o branch and the features come from the first teacher on the original
    image: each model picks its own single anchor per object, so an o2o average is worse than any member."""

    def __init__(self, teachers, flip=False):
        self.teachers = teachers
        self.flip = flip
        self.head = teachers[0].head

    def forward_raw(self, images):
        outs = [t.forward_raw(images) for t in self.teachers]
        probs = [o["o2m"]["logits"].float().sigmoid() for o in outs]
        boxes = [o["o2m"]["boxes"].float() for o in outs]
        if self.flip:
            flipped = images.flip(-1)
            for t in self.teachers:
                o = t.forward_raw(flipped)["o2m"]
                sizes = [f.shape[2:] for f in o["feats"]]
                probs.append(flip_dense(o["logits"].float().sigmoid(), sizes))
                boxes.append(flip_dense(o["boxes"].float(), sizes, swap_lr=True))
        prob = torch.stack(probs).mean(0).clamp(1e-6, 1 - 1e-6)
        return {"o2m": {"logits": torch.logit(prob), "boxes": torch.stack(boxes).mean(0),
                        "feats": outs[0]["o2m"]["feats"]},
                "o2o": outs[0]["o2o"]}


def build_teacher(cfg, device):
    """
    Frozen teacher for the distillation losses (MODEL.TEACHER.WEIGHT, a finished model of the same task, same scale
    unless MODEL.TEACHER.SCALE, MODEL.TEACHER.NUM_CLASSES classes; with MODEL.TEACHER.EXTRA_WEIGHTS an ensemble).
    Kept outside the student module tree, so it is not in the EMA, the optimizer or the checkpoints. The teacher runs
    in evaluation mode with both head branches.
    """
    if not cfg.MODEL.TEACHER.WEIGHT:
        assert not cfg.MODEL.TEACHER.EXTRA_WEIGHTS, "MODEL.TEACHER.EXTRA_WEIGHTS needs MODEL.TEACHER.WEIGHT"
        return None
    tcfg = cfg.clone()
    tcfg.defrost()
    tcfg.MODEL.NUM_CLASSES = cfg.MODEL.TEACHER.NUM_CLASSES
    if cfg.MODEL.TEACHER.SCALE:
        tcfg.MODEL.SCALE = cfg.MODEL.TEACHER.SCALE
    teachers = []
    for weight in [cfg.MODEL.TEACHER.WEIGHT] + list(cfg.MODEL.TEACHER.EXTRA_WEIGHTS):
        data = torch.load(weight, map_location="cpu", weights_only=True)
        if data.get("deploy"):
            raise ValueError(f"{weight} is a deploy weight file (o2o head only); a teacher needs the training weights "
                             "(model_final.pth / model_best.pth of its run), which include the o2m branch")
        teacher = build_detection_model(tcfg)
        teacher.load_state_dict(data["model"])
        teachers.append(teacher.to(device).to(memory_format=torch.channels_last).eval().requires_grad_(False))
    flip = cfg.MODEL.TEACHER.FLIP_TTA
    return teachers[0] if len(teachers) == 1 and not flip else TeacherEnsemble(teachers, flip)
