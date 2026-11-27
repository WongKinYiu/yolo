"""
Deploy helpers: strip a trained model to its inference layers, load either kind of weight file, and wrap a model
into a graph with plain tensor outputs for ONNX export.

Deploy weights keep only what the deploy model (build_detection_model(cfg, deploy=True)) has: the o2o (NMS-free) head
for detect / segment / pose / obb; no o2m branch, no pose flow or keypoint-sigma heads, no semantic-mask branch of the
prototype net, no auxiliary semantic classifier, no teacher (teachers are never part of the student's weights).
"""

import torch
from torch import nn

from mit_yolo.modeling.detector import build_detection_model


def deploy_state_dict(cfg, state_dict):
    """the subset of a full training state_dict used by the deploy model (all of its tensors must be present)"""
    keys = build_detection_model(cfg, deploy=True).state_dict().keys()
    missing = [k for k in keys if k not in state_dict]
    assert not missing, f"weight file lacks deploy tensors: {missing[:5]}"
    return {k: state_dict[k] for k in keys}


def load_model(cfg, path, device="cpu"):
    """build the model matching a weight file: deploy files (data['deploy']) give the o2o-only model, training
    weights (model_best.pth, ...) the full model with both head branches"""
    data = torch.load(path, map_location="cpu", weights_only=True)
    deploy = bool(data.get("deploy", False))
    model = build_detection_model(cfg, deploy=deploy)
    model.load_state_dict(data["model"])
    return model.to(device).eval(), data


class ExportModel(nn.Module):
    """
    images (B, 3, H, W) RGB in [0, 1] -> plain tensors (no NMS needed: the o2o head is NMS-free).
        detect:   dets (B, K, 6)         [x1, y1, x2, y2, score, class] in input pixels, sorted by score
        segment:  dets (B, K, 6 + M), proto (B, M, H/4, W/4); mask = sigmoid(coeffs @ proto) cropped to the box
        pose:     dets (B, K, 6 + 3N)    + N keypoints (x, y in input pixels, visibility probability)
        obb:      dets (B, K, 7)         [x, y, w, h, score, class, theta] rotated boxes
        semantic: logits (B, C, H/8, W/8)
        depth:    depth (B, 1, H/4, W/4) (metres)
        classify: probs (B, C)
    K = TEST.DETECTIONS_PER_IMG; rows below the score threshold are left to the caller.
    raw=True (detection-style tasks, used by the export check): the per-anchor tensors before the top-k selection,
    boxes (B, A, 4), scores (B, A, C) and the extra columns (B, A, E) if any.
    """

    def __init__(self, model, raw=False):
        super().__init__()
        self.model = model
        self.task = model.task
        self.raw = raw
        if self.task in ("detect", "segment", "pose", "obb"):
            self.output_names = ["dets", "proto"] if self.task == "segment" else ["dets"]
            if raw:
                self.output_names = ["boxes", "scores"] + (["extra"] if self.task != "detect" else [])
        else:
            self.output_names = {"semantic": ["logits"], "depth": ["depth"], "classify": ["probs"]}[self.task]

    def forward(self, images):
        m = self.model
        if self.task == "classify":
            return m(images).softmax(-1)
        if self.task in ("semantic", "depth"):
            return m(images)
        out = m.forward_raw(images)["o2o"]
        boxes, scores = m.head.decode(out)
        extra = m.head.extra(out)
        if self.raw:
            return (boxes, scores) if extra is None else (boxes, scores, extra)
        dets = m.post_processor.topk(boxes, scores, extra)
        if self.task == "obb":  # topk appends the angle after [x, y, w, h, score, class]
            return dets
        return (dets, out["proto"]) if self.task == "segment" else dets
