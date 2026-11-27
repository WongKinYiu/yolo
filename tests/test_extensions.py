"""
Unit tests (CPU, no data needed). Plain python, no pytest required:

    python tests/test_extensions.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from mit_yolo.config import cfg as base_cfg
from mit_yolo.modeling.detector import build_detection_model


def make_cfg(*opts):
    c = base_cfg.clone()
    c.defrost()
    c.merge_from_list(list(opts))
    c.freeze()
    return c


def test_dense_kd():
    from mit_yolo.modeling.detector import TeacherEnsemble
    from mit_yolo.modeling.loss import YOLO26Loss

    torch.manual_seed(0)
    cfg = make_cfg("MODEL.HEAD.DENSE_KD", 1.0, "MODEL.HEAD.DENSE_KD_BOX", 1.0)
    loss = YOLO26Loss(cfg, torch.tensor([8.0, 16.0, 32.0]))
    s = {"logits": torch.randn(2, 80, 30, requires_grad=True), "boxes": torch.rand(2, 4, 30, requires_grad=True)}
    same = {"logits": s["logits"].detach().clone(), "boxes": s["boxes"].detach().clone()}
    assert loss.dense_kd_loss(s, same).abs().item() < 1e-6  # student == teacher: nothing to learn
    t = {"logits": same["logits"] + 3 * torch.randn_like(same["logits"]), "boxes": same["boxes"] + 0.5}
    l = loss.dense_kd_loss(s, t)
    l.backward()
    assert l.item() > 0 and s["logits"].grad.abs().sum() > 0 and s["boxes"].grad.abs().sum() > 0

    # ensemble: o2m averaged in probability space, o2o and features from the first teacher
    class Fixed:
        head = None

        def __init__(self, logit, box):
            self.out = {b: {"logits": torch.full((1, 80, 5), logit), "boxes": torch.full((1, 4, 5), box),
                            "feats": [torch.full((1, 2, 1, 1), box)]} for b in ("o2m", "o2o")}

        def forward_raw(self, images):
            return self.out

    ens = TeacherEnsemble([Fixed(0.0, 1.0), Fixed(100.0, 3.0)]).forward_raw(None)
    assert torch.allclose(ens["o2m"]["logits"].sigmoid(), torch.full((1, 80, 5), 0.75), atol=1e-4)
    assert torch.allclose(ens["o2m"]["boxes"], torch.full((1, 4, 5), 2.0))
    assert torch.equal(ens["o2o"]["logits"], torch.zeros(1, 80, 5)) and (ens["o2m"]["feats"][0] == 1.0).all()


def test_flip_dense():
    from mit_yolo.modeling.detector import flip_dense
    from mit_yolo.utils.box_ops import distance2bbox, make_anchors

    sizes = [(4, 6), (2, 3)]
    t = torch.randn(2, 4, sum(h * w for h, w in sizes))
    assert torch.equal(flip_dense(flip_dense(t, sizes, True), sizes, True), t)  # involution
    # a box predicted on the flipped image maps to the mirrored box on the original anchors
    feats = [torch.zeros(1, 1, h, w) for h, w in sizes]
    anchors, _ = make_anchors(feats, [8, 16])
    dist = torch.rand(1, 4, anchors.shape[0])
    boxes_f = distance2bbox(dist.transpose(1, 2), anchors)[0]  # boxes in the flipped image (level units)
    back = distance2bbox(flip_dense(dist, sizes, True).transpose(1, 2), anchors)[0]
    width = torch.tensor([6.0] * 24 + [3.0] * 6)  # grid width of each anchor's level
    mirrored = flip_dense(torch.stack([width - boxes_f[:, 2], boxes_f[:, 1], width - boxes_f[:, 0], boxes_f[:, 3]])[None],
                          sizes)[0].T
    assert torch.allclose(back, mirrored, atol=1e-5)


def test_sam_direction():
    from mit_yolo.engine.trainer import sam_direction
    from mit_yolo.solver.musgd import MuSGD, orthogonalize

    torch.manual_seed(0)
    w, b = torch.nn.Parameter(torch.randn(16, 8, 3, 3)), torch.nn.Parameter(torch.randn(16))
    w.grad, b.grad = torch.randn_like(w) * 4, torch.randn_like(b) * 4
    groups = [dict(params=[w], lr=0.1, use_muon=True), dict(params=[b], lr=0.3, use_muon=False)]
    opt = MuSGD(groups, muon_weight=0.5, sgd_weight=0.25)
    dw, db = sam_direction(opt, [w, b], inv_scale=0.25)  # gradients carried an AMP scale of 4
    g = w.grad / 4
    polar = orthogonalize(g.reshape(16, -1)[None])[0].float().reshape(g.shape)
    assert torch.allclose(dw, 0.1 * (0.5 * polar + 0.25 * g), atol=1e-6)
    assert torch.allclose(db, 0.3 * b.grad / 4)  # non-Muon group: the plain (lr-scaled) gradient
    # the polar factor has unit singular values: the ascent probes every input-output mode alike
    sv = torch.linalg.svdvals(polar.reshape(16, -1))
    assert sv.min() > 0.5 and sv.max() < 1.5


def test_iou_losses():
    from mit_yolo.utils.box_ops import complete_box_iou, iou_terms

    torch.manual_seed(0)
    xy = torch.rand(50, 2) * 50
    a = torch.cat((xy, xy + 5 + torch.rand(50, 2) * 30), 1)
    b = a + torch.randn(50, 4) * 3
    iou, dist, v, alpha, _, _ = iou_terms(a, b)
    assert torch.allclose(iou - (dist + v * alpha), complete_box_iou(a, b), atol=1e-6)
    assert torch.allclose(complete_box_iou(a, a), torch.ones(50, 1), atol=1e-6)


def test_sam_second_pass():
    """weights are restored and the gradient is the one at w + rho * g / ||g||"""
    from mit_yolo.engine.trainer import sam_second_pass

    class Quad(torch.nn.Module):  # loss = sum(w^3) / 3, gradient w^2
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([1.0, 2.0]))

        def forward(self, images, batch):
            return (self.w ** 3).sum() / 3, {}

    m = Quad()
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    loss, _ = m(None, None)
    loss.backward()
    g = m.w.grad.clone()
    sam_second_pass(m, None, None, scaler, 0.5, amp=False)
    assert torch.equal(m.w.detach(), torch.tensor([1.0, 2.0]))
    w_adv = torch.tensor([1.0, 2.0]) + 0.5 * g / g.norm()
    assert torch.allclose(m.w.grad, w_adv ** 2)


def test_default_model_unchanged_layout():
    model = build_detection_model(make_cfg())
    assert len(model.state_dict()) == 708  # the tensors of the official yolo26s model


def test_deploy_models():
    """deploy=True: the o2o head only (no o2m branch, no loss modules), with the same o2o outputs as the full model"""
    for task, arch, size in (("detect", "YOLO26", 64), ("segment", "YOLO26", 64), ("pose", "YOLO26", 64),
                             ("obb", "YOLO26", 64), ("semantic", "YOLO26-SEM", 64)):
        cfg = make_cfg("MODEL.TASK", task, "MODEL.META_ARCHITECTURE", arch, "MODEL.SCALE", "n",
                       "MODEL.NUM_CLASSES", 1 if task == "pose" else 80)
        torch.manual_seed(0)
        full, dep = build_detection_model(cfg).eval(), build_detection_model(cfg, deploy=True).eval()
        sd = dep.state_dict()
        assert set(sd) < set(full.state_dict()) and not hasattr(dep, "loss_evaluator")
        assert not any(k.startswith(("head.o2m_", "head.flow.", "head.o2o_kpt_sigma.", "head.proto.semseg.",
                                     "head.aux_head.")) for k in sd), task
        dep.load_state_dict({k: v for k, v in full.state_dict().items() if k in sd})
        x = torch.rand(1, 3, size, size)
        with torch.no_grad():
            a, b = full(x), dep(x)
        if task == "semantic":
            assert torch.equal(a, b)
            continue
        assert set(b) <= {"o2o", "proto"} and all(torch.equal(u, v) for u, v in zip(a["o2o"], b["o2o"])), task


def test_muadamw():
    from mit_yolo.solver.build import make_lr_scheduler, make_optimizer

    torch.manual_seed(0)
    cfg = make_cfg("SOLVER.OPTIMIZER", "MuAdamW")
    model = build_detection_model(cfg)
    opt = make_optimizer(cfg, model)
    assert opt.adam
    sched = make_lr_scheduler(cfg, opt, 10)
    sched.step(0, 0)
    assert all(g["lr"] == 0.0 for g in opt.param_groups)  # bias warmup starts at 0 for Adam
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    for g in opt.param_groups:
        g["lr"] = 1e-3
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    deltas = [(p.detach() - before[n]).abs().max() for n, p in model.named_parameters()]
    assert all(torch.isfinite(d) and d > 0 for d in deltas)
    bias = model.head.o2m_box[0][-1].bias
    # AdamW first step moves every bias element by ~lr * ratio (|m / sqrt(v)| = 1 after bias correction)
    assert torch.allclose((bias.detach() - before["head.o2m_box.0.2.bias"]).abs(), torch.full_like(bias, 1e-3 * 0.313), rtol=1e-3)


def test_semantic_and_depth_losses_match_ultralytics():
    """SemanticLoss / DepthLoss on fixed random inputs equal ultralytics SemanticSegmentationLoss / DepthLoss26
    (values computed with ultralytics 8.4.182 on the same inputs)"""
    from mit_yolo.config import cfg
    from mit_yolo.modeling.depth import DepthLoss
    from mit_yolo.modeling.semantic import SemanticLoss

    torch.manual_seed(0)
    b, c, h, w = 2, 150, 64, 64
    main, aux = torch.randn(b, c, h // 8, w // 8), torch.randn(b, c, h // 16, w // 16)
    mask = torch.randint(0, c, (b, h, w))
    mask[:, :5] = 255
    loss, items = SemanticLoss(cfg)({"logits": main, "aux_logits": aux}, {"dense": mask})
    assert abs(float(loss) - 16.700244903564453) < 1e-4, float(loss)
    assert abs(float(items["loss_dice"]) - 0.9835091233253479) < 1e-5
    pred = torch.rand(b, 1, 16, 16) * 5 + 0.1
    gt = torch.rand(b, 64, 64) * 8
    gt[:, :, :10] = 0
    loss, items = DepthLoss(cfg)({"depth": pred}, {"dense": gt})
    assert abs(float(loss) - 6.118391036987305) < 1e-4, float(loss)
    assert abs(float(items["loss_grad"]) - 1.9847606420516968) < 1e-5


def test_dense_targets_follow_geometric_transforms():
    """a dense map equal to the image's first channel stays aligned through flips, letterbox and an integer-shift
    affine (nearest for the map, padding = dense_fill)"""
    import numpy as np

    from mit_yolo.data.transforms import transforms as T

    rng = np.random.default_rng(0)
    img = rng.integers(0, 200, (48, 64, 3), dtype=np.uint8)
    base = {"img": img, "cls": np.zeros((0, 1), np.float32), "boxes": np.zeros((0, 4), np.float32),
            "segs": np.zeros((0, 1000, 2), np.float32), "dense": img[..., 0].copy(), "dense_fill": 255,
            "ori_shape": (48, 64), "ratio_pad": None}
    r = T.RandomFlip(1.0)(dict(base, img=img.copy(), dense=img[..., 0].copy()))
    assert (r["dense"] == r["img"][..., 0]).all()
    r = T.LetterBox()(dict(base, img=img.copy(), dense=img[..., 0].copy(), rect_shape=(64, 64)))
    assert r["img"].shape[:2] == r["dense"].shape == (64, 64)
    assert (r["dense"][8:56] == r["img"][8:56, :, 0]).all() and (r["dense"][:8] == 255).all()
    p = T.RandomPerspective(0, 0, 0, 0, 0, 64)  # scale 1, centered: a pure integer shift
    r = p(dict(base, img=img.copy(), dense=img[..., 0].copy()))
    inside = r["dense"] != 255
    assert inside.sum() == 48 * 64 and (r["dense"][inside] == r["img"][..., 0][inside]).all()


def test_overlap_masks_match_ultralytics():
    """ToNetworkInput overlap masks (segment task) equal ultralytics polygons2masks_overlap: instances sorted by
    area (largest first, cls reordered), smaller objects drawn over larger ones; at mask ratio 1 and 4 (reference
    counts computed with ultralytics 8.4.182 on the same polygons)"""
    import numpy as np

    from mit_yolo.data.datasets.coco import resample_polygons
    from mit_yolo.data.transforms.transforms import ToNetworkInput

    polys = [np.array([[25, 15.7], [33, 16], [31.9, 25], [24, 24]], np.float32),
             np.array([[20, 10], [40, 12], [30, 30]], np.float32),
             np.array([[4, 4], [60, 6], [58, 44], [6, 40]], np.float32)]  # smallest first
    segs = np.stack(resample_polygons(polys))
    boxes = np.concatenate([segs.min(1), segs.max(1)], 1)
    for ratio, shape, counts in ((1, (48, 64), [981, 1857, 142, 92]), (4, (12, 16), [56, 121, 11, 4])):
        r = {"img": np.zeros((48, 64, 3), np.uint8), "cls": np.array([[5], [6], [7]], np.float32),
             "boxes": boxes.copy(), "segs": segs.copy()}
        r = ToNetworkInput(overlap_mask_ratio=ratio)(r)
        m = r["overlap_masks"]
        assert m.shape == shape and np.bincount(m.ravel()).tolist() == counts, np.bincount(m.ravel())
        assert r["cls"].ravel().tolist() == [7, 6, 5]
        assert (r["sem_masks"][m == 3] == 5).all() and (r["sem_masks"][m == 1] == 7).all()


def test_keypoints_follow_transforms():
    """pose records: keypoints move with flips (left / right swapped by flip_idx), letterbox and an integer-shift
    affine; keypoints leaving the image become invisible and are clipped (ultralytics Instances.clip)"""
    import numpy as np

    from mit_yolo.data.transforms import transforms as T

    def record():
        kpts = np.array([[[10, 20, 2], [30, 22, 1], [50, 40, 2]]], np.float32)  # one person, 3 keypoints
        return {"img": np.zeros((48, 64, 3), np.uint8), "cls": np.zeros((1, 1), np.float32),
                "boxes": np.array([[8, 18, 52, 42]], np.float32), "segs": np.zeros((0, 1000, 2), np.float32),
                "kpts": kpts, "ori_shape": (48, 64), "ratio_pad": None}

    r = T.RandomFlip(1.0, flip_idx=(0, 2, 1))(record())
    assert r["kpts"][0].tolist() == [[54, 20, 2], [14, 40, 2], [34, 22, 1]]
    r = T.LetterBox()(dict(record(), rect_shape=(64, 64)))
    assert r["kpts"][0, :, :2].tolist() == [[10, 28], [30, 30], [50, 48]]
    p = T.RandomPerspective(0, 0, 0, 0, 0, 64)  # scale 1, centered: a pure integer shift (0, 8)
    r = p(record())
    assert r["kpts"][0, :, :2].tolist() == [[10, 28], [30, 30], [50, 48]] and r["kpts"][0, :, 2].tolist() == [2, 1, 2]
    r = record()
    r["kpts"][0, 2, 0] = 70  # outside the 64 px wide image
    T.clip_instances(r, 64, 48)
    assert r["kpts"][0, 2].tolist() == [64, 40, 0] and r["kpts"][0, 0, 2] == 2
    r = T.ToNetworkInput()(record())
    assert np.allclose(r["keypoints"][0, 0], [10 / 64, 20 / 48, 2])


def test_obb_ops_and_orientation_preserving_clip():
    """oriented boxes: canonical minimum-area rectangles (w >= h, theta in [-pi/4, 3pi/4)), ProbIoU of a box with
    itself ~1 and decreasing with rotation, dist2rbox / rbox2dist inverse, and a rotated box crossing the image border
    clipped to the visible part along its own orientation (ultralytics preserve_obb)"""
    import math

    import numpy as np

    from mit_yolo.data.datasets.coco import resample_polygons
    from mit_yolo.data.transforms.transforms import clip_instances
    from mit_yolo.utils.obb_ops import batch_probiou, dist2rbox, polygons_to_xywhr, rbox2dist, xywhr2corners

    box = np.array([[50, 40, 40, 10, math.pi / 6]], np.float32)
    rb = polygons_to_xywhr(xywhr2corners(box))
    assert np.allclose(rb, box, atol=1e-3), rb
    tall = polygons_to_xywhr(xywhr2corners(np.array([[50, 40, 10, 40, 0.0]], np.float32)))  # w < h -> swapped
    assert np.allclose(tall, [[50, 40, 40, 10, math.pi / 2]], atol=1e-3), tall
    t = torch.tensor([[50, 40, 40, 10, 0.5], [50, 40, 40, 10, 0.9]])
    iou = batch_probiou(t, t)
    assert iou[0, 0] > 0.999 and iou[0, 1] < 0.9
    anchors, angle = torch.tensor([[48.0, 41.0]]), torch.tensor([[0.5]])
    assert torch.allclose(dist2rbox(rbox2dist(t[:1, :4], anchors, angle), angle, anchors), t[:1, :4], atol=1e-4)
    poly = xywhr2corners(np.array([[90, 40, 40, 10, math.pi / 6]], np.float32))  # crosses x = 100
    r = {"obb": True, "cls": np.zeros((1, 1), np.float32), "boxes": np.zeros((1, 4), np.float32),
         "segs": np.stack(resample_polygons([poly[0]], 100))}
    clip_instances(r, 100, 80)
    out = polygons_to_xywhr(r["segs"])[0]
    # same angle, shorter (the visible part's extent along the box axis); the axis-aligned box is the visible bounds
    assert abs(out[4] - math.pi / 6) < 1e-3 and 30 < out[2] < 40 and abs(r["boxes"][0, 2] - 100) < 1e-3


def test_task_distillation_terms():
    """depth / classify distillation: zero when the teacher equals the student, positive otherwise"""
    from mit_yolo.config import cfg as base
    from mit_yolo.modeling.classifier import ClassifyLoss
    from mit_yolo.modeling.depth import DepthLoss

    cfg = base.clone()
    cfg.merge_from_list(["DEPTH.KD_WEIGHT", 1.0, "CLASSIFY.KD_WEIGHT", 1.0])
    torch.manual_seed(0)
    depth, gt = torch.rand(2, 1, 16, 16) + 0.5, {"dense": torch.rand(2, 64, 64) * 5 + 0.1}
    plain = DepthLoss(cfg)({"depth": depth}, gt)[0]
    assert torch.allclose(DepthLoss(cfg)({"depth": depth}, dict(gt, teacher={"depth": depth}))[0], plain)
    assert DepthLoss(cfg)({"depth": depth}, dict(gt, teacher={"depth": depth * 2}))[1]["loss_kd"] > 0
    cls_logits, labels = torch.randn(4, 10), {"cls": torch.randint(0, 10, (4,))}
    plain = ClassifyLoss(cfg)(cls_logits, labels)[0]
    assert torch.allclose(ClassifyLoss(cfg)(cls_logits, dict(labels, teacher=cls_logits))[0], plain, atol=1e-6)
    assert ClassifyLoss(cfg)(cls_logits, dict(labels, teacher=torch.randn(4, 10)))[1]["loss_kd"] > 0


def test_teacher_scale():
    """MODEL.TEACHER.SCALE: an s teacher for an n student, with dense outputs on the same anchors"""
    from mit_yolo.modeling.detector import build_teacher

    student = build_detection_model(make_cfg("MODEL.SCALE", "n", "MODEL.NUM_CLASSES", 80))
    big = build_detection_model(make_cfg("MODEL.SCALE", "s", "MODEL.NUM_CLASSES", 80))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s.pth")
        torch.save({"model": big.state_dict()}, path)
        c = make_cfg("MODEL.SCALE", "n", "MODEL.NUM_CLASSES", 80, "MODEL.DEVICE", "cpu", "MODEL.TEACHER.WEIGHT", path,
                     "MODEL.TEACHER.NUM_CLASSES", 80, "MODEL.TEACHER.SCALE", "s")
        teacher = build_teacher(c, "cpu")
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(teacher) == count(big) > count(student)
    images = torch.zeros(1, 3, 64, 64)
    student.eval()
    with torch.no_grad():
        t, s = teacher.forward_raw(images)["o2m"], student.forward_raw(images)["o2m"]
    assert t["logits"].shape == s["logits"].shape and t["boxes"].shape == s["boxes"].shape


def test_safe_pickle():
    """The restricted loaders accept cache / checkpoint content and refuse a pickle that names an arbitrary callable."""
    import io
    import pickle

    import numpy as np

    from mit_yolo.utils.safe_pickle import load_cache, ultralytics_pickle_module

    cache = {"files": ["a.jpg"], "annotations": [{"boxes": np.zeros((2, 4), np.float32), "ids": (1, 2)}]}
    out = load_cache(io.BytesIO(pickle.dumps(cache)))
    assert out["files"] == cache["files"] and np.array_equal(out["annotations"][0]["boxes"], cache["annotations"][0]["boxes"])

    class Payload:
        def __reduce__(self):
            return (os.system, ("true",))

    try:
        load_cache(io.BytesIO(pickle.dumps({"files": Payload()})))
        raise AssertionError("cache payload was not refused")
    except pickle.UnpicklingError:
        pass
    buf = io.BytesIO()
    torch.save({"model": torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1)), "x": Payload()}, buf)
    buf.seek(0)
    try:
        torch.load(buf, map_location="cpu", weights_only=False, pickle_module=ultralytics_pickle_module)
        raise AssertionError("checkpoint payload was not refused")
    except pickle.UnpicklingError:
        pass
    buf = io.BytesIO()
    torch.save({"model": torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1))}, buf)
    buf.seek(0)
    model = torch.load(buf, map_location="cpu", weights_only=False, pickle_module=ultralytics_pickle_module)["model"]
    assert list(model.state_dict()) == ["0.weight", "0.bias"]

if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} tests passed")
