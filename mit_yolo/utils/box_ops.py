import math

import torch


def xywh2xyxy(x):
    """center / size -> corners (any float dtype, same shape)"""
    half = x[..., 2:] / 2
    ctr = x[..., :2]
    return torch.cat((ctr - half, ctr + half), -1)


def make_anchors(feats, strides, offset=0.5):
    """Anchor centers (grid units) and per-anchor stride for a list of feature maps."""
    points, stride_tensor = [], []
    dtype, device = feats[0].dtype, feats[0].device
    for f, s in zip(feats, strides):
        h, w = f.shape[2:]
        sy, sx = torch.meshgrid(torch.arange(h, device=device, dtype=dtype) + offset,
                                torch.arange(w, device=device, dtype=dtype) + offset, indexing="ij")
        points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), float(s), dtype=dtype, device=device))
    return torch.cat(points), torch.cat(stride_tensor)


def distance2bbox(distance, anchor_points, dim=-1):
    """(left, top, right, bottom) distances -> xyxy boxes."""
    lt, rb = distance.chunk(2, dim)
    return torch.cat((anchor_points - lt, anchor_points + rb), dim)


def bbox2distance(anchor_points, bbox):
    x1y1, x2y2 = bbox.chunk(2, -1)
    return torch.cat((anchor_points - x1y1, x2y2 - anchor_points), -1)


# The CIoU family below is part of the training loss. Every helper creates its autograd nodes in one fixed order
# (corners, sizes, intersection, then the terms) so the gradients reaching a coordinate used by several terms are
# accumulated in the same order on every run.
def _size(corners, eps):
    """width and height (eps on the height: aspect ratio w / h) from (x1, y1, x2, y2), each (..., 1)"""
    x1, y1, x2, y2 = corners
    return x2 - x1, y2 - y1 + eps


def _overlap_1d(lo1, hi1, lo2, hi2):
    return (hi1.minimum(hi2) - lo1.maximum(lo2)).clamp_(0)


def _hull_1d(lo1, hi1, lo2, hi2):
    return hi1.maximum(hi2) - lo1.minimum(lo2)


def _center_gap2(p, q):
    """squared distance of the box centers, from the corner sums (x1 + x2 = 2 cx)"""
    (px1, py1, px2, py2), (qx1, qy1, qx2, qy2) = p, q
    return ((qx1 + qx2 - px1 - px2).pow(2) + (qy1 + qy2 - py1 - py2).pow(2)) / 4


def _aspect_gap(w1, h1, w2, h2):
    """CIoU v = 4 / pi^2 (atan(w2 / h2) - atan(w1 / h1))^2"""
    return 4 / math.pi**2 * ((w2 / h2).atan() - (w1 / h1).atan()).pow(2)


def _pair(box1, box2, eps):
    p, q = box1.chunk(4, -1), box2.chunk(4, -1)
    (w1, h1), (w2, h2) = _size(p, eps), _size(q, eps)
    inter = _overlap_1d(p[0], p[2], q[0], q[2]) * _overlap_1d(p[1], p[3], q[1], q[3])
    return p, q, w1, h1, w2, h2, inter


def _tradeoff(iou, v, eps):
    with torch.no_grad():  # the CIoU weight of v is a constant for the gradient
        return v / (1 - iou + v + eps)


def complete_box_iou(box1, box2, eps=1e-7):
    """CIoU of xyxy boxes (broadcasting), shape (..., 1)."""
    p, q, w1, h1, w2, h2, inter = _pair(box1, box2, eps)
    iou = inter / (w1 * h1 + w2 * h2 - inter + eps)
    hull_w, hull_h = _hull_1d(p[0], p[2], q[0], q[2]), _hull_1d(p[1], p[3], q[1], q[3])
    diag2 = hull_w.pow(2) + hull_h.pow(2) + eps
    rho2 = _center_gap2(p, q)
    v = _aspect_gap(w1, h1, w2, h2)
    return iou - (rho2 / diag2 + v * _tradeoff(iou, v, eps))


def iou_terms(box1, box2, eps=1e-7):
    """IoU, normalized center distance rho^2 / c^2, CIoU aspect term v, its trade-off weight (detached) and the
    enclosing box size (w, h) of xyxy boxes (broadcasting), each (..., 1)."""
    p, q, w1, h1, w2, h2, inter = _pair(box1, box2, eps)
    iou = inter / (w1 * h1 + w2 * h2 - inter + eps)
    hull_w, hull_h = _hull_1d(p[0], p[2], q[0], q[2]), _hull_1d(p[1], p[3], q[1], q[3])
    rho2 = _center_gap2(p, q)
    dist = rho2 / (hull_w.pow(2) + hull_h.pow(2) + eps)
    v = _aspect_gap(w1, h1, w2, h2)
    return iou, dist, v, _tradeoff(iou, v, eps), hull_w, hull_h


def box_iou(box1, box2, eps=1e-7):
    """Pairwise IoU, (N, 4) x (M, 4) xyxy -> (N, M)."""
    a, b = box1.float()[:, None], box2.float()[None]  # (N, 1, 4), (1, M, 4)
    inter = (torch.min(a[..., 2:], b[..., 2:]) - torch.max(a[..., :2], b[..., :2])).clamp_(0).prod(2)
    area_a, area_b = (a[..., 2:] - a[..., :2]).prod(2), (b[..., 2:] - b[..., :2]).prod(2)
    return inter / (area_a + area_b - inter + eps)
