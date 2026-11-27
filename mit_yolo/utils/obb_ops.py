"""
Oriented box operations. An oriented box is xywhr: center, width, height and rotation theta in radians; labels are
canonical "le135": w >= h, theta in [-pi/4, 3pi/4).

ProbIoU (Llerena et al. 2021, arXiv:2106.06072): each box is a 2-D Gaussian with covariance R diag(w^2 / 12, h^2 /
12) R^T; the similarity is 1 - Hellinger distance (from the Bhattacharyya distance) of the two Gaussians. floor > 0
is added to both variances (bounded gradients for sub-stride boxes, used by the box loss).
"""

import math

import cv2
import numpy as np
import torch


def _covariance(boxes, floor=0.0):
    """(..., 5) xywhr -> covariance entries a, b, c of [[a, c], [c, b]], each (..., 1)"""
    a, b = boxes[..., 2:3].pow(2) / 12 + floor, boxes[..., 3:4].pow(2) / 12 + floor
    cos, sin = boxes[..., 4:5].cos(), boxes[..., 4:5].sin()
    return a * cos.pow(2) + b * sin.pow(2), a * sin.pow(2) + b * cos.pow(2), (a - b) * cos * sin


def _probiou(x1, y1, a1, b1, c1, x2, y2, a2, b2, c2, eps):
    den = (a1 + a2) * (b1 + b2) - (c1 + c2).pow(2)
    t1 = ((a1 + a2) * (y1 - y2).pow(2) + (b1 + b2) * (x1 - x2).pow(2)) / (den + eps) * 0.25
    t2 = ((c1 + c2) * (x2 - x1) * (y1 - y2)) / (den + eps) * 0.5
    t3 = (den / (4 * ((a1 * b1 - c1.pow(2)).clamp_(0) * (a2 * b2 - c2.pow(2)).clamp_(0)).sqrt() + eps) + eps).log() * 0.5
    bhattacharyya = (t1 + t2 + t3).clamp(eps, 100.0)
    hellinger = (1.0 - (-bhattacharyya).exp() + eps).sqrt()
    return 1 - hellinger


def probiou(obb1, obb2, eps=1e-7, floor=0.0):
    """element-wise ProbIoU of (N, 5) and (N, 5) boxes -> (N, 1)"""
    return _probiou(obb1[..., 0:1], obb1[..., 1:2], *_covariance(obb1, floor),
                    obb2[..., 0:1], obb2[..., 1:2], *_covariance(obb2, floor), eps)


def batch_probiou(obb1, obb2, eps=1e-7):
    """pairwise ProbIoU of (N, 5) and (M, 5) boxes -> (N, M)"""
    a2, b2, c2 = (v.squeeze(-1)[None] for v in _covariance(obb2))
    return _probiou(obb1[:, 0:1], obb1[:, 1:2], *_covariance(obb1), obb2[None, :, 0], obb2[None, :, 1], a2, b2, c2, eps)


def dist2rbox(dist, angle, anchor_points):
    """(..., 4) l, t, r, b distances in the box frame + (..., 1) angle -> (..., 4) rotated x, y, w, h"""
    lt, rb = dist.split(2, -1)
    cos, sin = angle.cos(), angle.sin()
    du, dv = ((rb - lt) / 2).split(1, -1)  # center offset from the anchor, box frame
    offset = torch.cat((du * cos - dv * sin, du * sin + dv * cos), -1)  # rotated into the image frame
    return torch.cat((offset + anchor_points, lt + rb), -1)


def rbox2dist(xywh, anchor_points, angle):
    """inverse of dist2rbox: (..., 4) x, y, w, h + (..., 1) angle -> (..., 4) l, t, r, b in the box frame"""
    off_x, off_y = (xywh[..., :2] - anchor_points).split(1, -1)
    cos, sin = angle.cos(), angle.sin()
    xf, yf = off_x * cos + off_y * sin, -off_x * sin + off_y * cos
    w, h = xywh[..., 2:3], xywh[..., 3:4]
    return torch.cat((w / 2 - xf, h / 2 - yf, w / 2 + xf, h / 2 + yf), -1)


def xywhr2corners(x):
    """(..., 5) -> (..., 4, 2) corners; works on numpy arrays and tensors"""
    lib = torch if isinstance(x, torch.Tensor) else np
    cat = torch.cat if lib is torch else np.concatenate
    w, h, angle = x[..., 2:3], x[..., 3:4], x[..., 4:5]
    cos, sin = lib.cos(angle), lib.sin(angle)
    v1, v2 = cat((w / 2 * cos, w / 2 * sin), -1), cat((-h / 2 * sin, h / 2 * cos), -1)
    ctr = x[..., :2]
    return lib.stack((ctr + v1 + v2, ctr + v1 - v2, ctr - v1 - v2, ctr - v1 + v2), -2)


_LE135 = (-np.pi / 4, 3 * np.pi / 4)


def _wrap_le135(theta):
    """shift theta by multiples of pi (one at a time, as the rectangle is symmetric) into [-pi/4, 3pi/4)"""
    lo, hi = _LE135
    while theta >= hi:
        theta -= np.pi
    while theta < lo:
        theta += np.pi
    return theta


def polygons_to_xywhr(polygons):
    """(n, P, 2) polygons -> (n, 5) canonical xywhr of their minimum-area rectangles (w >= h, theta in
    [-pi/4, 3pi/4))"""
    out = np.zeros((len(polygons), 5), np.float32)
    for i, p in enumerate(polygons):
        (cx, cy), (w, h), deg = cv2.minAreaRect(p.reshape(-1, 2))
        theta = deg / 180 * np.pi
        if h > w:  # long side first: the same rectangle seen a quarter turn later
            w, h, theta = h, w, theta + np.pi / 2
        out[i] = (cx, cy, w, h, _wrap_le135(theta))
    return out


def rotated_fast_nms(boxes, scores, iou_thresh):
    """Fast-NMS with ProbIoU (a box is dropped when any higher-scored box, kept or not, overlaps it more than
    iou_thresh) -> kept indices sorted by score"""
    if len(boxes) == 0:
        return boxes.new_zeros(0, dtype=torch.long)
    order = scores.argsort(descending=True)
    ious = batch_probiou(boxes[order], boxes[order]).triu_(diagonal=1)
    return order[((ious > iou_thresh).sum(0) <= 0).nonzero().squeeze(-1)]


def angle_loss(pred_theta, target_theta, target_wh, lam=3.0):
    """sin^2(2 delta), delta the angle difference wrapped to [-pi/2, pi/2), weighted by exp(-log(w / h)^2 / lam^2)
    (1 for squares, where ProbIoU cannot see the angle; ~0 for elongated boxes)"""
    log_ar = torch.log((target_wh[..., 0] + 1e-9) / (target_wh[..., 1] + 1e-9))
    delta = pred_theta - target_theta
    delta = delta - torch.round(delta / math.pi) * math.pi
    return torch.exp(-log_ar.pow(2) / lam ** 2) * torch.sin(2 * delta).pow(2)
