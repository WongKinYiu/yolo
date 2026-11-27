"""
Detection transforms operating on a record dict (see datasets/coco.py). Boxes are xyxy pixels; polygons travel
with them because copy-paste needs them and the perspective warp recomputes boxes from the warped polygons.
Dense targets (semantic label maps, depth maps) travel as r["dense"] (H, W) with the value r["dense_fill"] for pixels
outside the image: every geometric transform applies to them with nearest-neighbour sampling. Records without
"dense" (detection) take the same path minus the dense-map steps.
"""

import functools
import math
import random

import cv2
import numpy as np

from mit_yolo.data.datasets.coco import resample_polygons
from mit_yolo.utils.obb_ops import polygons_to_xywhr

cv2.setNumThreads(0)  # OpenCV threads would oversubscribe the CPUs across dataloader workers


# ---------------------------------------------------------------------------- #
# Geometry helpers
# ---------------------------------------------------------------------------- #
def box_ioa(box1, box2, eps=1e-7):
    """Intersection over box2 area, (n, 4) x (m, 4) xyxy -> (n, m)."""
    # overlap rectangle of every (i, j) pair: corners broadcast as (n, 1, 2) against (1, m, 2)
    side = (np.minimum(box1[:, None, 2:], box2[None, :, 2:]) - np.maximum(box1[:, None, :2], box2[None, :, :2])).clip(0)
    size2 = box2[:, 2:] - box2[:, :2]
    return side[..., 0] * side[..., 1] / (size2[:, 0] * size2[:, 1] + eps)


def _border_hits(start, step, axis, line, span):
    """Points where the edges start -> start + step cross the canvas line coord[axis] == line, kept when the crossing
    lies on the edge (0 <= t <= 1) and inside the canvas along the other axis ([0, span])."""
    with np.errstate(divide="ignore", invalid="ignore"):  # edges parallel to the line give inf / nan, dropped below
        t = (line - start[:, axis]) / step[:, axis]
        hit = start + t[:, None] * step
    across = hit[:, 1 - axis]
    return hit[(t >= 0) & (t <= 1) & (across >= 0) & (across <= span)]


def polygon_to_box(polygon, width, height):
    """Tight xyxy box of the part of a polygon inside the (width, height) canvas."""
    dt = polygon.dtype
    if len(polygon) == 0:
        return np.zeros(4, dtype=dt)
    px, py = polygon[:, 0], polygon[:, 1]
    lo_x, hi_x, lo_y, hi_y = px.min(), px.max(), py.min(), py.max()
    if hi_x < 0 or lo_x > width or hi_y < 0 or lo_y > height:  # nothing visible
        return np.zeros(4, dtype=dt)
    if lo_x >= 0 and hi_x <= width and lo_y >= 0 and hi_y <= height:  # nothing cut
        return np.array([lo_x, lo_y, hi_x, hi_y], dtype=dt)
    # the visible part is bounded by: the vertices on the canvas, the points where edges cross the canvas border and
    # the canvas corners that the polygon covers
    zero, w, h = dt.type(0), dt.type(width), dt.type(height)
    step = np.roll(polygon, -1, axis=0) - polygon
    on_canvas = (px >= 0) & (py >= 0) & (px <= width) & (py <= height)
    borders = ((0, zero, h), (0, w, h), (1, zero, w), (1, h, w))  # (axis, line, extent along the other axis)
    crossings = [_border_hits(polygon, step, *b) for b in borders]
    ring = polygon.astype(np.float32)
    covered = [c for c in np.array(((zero, zero), (w, zero), (zero, h), (w, h)), dtype=dt)
               if cv2.pointPolygonTest(ring, (float(c[0]), float(c[1])), False) >= 0]
    pts = np.concatenate([polygon[on_canvas], *crossings, np.reshape(covered, (-1, 2)).astype(dt)])
    if not len(pts):
        return np.zeros(4, dtype=dt)
    return np.concatenate((pts.min(0), pts.max(0))).astype(dt)


def instance_keys(r):
    """per-instance arrays of a record (keypoints only for pose)"""
    return ("cls", "boxes", "segs", "kpts") if "kpts" in r else ("cls", "boxes", "segs")


def clip_obb_instances(r, w, h):
    """oriented boxes (ultralytics Instances.clip(preserve_obb=True)): a polygon crossing the image border becomes the
    rectangle aligned with its own orientation that bounds its visible part (box: the visible part's bounds); fully
    outside -> zero box (dropped by the area filters)"""
    segs, boxes = r["segs"], r["boxes"]
    inside = ((segs.min(1) >= 0) & (segs.max(1) <= (w, h))).all(1)
    canvas = np.array(((0, 0), (w, 0), (w, h), (0, h)), dtype=np.float32)
    for i in np.flatnonzero(~inside):
        seg = segs[i].astype(np.float32)
        area, visible = cv2.intersectConvexConvex(cv2.convexHull(seg), canvas)
        if visible is None or area <= 0:
            boxes[i], segs[i] = 0, 0
            continue
        visible = visible.reshape(-1, 2)
        boxes[i] = (*visible.min(0), *visible.max(0))
        (_, _), (bw, bh), angle = cv2.minAreaRect(seg)
        angle = np.deg2rad(angle + 90 if bw < bh else angle)
        basis = np.array(((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle))), dtype=np.float32)
        (u1, v1), (u2, v2) = (visible @ basis).min(0), (visible @ basis).max(0)
        corners = np.array(((u2, v2), (u2, v1), (u1, v1), (u1, v2)), dtype=np.float32)
        segs[i] = resample_polygons([corners @ basis.T], n=segs.shape[1])[0]


def clip_instances(r, w, h):
    if r.get("obb") and len(r["segs"]):
        return clip_obb_instances(r, w, h)
    r["boxes"][:, [0, 2]] = r["boxes"][:, [0, 2]].clip(0, w)
    r["boxes"][:, [1, 3]] = r["boxes"][:, [1, 3]].clip(0, h)
    r["segs"][..., 0] = r["segs"][..., 0].clip(0, w)
    r["segs"][..., 1] = r["segs"][..., 1].clip(0, h)
    if "kpts" in r:  # keypoints outside the image become invisible, then are clipped (ultralytics Instances.clip)
        k = r["kpts"]
        k[..., 2][(k[..., 0] < 0) | (k[..., 0] > w) | (k[..., 1] < 0) | (k[..., 1] > h)] = 0.0
        k[..., 0], k[..., 1] = k[..., 0].clip(0, w), k[..., 1].clip(0, h)


def select_instances(r, keep):
    r["cls"], r["boxes"] = r["cls"][keep], r["boxes"][keep]
    if len(r["segs"]):
        r["segs"] = r["segs"][keep]
    if "kpts" in r:
        r["kpts"] = r["kpts"][keep]


def concat_instances(r, other):
    for k in instance_keys(r):
        r[k] = np.concatenate((r[k], other[k]), 0)


def shift_instances(r, dx, dy):
    r["boxes"] += np.array([dx, dy, dx, dy], dtype=np.float32)
    if len(r["segs"]):
        r["segs"] += np.array([dx, dy], dtype=np.float32)
    if "kpts" in r:
        r["kpts"][..., :2] += np.array([dx, dy], dtype=np.float32)


# ---------------------------------------------------------------------------- #
# Transforms
# ---------------------------------------------------------------------------- #
class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, record):
        for t in self.transforms:
            record = t(record)
        return record


def _mosaic_span(center, extent, after, limit):
    """1-D placement of a mosaic tile: (canvas from, canvas to, tile from, tile to). A tile before the center ends
    on it with its far side, a tile after it starts on it with its near side; both are cut at the canvas [0, limit)."""
    if after:
        n = min(extent, limit - center)
        return center, center + n, 0, n
    n = min(extent, center)
    return center - n, center, extent - n, extent


class Mosaic:
    """Tile 4 images on a 2s x 2s canvas around a random center; partners come from the worker's image buffer."""

    def __init__(self, dataset, image_size, prob):
        self.dataset, self.size, self.prob = dataset, image_size, prob

    def __call__(self, r):
        if random.uniform(0, 1) > self.prob:
            return r
        s = self.size
        tiles = [r] + [self.dataset.get_record(i) for i in random.choices(list(self.dataset.buffer), k=3)]
        yc, xc = (int(random.uniform(s // 2, 2 * s - s // 2)) for _ in range(2))
        canvas = np.full((2 * s, 2 * s, 3), 114, dtype=np.uint8)
        dense = np.full((2 * s, 2 * s), r["dense_fill"], dtype=r["dense"].dtype) if "dense" in r else None
        out = None
        for i, t in enumerate(tiles):
            h, w = t["img"].shape[:2]
            # tiles 0 / 2 sit left of the center, 1 / 3 right of it; 0 / 1 above, 2 / 3 below
            x1a, x2a, x1b, x2b = _mosaic_span(xc, w, i % 2 == 1, 2 * s)
            y1a, y2a, y1b, y2b = _mosaic_span(yc, h, i >= 2, 2 * s)
            canvas[y1a:y2a, x1a:x2a] = t["img"][y1b:y2b, x1b:x2b]
            if dense is not None:
                dense[y1a:y2a, x1a:x2a] = t["dense"][y1b:y2b, x1b:x2b]
            shift_instances(t, x1a - x1b, y1a - y1b)
            if out is None:
                out = {k: t[k] for k in instance_keys(t)}
            else:
                concat_instances(out, t)
        clip_instances(dict(out, obb=r.get("obb", False)), 2 * s, 2 * s)
        b = out["boxes"]
        select_instances(out, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) > 0)
        r.update(out, img=canvas)
        if dense is not None:
            r["dense"] = dense
        return r


class CopyPaste:
    """Paste the given fraction of horizontally flipped objects that overlap nothing (ioa < 0.3) back in."""

    def __init__(self, fraction):
        self.fraction = fraction

    def __call__(self, r):
        if len(r["segs"]) == 0 or self.fraction == 0:
            return r
        img = r["img"].copy()
        h, w = img.shape[:2]
        boxes2 = r["boxes"].copy()
        boxes2[:, [0, 2]] = w - r["boxes"][:, [2, 0]]
        segs2 = r["segs"].copy()
        segs2[..., 0] = w - segs2[..., 0]
        ioa = box_ioa(boxes2, r["boxes"])
        candidates = np.nonzero((ioa < 0.3).all(1))[0]
        candidates = candidates[np.argsort(ioa.max(1)[candidates])]
        selected = candidates[: round(self.fraction * len(candidates))]
        mask = np.zeros((h, w), np.uint8)
        for j in selected:
            cv2.drawContours(mask, segs2[[j]].astype(np.int32), -1, 1, cv2.FILLED)
        r["img"] = cv2.copyTo(cv2.flip(img, 1), mask, img)
        if len(selected):
            concat_instances(r, {"cls": r["cls"][selected], "boxes": boxes2[selected], "segs": segs2[selected]})
        return r


def _unit3(entries):
    """float32 identity with the given {(row, col): value} entries"""
    m = np.eye(3, dtype=np.float32)
    for ij, v in entries.items():
        m[ij] = v
    return m


def _tan_deg(deg):
    return math.tan(deg * math.pi / 180)


class RandomPerspective:
    """Random rotation / scale / shear / translation / perspective into a square canvas; drops degenerate boxes."""

    def __init__(self, degrees, translate, scale, shear, perspective, size):
        self.degrees, self.translate, self.scale = degrees, translate, scale
        self.shear, self.perspective, self.size = shear, perspective, size

    def _matrix(self, img):
        """3 x 3 float32 warp: center the canvas, perspective, rotation + scale, shear, translation (the random draws
        happen in exactly this order)"""
        u = random.uniform
        center = _unit3({(0, 2): -img.shape[1] / 2, (1, 2): -img.shape[0] / 2})
        tilt = _unit3({(2, 0): u(-self.perspective, self.perspective), (2, 1): u(-self.perspective, self.perspective)})
        angle = u(-self.degrees, self.degrees)
        s = u(1 - self.scale, 1 + self.scale)
        turn = _unit3({})
        turn[:2] = cv2.getRotationMatrix2D((0, 0), angle, s)
        skew = _unit3({(0, 1): _tan_deg(u(-self.shear, self.shear)), (1, 0): _tan_deg(u(-self.shear, self.shear))})
        move = _unit3({})
        lo, hi = (0.5 - self.translate) * self.size, (0.5 + self.translate) * self.size
        for i in range(2):  # x then y: random output position of the canvas center
            move[i, 2] = u(lo, hi) if lo <= hi else self.size / 2
        return functools.reduce(np.matmul, (move, skew, turn, tilt, center)), s

    def __call__(self, r):
        M, s = self._matrix(r["img"])
        size = self.size
        if self.perspective:
            img = cv2.warpPerspective(r["img"], M, dsize=(size, size), borderValue=(114, 114, 114))
        else:
            img = cv2.warpAffine(r["img"], M[:2], dsize=(size, size), borderValue=(114, 114, 114))
        if "dense" in r:
            warp = cv2.warpPerspective if self.perspective else cv2.warpAffine
            r["dense"] = warp(r["dense"], M if self.perspective else M[:2], dsize=(size, size), flags=cv2.INTER_NEAREST,
                              borderValue=float(r["dense_fill"]))
        boxes, segs = r["boxes"], r["segs"]
        n = len(boxes)
        if len(segs):
            xy = np.ones((segs.shape[0] * segs.shape[1], 3), dtype=segs.dtype)
            xy[:, :2] = segs.reshape(-1, 2)
            xy = xy @ M.T
            new_segs = (xy[:, :2] / xy[:, 2:3]).reshape(segs.shape[0], -1, 2)
            new_boxes = np.stack([polygon_to_box(p, size, size) for p in new_segs], 0)
            if not r.get("obb"):  # oriented boxes keep their polygons (clip_instances preserves the orientation)
                new_segs[..., 0] = new_segs[..., 0].clip(new_boxes[:, 0:1], new_boxes[:, 2:3])
                new_segs[..., 1] = new_segs[..., 1].clip(new_boxes[:, 1:2], new_boxes[:, 3:4])
        elif n:
            xy = np.ones((n * 4, 3), dtype=boxes.dtype)
            xy[:, :2] = boxes[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(n * 4, 2)
            xy = xy @ M.T
            xy = (xy[:, :2] / xy[:, 2:3] if self.perspective else xy[:, :2]).reshape(n, 8)
            x, y = xy[:, [0, 2, 4, 6]], xy[:, [1, 3, 5, 7]]
            new_boxes = np.concatenate((x.min(1), y.min(1), x.max(1), y.max(1)), dtype=boxes.dtype).reshape(4, n).T
            new_segs = segs
        else:
            new_boxes, new_segs = boxes, segs
        out = {"cls": r["cls"], "boxes": new_boxes, "segs": new_segs, "obb": r.get("obb", False)}
        if "kpts" in r:  # warped (perspective divide); outside the output becomes invisible (and clip_instances)
            k = r["kpts"]
            xy = np.ones((k.shape[0] * k.shape[1], 3), dtype=k.dtype)
            xy[:, :2] = k[..., :2].reshape(-1, 2)
            xy = xy @ M.T
            xy = xy[:, :2] / xy[:, 2:3]
            v = k[..., 2].reshape(-1).copy()
            v[(xy[:, 0] < 0) | (xy[:, 1] < 0) | (xy[:, 0] > size) | (xy[:, 1] > size)] = 0
            out["kpts"] = np.concatenate((xy, v[:, None]), 1).reshape(k.shape).astype(k.dtype)
        clip_instances(out, size, size)
        # keep boxes > 2 px wide/high, > 1% (polygons) or 10% (boxes) of their scaled area, aspect ratio < 100
        w1, h1 = (boxes[:, 2] - boxes[:, 0]) * s, (boxes[:, 3] - boxes[:, 1]) * s
        w2, h2 = new_boxes[:, 2] - new_boxes[:, 0], new_boxes[:, 3] - new_boxes[:, 1]
        ar = np.maximum(w2 / (h2 + 1e-16), h2 / (w2 + 1e-16))
        area_thr = 0.01 if len(segs) else 0.1
        select_instances(out, (w2 > 2) & (h2 > 2) & (w2 * h2 / (w1 * h1 + 1e-16) > area_thr) & (ar < 100))
        r.update(out, img=img)
        return r


class MixUp:
    """Blend with another (pre-transformed) image, ratio ~ Beta(32, 32); keep both label sets."""

    def __init__(self, dataset, pre_transform, prob):
        self.dataset, self.pre_transform, self.prob = dataset, pre_transform, prob

    def __call__(self, r):
        if random.uniform(0, 1) > self.prob:
            return r
        i = random.randint(0, len(self.dataset) - 1)
        r2 = self.pre_transform(self.dataset.get_record(i))
        ratio = np.random.beta(32.0, 32.0)
        r["img"] = (r["img"] * ratio + r2["img"] * (1 - ratio)).astype(np.uint8)
        concat_instances(r, r2)
        return r


class CutMix:
    """Paste a random rectangle of another image into an object-free region of this one."""

    def __init__(self, dataset, pre_transform, prob, beta=1.0, num_areas=3):
        self.dataset, self.pre_transform, self.prob = dataset, pre_transform, prob
        self.beta, self.num_areas = beta, num_areas

    def __call__(self, r):
        if random.uniform(0, 1) > self.prob:
            return r
        i = random.randint(0, len(self.dataset) - 1)
        r2 = self.pre_transform(self.dataset.get_record(i))
        h, w = r["img"].shape[:2]
        areas = []
        for _ in range(self.num_areas):
            cut = np.sqrt(1.0 - np.random.beta(self.beta, self.beta))
            cw, ch = int(w * cut), int(h * cut)
            cx, cy = np.random.randint(w), np.random.randint(h)
            areas.append((np.clip(cx - cw // 2, 0, w), np.clip(cy - ch // 2, 0, h),
                          np.clip(cx + cw // 2, 0, w), np.clip(cy + ch // 2, 0, h)))
        areas = np.asarray(areas, dtype=np.float32)
        free = np.nonzero(box_ioa(areas, r["boxes"]).sum(axis=1) <= 0)[0]
        if len(free) == 0:
            return r
        area = areas[np.random.choice(free)]
        inside = np.nonzero(box_ioa(area[None], r2["boxes"]).squeeze(0) >= (0.01 if len(r["segs"]) else 0.1))[0]
        if len(inside) == 0:
            return r
        x1, y1, x2, y2 = area.astype(np.int32)
        r["img"][y1:y2, x1:x2] = r2["img"][y1:y2, x1:x2]
        part = {"cls": r2["cls"][inside], "boxes": r2["boxes"][inside].copy(),
                "segs": r2["segs"][inside].copy() if len(r2["segs"]) else r2["segs"]}
        shift_instances(part, -x1, -y1)
        clip_instances(part, x2 - x1, y2 - y1)
        shift_instances(part, x1, y1)
        concat_instances(r, part)
        return r


class RandomHSV:
    """Random hue shift and saturation / value gains (one uniform draw of 3 numbers), applied through per-channel
    lookup tables in OpenCV's 8-bit HSV space (hue in [0, 180)); the image is converted back in place."""

    def __init__(self, hgain, sgain, vgain):
        self.gains = (hgain, sgain, vgain)

    def __call__(self, r):
        if not any(self.gains):
            return r
        img = r["img"]
        dh, ds, dv = np.random.uniform(-1, 1, 3) * np.asarray(self.gains, dtype=np.float64)
        level = np.arange(256, dtype=np.float64)
        sat, val = (np.clip(level * (1 + d), 0, 255) for d in (ds, dv))
        sat[0] = 0  # grey pixels stay grey
        table = np.stack([np.mod(level + 180 * dh, 180), sat, val], -1).astype(img.dtype)
        cv2.cvtColor(cv2.LUT(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), table[:, None]), cv2.COLOR_HSV2BGR, dst=img)
        return r


class RandomFlip:
    """flip_idx: keypoint order after a flip (left / right keypoints swap), for records with keypoints"""

    def __init__(self, prob, vertical=False, flip_idx=None):
        self.prob, self.vertical, self.flip_idx = prob, vertical, flip_idx

    def __call__(self, r):
        if random.random() < self.prob:
            h, w = r["img"].shape[:2]
            if self.vertical:
                r["img"] = np.flipud(r["img"])
                if "dense" in r:
                    r["dense"] = np.ascontiguousarray(np.flipud(r["dense"]))
                r["boxes"][:, [1, 3]] = h - r["boxes"][:, [3, 1]]
                r["segs"][..., 1] = h - r["segs"][..., 1]
                if "kpts" in r:
                    r["kpts"][..., 1] = h - r["kpts"][..., 1]
            else:
                r["img"] = np.fliplr(r["img"])
                if "dense" in r:
                    r["dense"] = np.ascontiguousarray(np.fliplr(r["dense"]))
                r["boxes"][:, [0, 2]] = w - r["boxes"][:, [2, 0]]
                r["segs"][..., 0] = w - r["segs"][..., 0]
                if "kpts" in r:
                    r["kpts"][..., 0] = w - r["kpts"][..., 0]
            if "kpts" in r:
                assert self.flip_idx is not None, "flipping keypoints needs POSE.FLIP_IDX"
                r["kpts"] = np.ascontiguousarray(r["kpts"][:, list(self.flip_idx)])
        return r


class LetterBox:
    """Resize (never up) and pad to the record's rect_shape; stores the mapping back to the original image."""

    def __call__(self, r):
        img = r["img"]
        new_shape = r.pop("rect_shape")
        h, w = img.shape[:2]
        g = min(new_shape[0] / h, new_shape[1] / w, 1.0)
        new_unpad = (round(w * g), round(h * g))
        dw, dh = (new_shape[1] - new_unpad[0]) / 2, (new_shape[0] - new_unpad[1]) / 2
        if (w, h) != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom, left, right = round(dh - 0.1), round(dh + 0.1), round(dw - 0.1), round(dw + 0.1)
        r["img"] = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        if "dense" in r:
            d = r["dense"] if (w, h) == new_unpad else cv2.resize(r["dense"], new_unpad, interpolation=cv2.INTER_NEAREST)
            r["dense"] = cv2.copyMakeBorder(d, top, bottom, left, right, cv2.BORDER_CONSTANT, value=float(r["dense_fill"]))
        r["boxes"] = r["boxes"] * g + np.array([left, top, left, top], dtype=np.float32)
        if r.get("obb"):  # oriented boxes are evaluated from their polygons
            r["segs"] = r["segs"] * g + np.array([left, top], dtype=np.float32)
        if "kpts" in r:
            r["kpts"][..., :2] = r["kpts"][..., :2] * g + np.array([left, top], dtype=np.float32)
        h0, w0 = r["ori_shape"]
        r["ratio_pad"] = ((h / h0 * g, w / w0 * g), (left, top))  # original -> input: x * gain + pad
        return r


class ToNetworkInput:
    """CHW RGB uint8 image (BGR kept with probability bgr), normalized xywh boxes; numpy only (see collator).
    overlap_mask_ratio > 0: instance segmentation targets (overlap masks at input size / ratio)."""

    def __init__(self, bgr=0.0, overlap_mask_ratio=0):
        self.bgr = bgr
        self.overlap_mask_ratio = overlap_mask_ratio

    def __call__(self, r):
        img = r["img"]
        h, w = img.shape[:2]
        img = img.transpose(2, 0, 1)
        r["img"] = np.ascontiguousarray(img[::-1] if random.uniform(0, 1) > self.bgr else img)
        if self.overlap_mask_ratio:
            self._overlap_masks(r, h, w)
        b = r.pop("boxes")
        r["bboxes"] = np.stack(((b[:, 0] + b[:, 2]) / 2 / w, (b[:, 1] + b[:, 3]) / 2 / h, (b[:, 2] - b[:, 0]) / w,
                                (b[:, 3] - b[:, 1]) / h), 1).astype(np.float32) if len(b) else np.zeros((0, 4), np.float32)
        r["cls"] = r["cls"].reshape(-1, 1).astype(np.float32)
        if "kpts" in r:  # (n, K, 3) x / W, y / H, visibility
            r["keypoints"] = (r.pop("kpts") / np.array([w, h, 1], np.float32)).astype(np.float32)
        if r.pop("obb", False):  # (n, 5) minimum-area rectangles of the polygons: x, w / W, y, h / H, theta
            rb = polygons_to_xywhr(r["segs"]) if len(r["segs"]) else np.zeros((0, 5), np.float32)
            r["rboxes"] = (rb / np.array([w, h, w, h, 1], np.float32)).astype(np.float32)
        del r["segs"]
        return r

    def _overlap_masks(self, r, h, w):
        """ultralytics polygons2masks_overlap: polygons truncated to int, filled at input size, resized by the mask
        ratio; instances sorted by mask area (largest first) with cls / boxes / polygons reordered the same way, and
        drawn with value k + 1 by a running max, so smaller objects cover larger ones. "overlap_masks" (H/r, W/r);
        "sem_masks" (H/r, W/r) float class of the covering instance (meaningless where overlap_masks == 0)"""
        rr = self.overlap_mask_ratio
        mh, mw = h // rr, w // rr
        n = len(r["cls"])
        if not n or not len(r["segs"]):
            r["overlap_masks"], r["sem_masks"] = np.zeros((mh, mw), np.uint8), np.zeros((mh, mw), np.float32)
            return
        dtype = np.int32 if n > 255 else np.uint8
        ms, areas = [], []
        for poly in r["segs"]:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [poly.astype(np.int32)], 1)
            m = cv2.resize(m, (mw, mh))
            ms.append(m.astype(dtype))
            areas.append(m.sum())
        order = np.argsort(-np.asarray(areas))
        masks = np.zeros((mh, mw), dtype)
        for i, k in enumerate(order):
            np.maximum(masks, ms[k] * (i + 1), out=masks)
        r["cls"], r["boxes"], r["segs"] = r["cls"][order], r["boxes"][order], r["segs"][order]
        r["overlap_masks"] = masks
        r["sem_masks"] = r["cls"].reshape(-1)[masks.astype(np.int64) - 1].astype(np.float32)
