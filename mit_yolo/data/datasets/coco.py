"""
COCO in YOLO text format (fully local):
    <root>/{train2017,val2017}.txt                image lists (./images/<split>/xxx.jpg)
    <root>/images/<split>/*.jpg
    <root>/labels/<split>/*.txt                   "cls x y w h" or "cls x1 y1 x2 y2 ..." (polygon), normalized
                                                  pose (num_keypoints K > 0): "cls x y w h" + K x "x y v"
Labels are parsed once and cached as a pickle. Each sample is a "record" dict:
    img (H, W, 3) uint8 BGR, cls (n, 1), boxes (n, 4) xyxy pixels, segs (n, 1000, 2) polygon pixels,
    [kpts (n, K, 3) x, y pixels and visibility 0 / 1 / 2,] im_file, ori_shape (h0, w0), ratio_pad
"""

import logging
import math
import os
import pickle
from multiprocessing.pool import ThreadPool

import cv2
import numpy as np
import torch
from PIL import Image

from mit_yolo.utils.safe_pickle import load_cache

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)
DOTA_CLASSES = (
    "plane", "ship", "storage tank", "baseball diamond", "tennis court", "basketball court", "ground track field",
    "harbor", "bridge", "large vehicle", "small vehicle", "helicopter", "roundabout", "soccer ball field",
    "swimming pool",
)
# contiguous class index -> COCO category id
CONTIGUOUS_TO_COCO_ID = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35,
    36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
    65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
)
IMG_FORMATS = ("bmp", "dng", "jpeg", "jpg", "mpo", "png", "tif", "tiff", "webp", "pfm", "heic")
NUM_POLYGON_POINTS = 1000

logger = logging.getLogger(__name__)


def task_class_names(task, num_classes):
    """class names of a task's dataset: weight files store them, and pretrained classifier rows are mapped by name"""
    if task in ("detect", "segment"):
        return list(COCO_CLASSES)
    if task == "pose":  # COCO-pose: the person class only
        return ["person"]
    if task == "obb":  # DOTAv1
        return list(DOTA_CLASSES)
    return [str(i) for i in range(num_classes)]


def image_to_label_path(path):
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    return sb.join(path.rsplit(sa, 1)).rsplit(".", 1)[0] + ".txt"


def _resample_ring(poly, n):
    # walk the closed ring by vertex index; when it has fewer than n vertices every vertex is kept and the remaining
    # samples are spread evenly over the index range, otherwise n evenly spaced samples replace the vertices
    ring = np.vstack((poly, poly[:1]))
    last, extra = len(ring) - 1, n - len(ring)
    knots = np.arange(len(ring))
    if extra > 0:
        at = np.sort(np.concatenate((np.linspace(0, last, extra), knots)))
    else:
        at = np.linspace(0, last, n)
    xy = np.stack([np.interp(at, knots, ring[:, k]) for k in (0, 1)])  # (2, n)
    return xy.astype(np.float32).T


def resample_polygons(polygons, n=NUM_POLYGON_POINTS):
    """Resample closed polygons to exactly n points by linear interpolation along their edges."""
    return [p if len(p) == n else _resample_ring(p, n) for p in polygons]


def _parse_one(args):
    im_file, num_classes, num_kpts = args
    try:
        im = Image.open(im_file)
        im.verify()
        w, h = im.size
        try:
            if im.getexif().get(274) in (5, 6, 7, 8):  # EXIF rotation swaps width / height
                w, h = h, w
        except Exception:
            pass
        assert h > 9 and w > 9, "image smaller than 10 pixels"
        lb_file, polygons = image_to_label_path(im_file), []
        lb = np.zeros((0, 5), dtype=np.float32)
        kpts = np.zeros((0, num_kpts, 3), dtype=np.float32)
        if num_kpts and os.path.isfile(lb_file):  # pose: fixed columns, rows deduplicated as a whole
            with open(lb_file) as f:
                rows = np.array([x.split() for x in f.read().strip().splitlines() if x.strip()], dtype=np.float32)
            rows = rows.reshape(-1, 5 + num_kpts * 3)
            if len(rows):
                assert rows[:, 1:5].max() <= 1.01 and rows[:, 1:5].min() >= -0.01, "invalid coordinates"
                assert (rows[:, 0] % 1 == 0).all() and rows[:, 0].max() < num_classes, "invalid class"
                _, keep = np.unique(rows, axis=0, return_index=True)
                rows = rows[keep] if len(keep) < len(rows) else rows
            lb, kpts = rows[:, :5], rows[:, 5:].reshape(-1, num_kpts, 3)
            return dict(im_file=im_file, shape=(h, w), cls=lb[:, 0:1], bboxes=lb[:, 1:5], polygons=[], keypoints=kpts)
        if os.path.isfile(lb_file):
            with open(lb_file) as f:
                rows = [x.split() for x in f.read().strip().splitlines() if x.strip()]
            if any(len(x) > 6 for x in rows):
                classes = np.array([x[0] for x in rows], dtype=np.float32)
                polygons = [np.array(x[1:], dtype=np.float32).reshape(-1, 2) for x in rows]
                b = np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in polygons])
                b = np.concatenate(((b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]), 1)
                rows = np.concatenate((classes[:, None], b), 1)
            lb = np.array(rows, dtype=np.float32).reshape(-1, 5)
            if len(lb):
                assert lb[:, 1:].max() <= 1.01 and lb.min() >= -0.01 and lb[:, 3:5].min() >= 0, "invalid coordinates"
                assert (lb[:, 0] % 1 == 0).all() and lb[:, 0].max() < num_classes, "invalid class"
                _, keep = np.unique(lb, axis=0, return_index=True)
                if len(keep) < len(lb) and polygons:
                    rows = np.array([c.tobytes() + p.tobytes() for c, p in zip(lb[:, 0], polygons)], dtype=object)
                    _, keep = np.unique(rows, return_index=True)
                if len(keep) < len(lb):
                    lb = lb[keep]
                    polygons = [polygons[i] for i in keep] if polygons else polygons
        return dict(im_file=im_file, shape=(h, w), cls=lb[:, 0:1], bboxes=lb[:, 1:5], polygons=polygons)
    except Exception as e:
        logger.warning(f"Ignoring corrupt image/label {im_file}: {e}")
        return None


def load_annotations(list_file, cache_file, num_classes, num_kpts=0):
    root = os.path.dirname(os.path.abspath(list_file))
    with open(list_file) as f:
        files = [x.strip() for x in f.read().strip().splitlines() if x.strip()]
    files = sorted(os.path.join(root, x[2:]) if x.startswith("./") else x for x in files)
    files = [x for x in files if x.rpartition(".")[-1].lower() in IMG_FORMATS]
    if os.path.isfile(cache_file):
        with open(cache_file, "rb") as f:
            cache = load_cache(f)
        if cache["files"] == files:
            return cache["annotations"]
    logger.info(f"Scanning {len(files)} images listed in {list_file}")
    with ThreadPool(min(16, os.cpu_count())) as pool:
        anns = [a for a in pool.imap(_parse_one, [(f, num_classes, num_kpts) for f in files], chunksize=64)
                if a is not None]
    n_box, n_poly = sum(len(a["bboxes"]) for a in anns), sum(len(a["polygons"]) for a in anns)
    if n_poly and n_box != n_poly:
        logger.warning(f"{n_box} boxes but {n_poly} polygons: dropping polygons, using boxes only")
        for a in anns:
            a["polygons"] = []
    logger.info(f"{len(anns)} images, {n_box} boxes, {sum(len(a['bboxes']) == 0 for a in anns)} backgrounds")
    os.makedirs(os.path.dirname(os.path.abspath(cache_file)), exist_ok=True)
    with open(cache_file, "wb") as f:
        pickle.dump({"files": files, "annotations": anns}, f)
    return anns


class COCODetection(torch.utils.data.Dataset):
    def __init__(self, list_file, cache_file, image_size=640, is_train=True, num_classes=80, fraction=1.0,
                 buffer_size=1000, batch_size=16, stride=32, pad=0.5, num_keypoints=0,
                 polygon_points=NUM_POLYGON_POINTS, obb=False):
        self.annotations = load_annotations(list_file, cache_file, num_classes, num_keypoints)
        self.polygon_points, self.obb = polygon_points, obb  # oriented boxes: records flagged "obb"
        self.annotations = self.annotations[: max(1, round(len(self.annotations) * fraction))]
        self.image_size = image_size
        self.is_train = is_train
        self.transforms = None  # set by the data builder
        n = len(self.annotations)
        # Images loaded by a worker stay in memory until evicted from this FIFO; mosaic samples partners from it.
        self.cache, self.buffer = [None] * n, []
        self.buffer_size = min(n, batch_size * 8, buffer_size) if is_train else 0
        if not is_train:
            self._set_rect_batches(batch_size, stride, pad)

    def _set_rect_batches(self, batch_size, stride, pad):
        """Sort by aspect ratio and give each batch the smallest stride-aligned shape that fits it."""
        n = len(self.annotations)
        hw = np.array([a["shape"] for a in self.annotations])
        ar = hw[:, 0] / hw[:, 1]
        order = ar.argsort()
        self.annotations, ar = [self.annotations[i] for i in order], ar[order]
        batch_index = np.floor(np.arange(n) / batch_size).astype(int)
        shapes = []
        for i in range(batch_index[-1] + 1):
            ari = ar[batch_index == i]
            lo, hi = ari.min(), ari.max()
            shapes.append([hi, 1] if hi < 1 else [1, 1 / lo] if lo > 1 else [1, 1])
        self.batch_shapes = np.ceil(np.array(shapes) * self.image_size / stride + pad).astype(int) * stride
        self.batch_index = batch_index

    def __len__(self):
        return len(self.annotations)

    def load_image(self, idx):
        """BGR image resized so that its long side equals image_size -> (img, (h0, w0))"""
        if self.cache[idx] is not None:
            return self.cache[idx]
        path = self.annotations[idx]["im_file"]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        h0, w0 = img.shape[:2]
        r = self.image_size / max(h0, w0)
        if r != 1:
            size = (min(math.ceil(w0 * r), self.image_size), min(math.ceil(h0 * r), self.image_size))
            img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
        if self.is_train:
            self.cache[idx] = (img, (h0, w0))
            self.buffer.append(idx)
            if 1 < len(self.buffer) >= self.buffer_size:
                self.cache[self.buffer.pop(0)] = None
        return img, (h0, w0)

    def get_record(self, idx):
        ann = self.annotations[idx]
        img, ori_shape = self.load_image(idx)
        h, w = img.shape[:2]
        b = ann["bboxes"]
        boxes = np.concatenate((b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2), 1) * np.array([w, h, w, h], np.float32)
        if len(ann["polygons"]):
            segs = np.stack(resample_polygons(ann["polygons"], self.polygon_points), 0) * np.array([w, h], dtype=np.float32)
        else:
            segs = np.zeros((0, self.polygon_points, 2), dtype=np.float32)
        record = {"img": img, "cls": ann["cls"].copy(), "boxes": boxes.astype(np.float32),
                  "segs": segs.astype(np.float32), "im_file": ann["im_file"], "ori_shape": ori_shape,
                  "ratio_pad": None}
        if self.obb:
            record["obb"] = True
        if "keypoints" in ann:
            record["kpts"] = ann["keypoints"] * np.array([w, h, 1], dtype=np.float32)
        if not self.is_train:
            record["rect_shape"] = tuple(self.batch_shapes[self.batch_index[idx]])
        return record

    def __getitem__(self, idx):
        return self.transforms(self.get_record(idx))
