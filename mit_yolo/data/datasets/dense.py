"""
Dense-label datasets (semantic segmentation, monocular depth): an image directory and a parallel label directory,
    <root>/images/<split>/<stem>.jpg   with   <root>/<label_dir>/<split>/<stem>.png
Records have the detection keys with no instances (so the detection transforms apply unchanged) plus
    dense (H, W): uint8 class ids (255 = ignore) or float32 depth in meters (0 = invalid), dense_fill: value outside
    the image.

ADE20K (semantic, label_dir "annotations"): raw 0 ("other") -> 255, raw k -> k - 1 (150 classes), like mmseg's
reduce_zero_label and the ultralytics ade20k.yaml label_mapping. Training images are resized so that their short
side equals the image size, validation images their long side (ultralytics SemanticDataset).
NYU depth (label_dir "depth"): uint16 PNG in millimeters / DEPTH.SCALE. Training images: long side = image size;
validation images: long side = image size, then stretched to image size x image size (ultralytics DepthDataset +
LetterBox(scale_fill); labels nearest-resized at both steps).
"""

import logging
import math
import os
import pickle

import cv2
import numpy as np
import torch
from PIL import Image

from mit_yolo.utils.safe_pickle import load_cache

from .coco import IMG_FORMATS, NUM_POLYGON_POINTS, COCODetection

logger = logging.getLogger(__name__)


def ade20k_lut():
    lut = np.full(256, 255, np.uint8)
    lut[1:151] = np.arange(150, dtype=np.uint8)
    return lut


def list_pairs(root, split, label_dir, cache_file):
    """[{im_file, label_file, shape (h, w)}] of the images with a label, cached"""
    img_dir = os.path.join(root, "images", split)
    files = sorted(os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.rpartition(".")[-1].lower() in IMG_FORMATS)
    if os.path.isfile(cache_file):
        with open(cache_file, "rb") as f:
            cache = load_cache(f)
        if cache["files"] == files:
            return cache["annotations"]
    anns = []
    for im_file in files:
        label = os.path.join(root, label_dir, split, os.path.splitext(os.path.basename(im_file))[0] + ".png")
        if not os.path.isfile(label):
            logger.warning(f"No label for {im_file}")
            continue
        w, h = Image.open(im_file).size
        anns.append({"im_file": im_file, "label_file": label, "shape": (h, w)})
    logger.info(f"{len(anns)} images with {label_dir} labels in {img_dir}")
    os.makedirs(os.path.dirname(os.path.abspath(cache_file)), exist_ok=True)
    with open(cache_file, "wb") as f:
        pickle.dump({"files": files, "annotations": anns}, f)
    return anns


class DenseDataset(COCODetection):
    """kind "semantic" or "depth"; same interface as COCODetection (buffer for mosaic partners, rect val batches)"""

    def __init__(self, root, split, cache_file, kind, image_size=640, is_train=True, fraction=1.0, buffer_size=1000,
                 batch_size=16, stride=32, depth_scale=1000.0, train_resize_short=True):
        assert kind in ("semantic", "depth"), kind
        self.kind, self.depth_scale = kind, depth_scale
        self.annotations = list_pairs(root, split, "annotations" if kind == "semantic" else "depth", cache_file)
        self.annotations = self.annotations[: max(1, round(len(self.annotations) * fraction))]
        self.image_size, self.is_train = image_size, is_train
        self.resize_short = is_train and kind == "semantic" and train_resize_short
        self.lut = ade20k_lut() if kind == "semantic" else None
        self.transforms = None
        n = len(self.annotations)
        self.cache, self.buffer = [None] * n, []
        self.buffer_size = min(n, batch_size * 8, buffer_size) if is_train else 0
        if not is_train and kind == "semantic":
            self._set_rect_batches(batch_size, stride, 0.0)

    def _read_label(self, path):
        if self.kind == "semantic":
            return self.lut[cv2.imread(path, cv2.IMREAD_GRAYSCALE)]
        return cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / self.depth_scale

    def load_image(self, idx):
        """-> (img BGR, dense, (h0, w0)), resized: long side (short side for semantic training) = image_size;
        depth validation: stretched to image_size x image_size"""
        if self.cache[idx] is not None:
            return self.cache[idx]
        ann = self.annotations[idx]
        img = cv2.imread(ann["im_file"], cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(ann["im_file"])
        dense = self._read_label(ann["label_file"])
        h0, w0 = img.shape[:2]
        r = self.image_size / (min(h0, w0) if self.resize_short else max(h0, w0))
        size = (w0, h0) if r == 1 else (math.ceil(w0 * r), math.ceil(h0 * r)) if self.resize_short else \
            (min(math.ceil(w0 * r), self.image_size), min(math.ceil(h0 * r), self.image_size))
        if size != (w0, h0):
            img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
        if dense.shape[::-1] != size:
            dense = cv2.resize(dense, size, interpolation=cv2.INTER_NEAREST)
        if self.kind == "depth" and not self.is_train:  # then stretched to a square, like ultralytics (two resizes)
            square = (self.image_size, self.image_size)
            if size != square:
                img = cv2.resize(img, square, interpolation=cv2.INTER_LINEAR)
                dense = cv2.resize(dense, square, interpolation=cv2.INTER_NEAREST)
        out = (img, dense, (h0, w0))
        if self.is_train:
            self.cache[idx] = out
            self.buffer.append(idx)
            if 1 < len(self.buffer) >= self.buffer_size:
                self.cache[self.buffer.pop(0)] = None
        return out

    def get_record(self, idx):
        img, dense, ori_shape = self.load_image(idx)
        record = {"img": img, "cls": np.zeros((0, 1), np.float32), "boxes": np.zeros((0, 4), np.float32),
                  "segs": np.zeros((0, NUM_POLYGON_POINTS, 2), np.float32), "dense": dense.copy(),
                  "dense_fill": 255 if self.kind == "semantic" else 0, "im_file": self.annotations[idx]["im_file"],
                  "ori_shape": ori_shape, "ratio_pad": None}
        if not self.is_train and self.kind == "semantic":
            record["rect_shape"] = tuple(self.batch_shapes[self.batch_index[idx]])
        return record

    def __getitem__(self, idx):
        return self.transforms(self.get_record(idx))


def build_dense_dataset(cfg, is_train):
    kind = {"ade20k": "semantic", "nyu_depth": "depth"}[cfg.DATASETS.TYPE]
    split = cfg.DATASETS.TRAIN if is_train else cfg.DATASETS.TEST
    return DenseDataset(cfg.DATASETS.ROOT, split, os.path.join(cfg.DATASETS.CACHE_DIR, f"{cfg.DATASETS.TYPE}_{split}.pkl"),
                        kind, image_size=cfg.INPUT.SIZE, is_train=is_train,
                        fraction=cfg.DATASETS.TRAIN_FRACTION if is_train else 1.0,
                        buffer_size=cfg.DATALOADER.MOSAIC_BUFFER,
                        batch_size=cfg.SOLVER.IMS_PER_BATCH if is_train else cfg.TEST.IMS_PER_BATCH,
                        depth_scale=cfg.DEPTH.SCALE, train_resize_short=cfg.SEMANTIC.TRAIN_RESIZE_SHORT)


__all__ = ["DenseDataset", "build_dense_dataset", "torch"]
