"""
ImageNet-style classification folders (ultralytics ClassificationDataset / torchvision ImageFolder):
    <root>/<split>/<class dir>/*.JPEG     class index = position of the directory in sorted order
Images are read with cv2 and converted to RGB PIL images, then the torchvision transforms of the classification
pipeline (data/transforms/build.py: build_classify_transforms) produce (3, H, W) uint8 arrays; the trainer divides by
255 (ultralytics: ToTensor, mean 0 / std 1). Records: {"img", "cls", "im_file"}.
"""

import logging
import os
import pickle

import cv2
import numpy as np
import torch
from PIL import Image

from mit_yolo.utils.safe_pickle import load_cache

from .coco import IMG_FORMATS

logger = logging.getLogger(__name__)


def list_samples(root, split, cache_file):
    """-> (sorted class dirs, [(file, class index)]), cached"""
    split_dir = os.path.join(root, split)
    classes = sorted(d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d)))
    if os.path.isfile(cache_file):
        with open(cache_file, "rb") as f:
            cache = load_cache(f)
        if cache["classes"] == classes:
            return classes, cache["samples"]
    samples = []
    for i, c in enumerate(classes):
        d = os.path.join(split_dir, c)
        samples += [(os.path.join(d, f), i) for f in sorted(os.listdir(d)) if f.rpartition(".")[-1].lower() in IMG_FORMATS]
    logger.info(f"{len(samples)} images in {len(classes)} classes under {split_dir}")
    os.makedirs(os.path.dirname(os.path.abspath(cache_file)), exist_ok=True)
    with open(cache_file, "wb") as f:
        pickle.dump({"classes": classes, "samples": samples}, f)
    return classes, samples


class ImageFolderDataset(torch.utils.data.Dataset):
    def __init__(self, root, split, cache_file, fraction=1.0):
        self.classes, self.samples = list_samples(root, split, cache_file)
        if fraction < 1.0:  # every k-th image, so that all classes stay represented
            self.samples = self.samples[:: max(round(1 / fraction), 1)]
        self.transforms = None  # set by the data builder

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        img = self.transforms(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        return {"img": np.asarray(img, dtype=np.uint8), "cls": np.array([label], np.int64), "im_file": path}


def build_imagenet_dataset(cfg, is_train):
    split = cfg.DATASETS.TRAIN if is_train else cfg.DATASETS.TEST
    return ImageFolderDataset(cfg.DATASETS.ROOT, split, os.path.join(cfg.DATASETS.CACHE_DIR, f"imagenet_{split}.pkl"),
                              fraction=cfg.DATASETS.TRAIN_FRACTION if is_train else 1.0)
