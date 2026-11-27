import os

import numpy as np
import torch

from mit_yolo.utils.comm import get_rank, get_world_size
from mit_yolo.utils.env import seed_worker

from .datasets.coco import COCODetection
from .transforms.build import build_transforms


class BatchCollator:
    """
    Collate records into one batch. Arrays stay numpy on purpose: worker -> main process transfer then goes
    through a pipe instead of /dev/shm, which is only 64MB in default docker containers (one 128 x 3 x 640 x 640
    uint8 batch is 157MB). Convert with to_device() in the main process.
    """

    def __call__(self, records):
        counts = [len(r["cls"]) for r in records]
        per_instance = ("keypoints", "rboxes")
        extra = {k: np.concatenate([r[k] for r in records], 0) for k in per_instance if k in records[0]}
        for k in ("dense", "overlap_masks", "sem_masks"):  # dense maps (semantic / depth), instance masks, (B, H, W)
            if k in records[0]:
                extra[k] = np.stack([r[k] for r in records], 0)
        return {**extra,
            "img": np.stack([r["img"] for r in records], 0),
            "cls": np.concatenate([r["cls"] for r in records], 0),
            "bboxes": np.concatenate([r["bboxes"] for r in records], 0),
            "batch_idx": np.concatenate([np.full((n,), float(i), np.float32) for i, n in enumerate(counts)], 0),
            "im_file": [r["im_file"] for r in records],
            "ori_shape": [r["ori_shape"] for r in records],
            "ratio_pad": [r["ratio_pad"] for r in records],
        }


class ClassifyCollator:
    """classification records -> {"img" (B, 3, H, W) uint8, "cls" (B,) int64, "im_file"}, numpy like BatchCollator"""

    def __call__(self, records):
        return {"img": np.stack([r["img"] for r in records], 0),
                "cls": np.concatenate([r["cls"] for r in records], 0),
                "im_file": [r["im_file"] for r in records]}


def to_device(batch, device):
    for k in ("img", "cls", "bboxes", "batch_idx", "dense", "overlap_masks", "sem_masks", "keypoints", "rboxes"):
        if k in batch:
            batch[k] = torch.from_numpy(batch[k]).pin_memory().to(device, non_blocking=True)
    return batch


def build_dataset(cfg, is_train):
    if cfg.DATASETS.TYPE == "imagenet":  # classification folders
        from .datasets.imagenet import build_imagenet_dataset

        return build_imagenet_dataset(cfg, is_train)
    if cfg.DATASETS.TYPE != "coco":  # dense-label tasks (semantic segmentation, depth)
        from .datasets.dense import build_dense_dataset

        return build_dense_dataset(cfg, is_train)
    split = cfg.DATASETS.TRAIN if is_train else cfg.DATASETS.TEST
    num_kpts = cfg.POSE.NUM_KEYPOINTS if cfg.MODEL.TASK == "pose" else 0
    # coco-pose / split DOTA share split names with coco: their own label caches
    cache = {"pose": f"{split}_kpts.pkl", "obb": f"{split}_obb.pkl"}.get(cfg.MODEL.TASK, f"{split}.pkl")
    return COCODetection(
        os.path.join(cfg.DATASETS.ROOT, f"{split}.txt"), os.path.join(cfg.DATASETS.CACHE_DIR, cache),
        image_size=cfg.INPUT.SIZE, is_train=is_train, num_classes=cfg.MODEL.NUM_CLASSES,
        fraction=cfg.DATASETS.TRAIN_FRACTION if is_train else 1.0, buffer_size=cfg.DATALOADER.MOSAIC_BUFFER,
        batch_size=cfg.SOLVER.IMS_PER_BATCH if is_train else cfg.TEST.IMS_PER_BATCH, num_keypoints=num_kpts, polygon_points=cfg.OBB.POLYGON_POINTS if cfg.MODEL.TASK == "obb" else 1000,
        obb=cfg.MODEL.TASK == "obb")


def make_data_loader(cfg, is_train=True, dataset=None, close_mosaic=False, seed_offset=0):
    dataset = dataset or build_dataset(cfg, is_train)
    dataset.transforms = build_transforms(cfg, dataset, is_train, close_mosaic)
    batch_size = cfg.SOLVER.IMS_PER_BATCH if is_train else cfg.TEST.IMS_PER_BATCH
    workers = min(os.cpu_count(), cfg.DATALOADER.NUM_WORKERS if is_train else cfg.TEST.NUM_WORKERS)
    generator = torch.Generator()
    generator.manual_seed((6148914691236517205 - 1 + cfg.SEED + seed_offset + 7919 * get_rank()) % (1 << 64))
    sampler = None
    world = get_world_size()
    if is_train and world > 1:  # each process takes its share of a shuffled epoch and of the global batch
        assert batch_size % world == 0, (batch_size, world)
        batch_size //= world
        sampler = torch.utils.data.DistributedSampler(dataset, shuffle=True, seed=cfg.SEED + seed_offset)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=is_train and sampler is None, sampler=sampler, num_workers=workers,
        collate_fn=ClassifyCollator() if cfg.MODEL.TASK == "classify" else BatchCollator(),
        worker_init_fn=seed_worker, generator=generator, persistent_workers=workers > 0,
        prefetch_factor=(4 if is_train else 2) if workers > 0 else None)
