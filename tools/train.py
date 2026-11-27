"""
Train a model (any task / scale), then evaluate its best weights.

    python tools/train.py --config-file configs/yolo26s_coco.yaml
    python tools/train.py --config-file configs/yolo26s_coco.yaml MODEL.DEVICE cuda:0 SOLVER.IMS_PER_BATCH 64
    python tools/train.py --config-file configs/yolo26s_coco.yaml --resume
    torchrun --nproc_per_node 4 tools/train.py --config-file configs/yolo26x_coco.yaml   # multi-GPU (DDP)
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from mit_yolo.config import cfg
from mit_yolo.data.build import make_data_loader
from mit_yolo.data.datasets.coco import task_class_names
from mit_yolo.engine.inference import inference
from mit_yolo.engine.trainer import do_train
from mit_yolo.modeling.detector import build_detection_model, build_teacher
from mit_yolo.solver.build import make_lr_scheduler, make_optimizer
from mit_yolo.utils.checkpoint import Checkpointer
from mit_yolo.utils.comm import get_rank, get_world_size, init_distributed, is_main_process
from mit_yolo.utils.ema import ModelEMA
from mit_yolo.utils.env import seed_all_rng
from mit_yolo.utils.logger import setup_logger


def train(cfg, resume, logger):
    device = torch.device(cfg.MODEL.DEVICE)
    torch.cuda.set_device(device)
    model = build_detection_model(cfg)
    checkpointer = Checkpointer(model, save_dir=cfg.OUTPUT_DIR, logger=logger)
    if cfg.MODEL.WEIGHT and not resume:
        checkpointer.load_weights(cfg.MODEL.WEIGHT, task_class_names(cfg.MODEL.TASK, cfg.MODEL.NUM_CLASSES))
    model.to(device).to(memory_format=torch.channels_last)
    teacher = build_teacher(cfg, device)
    if teacher is not None:
        logger.info(f"Frozen teacher {cfg.MODEL.TEACHER.WEIGHT} ({cfg.MODEL.TEACHER.NUM_CLASSES} classes)")
    logger.info(f"{cfg.MODEL.META_ARCHITECTURE}-{cfg.MODEL.SCALE}: {sum(p.numel() for p in model.parameters()):,} parameters")

    train_loader = make_data_loader(cfg, is_train=True)
    val_loader = make_data_loader(cfg, is_train=False)
    logger.info(f"{len(train_loader.dataset)} training images, {len(val_loader.dataset)} test images")
    optimizer = make_optimizer(cfg, model)
    scheduler = make_lr_scheduler(cfg, optimizer, len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.SOLVER.AMP)
    ema = ModelEMA(model, cfg.SOLVER.EMA_DECAY, cfg.SOLVER.EMA_TAU)
    checkpointer.optimizer, checkpointer.scaler, checkpointer.ema = optimizer, scaler, ema

    start_epoch, best_fitness = 0, -1.0
    if resume and checkpointer.has_checkpoint():
        extra = checkpointer.resume()
        start_epoch, best_fitness = extra["epoch"] + 1, extra["best_fitness"]
        model.loss_evaluator.epochs_done = start_epoch - 1
        model.loss_evaluator.step_epoch()
        logger.info(f"Resumed at epoch {start_epoch + 1}")

    ddp = None
    if get_world_size() > 1:  # BatchNorm statistics stay per process (no SyncBN)
        ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device])
        logger.info(f"DistributedDataParallel over {get_world_size()} processes, "
                    f"{cfg.SOLVER.IMS_PER_BATCH // get_world_size()} images per process")
    do_train(cfg, model, train_loader, val_loader, optimizer, scheduler, scaler, ema, checkpointer, device,
             start_epoch, best_fitness, teacher, ddp)
    return model, val_loader, device


def final_test(cfg, val_loader, device, logger):
    """Official evaluation of the best EMA weights in fp32 (detection tasks: both head branches)."""
    model = build_detection_model(cfg).to(device)
    path = os.path.join(cfg.OUTPUT_DIR, "model_best.pth")
    if not os.path.isfile(path):  # no evaluation ran: use the last EMA weights
        path = os.path.join(cfg.OUTPUT_DIR, "model_ema_last.pth")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    logger.info(f"Final evaluation of {path}")
    ann_file = os.path.join(cfg.DATASETS.ROOT, cfg.DATASETS.TEST_JSON) if cfg.TEST.COCO_EVAL else None
    results = inference(model, val_loader, device, half=False, ann_file=ann_file, output_dir=cfg.OUTPUT_DIR)
    logger.info("Final results: " + "  ".join(f"{k}: {v:.4f}" for k, v in results.items()))


def main():
    parser = argparse.ArgumentParser(description="MIT-YOLO training")
    parser.add_argument("--config-file", default="", metavar="FILE", help="path to config file")
    parser.add_argument("--resume", action="store_true", help="resume from OUTPUT_DIR/last_checkpoint")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER, help="modify config options, KEY VALUE pairs")
    args = parser.parse_args()

    if args.config_file:
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    local_rank = init_distributed()
    if local_rank is not None:  # torchrun: one GPU per process
        cfg.MODEL.DEVICE = f"cuda:{local_rank}"
    cfg.freeze()

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    if not is_main_process():  # other processes only report problems
        logger = logging.getLogger("mit_yolo")
        logger.setLevel(logging.WARNING)
        logger.addHandler(logging.StreamHandler())
        seed_all_rng(cfg.SEED + get_rank(), cfg.DETERMINISTIC)
        train(cfg, args.resume, logger)
        torch.distributed.destroy_process_group()
        return
    logger = setup_logger("mit_yolo", cfg.OUTPUT_DIR)  # module loggers mit_yolo.* propagate here
    logger.info(f"Arguments: {args}")
    logger.info(f"Running with config:\n{cfg}")
    with open(os.path.join(cfg.OUTPUT_DIR, "config.yaml"), "w") as f:
        f.write(cfg.dump())

    seed_all_rng(cfg.SEED, cfg.DETERMINISTIC)
    _, val_loader, device = train(cfg, args.resume, logger)
    final_test(cfg, val_loader, device, logger)
    if local_rank is not None:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
