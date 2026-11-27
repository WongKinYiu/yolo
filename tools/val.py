"""
Evaluate a model on its task's validation set: deploy weights (the o2o head) or training weights (both head
branches). Detection-style tasks also report the official pycocotools metric with TEST.COCO_EVAL True.

    python tools/val.py --config-file configs/yolo26s_coco.yaml MODEL.WEIGHT weights/yolo26s_coco.pth
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from mit_yolo.config import cfg
from mit_yolo.data.build import make_data_loader
from mit_yolo.engine.inference import inference
from mit_yolo.deploy import load_model
from mit_yolo.utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description="MIT-YOLO evaluation")
    parser.add_argument("--config-file", default="", metavar="FILE", help="path to config file")
    parser.add_argument("--half", action="store_true", help="fp16 inference")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER, help="modify config options, KEY VALUE pairs")
    args = parser.parse_args()
    if args.config_file:
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    output_dir = os.path.join(cfg.OUTPUT_DIR, "inference")
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logger("mit_yolo", output_dir)
    device = torch.device(cfg.MODEL.DEVICE)
    torch.cuda.set_device(device)
    model, _ = load_model(cfg, cfg.MODEL.WEIGHT, device)
    logger.info(f"Evaluating {cfg.MODEL.WEIGHT} (head branches: {', '.join(getattr(model, 'branches', ('-',)))})")
    loader = make_data_loader(cfg, is_train=False)
    ann_file = os.path.join(cfg.DATASETS.ROOT, cfg.DATASETS.TEST_JSON) if cfg.TEST.COCO_EVAL else None
    results = inference(model, loader, device, half=args.half, ann_file=ann_file, output_dir=output_dir)
    logger.info("Results:\n" + json.dumps({k: round(v, 5) for k, v in results.items()}, indent=1))
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
