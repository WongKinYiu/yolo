"""
Turn trained weights into deploy weights: the o2o (NMS-free) inference model only, fp32.

    python tools/deploy.py --config-file configs/yolo26s_coco.yaml --weights runs/yolo26s_coco/model_best.pth \
        --output weights/yolo26s_coco.pth
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from mit_yolo.config import cfg
from mit_yolo.deploy import deploy_state_dict


def main():
    parser = argparse.ArgumentParser(description="MIT-YOLO deploy weights")
    parser.add_argument("--config-file", required=True, metavar="FILE")
    parser.add_argument("--weights", required=True, help="trained weight file (model_best.pth)")
    parser.add_argument("--output", required=True)
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    data = torch.load(args.weights, map_location="cpu", weights_only=True)
    sd = deploy_state_dict(cfg, data["model"])
    meta = {k: v for k, v in data.get("meta", {}).items() if k in ("epoch", "metrics")}
    out = {"model": {k: v.float() for k, v in sd.items()}, "names": list(data.get("names", [])), "deploy": True,
           "meta": dict(meta, task=cfg.MODEL.TASK, scale=cfg.MODEL.SCALE, arch=cfg.MODEL.META_ARCHITECTURE)}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save(out, args.output)
    n_in, n_out = sum(v.numel() for v in data["model"].values()), sum(v.numel() for v in sd.values())
    print(f"{args.output}: {len(sd)}/{len(data['model'])} tensors, {n_out:,}/{n_in:,} values kept")


if __name__ == "__main__":
    main()
