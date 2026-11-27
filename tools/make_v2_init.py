"""
COCO-mapped "v2" initialization from an Objects365 checkpoint: the 80 COCO rows of the final class convolutions
(o2m / o2o, every level) are taken from the 365-way layer with weights/coco_to_obj365.json, all other tensors are
copied unchanged. yolo26s_v2.pth is exactly this transform of yolo26s-objv1-150.pth (checked with --check).

    python tools/make_v2_init.py weights/yolo26m-objv1-150.pth weights/yolo26m_v2.pth
    python tools/make_v2_init.py weights/yolo26s-objv1-150.pth s_v2.pth --check weights/yolo26s_v2.pth
"""

import argparse
import json
import re

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--mapping", default="weights/coco_to_obj365.json")
    parser.add_argument("--check", default="", help="reference weight file that must be identical")
    args = parser.parse_args()
    rows = torch.tensor(json.load(open(args.mapping))["coco_to_obj365"])
    src = torch.load(args.src, map_location="cpu", weights_only=True)
    model = {k: (v[rows] if re.match(r"head\.o2[mo]_cls\.\d+\.2\.(weight|bias)$", k) else v)
             for k, v in src["model"].items()}
    out = {"model": model, "names": [str(i) for i in range(len(rows))], "meta": {"from": args.src}}
    torch.save(out, args.dst)
    print(f"{args.src} -> {args.dst}: {len(model)} tensors, {len(rows)} classes")
    if args.check:
        ref = torch.load(args.check, map_location="cpu", weights_only=True)["model"]
        assert ref.keys() == model.keys()
        bad = [k for k in ref if not torch.equal(ref[k], model[k])]
        print("identical to", args.check if not bad else f"DIFFERS in {len(bad)} tensors: {bad[:4]}")


if __name__ == "__main__":
    main()
