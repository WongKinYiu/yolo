"""
Export a model to ONNX (NMS-free o2o head; see mit_yolo/deploy/export.py for the outputs) and check onnxruntime
against PyTorch on the same input.

    pip install onnx onnxruntime
    python tools/export.py --config-file configs/yolo26s_coco.yaml --weights weights/yolo26s_coco.pth

The check compares the exported outputs and, for detection-style tasks, also a second graph without the final
top-k selection (the per-anchor boxes / scores / extras), whose values are continuous in the input.
"""

import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from mit_yolo.config import cfg
from mit_yolo.deploy import ExportModel, load_model


def compare(names, ref, got, atol, px_tol, rtol=1e-4, score_floor=0.05, score_tol=1e-4):
    """max |onnxruntime - pytorch| per output; pass: <= tol + rtol |pytorch| element-wise, tol = px_tol for outputs in
    input pixels (dets, boxes, extra), atol otherwise. dets: the rows scoring above score_floor, each compared with the
    closest row of similar score (near-tied rows may come out in either order)"""
    ok = True
    for n, r, g in zip(names, ref, got):
        tol = px_tol if n in ("dets", "boxes", "extra") else atol
        r = r.numpy()
        assert g.shape == r.shape, (n, g.shape, r.shape)
        note = ""
        if n == "dets":
            err, bad = 0.0, False
            for ri, gi in zip(r, g):  # per image
                for row in ri[ri[:, 4] > score_floor]:
                    near = gi[np.abs(gi[:, 4] - row[4]) < score_tol]
                    diff = np.abs(near - row)
                    j = int(diff.max(-1).argmin()) if len(near) else -1
                    err = max(err, float(diff[j].max()) if j >= 0 else float("inf"))
                    bad |= j < 0 or bool((diff[j] > tol + rtol * np.abs(row)).any())
            note = f" ({int((r[..., 4] > score_floor).sum())} rows > {score_floor})"
        else:
            err = float(np.abs(r - g).max()) if r.size else 0.0
            bad = bool((np.abs(r - g) > tol + rtol * np.abs(r)).any())
        ok &= not bad
        print(f"  {n}: shape {list(g.shape)}  max |onnxruntime - pytorch| = {err:.2e}{note}")
    return ok


def run_check(wrapper, path, images, atol):
    import onnx
    import onnxruntime as ort

    px_tol = max(atol, 5e-5 * images.shape[-1])  # sub-pixel: 0.032 px at 640, 0.051 px at 1024
    onnx.checker.check_model(onnx.load(path))
    with torch.no_grad():
        ref = wrapper(images)
    ref = [ref] if torch.is_tensor(ref) else list(ref)
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"images": images.numpy()})
    return compare(wrapper.output_names, ref, got, atol, px_tol)


def export(wrapper, images, path, opset, dynamic_batch):
    names = wrapper.output_names
    dynamic = {n: {0: "batch"} for n in ["images"] + names} if dynamic_batch else None
    with torch.no_grad():
        torch.onnx.export(wrapper, (images,), path, input_names=["images"], output_names=names,
                          opset_version=opset, dynamic_axes=dynamic, dynamo=False)


def main():
    parser = argparse.ArgumentParser(description="MIT-YOLO ONNX export")
    parser.add_argument("--config-file", required=True, metavar="FILE")
    parser.add_argument("--weights", required=True, help="deploy or trained weight file")
    parser.add_argument("--output", default="", help="default: the weight file with the .onnx suffix")
    parser.add_argument("--imgsz", type=int, default=0, help="input size (default INPUT.SIZE)")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamic-batch", action="store_true")
    parser.add_argument("--no-check", action="store_true", help="skip the onnxruntime vs PyTorch comparison")
    parser.add_argument("--image", default="", help="image for the check (default: random input)")
    parser.add_argument("--atol", type=float, default=1e-2, help="check tolerance (probabilities / logits / metres); pixel outputs: max(atol, 5e-5 x imgsz)")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    size = args.imgsz or cfg.INPUT.SIZE
    output = args.output or os.path.splitext(args.weights)[0] + ".onnx"

    model, _ = load_model(cfg, args.weights, "cpu")
    wrapper = ExportModel(model).eval()
    images = torch.rand(args.batch, 3, size, size, generator=torch.Generator().manual_seed(0))
    if args.image:  # stretched to the export size (RGB, [0, 1])
        import cv2

        img = cv2.resize(cv2.imread(args.image), (size, size), interpolation=cv2.INTER_LINEAR)[..., ::-1]
        images = torch.from_numpy(img.transpose(2, 0, 1).copy()).float().div(255)[None].repeat(args.batch, 1, 1, 1)
    export(wrapper, images, output, args.opset, args.dynamic_batch)
    print(f"wrote {output} (input images {list(images.shape)}, outputs {wrapper.output_names})")
    if args.no_check:
        return
    ok = run_check(wrapper, output, images, args.atol)
    if model.task in ("detect", "segment", "pose", "obb"):
        raw = ExportModel(model, raw=True).eval()
        print("  per-anchor outputs before the top-k:")
        with tempfile.TemporaryDirectory() as d:
            export(raw, images, os.path.join(d, "raw.onnx"), args.opset, False)
            ok &= run_check(raw, os.path.join(d, "raw.onnx"), images, args.atol)
    assert ok, "onnxruntime differs from PyTorch by more than the tolerance"
    print("onnxruntime check passed")


if __name__ == "__main__":
    main()
