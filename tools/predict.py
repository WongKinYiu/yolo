"""
Run a model on images (a file, a folder or a .txt image list), any task, with deploy or training weights
(the NMS-free o2o head). Writes visualizations and, for detection / segmentation / pose, a COCO-format json.

    python tools/predict.py --config-file configs/yolo26s_coco.yaml --weights weights/yolo26s_coco.pth \
        --input assets/ --output runs/predict
    python tools/predict.py --config-file configs/yolo26s_coco.yaml --weights weights/yolo26s_coco.pth \
        --input ../datasets/coco/test-dev2017.txt --json --no-vis --score-thresh 0.001   # test-dev submission
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from mit_yolo.config import cfg
from mit_yolo.data.datasets.coco import IMG_FORMATS
from mit_yolo.deploy import load_model
from mit_yolo.evaluation.coco_eval import detections_to_coco_json, keypoints_to_original


def list_images(path):
    if os.path.isdir(path):
        files = glob.glob(os.path.join(path, "**", "*.*"), recursive=True)
    elif path.endswith(".txt"):
        root = os.path.dirname(os.path.abspath(path))
        with open(path) as f:
            files = [os.path.join(root, x.strip()[2:]) if x.strip().startswith("./") else x.strip() for x in f if x.strip()]
    else:
        files = [path]
    return sorted(f for f in files if f.rpartition(".")[-1].lower() in IMG_FORMATS)


def letterbox(img, size, stride=32):
    """long side -> size, each side padded to a multiple of stride (the validation letterbox); BGR -> RGB tensor"""
    h0, w0 = img.shape[:2]
    g = size / max(h0, w0)
    new_unpad = (round(w0 * g), round(h0 * g))
    new_h, new_w = int(np.ceil(h0 * g / stride) * stride), int(np.ceil(w0 * g / stride) * stride)
    dw, dh = (new_w - new_unpad[0]) / 2, (new_h - new_unpad[1]) / 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR) if (w0, h0) != new_unpad else img
    top, bottom, left, right = round(dh - 0.1), round(dh + 0.1), round(dw - 0.1), round(dw + 0.1)
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return to_tensor(img), ((g, g), (left, top))


def to_tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)[::-1]))[None]


def center_crop(img, size):
    """classification: shorter side -> size, center size x size crop"""
    h, w = img.shape[:2]
    g = size / min(h, w)
    img = cv2.resize(img, (max(size, round(w * g)), max(size, round(h * g))), interpolation=cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    top, left = (h - size) // 2, (w - size) // 2
    return to_tensor(img[top:top + size, left:left + size])


def color(c):
    return tuple(int(v) for v in np.random.default_rng(int(c)).integers(64, 255, 3))


def unletterbox(xy, ratio_pad, shape):
    """input pixels -> original image pixels (x, y pairs in the last dimension)"""
    g, (left, top) = ratio_pad[0][0], ratio_pad[1]
    xy = xy.clone()
    xy[..., 0::2] = ((xy[..., 0::2] - left) / g).clamp(0, shape[1])
    xy[..., 1::2] = ((xy[..., 1::2] - top) / g).clamp(0, shape[0])
    return xy


def label(img, text, p, c):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (p[0], p[1] - th - 4), (p[0] + tw, p[1]), c, -1)
    cv2.putText(img, text, (p[0], p[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def draw_dets(img, dets, names, task, ratio_pad, masks=None):
    if masks is not None:  # (n, H, W) bool at the original size
        for m, d in zip(masks, dets):
            img[m] = (0.5 * img[m] + 0.5 * np.array(color(d[5]))).astype(np.uint8)
    for d in dets:
        c, text = color(d[5]), f"{names[int(d[5])] if int(d[5]) < len(names) else int(d[5])} {d[4]:.2f}"
        if task == "obb":  # x, y, w, h, score, class, theta (input pixels) -> polygon in the original image
            rect = ((float(d[0]), float(d[1])), (float(d[2]), float(d[3])), float(np.degrees(d[6])))
            pts = unletterbox(torch.from_numpy(cv2.boxPoints(rect)).reshape(1, 8), ratio_pad, img.shape)
            pts = pts.reshape(4, 2).numpy().astype(np.int32)
            cv2.polylines(img, [pts], True, c, 2)
            label(img, text, tuple(pts[0]), c)
            continue
        x1, y1, x2, y2 = unletterbox(d[None, :4], ratio_pad, img.shape)[0].int().tolist()
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        label(img, text, (x1, y1), c)
        if task == "pose":
            k = d[6:].reshape(-1, 3)
            xy = unletterbox(k[:, :2].reshape(1, -1), ratio_pad, img.shape).reshape(-1, 2)
            for (x, y), v in zip(xy.tolist(), k[:, 2].tolist()):
                if v > 0.5:
                    cv2.circle(img, (int(x), int(y)), 3, c, -1)
    return img


def decode_masks(dets, proto, input_hw, ori_shape, ratio_pad):
    c, mh, mw = proto.shape
    logits = (dets[:, 6:].float() @ proto.float().view(c, -1)).view(-1, mh, mw)
    masks = (F.interpolate(logits[None], input_hw, mode="bilinear")[0] > 0).float()
    x1, y1, x2, y2 = torch.chunk(dets[:, :4, None], 4, 1)
    cols = torch.arange(input_hw[1], device=masks.device)[None, None, :]
    rows = torch.arange(input_hw[0], device=masks.device)[None, :, None]
    masks = masks * ((cols >= x1) * (cols < x2) * (rows >= y1) * (rows < y2))
    (g, _), (left, top) = ratio_pad
    top, left = round(top - 0.1), round(left - 0.1)
    masks = masks[:, top:top + round(ori_shape[0] * g), left:left + round(ori_shape[1] * g)]
    return F.interpolate(masks[None], tuple(ori_shape), mode="bilinear")[0].gt(0.5).cpu().numpy()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="MIT-YOLO prediction")
    parser.add_argument("--config-file", required=True, metavar="FILE")
    parser.add_argument("--weights", required=True, help="deploy or trained weight file")
    parser.add_argument("--input", required=True, help="image, folder, or .txt image list")
    parser.add_argument("--output", default="runs/predict")
    parser.add_argument("--score-thresh", type=float, default=0.25)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="write COCO-format detections.json (detect / segment / pose)")
    parser.add_argument("--no-vis", action="store_true", help="do not write visualizations")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.defrost()
    cfg.TEST.SCORE_THRESH = args.score_thresh
    cfg.freeze()

    os.makedirs(args.output, exist_ok=True)
    device = torch.device(cfg.MODEL.DEVICE if torch.cuda.is_available() else "cpu")
    model, data = load_model(cfg, args.weights, device)
    names, task, size = data.get("names", []), cfg.MODEL.TASK, cfg.INPUT.SIZE
    files = list_images(args.input)
    files = files[: args.max_images] if args.max_images else files
    results, lines = [], []
    for n, path in enumerate(files, 1):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        out_path = os.path.join(args.output, os.path.basename(path))
        if task == "classify":
            probs = model(center_crop(img, size).to(device).float() / 255).softmax(-1)[0]
            top = probs.topk(min(5, len(probs)))
            lines.append(f"{path}\t" + "  ".join(f"{names[i] if i < len(names) else i} {p:.3f}"
                                                for p, i in zip(top.values.tolist(), top.indices.tolist())))
            continue
        if task == "depth":  # stretched to size x size like the validation images
            x = to_tensor(cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR))
            depth = model(x.to(device).float() / 255)[0, 0]
            depth = cv2.resize(depth.float().cpu().numpy(), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            np.save(os.path.splitext(out_path)[0] + "_depth.npy", depth)
            if not args.no_vis:
                vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                cv2.imwrite(out_path, cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO))
            continue
        tensor, ratio_pad = letterbox(img, size)
        x = tensor.to(device).float() / 255
        if task == "semantic":
            logits = F.interpolate(model(x).float(), x.shape[2:], mode="bilinear")[0]
            (g, _), (left, top) = ratio_pad
            top, left = round(top - 0.1), round(left - 0.1)
            logits = logits[:, top:top + round(img.shape[0] * g), left:left + round(img.shape[1] * g)]
            seg = F.interpolate(logits[None], img.shape[:2], mode="bilinear")[0].argmax(0).cpu().numpy()
            cv2.imwrite(os.path.splitext(out_path)[0] + "_label.png", seg.astype(np.uint8))
            if not args.no_vis:
                palette = np.array([color(i) for i in range(int(seg.max()) + 1)], np.uint8)
                cv2.imwrite(out_path, (0.5 * img + 0.5 * palette[seg]).astype(np.uint8))
            continue
        outputs = model(x, branches=("o2o",))
        dets = outputs["o2o"][0]
        if args.json and len(dets) and task in ("detect", "segment", "pose"):
            js = detections_to_coco_json(dets, path, img.shape[:2], ratio_pad)
            if task == "pose":
                kpts = dets[:, 6:].reshape(len(dets), -1, 3)
                for j, kp in zip(js, keypoints_to_original(kpts, img.shape[:2], ratio_pad).flatten(1).tolist()):
                    j["keypoints"] = kp
            results += js
        if not args.no_vis:
            masks = decode_masks(dets, outputs["proto"][0], x.shape[2:], img.shape[:2], ratio_pad) \
                if task == "segment" and len(dets) else None
            cv2.imwrite(out_path, draw_dets(img, dets.cpu(), names, task, ratio_pad, masks))
        if n % 100 == 0 or n == len(files):
            print(f"{n}/{len(files)} images", flush=True)
    if lines:
        with open(os.path.join(args.output, "predictions.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        print("\n".join(lines[:10]))
    if args.json and task in ("detect", "segment", "pose"):
        with open(os.path.join(args.output, "detections.json"), "w") as f:
            json.dump(results, f)
        print(f"wrote {len(results)} detections to {os.path.join(args.output, 'detections.json')}")


if __name__ == "__main__":
    main()
