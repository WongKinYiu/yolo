import json
import logging
import os
import time

import torch

from mit_yolo.data.build import to_device
from mit_yolo.evaluation.coco_eval import DetectionAP, detections_to_coco_json, evaluate_coco_json, keypoint_oks, \
    keypoints_to_original, masks_to_rle
from mit_yolo.modeling.loss import OKS_SIGMA
from mit_yolo.utils.box_ops import xywh2xyxy
from mit_yolo.utils.obb_ops import batch_probiou


@torch.no_grad()
def inference(model, data_loader, device, half=False, ann_file=None, output_dir=None, branches=None):
    """
    Run the model over the test set and evaluate each head branch (default: all branches of the model, i.e. o2m and
    o2o for a training model, o2o for a deploy model).
    half=True mirrors in-training validation (fp16 inputs under autocast); final evaluation uses fp32.
    """
    logger = logging.getLogger("mit_yolo.inference")
    model.eval()
    if getattr(model, "task", "detect") in ("semantic", "depth"):
        return dense_inference(model, data_loader, device, half)
    if getattr(model, "task", "detect") == "classify":
        return classify_inference(model, data_loader, device, half)
    branches = tuple(branches or model.branches)
    meters = {b: DetectionAP() for b in branches}
    pose = getattr(model, "task", "detect") == "pose"
    obb = getattr(model, "task", "detect") == "obb"  # AP with ProbIoU matching (ultralytics OBBValidator)
    pose_meters = {b: DetectionAP() for b in branches} if pose else {}
    json_results = {b: [] for b in branches}
    start = time.time()
    for batch in data_loader:
        batch = to_device(batch, device)
        images = (batch["img"].half() if half else batch["img"].float()) / 255
        with torch.autocast("cuda", enabled=half):
            outputs = model(images, branches=branches)
        h, w = images.shape[2:]
        scale = torch.tensor([w, h, w, h], device=device)
        for i in range(images.shape[0]):
            m = batch["batch_idx"] == i
            gt_cls, gt_boxes = batch["cls"][m].squeeze(-1), xywh2xyxy(batch["bboxes"][m]) * scale
            if pose:
                gt_kpts = batch["keypoints"][m].float() * torch.tensor([w, h, 1], device=device)
            if obb:
                gt_rboxes = batch["rboxes"][m].float() * torch.tensor([w, h, w, h, 1], device=device)
            for b in branches:
                dets = outputs[b][i]
                if obb:  # dets: x, y, w, h, score, class, theta
                    iou = batch_probiou(gt_rboxes, torch.cat((dets[:, :4], dets[:, 6:7]), 1).float()) \
                        if len(gt_rboxes) and len(dets) else None
                    meters[b].update(dets, gt_boxes, gt_cls, iou)
                    continue
                meters[b].update(dets, gt_boxes, gt_cls)
                if pose:
                    kpts = dets[:, 6:].reshape(len(dets), (dets.shape[1] - 6) // 3, 3)
                    oks = keypoint_oks(gt_kpts, kpts, gt_boxes, OKS_SIGMA) if len(gt_kpts) and len(dets) else None
                    pose_meters[b].update(dets, gt_boxes, gt_cls, oks)
                if ann_file and len(dets):
                    js = detections_to_coco_json(dets, batch["im_file"][i], batch["ori_shape"][i], batch["ratio_pad"][i])
                    if pose:
                        k = keypoints_to_original(kpts, batch["ori_shape"][i], batch["ratio_pad"][i])
                        for j, kp in zip(js, k.flatten(1).tolist()):
                            j["keypoints"] = kp
                    if "proto" in outputs:  # instance segmentation
                        for j, rle in zip(js, masks_to_rle(dets, outputs["proto"][i], (h, w), batch["ori_shape"][i],
                                                           batch["ratio_pad"][i])):
                            j["segmentation"] = rle
                    json_results[b] += js
    results = {}
    for b in branches:
        results.update({f"{b}/{k}": float(v) for k, v in meters[b].summarize().items()})
        if pose:
            results.update({f"{b}/pose_{k}": float(v) for k, v in pose_meters[b].summarize().items()})
        if ann_file:
            if output_dir:
                with open(os.path.join(output_dir, f"coco_{b}_results.json"), "w") as f:
                    json.dump(json_results[b], f)
            image_ids = [int(os.path.splitext(os.path.basename(a["im_file"]))[0]) for a in data_loader.dataset.annotations]
            # checked before the bbox evaluation: pycocotools' loadRes adds box polygons as "segmentation" in place
            has_masks = bool(json_results[b]) and "segmentation" in json_results[b][0]
            has_kpts = bool(json_results[b]) and "keypoints" in json_results[b][0]
            logger.info(f"COCO bbox evaluation, {b} branch:")
            results.update({f"{b}/coco_{k}": v for k, v in evaluate_coco_json(json_results[b], ann_file, image_ids).items()})
            if has_masks:
                logger.info(f"COCO segm evaluation, {b} branch:")
                results.update({f"{b}/coco_mask_{k}": v for k, v in
                                evaluate_coco_json(json_results[b], ann_file, image_ids, "segm").items()})
            if has_kpts:
                logger.info(f"COCO keypoints evaluation, {b} branch:")
                results.update({f"{b}/coco_kpt_{k}": v for k, v in
                                evaluate_coco_json(json_results[b], ann_file, image_ids, "keypoints").items()})
    results["time"] = time.time() - start
    return results


@torch.no_grad()
def classify_inference(model, data_loader, device, half=False):
    """top-1 / top-5 accuracy and the cross entropy over the test set (ultralytics ClassificationValidator)"""
    import torch.nn.functional as F

    correct, loss, n = torch.zeros(2, device=device, dtype=torch.float64), 0.0, 0
    start = time.time()
    for batch in data_loader:
        batch = to_device(batch, device)
        images = (batch["img"].half() if half else batch["img"].float()) / 255
        with torch.autocast("cuda", enabled=half):
            logits = model(images).float()
        target = batch["cls"].view(-1)
        top5 = logits.topk(5, 1).indices
        correct[0] += (top5[:, 0] == target).sum()
        correct[1] += (top5 == target[:, None]).any(1).sum()
        loss += float(F.cross_entropy(logits, target, reduction="sum"))
        n += len(target)
    top1, top5 = (correct / max(n, 1)).tolist()
    return {"top1": top1, "top5": top5, "loss": loss / max(n, 1), "time": time.time() - start}


@torch.no_grad()
def dense_inference(model, data_loader, device, half=False):
    """semantic segmentation (mIoU) / depth (delta1, abs_rel, rmse) over the test set; see evaluation/dense_eval.py"""
    from mit_yolo.evaluation.dense_eval import DepthEval, SemanticEval

    cfg_nc = model.head.classifier[-1].out_channels if model.task == "semantic" else 0
    meter = SemanticEval(cfg_nc) if model.task == "semantic" else DepthEval(getattr(model, "max_depth", 100.0))
    start = time.time()
    for batch in data_loader:
        batch = to_device(batch, device)
        images = (batch["img"].half() if half else batch["img"].float()) / 255
        with torch.autocast("cuda", enabled=half):
            out = model(images)
        meter.update(out, batch["dense"])
    results = meter.summarize()
    results["time"] = time.time() - start
    return results
