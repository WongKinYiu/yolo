"""
COCO-style metrics:
  * DetectionAP: fast in-loop mAP (greedy matching at IoU 0.50:0.95, 101-point interpolated AP over the classes
    present in the ground truth). Used for model selection during training.
  * evaluate_coco_json: the official pycocotools bbox (or segm) metric on instances_val2017.json.
  * masks_to_rle: instance masks of detections with mask coefficients, decoded like ultralytics' COCO json export
    (the official instance segmentation numbers).
  * keypoint_oks / keypoints_to_original: pose. The in-loop pose AP is DetectionAP on OKS instead of box IoU
    (ultralytics kpt_iou: area = GT box area x 0.53); the official numbers are pycocotools "keypoints" on
    person_keypoints_val2017.json.
"""

import contextlib
import io
import logging
import os

import numpy as np
import torch

from mit_yolo.data.datasets.coco import CONTIGUOUS_TO_COCO_ID
from mit_yolo.utils.box_ops import box_iou

logger = logging.getLogger(__name__)


class DetectionAP:
    def __init__(self):
        self.iou_thresholds = np.linspace(0.5, 0.95, 10)
        self.stats = []

    def match(self, pred_cls, gt_cls, iou):
        thr = self.iou_thresholds
        correct = np.zeros((pred_cls.shape[0], len(thr)), dtype=bool)
        iou = (iou * (gt_cls[:, None] == pred_cls)).cpu().numpy()
        matched = np.zeros((iou.shape[0], len(thr)), dtype=bool)
        cols = np.arange(len(thr))
        for j in np.flatnonzero((iou >= thr.min()).any(0)):  # predictions arrive sorted by score
            free_iou = np.where(matched, 0, iou[:, j, None])  # (n_gt, n_thr): GTs already taken at a threshold -> 0
            best = free_iou.argmax(0)
            correct[j] = free_iou[best, cols] >= thr
            matched[best, cols] |= correct[j]
        return correct

    def update(self, dets, gt_boxes, gt_cls, iou=None):
        """iou (n_gt, n_det): a similarity other than the box IoU (e.g. keypoint OKS)"""
        if len(gt_cls) and len(dets):
            tp = self.match(dets[:, 5], gt_cls, box_iou(gt_boxes, dets[:, :4]) if iou is None else iou)
        else:
            tp = np.zeros((len(dets), len(self.iou_thresholds)), dtype=bool)
        self.stats.append((tp, dets[:, 4].cpu().numpy(), dets[:, 5].cpu().numpy(), gt_cls.cpu().numpy()))

    @staticmethod
    def _ap(recall, precision):
        """COCO 101-point interpolated AP: the precision envelope (running max from high recall down) sampled on a
        uniform recall grid, integrated with the trapezoid rule"""
        r = np.r_[0.0, recall, recall[-1] if len(recall) else 1.0, 1.0]
        envelope = np.maximum.accumulate(np.r_[1.0, precision, 0.0, 0.0][::-1])[::-1]
        grid = np.linspace(0, 1, 101)
        return np.trapezoid(np.interp(grid, r, envelope), grid)

    def summarize(self, eps=1e-16):
        tp, conf, pred_cls, gt_cls = (np.concatenate(x, 0) for x in zip(*self.stats))
        order = np.argsort(-conf)
        tp, conf, pred_cls = tp[order], conf[order], pred_cls[order]
        classes, num_gt = np.unique(gt_cls, return_counts=True)
        grid = -np.linspace(0, 1, 1000)  # confidence grid, negated: np.interp wants increasing x
        ap = np.zeros((len(classes), tp.shape[1]))
        p_curve, r_curve = np.zeros((len(classes), 1000)), np.zeros((len(classes), 1000))
        for ci, (c, n_gt) in enumerate(zip(classes, num_gt)):
            sel = pred_cls == c
            if not sel.any():
                continue
            hits = tp[sel]
            tpc, fpc = hits.cumsum(0), (1 - hits).cumsum(0)
            recall, precision = tpc / (n_gt + eps), tpc / (tpc + fpc)
            neg_conf = -conf[sel]
            r_curve[ci] = np.interp(grid, neg_conf, recall[:, 0], left=0)
            p_curve[ci] = np.interp(grid, neg_conf, precision[:, 0], left=1)
            ap[ci] = [self._ap(recall[:, t], precision[:, t]) for t in range(tp.shape[1])]
        f1 = (2 * p_curve * r_curve / (p_curve + r_curve + eps)).mean(0)
        nf = round(len(f1) * 0.1 * 2) // 2 + 1
        f1 = np.convolve(np.concatenate((np.full(nf // 2, f1[0]), f1, np.full(nf // 2, f1[-1]))), np.ones(nf) / nf, "valid")
        k = f1.argmax()
        return {"P": p_curve[:, k].mean(), "R": r_curve[:, k].mean(), "mAP50": ap[:, 0].mean(), "mAP50-95": ap.mean()}


def to_original_coordinates(boxes, ori_shape, ratio_pad):
    (gain_h, gain_w), (left, top) = ratio_pad
    boxes = boxes.clone()
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / gain_w).clamp(0, ori_shape[1])
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / gain_h).clamp(0, ori_shape[0])
    return boxes


def detections_to_coco_json(dets, im_file, ori_shape, ratio_pad):
    stem = os.path.splitext(os.path.basename(im_file))[0]
    boxes = to_original_coordinates(dets[:, :4], ori_shape, ratio_pad)
    boxes[:, 2:] -= boxes[:, :2]
    return [{"image_id": int(stem) if stem.isnumeric() else stem, "category_id": CONTIGUOUS_TO_COCO_ID[int(c)],
             "bbox": [round(v, 3) for v in b], "score": round(s, 5)}
            for b, s, c in zip(boxes.tolist(), dets[:, 4].tolist(), dets[:, 5].tolist())]


def keypoint_oks(gt_kpts, pred_kpts, gt_boxes, sigma):
    """(n_gt, n_det) object keypoint similarity over the labelled GT keypoints (v != 0), area = box area x 0.53"""
    wh = gt_boxes[:, 2:] - gt_boxes[:, :2]
    area = wh[:, 0] * wh[:, 1] * 0.53
    gap = gt_kpts[:, None, :, :2] - pred_kpts[None, ..., :2]  # (n_gt, n_det, K, 2)
    d2 = gap[..., 0].pow(2) + gap[..., 1].pow(2)
    k = torch.tensor(sigma, device=gt_kpts.device, dtype=gt_kpts.dtype)
    # COCO: exp(-d^2 / (2 s^2 k^2)) with s^2 the object area and k = 2 sigma
    spread = (2 * k).pow(2) * (area[:, None, None] + 1e-7) * 2
    labelled = gt_kpts[..., 2] != 0  # (n_gt, K)
    hit = torch.exp(-(d2 / spread)) * labelled[:, None]
    return hit.sum(-1) / (labelled.sum(-1, keepdim=True) + 1e-7)


def keypoints_to_original(kpts, ori_shape, ratio_pad):
    """(n, K, 3) keypoints in input pixels -> original image pixels (clipped), visibility unchanged"""
    (gain_h, gain_w), (left, top) = ratio_pad
    kpts = kpts.clone()
    kpts[..., 0] = ((kpts[..., 0] - left) / gain_w).clamp(0, ori_shape[1])
    kpts[..., 1] = ((kpts[..., 1] - top) / gain_h).clamp(0, ori_shape[0])
    return kpts


def masks_to_rle(dets, proto, input_hw, ori_shape, ratio_pad):
    """ultralytics process_mask_native + scale_masks: coefficients (dets[:, 6:]) @ prototypes, bilinear to the input
    size, > 0, cropped to the box (input pixels); then the letterbox region bilinearly resized to the original image
    and truncated to uint8 (only fully covered pixels stay); compressed RLE per detection"""
    import numpy as np
    import torch.nn.functional as F
    from pycocotools import mask as mask_utils

    if not len(dets):
        return []
    c, mh, mw = proto.shape
    logits = (dets[:, 6:].float() @ proto.float().view(c, -1)).view(-1, mh, mw)
    h, w = input_hw
    masks = (F.interpolate(logits[None], (h, w), mode="bilinear")[0] > 0).float()
    x1, y1, x2, y2 = torch.chunk(dets[:, :4, None], 4, 1)
    cols = torch.arange(w, device=masks.device, dtype=x1.dtype)[None, None, :]
    rows = torch.arange(h, device=masks.device, dtype=x1.dtype)[None, :, None]
    masks = masks * ((cols >= x1) * (cols < x2) * (rows >= y1) * (rows < y2))
    (gain_h, gain_w), (left, top) = ratio_pad
    top, left = round(top - 0.1), round(left - 0.1)
    bottom, right = top + round(ori_shape[0] * gain_h), left + round(ori_shape[1] * gain_w)
    masks = F.interpolate(masks[None, :, top:bottom, left:right], tuple(ori_shape), mode="bilinear")[0].byte()
    rles = mask_utils.encode(np.asfortranarray(masks.permute(1, 2, 0).cpu().numpy()))
    for r in rles:
        r["counts"] = r["counts"].decode("utf-8")
    return rles


def evaluate_coco_json(results, ann_file, image_ids, iou_type="bbox"):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(ann_file)
        coco_dt = coco_gt.loadRes(results)
        ev = COCOeval(coco_gt, coco_dt, iou_type)
        ev.params.imgIds = image_ids
        ev.evaluate()
        ev.accumulate()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ev.summarize()
    logger.info("\n" + out.getvalue())
    names = ("AP", "AP50", "AP75", "APm", "APl") if iou_type == "keypoints" else ("AP", "AP50", "AP75", "APs", "APm", "APl")
    return dict(zip(names, ev.stats[:len(names)].tolist()))
