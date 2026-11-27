"""Turn head outputs into detections: NMS for the o2m branch, plain top-k for the NMS-free o2o branch.
Per-anchor extras of the task heads (head.extra: instance segmentation mask coefficients, pose keypoints) are appended
to their detections' columns. rotated=True (oriented boxes, the angle is the extra column): o2m uses class-aware
Fast-NMS with ProbIoU (ultralytics non_max_suppression(rotated=True))."""

import torch
import torchvision
from torch import nn

from mit_yolo.utils.obb_ops import rotated_fast_nms


class PostProcessor(nn.Module):
    def __init__(self, score_thresh=0.001, nms_thresh=0.7, detections_per_img=300, max_candidates=30000,
                 class_offset=7680, rotated=False):
        super().__init__()
        self.rotated = rotated
        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.detections_per_img = detections_per_img
        self.max_candidates = max_candidates
        self.class_offset = class_offset

    def nms(self, boxes, scores, extra=None):
        """multi-label, class-aware NMS for one image -> (n, 6 + K) [x1, y1, x2, y2, score, class, extra (K)]"""
        i, j = torch.where(scores > self.score_thresh)
        dets = torch.cat((boxes[i], scores[i, j, None], j[:, None].float(), *([] if extra is None else [extra[i]])), 1)
        if dets.shape[0] > self.max_candidates:
            dets = dets[dets[:, 4].argsort(descending=True)[: self.max_candidates]]
        if self.rotated:  # xywh + theta (last column); the class offset shifts the centers
            rboxes = torch.cat((dets[:, :2] + dets[:, 5:6] * self.class_offset, dets[:, 2:4], dets[:, -1:]), 1)
            keep = rotated_fast_nms(rboxes, dets[:, 4], self.nms_thresh)
        else:
            keep = torchvision.ops.nms(dets[:, :4] + dets[:, 5:6] * self.class_offset, dets[:, 4], self.nms_thresh)
        return dets[keep[: self.detections_per_img]]

    def topk(self, boxes, scores, extra=None):
        """NMS-free: best k anchors, then best k (anchor, class) pairs among them -> (B, k, 6 + K)"""
        num_classes = scores.shape[-1]
        k = min(self.detections_per_img, scores.shape[1])
        idx = scores.amax(-1).topk(k, dim=1).indices
        scores = scores.gather(1, idx[..., None].expand(-1, -1, num_classes))
        boxes = boxes.gather(1, idx[..., None].expand(-1, -1, 4))
        conf, flat = scores.flatten(1).topk(k, dim=1)
        boxes = boxes.gather(1, (flat // num_classes)[..., None].expand(-1, -1, 4))
        out = [boxes, conf[..., None], (flat % num_classes)[..., None].float()]
        if extra is not None:
            extra = extra.gather(1, idx[..., None].expand(-1, -1, extra.shape[-1]))
            out.append(extra.gather(1, (flat // num_classes)[..., None].expand(-1, -1, extra.shape[-1])).to(boxes.dtype))
        return torch.cat(out, -1)

    @torch.no_grad()
    def forward(self, head, outputs, branch="o2m"):
        boxes, scores = head.decode(outputs[branch])
        extra = head.extra(outputs[branch])
        if branch == "o2m":
            return [self.nms(b.float(), s.float(), None if extra is None else e) for b, s, e in
                    zip(boxes, scores, extra if extra is not None else [None] * len(boxes))]
        dets = self.topk(boxes, scores, extra).float()
        return [d[d[:, 4] > self.score_thresh] for d in dets]
