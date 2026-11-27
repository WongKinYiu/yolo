"""
Task-aligned label assignment.

For every ground truth, anchors are scored by align = cls_score^alpha * IoU^beta among the anchors whose center
lies inside the box (boxes smaller than the middle stride are first enlarged to that size so tiny objects still
receive anchors). The top-k anchors per ground truth are positives; an anchor claimed by several ground truths
goes to the one with the highest IoU. With topk2 < topk only the best topk2 anchors per ground truth are kept
(used for the one-to-one branch). Classification targets are soft: one-hot * align normalized so that each
ground truth's best anchor receives that ground truth's max IoU.
"""

import torch
from torch import nn

from mit_yolo.utils.box_ops import complete_box_iou
from mit_yolo.utils.obb_ops import probiou, xywhr2corners


class TaskAlignedAssigner(nn.Module):
    def __init__(self, topk=10, num_classes=80, alpha=0.5, beta=6.0, strides=(8, 16, 32), topk2=None, eps=1e-9):
        super().__init__()
        self.topk, self.topk2 = topk, topk2 or topk  # topk2: positives kept per object after the conflicts
        self.num_classes, self.alpha, self.beta, self.eps = num_classes, alpha, beta, eps
        self.min_size = strides[min(1, len(strides) - 1)]  # the middle stride (or the only one)

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        # in:  pd_scores (B, A, C) sigmoid scores, pd_bboxes (B, A, 4) xyxy pixels, anc_points (A, 2) pixels,
        #      gt_labels (B, M, 1), gt_bboxes (B, M, 4) xyxy pixels, mask_gt (B, M, 1) real (not padding) objects
        # out: target_bboxes (B, A, 4), target_scores (B, A, C), fg_mask (B, A) bool, target_gt_idx (B, A)
        num_gt = gt_bboxes.shape[1]
        if num_gt == 0:  # no object in the whole batch: everything is background
            gt_idx = pd_scores.new_zeros(pd_scores.shape[:2], dtype=torch.long)
            return torch.zeros_like(pd_bboxes), torch.zeros_like(pd_scores), gt_idx.bool(), gt_idx
        mask_in = self._anchors_in_boxes(anc_points, gt_bboxes, mask_gt)
        align, overlaps = self._alignment(pd_scores, pd_bboxes, gt_labels, gt_bboxes, (mask_in * mask_gt).bool())
        mask_pos = self._topk(align, mask_gt) * mask_in * mask_gt.bool()
        mask_pos = self._resolve_conflicts(mask_pos, overlaps, align)
        fg_mask, target_gt_idx = mask_pos.max(-2)
        target_bboxes, target_scores = self._targets(gt_labels, gt_bboxes, target_gt_idx, fg_mask)
        align *= mask_pos
        overlaps *= mask_pos
        norm = (align * overlaps.amax(-1, keepdim=True) / (align.amax(-1, keepdim=True) + self.eps)).amax(-2)
        target_scores = target_scores * norm.unsqueeze(-1)
        return target_bboxes, target_scores, fg_mask.bool(), target_gt_idx

    def _anchors_in_boxes(self, anc_points, gt_bboxes, mask_gt):
        """(B, M, A) anchor centers strictly inside their object's box, the box first grown (about its center) to
        min_size along each side shorter than that"""
        lo, hi = gt_bboxes[..., :2], gt_bboxes[..., 2:]
        center, size = (lo + hi) / 2, hi - lo
        grow = (size < self.min_size) & mask_gt.bool()
        half = torch.where(grow, size.new_tensor(float(self.min_size)), size) / 2
        lo, hi = (center - half)[:, :, None], (center + half)[:, :, None]  # (B, M, 1, 2)
        return ((anc_points - lo > self.eps) & (hi - anc_points > self.eps)).all(-1)

    def _alignment(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, candidates):
        bs, num_gt, num_anchors = candidates.shape
        b, g, a = candidates.nonzero(as_tuple=True)
        iou = self._overlap(gt_bboxes[b, g], pd_bboxes[b, a])
        values = pd_scores[b, a, gt_labels[b, g, 0].long()].pow(self.alpha) * iou.pow(self.beta)
        overlaps = torch.zeros((bs, num_gt, num_anchors), dtype=pd_bboxes.dtype, device=pd_bboxes.device)
        align = torch.zeros((bs, num_gt, num_anchors), dtype=values.dtype, device=pd_scores.device)
        overlaps[b, g, a] = iou
        align[b, g, a] = values
        return align, overlaps

    @staticmethod
    def _overlap(gt_bboxes, pd_bboxes):
        """(n, 4) x (n, 4) -> (n,) element-wise overlaps >= 0"""
        return complete_box_iou(gt_bboxes, pd_bboxes).squeeze(-1).clamp_(0)

    def _topk(self, align, mask_gt):
        idx = torch.topk(align, self.topk, dim=-1, largest=True).indices
        idx.masked_fill_(~mask_gt.expand(-1, -1, self.topk).bool(), 0)
        count = torch.zeros(align.shape, dtype=torch.int8, device=align.device)
        count.scatter_add_(-1, idx, torch.ones_like(idx, dtype=torch.int8))
        count.masked_fill_(count > 1, 0)
        return count

    def _resolve_conflicts(self, mask_pos, overlaps, align):
        """an anchor claimed by several objects stays with the one it overlaps most; then (topk2 < topk) only each
        object's topk2 best anchors by align survive"""
        shared = mask_pos.sum(-2, keepdim=True) > 1  # (B, 1, A)
        owner = torch.max(overlaps, 1, keepdim=True).indices
        mask_pos = torch.where(shared, torch.zeros_like(mask_pos).scatter_(1, owner, 1), mask_pos)
        if self.topk2 != self.topk:
            best = torch.topk(align * mask_pos, self.topk2, dim=-1, largest=True).indices
            mask_pos = mask_pos * torch.zeros_like(mask_pos).scatter_(-1, best, 1)
        return mask_pos

    def _targets(self, gt_labels, gt_bboxes, target_gt_idx, fg_mask):
        """per anchor: the box of its object and a one-hot (int8) class row, zero for background anchors"""
        labels = gt_labels.long().squeeze(-1).gather(1, target_gt_idx).clamp_(0)  # (B, A)
        index = target_gt_idx.unsqueeze(-1).expand(-1, -1, gt_bboxes.shape[-1])
        bboxes = gt_bboxes.gather(1, index)
        onehot = labels.new_zeros((*labels.shape, self.num_classes), dtype=torch.int8)
        onehot.scatter_(-1, labels.unsqueeze(-1), 1)
        return bboxes, onehot * fg_mask.unsqueeze(-1).gt(0)


class RotatedTaskAlignedAssigner(TaskAlignedAssigner):
    """Task-aligned assignment of oriented boxes (xywhr pixels, ultralytics RotatedTaskAlignedAssigner): candidates
    are the anchors inside the rotated box (sides below the middle stride enlarged to it), overlap = ProbIoU."""

    @staticmethod
    def _overlap(gt_bboxes, pd_bboxes):
        return probiou(gt_bboxes, pd_bboxes).squeeze(-1).clamp_(0)

    def _anchors_in_boxes(self, anc_points, gt_bboxes, mask_gt):
        boxes = gt_bboxes.clone()
        small = (boxes[..., 2:4] < self.min_size) & mask_gt.bool()
        boxes[..., 2:4] = torch.where(small, torch.tensor(float(self.min_size), dtype=boxes.dtype, device=boxes.device),
                                      boxes[..., 2:4])
        a, b, _, d = xywhr2corners(boxes).split(1, dim=-2)  # (B, M, 1, 2)
        ab, ad = b - a, d - a
        apx, apy = anc_points[:, 0] - a[..., 0], anc_points[:, 1] - a[..., 1]
        ap_ab, ap_ad = apx * ab[..., 0] + apy * ab[..., 1], apx * ad[..., 0] + apy * ad[..., 1]
        return (ap_ab >= 0) & (ap_ab <= (ab * ab).sum(-1)) & (ap_ad >= 0) & (ap_ad <= (ad * ad).sum(-1))
