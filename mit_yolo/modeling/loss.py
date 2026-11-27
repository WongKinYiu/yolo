"""
Detection loss for one head branch: BCE classification against task-aligned soft targets, CIoU box loss and an
L1 loss on box distances normalized by the image size, each weighted by the assigned target score. The task losses
(instance segmentation masks, pose keypoints, oriented boxes) and the optional training signals are added on top:
  CAD       consistency-gated o2m -> o2o class distillation (MODEL.HEAD.CAD_DISTILL)
  DENSE_KD  dense distillation from a frozen teacher of the same task, branch to branch (MODEL.HEAD.DENSE_KD*)
"""

import torch
import torch.nn.functional as F

from mit_yolo.utils.box_ops import bbox2distance, complete_box_iou, distance2bbox, make_anchors, xywh2xyxy
from mit_yolo.utils.obb_ops import angle_loss, dist2rbox, probiou, rbox2dist

from .assigner import RotatedTaskAlignedAssigner, TaskAlignedAssigner


class BranchLoss:
    def __init__(self, cfg, strides, topk, topk2=None):
        h = cfg.MODEL.HEAD
        self.strides = strides
        self.box_weight, self.cls_weight, self.l1_weight = h.BOX_LOSS_WEIGHT, h.CLS_LOSS_WEIGHT, h.L1_LOSS_WEIGHT
        self.assigner = TaskAlignedAssigner(topk=topk, num_classes=cfg.MODEL.NUM_CLASSES, alpha=h.ALIGN_ALPHA,
                                            beta=h.ALIGN_BETA, strides=strides.tolist(), topk2=topk2)
        self.cache = {}  # assignment results of the last call, read by the task and cross-branch losses

    @staticmethod
    def pad_targets(targets, batch_size, image_hw):
        """flat targets {batch_idx, cls, bboxes (normalized xywh)} -> (B, M, 1) labels, (B, M, 4) xyxy pixels"""
        device = image_hw.device
        batch_idx = targets["batch_idx"].long()
        counts = torch.bincount(batch_idx, minlength=batch_size)
        out = torch.zeros(batch_size, int(counts.max()) if len(batch_idx) else 0, 5, device=device)
        if len(batch_idx):
            offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)[:-1]))
            within = torch.arange(len(batch_idx), device=device) - offsets[batch_idx]
            out[batch_idx, within] = torch.cat((targets["cls"].view(-1, 1), targets["bboxes"]), 1)
            out[..., 1:5] = xywh2xyxy(out[..., 1:5] * image_hw[[1, 0, 1, 0]])
        return out.split((1, 4), 2)

    @staticmethod
    def pad_per_gt(values, batch_idx, batch_size, fill=0.0):
        """per-object values (N, ...) -> (B, M, ...) in the order of pad_targets"""
        batch_idx = batch_idx.long()
        counts = torch.bincount(batch_idx, minlength=batch_size)
        m = int(counts.max()) if len(batch_idx) else 0
        out = values.new_full((batch_size, m, *values.shape[1:]), fill)
        if len(batch_idx):
            offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)[:-1]))
            out[batch_idx, torch.arange(len(batch_idx), device=values.device) - offsets[batch_idx]] = values
        return out

    def __call__(self, branch, targets):
        pred_dist = branch["boxes"].permute(0, 2, 1).contiguous()     # (B, A, 4) distances, grid units
        pred_logits = branch["logits"].permute(0, 2, 1).contiguous()  # (B, A, C)
        anchor_points, stride_tensor = make_anchors(branch["feats"], self.strides)
        dtype, bs, device = pred_logits.dtype, pred_logits.shape[0], pred_logits.device
        image_hw = torch.tensor(branch["feats"][0].shape[2:], device=device, dtype=dtype) * self.strides[0]

        gt_labels, gt_bboxes = self.pad_targets(targets, bs, image_hw)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        pred_bboxes = distance2bbox(pred_dist, anchor_points)
        target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_logits.detach().sigmoid(), (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor, gt_labels, gt_bboxes, mask_gt)
        norm = target_scores.sum().clamp_(min=1)
        self.cache = {"stride_tensor": stride_tensor, "logits": pred_logits, "fg_mask": fg_mask,
                      "target_gt_idx": target_gt_idx, "target_bboxes": target_bboxes, "image_hw": image_hw,
                      "anchor_points": anchor_points}

        losses = torch.zeros(3, device=device)
        cls_loss = F.binary_cross_entropy_with_logits(pred_logits, target_scores.to(dtype), reduction="none")
        losses[1] = cls_loss.sum() / norm
        if fg_mask.any():
            fg = fg_mask.nonzero(as_tuple=True)
            target_bboxes = target_bboxes / stride_tensor
            weight = target_scores[fg].sum(-1, keepdim=True)
            iou = complete_box_iou(pred_bboxes[fg], target_bboxes[fg])
            box_loss = 1.0 - iou
            losses[0] = (box_loss * weight).sum() / norm
            target_ltrb = bbox2distance(anchor_points, target_bboxes) * stride_tensor
            pred_ltrb = pred_dist * stride_tensor
            for t in (target_ltrb, pred_ltrb):
                t[..., 0::2] /= image_hw[1]
                t[..., 1::2] /= image_hw[0]
            l1 = F.l1_loss(pred_ltrb[fg], target_ltrb[fg], reduction="none").mean(-1, keepdim=True) * weight
            losses[2] = l1.sum() / norm
        losses *= torch.tensor([self.box_weight, self.cls_weight, self.l1_weight], device=device)
        return losses * bs, losses.detach()


class OBBBranchLoss(BranchLoss):
    """ultralytics v8OBBLoss of one branch: targets["rboxes"] (n, 5) normalized x, y, w, h (by W / H) and theta;
    objects with a side < 2 px are dropped; rotated task-aligned assignment; BCE (cls), 1 - ProbIoU (box, variance
    floor 0.01), L1 of the box-frame distances normalized by the image size (l1) and the aspect-weighted
    sin^2(2 delta) angle loss (angle), each weighted by the target score. Returns 4 terms: box, cls, l1, angle."""

    def __init__(self, cfg, strides, topk, topk2=None):
        super().__init__(cfg, strides, topk, topk2)
        h = cfg.MODEL.HEAD
        self.assigner = RotatedTaskAlignedAssigner(topk=topk, num_classes=cfg.MODEL.NUM_CLASSES, alpha=h.ALIGN_ALPHA,
                                                   beta=h.ALIGN_BETA, strides=strides.tolist(), topk2=topk2)
        self.angle_weight = cfg.OBB.ANGLE_LOSS_WEIGHT

    def __call__(self, branch, targets):
        pred_dist = branch["boxes"].permute(0, 2, 1).contiguous()  # (B, A, 4) box-frame distances, grid units
        pred_logits = branch["logits"].permute(0, 2, 1).contiguous()
        pred_angle = branch["angle"].permute(0, 2, 1).contiguous()  # (B, A, 1) radians
        anchor_points, stride_tensor = make_anchors(branch["feats"], self.strides)
        dtype, bs, device = pred_logits.dtype, pred_logits.shape[0], pred_logits.device
        image_hw = torch.tensor(branch["feats"][0].shape[2:], device=device, dtype=dtype) * self.strides[0]

        scale = image_hw[[1, 0, 1, 0]].float()
        rboxes = targets["rboxes"].float()
        keep = (rboxes[:, 2] * scale[0] >= 2) & (rboxes[:, 3] * scale[1] >= 2)  # tiny objects destabilize training
        batch_idx = targets["batch_idx"][keep]
        gt = self.pad_per_gt(torch.cat((targets["cls"].view(-1, 1)[keep].float(),
                                        rboxes[keep, :4] * scale, rboxes[keep, 4:]), 1), batch_idx, bs)
        gt_labels, gt_bboxes = gt.split((1, 5), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        pred_bboxes = torch.cat((dist2rbox(pred_dist, pred_angle, anchor_points), pred_angle), -1)  # xywhr, grid
        assign_bboxes = pred_bboxes.detach().clone()
        assign_bboxes[..., :4] *= stride_tensor
        target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_logits.detach().sigmoid(), assign_bboxes.type(gt_bboxes.dtype), anchor_points * stride_tensor,
            gt_labels, gt_bboxes, mask_gt)
        norm = target_scores.sum().clamp_(min=1)
        self.cache = {"stride_tensor": stride_tensor, "logits": pred_logits, "fg_mask": fg_mask,
                      "target_gt_idx": target_gt_idx, "target_scores": target_scores, "target_bboxes": target_bboxes,
                      "image_hw": image_hw, "anchor_points": anchor_points}

        losses = torch.zeros(4, device=device)
        losses[1] = F.binary_cross_entropy_with_logits(pred_logits, target_scores.to(dtype), reduction="none").sum() / norm
        if fg_mask.any():
            target = target_bboxes.clone()
            target[..., :4] /= stride_tensor
            weight = target_scores[fg_mask].sum(-1, keepdim=True)
            iou = probiou(pred_bboxes[fg_mask], target[fg_mask], floor=0.01)
            losses[0] = ((1.0 - iou) * weight).sum() / norm
            target_ltrb = rbox2dist(target[..., :4], anchor_points, target[..., 4:5]) * stride_tensor
            pred_ltrb = pred_dist * stride_tensor
            for t in (target_ltrb, pred_ltrb):
                t[..., 0::2] /= image_hw[1]
                t[..., 1::2] /= image_hw[0]
            l1 = F.l1_loss(pred_ltrb[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True) * weight
            losses[2] = l1.sum() / norm
            ang = angle_loss(pred_bboxes[..., 4][fg_mask], target[..., 4][fg_mask], target[..., 2:4][fg_mask])
            losses[3] = (ang * weight[:, 0]).sum() / norm
        else:
            losses[0] = losses[0] + (pred_angle * 0).sum() + pred_dist[..., :0].sum()
        losses *= torch.tensor([self.box_weight, self.cls_weight, self.l1_weight, self.angle_weight], device=device)
        return losses * bs, losses.detach()


def crop_to_boxes(x, boxes):
    """zero (n, H, W) values outside each xyxy box (columns x1 <= c < x2, rows y1 <= r < y2), as ultralytics'
    crop_mask; the box is the outer product of a row band and a column band"""
    _, h, w = x.shape
    col = torch.arange(w, device=x.device, dtype=boxes.dtype)
    row = torch.arange(h, device=x.device, dtype=boxes.dtype)
    in_cols = (col >= boxes[:, 0:1]) & (col < boxes[:, 2:3])  # (n, W)
    in_rows = (row >= boxes[:, 1:2]) & (row < boxes[:, 3:4])  # (n, H)
    return x * (in_rows[:, :, None] & in_cols[:, None, :])


def segmentation_loss(branch, cache, targets, sem_logits, gain):
    """ultralytics v8SegmentationLoss terms of one branch, both x gain (the box loss gain):
    seg: per positive anchor, BCE of coeffs @ prototypes (upsampled to the mask size) against its object's mask,
        averaged inside the object's box and divided by the box's image fraction; summed and / number of positives
    sem: 0.5 BCE + 0.5 Dice (sigmoid, smooth 1, per image and class) of the semantic logits against the one-hot class
        of the covering instance (zero where none), sampled nearest at the logits' size"""
    fg, idx, boxes = cache["fg_mask"], cache["target_gt_idx"], cache["target_bboxes"]
    coeffs, proto = branch["coeffs"].permute(0, 2, 1).float(), branch["proto"].float()
    if not fg.any():
        zero = (proto * 0).sum() + (coeffs * 0).sum()
        return zero, (sem_logits * 0).sum() if sem_logits is not None else zero
    masks = targets["overlap_masks"]
    if masks.shape[-2:] != proto.shape[-2:]:
        proto = F.interpolate(proto, masks.shape[-2:], mode="bilinear", align_corners=False)
    mh, mw = proto.shape[-2:]
    norm = boxes.float() / cache["image_hw"].float()[[1, 0, 1, 0]]
    area = (norm[..., 2] - norm[..., 0]) * (norm[..., 3] - norm[..., 1])
    mxyxy = norm * norm.new_tensor([mw, mh, mw, mh])
    loss = proto.sum() * 0.0
    for i in range(fg.shape[0]):
        f = fg[i]
        if not f.any():
            continue
        gt = (masks[i] == (idx[i][f] + 1).view(-1, 1, 1)).float()
        pred = torch.einsum("in,nhw->ihw", coeffs[i][f], proto[i])
        bce = F.binary_cross_entropy_with_logits(pred, gt, reduction="none")
        loss = loss + (crop_to_boxes(bce, mxyxy[i][f]).mean((1, 2)) / area[i][f]).sum()
    seg = loss / fg.sum() * gain
    if sem_logits is None:
        return seg, seg.new_zeros(())
    sem_logits = sem_logits.float()
    size = sem_logits.shape[-2:]
    cls_idx = F.interpolate(targets["sem_masks"][:, None].float(), size, mode="nearest")[:, 0].long()
    present = F.interpolate((masks != 0)[:, None].float(), size, mode="nearest")
    target = torch.zeros_like(sem_logits).scatter_(1, cls_idx[:, None].clamp(0, sem_logits.shape[1] - 1), present)
    p = sem_logits.sigmoid()
    dice = 1 - (2 * (p * target).sum((2, 3)) + 1) / (p.sum((2, 3)) + target.sum((2, 3)) + 1)
    sem = 0.5 * F.binary_cross_entropy_with_logits(sem_logits, target) + 0.5 * dice.mean(1).mean()
    return seg, sem * gain


# COCO keypoint OKS sigmas and the per-keypoint weights of the residual log-likelihood loss (ultralytics metrics.py)
OKS_SIGMA = tuple(v / 10 for v in (0.26, 0.25, 0.25, 0.35, 0.35, 0.79, 0.79, 0.72, 0.72, 0.62, 0.62, 1.07, 1.07, 0.87,
                                    0.87, 0.89, 0.89))
RLE_KPT_WEIGHT = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.5, 1.5, 1.0, 1.0, 1.2, 1.2, 1.5, 1.5)


def pose_loss(branch, cache, targets, flow):
    """ultralytics PoseLoss26 keypoint terms of one branch (without gains), in grid units of each positive's level:
    pose: OKS-style 1 - exp(-d^2 / ((2 sigma_k)^2 * 2 area)) over the labelled keypoints (v != 0), area = the GT box
        area in cells^2, per instance x K / n_labelled, mean over positives x K
    kobj: BCE of the visibility logits against v != 0
    rle: residual log-likelihood estimation on the labelled keypoints: err = (pred - gt) / sigmoid(sigma logit),
        sum_d w_k (log sigma_d - log p_flow(err) + log(2 sigma_d) + |err_d|) / n_labelled, clamped >= 0"""
    fg, idx = cache["fg_mask"], cache["target_gt_idx"]
    kpts, sigma = branch["kpts"], branch["kpts_sigma"]
    bs, num_kpts = kpts.shape[0], kpts.shape[1] // 3
    flow_zero = sum(p[..., :0].sum() for p in flow.parameters())  # keeps the flow in the graph (DDP)
    if not fg.any():
        zero = kpts[..., :0].sum() + sigma[..., :0].sum()
        return zero, zero, zero + flow_zero
    anchors, stride = cache["anchor_points"], cache["stride_tensor"]
    pred = kpts.permute(0, 2, 1).reshape(bs, -1, num_kpts, 3)
    pred = torch.cat((pred[..., :2] + anchors[:, None], pred[..., 2:]), -1)[fg]  # (n, K, 3) cells
    pred_sigma = sigma.permute(0, 2, 1).reshape(bs, -1, num_kpts, 2)[fg]
    gt = BranchLoss.pad_per_gt(targets["keypoints"].float(), targets["batch_idx"], bs)  # (B, M, K, 3) normalized
    gt = gt[fg.nonzero(as_tuple=True)[0], idx[fg]].clone()
    pos_stride = stride.view(1, -1).expand(bs, -1)[fg][:, None]  # (n, 1)
    gt[..., :2] *= cache["image_hw"][[1, 0]].float() / pos_stride[..., None]
    box = cache["target_bboxes"][fg].float() / pos_stride
    area = ((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]))[:, None]
    labelled = gt[..., 2] != 0
    sig = pred.new_tensor(OKS_SIGMA[:num_kpts] if num_kpts == len(OKS_SIGMA) else [1.0 / num_kpts] * num_kpts)
    d = (pred[..., 0] - gt[..., 0]).pow(2) + (pred[..., 1] - gt[..., 1]).pow(2)
    e = d / ((2 * sig).pow(2) * (area + 1e-9) * 2)
    factor = num_kpts / (labelled.sum(1) + 1e-9)
    loss_pose = (factor[:, None] * ((1 - torch.exp(-e)) * labelled)).mean()
    loss_kobj = F.binary_cross_entropy_with_logits(pred[..., 2], labelled.float())
    loss_rle = pred[..., :0].sum() + pred_sigma[..., :0].sum() + flow_zero
    if labelled.any():
        w = pred.new_tensor(RLE_KPT_WEIGHT if num_kpts == len(RLE_KPT_WEIGHT) else [1.0] * num_kpts)
        w = w.expand(len(pred), -1)[labelled]
        s = pred_sigma[labelled].float().sigmoid().clamp_min(torch.finfo(pred_sigma.dtype).tiny)
        err = (pred[labelled][:, :2] - gt[labelled][:, :2]) / (s + 1e-9)
        ok = ~(torch.isnan(err) | torch.isinf(err)).any(-1)
        if ok.any():
            err, s, w = err[ok].clamp(-100, 100), s[ok], w[ok]
            log_phi = flow.log_prob(err)
            rle = (torch.log(s) - log_phi[:, None] + torch.log(s * 2) + err.abs()) * w[:, None]
            loss_rle = (rle / len(rle)).sum().clamp(min=0)
    return loss_pose, loss_kobj, loss_rle


class YOLO26Loss:
    """o2m + o2o branch losses. The o2m weight decays linearly per epoch; call step_epoch() after each epoch."""

    def __init__(self, cfg, strides):
        h = cfg.MODEL.HEAD
        branch = OBBBranchLoss if cfg.MODEL.TASK == "obb" else BranchLoss  # oriented boxes: ProbIoU / angle losses
        self.o2m = branch(cfg, strides, h.O2M_TOPK)
        self.o2o = branch(cfg, strides, h.O2O_TOPK, h.O2O_TOPK2)
        self.start, self.end, self.max_epochs = h.O2M_WEIGHT_START, h.O2M_WEIGHT_END, cfg.SOLVER.MAX_EPOCHS
        self.segment = cfg.MODEL.TASK == "segment"
        self.sem_loss = cfg.SEGMENT.SEM_LOSS
        self.pose = cfg.MODEL.TASK == "pose"
        self.pose_gains = (cfg.POSE.LOSS_WEIGHT, cfg.POSE.KOBJ_WEIGHT, cfg.POSE.RLE_WEIGHT)
        self.flow = None  # the head's RealNVP (set by the model)
        self.h = h
        self.epochs_done = 0
        self.o2m_weight = self.start

    def step_epoch(self):
        self.epochs_done += 1
        frac = max(1 - self.epochs_done / max(self.max_epochs - 1, 1), 0)
        self.o2m_weight = frac * (self.start - self.end) + self.end

    def __call__(self, outputs, targets):
        loss_o2m, _ = self.o2m(outputs["o2m"], targets)
        loss_o2o, items = self.o2o(outputs["o2o"], targets)
        o2o_weight = max(1.0 - self.o2m_weight, 0)
        loss = (loss_o2m * self.o2m_weight + loss_o2o * o2o_weight).sum()
        items = {"loss_box": items[0], "loss_cls": items[1], "loss_l1": items[2],
                 **({"loss_angle": items[3]} if len(items) > 3 else {})}
        h, bs = self.h, outputs["o2o"]["logits"].shape[0]
        if self.segment:  # o2o: detached prototypes and semantic logits (a constant term)
            sem = outputs.get("sem") if self.sem_loss else None
            seg_m, sem_m = segmentation_loss(outputs["o2m"], self.o2m.cache, targets, sem, self.o2m.box_weight)
            seg_o, sem_o = segmentation_loss(outputs["o2o"], self.o2o.cache, targets,
                                             None if sem is None else sem.detach(), self.o2o.box_weight)
            loss = loss + (self.o2m_weight * (seg_m + sem_m) + o2o_weight * (seg_o + sem_o)) * bs
            items.update(loss_seg=seg_o.detach(), loss_sem=sem_o.detach())
        if self.pose:  # the flow is shared by both branches (trained by both, o2o weighted by 1 - o2m_weight)
            terms = {}
            for b, w in (("o2m", self.o2m_weight), ("o2o", o2o_weight)):
                terms[b] = [g * t for g, t in zip(self.pose_gains, pose_loss(outputs[b], getattr(self, b).cache, targets,
                                                                            self.flow))]
                loss = loss + w * sum(terms[b]) * bs
            items.update(zip(("loss_pose", "loss_kobj", "loss_rle"), (t.detach() for t in terms["o2o"])))
        extra = {}
        if h.CAD_DISTILL > 0:
            extra["loss_cad"] = self.cad_loss()
        teacher = targets.get("teacher")
        if teacher is not None and (h.DENSE_KD > 0 or h.DENSE_KD_BOX > 0):
            branches = (("o2m", self.o2m_weight), ("o2o", o2o_weight * h.DENSE_KD_O2O))
            extra["loss_dense_kd"] = sum(w * self.dense_kd_loss(outputs[b], teacher[b]) for b, w in branches if w > 0)
        for k, v in extra.items():
            loss = loss + v * bs
            items[k] = v.detach()
        for c in (self.o2m.cache, self.o2o.cache):  # keep no autograd graph alive between iterations
            c.clear()
        return loss, items

    def dense_kd_loss(self, student, teacher):
        """class-probability BCE on every anchor (focal-modulated) + score-weighted L1 on the confident boxes"""
        h = self.h
        s_logits, t_prob = student["logits"].float(), teacher["logits"].float().sigmoid()  # (B, C, A)
        loss = s_logits.sum() * 0.0
        if h.DENSE_KD > 0:
            mod = (s_logits.detach().sigmoid() - t_prob).abs().pow(h.DENSE_KD_GAMMA)
            bce = F.binary_cross_entropy_with_logits(s_logits, t_prob, reduction="none") * mod
            loss = loss + h.DENSE_KD * bce.sum() / (t_prob * (t_prob > 0.1)).sum().clamp(min=1)
        if h.DENSE_KD_BOX > 0:
            t_max = t_prob.amax(1)  # (B, A)
            keep = t_max > h.DENSE_KD_BOX_THR
            if keep.any():
                w = t_max[keep]
                l1 = (student["boxes"].float().permute(0, 2, 1)[keep]
                      - teacher["boxes"].float().permute(0, 2, 1)[keep]).abs().sum(-1)
                loss = loss + h.DENSE_KD_BOX * (l1 * w).sum() / w.sum()
        return loss

    def cad_loss(self):
        """o2m -> o2o class distillation on the anchors where both branches assign the same object"""
        h, m, o = self.h, self.o2m.cache, self.o2o.cache
        agree = m["fg_mask"] & o["fg_mask"] & (m["target_gt_idx"] == o["target_gt_idx"])
        logits_o, logits_m = o["logits"].float(), m["logits"].detach().float()
        loss = logits_o.sum() * 0.0
        if agree.any():
            tau = h.CAD_TEMPERATURE
            kd = F.binary_cross_entropy_with_logits(logits_o[agree] / tau, (logits_m[agree] / tau).sigmoid())
            loss = loss + kd * h.CAD_DISTILL * tau * tau
        return loss
