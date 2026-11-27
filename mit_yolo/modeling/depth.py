"""
YOLO26 monocular depth (re-implementation of the YOLO26 depth model: depth head and loss).

Model: the detection backbone and PAN neck, then a top-down decoder on P3 / P4 / P5 (1x1 projections to C_MID
channels, bilinear x2 (align_corners=True) + add + two 3x3 convs per fusion step) and an output head with a stride-2
transposed convolution: depth = exp(clamp(logit, -4, 5)) at stride 4. Inference applies the log-affine output
calibration depth^cal_a * exp(cal_b) stored with the weights (identity, 1 / 0, in the released models); the evaluator
resizes the map to the label size.

Loss on the depth map at the network input size (0 = invalid), Depth Anything style:
    DLOG * SILog over all valid pixels of the batch (lambda DLAM)
    + DGRAD * L1 of the log-depth x / y differences (valid pairs only), summed over GRAD_SCALES average-pooled levels
    + KD_WEIGHT * L1 of the student / teacher log depths at the output resolution (with MODEL.TEACHER.WEIGHT)
returned x batch size like the detection loss.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import build_backbone
from .detector import META_ARCH_REGISTRY
from .layers import ConvBNAct


def _conv_pair(c):
    return nn.Sequential(ConvBNAct(c, c, 3), ConvBNAct(c, c, 3))


class DepthHead(nn.Module):
    def __init__(self, in_channels, c_mid=256):
        super().__init__()
        half, quarter = c_mid // 2, c_mid // 4
        self.proj = nn.ModuleList([ConvBNAct(c, c_mid) for c in in_channels])
        # one refinement per top-down fusion step: every level but the coarsest
        self.refine = nn.ModuleList([_conv_pair(c_mid) for _ in range(len(in_channels) - 1)])
        # stride-8 map -> stride-4 log-depth logit (learned x2 upsampling); modules are created in index order
        stages = [ConvBNAct(c_mid, half, 3)]
        stages.append(nn.ConvTranspose2d(half, half, 2, stride=2))
        stages.append(ConvBNAct(half, quarter, 3))
        stages.append(nn.Conv2d(quarter, 1, 1))
        nn.init.constant_(stages[-1].bias, 0.182)  # exp(0.182) ~ 1.2 m: a sane first guess for indoor scenes
        self.head = nn.Sequential(*stages)
        # log-affine output calibration depth^cal_a * exp(cal_b), part of the weight files (identity by default)
        for name, value in (("cal_a", 1.0), ("cal_b", 0.0)):
            self.register_buffer(name, torch.full((1,), value))

    def boosted_modules(self):
        return ()

    def forward(self, feats):
        lateral = [p(x) for p, x in zip(self.proj, feats)]
        out = lateral.pop()
        for level, block in zip(reversed(lateral), reversed(self.refine)):  # coarse to fine
            up = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=True)
            out = block(up + level)
        depth = self.head(out).clamp(-4.0, 5.0).exp()  # (B, 1, H / 4, W / 4) meters
        if not self.training:
            depth = depth.pow(self.cal_a) * self.cal_b.exp()
        return {"depth": depth}


def _grad_l1(pred_log, gt_log, valid):
    """L1 between the predicted and ground-truth log-depth differences along x and y, pairs of valid pixels only"""
    vx, vy = valid[..., 1:] * valid[..., :-1], valid[..., 1:, :] * valid[..., :-1, :]
    dx = F.l1_loss((pred_log[..., 1:] - pred_log[..., :-1]) * vx, (gt_log[..., 1:] - gt_log[..., :-1]) * vx)
    dy = F.l1_loss((pred_log[..., 1:, :] - pred_log[..., :-1, :]) * vy, (gt_log[..., 1:, :] - gt_log[..., :-1, :]) * vy)
    return dx + dy


class DepthLoss:
    def __init__(self, cfg):
        d = cfg.DEPTH
        self.dlog, self.dgrad, self.dlam, self.scales = d.DLOG, d.DGRAD, d.DLAM, d.GRAD_SCALES
        self.kd_weight = d.KD_WEIGHT

    def step_epoch(self):
        pass

    def __call__(self, outputs, targets):
        gt = targets["dense"].float().unsqueeze(1)  # (B, 1, H, W) meters, 0 = no measurement
        pred = _at_size(outputs["depth"].float(), gt.shape[-2:])
        valid = gt > 0.001
        if valid.sum() < 10:  # nothing to learn from; a zero that keeps the graph attached
            zero = pred.sum() * 0.0
            return zero, {"loss_silog": zero.detach(), "loss_grad": zero.detach()}
        # the autograd graph is built in a fixed order (silog, gradient pyramid, kd): the gradients reaching pred
        # are then summed in the same order on every run
        gt_log = _log_depth(gt)
        silog = _silog(_log_depth(pred[valid]) - gt_log[valid], self.dlam)
        grad = self._grad_pyramid(_log_depth(pred), gt_log, valid.float())
        loss_silog, loss_grad = silog * self.dlog, grad * self.dgrad
        items = {"loss_silog": loss_silog.detach(), "loss_grad": loss_grad.detach()}
        loss = loss_silog + loss_grad
        teacher = targets.get("teacher")
        if self.kd_weight > 0 and teacher is not None:  # L1 to the teacher's log depth, at the output resolution
            gap = _log_depth(outputs["depth"].float()) - _log_depth(teacher["depth"].float())
            kd = self.kd_weight * gap.abs().mean()
            loss = loss + kd
            items["loss_kd"] = kd.detach()
        return loss * gt.shape[0], items

    def _grad_pyramid(self, pred_log, gt_log, w):
        """_grad_l1 at full resolution plus GRAD_SCALES - 1 coarser levels: valid-weighted 2x2 means of the log
        depths; an image takes part in a level while its occupied cells are mostly full (padding is contiguous, sparse
        depth is not), the pyramid stops when no image does or the map gets smaller than 4 px"""
        total = _grad_l1(pred_log, gt_log, w)
        for _ in range(max(self.scales, 1) - 1):
            if min(pred_log.shape[-2:]) < 4:
                break
            fill = F.avg_pool2d(w, 2)
            occupied = fill > 0
            dense_enough = fill.sum((1, 2, 3)) > 0.7 * occupied.sum((1, 2, 3))
            if not dense_enough.any():
                break
            safe = fill.clamp(min=1e-6)
            pred_log, gt_log = (F.avg_pool2d(t * w, 2) / safe for t in (pred_log, gt_log))
            w = occupied.float() * dense_enough.view(-1, 1, 1, 1)
            total = total + _grad_l1(pred_log, gt_log, w)
        return total


def _at_size(x, hw):
    return x if x.shape[-2:] == hw else F.interpolate(x, size=hw, mode="bilinear", align_corners=True)


def _log_depth(x):
    return x.clamp(min=0.001).log()


def _silog(err, lam):
    """scale-invariant log error sqrt(var(err) + (1 - lam) mean(err)^2) of the per-pixel log errors"""
    mu = err.mean()
    return (((err - mu) ** 2).mean() + (1.0 - lam) * mu ** 2 + 1e-6).sqrt()


@META_ARCH_REGISTRY.register("YOLO26-DEPTH")
class DepthYOLO(nn.Module):
    """
    Training:  forward(images, targets) -> (total loss, dict of logged loss items)
    Inference: forward(images)          -> (B, 1, H / 4, W / 4) metric depth (m)
    """

    task = "depth"
    fitness_key = "delta1"

    def __init__(self, cfg, deploy=False):
        super().__init__()
        self.backbone, self.neck = build_backbone(cfg)
        self.head = DepthHead(self.neck.out_channels, cfg.DEPTH.C_MID)
        if not deploy:
            self.loss_evaluator = DepthLoss(cfg)
        self.max_depth = cfg.DEPTH.MAX_DEPTH

    def forward_raw(self, images):
        return self.head(self.neck(self.backbone(images)))

    def forward(self, images, targets=None):
        outputs = self.forward_raw(images)
        if self.training:
            return self.loss_evaluator(outputs, targets)
        return outputs["depth"]
