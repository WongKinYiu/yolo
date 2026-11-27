"""
YOLO26 semantic segmentation (re-implementation of the YOLO26 semantic segmentation model: head and loss).

Model: the detection backbone and the top-down half of the PAN neck (P3 / 8 and P4 / 16 features), a classifier on
P3 and an auxiliary classifier on P4 used by the loss only (not built with deploy=True). Inference returns stride-8
logits; the evaluator upsamples them (bilinear) to the label size.

Loss on the label map at the network input size (255 = ignore):
    cross entropy (sum over valid pixels / their count in the batch)
    + DICE_WEIGHT * softmax Dice (smooth 1, mean over all classes, pooled over the batch)
    + AUX_WEIGHT * cross entropy of the auxiliary classifier
returned x batch size like the detection loss.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .backbone import build_backbone
from .detector import META_ARCH_REGISTRY
from .layers import ConvBNAct

class SemanticHead(nn.Module):
    def __init__(self, in_channels, num_classes, deploy=False):
        super().__init__()
        c3, c4 = in_channels
        self.classifier = nn.Sequential(ConvBNAct(c3, c3, 3), nn.Conv2d(c3, num_classes, 1))
        if not deploy:
            self.aux_head = nn.Sequential(ConvBNAct(c4, c3, 3), nn.Conv2d(c3, num_classes, 1))

    def boosted_modules(self):
        """modules trained at SOLVER.HEAD_LR_FACTOR x the base lr"""
        return (self.classifier, self.aux_head) if hasattr(self, "aux_head") else (self.classifier,)

    def forward(self, feats):
        p3, p4 = feats
        if self.training:
            return {"logits": self.classifier(p3), "aux_logits": self.aux_head(p4)}
        return {"logits": self.classifier(p3)}


def _interp_matrix(n_in, n_out, device):
    """(n_out, n_in) weights of 1-D linear interpolation with the convention of F.interpolate(mode="bilinear",
    align_corners=False): source = (i + 0.5) * n_in / n_out - 0.5, clamped at 0"""
    src = ((torch.arange(n_out, device=device, dtype=torch.float64) + 0.5) * (n_in / n_out) - 0.5).clamp(min=0)
    x0 = src.floor().long().clamp(max=n_in - 1)
    x1 = (x0 + 1).clamp(max=n_in - 1)
    w1 = (src - x0).float()
    m = torch.zeros(n_out, n_in, device=device)
    rows = torch.arange(n_out, device=device)
    m.index_put_((rows, x0), 1 - w1, accumulate=True)
    m.index_put_((rows, x1), w1, accumulate=True)
    return m


def upsample_bilinear(x, size):
    """F.interpolate(x, size, mode="bilinear", align_corners=False) as two matrix products: the same values, but a
    fast deterministic backward (the deterministic CUDA backward of upsample_bilinear2d is ~5x slower here)"""
    mh = _interp_matrix(x.shape[-2], size[0], x.device)
    mw = _interp_matrix(x.shape[-1], size[1], x.device)
    return torch.matmul(mh, torch.matmul(x, mw.t()))


class SemanticLoss:
    def __init__(self, cfg):
        s = cfg.SEMANTIC
        self.ignore, self.dice_weight, self.aux_weight = s.IGNORE_INDEX, s.DICE_WEIGHT, s.AUX_WEIGHT
        self.chunk = 8  # images per checkpointed chunk (batch 32: ~10 GB of loss activations instead of ~45 GB)

    def step_epoch(self):
        pass

    def _sums(self, logits, target, dice):
        """one image: summed cross entropy of the upsampled logits over the valid pixels and, for the Dice, the
        per-class softmax intersection and cardinality (soft prediction mass + pixel count) over the valid pixels"""
        nc = logits.shape[1]
        up = upsample_bilinear(logits.float(), target.shape[-2:])
        ce = F.cross_entropy(up, target, ignore_index=self.ignore, reduction="sum")
        if not dice:
            return ce, ce.new_zeros(nc), ce.new_zeros(nc)
        valid = target != self.ignore
        p = up.softmax(1) * valid.unsqueeze(1)
        t = target.clamp(max=nc - 1)
        inter = torch.zeros(nc, device=up.device).scatter_add_(0, t[valid], p.gather(1, t.unsqueeze(1))[:, 0][valid])
        card = p.sum((0, 2, 3)) + torch.bincount(t[valid], minlength=nc).float()
        return ce, inter, card

    def _batch_sums(self, logits, target, dice):
        """_sums added over chunks of CHUNK images, each under activation checkpointing: the (C, H, W)
        full-resolution tensors exist for one chunk at a time (a batch of 32 at 640 with 150 classes would hold
        several 8 GB tensors)"""
        k = self.chunk
        parts = [checkpoint(self._sums, logits[i:i + k], target[i:i + k], dice, use_reentrant=False)
                 for i in range(0, len(logits), k)]
        return [torch.stack(x).sum(0) for x in zip(*parts)]

    def __call__(self, outputs, targets):
        target = targets["dense"].long()
        num_valid = (target != self.ignore).sum().clamp(min=1)
        ce_sum, inter, card = self._batch_sums(outputs["logits"], target, self.dice_weight > 0)
        ce = ce_sum / num_valid
        # Dice: 1 - (2 I_c + 1) / (sum p_c + n_c + 1), mean over all classes, pooled over the batch
        dice = (1 - (2 * inter + 1) / (card + 1)).mean() if self.dice_weight > 0 else ce.new_zeros(())
        aux = self._batch_sums(outputs["aux_logits"], target, False)[0] / num_valid if self.aux_weight > 0 \
            else ce.new_zeros(())
        loss = ce + self.dice_weight * dice + self.aux_weight * aux
        items = {"loss_ce": ce.detach(), "loss_dice": dice.detach(), "loss_aux": (self.aux_weight * aux).detach()}
        bs = target.shape[0]
        return loss * bs, items


@META_ARCH_REGISTRY.register("YOLO26-SEM")
class SemanticYOLO(nn.Module):
    """
    Training:  forward(images, targets) -> (total loss, dict of logged loss items)
    Inference: forward(images)          -> (B, C, H / 8, W / 8) class logits
    """

    task = "semantic"
    fitness_key = "mIoU"

    def __init__(self, cfg, deploy=False):
        super().__init__()
        self.backbone, self.neck = build_backbone(cfg)
        self.head = SemanticHead(self.neck.out_channels, cfg.MODEL.NUM_CLASSES, deploy)
        if not deploy:
            self.loss_evaluator = SemanticLoss(cfg)

    def forward_raw(self, images):
        return self.head(self.neck(self.backbone(images)))

    def forward(self, images, targets=None):
        outputs = self.forward_raw(images)
        if self.training:
            return self.loss_evaluator(outputs, targets)
        return outputs["logits"]
