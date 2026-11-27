"""
Metrics of the dense tasks (ultralytics SemanticMetrics / DepthMetrics semantics).

SemanticEval: logits upsampled (bilinear) to the label size (the letterboxed input size, long side = INPUT.SIZE),
    argmax; one confusion matrix over the whole set (ignore pixels excluded); IoU_c = TP / (GT + pred - TP);
    mIoU = mean over the classes with ground truth; pixel accuracy.
DepthEval: per image, prediction resized (bilinear, align_corners=True) to the label size, valid = 0.001 < gt <
    max_depth, median scale alignment, clamp to [0.001, max_depth]; delta1-3, abs_rel, rmse, silog averaged over images.
"""

import torch
import torch.nn.functional as F


class SemanticEval:
    def __init__(self, num_classes, ignore_index=255):
        self.nc, self.ignore = num_classes, ignore_index
        self.confusion = None

    def update(self, logits, target):
        pred = F.interpolate(logits.float(), size=target.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
        valid = target != self.ignore
        idx = target[valid].long() * self.nc + pred[valid]
        cm = torch.bincount(idx, minlength=self.nc * self.nc).view(self.nc, self.nc)
        self.confusion = cm if self.confusion is None else self.confusion + cm

    def summarize(self):
        cm = self.confusion.double()
        tp, gt, pd = cm.diag(), cm.sum(1), cm.sum(0)
        present = gt > 0
        iou = tp / (gt + pd - tp).clamp(min=1)
        return {"mIoU": float(iou[present].mean()), "pixel_acc": float(tp.sum() / cm.sum().clamp(min=1))}


class DepthEval:
    def __init__(self, max_depth=100.0):
        self.max_depth = max_depth
        self.per_image = []

    def update(self, pred, gt):
        """pred (B, 1, h, w), gt (B, H, W) meters"""
        pred = F.interpolate(pred.float(), size=gt.shape[-2:], mode="bilinear", align_corners=True)[:, 0]
        for p, g in zip(pred, gt.float()):
            mask = (g > 0.001) & (g < self.max_depth)
            if mask.sum() < 10:
                continue
            pv, gv = p[mask], g[mask]
            finite = torch.isfinite(pv)
            if finite.any():
                pv = pv * (gv[finite].median() / pv[finite].clamp(min=0.001).median())
            pv = torch.nan_to_num(pv, nan=0.001, posinf=self.max_depth, neginf=0.001).clamp(0.001, self.max_depth)
            ratio = torch.maximum(pv / gv, gv / pv)
            d = torch.log(pv) - torch.log(gv)
            self.per_image.append(torch.stack((
                (ratio < 1.25).float().mean(), (ratio < 1.25 ** 2).float().mean(), (ratio < 1.25 ** 3).float().mean(),
                ((pv - gv).abs() / gv).mean(), ((pv - gv) ** 2).mean().sqrt(),
                ((d ** 2).mean() - d.mean() ** 2).clamp(min=0).sqrt() * 100)).cpu())

    def summarize(self):
        m = torch.stack(self.per_image).double().mean(0).tolist()
        return dict(zip(("delta1", "delta2", "delta3", "abs_rel", "rmse", "silog"), m))
