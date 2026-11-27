"""
YOLO26 image classification (re-implementation of the YOLO26 classification model; behaviour matches the reference
Classify head and classification loss).

Model: the detection backbone without SPPF (stages 0-8 and the C2PSA, which keeps its detection index 10 so that
detection checkpoints load by name) and the Classify head: 1x1 ConvBNAct to 1280 channels, global average pooling,
dropout, linear. All BatchNorms use the PyTorch defaults eps 1e-5 / momentum 0.1 (ultralytics never applies the
detection BN settings to classification models).

Loss: cross entropy, mean over the batch (not x batch size like the detection loss), + CLASSIFY.KD_WEIGHT * T^2 *
KL(teacher || student) with MODEL.TEACHER.WEIGHT. Inference returns the logits; the evaluator ranks them (top-1 /
top-5).
"""

import torch.nn.functional as F
from torch import nn

from .backbone import YOLO26Backbone
from .detector import META_ARCH_REGISTRY
from .layers import ConvBNAct


class ClassifyHead(nn.Module):
    def __init__(self, in_channels, num_classes, hidden=1280, dropout=0.0):
        super().__init__()
        self.conv = ConvBNAct(in_channels, hidden, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p=dropout, inplace=True)
        self.linear = nn.Linear(hidden, num_classes)

    def boosted_modules(self):
        return ()

    def forward(self, x):
        return self.linear(self.drop(self.pool(self.conv(x)).flatten(1)))


class ClassifyLoss:
    def __init__(self, cfg):
        self.kd_weight, self.kd_t = cfg.CLASSIFY.KD_WEIGHT, cfg.CLASSIFY.KD_T

    def step_epoch(self):
        pass

    def __call__(self, logits, targets):
        loss = F.cross_entropy(logits.float(), targets["cls"].view(-1).long())
        items = {"loss_ce": loss.detach()}
        teacher = targets.get("teacher")
        if self.kd_weight > 0 and teacher is not None:
            t = self.kd_t
            log_s, log_t = F.log_softmax(logits.float() / t, 1), F.log_softmax(teacher.float() / t, 1)
            kd = self.kd_weight * t * t * (log_t.exp() * (log_t - log_s)).sum(1).mean()
            loss = loss + kd
            items["loss_kd"] = kd.detach()
        return loss, items


@META_ARCH_REGISTRY.register("YOLO26-CLS")
class YOLO26Classifier(nn.Module):
    """
    Training:  forward(images, targets) -> (cross entropy, {"loss_ce"})
    Inference: forward(images)          -> (B, C) logits
    """

    task = "classify"
    fitness_key = "top1"

    def __init__(self, cfg, deploy=False):
        super().__init__()
        self.backbone = YOLO26Backbone(cfg.MODEL.SCALE)
        self.backbone.stages[9] = nn.Identity()  # no SPPF
        self.head = ClassifyHead(self.backbone.out_channels[-1], cfg.MODEL.NUM_CLASSES, dropout=cfg.CLASSIFY.DROPOUT)
        if not deploy:
            self.loss_evaluator = ClassifyLoss(cfg)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps, m.momentum = 1e-5, 0.1

    def forward_raw(self, images):
        x = images
        for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10):
            x = self.backbone.stages[i](x)
        return self.head(x)

    def forward(self, images, targets=None):
        logits = self.forward_raw(images)
        if self.training:
            return self.loss_evaluator(logits, targets)
        return logits
