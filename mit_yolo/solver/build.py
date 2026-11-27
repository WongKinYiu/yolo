import logging
import math

import numpy as np
from torch import nn

from .musgd import MuSGD

logger = logging.getLogger(__name__)


def make_optimizer(cfg, model):
    """
    Parameter groups: BatchNorm weights (no decay), biases (no decay), conv / linear weights (Muon + decay), each split
    in two so that the classification towers train at HEAD_LR_FACTOR x the base lr. Weight decay is scaled by
    IMS_PER_BATCH / NOMINAL_BATCH_SIZE.
    """
    s = cfg.SOLVER
    assert s.OPTIMIZER in ("MuSGD", "MuAdamW"), s.OPTIMIZER
    accumulate = max(round(s.NOMINAL_BATCH_SIZE / s.IMS_PER_BATCH), 1)
    weight_decay = s.WEIGHT_DECAY * s.IMS_PER_BATCH * accumulate / s.NOMINAL_BATCH_SIZE
    head = model.head
    boosted_modules = head.boosted_modules() if hasattr(head, "boosted_modules") else (head.o2m_cls, head.o2o_cls)
    boosted = {id(p) for m in boosted_modules for p in m.parameters()}
    groups = {k: ([], []) for k in ("bn", "bias", "muon")}  # (head, other)
    for module_name, module in model.named_modules():
        for name, p in module.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            kind = "muon" if p.ndim in (2, 4) else "bias" if name == "bias" else "bn"
            assert kind != "bn" or isinstance(module, nn.BatchNorm2d), f"unexpected parameter {module_name}.{name}"
            groups[kind][0 if id(p) in boosted else 1].append(p)
    param_groups = []
    for kind, (head_params, other_params) in groups.items():
        for params, factor in ((head_params, s.HEAD_LR_FACTOR), (other_params, 1.0)):
            lr = s.BASE_LR * factor
            param_groups.append(dict(params=params, lr=lr, initial_lr=lr, momentum=s.MOMENTUM, nesterov=True,
                                     weight_decay=weight_decay if kind == "muon" else 0.0,
                                     use_muon=kind == "muon", kind=kind))
    sizes = ", ".join(f"{k} {sum(map(len, g))}" for k, g in groups.items())
    logger.info(f"{s.OPTIMIZER}(lr={s.BASE_LR}, momentum={s.MOMENTUM}): {sizes}, weight_decay={weight_decay}")
    if s.OPTIMIZER == "MuAdamW":
        logger.info(f"MuAdamW: AdamW lr = lr x {s.ADAM_LR_RATIO}, betas ({s.MOMENTUM}, {s.ADAM_BETA2})")
    return MuSGD(param_groups, muon_weight=s.MUON_WEIGHT, sgd_weight=s.SGD_WEIGHT,
                 adam=s.OPTIMIZER == "MuAdamW", adam_lr_ratio=s.ADAM_LR_RATIO, beta2=s.ADAM_BETA2)


class WarmupLinearScheduler:
    """
    lr(epoch) = initial_lr * [(1 - epoch / E) * (1 - final_factor) + final_factor], set at each epoch start.
    During the first warmup_iters iterations every lr ramps linearly from 0 (biases: down from warmup_bias_lr)
    to its epoch value, and momentum ramps from warmup_momentum to momentum.
    """

    def __init__(self, cfg, optimizer, iters_per_epoch):
        s = cfg.SOLVER
        self.optimizer = optimizer
        self.max_epochs = s.MAX_EPOCHS
        self.final_factor = s.FINAL_LR_FACTOR
        self.kind, self.flat_epochs = s.LR_SCHEDULER, s.FLAT_EPOCHS
        assert self.kind in ("linear", "flatcosine"), self.kind
        self.momentum, self.warmup_momentum, self.warmup_bias_lr = s.MOMENTUM, s.WARMUP_MOMENTUM, s.WARMUP_BIAS_LR
        self.warmup_iters = round(min(s.WARMUP_EPOCHS, s.MAX_EPOCHS - 1) * iters_per_epoch)
        self.iters_per_epoch = iters_per_epoch

    def factor(self, epoch):
        if self.kind == "flatcosine":
            if epoch < self.flat_epochs:
                return 1.0
            t = (epoch - self.flat_epochs) / max(self.max_epochs - self.flat_epochs, 1)
            return self.final_factor + (1.0 - self.final_factor) * 0.5 * (1 + math.cos(math.pi * t))
        return max(1 - epoch / self.max_epochs, 0) * (1.0 - self.final_factor) + self.final_factor

    def start_epoch(self, epoch):
        for g in self.optimizer.param_groups:
            g["lr"] = g["initial_lr"] * self.factor(epoch)

    def step(self, iteration, epoch):
        if iteration >= self.warmup_iters:
            return
        xp = [0, self.warmup_iters]
        for g in self.optimizer.param_groups:
            start = self.warmup_bias_lr if g["kind"] == "bias" and not getattr(self.optimizer, "adam", False) else 0.0
            g["lr"] = float(np.interp(iteration, xp, [start, g["initial_lr"] * self.factor(epoch)]))
            g["momentum"] = float(np.interp(iteration, xp, [self.warmup_momentum, self.momentum]))


def make_lr_scheduler(cfg, optimizer, iters_per_epoch):
    return WarmupLinearScheduler(cfg, optimizer, iters_per_epoch)
