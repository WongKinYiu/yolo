import functools
import math
from copy import deepcopy

import torch


def _ramped(peak, tau, n):
    """decay after n updates: rises from 0 towards peak with time constant tau, so the first averages are not
    dominated by the initial weights"""
    return peak * (1 - math.exp(-n / tau))


class ModelEMA:
    """Exponential moving average of all floating point weights and buffers (a frozen eval-mode copy of the model)."""

    def __init__(self, model, decay=0.9999, tau=2000, updates=0):
        self.ema = deepcopy(model).eval().requires_grad_(False)
        self.updates = updates
        self.decay = functools.partial(_ramped, decay, tau)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        live = model.state_dict()
        avg, cur = [], []
        for name, a in self.ema.state_dict().items():
            if a.dtype.is_floating_point:  # integer buffers (BN num_batches_tracked) are not averaged
                avg.append(a)
                cur.append(live[name])
        torch._foreach_lerp_(avg, cur, 1 - self.decay(self.updates))  # avg <- d avg + (1 - d) cur
