"""
MuSGD: SGD with Nesterov momentum for all parameters; parameter groups flagged use_muon (conv / linear weights)
additionally receive a Muon update, i.e. a separate momentum whose update is orthogonalized with a 5-step
Newton-Schulz iteration before being applied.
adam=True (MuAdamW): the SGD component is replaced by AdamW (beta1 = the group momentum, decoupled weight
decay, lr = group lr * adam_lr_ratio), for the Muon matrices and for every other parameter.
"""

import torch


# quintic Newton-Schulz coefficients (Keller Jordan's Muon): X <- a X + (b G + c G^2) X with G = X X^T
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def _ns_iteration(x, a, b, c):
    gram = x @ x.transpose(-2, -1)
    poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)  # b G + c G G
    return torch.baddbmm(x, poly, x, beta=a)  # a X + poly X


def orthogonalize(G, eps=1e-7, steps=5):
    """Approximate the orthogonal polar factor of a batch of matrices (B, m, n) in bfloat16."""
    x = G.bfloat16()
    x /= x.norm(dim=(-2, -1), keepdim=True) + eps  # Frobenius norm >= spectral norm: singular values <= 1
    tall = G.size(-2) > G.size(-1)  # iterate on the wide orientation (the smaller Gram matrix)
    x = x.mT if tall else x
    for _ in range(steps):
        x = _ns_iteration(x, *NS_COEFFS)
    return x.mT if tall else x


class MuSGD(torch.optim.Optimizer):
    def __init__(self, params, muon_weight=0.2, sgd_weight=1.0, adam=False, adam_lr_ratio=1.0, beta2=0.999):
        defaults = dict(lr=1e-3, momentum=0.0, weight_decay=0.0, nesterov=True, use_muon=False)
        super().__init__(params, defaults)
        self.muon_weight = muon_weight
        self.sgd_weight = sgd_weight
        self.adam, self.adam_lr_ratio, self.beta2 = adam, adam_lr_ratio, beta2

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            active = [p for p in group["params"] if p.grad is not None]
            if active:
                self._group_step(group, active)

    def _group_step(self, group, active):
        muon = group["use_muon"]
        for p in active:  # lazily created buffers: Muon matrices keep a second one for their SGD / AdamW part
            st = self.state[p]
            if not st:
                st["momentum_buffer"] = torch.zeros_like(p)
                if muon:
                    st["momentum_buffer_SGD"] = torch.zeros_like(p)
        g = [p.grad for p in active]
        lr, beta, wd = group["lr"], group["momentum"], group["weight_decay"]
        if muon:  # the Muon update lands first; weight decay below then sees the updated weights
            self._muon_step(active, g, beta, lr * self.muon_weight)
            lr = lr * self.sgd_weight
        if self.adam:
            self._adamw_step(active, g, beta, lr * self.adam_lr_ratio, wd)
            return
        mom = [self.state[p]["momentum_buffer_SGD" if muon else "momentum_buffer"] for p in active]
        if wd != 0:
            g = torch._foreach_add(g, active, alpha=wd)
        # buf <- beta buf + g, then the Nesterov step p <- p - lr (g + beta buf)
        torch._foreach_mul_(mom, beta)
        torch._foreach_add_(mom, g)
        torch._foreach_add_(active, torch._foreach_add(g, mom, alpha=beta), alpha=-lr)

    def _adamw_step(self, params, grads, beta1, lr, weight_decay):
        """AdamW with bias correction; first moment in momentum_buffer(_SGD), second in exp_avg_sq"""
        key = "momentum_buffer_SGD" if "momentum_buffer_SGD" in self.state[params[0]] else "momentum_buffer"
        m = [self.state[p][key] for p in params]
        v = []
        for p in params:
            st = self.state[p]
            if "exp_avg_sq" not in st:
                st["exp_avg_sq"], st["adam_step"] = torch.zeros_like(p), 0
            st["adam_step"] += 1
            v.append(st["exp_avg_sq"])
        t = self.state[params[0]]["adam_step"]
        if weight_decay != 0:
            torch._foreach_mul_(params, 1 - lr * weight_decay)
        torch._foreach_lerp_(m, grads, 1 - beta1)
        torch._foreach_mul_(v, self.beta2)
        torch._foreach_addcmul_(v, grads, grads, value=1 - self.beta2)
        denom = torch._foreach_sqrt(v)
        torch._foreach_div_(denom, (1 - self.beta2 ** t) ** 0.5)
        torch._foreach_add_(denom, 1e-8)
        torch._foreach_addcdiv_(params, m, denom, value=-lr / (1 - beta1 ** t))

    def _muon_step(self, params, grads, momentum, lr):
        mom = [self.state[p]["momentum_buffer"] for p in params]
        torch._foreach_mul_(mom, momentum)
        torch._foreach_add_(mom, grads, alpha=1 - momentum)  # EMA of the gradients
        updates = torch._foreach_mul(mom, momentum)  # Nesterov look-ahead
        torch._foreach_add_(updates, grads, alpha=1 - momentum)
        same_shape = {}
        for i, shape in enumerate(tuple(u.shape) for u in updates):
            same_shape.setdefault(shape, []).append(i)
        for shape, idx in same_shape.items():  # orthogonalize same-shaped matrices in one batched call
            U = torch.stack([updates[i].reshape(shape[0], -1) for i in idx])
            gain = max(1, shape[-2] / shape[-1]) ** 0.5
            O = orthogonalize(U).to(U.dtype) * gain
            for j, i in enumerate(idx):
                params[i].add_(O[j].view(shape), alpha=-lr)
