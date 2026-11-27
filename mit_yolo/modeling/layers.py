"""Basic layers of YOLO26 (conv-bn-act units, CSP blocks, position-sensitive attention, SPPF).

Submodule names (conv / bn, cv1 / cv2 / cv3, m, qkv / proj / pe, attn / ffn) are the checkpoint keys, and modules are
created in a fixed order (it fixes the random initialization), so neither may change.
"""

import math

import torch
from torch import nn


class ConvBNAct(nn.Module):
    """Conv2d (no bias, "same" padding for odd kernels) -> BatchNorm2d -> SiLU."""

    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, groups=1, act=True):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, pad, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.03)  # the BN shift plays the conv bias
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        y = self.bn(self.conv(x))
        return self.act(y)


def DepthwiseConvBNAct(in_channels, out_channels, kernel_size=1, stride=1):
    return ConvBNAct(in_channels, out_channels, kernel_size, stride, groups=math.gcd(in_channels, out_channels))


class Bottleneck(nn.Module):
    """two convs, residual when the shapes allow it"""

    def __init__(self, in_channels, out_channels, shortcut=True, kernel_sizes=(3, 3), expansion=0.5):
        super().__init__()
        k1, k2 = kernel_sizes
        mid = int(out_channels * expansion)
        self.cv1, self.cv2 = ConvBNAct(in_channels, mid, k1), ConvBNAct(mid, out_channels, k2)
        self.add = shortcut and in_channels == out_channels

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C3k(nn.Module):
    """CSP block: two 1x1 branches, one through a chain of 3x3 bottlenecks, fused by a 1x1 conv."""

    def __init__(self, in_channels, out_channels, num_blocks=2, shortcut=True, expansion=0.5):
        super().__init__()
        mid = int(out_channels * expansion)
        self.cv1, self.cv2 = ConvBNAct(in_channels, mid), ConvBNAct(in_channels, mid)
        self.cv3 = ConvBNAct(mid * 2, out_channels)
        chain = [Bottleneck(mid, mid, shortcut, expansion=1.0) for _ in range(num_blocks)]
        self.m = nn.Sequential(*chain)

    def forward(self, x):
        deep = self.m(self.cv1(x))
        return self.cv3(torch.cat([deep, self.cv2(x)], dim=1))


def _head_widths(dim, num_heads, attn_ratio):
    """per-head value width and query / key width"""
    v = dim // num_heads
    return v, int(v * attn_ratio)


class Attention(nn.Module):
    """Multi-head self-attention over all positions with a depthwise positional encoding on the values.
    One 1x1 conv emits, per head, key_dim query + key_dim key + head_dim value channels."""

    def __init__(self, dim, num_heads=8, attn_ratio=0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim, self.key_dim = _head_widths(dim, num_heads, attn_ratio)
        self.scale = math.pow(self.key_dim, -0.5)  # 1 / sqrt(d_k)
        # (name, output channels, kernel, groups), created in this order; all linear (no activation)
        for name, c_out, k, groups in (("qkv", dim + 2 * num_heads * self.key_dim, 1, 1), ("proj", dim, 1, 1),
                                       ("pe", dim, 3, dim)):
            setattr(self, name, ConvBNAct(dim, c_out, k, groups=groups, act=False))

    def forward(self, x):
        n, c, h, w = x.shape
        per_head = self.qkv(x).view(n, self.num_heads, -1, h * w)
        q, k, v = per_head.split([self.key_dim, self.key_dim, self.head_dim], dim=2)
        logits = (q * self.scale).transpose(-2, -1) @ k  # (n, heads, hw queries, hw keys)
        mixed = v @ logits.softmax(dim=-1).transpose(-2, -1)
        return self.proj(mixed.view(n, c, h, w) + self.pe(v.reshape(n, c, h, w)))


class PSABlock(nn.Module):
    """Attention + feed-forward, both residual."""

    def __init__(self, channels, attn_ratio=0.5, num_heads=4):
        super().__init__()
        wide = 2 * channels
        self.attn = Attention(channels, num_heads=num_heads, attn_ratio=attn_ratio)
        self.ffn = nn.Sequential(ConvBNAct(channels, wide), ConvBNAct(wide, channels, act=False))

    def forward(self, x):
        x = x + self.attn(x)
        return x + self.ffn(x)


def _heads_for(channels):
    return max(channels // 64, 1)


class C3k2(nn.Module):
    """C2f-style split / concat block whose inner units are Bottleneck, C3k or Bottleneck + PSABlock.
    cv1 makes two halves; each unit refines the latest map and every map is concatenated for cv2."""

    def __init__(self, in_channels, out_channels, num_blocks=1, use_c3k=False, expansion=0.5, use_attn=False,
                 shortcut=True):
        super().__init__()
        c = int(out_channels * expansion)
        self.c = c
        self.cv1 = ConvBNAct(in_channels, c * 2, 1)
        self.cv2 = ConvBNAct(c * (num_blocks + 2), out_channels, 1)
        units = []
        for _ in range(num_blocks):
            if use_attn:
                units.append(nn.Sequential(Bottleneck(c, c, shortcut), PSABlock(c, 0.5, _heads_for(c))))
            elif use_c3k:
                units.append(C3k(c, c, 2, shortcut))
            else:
                units.append(Bottleneck(c, c, shortcut))
        self.m = nn.ModuleList(units)

    def forward(self, x):
        maps = [*self.cv1(x).chunk(2, 1)]
        for unit in self.m:
            maps.append(unit(maps[-1]))
        return self.cv2(torch.cat(maps, 1))


class SPPF(nn.Module):
    """Spatial pyramid pooling (fast) with a residual connection; the input projection has no activation.
    num_pools chained k x k max-pools emulate pools of growing size; all levels are concatenated."""

    def __init__(self, in_channels, out_channels, kernel_size=5, num_pools=3):
        super().__init__()
        mid = in_channels // 2
        self.num_pools, self.add = num_pools, in_channels == out_channels
        self.cv1 = ConvBNAct(in_channels, mid, 1, act=False)
        self.cv2 = ConvBNAct(mid * (1 + num_pools), out_channels, 1)
        self.m = nn.MaxPool2d(kernel_size, stride=1, padding=kernel_size // 2)

    def forward(self, x):
        level = self.cv1(x)
        levels = [level]
        for _ in range(self.num_pools):
            level = self.m(level)
            levels.append(level)
        out = self.cv2(torch.cat(levels, 1))
        return x + out if self.add else out


class C2PSA(nn.Module):
    """half of the channels through a stack of PSABlocks, the other half bypasses it"""

    def __init__(self, in_channels, out_channels, num_blocks=1, expansion=0.5):
        super().__init__()
        assert in_channels == out_channels
        c = int(in_channels * expansion)
        self.c = c
        self.cv1 = ConvBNAct(in_channels, c * 2, 1)
        self.cv2 = ConvBNAct(c * 2, in_channels, 1)
        self.m = nn.Sequential(*[PSABlock(c, 0.5, _heads_for(c)) for _ in range(num_blocks)])

    def forward(self, x):
        bypass, attended = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((bypass, self.m(attended)), 1))
