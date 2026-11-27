"""
YOLO26 backbone (P3/P4/P5 features) and PAN neck.
Channel / depth scaling follows the n/s/m/l/x compound scaling of the official model definition.
"""

import math

import torch
from torch import nn

from mit_yolo.utils.registry import Registry

from .layers import C2PSA, SPPF, C3k2, ConvBNAct

BACKBONES = Registry()

# depth multiple, width multiple, max channels
SCALES = {
    "n": (0.50, 0.25, 1024),
    "s": (0.50, 0.50, 1024),
    "m": (0.50, 1.00, 512),
    "l": (1.00, 1.00, 512),
    "x": (1.00, 1.50, 512),
}


class Scaler:
    def __init__(self, scale):
        self.depth, self.width, self.max_channels = SCALES[scale]
        self.force_c3k = scale in ("m", "l", "x")

    def channels(self, c):
        return math.ceil(min(c, self.max_channels) * self.width / 8) * 8

    def blocks(self, n):
        return max(round(n * self.depth), 1) if n > 1 else n


class YOLO26Backbone(nn.Module):
    def __init__(self, scale):
        super().__init__()
        s = Scaler(scale)
        c = [s.channels(x) for x in (64, 128, 256, 256, 512, 512, 1024, 1024)]
        self.stages = nn.ModuleList([
            ConvBNAct(3, c[0], 3, 2),                                  # 0  P1/2
            ConvBNAct(c[0], c[1], 3, 2),                               # 1  P2/4
            C3k2(c[1], c[2], s.blocks(2), s.force_c3k, 0.25),          # 2
            ConvBNAct(c[2], c[3], 3, 2),                               # 3  P3/8
            C3k2(c[3], c[4], s.blocks(2), s.force_c3k, 0.25),          # 4
            ConvBNAct(c[4], c[5], 3, 2),                               # 5  P4/16
            C3k2(c[5], c[5], s.blocks(2), True),                       # 6
            ConvBNAct(c[5], c[6], 3, 2),                               # 7  P5/32
            C3k2(c[6], c[6], s.blocks(2), True),                       # 8
            SPPF(c[6], c[6], 5, 3),                                    # 9
            C2PSA(c[6], c[6], s.blocks(2)),                            # 10
        ])
        self.out_channels = (c[4], c[5], c[6])

    def forward(self, x):
        st = self.stages
        x = st[1](st[0](x))
        p3 = st[4](st[3](st[2](x)))
        p4 = st[6](st[5](p3))
        p5 = st[10](st[9](st[8](st[7](p4))))
        return p3, p4, p5


class PANNeck(nn.Module):
    """Top-down then bottom-up feature fusion. top_down_only (semantic segmentation, yolo26-sem.yaml): only the
    top-down half, returning (P3, P4) = (td_p3, td_p4) outputs."""

    def __init__(self, scale, in_channels, top_down_only=False):
        super().__init__()
        s = Scaler(scale)
        c3, c4, c5 = in_channels
        h4, h3, o4, o5 = s.channels(512), s.channels(256), s.channels(512), s.channels(1024)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.td_p4 = C3k2(c5 + c4, h4, s.blocks(2), True)                  # P5 up + P4
        self.td_p3 = C3k2(h4 + c3, h3, s.blocks(2), True)                  # P4 up + P3 -> out P3
        self.top_down_only = top_down_only
        if top_down_only:
            self.out_channels = (h3, h4)
            return
        self.down_p3 = ConvBNAct(h3, h3, 3, 2)
        self.bu_p4 = C3k2(h3 + h4, o4, s.blocks(2), True)                  # out P4
        self.down_p4 = ConvBNAct(o4, o4, 3, 2)
        self.bu_p5 = C3k2(o4 + c5, o5, 1, True, 0.5, True)                 # out P5 (attention units)
        self.out_channels = (h3, o4, o5)

    def forward(self, feats):
        p3, p4, p5 = feats
        t4 = self.td_p4(torch.cat((self.upsample(p5), p4), 1))
        n3 = self.td_p3(torch.cat((self.upsample(t4), p3), 1))
        if self.top_down_only:
            return n3, t4
        n4 = self.bu_p4(torch.cat((self.down_p3(n3), t4), 1))
        n5 = self.bu_p5(torch.cat((self.down_p4(n4), p5), 1))
        return n3, n4, n5


@BACKBONES.register("YOLO26-PAN")
def build_yolo26_backbone(cfg):
    body = YOLO26Backbone(cfg.MODEL.SCALE)
    neck = PANNeck(cfg.MODEL.SCALE, body.out_channels, top_down_only=cfg.MODEL.TASK == "semantic")
    return body, neck


def build_backbone(cfg):
    return BACKBONES["YOLO26-PAN"](cfg)
