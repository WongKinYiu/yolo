"""
Dual-branch YOLO26 detection head.

o2m (one-to-many) branch: trained with top-10 label assignment, used with NMS at inference.
o2o (one-to-one) branch: trained with top-1 assignment on detached features, NMS-free at inference.
Each branch has a box tower regressing 4 (l, t, r, b) distances per anchor (no DFL, reg_max = 1) and a
classification tower built from depthwise separable convolutions.

deploy=True builds the inference head only: the o2o branch (and the task towers of the o2o branch), without the o2m
branch and the modules used by the losses only (pose flow and keypoint uncertainty, the prototypes' semantic branch).

Instance segmentation (mask_coeffs > 0): a mask coefficient tower per branch (o2m_mask / o2o_mask) and one shared
prototype module (proto) on P3 / P4 / P5; each branch output gets "coeffs" (B, nm, A) and "proto" (B, nm, 2 H3, 2 W3)
(detached for o2o, like its features), and in training out["sem"] is the prototype module's auxiliary semantic logits.

Pose (num_keypoints > 0): a keypoint tower per branch (o2m_pose / o2o_pose, two 3x3 convs) with a keypoint output
(o2m_kpts / o2o_kpts: x, y offsets in cells and a visibility logit per keypoint) and an uncertainty output used by the
loss only (o2m_kpt_sigma / o2o_kpt_sigma: sigma x, y logits), plus the RealNVP flow (flow) of the residual
log-likelihood loss. Each branch output gets "kpts" (B, 3K, A) and in training "kpts_sigma" (B, 2K, A); keypoint
(x, y) = (offset + anchor center) * stride.

Oriented boxes (angle=True): an angle tower per branch (o2m_angle / o2o_angle, shaped like the box tower with one raw
output, radians); each branch output gets "angle" (B, 1, A), the box distances are then measured in the box's rotated
frame and decode() returns rotated x, y, w, h.
"""

import copy
import math

import torch
from torch import nn

from mit_yolo.utils.box_ops import distance2bbox, make_anchors
from mit_yolo.utils.obb_ops import dist2rbox

from .layers import ConvBNAct, DepthwiseConvBNAct


class Proto26(nn.Module):
    """Mask prototypes from P3 / P4 / P5: 1x1-projected P4 / P5 upsampled (nearest) and added to P3, then a 3x3 conv,
    3x3 conv, transposed-conv x2, 3x3 conv, 1x1 conv to num_masks channels; training-only semantic branch on the summed
    P3 feature (before the 3x3 fuse conv)"""

    def __init__(self, in_channels, hidden, num_masks, num_classes, deploy=False):
        super().__init__()
        c0 = in_channels[0]
        self.feat_refine = nn.ModuleList(ConvBNAct(c, c0, 1) for c in in_channels[1:])
        self.feat_fuse = ConvBNAct(c0, hidden, 3)
        self.cv1 = ConvBNAct(hidden, hidden, 3)
        self.upsample = nn.ConvTranspose2d(hidden, hidden, 2, 2, 0, bias=True)
        self.cv2 = ConvBNAct(hidden, hidden, 3)
        self.cv3 = ConvBNAct(hidden, num_masks, 1)
        if not deploy:
            self.semseg = nn.Sequential(ConvBNAct(c0, hidden, 3), ConvBNAct(hidden, hidden, 3),
                                        nn.Conv2d(hidden, num_classes, 1))

    def forward(self, feats):
        feat = feats[0]
        for j, f in enumerate(self.feat_refine):
            feat = feat + nn.functional.interpolate(f(feats[j + 1]), scale_factor=2 ** (j + 1), mode="nearest")
        p = self.cv3(self.cv2(self.upsample(self.cv1(self.feat_fuse(feat)))))
        return (p, self.semseg(feat)) if self.training else (p, None)


_LOG_2PI = math.log(2 * math.pi)  # 2-D standard normal: log N(z) = -|z|^2 / 2 - log(2 pi)


def _coupling_net(hidden, bounded):
    """2 -> hidden -> hidden -> 2 MLP; the log-scale nets end in tanh (bounded scales)"""
    layers = [nn.Linear(2, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2)]
    return nn.Sequential(*layers, nn.Tanh()) if bounded else nn.Sequential(*layers)


class RealNVP(nn.Module):
    """2-D RealNVP flow (6 alternating-mask affine couplings), the learned error density of the residual
    log-likelihood keypoint loss (ultralytics / mmpose RealNVP); log_prob(x) = log N(f(x); 0, I) + log |det df/dx|"""

    def __init__(self, hidden=64, num_layers=6):
        super().__init__()
        rows = 2 * (num_layers // 2)  # coupling i keeps coordinate i % 2 + 1 fixed: masks [0, 1], [1, 0], ...
        self.register_buffer("mask", (torch.arange(rows)[:, None] + torch.arange(2)).remainder(2).float())
        self.s = nn.ModuleList([_coupling_net(hidden, True) for _ in range(num_layers)])  # log scales
        self.t = nn.ModuleList([_coupling_net(hidden, False) for _ in range(num_layers)])  # shifts
        for lin in [m for m in self.modules() if isinstance(m, nn.Linear)]:  # near-identity flow at the start
            nn.init.xavier_uniform_(lin.weight, gain=0.01)

    def log_prob(self, x):
        """x (N, 2) -> (N,) fp32"""
        if x.dtype == torch.float32 and self.s[0][0].weight.dtype != torch.float32:
            self.float()  # a half-precision copy (AMP) evaluated on fp32 errors
        z, log_det = x, x.new_zeros(x.shape[0])
        for i in range(len(self.t) - 1, -1, -1):  # data -> latent: the couplings in reverse
            fixed = self.mask[i]
            free = 1 - fixed
            z_fixed = fixed * z
            log_s = self.s[i](z_fixed) * free
            shift = self.t[i](z_fixed) * free
            z = free * (z - shift) * torch.exp(-log_s) + z_fixed
            log_det = log_det - log_s.sum(1)
        return -0.5 * z.float().pow(2).sum(-1) - _LOG_2PI + log_det


class YOLO26Head(nn.Module):
    def __init__(self, in_channels, num_classes, strides=(8, 16, 32), mask_coeffs=0, proto_channels=0,
                 num_keypoints=0, angle=False, deploy=False):
        super().__init__()
        self.num_classes = num_classes
        self.num_levels = len(in_channels)
        self.deploy = deploy
        self.branches = ("o2o",) if deploy else ("o2m", "o2o")
        self.register_buffer("strides", torch.tensor(strides, dtype=torch.float32), persistent=False)
        box_ch = max(16, in_channels[0] // 4, 4)
        cls_ch = max(in_channels[0], min(num_classes, 100))
        # the o2o towers are created as copies of the o2m towers (same initialization); deploy keeps the o2o ones only
        o2m_box = nn.ModuleList(
            nn.Sequential(ConvBNAct(c, box_ch, 3), ConvBNAct(box_ch, box_ch, 3), nn.Conv2d(box_ch, 4, 1))
            for c in in_channels)
        o2m_cls = nn.ModuleList(
            nn.Sequential(nn.Sequential(DepthwiseConvBNAct(c, c, 3), ConvBNAct(c, cls_ch, 1)),
                          nn.Sequential(DepthwiseConvBNAct(cls_ch, cls_ch, 3), ConvBNAct(cls_ch, cls_ch, 1)),
                          nn.Conv2d(cls_ch, num_classes, 1))
            for c in in_channels)
        if not deploy:
            self.o2m_box, self.o2m_cls = o2m_box, o2m_cls
        self.o2o_box = copy.deepcopy(o2m_box)
        self.o2o_cls = copy.deepcopy(o2m_cls)
        self._init_bias()
        if mask_coeffs:  # instance segmentation (Segment26): coefficient towers per branch, one shared Proto26
            c4 = max(in_channels[0] // 4, mask_coeffs)
            o2m_mask = nn.ModuleList(
                nn.Sequential(ConvBNAct(c, c4, 3), ConvBNAct(c4, c4, 3), nn.Conv2d(c4, mask_coeffs, 1)) for c in in_channels)
            if not deploy:
                self.o2m_mask = o2m_mask
            self.o2o_mask = copy.deepcopy(o2m_mask)
            self.proto = Proto26(in_channels, proto_channels, mask_coeffs, num_classes, deploy)
        self.num_keypoints = num_keypoints
        self.angle = angle
        if angle:  # oriented boxes (OBB26): angle towers like the box towers, one raw output (default init)
            c4 = max(in_channels[0] // 4, 1)
            o2m_angle = nn.ModuleList(
                nn.Sequential(ConvBNAct(c, c4, 3), ConvBNAct(c4, c4, 3), nn.Conv2d(c4, 1, 1)) for c in in_channels)
            if not deploy:
                self.o2m_angle = o2m_angle
            self.o2o_angle = copy.deepcopy(o2m_angle)
        if num_keypoints:  # pose (Pose26): keypoint towers per branch, separate keypoint / sigma outputs, one flow
            c4 = max(in_channels[0] // 4, num_keypoints * 5)
            o2m_pose = nn.ModuleList(nn.Sequential(ConvBNAct(c, c4, 3), ConvBNAct(c4, c4, 3)) for c in in_channels)
            o2m_kpts = nn.ModuleList(nn.Conv2d(c4, num_keypoints * 3, 1) for _ in in_channels)
            o2m_kpt_sigma = nn.ModuleList(nn.Conv2d(c4, num_keypoints * 2, 1) for _ in in_channels)
            if not deploy:
                self.o2m_pose, self.o2m_kpts, self.o2m_kpt_sigma = o2m_pose, o2m_kpts, o2m_kpt_sigma
            self.o2o_pose = copy.deepcopy(o2m_pose)
            self.o2o_kpts = copy.deepcopy(o2m_kpts)
            if not deploy:
                self.o2o_kpt_sigma = copy.deepcopy(o2m_kpt_sigma)
                self.flow = RealNVP()

    def _init_bias(self):
        # box distances start at 2 cells; class logits start at the prior of ~5 objects per 640x640 image
        for b in self.branches:
            boxes, logits = getattr(self, f"{b}_box"), getattr(self, f"{b}_cls")
            for box_tower, cls_tower, s in zip(boxes, logits, self.strides.tolist()):
                box_tower[-1].bias.data[:] = 2.0
                cls_tower[-1].bias.data[:] = math.log(5 / self.num_classes / (640 / s) ** 2)

    def _branch(self, feats, box_towers, cls_towers):
        bs = feats[0].shape[0]
        boxes = torch.cat([box_towers[i](feats[i]).view(bs, 4, -1) for i in range(self.num_levels)], -1)
        logits = torch.cat([cls_towers[i](feats[i]).view(bs, self.num_classes, -1)
                            for i in range(self.num_levels)], -1)
        return {"boxes": boxes, "logits": logits, "feats": feats}

    def forward(self, feats):
        if not self.training:
            out = {b: self._branch(feats, getattr(self, f"{b}_box"), getattr(self, f"{b}_cls")) for b in self.branches}
            if hasattr(self, "proto"):
                proto = self.proto(feats)[0]
                for b in self.branches:
                    out[b]["coeffs"], out[b]["proto"] = self._coeffs(feats, getattr(self, f"{b}_mask")), proto
            if self.num_keypoints:
                for b in self.branches:
                    out[b]["kpts"] = self._keypoints(feats, b)[0]
            if self.angle:
                for b in self.branches:
                    out[b]["angle"] = self._coeffs(feats, getattr(self, f"{b}_angle"))
            return out
        assert not self.deploy, "a deploy head has no o2m branch to train"
        o2o_feats = [f.detach() for f in feats]  # the o2o branch does not train the trunk
        out = {"o2m": self._branch(feats, self.o2m_box, self.o2m_cls),
               "o2o": self._branch(o2o_feats, self.o2o_box, self.o2o_cls)}
        if hasattr(self, "proto"):  # o2o: detached features and prototypes (trained by the o2m loss only)
            proto, out["sem"] = self.proto(feats)
            out["o2m"]["coeffs"], out["o2m"]["proto"] = self._coeffs(feats, self.o2m_mask), proto
            out["o2o"]["coeffs"], out["o2o"]["proto"] = self._coeffs(o2o_feats, self.o2o_mask), proto.detach()
        if self.angle:  # o2o: detached features like its box / class towers
            out["o2m"]["angle"] = self._coeffs(feats, self.o2m_angle)
            out["o2o"]["angle"] = self._coeffs(o2o_feats, self.o2o_angle)
        if self.num_keypoints:  # o2o: detached features like its box / class towers
            for b, f in (("o2m", feats), ("o2o", o2o_feats)):
                out[b]["kpts"], out[b]["kpts_sigma"] = self._keypoints(f, b)
        return out

    def _coeffs(self, feats, towers):
        bs = feats[0].shape[0]
        return torch.cat([towers[i](feats[i]).view(bs, towers[i][-1].out_channels, -1) for i in range(self.num_levels)], -1)

    def _keypoints(self, feats, b):
        """-> kpts (B, 3K, A) raw, kpts_sigma (B, 2K, A) logits (training only, else None)"""
        bs = feats[0].shape[0]
        towers, kpts = getattr(self, f"{b}_pose"), getattr(self, f"{b}_kpts")
        h = [towers[i](feats[i]) for i in range(self.num_levels)]
        out = torch.cat([kpts[i](h[i]).view(bs, kpts[i].out_channels, -1) for i in range(self.num_levels)], -1)
        if not self.training:
            return out, None
        sigma = getattr(self, f"{b}_kpt_sigma")
        return out, torch.cat([sigma[i](h[i]).view(bs, sigma[i].out_channels, -1) for i in range(self.num_levels)], -1)

    def decode_keypoints(self, branch):
        """-> (B, A, K, 3) keypoints (x, y in input pixels, visibility probability)"""
        anchors, stride_tensor = make_anchors(branch["feats"], self.strides)
        k = branch["kpts"].transpose(1, 2).reshape(branch["kpts"].shape[0], -1, self.num_keypoints, 3)
        xy = (k[..., :2] + anchors[:, None]) * stride_tensor[:, None]
        return torch.cat((xy, k[..., 2:].sigmoid()), -1)

    def extra(self, branch):
        """per-anchor values the post-processor appends to the detections: mask coefficients or decoded keypoints"""
        if "coeffs" in branch:
            return branch["coeffs"].transpose(1, 2).float()
        if "kpts" in branch:
            return self.decode_keypoints(branch).flatten(2).float()
        if "angle" in branch:
            return branch["angle"].transpose(1, 2).float()
        return None

    def decode(self, branch):
        """-> (B, A, 4) xyxy boxes in input pixels (oriented boxes: rotated x, y, w, h), (B, A, C) class probabilities"""
        anchors, stride_tensor = make_anchors(branch["feats"], self.strides)
        if self.angle:
            boxes = dist2rbox(branch["boxes"].transpose(1, 2), branch["angle"].transpose(1, 2), anchors) * stride_tensor
            return boxes, branch["logits"].transpose(1, 2).sigmoid()
        boxes = distance2bbox(branch["boxes"].transpose(1, 2), anchors) * stride_tensor
        return boxes, branch["logits"].transpose(1, 2).sigmoid()
