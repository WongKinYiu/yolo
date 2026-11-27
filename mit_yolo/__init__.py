import torch

# torch >= 2.14 routes a few eager ops (e.g. bmm with K = 1, hit by the segmentation loss) to Triton kernels compiled
# at first use, which needs a C compiler (machines without one crash in the segmentation loss). Keep the ATen kernels:
# the detection path never reached these overrides, so nothing else changes.
if hasattr(torch, "_native"):
    torch._native.registry.deregister_op_overrides(disable_dsl_names="triton")
