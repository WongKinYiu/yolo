"""
Process-group helpers for multi-GPU training (launched with torchrun). With a single process every function is a
no-op.

    torchrun --nproc_per_node 2 tools/train.py --config-file configs/yolo26x_coco.yaml SOLVER.IMS_PER_BATCH 128

SOLVER.IMS_PER_BATCH stays the global batch (each process loads IMS_PER_BATCH / world_size images).
"""

import os

import torch
import torch.distributed as dist


def get_world_size():
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def get_rank():
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def is_main_process():
    return get_rank() == 0


def synchronize():
    if get_world_size() > 1:
        dist.barrier()


def init_distributed():
    """join the torchrun process group (NCCL); returns the local rank, or None when not launched by torchrun"""
    if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return None
    local_rank = int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count()
    torch.cuda.set_device(local_rank)
    backend = os.environ.get("RBG_DIST_BACKEND", "nccl")  # "gloo" lets processes share one GPU (testing only)
    dist.init_process_group(backend, **({"device_id": torch.device(f"cuda:{local_rank}")} if backend == "nccl" else {}))
    return local_rank
