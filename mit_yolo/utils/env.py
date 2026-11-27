import os
import random

import numpy as np
import torch


def seed_all_rng(seed, deterministic=False):
    """Seed python, numpy and torch (all devices); deterministic=True also asks for reproducible kernels."""
    for seed_fn in (random.seed, np.random.seed, torch.manual_seed):
        seed_fn(seed)
    if not deterministic:
        return
    # ops without a deterministic implementation only warn; cuBLAS needs a fixed workspace to be reproducible
    torch.use_deterministic_algorithms(mode=True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.utils.deterministic.fill_uninitialized_memory = False  # no NaN-filling of every torch.empty
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED=str(seed))


def seed_worker(worker_id):
    """DataLoader worker_init_fn: derive python / numpy seeds from torch's per-worker seed"""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
