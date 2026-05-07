"""
Utilities: ModelEMA, FlatCosineLRScheduler, distributed helpers.
Ported from EdgeCrafter's engine/optim/ modules.
"""

import math
import os
from copy import deepcopy
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn as nn


# ---------------------------------------------------------------------------
# Distributed utils
# ---------------------------------------------------------------------------

def setup_distributed(seed=0):
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
        torch.manual_seed(seed + rank)
        return rank, world_size, local_rank
    else:
        torch.manual_seed(seed)
        return 0, 1, 0


def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def get_world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def save_on_master(state, path):
    if is_main_process():
        torch.save(state, path)


# ---------------------------------------------------------------------------
# ModelEMA (from EdgeCrafter)
# ---------------------------------------------------------------------------

class ModelEMA:
    """Exponential Moving Average of model parameters."""

    def __init__(self, model, decay=0.9999, warmups=1000):
        self.module = deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.warmups = warmups
        self.updates = 0
        if warmups == 0:
            self.decay_fn = lambda x: decay
        else:
            self.decay_fn = lambda x: decay * (1 - math.exp(-x / warmups))

    def update(self, model):
        with torch.no_grad():
            self.updates += 1
            d = self.decay_fn(self.updates)
            msd = model.state_dict()
            for k, v in self.module.state_dict().items():
                if v.dtype.is_floating_point:
                    v *= d
                    v += (1 - d) * msd[k].detach()

    def state_dict(self):
        return {"module": self.module.state_dict(), "updates": self.updates}

    def load_state_dict(self, state):
        self.module.load_state_dict(state["module"])
        if "updates" in state:
            self.updates = state["updates"]


# ---------------------------------------------------------------------------
# FlatCosineLRScheduler (from EdgeCrafter)
# ---------------------------------------------------------------------------

def flat_cosine_schedule(total_iter, warmup_iter, flat_iter, no_aug_iter,
                         current_iter, init_lr, min_lr):
    if current_iter <= warmup_iter:
        return init_lr * (current_iter / float(warmup_iter)) ** 2 if warmup_iter > 0 else init_lr
    elif warmup_iter < current_iter <= flat_iter:
        return init_lr
    elif current_iter >= total_iter - no_aug_iter:
        return min_lr
    else:
        cosine_decay = 0.5 * (1 + math.cos(
            math.pi * (current_iter - flat_iter) / (total_iter - flat_iter - no_aug_iter)
        ))
        return min_lr + (init_lr - min_lr) * cosine_decay


class FlatCosineLRScheduler:
    """Flat + Cosine LR scheduler with warmup, following EdgeCrafter / RTMDet."""

    def __init__(self, optimizer, lr_gamma, iter_per_epoch, total_epochs,
                 warmup_iter, flat_epochs, no_aug_epochs=0):
        from functools import partial
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self.min_lrs = [lr * lr_gamma for lr in self.base_lrs]

        total_iter = int(iter_per_epoch * total_epochs)
        no_aug_iter = int(iter_per_epoch * no_aug_epochs)
        flat_iter = int(iter_per_epoch * flat_epochs)

        self.lr_func = partial(flat_cosine_schedule, total_iter, warmup_iter, flat_iter, no_aug_iter)

    def step(self, current_iter, optimizer):
        for i, group in enumerate(optimizer.param_groups):
            group["lr"] = self.lr_func(current_iter, self.base_lrs[i], self.min_lrs[i])
        return optimizer


# ---------------------------------------------------------------------------
# MetricLogger
# ---------------------------------------------------------------------------

class SmoothedValue:
    def __init__(self, window_size=20):
        self.deque = []
        self.window_size = window_size
        self.total = 0.0
        self.count = 0

    def update(self, value):
        self.deque.append(value)
        if len(self.deque) > self.window_size:
            self.deque.pop(0)
        self.total += value
        self.count += 1

    @property
    def avg(self):
        return sum(self.deque) / max(len(self.deque), 1)

    @property
    def global_avg(self):
        return self.total / max(self.count, 1)


class MetricLogger:
    def __init__(self):
        self.meters = {}

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            if k not in self.meters:
                self.meters[k] = SmoothedValue()
            self.meters[k].update(v)

    def __str__(self):
        parts = [f"{k}: {v.avg:.4f}" for k, v in self.meters.items()]
        return "  ".join(parts)
