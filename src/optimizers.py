"""Optimizer factory and learning-rate schedules.

Terminology: the paper's beta2 is called `alpha` in torch.optim.RMSprop.

  rmsprop         torch.optim.RMSprop(alpha=beta2, momentum=0, centered=False, weight_decay=0, eps=1e-8)
  adam            torch.optim.Adam(betas=(0.9, 0.999), weight_decay=0, eps=1e-8): standard baseline
  adam_b1zero     torch.optim.Adam(betas=(0, beta2)): "paper-code style" Adam without first-moment
                  momentum, as in the original code. It equals RMSprop with zero-initialized v plus bias
                  correction, i.e. the paper's Algorithm 2 (supplementary printed p. 15 = PDF p. 5), not Algorithm 1.
  sgd             torch.optim.SGD(momentum=0, weight_decay=0): plain mini-batch SGD
  manual_rmsprop  src/manual_rmsprop.py, the educational re-implementation
"""
from __future__ import annotations

import math

import torch

from src.manual_rmsprop import ManualRMSprop

OPTIMIZERS = ("rmsprop", "adam", "adam_b1zero", "sgd", "manual_rmsprop")
SCHEDULES = ("constant", "upstream_epoch_invsqrt", "iter_invsqrt")


def build_optimizer(cfg: dict, params) -> torch.optim.Optimizer:
    name = cfg["optimizer"]
    lr = cfg["lr"]
    eps = cfg.get("eps") if cfg.get("eps") is not None else 1e-8
    weight_decay = cfg.get("weight_decay") or 0.0
    momentum = cfg.get("momentum") or 0.0
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, alpha=cfg["beta2"], eps=eps, weight_decay=weight_decay,
                                   momentum=momentum, centered=bool(cfg.get("centered") or False))
    if name == "adam":
        beta1 = cfg.get("beta1") if cfg.get("beta1") is not None else 0.9
        beta2 = cfg.get("beta2") if cfg.get("beta2") is not None else 0.999
        return torch.optim.Adam(params, lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=weight_decay)
    if name == "adam_b1zero":
        return torch.optim.Adam(params, lr=lr, betas=(0.0, cfg["beta2"]), eps=eps, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if name == "manual_rmsprop":
        return ManualRMSprop(params, lr=lr, alpha=cfg["beta2"], eps=eps,
                             bias_correction=bool(cfg.get("bias_correction") or False))
    raise ValueError(f"unknown optimizer {name!r}; choose one of {OPTIMIZERS}")


def learning_rate(schedule: str, base_lr: float, epoch: int, step: int) -> float:
    """Learning rate for the update about to happen.

    epoch: 0-based index of the epoch being trained; step: 1-based index of the update.
      constant                base_lr
      upstream_epoch_invsqrt  the schedule the original code actually uses (verified at commit
                              d4eef8f): after epoch e it sets lr = base_lr / sqrt(1 + e), so
                              epoch e trains with base_lr / sqrt(max(1, e)), and epochs 0 and 1
                              both use base_lr.
      iter_invsqrt            a per-update reading of eta_t = eta_1 / sqrt(t), where t counts optimizer
                              updates. The paper uses this form only for full-batch RMSprop (Theorems 4.1
                              and 4.2, n = 1). Its mini-batch algorithms use eta_{k*n}, which is constant
                              within each epoch k: the same per-epoch 1/sqrt(k) shape as
                              upstream_epoch_invsqrt, apart from a constant factor and a one-epoch shift.
    """
    if schedule == "constant":
        return base_lr
    if schedule == "upstream_epoch_invsqrt":
        return base_lr / math.sqrt(max(1, epoch))
    if schedule == "iter_invsqrt":
        return base_lr / math.sqrt(step)
    raise ValueError(f"unknown schedule {schedule!r}; choose one of {SCHEDULES}")
