"""Evaluation helpers and the empirical stability indicators (definitions: docs/methodology.md).

None of these indicators proves convergence. They describe what happened during a
finite number of updates.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

VAL_ACC_THRESHOLDS = (0.85, 0.88, 0.90)  # fixed after the local pilot, before any main run
SPIKE_FACTOR = 2.0
EARLY_STEPS = 1000
EVAL_CHUNK = 2000


@torch.no_grad()
def evaluate(model, x: torch.Tensor, y: torch.Tensor, chunk: int = EVAL_CHUNK) -> dict:
    """Mean cross-entropy loss and accuracy (fraction correct) on (x, y)."""
    model.eval()
    total_loss = torch.zeros((), device=x.device)
    correct = torch.zeros((), dtype=torch.long, device=x.device)
    for start in range(0, len(x), chunk):
        logits = model(x[start:start + chunk])
        target = y[start:start + chunk]
        total_loss += F.cross_entropy(logits, target, reduction="sum")
        correct += (logits.argmax(dim=1) == target).sum()
    return {"loss": total_loss.item() / len(x), "acc": correct.item() / len(x)}


def probe_metrics(model, x: torch.Tensor, y: torch.Tensor, chunk: int = EVAL_CHUNK) -> dict:
    """Loss, accuracy and the norm of the FULL-BATCH gradient on the fixed probe subset.

    The full-batch gradient of the mean loss over the probe images is accumulated
    chunk by chunk. A stationary point is a point where this gradient is zero, so this is
    the empirical counterpart of the paper's ||grad f(x)||. The gradients are cleared
    afterwards, so the optimizer never sees them.
    """
    model.eval()
    model.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=x.device)
    correct = torch.zeros((), dtype=torch.long, device=x.device)
    with torch.enable_grad():
        for start in range(0, len(x), chunk):
            logits = model(x[start:start + chunk])
            target = y[start:start + chunk]
            loss = F.cross_entropy(logits, target, reduction="sum") / len(x)
            loss.backward()
            total_loss += loss.detach()
            correct += (logits.detach().argmax(dim=1) == target).sum()
    grad_norm = global_grad_norm(model)
    model.zero_grad(set_to_none=True)
    return {"loss": total_loss.item(), "acc": correct.item() / len(x), "grad_norm": grad_norm}


def global_grad_norm(model) -> float:
    """L2 norm of all parameter gradients together (as one long vector)."""
    norms = [p.grad.detach().norm(2) for p in model.parameters() if p.grad is not None]
    if not norms:
        return 0.0
    return torch.linalg.vector_norm(torch.stack(norms), 2).item()


@torch.no_grad()
def global_param_norm(model) -> float:
    return torch.linalg.vector_norm(torch.stack([p.norm(2) for p in model.parameters()]), 2).item()


@torch.no_grad()
def all_finite(model) -> bool:
    return all(bool(torch.isfinite(p).all()) for p in model.parameters())


def _finite(values):
    return [v for v in values if v is not None and math.isfinite(v)]


def stability_indicators(metric_rows: list[dict], step_rows: list[dict],
                         thresholds=VAL_ACC_THRESHOLDS, spike_factor: float = SPIKE_FACTOR,
                         early_steps: int = EARLY_STEPS) -> dict:
    """Empirical indicators computed from one run's records (definitions in docs/methodology.md).

    metric_rows: evaluation rows (kind "epoch" with epoch 0 = before training, or "milestone").
    step_rows:   mini-batch rows logged every few updates (step, epoch, batch_loss, grad_norm, lr).
    """
    out: dict = {}
    epoch_rows = [r for r in metric_rows if r["kind"] == "epoch"]
    probe = [r["probe_loss"] for r in epoch_rows]
    initial = probe[0]
    finite_probe = _finite(probe)

    # Probe-loss spikes relative to the best value so far, and epochs where the loss went up.
    max_ratio, running_min = 1.0, initial
    for value in probe[1:]:
        if value is None or not math.isfinite(value):
            break
        max_ratio = max(max_ratio, value / running_min)
        running_min = min(running_min, value)
    increases = sum(1 for prev, cur in zip(finite_probe, finite_probe[1:]) if cur > prev)
    final = finite_probe[-1]
    out["max_loss_spike_ratio"] = max_ratio
    out["loss_increase_epochs"] = increases
    out["loss_reduction_ratio"] = final / initial if len(finite_probe) > 1 else None
    out["unstable"] = bool(max_ratio > spike_factor or (len(finite_probe) > 1 and final > initial))

    # First evaluation point that reaches each validation-accuracy threshold (None = never reached).
    evals = sorted((r for r in metric_rows if r["step"] > 0 and r.get("val_acc") is not None),
                   key=lambda r: r["step"])
    for threshold in thresholds:
        tag = round(threshold * 100)
        first_epoch = next((r for r in epoch_rows[1:] if r["val_acc"] >= threshold), None)
        first_eval = next((r for r in evals if r["val_acc"] >= threshold), None)
        out[f"epochs_to_val_{tag}"] = first_epoch["epoch"] if first_epoch else None
        out[f"steps_to_val_{tag}"] = first_eval["step"] if first_eval else None

    # Early transient: largest mini-batch loss in the first `early_steps` updates vs. the initial loss.
    early = [r["batch_loss"] for r in step_rows if r["step"] <= early_steps]
    out["nonfinite_batch_loss"] = any(v is None or not math.isfinite(v) for v in (r["batch_loss"] for r in step_rows))
    finite_early = _finite(early)
    out["early_spike_ratio"] = max(finite_early) / initial if finite_early else None

    # Oscillation in the last epoch: coefficient of variation of the logged mini-batch losses.
    out["late_batch_loss_cv"] = None
    if step_rows:
        last_epoch = max(r["epoch"] for r in step_rows)
        late = np.array(_finite(r["batch_loss"] for r in step_rows if r["epoch"] == last_epoch))
        if len(late) > 1 and late.mean() > 0:
            out["late_batch_loss_cv"] = float(late.std() / late.mean())
    return out
