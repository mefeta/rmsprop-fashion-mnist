import pytest
import torch
import torch.nn.functional as F
from torch import nn

from src.metrics import evaluate, global_grad_norm, probe_metrics, stability_indicators
from src.model import build_model


def test_evaluate_known_values():
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 0.0], [1.0, 0.0, 5.0], [0.0, 0.0, 1.0]])
    labels = torch.tensor([0, 1, 0, 2])
    result = evaluate(nn.Identity(), logits, labels, chunk=3)
    assert result["acc"] == 0.75
    assert result["loss"] == pytest.approx(F.cross_entropy(logits, labels).item(), rel=1e-6)


def test_probe_metrics_equal_the_full_batch_gradient():
    model = build_model(0)
    x, y = torch.randn(50, 1, 28, 28), torch.randint(0, 10, (50,))
    result = probe_metrics(model, x, y, chunk=16)
    assert all(p.grad is None for p in model.parameters()), "probe gradients must not reach the optimizer"
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    assert result["grad_norm"] == pytest.approx(global_grad_norm(model), rel=1e-5)
    assert result["loss"] == pytest.approx(loss.item(), rel=1e-5)


def rows(probe_losses, val_accs, steps_per_epoch=100):
    return [{"kind": "epoch", "epoch": e, "step": e * steps_per_epoch, "probe_loss": p, "val_acc": v}
            for e, (p, v) in enumerate(zip(probe_losses, val_accs))]


def test_indicators_for_a_smooth_run():
    out = stability_indicators(rows([2.3, 1.0, 0.8, 0.7], [0.1, 0.80, 0.86, 0.89]), [])
    assert out["unstable"] is False and out["loss_increase_epochs"] == 0
    assert out["epochs_to_val_85"] == 2 and out["steps_to_val_85"] == 200
    assert out["epochs_to_val_88"] == 3
    assert out["loss_reduction_ratio"] == pytest.approx(0.7 / 2.3)


def test_indicators_for_a_spike_and_a_threshold_never_reached():
    out = stability_indicators(rows([2.3, 1.0, 2.5, 0.9], [0.1, 0.5, 0.4, 0.6]), [])
    assert out["max_loss_spike_ratio"] == pytest.approx(2.5)
    assert out["unstable"] is True and out["loss_increase_epochs"] == 1
    assert out["epochs_to_val_85"] is None and out["steps_to_val_85"] is None


def test_final_loss_above_initial_is_unstable():
    assert stability_indicators(rows([2.3, 2.0, 2.4], [0.1, 0.2, 0.1]), [])["unstable"] is True


def test_milestone_rows_count_for_steps_to_threshold():
    metric_rows = rows([2.3, 0.9], [0.1, 0.9]) + [{"kind": "milestone", "epoch": 0.5, "step": 50,
                                                   "probe_loss": 1.0, "val_acc": 0.86}]
    out = stability_indicators(metric_rows, [])
    assert out["steps_to_val_85"] == 50 and out["epochs_to_val_85"] == 1


def test_early_spike_and_late_oscillation():
    step_rows = [{"step": s, "epoch": 1 if s < 100 else 2, "batch_loss": loss, "grad_norm": 1.0, "lr": 1e-3}
                 for s, loss in [(0, 2.3), (10, 4.6), (20, 1.5), (100, 0.5), (110, 0.7), (120, 0.6)]]
    out = stability_indicators(rows([2.3, 1.0, 0.6], [0.1, 0.8, 0.85]), step_rows)
    assert out["early_spike_ratio"] == pytest.approx(4.6 / 2.3)
    late = torch.tensor([0.5, 0.7, 0.6], dtype=torch.float64)
    assert out["late_batch_loss_cv"] == pytest.approx((late.std(correction=0) / late.mean()).item())
