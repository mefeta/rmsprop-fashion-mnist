"""The optimizers are configured as specified, and the educational RMSprop matches PyTorch exactly."""
import copy
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from src.experiment_runner import finalize
from src.manual_rmsprop import ManualRMSprop
from src.optimizers import build_optimizer, learning_rate


def toy_problem():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 3))
    return model, torch.randn(64, 5), torch.randint(0, 3, (64,))


def train_steps(model, optimizer, x, y, steps=50):
    """A different (deterministic) mini-batch at every step; returns the weights after each step."""
    history = []
    for t in range(steps):
        idx = torch.arange(t * 8, t * 8 + 16) % len(x)
        optimizer.zero_grad()
        F.cross_entropy(model(x[idx]), y[idx]).backward()
        optimizer.step()
        history.append([p.detach().clone() for p in model.parameters()])
    return history


def assert_same_trajectory(history_a, history_b):
    for step, (params_a, params_b) in enumerate(zip(history_a, history_b), start=1):
        for a, b in zip(params_a, params_b):
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7, msg=lambda m: f"step {step}: {m}")


@pytest.mark.parametrize("eps", [1e-8, 0.1])
@pytest.mark.parametrize("alpha", [0.8, 0.99, 0.999])
def test_manual_rmsprop_matches_torch_over_many_steps(alpha, eps):
    model_a, x, y = toy_problem()
    model_b = copy.deepcopy(model_a)
    reference = torch.optim.RMSprop(model_a.parameters(), lr=1e-2, alpha=alpha, eps=eps, momentum=0,
                                    centered=False, weight_decay=0, foreach=False)
    manual = ManualRMSprop(model_b.parameters(), lr=1e-2, alpha=alpha, eps=eps)
    assert_same_trajectory(train_steps(model_a, reference, x, y), train_steps(model_b, manual, x, y))
    for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
        torch.testing.assert_close(reference.state[p_a]["square_avg"], manual.state[p_b]["square_avg"])


@pytest.mark.parametrize("beta2", [0.9, 0.99, 0.999])
def test_bias_corrected_manual_rmsprop_equals_adam_with_beta1_zero(beta2):
    """RMSprop + bias correction = Adam(betas=(0, beta2)): the optimizer of the original code."""
    model_a, x, y = toy_problem()
    model_b = copy.deepcopy(model_a)
    adam = torch.optim.Adam(model_a.parameters(), lr=1e-2, betas=(0.0, beta2), eps=1e-8, foreach=False)
    manual = ManualRMSprop(model_b.parameters(), lr=1e-2, alpha=beta2, eps=1e-8, bias_correction=True)
    assert_same_trajectory(train_steps(model_a, adam, x, y), train_steps(model_b, manual, x, y))


@pytest.mark.parametrize("make", [
    lambda p: torch.optim.RMSprop([p], lr=0.1, alpha=0.9, eps=0.1, foreach=False),
    lambda p: ManualRMSprop([p], lr=0.1, alpha=0.9, eps=0.1),
])
def test_eps_is_added_outside_the_square_root(make):
    start, grad = torch.tensor([1.0, -2.0, 3.0]), torch.tensor([0.5, -1.0, 2.0])
    p = nn.Parameter(start.clone())
    optimizer = make(p)
    p.grad = grad.clone()
    optimizer.step()
    v = (1 - 0.9) * grad**2  # v_1 from v_0 = 0
    outside = start - 0.1 * grad / (v.sqrt() + 0.1)
    inside = start - 0.1 * grad / (v + 0.1).sqrt()
    torch.testing.assert_close(p.detach(), outside)
    assert not torch.allclose(p.detach(), inside)


@pytest.mark.parametrize("alpha", [0.9, 0.99, 0.999])
def test_first_update_without_bias_correction_is_lr_over_sqrt_one_minus_beta2(alpha):
    """v starts at 0, so v_1 = (1 - beta2) g^2 and the first step is about lr / sqrt(1 - beta2) per weight."""
    grad = torch.tensor([1e-3, -0.5, 2.0, 10.0])
    for optimizer_class in (torch.optim.RMSprop, ManualRMSprop):
        p = nn.Parameter(torch.zeros(4))
        optimizer = optimizer_class([p], lr=1e-3, alpha=alpha, eps=1e-8)
        p.grad = grad.clone()
        optimizer.step()
        expected = -1e-3 / math.sqrt(1 - alpha) * torch.sign(grad)
        torch.testing.assert_close(p.detach(), expected, rtol=1e-3, atol=0)


def test_first_update_of_adam_beta1_zero_is_about_lr():
    grad = torch.tensor([1e-3, -0.5, 2.0, 10.0])
    p = nn.Parameter(torch.zeros(4))
    optimizer = torch.optim.Adam([p], lr=1e-3, betas=(0.0, 0.999), eps=1e-8)
    p.grad = grad.clone()
    optimizer.step()
    torch.testing.assert_close(p.detach(), -1e-3 * torch.sign(grad), rtol=1e-3, atol=0)


def test_factory_uses_the_specified_hyperparameters():
    params = [nn.Parameter(torch.zeros(2))]
    rmsprop = build_optimizer(finalize({"optimizer": "rmsprop", "beta2": 0.95, "lr": 1e-3, "batch_size": 128,
                                        "seed": 42}, "split", 50_000), params)
    assert isinstance(rmsprop, torch.optim.RMSprop)
    assert (rmsprop.defaults["alpha"], rmsprop.defaults["momentum"], rmsprop.defaults["centered"],
            rmsprop.defaults["eps"], rmsprop.defaults["weight_decay"]) == (0.95, 0.0, False, 1e-8, 0.0)

    adam = build_optimizer(finalize({"optimizer": "adam", "lr": 1e-3, "batch_size": 128, "seed": 42},
                                    "split", 50_000), params)
    assert isinstance(adam, torch.optim.Adam) and adam.defaults["betas"] == (0.9, 0.999)
    assert adam.defaults["weight_decay"] == 0.0 and adam.defaults["eps"] == 1e-8

    paper_adam = build_optimizer(finalize({"optimizer": "adam_b1zero", "beta2": 0.99, "lr": 1e-3,
                                           "batch_size": 128, "seed": 42}, "split", 50_000), params)
    assert paper_adam.defaults["betas"] == (0.0, 0.99)

    sgd = build_optimizer(finalize({"optimizer": "sgd", "lr": 1e-2, "batch_size": 128, "seed": 42},
                                   "split", 50_000), params)
    assert isinstance(sgd, torch.optim.SGD) and sgd.defaults["momentum"] == 0.0
    assert sgd.defaults["weight_decay"] == 0.0

    with pytest.raises(ValueError):
        build_optimizer({"optimizer": "lion", "lr": 1e-3}, params)


def test_upstream_schedule_reproduces_the_original_code():
    """The original training loop finishes an epoch and then sets lr = base / sqrt(1 + epoch)."""
    base, lr, used = 1e-3, 1e-3, []
    for epoch in range(6):
        used.append(lr)
        lr = base / math.sqrt(1 + epoch)
    assert [learning_rate("upstream_epoch_invsqrt", base, e, 1) for e in range(6)] == pytest.approx(used)


def test_other_schedules():
    assert learning_rate("constant", 1e-3, 7, 500) == 1e-3
    assert learning_rate("iter_invsqrt", 1e-3, 0, 1) == pytest.approx(1e-3)
    assert learning_rate("iter_invsqrt", 1e-3, 3, 400) == pytest.approx(5e-5)
    with pytest.raises(ValueError):
        learning_rate("cosine", 1e-3, 0, 1)
