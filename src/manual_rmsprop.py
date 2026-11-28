"""An educational RMSprop optimizer, written step by step.

For every parameter tensor x with mini-batch gradient g_t at update t = 1, 2, ...:

    v_0 = 0                                          (state starts at zero)
    v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2      (moving average of squared gradients)
    x_t = x_{t-1} - lr * g_t / (sqrt(v_t) + eps)     (eps is added OUTSIDE the square root)

All operations are element-wise, so every weight gets its own effective step size
lr / (sqrt(v_t) + eps). This is exactly torch.optim.RMSprop with momentum=0,
centered=False and weight_decay=0, where PyTorch calls beta2 "alpha".

With bias_correction=True the average is divided by (1 - beta2^t) before the square root:

    v_hat_t = v_t / (1 - beta2^t),   x_t = x_{t-1} - lr * g_t / (sqrt(v_hat_t) + eps)

This variant equals torch.optim.Adam with betas=(0, beta2). That is the optimizer the
original paper's code used, so the two variants show how "RMSprop" and "Adam with
beta1 = 0" differ: only in the bias correction. Without bias correction the first update
is about lr / sqrt(1 - beta2) per weight, because v_1 = (1 - beta2) * g_1^2 is small.

The tests in tests/test_optimizers.py check both variants against PyTorch over many steps.
"""
from __future__ import annotations

import torch


class ManualRMSprop(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3, alpha: float = 0.99, eps: float = 1e-8,
                 bias_correction: bool = False):
        if lr <= 0:
            raise ValueError(f"invalid learning rate {lr}")
        if not 0.0 <= alpha < 1.0:
            raise ValueError(f"alpha (beta2) must be in [0, 1), got {alpha}")
        if eps < 0:
            raise ValueError(f"invalid eps {eps}")
        defaults = dict(lr=lr, alpha=alpha, eps=eps, bias_correction=bias_correction)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, alpha, eps = group["lr"], group["alpha"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if not state:  # first update of this tensor: v_0 = 0
                    state["step"] = 0
                    state["square_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["step"] += 1
                square_avg = state["square_avg"]

                # v_t = alpha * v_{t-1} + (1 - alpha) * g_t^2
                square_avg.mul_(alpha).addcmul_(grad, grad, value=1 - alpha)

                if group["bias_correction"]:
                    # sqrt(v_t / (1 - alpha^t)) + eps, in the same order of operations as torch.optim.Adam
                    denom = (square_avg.sqrt() / (1 - alpha ** state["step"]) ** 0.5).add_(eps)
                else:
                    # sqrt(v_t) + eps, as in torch.optim.RMSprop
                    denom = square_avg.sqrt().add_(eps)

                # x_t = x_{t-1} - lr * g_t / denom
                p.addcdiv_(grad, denom, value=-lr)
        return loss
