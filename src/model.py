"""The small CNN used in every experiment. It has no dropout, batch norm or weight decay."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.utils import tensors_hash


class FashionCNN(nn.Module):
    """1x28x28 -> conv 3x3 (16) -> ReLU -> max-pool -> conv 3x3 (32) -> ReLU -> max-pool
    -> fully connected 1568->64 -> ReLU -> fully connected 64->10 (raw logits).

    There is no softmax at the end: nn.CrossEntropyLoss / F.cross_entropy applies
    log-softmax internally, so adding a softmax here would be a bug.
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))  # 16 x 14 x 14
        x = self.pool(F.relu(self.conv2(x)))  # 32 x 7 x 7
        x = torch.flatten(x, 1)               # 1568 features
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def build_model(seed: int) -> FashionCNN:
    """Same seed -> identical initial weights (PyTorch default initialization).

    The model is created on the CPU inside fork_rng, so the global random state of the
    caller is left untouched; move it to the training device afterwards.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = FashionCNN()
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def parameter_hash(model: nn.Module) -> str:
    """Fingerprint of the weights, recorded in every run to prove matched initializations."""
    return tensors_hash(model.parameters())
