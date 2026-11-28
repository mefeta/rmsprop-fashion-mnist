import pytest
import torch

from src.data import load_data
from src.experiment_runner import finalize

CPU = torch.device("cpu")


@pytest.fixture(scope="session")
def small_data():
    """Real Fashion-MNIST: a stratified 1,000-image training subset, 200 probe images, full validation set."""
    return load_data(CPU, train_subset=1000, probe_size=200)


def make_cfg(data, **overrides) -> dict:
    """A small but complete configuration for training tests (10 updates per epoch)."""
    cfg = {"optimizer": "rmsprop", "beta2": 0.99, "lr": 1e-3, "batch_size": 100, "epochs": 2, "seed": 42,
           "train_subset": 1000, "probe_size": 200, "log_every": 2, "milestone_steps": [5]}
    cfg.update(overrides)
    return finalize(cfg, data.split_id, len(data.y_train))
