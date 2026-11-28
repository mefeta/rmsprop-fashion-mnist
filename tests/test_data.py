import numpy as np
import pytest
import torch

from src.data import (CLASS_NAMES, EpochBatcher, load_data, load_raw, load_split, make_split, pixel_stats,
                      split_digest)

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def raw_train():
    return load_raw(train=True)


@pytest.fixture(scope="module")
def split():
    return load_split()


def test_split_sizes_disjoint_and_stratified(raw_train, split):
    _, labels = raw_train
    labels = labels.numpy()
    train, val, probe = split["train"], split["val"], split["probe"]
    assert (len(train), len(val), len(probe)) == (50_000, 10_000, 10_000)
    assert len(np.intersect1d(train, val)) == 0, "training and validation images overlap"
    assert len(np.union1d(train, val)) == 60_000, "some official training images are unused"
    assert np.isin(probe, train).all(), "the probe subset must come from the training split"
    assert np.bincount(labels[train], minlength=10).tolist() == [5000] * 10
    assert np.bincount(labels[val], minlength=10).tolist() == [1000] * 10
    assert np.bincount(labels[probe], minlength=10).tolist() == [1000] * 10
    assert len(CLASS_NAMES) == 10


def test_split_is_reproducible_from_seed(raw_train, split):
    _, labels = raw_train
    train, val, probe = make_split(labels.numpy(), seed=split["seed"])
    assert split_digest(train, val, probe) == split["sha256"]


def test_normalization_uses_training_split_only(raw_train, split):
    images, _ = raw_train
    mean, std = pixel_stats(images, split["train"])
    assert mean == pytest.approx(split["normalization"]["mean"], abs=1e-12)
    assert std == pytest.approx(split["normalization"]["std"], abs=1e-12)


def test_load_data_shapes_and_standardization():
    data = load_data(CPU)
    assert data.x_train.shape == (50_000, 1, 28, 28) and data.x_train.dtype == torch.float32
    assert data.x_val.shape == (10_000, 1, 28, 28) and data.x_probe.shape == (10_000, 1, 28, 28)
    assert data.y_train.dtype == torch.int64
    # standardized with the training statistics -> mean 0, std 1 on the training split
    assert data.x_train.mean().item() == pytest.approx(0.0, abs=1e-4)
    assert data.x_train.std(correction=0).item() == pytest.approx(1.0, abs=1e-4)


def test_train_subset_is_stratified():
    data = load_data(CPU, train_subset=1000, probe_size=200)
    assert torch.bincount(data.y_train, minlength=10).tolist() == [100] * 10
    assert torch.bincount(data.y_probe, minlength=10).tolist() == [20] * 10
    assert len(data.y_val) == 10_000  # validation set is never reduced


def test_batcher_uses_every_sample_once_per_epoch():
    batcher = EpochBatcher(103, 10, seed=0, device=CPU)
    batches = batcher.epoch()
    assert len(batcher) == 11 == len(batches)
    assert [len(b) for b in batches] == [10] * 10 + [3]  # drop_last=False
    assert sorted(torch.cat(batches).tolist()) == list(range(103))


def test_batcher_is_reproducible_and_resumable():
    first = EpochBatcher(50, 7, seed=3, device=CPU)
    epoch1 = torch.cat(first.epoch())
    state = first.state_dict()
    epoch2 = torch.cat(first.epoch())
    assert not torch.equal(epoch1, epoch2), "each epoch must use a new order"
    restored = EpochBatcher(50, 7, seed=3, device=CPU)
    restored.load_state_dict(state)
    assert torch.equal(torch.cat(restored.epoch()), epoch2)
    assert torch.equal(torch.cat(EpochBatcher(50, 7, seed=3, device=CPU).epoch()), epoch1)
