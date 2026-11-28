"""Fashion-MNIST: loading, the fixed train/validation split, normalization and an in-memory batcher.

The official 60,000-image training set is split once into 50,000 training and 10,000
validation images, stratified by class with numpy seed 0. The indices are stored in
splits/, so every experiment uses exactly the same split, locally or on Colab.
Inside the training split a fixed, stratified 10,000-image "probe" subset is used to
measure the full-batch loss and gradient norm in the same way for every run.

The official 10,000-image test set is never used to choose anything. It is read in four places:
- load_test_data(): the final evaluation in src/evaluate.py, after the model selection is committed;
- the demo, the CLI demo and the notebook: displaying images and predictions of the final model;
- the class-balance figure in src/plotting.py: test labels only, counted per class.

Run `python -m src.data --create-split` once to download the data and create the split.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision

from src.utils import DATA_DIR, SPLITS_DIR, read_json, utc_now, write_json

CLASS_NAMES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")
NUM_CLASSES = len(CLASS_NAMES)
SPLIT_NAME = "fashion_mnist_split_seed0"
SPLIT_SEED = 0
VAL_PER_CLASS = 1000
PROBE_PER_CLASS = 1000


def load_raw(train: bool, root: Path = DATA_DIR, download: bool = True):
    """Return (images uint8 [N, 28, 28], labels int64 [N]) of the official training or test set."""
    dataset = torchvision.datasets.FashionMNIST(root=str(root), train=train, download=download)
    return dataset.data, dataset.targets


def stratified_pick(labels: np.ndarray, pool: np.ndarray, per_class: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Pick `per_class` indices of every class from `pool` without replacement (sorted)."""
    chosen = []
    for c in range(NUM_CLASSES):
        members = pool[labels[pool] == c]
        if len(members) < per_class:
            raise ValueError(f"class {c} has only {len(members)} samples but {per_class} were requested")
        chosen.append(rng.choice(members, size=per_class, replace=False))
    return np.sort(np.concatenate(chosen))


def make_split(labels: np.ndarray, seed: int = SPLIT_SEED):
    """Stratified validation set (1,000 per class), the rest for training, and a probe subset of it."""
    rng = np.random.default_rng(seed)
    all_idx = np.arange(len(labels))
    val_idx = stratified_pick(labels, all_idx, VAL_PER_CLASS, rng)
    train_idx = np.setdiff1d(all_idx, val_idx)
    probe_idx = stratified_pick(labels, train_idx, PROBE_PER_CLASS, rng)
    return train_idx, val_idx, probe_idx


def split_digest(train_idx, val_idx, probe_idx) -> str:
    digest = hashlib.sha256()
    for part in (train_idx, val_idx, probe_idx):
        digest.update(np.asarray(part, dtype=np.int64).tobytes())
    return digest.hexdigest()


def pixel_stats(images: torch.Tensor, indices: np.ndarray) -> tuple[float, float]:
    """Mean and population standard deviation of pixel values scaled to [0, 1] (float64)."""
    pixels = images[torch.from_numpy(indices)].to(torch.float64) / 255.0
    return pixels.mean().item(), pixels.std(correction=0).item()


def create_split(images: torch.Tensor, labels: torch.Tensor, out_dir: Path = SPLITS_DIR) -> dict:
    """Create and save the split, its SHA-256 and the training-only normalization statistics."""
    labels_np = labels.numpy()
    train_idx, val_idx, probe_idx = make_split(labels_np)
    mean, std = pixel_stats(images, train_idx)
    digest = split_digest(train_idx, val_idx, probe_idx)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{SPLIT_NAME}.npz", train=train_idx.astype(np.int32),
                        val=val_idx.astype(np.int32), probe=probe_idx.astype(np.int32))
    counts = {name: np.bincount(labels_np[idx], minlength=NUM_CLASSES).tolist()
              for name, idx in (("train", train_idx), ("val", val_idx), ("probe", probe_idx))}
    meta = {
        "split_id": f"fmnist-50k10k-seed{SPLIT_SEED}-{digest[:8]}",
        "sha256": digest,
        "seed": SPLIT_SEED,
        "source": "torchvision.datasets.FashionMNIST(train=True), the official 60,000-image training set",
        "sizes": {"train": int(len(train_idx)), "val": int(len(val_idx)), "probe": int(len(probe_idx))},
        "per_class": counts,
        "normalization": {"mean": mean, "std": std,
                          "computed_on": "training split only (50,000 images); pixels scaled to [0, 1]; population std"},
        "created": utc_now(),
        "note": "The official 10,000-image test set is not part of this split. It is used only after model selection.",
    }
    write_json(out_dir / f"{SPLIT_NAME}.json", meta)
    return meta


def load_split(split_dir: Path = SPLITS_DIR) -> dict:
    """Load the stored split and check its indices against the recorded SHA-256."""
    arrays = np.load(split_dir / f"{SPLIT_NAME}.npz")
    meta = read_json(split_dir / f"{SPLIT_NAME}.json")
    train_idx, val_idx, probe_idx = (arrays[key].astype(np.int64) for key in ("train", "val", "probe"))
    if split_digest(train_idx, val_idx, probe_idx) != meta["sha256"]:
        raise RuntimeError("The split indices do not match their recorded SHA-256: the split file is corrupted.")
    return {**meta, "train": train_idx, "val": val_idx, "probe": probe_idx}


def normalize(images: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """uint8 [N, 28, 28] -> float32 [N, 1, 28, 28], standardized with the training statistics."""
    return ((images.to(torch.float32) / 255.0 - mean) / std).unsqueeze(1)


@dataclass
class FashionMNISTData:
    """Training, validation and probe tensors, already on the training device."""
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_probe: torch.Tensor
    y_probe: torch.Tensor
    split_id: str
    mean: float
    std: float


def load_data(device: torch.device, train_subset: int | None = None, probe_size: int = 10_000,
              root: Path = DATA_DIR, download: bool = True) -> FashionMNISTData:
    """Load the training split (optionally a fixed stratified subset), the validation split and the probe set.

    The validation split is always the full 10,000 images. With `train_subset`, both the
    training images and the probe images are drawn from the subset, stratified by class.
    """
    images, labels = load_raw(train=True, root=root, download=download)
    split = load_split()
    labels_np = labels.numpy()
    if np.bincount(labels_np[split["val"]], minlength=NUM_CLASSES).tolist() != split["per_class"]["val"]:
        raise RuntimeError("The dataset labels do not match the stored split (different dataset version?).")
    if probe_size % NUM_CLASSES:
        raise ValueError("probe_size must be a multiple of 10 (stratified)")
    train_idx, probe_idx = split["train"], split["probe"]
    if train_subset is not None:
        if train_subset % NUM_CLASSES:
            raise ValueError("train_subset must be a multiple of 10 (stratified)")
        train_idx = stratified_pick(labels_np, train_idx, train_subset // NUM_CLASSES, np.random.default_rng(1))
        probe_idx = stratified_pick(labels_np, train_idx, min(probe_size, train_subset) // NUM_CLASSES,
                                    np.random.default_rng(2))
    elif probe_size != len(probe_idx):
        probe_idx = stratified_pick(labels_np, probe_idx, probe_size // NUM_CLASSES, np.random.default_rng(2))

    mean, std = split["normalization"]["mean"], split["normalization"]["std"]
    x_all = normalize(images, mean, std)

    def take(idx):
        index = torch.from_numpy(idx)
        return x_all[index].to(device), labels[index].to(device)

    x_train, y_train = take(train_idx)
    x_val, y_val = take(split["val"])
    x_probe, y_probe = take(probe_idx)
    return FashionMNISTData(x_train, y_train, x_val, y_val, x_probe, y_probe, split["split_id"], mean, std)


def load_test_data(device: torch.device, root: Path = DATA_DIR, download: bool = True):
    """The official 10,000-image TEST set, normalized with the training statistics.

    Only for the final evaluation after model selection (src/evaluate.py) and the demo.
    Never use it to choose hyperparameters.
    """
    images, labels = load_raw(train=False, root=root, download=download)
    split = load_split()
    x = normalize(images, split["normalization"]["mean"], split["normalization"]["std"])
    return x.to(device), labels.to(device)


class EpochBatcher:
    """Mini-batch indices with a new random order every epoch.

    Same behaviour as DataLoader(shuffle=True, drop_last=False): every sample is used
    exactly once per epoch and the last batch may be smaller. The order comes from a
    dedicated generator, so it does not depend on anything else that uses randomness.
    """

    def __init__(self, num_samples: int, batch_size: int, seed: int, device: torch.device):
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.device = device
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return math.ceil(self.num_samples / self.batch_size)

    def epoch(self):
        order = torch.randperm(self.num_samples, generator=self.generator)
        return order.to(self.device).split(self.batch_size)

    def state_dict(self) -> dict:
        return {"generator": self.generator.get_state()}

    def load_state_dict(self, state: dict) -> None:
        self.generator.set_state(state["generator"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Fashion-MNIST and create the fixed train/validation split.")
    parser.add_argument("--create-split", action="store_true", help="create splits/ (refuses to overwrite)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing split (changes every run id!)")
    args = parser.parse_args()
    images, labels = load_raw(train=True)
    test_images, _ = load_raw(train=False)  # download the test files too, so the demo works offline later
    print(f"Fashion-MNIST: {len(images)} training images, {len(test_images)} test images in {DATA_DIR}")
    if args.create_split:
        target = SPLITS_DIR / f"{SPLIT_NAME}.npz"
        if target.exists() and not args.force:
            print(f"{target} already exists; verifying it instead.")
        else:
            create_split(images, labels)
        split = load_split()
        print(f"split {split['split_id']}: {split['sizes']}  mean={split['normalization']['mean']:.6f} "
              f"std={split['normalization']['std']:.6f}")


if __name__ == "__main__":
    main()
