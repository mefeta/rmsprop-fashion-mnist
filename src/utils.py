"""Shared helpers: project paths, devices, numerical settings, hashing, file I/O, environment info."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

# cuBLAS reads this once, before the first CUDA call; it is needed for deterministic
# matrix products on GPUs (DECISIONS.md D-011). Harmless on CPU and MPS.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = PROJECT_ROOT / "splits"
CONFIGS_DIR = PROJECT_ROOT / "configs"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RESULTS_DIR = PROJECT_ROOT / "results"
SEEDS = (42, 123, 2026)


def resolve_device(name: str = "auto") -> torch.device:
    """'auto' picks CUDA (Colab GPU), then Apple MPS, then CPU."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available.")
    return device


def configure_numerics(device: torch.device) -> None:
    """Strict float32 and deterministic kernels wherever PyTorch provides them.

    TF32 is turned off because it silently lowers the precision of float32 matrix
    products on recent NVIDIA GPUs. On CPU every kernel we use is deterministic, so
    PyTorch is asked to raise an error otherwise; on CUDA and MPS it only warns.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=device.type != "cpu")


def synchronize(device: torch.device) -> None:
    """Wait for queued GPU work, so wall-clock timings are honest."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def stable_hash(obj, length: int = 8) -> str:
    """Short SHA-256 of a JSON-serialisable object (key order does not matter)."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def tensors_hash(tensors, length: int = 16) -> str:
    """SHA-256 over the raw bytes of tensors, e.g. to prove two models start from identical weights."""
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()[:length]


def clean_for_json(obj):
    """Replace NaN and infinity by None so that the files stay valid JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {key: clean_for_json(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(value) for value in obj]
    return obj


def write_json(path, obj) -> None:
    """Write JSON atomically (temporary file + rename), so a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(clean_for_json(obj), indent=2) + "\n")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows, columns) -> None:
    """Write rows (dicts) with a fixed column order atomically; None becomes an empty cell."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in columns})
    os.replace(tmp, path)


def read_csv(path) -> list[dict]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def environment_info(device: torch.device) -> dict:
    """Software and hardware facts recorded with every run (env.json)."""
    import torchvision

    info = {
        "timestamp": utc_now(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "num_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "colab": any(key.startswith("COLAB_") for key in os.environ),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
    return info
