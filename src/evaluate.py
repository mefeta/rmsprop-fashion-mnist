"""Final evaluation on the official TEST set (DECISIONS.md D-013, methodology §9).

  python -m src.evaluate                 # requires results/summaries/model_selection.json to be committed
  python -m src.evaluate --allow-uncommitted   # code testing only; never for the reported numbers

For every group listed under "evaluate" in model_selection.json, the best-validation checkpoints
(best.pt) are evaluated on the 10,000 test images. Nothing here is used to choose anything.

Writes:
  results/summaries/test_results.json and test_results.csv   per run and per group (mean ± SD)
  results/tables/table_test_results.{csv,md,tex}
  results/figures/fig13_confusion_matrix.*      demo model (selected configuration, seed 42)
  results/figures/fig14_example_predictions.*   correct and incorrect test images of the demo model
  results/summaries/demo_test_predictions.csv   predictions of the demo model
  models/final_model.pt and models/final_model.json   the demo model used by the dashboard
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data import CLASS_NAMES, load_raw, load_split, load_test_data
from src.model import FashionCNN
from src.utils import (EXPERIMENTS_DIR, PROJECT_ROOT, RESULTS_DIR, configure_numerics, read_json, resolve_device,
                       utc_now, write_json)

SUMMARIES_DIR = RESULTS_DIR / "summaries"
SELECTION_PATH = SUMMARIES_DIR / "model_selection.json"
MODELS_DIR = PROJECT_ROOT / "models"


def selection_commit(path: Path = SELECTION_PATH) -> str | None:
    """Commit hash of the selection file if it is tracked by git and unchanged since that commit, else None."""
    rel = str(path.relative_to(PROJECT_ROOT))
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=PROJECT_ROOT,
                             capture_output=True).returncode == 0
    unchanged = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=PROJECT_ROOT).returncode == 0
    if not (tracked and unchanged):
        return None
    return subprocess.run(["git", "log", "-1", "--format=%H", "--", rel], cwd=PROJECT_ROOT, capture_output=True,
                          text=True).stdout.strip() or None


def load_checkpoint(path: Path, device: torch.device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = FashionCNN()
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


@torch.no_grad()
def predict(model, x: torch.Tensor, chunk: int = 2000) -> torch.Tensor:
    """Logits for all images, returned on the CPU."""
    return torch.cat([model(x[i:i + chunk]).cpu() for i in range(0, len(x), chunk)])


def score(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    labels = labels.cpu()
    preds = logits.argmax(dim=1)
    per_class = [float((preds[labels == c] == c).float().mean()) for c in range(len(CLASS_NAMES))]
    return {"test_loss": float(F.cross_entropy(logits, labels)), "test_acc": float((preds == labels).float().mean()),
            "per_class_acc": per_class}


def confusion_matrix(preds: np.ndarray, labels: np.ndarray, num_classes: int = len(CLASS_NAMES)) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(matrix, (labels, preds), 1)
    return matrix


def evaluate_groups(selection: dict, x: torch.Tensor, y: torch.Tensor, runs_root: Path, device: torch.device):
    """Evaluate every run of every group; returns (per-run rows, per-group rows, logits of the demo run)."""
    run_rows, group_rows, demo_logits = [], [], None
    seen: dict[tuple, dict] = {}
    for group in selection["evaluate"]:
        key = tuple(sorted(group["run_ids"]))
        if key in seen:  # e.g. a tuned learning rate equal to the fixed one: same runs, report them once
            seen[key]["label"] += f" (= {group['label']})"
            continue
        accs, losses = [], []
        for run_id in group["run_ids"]:
            model, state = load_checkpoint(runs_root / "checkpoints" / run_id / "best.pt", device)
            logits = predict(model, x)
            result = score(logits, y)
            summary = read_json(runs_root / "runs" / run_id / "summary.json")
            if abs(state["val_acc"] - summary["best_val_acc"]) > 1e-12:
                raise RuntimeError(f"{run_id}: checkpoint validation accuracy does not match summary.json")
            run_rows.append({"group": group["label"], "run_id": run_id, "seed": summary["seed"],
                             "best_epoch": state["epoch"], "val_acc": state["val_acc"], **result})
            accs.append(result["test_acc"])
            losses.append(result["test_loss"])
            if run_id == selection.get("demo_run_id") and demo_logits is None:
                demo_logits = logits
        group_rows.append({"label": group["label"], "n": len(accs), "run_ids": group["run_ids"],
                           "test_acc_mean": float(np.mean(accs)),
                           "test_acc_sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else None,
                           "test_loss_mean": float(np.mean(losses))})
        seen[key] = group_rows[-1]
    return run_rows, group_rows, demo_logits


def save_demo_model(selection: dict, runs_root: Path, test_acc: float | None) -> None:
    run_id = selection["demo_run_id"]
    state = torch.load(runs_root / "checkpoints" / run_id / "best.pt", map_location="cpu", weights_only=True)
    config = read_json(runs_root / "runs" / run_id / "config.json")
    split = load_split()
    meta = {"run_id": run_id, "config_key": selection["selected"]["config_key"], "best_epoch": state["epoch"],
            "val_acc": state["val_acc"], "test_acc": test_acc, "class_names": list(CLASS_NAMES),
            "normalization": split["normalization"], "split_id": split["split_id"],
            "optimizer": config["optimizer"], "beta2": config.get("beta2"), "batch_size": config["batch_size"],
            "lr": config["lr"], "seed": config["seed"], "created": utc_now(),
            "note": "Best-validation checkpoint of seed 42 of the configuration chosen by rule D-012 (c, d)."}
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save({"model": state["model"], "meta": meta}, MODELS_DIR / "final_model.pt")
    write_json(MODELS_DIR / "final_model.json", meta)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--runs-root", default=str(EXPERIMENTS_DIR))
    parser.add_argument("--allow-uncommitted", action="store_true")
    args = parser.parse_args(argv)

    selection = read_json(SELECTION_PATH)
    commit = selection_commit()
    if commit is None and not args.allow_uncommitted:
        raise SystemExit("results/summaries/model_selection.json must be committed (and unchanged) before the "
                         "test set is used. Run `python -m src.analysis select`, commit the file, then retry.")
    device = resolve_device(args.device)
    configure_numerics(device)
    x_test, y_test = load_test_data(device)
    runs_root = Path(args.runs_root)
    run_rows, group_rows, demo_logits = evaluate_groups(selection, x_test, y_test, runs_root, device)

    labels = y_test.cpu().numpy()
    demo_preds = demo_logits.argmax(dim=1).numpy()
    probs = demo_logits.softmax(dim=1).numpy()
    matrix = confusion_matrix(demo_preds, labels)
    demo_acc = float((demo_preds == labels).mean())
    pred_table = pd.DataFrame({"test_index": np.arange(len(labels)), "label": labels, "pred": demo_preds,
                               "confidence": probs.max(axis=1),
                               **{f"p_{i}": probs[:, i] for i in range(len(CLASS_NAMES))}})
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    pred_table.to_csv(SUMMARIES_DIR / "demo_test_predictions.csv", index=False)
    pd.DataFrame(run_rows).drop(columns=["per_class_acc"]).to_csv(SUMMARIES_DIR / "test_results.csv", index=False)
    write_json(SUMMARIES_DIR / "test_results.json", {
        "created": utc_now(), "selection_commit": commit, "device": str(device), "torch": torch.__version__,
        "selected_config": selection["selected"]["config_key"], "demo_run_id": selection["demo_run_id"],
        "demo_test_acc": demo_acc, "groups": group_rows, "runs": run_rows,
        "demo_confusion_matrix": matrix.tolist(), "class_names": list(CLASS_NAMES)})
    save_demo_model(selection, runs_root, demo_acc)

    from src.analysis import pct, write_table
    from src import plotting
    table = pd.DataFrame({"configuration (selected on validation data)": [g["label"] for g in group_rows],
                          "seeds": [g["n"] for g in group_rows],
                          "test accuracy (%)": [pct(g["test_acc_mean"], g["test_acc_sd"]) for g in group_rows]})
    write_table(table, "table_test_results", "Test accuracy of the best-validation checkpoints (mean ± SD over seeds). "
                "The test set was used once, after the selection was committed.")
    images, _ = load_raw(train=False)
    plotting.figure_confusion_matrix(matrix, CLASS_NAMES, selection["demo_run_id"], demo_acc)
    plotting.figure_example_predictions(images.numpy(), labels, demo_preds, probs, CLASS_NAMES)
    print(table.to_string(index=False))
    print(f"demo model {selection['demo_run_id']}: test accuracy {100 * demo_acc:.2f}%  (selection commit {commit})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
