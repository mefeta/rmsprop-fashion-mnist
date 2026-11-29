"""Shared helpers: run naming, log reading, run status, paper reference numbers.

Used by train.py, sweep.py and the analysis scripts, so all of them agree on
file names and on what counts as "diverged".
"""
import json
import os

CHANCE = {"cifar10": 10.0, "cifar100": 1.0}          # % accuracy of random guessing
NUM_CLASSES = {"cifar10": 10, "cifar100": 100}
N_TRAIN = 50000                                       # both CIFARs

# Paper Table 2 (CIFAR-10, ResNet-18, 100 epochs): (train acc, test acc), mean over 3 seeds.
PAPER_TABLE2 = {
    8:  {0.8: (10.00, 10.00), 0.9: (10.00, 10.00), 0.95: (44.53, 42.02), 0.99: (99.74, 70.23), "sgd": (100.00, 70.37)},
    16: {0.8: (28.70, 27.64), 0.9: (67.27, 62.71), 0.95: (96.38, 70.11), 0.99: (99.75, 70.43), "sgd": (99.98, 69.45)},
    32: {0.8: (66.93, 62.99), 0.9: (96.72, 70.05), 0.95: (99.17, 71.92), 0.99: (99.80, 71.34), "sgd": (81.50, 68.92)},
}
# Paper Table 2 standard deviations (train, test).
PAPER_TABLE2_STD = {
    8:  {0.8: (0.00, 0.00), 0.9: (0.00, 0.00), 0.95: (32.09, 29.59), 0.99: (0.06, 0.26), "sgd": (0.00, 0.45)},
    16: {0.8: (32.39, 30.55), 0.9: (8.98, 7.71), 0.95: (1.35, 0.90), 0.99: (0.05, 0.15), "sgd": (0.02, 0.38)},
    32: {0.8: (3.07, 2.13), 0.9: (1.36, 1.40), 0.95: (0.42, 0.50), 0.99: (0.14, 0.60), "sgd": (1.57, 1.12)},
}
# Paper Table 3 (accuracy at epoch 10): (train, test). The paper only reports bs 16 and 32.
PAPER_TABLE3 = {
    16: {"rmsprop0.99": (95.41, 70.02), "sgd": (65.89, 62.62)},
    32: {"rmsprop0.99": (97.92, 70.44), "sgd": (57.87, 56.18)},
}


def fmt_b2(beta2):
    return f"{float(beta2):g}"


def run_name(dataset, opt, bs, beta2, seed):
    b = fmt_b2(beta2) if opt == "rmsprop" else "0"
    return f"{dataset}_{opt}_bs{int(bs)}_b{b}_s{int(seed)}"


def read_rows(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break                      # half-written last line after a crash
    return rows


def is_done(rows, epochs):
    """A run is finished if it logged all epochs or stopped early on purpose."""
    if not rows:
        return False
    return len(rows) >= epochs or rows[-1].get("stop") in ("nan", "dead")


def summarize(rows):
    """One summary dict per run. Status is 'diverged' if NaN, stopped dead, or final
    train acc within 0.5 points of chance. Diverged runs count as chance accuracy."""
    last = rows[-1]
    ds = last["dataset"]
    chance = CHANCE[ds]
    nan = any(r.get("nan") for r in rows)
    train_acc, test_acc = last["train_acc"], last["test_acc"]
    if nan or train_acc != train_acc:            # NaN check
        train_acc = test_acc = chance
    diverged = nan or last.get("stop") in ("nan", "dead") or train_acc <= chance + 0.5
    ep10 = next((r for r in rows if r["epoch"] == 10), None)
    return {
        "dataset": ds, "opt": last["opt"], "bs": int(last["bs"]), "beta2": float(last["beta2"]),
        "seed": int(last["seed"]), "epochs": int(last["epoch"]), "stop": last.get("stop"),
        "train_acc": float(train_acc), "test_acc": float(test_acc),
        "train_acc_ep10": None if ep10 is None or ep10.get("nan") else ep10["train_acc"],
        "test_acc_ep10": None if ep10 is None or ep10.get("nan") else ep10["test_acc"],
        "status": "diverged" if diverged else "ok",
        "wall_s": sum(r.get("wall_s", 0) for r in rows),
    }


def load_all(results_dir, epochs=None):
    """Summaries of every run in results_dir. If epochs is given, unfinished runs are skipped."""
    out = []
    for fn in sorted(os.listdir(results_dir)):
        if not fn.endswith(".jsonl"):
            continue
        rows = read_rows(os.path.join(results_dir, fn))
        if not rows:
            continue
        if epochs is not None and not is_done(rows, epochs):
            continue
        out.append(summarize(rows))
    return out
