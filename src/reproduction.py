"""Reproduction of Shi et al. (2021) with ResNet-18 on CIFAR-10, and the CIFAR-100 extension.

  python -m src.reproduction        tables, figures and key numbers from reproduction/runs/

The runs were trained on Colab with the students' code in reproduction/code/ (their own
re-implementation of the paper's released setup: torchvision ResNet-18 with its 1000-way output,
Adam with beta1 = 0, lr 1e-3 divided by sqrt(epoch) after the first epoch, BatchNorm kept in eval
mode as in the released code, no augmentation, 20 epochs). This module only reads the records:
- reproduction/runs/main/: RMSprop (Adam, beta1 = 0) runs, and SGD runs with momentum 0.9;
- reproduction/runs/sgd_momentum0/: SGD with momentum 0, like the released code.
The run files do not store the momentum, so it comes from the folder (see reproduction/README.md).

The "threshold" follows the rule written down in reproduction/notes/registered_prediction.md:
per batch size, the smallest beta2 whose final training accuracy reaches 90% of the best one in
that row. We apply it to seed-mean accuracies; cells have 1-3 seeds (the table shows n).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import SUMMARIES_DIR, KeyNumbers, write_table
from src.plotting import BETA2_COLORS, MUTED, SERIES, save_figure
from src.utils import PROJECT_ROOT, write_json

REPRO_DIR = PROJECT_ROOT / "reproduction"
RUN_FOLDERS = {"main": None, "sgd_momentum0": 0.0}   # folder -> SGD momentum (None: 0.9 for SGD, see above)
SOURCE = "src/reproduction.py from reproduction/runs/"
CHANCE = {"cifar10": 10.0, "cifar100": 1.0}
BATCH_SIZES = (8, 16, 32)
CUTOFF = 0.9          # registered rule: 90% of the best accuracy in the row

# Shi et al. (2021), ResNet-18 on CIFAR-10, mean over 3 seeds (copied in docs/paper_analysis.md §9.3-9.4).
# Table 2: after 100 epochs. Table 3: after 10 epochs (only batch sizes 16 and 32).
PAPER_TABLE2 = {  # (train acc, test acc)
    8: {0.8: (10.00, 10.00), 0.9: (10.00, 10.00), 0.95: (44.53, 42.02), 0.99: (99.74, 70.23), "sgd": (100.00, 70.37)},
    16: {0.8: (28.70, 27.64), 0.9: (67.27, 62.71), 0.95: (96.38, 70.11), 0.99: (99.75, 70.43), "sgd": (99.98, 69.45)},
    32: {0.8: (66.93, 62.99), 0.9: (96.72, 70.05), 0.95: (99.17, 71.92), 0.99: (99.80, 71.34), "sgd": (81.50, 68.92)},
}
PAPER_TABLE3 = {16: {"rmsprop": (95.41, 70.02), "sgd": (65.89, 62.62)},
                32: {"rmsprop": (97.92, 70.44), "sgd": (57.87, 56.18)}}


# ----------------------------------------------------------------------------- loading
def read_rows(path: Path) -> list[dict]:
    """Epoch rows of one run; a half-written last line (Colab disconnect) ends the file."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return rows


def load_runs(root: Path = REPRO_DIR / "runs") -> pd.DataFrame:
    """One row per run with its final and epoch-10 accuracies (NaN runs count as chance, as in MLproj)."""
    records = []
    for folder, momentum in RUN_FOLDERS.items():
        for path in sorted((Path(root) / folder).glob("*.jsonl")):
            rows = read_rows(path)
            if not rows:
                continue
            last = rows[-1]
            chance = CHANCE[last["dataset"]]
            nan = any(r.get("nan") for r in rows)
            ep10 = next((r for r in rows if r["epoch"] == 10 and not r.get("nan")), None)
            records.append({
                "run": path.stem, "folder": folder, "dataset": last["dataset"], "optimizer": last["opt"],
                "momentum": (momentum if momentum is not None else 0.9) if last["opt"] == "sgd" else None,
                "batch_size": int(last["bs"]), "beta2": float(last["beta2"]), "seed": int(last["seed"]),
                "epochs": int(last["epoch"]), "stop": last.get("stop"), "nan": nan,
                "train_acc": chance if nan else float(last["train_acc"]),
                "test_acc": chance if nan else float(last["test_acc"]),
                "train_acc_ep10": ep10["train_acc"] if ep10 else None,
                "test_acc_ep10": ep10["test_acc"] if ep10 else None,
                "history": [(r["epoch"], r["train_acc"]) for r in rows],
            })
    return pd.DataFrame(records)


def rmsprop(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    return df[(df["dataset"] == dataset) & (df["optimizer"] == "rmsprop")]


# ----------------------------------------------------------------------------- statistics
def mean_sd(values) -> tuple[float, float | None, int]:
    values = [float(v) for v in values if v is not None and not pd.isna(v)]
    if not values:
        return math.nan, None, 0
    return float(np.mean(values)), (float(np.std(values, ddof=1)) if len(values) > 1 else None), len(values)


def fmt(values, with_n: bool = True) -> str:
    mean, sdev, n = mean_sd(values)
    if n == 0:
        return "—"
    text = f"{mean:.2f}" + (f" ± {sdev:.2f}" if sdev is not None else "")
    return text + (f" ({n})" if with_n else "")


def threshold(acc_by_beta2: dict[float, float]) -> float | None:
    """Registered rule: the smallest beta2 whose accuracy reaches 90% of the row's best."""
    if not acc_by_beta2:
        return None
    cutoff = CUTOFF * max(acc_by_beta2.values())
    return min(b for b, acc in acc_by_beta2.items() if acc >= cutoff)


def verdict(cifar10: dict[int, float], cifar100: dict[int, float]) -> str:
    """Registered scoring: 'holds' = CIFAR-100 threshold higher at every batch size; 'partly' = higher
    at some and never lower; otherwise 'fails'."""
    higher = [cifar100[bs] > cifar10[bs] for bs in BATCH_SIZES]
    lower = [cifar100[bs] < cifar10[bs] for bs in BATCH_SIZES]
    if all(higher):
        return "holds"
    if any(higher) and not any(lower):
        return "partly"
    return "fails"


def row_accuracies(df: pd.DataFrame, dataset: str, bs: int, seed: int | None = None) -> dict[float, float]:
    """Final training accuracy per beta2 for one batch size: one seed, or the mean over all seeds."""
    part = rmsprop(df, dataset)
    part = part[part["batch_size"] == bs]
    if seed is not None:
        part = part[part["seed"] == seed]
    return {float(b): float(g["train_acc"].mean()) for b, g in part.groupby("beta2")}


# ----------------------------------------------------------------------------- tables
def make_tables(df: pd.DataFrame, keys: KeyNumbers) -> dict[str, pd.DataFrame]:
    tables = {}

    # Table 3 of the paper: epoch-10 accuracy at batch sizes 16 and 32.
    rows = []
    for label, opt, momentum, paper_key in [("RMSprop (Adam, β1 = 0), β2 = 0.99", "rmsprop", None, "rmsprop"),
                                            ("SGD, momentum 0 (as in the released code)", "sgd", 0.0, "sgd"),
                                            ("SGD, momentum 0.9 (first runs)", "sgd", 0.9, None)]:
        for bs in (16, 32):
            part = df[(df["dataset"] == "cifar10") & (df["optimizer"] == opt) & (df["batch_size"] == bs)]
            part = part[part["beta2"] == 0.99] if opt == "rmsprop" else part[part["momentum"] == momentum]
            paper = PAPER_TABLE3[bs][paper_key] if paper_key else ("—", "—")
            rows.append({"Optimizer": label, "Batch size": bs, "Seeds": len(part),
                         "Train acc. (ours)": fmt(part["train_acc_ep10"], False),
                         "Test acc. (ours)": fmt(part["test_acc_ep10"], False),
                         "Train acc. (paper)": paper[0], "Test acc. (paper)": paper[1]})
            tag = f"repro-t3-{opt}{'' if opt == 'rmsprop' else f'-m{momentum:g}'}-bs{bs}"
            keys.add(f"{tag}-train", fmt(part["train_acc_ep10"], False))
            keys.add(f"{tag}-test", fmt(part["test_acc_ep10"], False))
    tables["table_repro_table3"] = pd.DataFrame(rows)

    # Table 2 of the paper: final training accuracy, ours after 20 epochs, the paper's after 100.
    rows = []
    c10 = rmsprop(df, "cifar10")
    for bs in BATCH_SIZES:
        ours, paper = {"Batch size": bs, "Source": "ours, 20 epochs"}, {"Batch size": bs, "Source": "paper, 100 epochs"}
        for beta2 in (0.8, 0.9, 0.95, 0.99):
            part = c10[(c10["batch_size"] == bs) & (c10["beta2"] == beta2)]
            ours[f"β2 = {beta2:g}"] = fmt(part["train_acc"])
            paper[f"β2 = {beta2:g}"] = f"{PAPER_TABLE2[bs][beta2][0]:.2f}"
            keys.add(f"repro-c10-bs{bs}-b{beta2:g}", fmt(part["train_acc"], False))
            keys.add(f"repro-c10-bs{bs}-b{beta2:g}-mean", f"{part['train_acc'].mean():.2f}")
        rows += [ours, paper]
    tables["table_repro_table2"] = pd.DataFrame(rows)

    # CIFAR-100: final training (and test) accuracy after 20 epochs.
    rows = []
    c100 = rmsprop(df, "cifar100")
    for bs in BATCH_SIZES:
        row = {"Batch size": bs}
        for beta2 in (0.8, 0.9, 0.95, 0.99, 0.999):
            part = c100[(c100["batch_size"] == bs) & (c100["beta2"] == beta2)]
            row[f"β2 = {beta2:g}"] = fmt(part["train_acc"])
            keys.add(f"repro-c100-bs{bs}-b{beta2:g}", fmt(part["train_acc"], False))
        rows.append(row)
    tables["table_repro_cifar100"] = pd.DataFrame(rows)

    # Thresholds by the registered rule, and the verdict on the CIFAR-100 prediction.
    rows, thr = [], {}
    for bs in BATCH_SIZES:
        paper_thr = threshold({b: v[0] for b, v in PAPER_TABLE2[bs].items() if b != "sgd"})
        for ds in ("cifar10", "cifar100"):
            thr[(ds, "seed0", bs)] = threshold(row_accuracies(df, ds, bs, seed=0))
            thr[(ds, "mean", bs)] = threshold(row_accuracies(df, ds, bs))
        rows.append({"Batch size": bs, "Paper, CIFAR-10 (100 epochs)": f"{paper_thr:g}",
                     "CIFAR-10, seed 0": f"{thr[('cifar10', 'seed0', bs)]:g}",
                     "CIFAR-10, seed mean": f"{thr[('cifar10', 'mean', bs)]:g}",
                     "CIFAR-100, seed 0": f"{thr[('cifar100', 'seed0', bs)]:g}",
                     "CIFAR-100, seed mean": f"{thr[('cifar100', 'mean', bs)]:g}"})
        keys.add(f"repro-thr-paper-bs{bs}", f"{paper_thr:g}")
        for ds in ("cifar10", "cifar100"):
            for kind in ("seed0", "mean"):
                keys.add(f"repro-thr-{ds}-{kind}-bs{bs}", f"{thr[(ds, kind, bs)]:g}")
    tables["table_repro_thresholds"] = pd.DataFrame(rows)
    for kind in ("seed0", "mean"):
        keys.add(f"repro-verdict-{kind}", verdict({bs: thr[("cifar10", kind, bs)] for bs in BATCH_SIZES},
                                                 {bs: thr[("cifar100", kind, bs)] for bs in BATCH_SIZES}))

    captions = {
        "table_repro_table3": "CIFAR-10, ResNet-18, accuracy (%) after 10 epochs: ours (mean ± SD over seeds) vs the paper's Table 3.",
        "table_repro_table2": "CIFAR-10, ResNet-18, final training accuracy (%): ours after 20 epochs (mean ± SD, seeds in brackets) vs the paper's Table 2 after 100 epochs.",
        "table_repro_cifar100": "CIFAR-100, ResNet-18, final training accuracy (%) after 20 epochs (mean ± SD, seeds in brackets).",
        "table_repro_thresholds": "β2 threshold per batch size by the registered rule (smallest β2 reaching 90% of the row's best training accuracy).",
    }
    for name, table in tables.items():
        write_table(table, name, captions[name], source=SOURCE)
    return tables


# ----------------------------------------------------------------------------- figures
def _beta2_positions(values):
    """Evenly spaced positions for the beta2 grid (the grids differ: CIFAR-100 adds 0.999)."""
    order = [0.8, 0.9, 0.95, 0.99, 0.999]
    return [order.index(v) for v in values]


def _beta2_ticks(ax):
    ax.set_xticks(range(5), ["0.8", "0.9", "0.95", "0.99", "0.999"])
    ax.set_xlim(-0.4, 4.4)
    ax.set_xlabel("β2 (grid positions)")


def figure_cifar10_vs_paper(df: pd.DataFrame) -> Path:
    """CIFAR-10 final training accuracy vs beta2: ours (20 epochs, every seed) and the paper (100 epochs)."""
    c10 = rmsprop(df, "cifar10")
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
    rows = []
    for ax, bs in zip(axes, BATCH_SIZES):
        part = c10[c10["batch_size"] == bs]
        stats = part.groupby("beta2")["train_acc"].agg(["mean", "count"]).reset_index()
        ax.plot(_beta2_positions(stats["beta2"]), stats["mean"], color=SERIES[0], marker="o", label="ours, 20 epochs (mean)")
        ax.scatter(_beta2_positions(part["beta2"]), part["train_acc"], s=12, color=MUTED, zorder=3, label="ours, each seed")
        paper_b = [0.8, 0.9, 0.95, 0.99]
        ax.plot(_beta2_positions(paper_b), [PAPER_TABLE2[bs][b][0] for b in paper_b], color=SERIES[1], marker="s",
                markerfacecolor="white", linestyle="--", label="paper, 100 epochs")
        ax.axhline(CHANCE["cifar10"], color=MUTED, linewidth=0.8, linestyle=":")
        _beta2_ticks(ax)
        ax.set_title(f"batch size {bs}")
        rows += [{"batch_size": bs, "beta2": r.beta2, "ours_mean": r.mean, "n": r.count,
                  "paper_100ep": PAPER_TABLE2[bs].get(r.beta2, (None,))[0]} for r in stats.itertuples()]
    axes[0].set_ylabel("final training accuracy (%)")
    axes[-1].legend(loc="lower right")
    fig.suptitle("Reproduction: ResNet-18 on CIFAR-10, final training accuracy vs β2", y=1.04)
    return save_figure(fig, "fig21_repro_cifar10_vs_paper", pd.DataFrame(rows),
                       note="Adam with β1 = 0, lr 1e-3/√epoch, BatchNorm in eval mode (released-code setting). "
                            "Dotted line = chance (10%). Paper values: Shi et al. (2021), Table 2.")


def figure_cifar100_vs_cifar10(df: pd.DataFrame) -> Path:
    """Final training accuracy vs beta2 on both datasets, with each row's 90%-of-best cutoff."""
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
    rows = []
    for ax, bs in zip(axes, BATCH_SIZES):
        for color, ds, label in [(SERIES[0], "cifar10", "CIFAR-10"), (SERIES[1], "cifar100", "CIFAR-100")]:
            part = rmsprop(df, ds)
            part = part[part["batch_size"] == bs]
            stats = part.groupby("beta2")["train_acc"].agg(["mean", "count"]).reset_index()
            cutoff = CUTOFF * stats["mean"].max()
            ax.plot(_beta2_positions(stats["beta2"]), stats["mean"], color=color, marker="o", label=label)
            ax.scatter(_beta2_positions(part["beta2"]), part["train_acc"], s=10, color=color, alpha=0.35, zorder=3)
            ax.axhline(cutoff, color=color, linewidth=0.8, linestyle=":")
            rows += [{"batch_size": bs, "dataset": ds, "beta2": r.beta2, "mean": r.mean, "n": r.count,
                      "cutoff_90pct_of_best": cutoff} for r in stats.itertuples()]
        _beta2_ticks(ax)
        ax.set_title(f"batch size {bs}")
    axes[0].set_ylabel("final training accuracy (%)")
    axes[-1].legend(loc="lower right")
    fig.suptitle("Additional analysis: CIFAR-100 vs CIFAR-10 (ResNet-18, 20 epochs)", y=1.04)
    return save_figure(fig, "fig22_cifar100_vs_cifar10", pd.DataFrame(rows),
                       note="Lines = seed means, faint dots = seeds. Dotted lines = 90% of each row's best "
                            "(the registered threshold rule).")


def figure_bs8_curves(df: pd.DataFrame) -> Path:
    """CIFAR-10 training accuracy per epoch at batch size 8, one line per run, colored by beta2."""
    part = rmsprop(df, "cifar10")
    part = part[part["batch_size"] == 8]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    rows, labelled = [], set()
    for r in part.sort_values(["beta2", "seed"]).itertuples():
        epochs, acc = zip(*r.history)
        label = f"β2 = {r.beta2:g}" if r.beta2 not in labelled else None
        labelled.add(r.beta2)
        ax.plot(epochs, acc, color=BETA2_COLORS[r.beta2], label=label, linewidth=1.2)
        rows += [{"beta2": r.beta2, "seed": r.seed, "epoch": e, "train_acc": a} for e, a in r.history]
    ax.axhline(CHANCE["cifar10"], color=MUTED, linewidth=0.8, linestyle=":")
    ax.set_xlabel("epoch")
    ax.set_ylabel("training accuracy (%)")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1), ncol=2)
    ax.set_title("CIFAR-10, batch size 8: training accuracy per epoch")
    return save_figure(fig, "fig23_repro_bs8_curves", pd.DataFrame(rows),
                       note="One line per run (3 seeds at β2 = 0.95 and 0.99, seed 0 otherwise).\n"
                            "β2 = 0.8 stayed at chance (dotted) and was stopped after 6 such epochs.")


# ----------------------------------------------------------------------------- main
def run_all() -> dict:
    df = load_runs()
    if df.empty:
        raise SystemExit("No runs in reproduction/runs/.")
    keys = KeyNumbers()
    keys.add("repro-runs", str(len(df)))
    keys.add("repro-runs-cifar10", str(int((df["dataset"] == "cifar10").sum())))
    keys.add("repro-runs-cifar100", str(int((df["dataset"] == "cifar100").sum())))
    keys.add("repro-runs-nan", str(int(df["nan"].sum())))
    tables = make_tables(df, keys)
    keys.save(tex_name="repro_macros.tex", json_name="reproduction_key_numbers.json", source=SOURCE)
    df.drop(columns=["history"]).to_csv(SUMMARIES_DIR / "reproduction_runs.csv", index=False)
    figures = [figure_cifar10_vs_paper(df), figure_cifar100_vs_cifar10(df), figure_bs8_curves(df)]
    write_json(SUMMARIES_DIR / "reproduction_summary.json",
               {"runs": len(df), "tables": sorted(tables), "figures": [p.name for p in figures],
                "verdict_seed0": keys.values["repro-verdict-seed0"], "verdict_mean": keys.values["repro-verdict-mean"]})
    print(f"{len(df)} reproduction runs; verdict (seed 0): {keys.values['repro-verdict-seed0']}, "
          f"verdict (seed mean): {keys.values['repro-verdict-mean']}")
    for name, table in tables.items():
        print(f"\n{name}\n{table.to_string(index=False)}")
    return keys.values


if __name__ == "__main__":
    run_all()
