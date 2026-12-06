"""Analysis of the raw run records.

  python -m src.analysis all        check records, coverage, tables, key numbers and figures (no test set)
  python -m src.analysis select     final-model selection -> results/summaries/model_selection.json (selection rules (c), (d), docs/methodology.md §9)
  python -m src.analysis coverage   expected vs finished runs for every stage

Only experiments/runs/ is read. Pilot and smoke-test outputs are never used. Statistics follow
docs/methodology.md §10:
- mean ± sample SD over the completed seeds, with each seed listed;
- a difference is "consistent" only if every matched seed agrees in sign;
- missing, failed and diverged runs are counted, never filled in.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiment_runner import Runner, default_stage_paths, load_stage
from src.utils import EXPERIMENTS_DIR, PROJECT_ROOT, RESULTS_DIR, SEEDS, read_json, utc_now, write_json

RUNS_DIR = EXPERIMENTS_DIR / "runs"
TABLES_DIR = RESULTS_DIR / "tables"
SUMMARIES_DIR = RESULTS_DIR / "summaries"
SELECTION_PATH = SUMMARIES_DIR / "model_selection.json"
BETA2_GRID = (0.8, 0.9, 0.95, 0.99, 0.999)
CONFIG_FIELDS = ["optimizer", "beta1", "beta2", "momentum", "batch_size", "lr", "schedule", "epochs", "train_subset"]
EXPECTED = {"split_id": "fmnist-50k10k-seed0-0ed7f23a", "weight_decay": 0.0, "probe_size": 10_000, "protocol": 1,
            "model": "fashion_cnn", "loss": "cross_entropy"}


# ----------------------------------------------------------------------------- loading and checking
def load_runs(runs_dir: Path = RUNS_DIR) -> pd.DataFrame:
    """One row per run directory: summary fields plus configuration fields and record problems."""
    rows = []
    for run_dir in sorted(Path(runs_dir).iterdir()) if Path(runs_dir).exists() else []:
        if not run_dir.is_dir():
            continue
        problems = [name for name in ("config.json", "env.json", "metrics.csv", "steps.csv", "summary.json", "log.txt")
                    if not (run_dir / name).exists()]
        config = read_json(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
        summary = read_json(run_dir / "summary.json") if (run_dir / "summary.json").exists() else {"status": "incomplete"}
        for key, value in EXPECTED.items():
            if config and config.get(key) != value:
                problems.append(f"{key}={config.get(key)!r} (expected {value!r})")
        if config and config.get("optimizer") != "sgd" and config.get("eps") != 1e-8:
            problems.append(f"eps={config.get('eps')}")
        row = {**{k: config.get(k) for k in CONFIG_FIELDS}, **summary, "run_id": run_dir.name,
               "record_problems": "; ".join(problems)}
        if config:
            env = read_json(run_dir / "env.json") if (run_dir / "env.json").exists() else {"sessions": []}
            row["devices"] = ",".join(sorted({s.get("device", "?") for s in env.get("sessions", [])}))
            row["sessions"] = len(env.get("sessions", []))
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["config_key"] = df.apply(config_key, axis=1)
    df["outcome"] = df.apply(outcome, axis=1)
    return df


def config_key(row) -> str:
    """Readable key of the configuration without the seed."""
    parts = [str(row["optimizer"])]
    if row["optimizer"] in ("rmsprop", "adam_b1zero"):
        parts.append(f"b2={row['beta2']:g}")
    elif row["optimizer"] == "adam":
        parts.append(f"b1={row['beta1']:g},b2={row['beta2']:g}")
    elif row["optimizer"] == "sgd":
        parts.append(f"m={row['momentum']:g}")
    parts += [f"bs={int(row['batch_size'])}", f"lr={row['lr']:g}", str(row["schedule"]), f"e={int(row['epochs'])}"]
    if row.get("train_subset") and not pd.isna(row.get("train_subset")):
        parts.append(f"n={int(row['train_subset'])}")
    return " ".join(parts)


def outcome(row) -> str:
    """Pre-registered outcome categories (methodology §8), checked in this order."""
    if row.get("status") == "diverged":
        return "diverged"
    if row.get("status") != "completed":
        return str(row.get("status"))
    if bool(row.get("unstable")):
        return "unstable"
    if row.get("epochs_to_val_85") is None or pd.isna(row.get("epochs_to_val_85")):
        return "did not reach 85%"
    return "normal"


@lru_cache(maxsize=None)
def load_metrics(run_id: str, runs_dir: str = str(RUNS_DIR)) -> pd.DataFrame:
    return pd.read_csv(Path(runs_dir) / run_id / "metrics.csv")


@lru_cache(maxsize=None)
def load_steps(run_id: str, runs_dir: str = str(RUNS_DIR)) -> pd.DataFrame:
    return pd.read_csv(Path(runs_dir) / run_id / "steps.csv")


def pick(df: pd.DataFrame, **conditions) -> pd.DataFrame:
    """Rows whose fields equal the given values (a list/tuple means 'one of'; None means missing)."""
    mask = pd.Series(True, index=df.index)
    for key, value in conditions.items():
        if isinstance(value, (list, tuple, set)):
            mask &= df[key].isin(list(value))
        elif value is None:
            mask &= df[key].isna()
        else:
            mask &= df[key] == value
    return df[mask]


# Configuration families used throughout the analysis (all 10 epochs, constant lr unless noted).
def stage_c(df):
    return pick(df, optimizer="rmsprop", schedule="constant", epochs=10, lr=0.001, batch_size=[32, 128],
                train_subset=None)


def rmsprop_bs_grid(df):
    return pick(df, optimizer="rmsprop", schedule="constant", epochs=10, lr=0.001, train_subset=None)


def fixed_lr_optimizers(df):
    base = dict(schedule="constant", epochs=10, lr=0.001, batch_size=128, train_subset=None)
    return pd.concat([pick(df, optimizer="rmsprop", **base), pick(df, optimizer="adam", **base),
                      pick(df, optimizer="sgd", **base), pick(df, optimizer="adam_b1zero", **base)])


def lr_sweep(df):
    return pick(df, optimizer="rmsprop", schedule="constant", epochs=10, batch_size=128, beta2=[0.9, 0.99],
                lr=[0.0001, 0.001, 0.01], train_subset=None)


# ----------------------------------------------------------------------------- statistics
def sd(values) -> float | None:
    values = [v for v in values if v is not None and not pd.isna(v)]
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def aggregate(df: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    """Mean ± sample SD over completed seeds, plus run counts by status, for each configuration."""
    rows = []
    for key, group in df.groupby(by, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        done = group[group["status"] == "completed"]
        row = dict(zip(by, key))
        row.update(n_runs=len(group), n_completed=len(done), n_diverged=int((group["status"] == "diverged").sum()),
                   n_failed=int((group["status"] == "failed").sum()),
                   n_unstable=int(done["unstable"].fillna(False).astype(bool).sum()) if "unstable" in done else 0,
                   seeds=",".join(str(int(s)) for s in sorted(group["seed"].dropna())))
        for metric in metrics:
            values = done[metric].dropna().astype(float).tolist() if metric in done else []
            row[f"{metric}_mean"] = float(np.mean(values)) if values else None
            row[f"{metric}_sd"] = sd(values)
            row[f"{metric}_n"] = len(values)
            row[f"{metric}_per_seed"] = " ".join(f"{s:.0f}:{v:.4g}" for s, v in zip(done["seed"], done[metric])
                                                 if not pd.isna(v)) if metric in done else ""
        rows.append(row)
    return pd.DataFrame(rows)


def paired_difference(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> dict:
    """Per-seed difference a - b for matched seeds (same initial weights and batch order)."""
    a = a[a["status"] == "completed"].set_index("seed")[metric]
    b = b[b["status"] == "completed"].set_index("seed")[metric]
    seeds = sorted(set(a.index) & set(b.index))
    diffs = [float(a[s] - b[s]) for s in seeds]
    consistent = len(diffs) == len(SEEDS) and (all(d > 0 for d in diffs) or all(d < 0 for d in diffs))
    return {"seeds": seeds, "diffs": diffs, "mean_diff": float(np.mean(diffs)) if diffs else None,
            "sd_diff": sd(diffs), "consistent": consistent,
            "direction": ("a > b" if diffs and all(d > 0 for d in diffs) else
                          "a < b" if diffs and all(d < 0 for d in diffs) else "mixed")}


def plateau_ratio(run_id: str) -> float | None:
    """Relative decrease of the probe loss over the last 3 epochs (methodology §8); < 0.05 = plateau."""
    rows = load_metrics(run_id)
    probe = rows[rows["kind"] == "epoch"]["probe_loss"].tolist()
    if len(probe) < 4 or not all(math.isfinite(v) for v in probe[-4:]):
        return None
    return (probe[-4] - probe[-1]) / probe[-4]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    done = df["status"] == "completed"
    df["plateau_ratio"] = [plateau_ratio(r) if ok else None for r, ok in zip(df["run_id"], done)]
    df["plateau"] = df["plateau_ratio"].apply(lambda v: None if v is None or pd.isna(v) else bool(v < 0.05))
    df["generalization_gap"] = df["final_probe_acc"] - df["final_val_acc"]
    df["grad_norm_ratio"] = df["final_probe_grad_norm"] / df["initial_probe_grad_norm"]
    df["total_time_s"] = df["train_time_s"] + df["eval_time_s"]
    return df


# ----------------------------------------------------------------------------- coverage
def coverage(runs_root: Path = EXPERIMENTS_DIR) -> pd.DataFrame:
    """Expected runs of every stage (from configs/) vs what exists, using the runner's own planning."""
    rows = []
    for path in default_stage_paths():
        runner = Runner(runs_root, dry_run=True, quiet=True)
        stage = load_stage(path)
        pending = runner.run_stage(stage)
        statuses = [status for _, status in runner.plan]
        rows.append({"stage": stage["stage"], "config_file": path.name, "planned_runs": len(statuses),
                     **{s: statuses.count(s) for s in ("completed", "diverged", "failed", "incomplete", "missing")},
                     "pending_selections": len(pending)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- formatting
def pct(mean, sdev=None, digits: int = 2) -> str:
    if mean is None or pd.isna(mean):
        return "n/a"
    text = f"{100 * mean:.{digits}f}"
    if sdev is not None and not pd.isna(sdev):
        text += f" ± {100 * sdev:.{digits}f}"
    return text


def num(mean, sdev=None, digits: int = 3) -> str:
    if mean is None or pd.isna(mean):
        return "n/a"
    text = f"{mean:.{digits}f}"
    if sdev is not None and not pd.isna(sdev):
        text += f" ± {sdev:.{digits}f}"
    return text


def write_table(df: pd.DataFrame, name: str, caption: str, source: str = "src/analysis.py from experiments/runs/") -> None:
    """Save a formatted table as CSV, Markdown and LaTeX (booktabs)."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES_DIR / f"{name}.csv", index=False)
    header = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "".join("| " + " | ".join(str(v) for v in row) + " |\n" for row in df.itertuples(index=False))
    (TABLES_DIR / f"{name}.md").write_text(f"{caption}\n\n{header}{body}")
    def tex(value) -> str:
        return (str(value).replace("±", r"$\pm$").replace("%", r"\%").replace("_", r"\_").replace("β", r"$\beta$")
                .replace("α", r"$\alpha$").replace("→", r"$\to$").replace("≥", r"$\geq$").replace("—", "--"))
    columns = " & ".join(tex(c) for c in df.columns)
    rows = "\n".join(" & ".join(tex(v) for v in row) + r" \\" for row in df.itertuples(index=False))
    latex = (f"% Generated by {source} ({utc_now()}). Do not edit by hand.\n"
             f"\\begin{{tabular}}{{{'l' * len(df.columns)}}}\n\\toprule\n{columns} \\\\\n\\midrule\n{rows}\n"
             f"\\bottomrule\n\\end{{tabular}}\n")
    (TABLES_DIR / f"{name}.tex").write_text(latex)


class KeyNumbers:
    """Numbers quoted in the report and slides, written as LaTeX macros (\\res{key}) and JSON."""

    def __init__(self):
        self.values: dict[str, str] = {}

    def add(self, key: str, value: str) -> None:
        if any(ch in key for ch in "\\{}%#&$ "):
            raise ValueError(f"bad key {key!r}")
        self.values[key] = value

    def save(self, tex_name: str = "macros.tex", json_name: str = "key_numbers.json",
             source: str = "src/analysis.py from experiments/runs/") -> None:
        lines = [f"% Generated by {source}. Do not edit by hand.",
                 "% Usage in LaTeX: \\res{key}. An undefined key prints ??key?? and warns.",
                 r"\makeatletter",
                 r"\providecommand{\res}[1]{\@ifundefined{res@#1}{\textbf{??#1??}\PackageWarning{results}{Undefined result #1}}{\csname res@#1\endcsname}}",
                 r"\makeatother"]
        for key, value in sorted(self.values.items()):
            safe = value.replace("±", r"\ensuremath{\pm}").replace("%", r"\%")
            lines.append(f"\\expandafter\\def\\csname res@{key}\\endcsname{{{safe}}}")
        (TABLES_DIR / tex_name).write_text("\n".join(lines) + "\n")
        write_json(SUMMARIES_DIR / json_name, self.values)


# ----------------------------------------------------------------------------- tables
ACC_METRICS = ["best_val_acc", "final_val_acc", "final_train_loss", "final_probe_loss", "final_probe_acc",
               "final_probe_grad_norm", "initial_probe_grad_norm", "epochs_to_val_85", "epochs_to_val_88",
               "epochs_to_val_90", "steps_to_val_88", "steps_to_val_90", "early_spike_ratio", "late_batch_loss_cv",
               "max_loss_spike_ratio", "loss_increase_epochs", "plateau_ratio", "generalization_gap",
               "grad_norm_ratio", "mean_epoch_train_time_s", "total_time_s", "steps"]


def reached(row, metric: str) -> str:
    """'n of N' runs reached a threshold, with the mean epoch over the runs that reached it."""
    n_reached = row[f"{metric}_n"]
    if n_reached == 0:
        return f"not reached (0/{row['n_completed']})"
    mean = row[f"{metric}_mean"]
    return f"{mean:.1f} ({n_reached}/{row['n_completed']})"


def status_note(row) -> str:
    notes = []
    if row["n_diverged"]:
        notes.append(f"{row['n_diverged']} diverged")
    if row["n_failed"]:
        notes.append(f"{row['n_failed']} failed")
    if row["n_unstable"]:
        notes.append(f"{row['n_unstable']} unstable")
    missing = len(SEEDS) - row["n_runs"]
    if missing > 0:
        notes.append(f"{missing} missing")
    return ", ".join(notes) or "—"


def make_tables(df: pd.DataFrame, keys: KeyNumbers) -> dict[str, pd.DataFrame]:
    tables = {}
    # T1: RMSprop beta2 x batch size (Stage C, plus batch size 8 from X2 when it exists)
    grid = aggregate(rmsprop_bs_grid(df), ["batch_size", "beta2"], ACC_METRICS)
    tables["rmsprop_beta2_batch"] = grid
    t1 = pd.DataFrame({
        "batch size": grid["batch_size"].astype(int), "β2": grid["beta2"].map(lambda v: f"{v:g}"),
        "seeds": grid["n_completed"].astype(str) + "/" + grid["n_runs"].astype(str),
        "best val acc (%)": [pct(m, s) for m, s in zip(grid["best_val_acc_mean"], grid["best_val_acc_sd"])],
        "final val acc (%)": [pct(m, s) for m, s in zip(grid["final_val_acc_mean"], grid["final_val_acc_sd"])],
        "final train loss": [num(m, s) for m, s in zip(grid["final_train_loss_mean"], grid["final_train_loss_sd"])],
        "epochs to 90%": [reached(r, "epochs_to_val_90") for _, r in grid.iterrows()],
        "notes": [status_note(r) for _, r in grid.iterrows()],
    })
    write_table(t1, "table_rmsprop_beta2_batch",
                "RMSprop (torch) with lr 1e-3 for 10 epochs: mean ± SD over completed seeds.")
    for _, r in grid.iterrows():
        tag = f"bs{int(r['batch_size'])}-b{r['beta2']:g}"
        keys.add(f"C-{tag}-bestval", pct(r["best_val_acc_mean"], r["best_val_acc_sd"]))
        keys.add(f"C-{tag}-bestval-mean", pct(r["best_val_acc_mean"]))
        keys.add(f"C-{tag}-finalval-mean", pct(r["final_val_acc_mean"]))
        keys.add(f"C-{tag}-trainloss", num(r["final_train_loss_mean"], r["final_train_loss_sd"]))
        keys.add(f"C-{tag}-gradnorm", num(r["final_probe_grad_norm_mean"], r["final_probe_grad_norm_sd"]))

    # T2: optimizers at the same fixed learning rate (batch size 128)
    opt = aggregate(fixed_lr_optimizers(df), ["optimizer", "beta1", "beta2", "momentum"], ACC_METRICS)
    tables["optimizers_fixed_lr"] = opt
    label = lambda r: {"rmsprop": f"RMSprop β2={r['beta2']:g}", "adam_b1zero": f"Adam β1=0, β2={r['beta2']:g}",  # noqa: E731
                       "adam": "Adam (0.9, 0.999)", "sgd": "SGD (momentum 0)"}[r["optimizer"]]
    t2 = pd.DataFrame({
        "optimizer": [label(r) for _, r in opt.iterrows()],
        "seeds": opt["n_completed"].astype(str) + "/" + opt["n_runs"].astype(str),
        "best val acc (%)": [pct(m, s) for m, s in zip(opt["best_val_acc_mean"], opt["best_val_acc_sd"])],
        "final train loss": [num(m, s) for m, s in zip(opt["final_train_loss_mean"], opt["final_train_loss_sd"])],
        "epochs to 88%": [reached(r, "epochs_to_val_88") for _, r in opt.iterrows()],
        "s / epoch": [num(m, None, 2) for m in opt["mean_epoch_train_time_s_mean"]],
        "notes": [status_note(r) for _, r in opt.iterrows()],
    })
    write_table(t2, "table_optimizers_fixed_lr", "Optimizers at batch size 128 and the same learning rate 1e-3 "
                "(fixed-learning-rate comparison, not tuned per optimizer).")
    for _, r in opt.iterrows():
        tag = {"rmsprop": f"rmsprop-b{r['beta2']:g}", "adam_b1zero": f"adamb1zero-b{r['beta2']:g}",
               "adam": "adam", "sgd": "sgd"}[r["optimizer"]]
        keys.add(f"D-{tag}-bestval", pct(r["best_val_acc_mean"], r["best_val_acc_sd"]))

    # T3: learning rate x beta2 (Stage E)
    sweep = aggregate(lr_sweep(df), ["lr", "beta2"], ACC_METRICS)
    tables["lr_sweep"] = sweep
    t3 = pd.DataFrame({
        "learning rate": sweep["lr"].map(lambda v: f"{v:g}"), "β2": sweep["beta2"].map(lambda v: f"{v:g}"),
        "seeds": sweep["n_completed"].astype(str) + "/" + sweep["n_runs"].astype(str),
        "best val acc (%)": [pct(m, s) for m, s in zip(sweep["best_val_acc_mean"], sweep["best_val_acc_sd"])],
        "final train loss": [num(m, s) for m, s in zip(sweep["final_train_loss_mean"], sweep["final_train_loss_sd"])],
        "max loss spike": [num(m, s, 2) for m, s in zip(sweep["max_loss_spike_ratio_mean"], sweep["max_loss_spike_ratio_sd"])],
        "notes": [status_note(r) for _, r in sweep.iterrows()],
    })
    write_table(t3, "table_lr_sweep", "RMSprop at batch size 128: learning rate x β2 (10 epochs).")
    for _, r in sweep.iterrows():
        keys.add(f"E-lr{r['lr']:g}-b{r['beta2']:g}-bestval", pct(r["best_val_acc_mean"], r["best_val_acc_sd"]))

    # T4: paired RMSprop vs paper-style Adam (beta1 = 0) at the same beta2 (Stage C + X1)
    pairs = []
    for beta2 in BETA2_GRID:
        base = dict(schedule="constant", epochs=10, lr=0.001, batch_size=128, beta2=beta2, train_subset=None)
        a, b = pick(df, optimizer="rmsprop", **base), pick(df, optimizer="adam_b1zero", **base)
        if a.empty or b.empty:
            continue
        acc = paired_difference(a, b, "best_val_acc")
        loss = paired_difference(a, b, "final_train_loss")
        spike = paired_difference(a, b, "early_spike_ratio")
        pairs.append({"β2": f"{beta2:g}", "matched seeds": len(acc["seeds"]),
                      "Δ best val acc (pp)": num(100 * acc["mean_diff"], 100 * acc["sd_diff"] if acc["sd_diff"] else None, 2) if acc["diffs"] else "n/a",
                      "consistent (acc)": acc["direction"] if acc["consistent"] else "no",
                      "Δ final train loss": num(loss["mean_diff"], loss["sd_diff"], 3) if loss["diffs"] else "n/a",
                      "consistent (loss)": loss["direction"] if loss["consistent"] else "no",
                      "Δ early spike ratio": num(spike["mean_diff"], spike["sd_diff"], 2) if spike["diffs"] else "n/a"})
        if acc["diffs"]:
            keys.add(f"X1-b{beta2:g}-dacc", num(100 * acc["mean_diff"], 100 * acc["sd_diff"] if acc["sd_diff"] else None, 2))
    if pairs:
        t4 = pd.DataFrame(pairs)
        tables["rmsprop_vs_adam_b1zero"] = t4
        write_table(t4, "table_rmsprop_vs_adam_b1zero", "Paired differences RMSprop − Adam(β1 = 0) at batch size 128, "
                    "lr 1e-3 (matched seeds: same initial weights and batch order).")

    # T6: tuned learning rate (X3): same tuning budget for every optimizer (selection rule (b))
    selections_path = EXPERIMENTS_DIR / "selections.json"
    tuned_rows = []
    if selections_path.exists():
        names = {"rmsprop": "RMSprop β2=0.99", "adam": "Adam (0.9, 0.999)", "sgd": "SGD (momentum 0)",
                 "adam_b1zero": "Adam β1=0, β2=0.99"}
        for name, sel in read_json(selections_path).items():
            if not name.startswith("tuned_lr:"):
                continue
            arm = sel["arm"]
            cond = {k: v for k, v in arm.items() if k in ("optimizer", "beta2", "momentum") and
                    not (arm["optimizer"] == "adam" and k == "beta2")}
            base = dict(schedule="constant", epochs=10, batch_size=128, train_subset=None, **cond)
            fixed = pick(df, lr=0.001, **base)
            tuned = pick(df, lr=sel["selected"], **base)
            grid = ", ".join(f"{lr}: {pct(v['best_val_acc'])}" for lr, v in sel["per_lr"].items() if v)
            f_acc, t_acc = fixed[fixed["status"] == "completed"]["best_val_acc"], tuned[tuned["status"] == "completed"]["best_val_acc"]
            tuned_rows.append({"optimizer": names[arm["optimizer"]], "seed-42 grid (best val acc %)": grid,
                               "chosen lr": f"{sel['selected']:g}",
                               "fixed lr 1e-3 (%)": pct(f_acc.mean(), sd(f_acc.tolist())),
                               "tuned lr (%)": pct(t_acc.mean(), sd(t_acc.tolist())),
                               "chosen lr at grid edge": "yes" if sel["selected"] in (min(sel["lr_tried"]), max(sel["lr_tried"])) else "no"})
            tag = arm["optimizer"].replace("_", "")
            keys.add(f"X3-{tag}-lr", f"{sel['selected']:g}")
            keys.add(f"X3-{tag}-tuned", pct(t_acc.mean(), sd(t_acc.tolist())))
            keys.add(f"X3-{tag}-fixed", pct(f_acc.mean(), sd(f_acc.tolist())))
    if tuned_rows:
        t6 = pd.DataFrame(tuned_rows)
        tables["tuned_lr"] = t6
        write_table(t6, "table_tuned_lr", "Same learning-rate tuning budget for every optimizer (extension X3, "
                    "batch size 128): grid with seed 42, then 3 seeds at the chosen rate.")

    # T7: learning-rate schedules (X4)
    sched = pick(df, epochs=10, batch_size=128, lr=0.001, train_subset=None, beta2=[0.9, 0.99],
                 optimizer=["rmsprop", "adam_b1zero"])
    agg7 = aggregate(sched, ["optimizer", "beta2", "schedule"], ACC_METRICS)
    agg7 = agg7[agg7.apply(lambda r: r["optimizer"] == "rmsprop" or r["schedule"] != "iter_invsqrt", axis=1)]
    if len(agg7["schedule"].unique()) > 1:
        labels = {"constant": "constant", "upstream_epoch_invsqrt": "per-epoch 1/√e (original code)",
                  "iter_invsqrt": "per-update 1/√t"}
        t7 = pd.DataFrame({
            "optimizer": ["RMSprop" if o == "rmsprop" else "Adam β1=0" for o in agg7["optimizer"]],
            "β2": agg7["beta2"].map(lambda v: f"{v:g}"), "schedule": agg7["schedule"].map(labels),
            "best val acc (%)": [pct(m, s) for m, s in zip(agg7["best_val_acc_mean"], agg7["best_val_acc_sd"])],
            "final train loss": [num(m, s) for m, s in zip(agg7["final_train_loss_mean"], agg7["final_train_loss_sd"])],
            "max loss spike": [num(m, s, 2) for m, s in zip(agg7["max_loss_spike_ratio_mean"], agg7["max_loss_spike_ratio_sd"])],
            "notes": [status_note(r) for _, r in agg7.iterrows()]})
        tables["schedules"] = t7
        write_table(t7, "table_schedules", "Learning-rate schedules at batch size 128, base lr 1e-3, 10 epochs "
                    "(extension X4). The per-update schedule has an 18-32x smaller average step (D-023).")
        for _, r in agg7.iterrows():
            keys.add(f"X4-{r['optimizer'].replace('_', '')}-b{r['beta2']:g}-{r['schedule'].replace('_', '')}",
                     pct(r["best_val_acc_mean"], r["best_val_acc_sd"]))

    # T8: equal numbers of updates by longer training (X5)
    long = pick(df, optimizer="rmsprop", schedule="constant", lr=0.001, beta2=[0.9, 0.99], train_subset=None)
    long = long[((long["batch_size"] == 128) & long["epochs"].isin([10, 40])) |
                ((long["batch_size"] == 32) & (long["epochs"] == 10))]
    agg8 = aggregate(long, ["beta2", "batch_size", "epochs"], ACC_METRICS)
    if (agg8["epochs"] == 40).any():
        t8 = pd.DataFrame({
            "β2": agg8["beta2"].map(lambda v: f"{v:g}"), "batch size": agg8["batch_size"].astype(int),
            "epochs": agg8["epochs"].astype(int), "updates": [f"{int(s):,}" for s in agg8["steps_mean"]],
            "best val acc (%)": [pct(m, s) for m, s in zip(agg8["best_val_acc_mean"], agg8["best_val_acc_sd"])],
            "final val acc (%)": [pct(m, s) for m, s in zip(agg8["final_val_acc_mean"], agg8["final_val_acc_sd"])],
            "final train loss": [num(m, s) for m, s in zip(agg8["final_train_loss_mean"], agg8["final_train_loss_sd"])],
            "notes": [status_note(r) for _, r in agg8.iterrows()]})
        tables["matched_updates"] = t8
        write_table(t8, "table_matched_updates", "Equal numbers of updates (extension X5): batch size 128 for 40 epochs "
                    "vs batch size 32 for 10 epochs (RMSprop, lr 1e-3).")
        for _, r in agg8.iterrows():
            keys.add(f"X5-b{r['beta2']:g}-bs{int(r['batch_size'])}-e{int(r['epochs'])}",
                     pct(r["best_val_acc_mean"], r["best_val_acc_sd"]))

    # T5: equal numbers of updates (milestones) across batch sizes
    rows = []
    for (bs, beta2), group in rmsprop_bs_grid(df).groupby(["batch_size", "beta2"]):
        for step in (391, 1955, 3910):
            values = []
            for run_id, status in zip(group["run_id"], group["status"]):
                if status != "completed":
                    continue
                m = load_metrics(run_id)
                hit = m[(m["step"] == step) & m["val_acc"].notna()]
                if not hit.empty:
                    values.append(float(hit["val_acc"].iloc[0]))
            if values:
                rows.append({"batch size": int(bs), "β2": f"{beta2:g}", "updates": step,
                             "epochs": f"{step / math.ceil(50_000 / bs):.2f}",
                             "val acc (%)": pct(np.mean(values), sd(values)), "n": len(values)})
    if rows:
        t5 = pd.DataFrame(rows)
        tables["equal_updates"] = t5
        write_table(t5, "table_equal_updates", "Validation accuracy after the same number of updates "
                    "(milestones 391, 1955, 3910 = batch-size-128 epochs 1, 5, 10).")
    return tables


# ----------------------------------------------------------------------------- selection (rules (c), (d))
def candidates_for_selection(df: pd.DataFrame) -> pd.DataFrame:
    ten = df[(df["epochs"] == 10) & df["train_subset"].isna()]
    agg = aggregate(ten, ["config_key"], ["best_val_acc"])
    eligible = agg[(agg["n_completed"] == len(SEEDS)) & (agg["n_runs"] == len(SEEDS))].copy()
    eligible["sort_sd"] = eligible["best_val_acc_sd"].fillna(0.0)
    return eligible.sort_values(["best_val_acc_mean", "sort_sd"], ascending=[False, True])


def reference_run_ids(df: pd.DataFrame) -> list[dict]:
    """Fixed reference configurations for the test evaluation (methodology §9), plus tuned versions if present."""
    base = dict(schedule="constant", epochs=10, batch_size=128, train_subset=None)
    refs = [("RMSprop β2=0.99, lr 1e-3", dict(optimizer="rmsprop", beta2=0.99, lr=0.001)),
            ("Adam (0.9, 0.999), lr 1e-3", dict(optimizer="adam", lr=0.001)),
            ("SGD (momentum 0), lr 1e-3", dict(optimizer="sgd", lr=0.001)),
            ("Adam β1=0, β2=0.99, lr 1e-3", dict(optimizer="adam_b1zero", beta2=0.99, lr=0.001))]
    selections_path = EXPERIMENTS_DIR / "selections.json"
    if selections_path.exists():
        for name, sel in read_json(selections_path).items():
            if name.startswith("tuned_lr:"):
                arm = sel["arm"]
                refs.append((f"{name.split(':', 1)[1]} tuned lr={sel['selected']:g}",
                             {**{k: v for k, v in arm.items() if k in ("optimizer", "beta2", "beta1", "momentum")},
                              "lr": sel["selected"]}))
    out = []
    for label, cond in refs:
        group = pick(df, **base, **cond)
        if len(group) == len(SEEDS) and (group["status"] == "completed").all():
            out.append({"label": label, "run_ids": sorted(group["run_id"])})
    return out


def select_final_model(df: pd.DataFrame) -> dict:
    ranked = candidates_for_selection(df)
    if ranked.empty:
        raise SystemExit("No configuration has 3 completed seeds yet.")
    best = ranked.iloc[0]
    group = df[df["config_key"] == best["config_key"]]
    demo = group[group["seed"] == 42]["run_id"].iloc[0]
    selection = {
        "rule": "highest mean best-epoch validation accuracy over 3 completed seeds among 10-epoch configurations; "
                "tie -> lower SD (selection rule (c)); demo model = seed 42 best-validation checkpoint (rule (d))",
        "created": utc_now(),
        "selected": {"config_key": best["config_key"], "best_val_acc_mean": best["best_val_acc_mean"],
                     "best_val_acc_sd": best["best_val_acc_sd"], "run_ids": sorted(group["run_id"]),
                     "per_seed": best["best_val_acc_per_seed"]},
        "demo_run_id": demo,
        "candidates": [{"config_key": r["config_key"], "mean": r["best_val_acc_mean"], "sd": r["best_val_acc_sd"]}
                       for _, r in ranked.iterrows()],
        "evaluate": [{"label": f"selected: {best['config_key']}", "run_ids": sorted(group["run_id"])}]
                    + reference_run_ids(df),
        "note": "Chosen from validation accuracy only. The test set is evaluated afterwards by src/evaluate.py.",
    }
    write_json(SELECTION_PATH, selection)
    return selection


# ----------------------------------------------------------------------------- main
def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def run_all(make_figures: bool = True) -> None:
    df = load_runs()
    if df.empty:
        raise SystemExit("No runs in experiments/runs/.")
    df = add_derived(df)
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    df.drop(columns=[c for c in ("previous_failures",) if c in df]).to_csv(SUMMARIES_DIR / "all_runs.csv", index=False)
    cov = coverage()
    cov.to_csv(SUMMARIES_DIR / "coverage.csv", index=False)
    write_table(cov, "table_coverage", "Planned vs finished runs per stage.")
    problems = df[df["record_problems"].astype(bool)]
    keys = KeyNumbers()
    status_counts = df["status"].value_counts().to_dict()
    for status in ("completed", "diverged", "failed", "incomplete"):
        keys.add(f"runs-{status}", str(status_counts.get(status, 0)))
    keys.add("runs-total", str(len(df)))
    keys.add("runs-unstable", str(int(df["unstable"].fillna(False).astype(bool).sum())))
    keys.add("devices", ", ".join(sorted(set(",".join(df["devices"].dropna()).split(",")) - {""})))
    make_tables(df, keys)
    if SELECTION_PATH.exists():
        selection = read_json(SELECTION_PATH)
        keys.add("selected-config", selection["selected"]["config_key"].replace("_", "-"))
        keys.add("selected-bestval", pct(selection["selected"]["best_val_acc_mean"], selection["selected"]["best_val_acc_sd"]))
    test_path = SUMMARIES_DIR / "test_results.json"
    if test_path.exists():
        test_info = read_json(test_path)
        if test_info.get("selection_commit"):  # the commit that froze the selection, not the current HEAD
            keys.add("selection-commit", test_info["selection_commit"][:7])
        for i, group in enumerate(test_info["groups"]):
            keys.add(f"test-{i}-acc", pct(group["test_acc_mean"], group["test_acc_sd"]))
            keys.add(f"test-{i}-label", group["label"].replace("_", "-").replace("%", "pct"))
    keys.add("git-commit", git_commit())
    keys.save()
    if make_figures:
        from src import plotting
        plotting.make_result_figures(df)
    print(f"{len(df)} runs: {status_counts}. Record problems: {len(problems)}.")
    print(cov.to_string(index=False))
    if len(problems):
        print(problems[["run_id", "record_problems"]].to_string(index=False))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["all", "tables", "select", "coverage"])
    args = parser.parse_args(argv)
    if args.command == "coverage":
        print(coverage().to_string(index=False))
    elif args.command == "select":
        selection = select_final_model(add_derived(load_runs()))
        print(f"selected {selection['selected']['config_key']}: best val acc "
              f"{pct(selection['selected']['best_val_acc_mean'], selection['selected']['best_val_acc_sd'])}")
        print(f"demo run {selection['demo_run_id']}; wrote {SELECTION_PATH.relative_to(PROJECT_ROOT)}")
        print("Commit this file BEFORE running src/evaluate.py (test isolation, docs/methodology.md §9).")
    else:
        run_all(make_figures=args.command == "all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
