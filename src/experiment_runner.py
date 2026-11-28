"""Turn stage configs (configs/*.yaml) into runs and train them one after another.

  python -m src.experiment_runner --config configs/main_experiments.yaml [--output-root experiments] [--device auto]
  python -m src.experiment_runner --config configs/main_experiments.yaml --dry-run
  python -m src.experiment_runner --status                 # all stages, in the planned order

- A run's identity is its canonical configuration, i.e. the experimental fields only (DECISIONS.md D-010).
  An identical configuration requested by two stages is trained once.
- Finished runs (completed or diverged) are skipped. Unfinished ones resume from their last checkpoint.
  Failed runs (exceptions) are retried, and their failure record is kept.
- The pre-declared selection rules (DECISIONS.md D-012) are applied automatically and logged
  in <output-root>/selections.json.

Output layout under --output-root (default experiments/):
  runs/<run_id>/...   records of each run       checkpoints/<run_id>/...   model checkpoints
  selections.json     automatic selections      runner_log.txt             log of every invocation
"""
from __future__ import annotations

import argparse
import itertools
import math
import statistics
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import torch
import yaml

from src.data import load_data, load_split
from src.train import FINAL_STATUSES, run_training
from src.utils import CONFIGS_DIR, EXPERIMENTS_DIR, SEEDS, read_json, resolve_device, stable_hash, utc_now, write_json

# Stage order used by --status, the Colab notebook and the analysis (core first, then extensions).
STAGE_FILES = ("main_experiments.yaml", "optimizer_comparison.yaml", "learning_rate_sweep.yaml",
               "ext_x1_rq5_sweep.yaml", "ext_x2_small_batch.yaml", "ext_x3_tuned_lr.yaml",
               "ext_x4_schedules.yaml", "ext_x5_matched_updates.yaml")

DEFAULTS = {
    "epochs": 10, "schedule": "constant", "eps": 1e-8, "weight_decay": 0.0, "momentum": 0.0,
    "centered": False, "beta1": None, "beta2": None, "bias_correction": False, "train_subset": None,
    "model": "fashion_cnn", "loss": "cross_entropy", "protocol": 1,
    # measurement settings: they do not change training, so they are not part of the run identity
    "probe_size": 10_000, "log_every": 10, "milestone_steps": "auto",
}
IDENTITY_FIELDS = ("optimizer", "lr", "beta1", "beta2", "momentum", "centered", "eps", "weight_decay",
                   "bias_correction", "batch_size", "epochs", "seed", "schedule", "train_subset", "split_id",
                   "model", "loss", "protocol")
SCHEDULE_TAGS = {"constant": "const", "upstream_epoch_invsqrt": "epinvsqrt", "iter_invsqrt": "itinvsqrt"}
# Milestone evaluations happen after the number of updates that batch size 128 needs for
# epochs 1, 5 and 10, so all batch sizes can be compared at equal numbers of updates.
MILESTONE_EPOCHS_AT_BS128 = (1, 5, 10)


class SelectionPending(Exception):
    """A selection needs runs that have not finished yet."""


# ----------------------------------------------------------------------------- configurations
def canonicalize(cfg: dict) -> dict:
    """Fill defaults and blank out hyperparameters the optimizer does not use."""
    c = {**DEFAULTS, **cfg}
    opt = c.get("optimizer")
    if opt == "rmsprop":
        c.update(beta1=None, bias_correction=False)
    elif opt == "adam":
        c.update(beta1=0.9 if c["beta1"] is None else c["beta1"],
                 beta2=0.999 if c["beta2"] is None else c["beta2"],
                 momentum=None, centered=None, bias_correction=False)
    elif opt == "adam_b1zero":
        c.update(beta1=0.0, momentum=None, centered=None, bias_correction=False)
    elif opt == "sgd":
        c.update(beta1=None, beta2=None, eps=None, centered=None, bias_correction=False)
    elif opt == "manual_rmsprop":
        c.update(beta1=None, momentum=None, centered=None)
    else:
        raise ValueError(f"unknown optimizer {opt!r}")
    if opt in ("rmsprop", "adam_b1zero", "manual_rmsprop") and c["beta2"] is None:
        raise ValueError(f"{opt} needs beta2")
    for key in ("lr", "eps", "weight_decay", "momentum", "beta1", "beta2"):
        if c.get(key) is not None:
            c[key] = float(f"{float(c[key]):.12g}")
    for key in ("batch_size", "epochs", "seed", "probe_size", "log_every"):
        c[key] = int(c[key])
    if c["schedule"] not in SCHEDULE_TAGS:
        raise ValueError(f"unknown schedule {c['schedule']!r}")
    return c


def readable_name(c: dict) -> str:
    parts = [c["optimizer"]]
    if c["optimizer"] in ("rmsprop", "adam_b1zero", "manual_rmsprop"):
        parts.append(f"b2-{c['beta2']:g}")
    elif c["optimizer"] == "adam":
        parts.append(f"b1-{c['beta1']:g}-b2-{c['beta2']:g}")
    elif c["optimizer"] == "sgd":
        parts.append(f"m-{c['momentum']:g}")
    parts += [f"bs{c['batch_size']}", f"lr{c['lr']:g}", SCHEDULE_TAGS[c["schedule"]], f"e{c['epochs']}"]
    if c.get("train_subset"):
        parts.append(f"n{c['train_subset']}")
    parts.append(f"s{c['seed']}")
    return "_".join(parts)


def arm_label(cfg: dict) -> str:
    """Readable name of a configuration without learning rate and seed, e.g. 'adam_b1-0.9-b2-0.999_bs128'."""
    c = canonicalize({**cfg, "lr": 1.0, "seed": 0})
    return readable_name(c).split("_lr")[0]


def finalize(cfg: dict, split_id: str, n_train: int) -> dict:
    """Canonical config + resolved milestones + config hash + run id."""
    c = canonicalize({**cfg, "split_id": split_id})
    if c["milestone_steps"] == "auto":
        steps_at_bs128 = math.ceil(n_train / 128)
        c["milestone_steps"] = [steps_at_bs128 * k for k in MILESTONE_EPOCHS_AT_BS128]
    c["config_hash"] = stable_hash({key: c.get(key) for key in IDENTITY_FIELDS}, length=8)
    c["run_id"] = f"{readable_name(c)}-{c['config_hash']}"
    return c


def expand_grid(grid: dict) -> list[dict]:
    keys = list(grid)
    values = [v if isinstance(v, list) else [v] for v in grid.values()]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def load_stage(path) -> dict:
    stage = yaml.safe_load(Path(path).read_text())
    if "stage" not in stage:
        raise ValueError(f"{path}: missing 'stage'")
    return stage


def seed_major(configs: list[dict]) -> list[dict]:
    """Run all configurations of the first seed, then the second, ... so that a stage that is
    stopped early still covers every configuration once."""
    rank = {seed: i for i, seed in enumerate(SEEDS)}
    return sorted(configs, key=lambda c: rank.get(c["seed"], len(SEEDS)))


def mean_sd(values: list[float]) -> tuple[float, float | None]:
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else None)


# ----------------------------------------------------------------------------- runner
class Runner:
    def __init__(self, output_root=EXPERIMENTS_DIR, device: str = "auto", dry_run: bool = False,
                 retry_failed: bool = True, max_runs: int | None = None, quiet: bool = False):
        self.root = Path(output_root)
        self.runs_dir = self.root / "runs"
        self.ckpt_dir = self.root / "checkpoints"
        self.selections_path = self.root / "selections.json"
        self.device = resolve_device(device) if not dry_run else torch.device("cpu")
        self.dry_run, self.retry_failed, self.max_runs, self.quiet = dry_run, retry_failed, max_runs, quiet
        self.split = load_split()
        self._data_cache: dict = {}
        self.plan: list[tuple[dict, str]] = []
        self.counts: Counter = Counter()
        self.trained = 0
        self.run_times: list[float] = []

    # --- helpers
    def log(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        if not self.quiet:
            print(line, flush=True)
        if not self.dry_run:
            self.root.mkdir(parents=True, exist_ok=True)
            with (self.root / "runner_log.txt").open("a") as handle:
                handle.write(line + "\n")

    def finalize(self, cfg: dict) -> dict:
        n_train = cfg.get("train_subset") or self.split["sizes"]["train"]
        return finalize(cfg, self.split["split_id"], n_train)

    def summary(self, run_id: str) -> dict | None:
        path = self.runs_dir / run_id / "summary.json"
        return read_json(path) if path.exists() else None

    def status(self, run_id: str) -> str:
        summary = self.summary(run_id)
        if summary is not None:
            return summary["status"]
        return "incomplete" if (self.runs_dir / run_id / "config.json").exists() else "missing"

    def data_for(self, c: dict):
        key = (c.get("train_subset"), c["probe_size"])
        if key not in self._data_cache:
            self._data_cache[key] = load_data(self.device, train_subset=c.get("train_subset"),
                                              probe_size=c["probe_size"])
        return self._data_cache[key]

    # --- running
    def ensure(self, c: dict) -> None:
        """Train the finalized config `c` unless it is already finished."""
        status = self.status(c["run_id"])
        self.plan.append((c, status))
        if self.dry_run:
            return
        if status in FINAL_STATUSES or (status == "failed" and not self.retry_failed):
            self.counts["skipped"] += 1
            return
        if self.max_runs is not None and self.trained >= self.max_runs:
            self.counts["not_started"] += 1
            return
        self.train(c)

    def train(self, c: dict) -> None:
        run_dir = self.runs_dir / c["run_id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        previous = self.summary(c["run_id"])
        log_file = run_dir / "log.txt"

        def run_log(message: str) -> None:
            with log_file.open("a") as handle:
                handle.write(f"[{utc_now()}] {message}\n")
            self.log(f"  {c['run_id']}: {message}")

        run_log(f"start on {self.device} (stage {c.get('stage')})")
        t0 = time.time()
        try:
            summary = run_training(c, run_dir, self.ckpt_dir / c["run_id"], self.data_for(c), self.device, log=run_log)
            if previous and previous.get("status") == "failed":
                summary["previous_failures"] = previous.get("previous_failures", [])
                write_json(run_dir / "summary.json", summary)
            self.counts[summary["status"]] += 1
            run_log(f"finished: {summary['status']}  best_val_acc={summary['best_val_acc']}  "
                    f"time={summary['train_time_s'] + summary['eval_time_s']:.0f}s")
        except KeyboardInterrupt:
            run_log("interrupted by the user (will resume next time)")
            raise
        except Exception as exc:  # keep going with the next run, but record the failure honestly
            tb = traceback.format_exc()
            run_log(f"FAILED: {exc!r}\n{tb}")
            failure = {"failure_reason": repr(exc), "traceback": tb, "time": utc_now(), "device": str(self.device)}
            failures = (previous or {}).get("previous_failures", []) + [failure]
            write_json(run_dir / "summary.json", {**(previous or {}), "run_id": c["run_id"], "status": "failed",
                                                  "failure_reason": repr(exc), "previous_failures": failures})
            self.counts["failed"] += 1
        self.trained += 1
        self.run_times.append(time.time() - t0)

    # --- selections (DECISIONS.md D-012)
    def record_selection(self, name: str, result: dict) -> None:
        if self.dry_run:
            return
        selections = read_json(self.selections_path) if self.selections_path.exists() else {}
        old = selections.get(name)
        result["first_resolved"] = old.get("first_resolved", old.get("resolved")) if old else utc_now()
        result["resolved"] = utc_now()
        if old and old.get("selected") != result["selected"]:
            result["history"] = old.get("history", []) + [{"selected": old.get("selected"), "resolved": old.get("resolved")}]
        selections[name] = result
        write_json(self.selections_path, selections)

    def select_best_mean(self, name: str, spec: dict):
        """(a) Candidate with the highest mean best-validation accuracy over all seeds.
        A candidate with a diverged seed is not eligible; a missing seed makes the selection pending."""
        candidates = []
        for value in spec["candidates"]:
            per_seed = {}
            for seed in spec["seeds"]:
                c = self.finalize({**spec["where"], spec["vary"]: value, "seed": seed})
                summary = self.summary(c["run_id"])
                if summary is None or summary["status"] not in FINAL_STATUSES:
                    raise SelectionPending(f"{name} needs {c['run_id']}")
                per_seed[seed] = summary
            accs = [s["best_val_acc"] for s in per_seed.values()]
            mean, sd = mean_sd(accs)
            candidates.append({"value": value, "mean_best_val_acc": mean, "sd": sd,
                               "per_seed": {str(k): s["best_val_acc"] for k, s in per_seed.items()},
                               "eligible": all(s["status"] == "completed" for s in per_seed.values())})
        eligible = [c for c in candidates if c["eligible"]]
        if not eligible:
            raise RuntimeError(f"selection {name}: no eligible candidate (all diverged)")
        best = max(eligible, key=lambda c: (c["mean_best_val_acc"], -(c["sd"] or 0.0)))
        self.record_selection(name, {"rule": "max mean best-validation accuracy over seeds (D-012 a)",
                                     "vary": spec["vary"], "where": spec["where"], "seeds": spec["seeds"],
                                     "candidates": candidates, "selected": best["value"]})
        return best["value"]

    def resolver(self, stage: dict):
        specs = stage.get("selections", {})
        cache: dict = {}

        def resolve(value):
            if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
                name = value[2:-1]
                if name not in cache:
                    cache[name] = self.select_best_mean(name, specs[name])
                return cache[name]
            return value
        return resolve

    # --- stages
    def run_stage(self, stage: dict) -> list[str]:
        """Train (or, in dry-run mode, list) every run of a stage. Returns pending selections."""
        if "procedure" in stage:
            return self.run_tune_lr(stage)
        resolve = self.resolver(stage)
        configs, pending, seen = [], [], set()
        for group in stage.get("groups") or [stage["grid"]]:
            for combo in expand_grid(group):
                raw = {**stage.get("base", {}), **combo, "stage": stage["stage"]}
                try:
                    raw = {key: resolve(value) for key, value in raw.items()}
                except SelectionPending as exc:
                    if str(exc) not in pending:
                        pending.append(str(exc))
                    continue
                c = self.finalize(raw)
                if c["run_id"] not in seen:
                    seen.add(c["run_id"])
                    configs.append(c)
        configs = seed_major(configs)
        to_train = sum(1 for c in configs if self.status(c["run_id"]) not in FINAL_STATUSES)
        self.log(f"stage {stage['stage']}: {len(configs)} runs ({to_train} to train)"
                 + (f"; pending: {pending}" if pending else ""))
        done_before = self.trained
        for c in configs:
            self.ensure(c)
            if not self.dry_run and self.trained > done_before and self.run_times:
                remaining = sum(1 for cc in configs if self.status(cc["run_id"]) not in FINAL_STATUSES)
                eta = statistics.fmean(self.run_times) * remaining
                self.log(f"stage {stage['stage']}: {remaining} runs left, about {eta / 60:.0f} min")
        return pending

    def run_tune_lr(self, stage: dict) -> list[str]:
        """(b) Tuned learning rate: best seed-`tuning_seed` validation accuracy on the grid, one extra
        x10 step if the winner is on the edge, then all final seeds at the chosen rate (D-012 b)."""
        proc, pending = stage["procedure"], []
        for arm in proc["arms"]:
            base = {**stage.get("base", {}), **arm, "stage": stage["stage"]}
            name = f"tuned_lr:{arm_label(base)}"
            tried = sorted(float(lr) for lr in proc["lr_grid"])
            try:
                for lr in tried:
                    self.ensure(self.finalize({**base, "lr": lr, "seed": proc["tuning_seed"]}))
                best = self._best_lr(base, tried, proc["tuning_seed"])
                if proc.get("extend_edge", True) and best in (tried[0], tried[-1]) and len(tried) == len(proc["lr_grid"]):
                    extra = float(f"{(best * 10 if best == tried[-1] else best / 10):.12g}")
                    self.ensure(self.finalize({**base, "lr": extra, "seed": proc["tuning_seed"]}))
                    tried = sorted(tried + [extra])
                    best = self._best_lr(base, tried, proc["tuning_seed"])
            except SelectionPending as exc:
                pending.append(str(exc))
                continue
            self.record_selection(name, {"rule": "best tuning-seed validation accuracy on the grid, "
                                                 "one x10 extension at an edge (D-012 b)",
                                         "arm": arm, "tuning_seed": proc["tuning_seed"], "lr_tried": tried,
                                         "per_lr": self._lr_table(base, tried, proc["tuning_seed"]),
                                         "selected": best})
            for seed in proc["final_seeds"]:
                self.ensure(self.finalize({**base, "lr": best, "seed": seed}))
        return pending

    def _lr_table(self, base, lrs, seed) -> dict:
        table = {}
        for lr in lrs:
            summary = self.summary(self.finalize({**base, "lr": lr, "seed": seed})["run_id"])
            table[f"{lr:g}"] = None if summary is None else {"status": summary["status"],
                                                            "best_val_acc": summary.get("best_val_acc")}
        return table

    def _best_lr(self, base, lrs, seed) -> float:
        scored = []
        for lr in lrs:
            c = self.finalize({**base, "lr": lr, "seed": seed})
            summary = self.summary(c["run_id"])
            if summary is None or summary["status"] not in FINAL_STATUSES:
                raise SelectionPending(f"tuned learning rate needs {c['run_id']}")
            if summary["status"] == "completed":
                scored.append((summary["best_val_acc"], -lr, lr))
        if not scored:
            raise RuntimeError(f"all tuning runs diverged for {base}")
        return max(scored)[2]


# ----------------------------------------------------------------------------- command line
def default_stage_paths() -> list[Path]:
    return [CONFIGS_DIR / name for name in STAGE_FILES if (CONFIGS_DIR / name).exists()]


def print_status(paths, output_root) -> list[dict]:
    rows = []
    for path in paths:
        runner = Runner(output_root, dry_run=True, quiet=True)
        stage = load_stage(path)
        pending = runner.run_stage(stage)
        counts = Counter(status for _, status in runner.plan)
        row = {"stage": stage["stage"], "file": Path(path).name, "expected": len(runner.plan), **counts,
               "pending": pending}
        rows.append(row)
        print(f"{stage['stage']:<22} runs {len(runner.plan):>3}  completed {counts['completed']:>3}  "
              f"diverged {counts['diverged']:>2}  failed {counts['failed']:>2}  incomplete {counts['incomplete']:>2}  "
              f"missing {counts['missing']:>3}" + (f"  (+ pending selection: {len(pending)})" if pending else ""))
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", nargs="+", help="stage YAML file(s), run in the given order")
    parser.add_argument("--status", nargs="*", metavar="CONFIG", help="show progress (default: all stages)")
    parser.add_argument("--output-root", default=str(EXPERIMENTS_DIR))
    parser.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    parser.add_argument("--threads", type=int, help="torch CPU threads")
    parser.add_argument("--dry-run", action="store_true", help="list the runs without training")
    parser.add_argument("--no-retry-failed", action="store_true")
    parser.add_argument("--max-runs", type=int, help="train at most this many runs (testing)")
    args = parser.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.status is not None:
        print_status(args.status or default_stage_paths(), args.output_root)
        return 0
    if not args.config:
        parser.error("give --config or --status")

    runner = Runner(args.output_root, device=args.device, dry_run=args.dry_run,
                    retry_failed=not args.no_retry_failed, max_runs=args.max_runs)
    runner.log(f"=== invocation {utc_now()} device={runner.device} configs={args.config}")
    all_pending = []
    for path in args.config:
        all_pending += runner.run_stage(load_stage(path))
    if args.dry_run:
        for c, status in runner.plan:
            print(f"{status:<10} {c['run_id']}")
    counts = dict(runner.counts)
    runner.log(f"=== done: {counts}" + (f"; pending selections: {all_pending}" if all_pending else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
