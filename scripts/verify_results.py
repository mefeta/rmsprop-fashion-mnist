"""Independent checks of the reported results (used for docs/verification_report.md).

  .venv/bin/python scripts/verify_results.py

This script deliberately does NOT import src/analysis.py. It reads the raw files with the standard library
and checks the generated outputs against them:
  1. every run's summary.json against its own metrics.csv (best/final accuracy, final loss, update count);
  2. every RMSprop beta2 x batch-size table cell against a recomputation from the summaries;
  3. the heatmap's sidecar CSV against the same recomputation;
  4. identical initial weights for every optimizer with the same seed (init_hash);
  5. one device for all main runs;
  6. the test evaluation happened after the model selection was committed.
Exit code 1 if any check fails. Results also go to results/summaries/verification_checks.json.
"""
import csv
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "experiments" / "runs"
checks, failures = [], []


def record(name, ok, detail):
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    if not ok:
        failures.append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


summaries = {}
for run in sorted(RUNS.iterdir()):
    if (run / "summary.json").exists():
        summaries[run.name] = json.loads((run / "summary.json").read_text())

# 1. summary.json vs metrics.csv
bad = []
for run_id, s in summaries.items():
    if s["status"] != "completed":
        continue
    rows = [r for r in read_csv(RUNS / run_id / "metrics.csv") if r["kind"] == "epoch"]
    trained = [r for r in rows if int(r["epoch"]) >= 1]
    best = max(float(r["val_acc"]) for r in trained)
    last = trained[-1]
    config = json.loads((RUNS / run_id / "config.json").read_text())
    ok = (close(best, s["best_val_acc"]) and close(last["val_acc"], s["final_val_acc"])
          and close(last["train_loss"], s["final_train_loss"]) and int(last["epoch"]) == s["epochs"]
          and s["steps"] == s["epochs"] * config["steps_per_epoch"] and len(rows) == s["epochs"] + 1)
    if not ok:
        bad.append(run_id)
record("summaries match metrics.csv", not bad,
       f"{sum(1 for s in summaries.values() if s['status'] == 'completed') - len(bad)} completed runs consistent"
       + (f"; inconsistent: {bad[:5]}" if bad else ""))

# 2. table cells (RMSprop, lr 1e-3, constant, 10 epochs) recomputed from summaries
groups = defaultdict(list)
for s in summaries.values():
    if (s["optimizer"], s["lr"], s["schedule"], s["epochs"], s.get("train_subset")) == ("rmsprop", 0.001, "constant", 10, None) \
            and s["status"] == "completed":
        groups[(s["batch_size"], s["beta2"])].append(s["best_val_acc"])
table_path = ROOT / "results" / "tables" / "table_rmsprop_beta2_batch.csv"
mismatches, compared = [], 0
if table_path.exists():
    for row in read_csv(table_path):
        values = groups.get((int(row["batch size"]), float(row["β2"])), [])
        if not values:
            continue
        mean, sd = 100 * statistics.fmean(values), 100 * statistics.stdev(values) if len(values) > 1 else None
        expected = f"{mean:.2f}" + (f" ± {sd:.2f}" if sd is not None else "")
        compared += 1
        if row["best val acc (%)"] != expected:
            mismatches.append((row["batch size"], row["β2"], row["best val acc (%)"], expected))
record("table cells recomputed independently", compared > 0 and not mismatches,
       f"{compared} cells compared" + (f"; mismatches: {mismatches}" if mismatches else ""))

# 3. heatmap sidecar CSV
heat = ROOT / "results" / "figures" / "fig08_heatmap_batch_beta2.csv"
heat_bad, heat_n = [], 0
if heat.exists():
    for row in read_csv(heat):
        values = groups.get((int(float(row["batch_size"])), float(row["beta2"])), [])
        if values and row["mean_pct"]:
            heat_n += 1
            if not close(float(row["mean_pct"]), 100 * statistics.fmean(values), 1e-6):
                heat_bad.append(row)
record("heatmap data matches the raw records", heat_n > 0 and not heat_bad, f"{heat_n} cells compared")

# 4. matched initial weights per seed
by_seed = defaultdict(set)
for s in summaries.values():
    if s.get("init_hash"):
        by_seed[s["seed"]].add(s["init_hash"])
record("same seed -> identical initial weights", all(len(h) == 1 for h in by_seed.values()),
       {str(seed): len(h) for seed, h in sorted(by_seed.items())})

# 5. devices
devices = defaultdict(int)
for run_id in summaries:
    env = json.loads((RUNS / run_id / "env.json").read_text())
    for session in env["sessions"]:
        devices[session["device"]] += 1
record("one device type for all runs", len(devices) == 1, dict(devices))

# 6. test evaluation after the selection commit
selection = ROOT / "results" / "summaries" / "model_selection.json"
test = ROOT / "results" / "summaries" / "test_results.json"
if selection.exists() and test.exists():
    log = subprocess.run(["git", "log", "--follow", "--format=%H %cI", "--", str(selection.relative_to(ROOT))],
                         cwd=ROOT, capture_output=True, text=True).stdout.split()
    test_info = json.loads(test.read_text())
    if log:
        first_commit_time = datetime.fromisoformat(log[-1])
        test_time = datetime.fromisoformat(test_info["created"].replace("Z", "+00:00"))
        record("test set used only after the selection commit",
               test_time > first_commit_time and test_info.get("selection_commit") is not None,
               f"selection first committed {first_commit_time.isoformat()}, test evaluation {test_time.isoformat()}")
    else:
        record("test set used only after the selection commit", False, "model_selection.json is not committed")
else:
    print("[SKIP] test-set order check: selection or test results not produced yet")

out = ROOT / "results" / "summaries" / "verification_checks.json"
out.write_text(json.dumps({"checks": checks, "failures": failures}, indent=2, ensure_ascii=False) + "\n")
print(f"\n{len(checks) - len(failures)}/{len(checks)} checks passed")
sys.exit(1 if failures else 0)
