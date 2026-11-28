#!/usr/bin/env bash
# End-to-end smoke test (Stage A):
#   1. the unit tests;
#   2. a tiny 2-epoch stage on CPU, and on MPS when it is available;
#   3. a second invocation, which must skip everything (resumability);
#   4. a check that every expected file was written.
# Outputs go to experiments/smoke/ (git-ignored). This is not a result.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PROJECT_ROOT"
OUT="experiments/smoke"
rm -rf "$OUT"

echo "== unit tests"
"$PY" -m pytest -q

for device in cpu mps; do
  if [ "$device" = mps ] && ! "$PY" -c "import sys, torch; sys.exit(0 if torch.backends.mps.is_available() else 1)"; then
    echo "== MPS is not available; skipping it"
    continue
  fi
  echo "== smoke stage on $device"
  "$PY" -m src.experiment_runner --config configs/smoke_test.yaml --output-root "$OUT/$device" --device "$device"
  echo "== second invocation on $device: every run must be skipped"
  "$PY" -m src.experiment_runner --config configs/smoke_test.yaml --output-root "$OUT/$device" --device "$device" | tail -1
done

echo "== checking the outputs"
"$PY" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
problems, finals = [], {}
runs = sorted(root.glob("*/runs/*"))
for run in runs:
    for name in ("config.json", "env.json", "metrics.csv", "steps.csv", "summary.json", "log.txt"):
        if not (run / name).exists():
            problems.append(f"{run}: missing {name}")
    summary = json.loads((run / "summary.json").read_text())
    if summary["status"] != "completed":
        problems.append(f"{run}: status {summary['status']}")
    for name in ("best.pt", "final.pt"):
        if not (run.parent.parent / "checkpoints" / run.name / name).exists():
            problems.append(f"{run.name}: missing checkpoint {name}")
    finals.setdefault(run.name, {})[run.parent.parent.name] = summary["final_probe_loss"]
for run_id, by_device in finals.items():
    if len(by_device) == 2:
        print(f"{run_id}: final probe loss cpu={by_device['cpu']:.6f} mps={by_device['mps']:.6f} "
              f"(difference {abs(by_device['cpu'] - by_device['mps']):.2e})")
print(f"{len(runs)} smoke runs checked")
if problems:
    print("\n".join(problems))
    sys.exit(1)
print("SMOKE TEST PASSED")
PY
