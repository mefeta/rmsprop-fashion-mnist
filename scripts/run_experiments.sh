#!/usr/bin/env bash
# Run experiment stages LOCALLY. The main runs are planned on Colab (notebooks/colab_train.ipynb);
# this script runs the same stages with the same runner on this machine.
#   bash scripts/run_experiments.sh                    core stages C, D, E
#   bash scripts/run_experiments.sh all                core + extensions X1-X5, in priority order
#   bash scripts/run_experiments.sh configs/<a>.yaml   specific stages
# DEVICE=cpu|mps|cuda chooses the device (default: auto).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PROJECT_ROOT"
CORE=(configs/main_experiments.yaml configs/optimizer_comparison.yaml configs/learning_rate_sweep.yaml)
EXT=(configs/ext_x1_rq5_sweep.yaml configs/ext_x2_small_batch.yaml configs/ext_x3_tuned_lr.yaml
     configs/ext_x4_schedules.yaml configs/ext_x5_matched_updates.yaml)
if [ $# -eq 0 ]; then STAGES=("${CORE[@]}")
elif [ "$1" = all ]; then STAGES=("${CORE[@]}" "${EXT[@]}")
else STAGES=("$@"); fi
if pgrep -f "src.experiment_runner --config" >/dev/null; then
  echo "Another experiment_runner is already training; refusing to start a second one."
  exit 1
fi
CAFFEINATE=""
command -v caffeinate >/dev/null && CAFFEINATE="caffeinate -i"
$CAFFEINATE "$PY" -m src.experiment_runner --config "${STAGES[@]}" --device "${DEVICE:-auto}"
"$PY" -m src.experiment_runner --status
