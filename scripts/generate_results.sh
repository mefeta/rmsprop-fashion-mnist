#!/usr/bin/env bash
# Regenerate every table, figure and key number from the raw run records in experiments/runs/
# and reproduction/runs/.
# It does no training and does not touch the test set. The test-set outputs (fig13, fig14,
# table_test_results) come from `python -m src.evaluate`, which runs once, after the model selection
# has been committed (test isolation, docs/methodology.md §9).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PROJECT_ROOT"
"$PY" -m src.plotting dataset
"$PY" -m src.analysis all
"$PY" -m src.reproduction   # ResNet-18 / CIFAR reproduction (reads reproduction/runs/)
echo "Tables: results/tables/   Figures: results/figures/   Summaries: results/summaries/"
