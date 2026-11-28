#!/usr/bin/env bash
# Local device benchmark (Stage B). Trains one full-data epoch at batch sizes 32 and 128:
# on CPU with 4, 8 and 12 threads, and on Apple MPS. Writes results/summaries/benchmark_local.{json,md}.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PROJECT_ROOT"
caffeinate -i "$PY" -m src.benchmark --devices cpu mps --batch-sizes 32 128 --cpu-threads 4 8 12 --tag local "$@"
