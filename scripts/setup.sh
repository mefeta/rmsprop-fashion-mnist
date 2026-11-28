#!/usr/bin/env bash
# Create the local virtual environment (.venv) and install the dependencies.
#   bash scripts/setup.sh           install the pinned versions from requirements.txt
#   bash scripts/setup.sh --fresh   resolve the newest versions again and re-pin them
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PROJECT_ROOT"

BASE_PY="${BASE_PY:-}"
if [ -z "$BASE_PY" ]; then
  for candidate in python3.13 python3.12 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then BASE_PY="$(command -v "$candidate")"; break; fi
  done
fi
echo "Base interpreter: $BASE_PY ($("$BASE_PY" --version 2>&1))"

[ -x .venv/bin/python ] || "$BASE_PY" -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip

PACKAGES="torch torchvision numpy pandas matplotlib pyyaml pytest streamlit nbformat nbclient ipykernel"
if [ "${1:-}" = "--fresh" ] || [ ! -f requirements.txt ]; then
  .venv/bin/python -m pip install --quiet $PACKAGES
  # Pin the exact installed version of every direct dependency.
  .venv/bin/python - "$PACKAGES" > requirements.txt <<'PY'
import sys
from importlib.metadata import version
print("# Direct dependencies, pinned by scripts/setup.sh --fresh (Python %d.%d)." % sys.version_info[:2])
print("# Google Colab uses its preinstalled torch/torchvision instead (see docs/colab_guide.md).")
for name in sys.argv[1].split():
    print(f"{name}=={version(name)}")
PY
else
  .venv/bin/python -m pip install --quiet -r requirements.txt
fi

.venv/bin/python - <<'PY'
import platform, torch
print(f"Python {platform.python_version()} | torch {torch.__version__} | "
      f"MPS available: {torch.backends.mps.is_available()} | CUDA available: {torch.cuda.is_available()}")
PY
