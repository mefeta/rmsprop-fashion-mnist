#!/usr/bin/env bash
# Package the code for Google Colab as dist/rmsprop_colab_bundle.zip.
# Upload it to Google Drive (My Drive/RMSprop-Final-Project/), then open
# notebooks/colab_train.ipynb in Colab. Full steps: docs/colab_guide.md.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PROJECT_ROOT"
"$PY" scripts/build_notebooks.py
mkdir -p dist
OUT=dist/rmsprop_colab_bundle.zip
rm -f "$OUT"
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
DIRTY=$(git status --porcelain -- src configs splits tests scripts notebooks | wc -l | tr -d ' ')
{
  echo "bundle created: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git commit: $COMMIT (files with uncommitted changes in the bundle: $DIRTY)"
  echo "split: $(grep -o '"split_id": "[^"]*"' splits/fashion_mnist_split_seed0.json)"
} > dist/BUNDLE_INFO.txt
zip -q -r "$OUT" src configs splits tests scripts/make_results_bundle.py pyproject.toml requirements.txt \
  notebooks/colab_train.ipynb -x '*/__pycache__/*' '*.pyc'
(cd dist && zip -q "$(basename "$OUT")" BUNDLE_INFO.txt)
echo "Created $OUT ($(du -h "$OUT" | cut -f1))"
cat dist/BUNDLE_INFO.txt
