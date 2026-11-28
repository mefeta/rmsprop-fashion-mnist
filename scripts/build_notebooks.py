"""Generate the notebooks from this file, so their content stays reviewable as plain Python.

  .venv/bin/python scripts/build_notebooks.py

- notebooks/project_analysis.ipynb: a walkthrough of the results, built from the saved records. It is also
  the notebook fallback for the demo. Open it in VS Code with the .venv kernel, or execute it headlessly
  (see docs/verification_report.md).
- notebooks/colab_train.ipynb: an OPTIONAL reproduction of the experiments on Google Colab
  (docs/colab_guide.md). The reported results were produced locally on Apple MPS (DECISIONS.md D-022).
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


analysis = nbf.v4.new_notebook()
analysis.cells = [
    md("""
# Investigating RMSprop β2 on Fashion-MNIST: results walkthrough

This notebook only **reads** saved records: the raw runs in `experiments/runs/`, the generated tables and
figures in `results/`, and the final model in `models/`. It trains nothing. Use it to inspect the results,
to check the reported numbers yourself, or as a fallback demo if the Streamlit dashboard does not start.
"""),
    code("""
import os, sys
from pathlib import Path
root = Path.cwd()
while not (root / "src").exists() and root != root.parent:
    root = root.parent
os.chdir(root); sys.path.insert(0, str(root))
import pandas as pd
from IPython.display import Image, Markdown, display
from src.analysis import load_runs, load_metrics
runs = load_runs()
print(f"{len(runs)} run records")
runs.groupby(["status", "outcome"]).size().rename("runs")
"""),
    md("## 1. RMSprop: β2 × batch size (learning rate 1e-3, 10 epochs, 3 seeds)"),
    code("""
display(pd.read_csv("results/tables/table_rmsprop_beta2_batch.csv"))
display(Image("results/figures/fig08_heatmap_batch_beta2.png"))
display(Image("results/figures/fig04_val_acc_vs_epoch.png"))
"""),
    md("""
## 2. Check a reported number yourself

The next cell recomputes one cell of the table directly from the raw `summary.json` files. It does not use
`src/analysis.py`. The result should match the table above: β2 = 0.99, batch size 128, mean ± sample SD over seeds.
"""),
    code("""
import json, statistics
values = []
for run_dir in sorted(Path("experiments/runs").iterdir()):
    if not (run_dir / "summary.json").is_file():
        continue
    s = json.loads((run_dir / "summary.json").read_text())
    if (s["optimizer"], s["beta2"], s["batch_size"], s["lr"], s["schedule"], s["epochs"]) == ("rmsprop", 0.99, 128, 0.001, "constant", 10) \\
            and s["status"] == "completed":
        values.append(s["best_val_acc"])
print(f"n = {len(values)}: {100 * statistics.fmean(values):.2f} ± {100 * statistics.stdev(values):.2f} %")
"""),
    md("## 3. Optimizers, learning rate and the RMSprop vs Adam(β1 = 0) comparison"),
    code("""
for name in ["table_optimizers_fixed_lr", "table_lr_sweep", "table_rmsprop_vs_adam_b1zero"]:
    path = Path(f"results/tables/{name}.csv")
    if path.exists():
        display(Markdown(f"**{name}**")); display(pd.read_csv(path))
for fig in ["fig10_optimizer_comparison", "fig16_early_transient", "fig17_rmsprop_vs_adam_b1zero"]:
    if Path(f"results/figures/{fig}.png").exists():
        display(Image(f"results/figures/{fig}.png"))
"""),
    md("## 4. Final model on test images (after model selection)"),
    code("""
import torch
from src.data import CLASS_NAMES, load_raw, normalize
from src.model import FashionCNN
path = Path("models/final_model.pt")
if path.exists():
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = FashionCNN(); model.load_state_dict(state["model"]); model.eval()
    meta = state["meta"]
    images, labels = load_raw(train=False, download=False)
    x = normalize(images[:12], meta["normalization"]["mean"], meta["normalization"]["std"])
    with torch.no_grad():
        preds = model(x).argmax(1)
    for i in range(12):
        print(f"test {i:2d}: true {CLASS_NAMES[labels[i]]:<12} predicted {CLASS_NAMES[preds[i]]:<12}"
              + ("" if preds[i] == labels[i] else "  <- wrong"))
    display(pd.read_csv("results/tables/table_test_results.csv"))
else:
    print("models/final_model.pt does not exist yet (created by `python -m src.evaluate`).")
"""),
    md("Conclusions, limitations and the comparison with the paper are in `docs/results_analysis.md`."),
]

colab = nbf.v4.new_notebook()
colab.cells = [
    md("""
# OPTIONAL: reproduce the experiments on Google Colab

The reported results were produced locally on an Apple M2 Pro GPU (DECISIONS.md D-022). This notebook
reproduces them on other hardware, and its results will agree only within a numerical tolerance, not
bitwise. **Never mix its runs with the local runs in one comparison.** Step-by-step instructions are in
`docs/colab_guide.md`.
1. Upload `dist/rmsprop_colab_bundle.zip` to `My Drive/RMSprop-Final-Project/`.
2. Choose Runtime → Change runtime type → GPU.
3. Choose Runtime → Run all. If Colab disconnects, run all again: finished runs are skipped.
"""),
    code("""
DRIVE_FOLDER = "/content/drive/MyDrive/RMSprop-Final-Project"
BUNDLE = f"{DRIVE_FOLDER}/rmsprop_colab_bundle.zip"
OUTPUT_ROOT = f"{DRIVE_FOLDER}/outputs"   # survives disconnects
RUN_EXTENSIONS = True
DEVICE = "cuda"
from google.colab import drive
drive.mount("/content/drive")
import os
os.makedirs(OUTPUT_ROOT, exist_ok=True)
assert os.path.exists(BUNDLE), f"Upload rmsprop_colab_bundle.zip to {DRIVE_FOLDER} first"
"""),
    code("""
!rm -rf /content/project && mkdir -p /content/project && unzip -q "{BUNDLE}" -d /content/project
%cd /content/project
!cat BUNDLE_INFO.txt
!nvidia-smi --query-gpu=name,memory.total --format=csv || echo "No GPU: Runtime > Change runtime type > GPU"
!pip -q install pyyaml
!python -m src.data --create-split
!python -m pytest -q -x tests/test_data.py tests/test_model.py tests/test_optimizers.py tests/test_metrics.py
"""),
    code("""
CORE = ["main_experiments", "optimizer_comparison", "learning_rate_sweep"]
EXTENSIONS = ["ext_x1_rq5_sweep", "ext_x2_small_batch", "ext_x3_tuned_lr", "ext_x4_schedules", "ext_x5_matched_updates"]
for stage in CORE + (EXTENSIONS if RUN_EXTENSIONS else []):
    !python -m src.experiment_runner --config configs/{stage}.yaml --output-root "{OUTPUT_ROOT}" --device {DEVICE}
!python -m src.experiment_runner --status --output-root "{OUTPUT_ROOT}"
"""),
    code("""
!python scripts/make_results_bundle.py --output-root "{OUTPUT_ROOT}"
"""),
]

for notebook, name in ((analysis, "project_analysis.ipynb"), (colab, "colab_train.ipynb")):
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.validate(notebook)
    path = ROOT / "notebooks" / name
    path.parent.mkdir(exist_ok=True)
    nbf.write(notebook, path)
    print(f"wrote {path.relative_to(ROOT)}")
