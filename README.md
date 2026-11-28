# Investigating RMSprop Hyperparameter Convergence on Fashion-MNIST

This is an undergraduate machine-learning final project by Mustafa Efe Arslan and Taha Yagız Yılmaz for the course Machine Learning CS436/536 (instructor: Adnan Siraj Rakin).

We apply the experimental idea of Shi, Li, Hong & Sun, *RMSprop Converges with Proper Hyper-Parameter* (ICLR 2021), to a dataset the paper did not use: **Fashion-MNIST**. We train a small CNN and ask four questions:
- How does RMSprop's second-moment parameter **β2** affect training?
- Does that effect depend on **batch size**?
- Does it depend on the **learning rate**?
- How does RMSprop compare with **Adam**, **SGD**, and the "paper-code style" **Adam with β1 = 0** used in the authors' code?

Every number in the report comes from raw run records in `experiments/runs/`. The protocol was pre-registered in `docs/methodology.md` before any main run.

## Results
There were 111 runs, all on an Apple M2 Pro GPU (MPS). Every run finished and **none diverged**. The full analysis is in `docs/results_analysis.md`; the numbers below come from `results/tables/`. Each value is the mean ± SD over 3 seeds.

**The effect of β2 depends on batch size.** This is the main finding. Best validation accuracy with RMSprop, lr 1e-3, 10 epochs (`table_rmsprop_beta2_batch`):

| batch size | β2 = 0.8 | 0.9 | 0.95 | 0.99 | 0.999 |
|---|---|---|---|---|---|
| 8 | 88.38 ± 0.35 | 89.37 ± 0.51 | 90.49 ± 0.26 | 91.35 ± 0.03 | 91.08 ± 0.33 |
| 32 | 91.11 ± 0.24 | 91.56 ± 0.22 | 91.85 ± 0.25 | 91.86 ± 0.34 | 91.63 ± 0.04 |
| 128 | 91.55 ± 0.45 | 91.45 ± 0.20 | 91.63 ± 0.27 | 91.66 ± 0.20 | 90.93 ± 0.29 |

- **Batch size 8:** with β2 ≤ 0.95 the training loss is lowest at epoch 2–5 and then rises, and the full-batch gradient norm grows. With β2 ≥ 0.99 the training loss keeps falling and the gradient norm stays near its starting value (about 0.3–0.6). So the late-training trend changes between 0.95 and 0.99.
- **Batch size 32:** β2 = 0.8 levels off (in 2 of 3 seeds); from 0.9 up the loss keeps falling.
- **Batch size 128:** there is no change within this grid.
- **Comparison with the paper:** the β2 interval where our loss trend changes coincides with the interval of the paper's CIFAR-10 accuracy jump. But our accuracy changes gradually: we saw **no phase transition** in the paper's sense and no collapse within 10 epochs (the paper trained 100).
- **β2 = 0.999** is slightly worse than 0.99 at every batch size.
- **Stability:** no run diverged. 7 of 111 runs were flagged unstable by the pre-registered spike rule; 4 of them are 40-epoch runs whose spikes happen at very small losses.

**Optimizers** (batch size 128):
- With the same learning rate of 1e-3, RMSprop, Adam and Adam with β1 = 0 reach 91.5–91.7%, and SGD reaches 76.3%.
- With the same tuning budget, SGD (lr 0.1) reaches 90.9%.
- RMSprop and Adam with β1 = 0 reach nearly the same accuracy. RMSprop's final training loss is consistently a little higher, and the gap grows with β2.

**Test set** (used once, after the selection was committed):
- The selected configuration (RMSprop, β2 = 0.99, batch size 32, chosen on validation data) reaches **91.26 ± 0.17%** (`table_test_results`).
- Shirt is the hardest class.

These are empirical, finite-training results. They do not prove or disprove the paper's convergence theorems.

## Quick start
macOS with Python 3.13 (Apple Silicon recommended). All commands run from the project folder; quote the path because it contains spaces.

```bash
cd ~/Desktop/"ML Final Project"
bash scripts/setup.sh                      # create .venv and install the pinned requirements
.venv/bin/python -m src.data --create-split   # download Fashion-MNIST, verify the committed split
.venv/bin/python -m pytest -q              # run the unit tests
.venv/bin/streamlit run demo/app.py        # demo dashboard, then open http://localhost:8501
```

## Reproduce everything
| Step | Command | Time on an M2 Pro |
|---|---|---|
| Unit tests | `.venv/bin/python -m pytest -q` | under 1 min |
| Smoke test (CPU and MPS) | `bash scripts/run_smoke_test.sh` | about 1 min |
| Device benchmark | `bash scripts/run_benchmark.sh` | about 5 min |
| All experiments (core and extensions) | `DEVICE=mps bash scripts/run_experiments.sh all` | about 1 hour |
| Progress of every stage | `.venv/bin/python -m src.experiment_runner --status` | seconds |
| Tables, figures, key numbers | `bash scripts/generate_results.sh` | under 1 min |
| Final-model selection (validation only) | `.venv/bin/python -m src.analysis select`, then commit `results/summaries/model_selection.json` | seconds |
| Test-set evaluation (after the selection commit) | `.venv/bin/python -m src.evaluate` | seconds |
| Report and slides (PDF) | `bash scripts/build_docs.sh` | about 1 min |

Notes:
- **Resuming.** The runner skips finished runs and resumes unfinished ones, so any experiment command can be repeated safely.
- **Determinism.** Runs are deterministic on a given device. MPS and CPU results agree within about 1e-3 in loss, not bit for bit.
- **Optional Colab path.** It is described in `docs/colab_guide.md`. The reported results were produced locally on MPS.

## Repository layout
| Path | Contents |
|---|---|
| `src/` | Code: data split and loading, the CNN, optimizers, the educational `manual_rmsprop.py`, training loop, runner, metrics, analysis, plotting, test evaluation, CLI demo |
| `tests/` | pytest: data, model, optimizer equivalence, training and resume, runner, metrics, analysis, evaluation, dashboard |
| `configs/` | One YAML per experiment stage (C, D, E and the extensions X1–X5), plus smoke and pilot |
| `splits/` | Committed train/validation split with its SHA-256 and normalization statistics |
| `experiments/runs/` | Raw records of every run: config, environment, per-epoch metrics, per-step logs, summary, log |
| `experiments/selections.json` | Automatic, pre-declared selections (best α, tuned learning rates) |
| `results/` | Generated tables (CSV, Markdown, LaTeX, `macros.tex`), figures (PNG, PDF, sidecar CSV), summaries |
| `models/` | The final selected model, used by the demo |
| `docs/` | Requirements (`requirements_spec.md`), paper and code analysis, methodology, results analysis, study guide, verification report, Colab guide |
| `report/`, `presentation/` | LaTeX report, Beamer slides, speaker notes, demo script |
| `demo/app.py` | Streamlit dashboard |
| `notebooks/` | Results walkthrough (also the demo fallback) and the optional Colab notebook |

Project management files: `PROJECT_PLAN.md`, `PROGRESS.md`, `DECISIONS.md`.

## Demo
- **Dashboard:** `.venv/bin/streamlit run demo/app.py`, then open http://localhost:8501. It has six sections: overview, RMSprop and β2, experiment explorer, results comparison, prediction demo, conclusions.
- **Command-line fallback:** `.venv/bin/python -m src.demo_cli --index 0` (or `--random --save results/figures/demo_prediction.png`).
- **Notebook fallback:** `notebooks/project_analysis.ipynb`.
- **Offline use:** all three work without internet once the dataset and packages are installed.

## Data, code and licenses
- **Fashion-MNIST** (Xiao, Rasul & Vollgraf, 2017) is downloaded with `torchvision`. It is MIT-licensed and is not redistributed in this repository.
- **The original code** (https://github.com/soundsinteresting/RMSprop) has **no license**. It was only read and cited, at commit `d4eef8f`. Every line of code here was written independently from the paper's equations and the PyTorch documentation.
- **The paper's PDFs** are kept locally in `references/` (git-ignored).

## Citation
Shi, N., Li, D., Hong, M., & Sun, R. (2021). RMSprop converges with proper hyper-parameter. *International Conference on Learning Representations (ICLR)*. https://openreview.net/forum?id=3UDSdyIcBDA
