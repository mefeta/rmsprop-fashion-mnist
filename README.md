# Investigating RMSprop Hyperparameter Convergence on Fashion-MNIST

This is an undergraduate machine-learning final project by two students: [Student A] and [Student B].

We apply the experimental idea of Shi, Li, Hong & Sun, *RMSprop Converges with Proper Hyper-Parameter* (ICLR 2021), to a dataset the paper did not use: **Fashion-MNIST**. We train a small CNN and ask four questions:
- How does RMSprop's second-moment parameter **β2** affect training?
- Does that effect depend on **batch size**?
- Does it depend on the **learning rate**?
- How does RMSprop compare with **Adam**, **SGD**, and the "paper-code style" **Adam with β1 = 0** used in the authors' code?

Every number in the report comes from raw run records in `experiments/runs/`. The protocol was pre-registered in `docs/methodology.md` before any main run.

## Results
<!-- RESULTS-SUMMARY: filled in from results/tables after all experiments finished. -->
The results summary will be added once every experiment has finished and the analysis has been checked.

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
