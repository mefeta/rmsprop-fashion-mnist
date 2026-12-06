# Investigating RMSprop Hyperparameter Convergence on Fashion-MNIST

This is an undergraduate machine-learning final project by Mustafa Efe Arslan and Taha Yağız Yılmaz for the course Machine Learning CS436/536 at Binghamton University (instructor: Adnan Siraj Rakin).

The project has two parts, based on Shi, Li, Hong & Sun, *RMSprop Converges with Proper Hyper-Parameter* (ICLR 2021):
1. **Reproduction:** we re-run the paper's own experiment (ResNet-18 on CIFAR-10, its Tables 2 and 3) in the setting of the authors' released code.
2. **Additional analysis:** we test our prediction that CIFAR-100 needs a larger β2, and we apply the paper's idea to a dataset it did not use, **Fashion-MNIST**, in a larger pre-registered study.

For the Fashion-MNIST study we train a small CNN and ask four questions:
- How does RMSprop's second-moment parameter **β2** affect training?
- Does that effect depend on **batch size**?
- Does it depend on the **learning rate**?
- How does RMSprop compare with **Adam**, **SGD**, and the "paper-code style" **Adam with β1 = 0** used in the authors' code?

Every number in the report comes from raw run records: `reproduction/runs/` (ResNet-18 / CIFAR) and `experiments/runs/` (Fashion-MNIST). The Fashion-MNIST protocol was pre-registered in `docs/methodology.md` before any main run.

## Team and contributions
| Member | GitHub | Contribution |
|---|---|---|
| Taha Yağız Yılmaz | [tahayilmaz22](https://github.com/tahayilmaz22) | Wrote the ResNet-18 / CIFAR-10 and CIFAR-100 reproduction code: training (`src/cifar/train.py`), sweep runner (`src/cifar/sweep.py`), shared settings (`src/cifar/common.py`) and the Colab notebook (`notebooks/cifar_colab_sweep.ipynb`), matching the released code's setting. Wrote the Reddi counter-example phase map and demo (`src/cifar/toy/`), the registered scoring scripts (`src/cifar/analysis/`), the CIFAR-100 prediction and its dated correction, the presentation, and the 4-page IEEE report. |
| Mustafa Efe Arslan | [mefeta](https://github.com/mefeta) | Set up the repository, tooling and tests. Designed and ran the Fashion-MNIST study (data split, CNN, optimizers, manual RMSprop, training loop, runner, pre-registered methodology, 111 runs, analysis, figures and the one-time test evaluation). Ran the CIFAR experiments on Google Colab. Wrote the extended report, the Streamlit demo and the verification report. |

**Note on the commit history.** Taha's CIFAR training code (`train.py`, `sweep.py`, `common.py`) first entered the repository in Efe's commit `16af4cc` (under `reproduction/code/`), because Efe ran it on Colab. Taha's own commit `0a363c8` adds the same code with the notebook and analysis scripts; Efe merged it in `e835812` ("Merge Taha's CIFAR reproduction code") and made it the reproduction code location in `efd3173`.

## Original code and important changes
- **Original code:** https://github.com/soundsinteresting/RMSprop (commit `d4eef8f`), forked as the base of this project at https://github.com/tahayilmaz22/RMSprop. It has no license, so it is not copied here; our code is a re-implementation of its setting.
- **Released-code setting, not the paper's text.** The reproduction follows what the released code does: Adam with β1 = 0 (RMSprop with bias correction), BatchNorm kept in evaluation mode, the 1000-way torchvision ResNet-18 head, lr 10⁻³/√epoch updated once per epoch, no augmentation.
- **SGD without momentum.** Our first SGD runs used momentum 0.9; the released code uses none, so SGD was re-run with momentum 0. Both sets are kept, and only momentum 0 is compared with the paper.
- **20 epochs instead of 100** (Colab time), so thresholds are compared with the paper's Table 2 only approximately.
- **CIFAR-100 prediction:** scored as not supported; a dated correction (`reproduction/notes/registered_prediction_correction.md`) explains why its stated mechanism was a heuristic. The original prediction file is unchanged.
- **Statistics:** tables report the sample SD (n − 1) over seeds.
- **Reports:** the submitted 4-page IEEE report is `report/ieee/report.pdf`; the extended 10-page report with every analysis is `report/report.pdf`.

## Part 1: Reproduction (ResNet-18, CIFAR-10)
53 runs on Google Colab GPUs, 20 epochs (the paper: 100), with the released code's setting: Adam with β1 = 0, lr 1e-3/√epoch, BatchNorm in evaluation mode. Details and provenance: `reproduction/README.md`; analysis: `docs/results_analysis.md` §13.

**The paper's Table 3 (accuracy after 10 epochs) is reproduced** (`table_repro_table3`, train / test %):

| CIFAR-10 | ours | paper |
|---|---|---|
| RMSprop β2 = 0.99, batch size 16 (3 seeds) | 95.86 ± 0.25 / 69.95 ± 0.36 | 95.41 / 70.02 |
| RMSprop β2 = 0.99, batch size 32 (1 seed) | 97.71 / 70.09 | 97.92 / 70.44 |
| SGD, momentum 0, batch size 16 | 63.87 / 61.24 | 65.89 / 62.62 |
| SGD, momentum 0, batch size 32 | 55.13 / 54.11 | 57.87 / 56.18 |

- **The accuracy jumps appear.** Batch size 8 with β2 = 0.8 collapses to chance (10%), as in the paper. By the 90%-of-best rule, the β2 threshold is 0.99 (batch size 8), 0.99 (16) and 0.95 (32), with all seeds agreeing; the paper's Table 2 gives 0.99, 0.95 and 0.9 after 100 epochs. Smaller batches need a β2 closer to 1 in both.
- **SGD needs momentum 0 to match.** With momentum 0.9 it reaches 91.47% train accuracy at epoch 10, far above the paper's 65.89%; the released code uses plain SGD.

## Part 2a: CIFAR-100 prediction
Before the CIFAR-100 runs we predicted that CIFAR-100 needs a larger β2 than CIFAR-10 at the same batch size (`reproduction/notes/registered_prediction.md`). With seed 0 only, it looked partly true; a second seed moved two settings across the cutoff, and with seed means the CIFAR-100 thresholds equal CIFAR-10's at every batch size. **The prediction is not supported** (`table_repro_thresholds`).

## Part 2b: Fashion-MNIST study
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
macOS with Python 3.13 (Apple Silicon recommended). All commands run from the repository root.

```bash
git clone https://github.com/mefeta/rmsprop-fashion-mnist.git
cd rmsprop-fashion-mnist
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
| Reproduction tables and figures (ResNet-18 / CIFAR) | `.venv/bin/python -m src.reproduction` (also run by `generate_results.sh`) | seconds |
| Report (PDF) | `bash scripts/build_docs.sh` | about 1 min |

Notes:
- **Resuming.** The runner skips finished runs and resumes unfinished ones, so any experiment command can be repeated safely.
- **Determinism.** Runs are deterministic on a given device. MPS and CPU results agree within about 1e-3 in loss, not bit for bit.
- **Optional Colab path.** It is described in `docs/colab_guide.md`. The reported Fashion-MNIST results were produced locally on MPS.
- **ResNet-18 / CIFAR runs.** They need a GPU; the training code is in `src/cifar/`, and the Colab notebooks are `notebooks/cifar_colab_sweep.ipynb` and `reproduction/notebooks/colab_extra_runs.ipynb`. The registered scoring script `src/cifar/analysis/threshold.py --results <folder>` writes its output into the folder it reads, so run it on a copy of `reproduction/runs/main`.

## Repository layout
| Path | Contents |
|---|---|
| `src/` | Code: data split and loading, the CNN, optimizers, the educational `manual_rmsprop.py`, training loop, runner, metrics, analysis, plotting, test evaluation, CLI demo |
| `tests/` | pytest: data, model, optimizer equivalence, training and resume, runner, metrics, analysis, evaluation, dashboard |
| `configs/` | One YAML per experiment stage (C, D, E and the extensions X1–X5), plus smoke and pilot |
| `splits/` | Committed train/validation split with its SHA-256 and normalization statistics |
| `reproduction/` | ResNet-18 / CIFAR reproduction: training code, Colab notebooks, the registered prediction, raw run records and logs |
| `experiments/runs/` | Raw records of every Fashion-MNIST run: config, environment, per-epoch metrics, per-step logs, summary, log |
| `experiments/selections.json` | Automatic, pre-declared selections (best α, tuned learning rates) |
| `results/` | Generated tables (CSV, Markdown, LaTeX, `macros.tex`), figures (PNG, PDF, sidecar CSV), summaries |
| `models/` | The final selected model, used by the demo |
| `docs/` | Pre-registered methodology, results analysis, verification report, Colab guide |
| `report/` | LaTeX reports: `ieee/` is the submitted 4-page IEEE version, `report.tex` the extended version |
| `demo/app.py` | Streamlit dashboard |
| `notebooks/` | Results walkthrough (also the demo fallback) and the optional Colab notebook |

## Demo
- **Dashboard:** `.venv/bin/streamlit run demo/app.py`, then open http://localhost:8501. It has seven sections: overview, RMSprop and β2, experiment explorer, results comparison, prediction demo, conclusions, and the ResNet-18 / CIFAR reproduction.
- **Command-line fallback:** `.venv/bin/python -m src.demo_cli --index 0` (or `--random --save results/figures/demo_prediction.png`).
- **Notebook fallback:** `notebooks/project_analysis.ipynb`.
- **Offline use:** all three work without internet once the dataset and packages are installed.

## Data, code and licenses
- **Fashion-MNIST** (Xiao, Rasul & Vollgraf, 2017) is downloaded with `torchvision`. It is MIT-licensed and is not redistributed in this repository.
- **CIFAR-10 and CIFAR-100** (Krizhevsky, 2009) are downloaded with `torchvision` during training and are not redistributed.
- **The original code** (https://github.com/soundsinteresting/RMSprop) has **no license**. It is forked at https://github.com/tahayilmaz22/RMSprop (commit `d4eef8f`) and only read and cited here. Every line of code in this repository was written independently from the paper's equations and the PyTorch documentation.
- **The paper's PDFs** are kept locally in `references/` (git-ignored).

## Citation
Shi, N., Li, D., Hong, M., & Sun, R. (2021). RMSprop converges with proper hyper-parameter. *International Conference on Learning Representations (ICLR)*. https://openreview.net/forum?id=3UDSdyIcBDA
