# Reproduction: ResNet-18 on CIFAR-10 and CIFAR-100

This folder holds the reproduction part of the project. It re-runs the paper's own experiment (Shi et al., 2021, Tables 2 and 3: ResNet-18 on CIFAR-10) and extends it to CIFAR-100.
The Fashion-MNIST study in the rest of the project is the second part of the additional analysis.

## What is here

| Path | Contents |
|---|---|
| `notebooks/colab_extra_runs.ipynb` | Colab notebook for the extra runs: seeds 1–2, CIFAR-100 seed 1, SGD with momentum 0 |
| `notes/registered_prediction.md` | Our CIFAR-100 prediction and its scoring rule, written before the CIFAR-100 runs |
| `notes/colab_package_README.md` | Instructions that came with the Colab package |
| `runs/main/` | One `.jsonl` file per run (one line per epoch): 49 RMSprop runs and 2 SGD runs with momentum 0.9 |
| `runs/sgd_momentum0/` | 2 SGD runs with momentum 0 |
| `logs/` | The console log of every run |
| `MANIFEST.json` | SHA-256 of every file here and of the training code in `src/cifar/`, and where each file came from |

The training code and the first notebook live in the main code tree:
- `src/cifar/train.py` (one run), `src/cifar/sweep.py` (a grid of runs, skips finished ones), `src/cifar/common.py` (run names, log reading): byte-identical to the code that trained every run here;
- `src/cifar/analysis/threshold.py` and `tables.py`: the registered scoring script and its tables; `src/cifar/toy/`: a toy example;
- `notebooks/cifar_colab_sweep.ipynb`: the Colab notebook for the first grid (seed 0, both datasets, SGD baselines).

The code is our own re-implementation of the paper's released setup. It does not copy the released code, which has no license.

On Colab the code sat in `My Drive/MLproj/src/`, so the notebooks call `src/train.py`; in this repository the same files are in `src/cifar/`.

**Rerunning the SGD baseline.** `train.py`'s default SGD momentum is 0.9; the released code uses 0. Pass it explicitly:
`python src/cifar/sweep.py --dataset cifar10 --opt sgd --bs 16 32 --epochs 10 --stop-dead 0 --out <folder> -- --momentum 0`.
The example in `sweep.py`'s docstring and the SGD cell of `notebooks/cifar_colab_sweep.ipynb` ran with the default, which produced the momentum-0.9 runs in `runs/main/`; both are left exactly as they ran.

## Training setup (same for every run)

- torchvision ResNet-18 trained from scratch, with the 1000-way output layer and the ImageNet stem, as in the released code.
- "RMSprop" is `torch.optim.Adam` with β1 = 0, as in the released code; ε = 1e-8, no weight decay.
- Learning rate 1e-3 in the first epoch, then 1e-3/√e in epoch e (counted from 0), as in the released code.
- BatchNorm stays in evaluation mode during training, as in the released code (`net.eval()` before training).
- Inputs scaled to [−1, 1], no augmentation, float32, no gradient clipping.
- 20 epochs (the paper: 100). SGD runs: 10 epochs, for the paper's Table 3.
- A run that stays within 1 point of chance accuracy for 6 epochs in a row is stopped ("dead"). This happened once: CIFAR-10, batch size 8, β2 = 0.8.
- Trained on Google Colab GPUs (CUDA), 2026-11-27 to 2026-11-29.

## The runs

| Dataset | Optimizer | Settings | Seeds |
|---|---|---|---|
| CIFAR-10 | RMSprop | β2 ∈ {0.8, 0.9, 0.95, 0.99} × batch size {8, 16, 32} | 0 |
| CIFAR-10 | RMSprop | settings next to each jump: bs 8 at 0.95/0.99, bs 16 at 0.9/0.95/0.99, bs 32 at 0.8/0.9/0.95 | 1, 2 |
| CIFAR-10 | SGD, momentum 0.9 | batch size {16, 32}, 10 epochs | 0 |
| CIFAR-10 | SGD, momentum 0 | batch size {16, 32}, 10 epochs | 0 |
| CIFAR-100 | RMSprop | β2 ∈ {0.8, 0.9, 0.95, 0.99, 0.999} × batch size {8, 16, 32} | 0 |
| CIFAR-100 | RMSprop | settings on both sides of the 90% cutoff: bs 8 at 0.99/0.999, bs 16 at 0.95/0.99, bs 32 at 0.9/0.95 | 1 |

That is 53 runs in total; all finished and none produced NaN.

## Things to know

- **SGD momentum.** The first SGD runs used `train.py`'s default momentum of 0.9. The released code uses momentum 0, so those runs do not match the paper. The momentum-0 runs were added later in their own folder. The run files do not store the momentum, so the folder name is the record: `runs/main/` = 0.9, `runs/sgd_momentum0/` = 0.
- **One interrupted start.** The first attempt of the SGD momentum-0 run at batch size 16 was stopped by hand during epoch 1, before any epoch was saved; the run then started again from the beginning (see its log).
- **Seeds.** Seed 0 covers every setting. Seeds 1–2 (CIFAR-10) and seed 1 (CIFAR-100) were added only next to the thresholds, where a single run is least reliable. Tables show the number of seeds behind each value.
- **Epochs.** 20 epochs instead of the paper's 100, so the comparison with Table 2 is approximate. Table 3 (epoch 10) can be compared directly.
- **Prediction timing.** The prediction note is dated 2026-11-27 in its text, before the CIFAR-100 runs. The Colab package had no git history, so this order cannot be checked independently.
- **Same code for every run.** The training code was not changed between the first grid and the extra runs; the notebooks only choose which runs to start.
- **Two scoring implementations agree.** `src/cifar/analysis/threshold.py` (the registered scoring script) brackets each threshold between grid points and interpolates β2*; `src/reproduction.py` uses the grid point. On these runs both give the same brackets and the verdict "fails".

## Analysis

```
.venv/bin/python -m src.reproduction
```

This reads `runs/` and writes `results/tables/table_repro_*`, `results/tables/repro_macros.tex`, `results/figures/fig21`–`fig23` and `results/summaries/reproduction_*`.
`tests/test_reproduction.py` checks the threshold rule, the scoring, the manifest and that every run finished.
