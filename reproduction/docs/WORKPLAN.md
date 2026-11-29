# Term project work plan — RMSprop / beta2 threshold

> **Deadline moved to Dec 1.** Schedule, epochs and seeds below are superseded by [TEAM_PLAN.md](TEAM_PLAN.md). Protocol (§3) and gotchas (§4) still apply.

**Paper:** *RMSprop Converges with Proper Hyperparameter* — Naichen Shi, Dawei Li, Mingyi Hong, Ruoyu Sun (ICLR 2021). NSF PAR record: https://par.nsf.gov/biblio/10273075
**Dates:** ~9 working days (report due under 10 days).
**Hardware:** M5 MacBook (24 GB, no torch installed yet) + free Colab T4.
**New dataset:** CIFAR-100 (paper only uses MNIST + CIFAR-10, so this is genuinely new).

---

## 1. What the paper actually claims

It is not an "apply model X to dataset Y" paper. It is an optimization-theory paper about one hyperparameter, `beta2`, in RMSprop (= Adam with `beta1 = 0`). Setup: shuffled Adam, step size `alpha_t = 1/sqrt(t)`, `gamma` a fixed constant, `eps` tiny.

| Result | Statement | What it means for us |
|---|---|---|
| Thm 4.1 | Full-batch RMSprop, any `beta2 in (0,1)`, only L-smooth + lower-bounded: `min_{t<=T} ||grad f_t||_inf = O(log T / sqrt(T))` | Convergence even for small `beta2` if gradients are exact |
| Thm 4.2 | Full-batch Adam needs `beta1 < sqrt(beta2) < 1` | Not our focus |
| Thm 4.3 | Shuffled RMSprop, `beta2` large enough (worst case `1 - beta2 = O(n^-3.5)`): iterates enter a ball of radius `~ sqrt(D1 d / D0)` | Big `beta2` kills divergence; ball shrinks to 0 as noise vanishes |
| Cor 4.1 | Same, plus strong growth condition (SGC, `D0 = 0`): `min ||grad f||_inf = O(log T / sqrt(T))` | Realizable problems converge to critical points |
| Remark 2 | Required `beta2` grows with `n` = number of mini-batches | **Testable bet:** smaller batch size -> threshold closer to 1 |

Crucially, none of this uses a bounded-gradient assumption. That is the technical contribution: without it, you can talk about real divergence, so small-`beta2` vs large-`beta2` becomes a genuine phase transition instead of a rates question.

The practical claim we can test: **there is a threshold `beta2*`, and `beta2* -> 1` as the number of mini-batches grows.**

## 2. What "reproduce" means here

Official code exists: https://github.com/soundsinteresting/RMSprop — one PyTorch file for CIFAR (`cifar_resnet.py`, `cifar_resnet_SGD.py`), one for JS-GAN, and MATLAB scripts for the toys. It is small and barely documented, so we reimplement cleanly and use it only as a cross-check.

Targets, in priority order:

| Tier | Target | Paper location | Cost |
|---|---|---|---|
| 1 | Phase map Fig 1 (Reddi counter-example) | §1, `reddiexample.m` | ~0 (CPU, vectorised) |
| 1 | Table 2 reproduction (CIFAR-10) | §5 | ~7 GPU-h |
| 1 | Table 3 reproduction (epoch-10 Adam vs SGD) | §5 | free, from Table 2 logs |
| 1 | `beta2*` per (dataset, batch) | new | 0 |
| 2 | Empirical check of Thm 4.1 rate | new | ~0.5 GPU-h |
| 3 | Fig 2 loss-surface projection (MNIST) | §5 | ~1 h dev, 0 GPU-h |
| skip | Table 4 JS-GAN, Appendix A.2/A.3 toys | Appendix | too much setup for the grade |

## 3. Protocol (must match, or nothing compares)

| Item | Value | Source |
|---|---|---|
| Model | `torchvision.models.resnet18(weights=None)` — **ImageNet stem**, 7x7 s2 + maxpool, fed 32x32 | their code |
| Optimiser | `Adam(lr=1e-3, betas=(0.0, beta2), eps=1e-8, weight_decay=0)` | their code |
| LR schedule | `lr = lr0 / sqrt(1 + epoch)`, applied per epoch | their code (paper says per-iteration `1/sqrt(t)`) |
| Data | `ToTensor()` + `Normalize(0.5, 0.5)` only. No augmentation, no dropout, no weight decay | §5 "no explicit regularization" |
| Batch sizes | 8, 16, 32 | Table 2 |
| `beta2` grid | 0.8, 0.9, 0.95, 0.99 (+ 0.999 on CIFAR-100) | Table 2 |
| Epochs | 60 for the grid, 100 for one anchor cell | deviation from 100, see §7 |
| Seeds | 2 for all cells, 3 for the bracketing cells | deviation from 3 |
| Metrics per epoch | train loss, train acc, test acc, grad norm, `isnan` flag | new |

The SGD baseline for Table 3: `SGD(lr=1e-3, momentum=0.9)`, same schedule, 20 epochs is plenty since we only read epoch 10.

## 4. Gotchas (read these before writing code)

1. **AMP will fake your divergences.** `GradScaler` skips `optimizer.step()` when it sees inf/NaN grads, so a run that should explode keeps limping along. Keep reported runs in fp32. If you want AMP for speed, prove on two cells that it doesn't change the verdict.
2. **Their LR schedule is per-epoch** (`lr0/sqrt(1+epoch)`), the paper text says per-iteration (`1/sqrt(t)`). Pick the code convention, say so in the report.
3. **ImageNet ResNet-18, not a CIFAR ResNet.** Swap in a CIFAR-style stem and every number moves. Keep torchvision's.
4. **Table 2 header says "Adam" but `beta1 = 0`** — it is RMSprop. Name it RMSprop in your report.
5. **Divergence shows up as NaN or a dead net at chance accuracy** (10% on CIFAR-10, 1% on CIFAR-100). Classify runs explicitly: `diverged` if NaN or acc <= chance. Do not clip gradients — clipping hides the thing you're studying.
6. **Batch size 8 does 4x the optimiser steps of batch 32** at equal epochs, so batch size and step count are confounded. The theory says the threshold depends on `n` (batches), so this is "expected", but discuss it as a confound honestly.
7. **Variance is brutal near the threshold** (paper reports `44.53 +/- 32.09` for bs=8, `beta2=0.95`). Plot per-seed points, not just mean±std.
8. **`torch.hub.load('pytorch/vision:v0.6.0', ...)`** in their code needs network and is a 2020 pin. Use torchvision's `resnet18(weights=None)`.
9. Their accuracy helper never calls `.eval()`, so train accuracy is measured with batch-norm batch stats. Measure in `eval()` and note the small difference.

## 5. Experiment matrix

Two stages, because 36 full runs do not fit in 9 days.

**Stage A — screening (cheap, finds the brackets).** 20 epochs, 1 seed, all 12 cells per dataset. T4, fp32, rough: bs 32 ~3 min, bs 16 ~7 min, bs 8 ~20 min. Total ~2 h per dataset.

**Stage B — confirm (only the interesting cells).** Full epochs, 2-3 seeds, only the cells around each transition, plus one 100-epoch anchor for Table 2 comparability.

| Sweep | Runs | Epochs | Est. GPU-h |
|---|---|---|---|
| A1 CIFAR-10 screening (12 cells) | 12 | 20 | 2.0 |
| B1 CIFAR-10 confirm (6 bracket cells x 2 seeds + anchor) | 13 | 60-100 | 5.0 |
| A2 CIFAR-100 screening (12 cells + `beta2=0.999`) | 15 | 20 | 2.5 |
| B2 CIFAR-100 confirm (6 bracket cells x 2 seeds) | 12 | 60 | 5.5 |
| C1 SGD baselines (bs 16, 32) | 2 | 20 | 0.3 |
| C2 Thm 4.1 rate check | 1 | - | 0.2 |
| **Total** | ~55 | | **~15.5 h** |

That is ~5 Colab sessions of 3 h. Plan for it: log to JSONL on Drive every epoch, checkpoint every 5, make the sweep script skip finished `(dataset, opt, batch, beta2, seed)` combos so a disconnect costs minutes, not runs.

## 6. The new-dataset half: a prediction, not just a rerun

Register this before running (put it in the report draft on day 7, dated):

> **Prediction.** At the same batch size, CIFAR-100 needs a larger `beta2` than CIFAR-10. Cells that pass on CIFAR-10 (e.g. bs=32, `beta2=0.9`) will fail on CIFAR-100 and need 0.95/0.99. The batch-size trend survives: threshold moves toward 1 as batch size shrinks.

Reasoning: CIFAR-100 is a 100-way problem, so a same-sized minibatch gives a noisier estimate relative to the mean gradient — larger `D0/D1` in the paper's notation — and the sufficient condition on `1 - beta2` tightens.

Two outcomes, both writable:
- Prediction holds -> the threshold tracks gradient noise, not just `n`. Supports the theory's mechanism, and the paper never tests this.
- Prediction fails (same thresholds as CIFAR-10) -> the effect is `n`-driven only; report that as a genuine negative result with the same rigor.

Quantify instead of eyeballing: fit `acc(beta2) = L / (1 + exp(-k (beta2 - beta2*)))` per (dataset, batch), bootstrap `beta2*` over seeds. Then plot `log(1 - beta2*)` vs `log(n)`. The theory's worst case is slope 3.5; expect a much smaller empirical slope, which is a nice concrete statement about how loose the bound is.

## 7. Deviations to declare in the report

- 60 epochs instead of 100 on the grid (one 100-epoch anchor cell to show it doesn't change the verdict).
- 2 seeds on non-bracket cells instead of 3.
- Machine is a T4, not whatever they used; per-seed numbers will drift by ~0.5-1 point. Compare trends and transition locations, never exact digits.
- fp32 only, no AMP, no gradient clipping.
- `beta2 = 0.999` added to the CIFAR-100 grid to catch a higher threshold.

## 8. Day by day

| Day | Work | Deliverable |
|---|---|---|
| 1 | venv + torch, repo skeleton, port `reddiexample.m` to vectorised numpy, render Fig 1 | `figures/fig1_phase_map.png`, repo pushed |
| 2 | Colab notebook + Stage A on CIFAR-10, heatmap | bracketing cells chosen, per-epoch logs |
| 3-4 | Stage B CIFAR-10 (+SGD baselines), freeze Table 2 | `results/table2.csv`, heatmap |
| 5-6 | CIFAR-100 Stage A + B, same protocol | `results/cifar100.csv` |
| 7 | Thm 4.1 rate check, `beta2*` fits, scaling plot, figures final | all 5 figures |
| 8 | Draft report sections 1-4 | draft |
| 9 | Finish report, slides, reproducibility appendix | PDF + slides |
| 10 | Buffer, proofread, submit | - |

## 9. Acceptance criteria

- Fig 1: divergent/convergent regions land where the paper's do; overlay Reddi et al.'s sufficient divergence condition from §1 as a dashed curve.
- Table 2: for each batch size there is a jump of >= 40 points in train accuracy across the grid, and the ordering holds: bs 8 needs 0.99, bs 16 needs 0.95, bs 32 needs 0.9.
- Table 3: at epoch 10, Adam(0.99) beats SGD by >= 20 points train accuracy on both batch sizes (paper: 95.41 vs 65.89 and 97.92 vs 57.87).
- CIFAR-100: a threshold exists on every batch size, and the CIFAR-10 vs CIFAR-100 comparison is answered with numbers, not narrative.

Paper targets to beat, train acc / test acc:

| batch | beta2=0.8 | 0.9 | 0.95 | 0.99 | SGD |
|---|---|---|---|---|---|
| 8 | 10.00 / 10.00 | 10.00 / 10.00 | 44.53 / 42.02 | 99.74 / 70.23 | 100.00 / 70.37 |
| 16 | 28.70 / 27.64 | 67.27 / 62.71 | 96.38 / 70.11 | 99.75 / 70.43 | 99.98 / 69.45 |
| 32 | 66.93 / 62.99 | 96.72 / 70.05 | 99.17 / 71.92 | 99.80 / 71.34 | 81.50 / 68.92 |

## 10. Report outline (~8 pages)

1. **The claim.** Three theorems in plain words, plus why dropping bounded gradients matters.
2. **What we reproduce and how.** Protocol table, deviations from §7, code link.
3. **CIFAR-10.** Fig 1, Table 2 side-by-side with the paper, Table 3, divergence classification.
4. **Turning the table into a number.** `beta2*` fits, CI, scaling with `n`, how loose the theory's 3.5 exponent is.
5. **New dataset.** The registered prediction, CIFAR-100 results, verdict.
6. **Discussion.** Noise vs step-count confound, what would change the conclusion, limitations.
7. **Reproducibility.** Hardware, wall-clock, seeds, exact commands.

## 11. Day-1 commands

```bash
cd ~/okul/MLproj
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision numpy pandas matplotlib scikit-learn tqdm
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
mkdir -p src/{toy,data,optim}, results figures notebooks
```

Local MPS is for smoke tests only (a couple of epochs to check the pipeline). All reported runs on Colab.
