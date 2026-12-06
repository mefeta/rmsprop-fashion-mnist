# Experimental methodology (pre-registered)

This protocol was written and committed to git **before any main experiment was run**. The commit history shows the date.

> **Scope.** This protocol covers the Fashion-MNIST study. The ResNet-18 / CIFAR reproduction was added later (2026-11-29) and is not part of this pre-registration; its setup, prediction and threshold rule are in `reproduction/README.md` and `reproduction/notes/registered_prediction.md`.

- **What it fixes:** the research questions, the design, the measurements, the stability indicators and their thresholds, the selection rules and the reporting rules.
- **Changes after that commit** are allowed only with a dated entry in the change log at the end of this file.
- **Paper:** Shi, Li, Hong & Sun, *RMSprop Converges with Proper Hyper-Parameter*, ICLR 2021.

## 1. Goal
We apply the experimental idea of Shi, Li, Hong & Sun (ICLR 2021), "RMSprop Converges with Proper Hyper-Parameter", to a dataset the paper did not use: Fashion-MNIST.

The idea is to study how RMSprop's second-moment parameter β2 affects training, and how that interacts with batch size and learning rate.

This is an empirical study over a finite number of updates. It can describe training behaviour, but it cannot prove or disprove convergence theorems.

## 2. Research questions and hypotheses
| | Question |
|---|---|
| RQ1 | How does β2 influence RMSprop's training behaviour and accuracy on Fashion-MNIST? |
| RQ2 | Does the effect of β2 change with batch size? |
| RQ3 | How sensitive are the results to the learning rate, and does the learning rate interact with β2? |
| RQ4 | How does RMSprop compare with Adam and SGD under controlled settings? |
| RQ5 | Does paper-style Adam (β1 = 0) behave like standard RMSprop? |

The hypotheses are treated as open questions, not as expected conclusions:
- **H1.** Larger β2 may give more stable optimization in some configurations.
- **H2.** The preferred β2 range may depend on batch size.
- **H3.** The learning rate may interact with β2.
- **H4.** Paper-style Adam (β1 = 0) and torch RMSprop may behave differently despite their similarity.
  - Mechanism, verified by unit tests: torch RMSprop has no bias correction. So its first updates are about lr/√(1−β2) per weight (10× lr at β2 = 0.99, about 31.6× lr at β2 = 0.999).
  - Adam with β1 = 0 starts at about lr.
  - The difference fades over roughly 1/(1−β2) updates.

## 3. Data
**Dataset:** `torchvision.datasets.FashionMNIST`. It has 70,000 grayscale images of 28 × 28 pixels in 10 classes:
- T-shirt/top
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle boot

**Split**:
- The official 60,000-image training set is split into 50,000 training images (5,000 per class) and 10,000 validation images (1,000 per class).
- The split is stratified, with numpy `default_rng(0)`.
- Split id: `fmnist-50k10k-seed0-0ed7f23a`. The SHA-256 of the indices is stored in `splits/fashion_mnist_split_seed0.json` and checked every time data is loaded.
- Tests confirm that training and validation do not overlap, and that the two together cover all 60,000 images.

**Probe subset:**
- A fixed, stratified subset of 10,000 training images (1,000 per class).
- Used only to measure full-batch training loss, accuracy and gradient norm in the same way for every run.
- It is part of the training data, and it is never used for selection.

**Test set:**
- The official 10,000-image test set (1,000 per class).
- It is loaded only by `src/evaluate.py`, after the model selection has been committed (§9), and by the demo.

**Preprocessing:**
- Pixels are scaled to [0, 1], then standardized with the mean 0.286443 and standard deviation 0.353373 of the 50,000 training images only.
- No augmentation is used.

**Batching:**
- A new random order every epoch, using every image once. The last batch may be smaller (`drop_last = False`).
- The order comes from a dedicated generator seeded with (seed + 1).

## 4. Model
A small CNN (`src/model.py`):
- conv 3×3 with 16 channels, ReLU, max-pool;
- conv 3×3 with 32 channels, ReLU, max-pool;
- fully connected layer 1568 → 64, ReLU;
- fully connected layer 64 → 10, giving raw logits.

| Property | Value |
|---|---|
| Parameters | 105,866 |
| Loss | cross-entropy, with no softmax before it |
| Not used | dropout, batch normalization, weight decay, augmentation, gradient clipping |
| Initialization | PyTorch default, built on CPU after `torch.manual_seed(seed)` |

Every optimizer sees the same initial weights for the same seed. A hash of the initial weights is recorded in every run.

## 5. Optimizers and schedules
| Name | Implementation |
|---|---|
| `rmsprop` | `torch.optim.RMSprop(lr, alpha=β2, eps=1e-8, momentum=0, centered=False, weight_decay=0)` |
| `adam_b1zero` | `torch.optim.Adam(lr, betas=(0, β2), eps=1e-8, weight_decay=0)`. This is the paper-code style: RMSprop with zero-initialized v plus bias correction, i.e. the paper's Algorithm 2 (supp. printed p. 15 = PDF p. 5). It is not Algorithm 1, which uses a special initialization. Equivalently, it is torch RMSprop whose learning rate and ε are multiplied by √(1−β2^t). |
| `adam` | `torch.optim.Adam(lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)` |
| `sgd` | `torch.optim.SGD(lr, momentum=0, weight_decay=0)` |
| `manual_rmsprop` | Educational re-implementation. Tests verify it equals `rmsprop` (and, with bias correction, equals `adam_b1zero`). It is not used in the experiments. |

Learning-rate schedules (`src/optimizers.py`):
- **constant** (default).
- **upstream_epoch_invsqrt:** the schedule the original code actually uses (verified at commit d4eef8f). Epoch e, counting from 0, uses lr/√max(1, e).
- **iter_invsqrt:** a per-update reading of η_t = η1/√t with η1 = 1e-3, where t counts updates.
  - The paper uses this form only for the full-batch Theorems 4.1 and 4.2.
  - Its mini-batch Algorithms 1 and 2 use η_{k·n}, which is constant within epoch k. That is the per-epoch 1/√k shape of the upstream schedule, apart from a constant factor and a one-epoch shift.

## 6. Training protocol
| Setting | Value |
|---|---|
| Epochs | 10 (40 in extension X5) |
| Seeds | 42, 123 and 2026 |
| Precision | float32 only; TF32 off; deterministic algorithms on |
| Device | All main and extension runs use the same device: the local Apple M2 Pro GPU (MPS) with PyTorch 2.15.0. |
| Concurrency | One training process at a time |

**Matched comparisons:** within a batch size, the same seed means identical initial weights and an identical sequence of mini-batches for every optimizer and every β2.

**Reproducibility checks done before the main runs:**
- **CPU:** bitwise identical results run to run, and an exact match after resuming. Both are unit-tested.
- **MPS:** bitwise identical run to run on this machine (checked with one full-data epoch).
- **CPU vs MPS:** after one epoch from the same start, the probe losses differ by 0.8–1.8 × 10⁻³ (local benchmark). Results from different devices are therefore never mixed inside one comparison. A rerun on other hardware is expected to agree within a tolerance, not bitwise.

## 7. Experiment stages
Identical configurations are trained once and shared between stages, because the run identity is the hash of the configuration.

| Stage | Configurations | Question | Status |
|---|---|---|---|
| C | RMSprop, β2 ∈ {0.8, 0.9, 0.95, 0.99, 0.999} × batch size {32, 128}, lr 1e-3 | RQ1, RQ2 | core |
| D | At batch size 128 and lr 1e-3: Adam (0.9, 0.999); SGD with no momentum; Adam β1 = 0 at β2 = 0.99 and at the best α; RMSprop at 0.99 and at the best α | RQ4, RQ5 | core |
| E | RMSprop β2 ∈ {0.9, 0.99} × lr {1e-4, 1e-3, 1e-2}, batch size 128 | RQ3 | core |
| X1 | Adam β1 = 0 at all five β2 values, batch size 128 (paired with C) | RQ5, H4 | extension 1 |
| X2 | RMSprop at batch size 8 × all five β2 values | RQ2 | extension 2 |
| X3 | The same learning-rate tuning budget for RMSprop (0.99), Adam, SGD and Adam β1 = 0 (§9) | RQ4 | extension 3 |
| X4 | Constant vs upstream per-epoch 1/√e vs per-update 1/√t schedules (RMSprop at 0.9 and 0.99); Adam β1 = 0 with the upstream schedule | Stage F | extension 4 |
| X5 | Batch size 128 for 40 epochs (15,640 updates, about the number of updates batch size 32 makes in 10 epochs), RMSprop at 0.9 and 0.99 | RQ2 | extension 5 |

Seeds: three for every configuration. In X3 the tuning runs use seed 42 only.

**Batch size and updates:** with 50,000 images, one epoch takes 1,563 updates at batch size 32, 391 at 128 and 6,250 at 8. So equal epochs mean different numbers of updates. We report both views:
- equal epochs: epoch rows;
- equal updates: every run also evaluates at the "milestone" step counts 391, 1,955 and 3,910, which are epochs 1, 5 and 10 of batch size 128. Extension X5 adds the comparison in the other direction.

## 8. Measurements and pre-registered indicators
**Recorded for every run** (`src/train.py`):
- **At epoch 0 (before any update), at the end of each epoch, and at the milestones:**
  - validation loss and accuracy (10,000 images);
  - probe loss, probe accuracy and the full-batch probe gradient norm ‖∇L_probe(w)‖₂;
  - the parameter norm;
  - the learning rate;
  - the cumulative number of updates.
- **At the end of each epoch only:**
  - the training loss and accuracy, as a running mean over the epoch's mini-batches (weighted by batch size; the model changes during the epoch);
  - the training and evaluation time;
  - a non-finite flag.
- **Every 10 updates:**
  - the mini-batch loss before the update;
  - the global gradient norm of that mini-batch;
  - the learning rate.

**Indicators.** These are fixed now; the code is in `src/metrics.py`. All of them are finite-time empirical indicators, not mathematical proofs of convergence.

| Indicator | Definition |
|---|---|
| diverged | Any non-finite mini-batch loss or gradient norm (checked every 10 updates), or any non-finite value at the end of an epoch. Training stops and the run is kept with status `diverged`. |
| unstable | Not diverged, but max over e ≥ 1 of probe_loss[e] / min(probe_loss[0..e−1]) > **2**, or final probe loss > initial probe loss. |
| epochs_to_val_T, steps_to_val_T | First evaluation point where validation accuracy ≥ T, for T ∈ {**0.85, 0.88, 0.90**}. Steps use epoch and milestone rows. **null = not reached**: nothing is imputed. |
| early_spike_ratio | Largest logged mini-batch loss in updates 0–1,000 ÷ initial probe loss. Above 1.5 we call it an early spike (descriptive). |
| late_batch_loss_cv | Standard deviation ÷ mean of the logged mini-batch losses in the final epoch. Compare it only within one batch size, because smaller batches are noisier. |
| loss_increase_epochs | Number of epochs whose probe loss is higher than the previous epoch's. |
| loss_reduction_ratio | Final probe loss ÷ initial probe loss. |
| plateau | Relative decrease of the probe loss over the last 3 epochs, (L[E−3] − L[E]) / L[E−3], computed in the analysis. Below 5% counts as a plateau. |
| generalization gap | Final probe accuracy − final validation accuracy. |
| gradient-norm trend | Final ÷ initial full-batch probe gradient norm. |

**Outcome categories** (mutually exclusive; checked in this order):
1. diverged;
2. unstable;
3. did not reach 85% validation accuracy;
4. normal.

A run that plateaus at poor accuracy does not count as successfully optimized. The thresholds 85/88/90% were fixed after the local 2-epoch pilot, which reached 0.877–0.901 validation accuracy. Pilot runs (`experiments/pilot/`) are excluded from all results.

## 9. Selection rules and test-set protocol (fixed in advance; the code and run records call these rules D-012 and D-013)
- **(a) "Best α" for Stage D:** among RMSprop runs at batch size 128, lr 1e-3, constant learning rate, the β2 with the highest mean best-epoch validation accuracy over the 3 seeds.
  - A β2 with any diverged seed is not eligible.
  - Applied automatically by the runner and logged in `experiments/selections.json`.
- **(b) Tuned learning rate (X3):**
  1. Seed 42 on the grid {1e-4, 1e-3, 1e-2}.
  2. If the best value is at an edge, add one ×10 step beyond that edge.
  3. Diverged runs are not eligible.
  4. Seeds 123 and 2026 then run at the chosen rate.
  5. The same rule applies to every optimizer.
- **(c) Final model configuration:** among all 10-epoch configurations with 3 completed seeds, the one with the highest mean best-epoch validation accuracy. A tie goes to the lower SD.
- **(d) Demo model:** the best-validation checkpoint of seed 42 of configuration (c).
- **Test protocol:**
  1. `results/summaries/model_selection.json` is written and committed to git.
  2. Only then does `src/evaluate.py` evaluate the best-validation checkpoints on the test set:
     - all 3 seeds of the selected configuration;
     - the fixed reference configurations: RMSprop β2 = 0.99, Adam (0.9, 0.999), SGD, and Adam β1 = 0 at β2 = 0.99, all at batch size 128 and lr 1e-3;
     - their tuned-learning-rate versions, if X3 completed.
  3. Test results are never used to change any choice.

## 10. Reporting rules
- **Statistics:** mean ± sample SD (ddof = 1) over seeds, with each seed shown. No p-values: with n = 3 they would be misleading.
- **"Consistent" difference:** two configurations differ consistently only if the difference has the same sign in all three matched seeds (same initial weights and batch order).
- **What gets reported:** missing, failed, diverged and incomplete runs are reported as such and never filled in.
- **What does not get claimed:**
  - no universal critical β2 from a five-value grid;
  - no convergence or divergence in the theorems' sense from finite curves.
- **Traceability:** figures have sidecar CSVs. Tables and numbers in the report come from generated files (`results/tables/`).

## 11. Compute budget
Local benchmark (`results/summaries/benchmark_local.md`), one full-data epoch on MPS:
- 1.8 s of training at batch size 32 and 1.4 s at batch size 128;
- 0.26–0.43 s per evaluation.

Projected wall-clock time on MPS, using upper bounds of the run counts:

| Scope | Time |
|---|---|
| Core stages C + D + E | about 18 min |
| All stages | about 49 min |

That is well inside the planned 90-minute budget for the main experiments, so no subset is needed. CPU with 4 threads would take about 91 min (core) and 245 min (all).

## 12. Known limitations, stated in advance
- **Scope:** one dataset, one small architecture, 3 seeds, 10 epochs, and a five-value β2 grid.
- **Gap to the theory:** the theorems assume an iteration-based 1/√t step size and the paper's special initialization of v. They also need a sufficient condition on β2 that is far stricter than any practical value. Our main grid uses a constant learning rate, torch's zero-initialized RMSprop and ε > 0.
- **Interpolation:** whether Fashion-MNIST with this CNN is near the interpolation (realizable) regime is not known in advance.
- **Timing:** timings depend on the device and on background load, so they are only descriptive.
- **Hardware:** the results come from one machine (Apple MPS).

## Change log
- 2026-11-27: first version, committed before any main run. The 90% threshold was added after the pilot, before this commit.
- 2026-11-27, before any X4 run (source: `docs/original_code_analysis.md` §10, N1–N4):
  - **Corrected:** the description of `iter_invsqrt` is not "the theorems' schedule" but a per-update reading of η1/√t. The run plan is unchanged.
  - **Pre-declared:** because its average step size is 18–32× smaller than the other schedules, X4's per-update arm will be reported as mainly a step-size scale effect.
  - **Clarified:** `adam_b1zero` corresponds to the paper's Algorithm 2.
- 2026-12-05 (after all runs; no change to the protocol): planning files, study notes and the decision log were removed from the repository; references to them were dropped from this file. They remain in the git history at commit 578f5de.
