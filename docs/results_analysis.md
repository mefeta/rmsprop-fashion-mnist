# Results analysis

This document answers RQ1–RQ5 and checks H1–H4 from `docs/methodology.md`, using only the raw run records in `experiments/runs/`. Section 13 adds the reproduction of the paper on CIFAR-10 and the CIFAR-100 extension, from `reproduction/runs/`.

**How to trace a number.** Every number comes from a generated file named in brackets, for example `[table_rmsprop_beta2_batch]` means `results/tables/table_rmsprop_beta2_batch.csv` (or the `.md`/`.tex` version). Paired per-seed differences were computed with `src/analysis.py: paired_difference`.

**Statistics.** Mean ± sample SD over 3 seeds. A difference is called **consistent** only if it has the same sign in all three matched seeds. Matched seeds share the same initial weights and the same batch order.

**What these results can and cannot show.** Every indicator here is a finite-time, empirical measure. None of it proves or disproves convergence in the paper's mathematical sense.

## 0. Summary
1. **No run diverged.** All 111 runs completed and produced finite values: 3 seeds, 10 epochs, or 40 epochs in X5 `[table_coverage]`.
2. **β2 matters more when batches are smaller.** This is the clearest result.
   - **Batch size 8:** with β2 ≤ 0.95 the epoch training loss is lowest at epoch 2 (β2 = 0.8), 2–3 (0.9) or 4–5 (0.95) and then *rises*, and the full-batch gradient norm grows. With β2 ≥ 0.99 the training loss keeps falling and the gradient norm stays near its initial value (about 0.3–0.6).
   - **Batch size 32:** only β2 = 0.8 plateaus (in 2 of 3 seeds).
   - **Batch size 128:** no β2 in 0.8–0.99 is clearly better than another.
3. **No phase transition in the paper's sense.** The interval where our late-training loss trend changes (0.95–0.99 at batch size 8; 0.8–0.9 at batch size 32, in 2 of 3 seeds) coincides with the interval where the paper's CIFAR-10 accuracy jumps (Table 2). But that is a different quantity: our accuracy changes gradually (at batch size 8, best validation accuracy rises by about 1 point per grid step), and with only four shared grid points the coincidence is weak evidence. Small β2 gives *worse and non-decreasing* training within 10 epochs, not the paper's collapse to chance level (the paper trained 100 epochs).
4. **β2 = 0.999 is slightly worse than 0.99** in final training loss at every batch size (consistent in all seeds). This goes against H1 at the top of the grid.
5. **RMSprop vs paper-code-style Adam (β1 = 0).** They reach nearly the same accuracy. RMSprop's final training loss is consistently a little higher, and the gap grows with β2 (H4).
6. **SGD.** At the shared learning rate of 1e-3 it is far behind (76.25%). With the same tuning budget it reaches 90.94%, close to the adaptive methods.
7. **Test accuracy of the selected configuration:** 91.26 ± 0.17%. The configuration is RMSprop, β2 = 0.99, batch size 32, lr 1e-3, chosen on validation data only `[table_test_results]`.
8. **Reproduction (Section 13).** With the paper's own setting (ResNet-18, CIFAR-10), the epoch-10 accuracies match the paper's Table 3, the accuracy jumps appear, and batch size 8 with β2 = 0.8 collapses to chance. Our CIFAR-100 prediction (it needs a larger β2) is **not supported**: with seed means, its thresholds equal CIFAR-10's.

## 1. Data, coverage and checks
- **Coverage:** 111 unique runs; every planned run of stages C, D, E and extensions X1–X5 exists and completed `[table_coverage]`. Shared configurations were trained once and reused.
- **Hardware:** every run used the local Apple M2 Pro GPU (MPS), with PyTorch 2.15.0 and float32.
- **Independent checks:** `scripts/verify_results.py` passes 6/6 (`results/summaries/verification_checks.json`):
  - summaries match their per-epoch CSVs;
  - table cells and heatmap data recomputed from the raw summaries match;
  - the same seed gives the same initial weights for every optimizer;
  - one device type was used;
  - the test set was used only after the selection commit.
- **Unstable runs:** 7 of 111 were flagged `unstable` by the pre-registered rule (a probe-loss spike above 2× its running minimum).
  - X2: batch size 8, β2 = 0.8, seed 2026 (spike 4.50×).
  - C: batch size 32, β2 = 0.999, seed 42 (2.09×). At epoch 8 the probe loss rose from 0.177 to 0.364 and validation accuracy fell to 85.2%, then both recovered.
  - E: lr 1e-2, β2 = 0.99, seed 42 (2.41×).
  - X5 (40 epochs): 4 of the 6 runs (2.05–3.21×). These spikes happen at very small losses (final training loss 0.020), so a 2× relative jump is a small absolute change. The flag is reported as defined, but it is not comparable with the 10-epoch flags.

## 2. RQ1: How does β2 influence RMSprop on Fashion-MNIST?
**Observations** (RMSprop, lr 1e-3, 10 epochs; `[table_rmsprop_beta2_batch]`, Figs. `fig03`, `fig04`, `fig06`, `fig08`, `fig11`):

| batch size | β2 = 0.8 | 0.9 | 0.95 | 0.99 | 0.999 |
|---|---|---|---|---|---|
| best val acc (%), bs 8 | 88.38 ± 0.35 | 89.37 ± 0.51 | 90.49 ± 0.26 | 91.35 ± 0.03 | 91.08 ± 0.33 |
| final train loss, bs 8 | 0.516 ± 0.019 | 0.400 ± 0.004 | 0.296 ± 0.006 | 0.145 ± 0.007 | 0.169 ± 0.005 |
| best val acc (%), bs 32 | 91.11 ± 0.24 | 91.56 ± 0.22 | 91.85 ± 0.25 | 91.86 ± 0.34 | 91.63 ± 0.04 |
| final train loss, bs 32 | 0.222 ± 0.008 | 0.157 ± 0.003 | 0.129 ± 0.003 | 0.118 ± 0.006 | 0.160 ± 0.014 |
| best val acc (%), bs 128 | 91.55 ± 0.45 | 91.45 ± 0.20 | 91.63 ± 0.27 | 91.66 ± 0.20 | 90.93 ± 0.29 |
| final train loss, bs 128 | 0.164 ± 0.001 | 0.163 ± 0.001 | 0.163 ± 0.005 | 0.163 ± 0.000 | 0.200 ± 0.011 |

- **Training-loss trend** (`fig03`; pre-registered trend indicators computed in `results/summaries/all_runs.csv`):
  - **Batch size 8, β2 ≤ 0.95:** the epoch training loss is lowest at epoch 2 (β2 = 0.8, all seeds), 2–3 (0.9) or 4–5 (0.95), and then rises. The probe loss increased in 4–6 of the 10 epochs per seed. Over the last three epochs the probe loss went *up* by 10–15% on average over seeds (2–33% in single runs; plateau ratio −0.10 to −0.15). The best validation epoch came early (epochs 1–2 for β2 = 0.8).
  - **Batch size 8, β2 ≥ 0.99:** the loss falls almost every epoch, and the best epoch is late (4–10).
- **Full-batch gradient norm at the end** (probe set, geometric mean over seeds; `fig11`). The tables and `macros.tex` give the arithmetic mean ± SD instead; for example 13.0 rather than 12.8 at batch size 8, β2 = 0.8:
  - batch size 8: 12.8 (β2 = 0.8), 5.5 (0.9), 2.1 (0.95), 0.52 (0.99), 0.46 (0.999);
  - batch size 32: 1.5 at β2 = 0.8, and 0.39–0.71 otherwise;
  - batch size 128: 0.66–0.99 for every β2.
- **Paired, consistent differences:**
  - **Batch size 8, β2 = 0.99 vs 0.95:** final training loss lower by 0.145–0.155, gradient norm lower, best validation accuracy higher by 0.59–1.05 points, and final validation accuracy higher by 1.95–3.25 points. All in 3/3 seeds.
  - **Batch size 32, β2 = 0.9 vs 0.8:** better on all four measures in 3/3 seeds.
  - **Batch size 128, β2 = 0.99 vs 0.8:** the training-loss difference is mixed (essentially none). The gradient norm is lower for 0.99 in 3/3 seeds.
  - **β2 = 0.999 vs 0.99:** final training loss *higher* in 3/3 seeds at batch sizes 8, 32 and 128. Best validation accuracy is lower in 3/3 seeds at batch size 128 (by 0.55–0.85 points).
- **Divergence:** no run diverged (no non-finite values).

**Possible explanations** (not proven):
- A small β2 makes v track only the last few mini-batches, roughly 1/(1−β2) = 5 updates at β2 = 0.8. Each weight's step size then follows the noise of individual mini-batches. With many small, noisy batches (batch size 8) this seems to keep the iterates moving inside a relatively large region instead of settling. That fits the paper's picture that RMSprop with small β2 converges only to a *bounded region* whose size shrinks as β2 → 1 (Thm 4.3; see `docs/paper_analysis.md` §7). It is a qualitative analogy, not a test of the theorem: our constant learning rate and finite training do not meet its assumptions.
- β2 = 0.999 averages over about 1,000 updates. Torch RMSprop has no bias correction, so its first update is about 31.6× larger than Adam(β1 = 0)'s, and its updates stay more than 1.1× larger for roughly 1,750 updates (`docs/original_code_analysis.md` §10, N4). A long memory also reacts slowly when gradient sizes change. Either mechanism could explain the slightly worse fit; this study does not separate them.

**H1** ("larger β2 may give more stable optimization"):
- *Supported* from 0.8 up to 0.99 at batch sizes 8 and 32.
- *Not supported* beyond 0.99: 0.999 is consistently slightly worse in training loss, and it gave one of the unstable runs.
- *No effect* within 0.8–0.99 at batch size 128.

## 3. RQ2: Does the effect of β2 change with batch size?
**Observations:**
- **Where the behaviour changes.** It moves toward 1 as the batch size decreases (Sections 2 and 0, `fig03`, `fig08`, `fig11`):
  - batch size 8: between 0.95 and 0.99 (rising vs falling training loss, and gradient norm 2.1 vs 0.52);
  - batch size 32: between 0.8 and 0.9 (plateau vs decrease);
  - batch size 128: none within 0.8–0.999 (only 0.999 is slightly worse).
- **Equal updates** (milestones, `[table_equal_updates]`, `fig20`). After 3,910 updates:
  - batch size 128 (10 epochs) reaches 90.66–91.23%;
  - batch size 32 (2.5 epochs) reaches 89.76–90.19%;
  - batch size 8 (0.63 epochs) reaches 86.47–87.75%.

  Per update, larger batches make more progress. Per epoch, batch size 32 matches or beats 128 for β2 ≥ 0.9, and batch size 8 is behind unless β2 ≥ 0.99.
- **Equal updates by longer training** (X5, `[table_matched_updates]`). Batch size 128 trained for 40 epochs (15,640 updates) is compared with batch size 32 for 10 epochs (15,630 updates):
  - best validation accuracy is 91.95 ± 0.08 vs 91.56 ± 0.22 at β2 = 0.9, and 91.83 ± 0.09 vs 91.86 ± 0.34 at β2 = 0.99;
  - the 40-epoch runs nearly fit the training data (final training loss 0.020 ± 0.001).

  So batch size 32's advantage at equal epochs largely disappears at equal updates.

**Possible explanation.**
- One epoch has n = 6,250 mini-batches at batch size 8, 1,563 at 32 and 391 at 128.
- The paper's Remark 2 says that larger n needs a larger β2: the sufficient condition is 1−β2 ≤ O(n^{-3.5}).
- Our observed pattern goes in the same direction. The theoretical bound itself is far stricter than any value we tested (about 1e-9 for n = 391; `docs/paper_analysis.md` §7.9).

**H2** ("the preferred β2 range may depend on batch size"): *supported*. The smaller the batch, the larger the β2 needed for decreasing training loss within 10 epochs. The equal-updates view shows that the number of updates is a confounder for comparisons of accuracy *between* batch sizes. The β2 ranking *within* a batch size does not depend on it.

## 4. RQ3: How sensitive are the results to the learning rate?
**Observations** (RMSprop, batch size 128; `[table_lr_sweep]`, `fig09`):
- **lr 1e-4:** too slow. Best validation accuracy 87.39 ± 0.49 (β2 = 0.9) and 87.61 ± 0.40 (0.99); final training loss about 0.35.
- **lr 1e-3:** best. 91.45 ± 0.20 and 91.66 ± 0.20.
- **lr 1e-2:** worse and spikier. 89.77 ± 0.25 and 89.57 ± 0.47. The mean max loss-spike ratio is 1.31 ± 0.27 at β2 = 0.9 and 1.53 ± 0.76 at 0.99, and one run is unstable (β2 = 0.99, seed 42).
- **Interaction:** β2 = 0.99 beats 0.9 consistently at lr 1e-4 (by 0.11–0.29 points) and at lr 1e-3 (by 0.07–0.50 points). At lr 1e-2 the sign is mixed (−0.93, +0.38, −0.04).

**H3** ("the learning rate may interact with β2"): *weakly supported*.
- The learning rate changes accuracy by about 4 points, while β2 changes it by about 0.2 points at batch size 128.
- The small advantage of the larger β2 disappears at the largest learning rate, where the spikes are also larger for β2 = 0.99.
- With 3 seeds, this interaction is only suggestive.

## 5. RQ4: RMSprop vs Adam and SGD
**Fixed learning rate 1e-3, batch size 128** `[table_optimizers_fixed_lr]` (`fig10`):

| Optimizer | Best val acc (%) | Final train loss |
|---|---|---|
| RMSprop β2 = 0.99 | 91.66 ± 0.20 | 0.163 |
| Adam β1 = 0, β2 = 0.99 | 91.61 ± 0.15 | 0.156 |
| Adam (0.9, 0.999) | 91.49 ± 0.16 | 0.179 |
| SGD (no momentum) | 76.25 ± 0.49 | 0.706 |

SGD never reaches 88% within 10 epochs.

**Same tuning budget** (X3, `[table_tuned_lr]`):
- RMSprop, Adam and Adam β1 = 0 keep lr 1e-3, which is in the interior of their grid.
- SGD's best value was at the edge, so the pre-registered single ×10 extension was used.
  - Seed-42 grid: 28.60% (1e-4), 76.82% (1e-3), 86.97% (1e-2), 91.23% (0.1).
  - With lr 0.1 it reaches **90.94 ± 0.49%**.
  - 0.1 is again the edge of what was tried, so SGD might do slightly better with an even larger rate. The pre-registered rule allows only one extension.

**Conclusion:**
- At a common learning rate, the adaptive methods are far ahead. That comparison is unfair to SGD, which needs a learning rate about 100× larger.
- With equal tuning, SGD is 0.5–0.7 points behind on validation after 10 epochs. This matches the paper's Table 3 statement that Adam is ahead of SGD at epoch 10, but our gap is much smaller.
- No optimizer is universally better.

## 6. RQ5: Does paper-code-style Adam (β1 = 0) behave like torch RMSprop?
**Observations** (batch size 128, lr 1e-3, paired by seed; `[table_rmsprop_vs_adam_b1zero]`, `fig16`, `fig17`):
- **Best validation accuracy (RMSprop − Adam β1 = 0):**
  - +0.05 (0.8), −0.14 (0.9, consistent), +0.08 (0.95), +0.05 (0.99), −0.50 ± 0.35 points (0.999, consistent);
  - so the two are within about ±0.15 points, except at β2 = 0.999.
- **Final training loss:** RMSprop is higher in **all three seeds at every β2**. The gap grows with β2: +0.001 (0.8), +0.005, +0.007, +0.007, +0.028 (0.999).
- **First 1,000 updates** (`fig16`): RMSprop's mini-batch loss drops slightly *faster* in the first ~100 updates, then the curves overlap. No early loss spike was seen. The early-spike ratio is about 1.0 for both, with a difference of 0.00.

**Mechanism** (mathematical, verified by `tests/test_optimizers.py`):
- Adam(β1 = 0) equals torch RMSprop with the learning rate and ε multiplied by √(1−β2^t).
- So RMSprop takes larger steps at the start: 1/√(1−β2) times larger at t = 1, which is 10× at 0.99 and 31.6× at 0.999.
- The two algorithms become identical as t grows, so any late difference comes from the different early trajectory.
- The early speed-up in `fig16` fits the larger early steps. The consistently higher final loss, growing with β2, fits the longer warm-up period at large β2 (`fig18`): about 1,750 updates above 1.1× at β2 = 0.999, against at most 175 updates for β2 ≤ 0.99.

**H4** ("they may behave differently despite their similarity"): *supported for training loss* (small but consistent, growing with β2), and *mostly not supported for accuracy* (differences within noise except at β2 = 0.999). At batch size 128, the original code's choice of Adam(β1 = 0) therefore changes our results very little. We did not run Adam(β1 = 0) at batch size 8, where our main difference from the paper (no collapse) appears, so this experiment cannot rule out the optimizer variant as part of that difference.

## 7. Learning-rate schedules (extension X4, Stage F)
Results at batch size 128 `[table_schedules]` (`fig19`):
- **Per-epoch 1/√e schedule of the original code:**
  - same accuracy as a constant rate: RMSprop 91.60 ± 0.19 / 91.61 ± 0.15 vs 91.45 ± 0.20 / 91.66 ± 0.20 at β2 = 0.9 / 0.99; Adam β1 = 0 about 91.6 in both cases;
  - a slightly higher final training loss (about 0.18 vs 0.16), because the steps are smaller late in training;
  - smoother training (max spike ratio 1.03–1.04 vs 1.08–1.13).
- **Per-update 1/√t reading:** much worse, 84.55 ± 0.09% and 85.03 ± 0.15%, with final training loss about 0.43. As declared in advance (methodology change log), this is mainly a step-size *scale* effect: its average learning rate is 18–32× smaller.
- None of this reproduces the theoretical setting.

## 8. Final model and test set
- **Selection** (selection rule (c), methodology §9): RMSprop, β2 = 0.99, batch size 32, lr 1e-3, constant, 10 epochs, with mean best validation accuracy 91.86 ± 0.34%. It was effectively tied with β2 = 0.95 (91.85 ± 0.25%); the rule picks the higher mean.
- **Order:** the selection was committed (commit b6492d1) before the test set was first loaded.
- **Test accuracy** of the best-validation checkpoints `[table_test_results]`:

| Configuration | Test accuracy (%) |
|---|---|
| Selected configuration | 91.26 ± 0.17 |
| RMSprop β2 = 0.99, batch size 128 | 91.02 ± 0.04 |
| Adam β1 = 0, β2 = 0.99 | 90.88 ± 0.17 |
| Adam | 90.68 ± 0.54 |
| SGD, lr 1e-3 | 74.79 ± 0.35 |
| SGD, tuned lr 0.1 | 89.97 ± 0.60 |

- **Validation vs test:** the drop of about 0.6 points is expected, because both the configuration and the checkpoint epoch were chosen on validation data.
- **Demo model** (seed 42, `fig13`, `fig14`): 91.26% test accuracy.
  - Shirt is the hardest class (74.7%), then Pullover (84.3%) and Coat (86.7%).
  - The largest confusions are Shirt → T-shirt/top (117 images), T-shirt/top → Shirt (75), Shirt → Coat (72) and Pullover → Shirt (69). These are classes that look similar.

## 9. Comparison with the original paper
**Consistent with the paper (qualitatively):**
- Larger β2 helps more when batches are smaller (more mini-batches per epoch).
- The β2 intervals where our late-training loss trend changes, [0.95, 0.99] at batch size 8 and [0.8, 0.9] at batch size 32 (2 of 3 seeds), coincide with the intervals of the paper's accuracy jump in Table 2. This is a different quantity, and with four shared grid points the coincidence is weak evidence.
- Adaptive methods are ahead of SGD at epoch 10.

**Different:**
1. **No sudden jump and no collapse within 10 epochs.** The paper's small-β2 runs at batch size 8 ended at 10% (chance level) after 100 epochs. Ours end at 84.30% (β2 = 0.8) and 85.77% (0.9) final validation accuracy and are still getting *worse* at epoch 10 (rising loss, growing gradient norm), so a collapse with longer training is not excluded. Across β2, our accuracy changes gradually.
2. **β2 = 0.999,** which is not in the paper's grid, is slightly worse than 0.99 for torch RMSprop at a constant learning rate.
3. **Batch size 128,** which is not in the paper, shows no β2 effect in 0.8–0.99.

**Possible reasons for the differences.** These are not tested here; see also the discussion in the extended report (`report/report.pdf`):
- an easier dataset;
- a small CNN without BatchNorm, against ResNet-18 with BatchNorm frozen in eval mode and a 1000-way output;
- 10 against 100 epochs;
- torch RMSprop against Adam(β1 = 0);
- a constant learning rate against per-epoch decay;
- different batch sizes, hardware and seeds.

At batch size 128, X1 and X4 show that the optimizer variant and the schedule change our accuracy very little. But none of the listed factors (dataset, architecture including the frozen BatchNorm, training length, optimizer variant, schedule) was tested at batch size 8, where the difference from the paper is largest, so we cannot say which of them matters.

## 10. Empirical vs theoretical convergence
- **Not a stationary point.** In no configuration did the full-batch gradient norm approach zero within 10 epochs: the smallest geometric means are about 0.4–0.5, and the smallest single run is 0.23. In the theorems' sense, our runs have not reached a stationary point.
- **Not interpolation.** The training data are not fitted within 10 epochs. Final probe accuracy (on the training subset) is at most 96.4% as a seed mean for RMSprop at lr 1e-3 (96.9% in the best single run), and 84–90% at batch size 8 with β2 ≤ 0.95. So the "realizable/interpolation" case is not reached either. Only the 40-epoch runs come close: probe accuracy 99.3–99.6%, training loss 0.020.
- **What we see.** A larger and growing gradient norm for small β2 at small batch sizes is *consistent* with convergence only to a larger region. A finite experiment cannot prove convergence or divergence.

## 11. Limitations
- **Scope:** one dataset and one small CNN; 3 seeds (so only "consistent sign" claims, no significance tests); 10 epochs; a five-value β2 grid, so the "intervals" are coarse.
- **Gap to the theory:** the theory assumes a decaying step size and a special initialization. Our main grid uses a constant learning rate and zero initialization.
- **Tuning (X3):** SGD's tuned learning rate is at the edge of the tried range, so its tuned result may underestimate SGD.
- **Stability rule:** the "unstable" rule is relative, which makes it oversensitive at very small losses (the X5 runs).
- **Hardware and timing:** results come from one machine (MPS). They are bitwise reproducible there, and are expected to match elsewhere only within a tolerance. Timings are descriptive.
- **Selection:** the selected configuration is a near-tie with β2 = 0.95, and its test accuracy is only one point estimate per seed.

## 12. Future work
- More seeds, longer training with a decaying learning rate, and a finer β2 grid between 0.95 and 0.99 at batch size 8.
- Implement the paper's Algorithm 1 initialization, to separate the effect of initialization from the effect of β2.
- Other architectures and harder datasets. Section 13 does this for ResNet-18 on CIFAR-10 and CIFAR-100; the paper's collapse does appear there.
- A wider SGD learning-rate range, and SGD with momentum.

## 13. Reproduction: ResNet-18 on CIFAR-10, and the CIFAR-100 extension
These runs re-create the paper's own experiment in the setting of its released code (ResNet-18 with BatchNorm in evaluation mode, Adam with β1 = 0, lr 1e-3/√epoch), trained on Colab for 20 epochs instead of 100. Setup, run list and provenance: `reproduction/README.md`; decisions D-024 and D-025. Numbers are from `[table_repro_table3]`, `[table_repro_table2]`, `[table_repro_cifar100]` and `[table_repro_thresholds]`; seeds per cell are given in brackets in those tables.

### 13.1 Observations
- **Records.** 53 runs, all finished, none with NaN.
- **Table 3 (epoch 10) is reproduced.** RMSprop with β2 = 0.99 reaches 95.86 ± 0.25% train / 69.95 ± 0.36% test at batch size 16 (3 seeds; paper 95.41 / 70.02) and 97.71 / 70.09% at batch size 32 (1 seed; paper 97.92 / 70.44). SGD with momentum 0 reaches 63.87 / 61.24% (batch size 16; paper 65.89 / 62.62) and 55.13 / 54.11% (32; paper 57.87 / 56.18).
- **SGD momentum matters.** With momentum 0.9 (the first runs), SGD reaches 91.47 / 70.82% and 83.33 / 69.51% at epoch 10, far from the paper. This supports the code analysis: the paper's "SGD" is plain SGD.
- **Table 2 (final training accuracy).** After 20 epochs, batch size 8 with β2 = 0.8 collapses to chance (10.00%, stopped at epoch 11), as in the paper after 100 epochs. β2 = 0.99 reaches 97.50 ± 0.53% (bs 8), 99.01 ± 0.20% (bs 16) and 99.74% (bs 32), close to the paper's 99.7–99.8%. In between, our values are lower than the paper's at batch sizes 16 and 32 (for example bs 32, β2 = 0.9: 81.03 ± 1.14% vs 96.72%), and higher at batch size 8 with β2 = 0.9 (60.08%, 1 seed, vs 10.00%) and 0.95 (67.89 ± 2.14% vs 44.53 ± 32.09%).
- **Thresholds (90%-of-best rule).** CIFAR-10: 0.99 (bs 8), 0.99 (bs 16), 0.95 (bs 32); all three seeds agree on each side of the cutoff. The same rule applied to the paper's Table 2 gives 0.99, 0.95 and 0.9. So the threshold moves towards 1 as the batch shrinks in both, and ours is one grid step higher at batch sizes 16 and 32.
- **Seed spread near the threshold.** At batch size 16 with β2 = 0.9, the three seeds end at 68.8, 63.2 and 53.8% (SD 7.58), like the paper's large SDs at the same settings.
- **CIFAR-100.** The accuracy also jumps: at batch size 8, from 28.63% (β2 = 0.95, 1 seed) to 88.49 ± 3.64% (0.99) and 97.17 ± 0.09% (0.999). Test accuracy stays low (at most 35.89%), because the setting has no augmentation and keeps BatchNorm frozen.
- **The registered scoring script agrees.** `src/cifar/analysis/threshold.py`, run on a copy of `reproduction/runs/main/`, puts each threshold in the same grid interval for both datasets (bs 8 and 16: (0.95, 0.99]; bs 32: (0.9, 0.95]), with interpolated β2* ≈ 0.983 / 0.971 / 0.934 (CIFAR-10) and 0.990 / 0.973 / 0.913 (CIFAR-100), and returns "prediction fails". Its log-log fit gives (1 − β2*) ∝ n^−0.98 on CIFAR-10 and n^−1.54 on CIFAR-100, where n is the number of mini-batches per epoch: the direction of Remark 2, far from its worst-case exponent −3.5 (three points per fit).
- **The CIFAR-100 prediction.** The prediction was that CIFAR-100 needs a larger β2 than CIFAR-10 at the same batch size. With seed 0 only, the verdict was "partly" (higher threshold at batch size 8 only). Seed 1 moved two cells across the cutoff (bs 8, β2 = 0.99: 85.9% → 91.1%; bs 32, β2 = 0.9: 84.5% → 89.8%). With seed means, the CIFAR-100 thresholds equal CIFAR-10's at all three batch sizes, so by the registered scoring the prediction **fails**.

### 13.2 Possible explanations (not tested)
- **Shorter training.** Our thresholds are one step higher than the paper's at batch sizes 16 and 32, where several settings were still improving at epoch 20 (bs 32, β2 = 0.9: 76.25% at epoch 10, 81.03% at epoch 20). With 100 epochs they might pass the cutoff.
- **The prediction.** The registered fallback reading is that the threshold is driven by the number of mini-batches per epoch (the same for both datasets, 50,000 images), not by how noisy the gradients are. Two seeds and a five-value grid cannot separate small differences, so a small effect is not excluded.

### 13.3 Limitations
- 20 epochs, not 100; Table 2 is compared only approximately.
- 1–3 seeds per cell (3 only next to the CIFAR-10 thresholds, 2 for CIFAR-100); cells away from the thresholds have one seed.
- The prediction note's date cannot be checked independently (the Colab package had no git history).
- One GPU type is not guaranteed across Colab sessions, and the run files do not record the GPU model.
