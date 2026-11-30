# Verification report

Date: 2026-11-28. The checks were run in the final project state, on the local Mac (Apple M2 Pro, macOS 15.7, Python 3.13.2, PyTorch 2.15.0).

**Commands.** Every check can be repeated with the command given next to it. The underlying outputs are in `results/summaries/verification_checks.json` and `results/summaries/reproducibility_checks.json`.

## 1. Automated tests
- **Command:** `.venv/bin/python -m pytest -q`
- **Result:** **68 passed** (about 17 s). The 68th test, added after the review of the demo, clicks the dashboard's "random image" button.
- **Update, 2026-11-30:** the suite has since grown to 77 tests. Re-run on a second Mac (Python 3.15.1, PyTorch 2.15.0): **76 passed, 1 failed**. The failure is `test_normalization_uses_training_split_only`: the training-pixel standard deviation computed there (0.35337298869673517) differs from the stored value (0.35337298868256833) by 1.4 × 10⁻¹¹, above the test's 1 × 10⁻¹² tolerance, because a float64 sum depends on the order of summation, which differs between machines. The split's SHA-256 and the mean match. An independent review in an isolated copy found the same single failure, with 75 passed and 1 skipped (a test that needs MPS).
- **Coverage:**

| Test file | What it checks |
|---|---|
| `test_data.py` | The split is disjoint, stratified and reproducible from its seed. Normalization uses training data only. The loaded tensors are standardized. Subsets are stratified. The batcher uses every sample once per epoch and resumes exactly. |
| `test_model.py` | Output shape and raw logits. Exactly 105,866 parameters. The same seed gives the same weights. The global random state is untouched. Gradients reach every parameter. |
| `test_optimizers.py` | The manual RMSprop equals `torch.optim.RMSprop` for 50 steps (β2 ∈ {0.8, 0.99, 0.999} × ε ∈ {1e-8, 0.1}). With bias correction it equals `Adam(betas=(0, β2))`. ε is outside the square root (with a negative control). First steps: lr/√(1−β2) for RMSprop, ≈ lr for Adam(β1 = 0). The factory hyperparameters match the plan (`docs/methodology.md` §5). The upstream per-epoch schedule is reproduced. |
| `test_training.py` | Every record is written. Resume equals uninterrupted training bitwise. The same seed gives identical runs. All optimizers start from the same weights and the same first batch. Non-finite values are detected and recorded. MPS matches CPU within 1e-3. |
| `test_runner.py` | Run identity ignores stage and measurement settings. Unused hyperparameters do not change identity. The stage files expand to the planned counts. Selection rules (a) and (b) work, including the one-step edge extension. Finished runs are skipped. |
| `test_metrics.py` | Accuracy and loss on known logits. The probe gradient equals the full-batch gradient and leaves no gradients behind. Indicator definitions on synthetic records. |
| `test_analysis.py` | Sample SD over completed seeds. The "consistent" rule. The order of the outcome categories. The selection needs 3 completed seeds and breaks ties by SD. |
| `test_evaluate.py` | Evaluation equals a direct computation. A checkpoint must match its summary. Confusion-matrix counts. The script refuses to load the test set before the selection commit. |
| `test_demo.py` | Every dashboard section renders without exceptions (Streamlit AppTest). |

## 2. Smoke test and pipeline
- **Command:** `bash scripts/run_smoke_test.sh`.
- **Result:** passed on CPU and MPS. A second invocation skipped every run, which confirms resumption. All expected files exist.
- **CPU vs MPS:** after 64 updates, the final probe loss differs by 2.7e-3 between CPU and MPS.

## 3. Data split and leakage
- **Split:** `fmnist-50k10k-seed0-0ed7f23a`.
  - 50,000 training and 10,000 validation images, with 5,000 and 1,000 per class.
  - Disjoint, and together they cover the official 60,000 training images (tests).
  - The SHA-256 is checked on every load.
- **Normalization:** mean 0.286443 and std 0.353373, from the training split only (test).
- **Test-set access**, found by `grep -rn "train=False\|load_test_data" src demo scripts notebooks`:
  - `src/evaluate.py`, the final evaluation;
  - the demo app, the CLI demo and the notebook, which display test images and predictions of the final model;
  - `src/plotting.py`, the class-balance figure, which counts test labels only.

  No training, analysis or selection code reads the test set.
- **Order of selection and test use:**
  - `results/summaries/model_selection.json` was committed in b6492d1 at 2026-11-28 00:54:35 −05:00.
  - The test evaluation ran at 05:54:56 UTC, which is 00:54:56 −05:00, and was committed in 8009876.
  - `src/evaluate.py` refuses to run while the selection file is uncommitted (tested).
- **Probe subset:** a fixed subset of the training split. It measures loss and gradient norm, and its gradients are cleared before training continues (tested).

## 4. Experiments: coverage, failures, honesty
- **Coverage:** 111 unique runs, all completed (`table_coverage`):

| Status | Runs |
|---|---|
| Diverged | 0 |
| Failed | 0 |
| Incomplete | 0 |
| Missing | 0 |

- **Unstable runs:** 7 runs are flagged unstable by the pre-registered rule. Each is listed in `docs/results_analysis.md` §1, and they are reported, not removed.
- **Device:** all runs used MPS (`verify_results.py`).
- **Matched seeds:** every run with the same seed has the same initial-weight hash (`verify_results.py`).

## 5. Independent recomputation of reported numbers
`scripts/verify_results.py` does not use `src/analysis.py`. Result: **6/6 checks passed**.
1. All 111 `summary.json` files match their own `metrics.csv`: best and final accuracy, final loss, number of updates.
2. All 15 cells of `table_rmsprop_beta2_batch` match a recomputation from the raw summaries.
3. All 15 heatmap cells (`fig08` sidecar CSV) match.
4. The same seed gives identical initial weights.
5. One device was used.
6. The test set was used only after the selection commit.

The notebook `notebooks/project_analysis.ipynb` recomputes one table cell from the raw files, getting 91.66 ± 0.20% for β2 = 0.99 at batch size 128, the same as the table. It executes headlessly with 0 errors.

## 6. Reproducibility of the real experiments
Results are in `results/summaries/reproducibility_checks.json`.
- **Fresh rerun:** `rmsprop_b2-0.99_bs128_lr0.001_const_e10_s42` was trained again from scratch in a new process on MPS. Its metrics and per-step logs are **bitwise identical** to the recorded run.
- **40-epoch prefixes:** for all 6 runs of X5, the first 10 epochs are bitwise identical to the 10-epoch run with the same seed, in both epoch metrics and step logs. They were trained about 30 minutes apart.
- **Cross-device evaluation:** the final model's test accuracy is 91.26% on CPU, identical to the 91.26% recorded on MPS.
- **Cross-device training:** in the benchmark, CPU and MPS give the same 1-epoch results to within 0.8–1.8e-3 in probe loss. So results reproduce bitwise on the same device, and only within a tolerance across devices.

## 7. Demo and fallbacks
- **Streamlit:** the AppTest passes for all 6 sections. A headless server answered its health check with `ok` (`streamlit run demo/app.py --server.headless true`).
- **Command-line fallback:** `python -m src.demo_cli --index 0` predicts with the saved final model and works offline (`download=False`).
- **Notebook fallback:** executes headlessly with 0 errors.
- **Real model:** the demo uses `models/final_model.pt`. It is the seed-42 best-validation checkpoint of the selected configuration, copied by `src/evaluate.py`, and its validation accuracy is checked against the run's `summary.json`.

## 8. Code provenance and licensing
- **Upstream code:** the upstream repository has no license. A search for distinctive upstream identifiers (`show_some_pictures`, `filepath_trainloss`, `check_interval=1000`, `Ça coûte`) in `src/`, `tests/`, `demo/` and `scripts/` finds nothing. The upstream clone in `external/` is git-ignored.
- **Paper PDFs:** git-ignored, in `references/`.
- **Fashion-MNIST:** downloaded by torchvision (MIT license) and not committed.

## 9. Independent review (final, 2026-11-28)
An independent, read-only review checked the project against its verification checklist: citations, the paper's claims, the dataset and split, test-set isolation, the model and loss, the optimizers (including the manual RMSprop), seeds, devices, output files, plots, aggregates, failed runs, the claims in the report and slides, the demo model, the README commands and licensing. Checksums taken before and after the review confirm that it modified no project file.

**Verdict:** nothing blocks submission. It found 3 MAJOR wording problems and 9 MINOR issues; none of them needed a rerun.

**What it confirmed independently:**
- **The paper:** Algorithm 1, the Remark 2 arithmetic, all 30 numbers of Table 2 and Table 3, the proved vs conjectured split, and the authors and venue, all checked against the PDF.
- **Data:** Fashion-MNIST is absent from the paper. The split is disjoint, and the train-only normalization statistics differ from the all-60k ones.
- **Test isolation:** confirmed by the git timestamps and the code paths.
- **Configurations:** all 111 match the planned experiment matrix (`docs/methodology.md` §7).
- **Figures:** the sidecar CSVs of fig03, fig04, fig06, fig07, fig09, fig10, fig11 and fig17 match the raw records, with 0 mismatches.
- **Numbers:** every quoted macro was recomputed. Rerunning the whole results pipeline on a scratch copy reproduced every CSV, MD and JSON byte for byte.
- **Demo model:** tensor-equal to the selected seed-42 checkpoint.
- **Provenance:** no upstream code in the project.

| ID | Finding | Resolution |
|---|---|---|
| M1 | The batch-size-8 description was wrong in places: with β2 ≥ 0.99 the gradient norm returns to its initial level instead of "falling". The loss minimum is at epoch 2 / 2–3 / 4–5, not "after epoch 2". | Corrected in the report, README, results analysis, study guide, slides and speaker notes. |
| M2 | "Same transition intervals as the paper" overstated a comparison of different quantities (our loss trend vs their accuracy jump), and the absence of a phase transition was not stated explicitly. | Everywhere now says "coincides with the interval of the paper's accuracy jump; different quantity; weak evidence with four grid points; **no phase transition in the paper's sense**". |
| M3 | The explanation of the difference from the paper went beyond the data. X1 and X4 ran only at batch size 128; training was 10 vs 100 epochs; best-epoch accuracy was compared with the paper's final accuracy. | All factors are now listed as untested at batch size 8. "No collapse **within 10 epochs**." Final accuracies (84.30%, 85.77%) are quoted. |
| m1 | The report cited `\res{git-commit}` (current HEAD) as the selection commit. | New key `selection-commit`, taken from `test_results.json` (b6492d1). |
| m2 | Seed means were written as if they were extremes. | Labelled as seed means, with single-run ranges added. |
| m3 | The batch-size-32 plateau at β2 = 0.8 holds in only 2 of 3 seeds. | "In 2 of 3 seeds" added everywhere. |
| m4 | The abstract said "111 runs, three seeds each". | Now: 35 configurations × 3 seeds plus 6 single-seed tuning runs. |
| m5 | The README and slides did not mention the 7 unstable runs. | Added, via the `runs-unstable` macro. |
| m6 | PROGRESS.md was stale. | Updated to the final state. |
| m7 | This report said 67 tests and §9 was pending. | Updated. |
| m8 | The report's definition of "bounded region" said "eventually stays below". | Changed to "falls below", matching the paper's Table 1. |
| m9 | Supplement page numbers used two conventions. | A note in paper_analysis.md (printed = PDF + 10); the other files now say "printed p. 15 = PDF p. 5". |

**Checks outside the read-only review, and how they were done instead:**

| Check | Why the review did not run it | Done instead |
|---|---|---|
| Training-type commands | The review was read-only and did not train | Final smoke test, 2026-11-28 06:09–06:10: passed, and identical numbers to the first smoke test |
| `python -m src.data --create-split` | Not run in the review | Run on 2026-11-27; the split is verified by tests and by its SHA-256 |
| Streamlit server | Not run | Headless health check `ok` |
| Notebook | Not run | Executed: 0 errors |

The paper's proofs were not re-derived by anyone.

## 10. Unresolved issues and limitations
All review findings were resolved by rewording; no result changed. See `docs/results_analysis.md` §11. Verification-specific points:
- **Benchmark timings:** the timings come from runs on a machine that was also doing other light work. They are descriptive only.
- **"Unstable" rule:** the rule is relative. At very small losses (the X5 runs) it flags small absolute changes.
- **Selection near-tie:** the final selection is a near-tie with β2 = 0.95, at batch size 32.

## 11. Reproduction records (ResNet-18 / CIFAR, added 2026-11-29)
The independent review in §9 took place before the reproduction was added, so it did not cover it. These checks did:
- **Provenance:** every file in `reproduction/` matches its SHA-256 in `reproduction/MANIFEST.json` (`tests/test_reproduction.py`). The training code is identical to the Colab package that was uploaded, and the 29 seed-0 run files in the final download are byte-identical to the earlier download.
- **Completeness:** all 53 runs finished (20 epochs, 10 for SGD, or the "dead" stop), and none has a non-finite value.
- **Paper numbers:** the paper's Tables 2–3 in `src/reproduction.py` match the values copied from the PDF in `docs/paper_analysis.md` §9.
- **Threshold rule:** applied to the paper's own Table 2, it gives the paper's reading (0.99, 0.95, 0.9), and the scoring function returns holds / partly / fails as written in the registered prediction (unit tests).
- **Known gaps:** the SGD momentum is not stored in the run files (the folder is the record); one SGD start was interrupted by hand before any epoch was saved; the prediction note's date cannot be checked independently; the run files do not record the GPU model.
- **Tests:** the full suite (77 tests) passes, and `scripts/verify_results.py` still passes 6/6.

