# Verification report

Date: 2026-11-28. The checks were run in the final project state, on the local Mac (Apple M2 Pro, macOS 15.7, Python 3.13.2, PyTorch 2.15.0).

**Commands.** Every check can be repeated with the command given next to it. The underlying outputs are in `results/summaries/verification_checks.json` and `results/summaries/reproducibility_checks.json`.

## 1. Automated tests
- **Command:** `.venv/bin/python -m pytest -q`
- **Result:** **67 passed** (about 16 s).
- **Coverage:**

| Test file | What it checks |
|---|---|
| `test_data.py` | The split is disjoint, stratified and reproducible from its seed. Normalization uses training data only. The loaded tensors are standardized. Subsets are stratified. The batcher uses every sample once per epoch and resumes exactly. |
| `test_model.py` | Output shape and raw logits. Exactly 105,866 parameters. The same seed gives the same weights. The global random state is untouched. Gradients reach every parameter. |
| `test_optimizers.py` | The manual RMSprop equals `torch.optim.RMSprop` for 50 steps (β2 ∈ {0.8, 0.99, 0.999} × ε ∈ {1e-8, 0.1}). With bias correction it equals `Adam(betas=(0, β2))`. ε is outside the square root (with a negative control). First steps: lr/√(1−β2) for RMSprop, ≈ lr for Adam(β1 = 0). The factory hyperparameters match the spec. The upstream per-epoch schedule is reproduced. |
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

## 9. Independent review
Pending; to be completed after the final independent review.

## 10. Unresolved issues and limitations
See `docs/results_analysis.md` §11. Verification-specific points:
- **Benchmark timings:** the timings come from runs on a machine that was also doing other light work. They are descriptive only.
- **"Unstable" rule:** the rule is relative. At very small losses (the X5 runs) it flags small absolute changes.
- **Selection near-tie:** the final selection is a near-tie with β2 = 0.95, at batch size 32.
