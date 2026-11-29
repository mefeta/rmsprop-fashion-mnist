# Progress

Last updated: 2026-11-29.

## Current status (2026-11-29)
All deliverables are done and verified. Nothing is running.
- **Reproduction added (D-024, D-025):** 53 ResNet-18 runs on CIFAR-10 and CIFAR-100 from Colab, in `reproduction/`. The paper's Table 3 is reproduced; the CIFAR-100 prediction is not supported. Analysis: `src/reproduction.py`, docs/results_analysis.md §13, report Section 5, demo section G.
- **Documents:** report now 10 pages (9 text + references, slightly above the 6–8-page target because of the added reproduction); slides and speaker notes are kept locally only and do not yet include the reproduction.
- **Verification:** 77 tests pass; `scripts/verify_results.py` 6/6; reproduction checks in docs/verification_report.md §11.

### Earlier status (2026-11-28)
All mandatory deliverables were done and verified.
- **Experiments:** 111 runs, all completed on MPS; 0 diverged, 0 failed, 7 flagged unstable (listed in docs/results_analysis.md §1).
- **Selection and test:** the selection was committed in b6492d1, then the test set was evaluated once (8009876). The selected configuration is RMSprop, β2 = 0.99, batch size 32, lr 1e-3, with test accuracy 91.26 ± 0.17%.
- **Documents:** report (9 pages: 8 text + references), slides (12), speaker notes, demo script, study guide (49 Q&A), README.
- **Verification:**
  - 68 tests pass;
  - `scripts/verify_results.py` passes 6/6;
  - reproducibility checks pass;
  - final independent review: no blockers, and all 12 findings resolved (docs/verification_report.md §9);
  - final smoke test passed.

**Before submission** (see the checklist in docs/study_guide.md §7): review everything and rehearse the demo.

## Checklist
Acceptance criteria for each phase are in PROJECT_PLAN.md.
- [x] P0 Scaffold: folders, git, plan, progress and decisions files
- [x] P1 Research: docs/paper_analysis.md (about 1,000 lines), docs/original_code_analysis.md (about 850 lines), report/references.bib (16 checked entries)
- [x] P2 Environment and data: .venv (Python 3.13.2, torch 2.15.0), requirements.txt, dataset, split fmnist-50k10k-seed0-0ed7f23a, dataset figures (fig01, fig02), data tests
- [x] P3 Model, optimizers and manual RMSprop, with tests (52 tests pass)
- [x] P4 Training, metrics and runner, with tests (evaluate.py follows in P8)
- [x] P5 Smoke test passed (CPU and MPS); benchmark (MPS about 6x faster than CPU); pilot (5 runs, 2 epochs); docs/methodology.md committed before the main runs
- [x] P6 Pre-flight review: not completed; the final review (P12) replaced it. The optional Colab notebook and bundle are built (D-022).
- [x] P7 All stages run locally on MPS (finished 2026-11-27; see the status table)
- [x] P8 Analysis: 111 runs; tables and figures regenerated; verify_results 6/6; docs/results_analysis.md; selection committed (b6492d1), then test evaluation (8009876)
- [x] P9 Demo: Streamlit (AppTest passes for all 6 sections, headless health check ok), CLI fallback works offline, notebook runs headlessly with 0 errors
- [x] P10 Report (9 pages: 8 text + references, clean build), slides (12, clean build), speaker notes (~11 min), demo script
- [x] P11 Study guide: 1,125 lines, 49 Q&A (23 general, 11 code, 15 results), checklist
- [x] P12 Final independent review (no blockers; 3 MAJOR and 9 MINOR wording issues, all fixed), verification report, final smoke test
- [x] P13 Reproduction: ResNet-18 on CIFAR-10 (Tables 2–3) and CIFAR-100 prediction, 53 Colab runs; tables, figures (fig21–fig23), report section, demo section, study guide 6D, tests

## Blockers
- None.

## Failed or problematic experiments
- None failed and none diverged. 7 runs were flagged unstable by the pre-registered spike rule, and all 7 were kept and reported (docs/results_analysis.md §1).

## Important commands
See README.md.

## Log
- 2026-11-27: plan approved, with these choices:
  - project root: `~/Desktop/ML Final Project`
  - batch size 8: optional extension
  - main training: Google Colab (later replaced by local training, D-022)
- 2026-11-27: environment, data split, model, optimizers, runner and 52 tests done.
  - Smoke test passed on CPU and MPS.
  - Benchmark: MPS takes 1.4–1.8 s per epoch.
  - Pilot done.
  - Local training chosen (D-022).
  - Methodology pre-registered.
