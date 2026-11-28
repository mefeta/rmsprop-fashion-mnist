# Progress

Last updated: 2026-11-27.

## Current status
P0 and P2–P5 are done. The research (P1) is still in progress. Next: run every stage locally on MPS, with the pre-flight review in parallel.

## Checklist
Acceptance criteria for each phase are in PROJECT_PLAN.md.
- [x] P0 Scaffold: folders, git, plan, progress and decisions files
- [x] P1 Research: docs/paper_analysis.md (about 1,000 lines), docs/original_code_analysis.md (about 850 lines), report/references.bib (16 checked entries)
- [x] P2 Environment and data: .venv (Python 3.13.2, torch 2.15.0), requirements.txt, dataset, split fmnist-50k10k-seed0-0ed7f23a, dataset figures (fig01, fig02), data tests
- [x] P3 Model, optimizers and manual RMSprop, with tests (52 tests pass)
- [x] P4 Training, metrics and runner, with tests (evaluate.py follows in P8)
- [x] P5 Smoke test passed (CPU and MPS); benchmark (MPS about 6x faster than CPU); pilot (5 runs, 2 epochs); docs/methodology.md committed before the main runs
- [ ] P6 Pre-flight independent review. Colab notebook is now optional (D-022)
- [ ] P7 Run all stages locally on MPS (core C, D, E, then extensions X1-X5)
- [ ] P8 Analysis: tables, figures, results_analysis.md, model selection, then test evaluation
- [ ] P9 Demo: Streamlit app, CLI fallback, notebook
- [ ] P10 Report, slides, speaker notes and demo script
- [ ] P11 Study guide with at least 30 Q&A
- [ ] P12 Final independent review and verification report

## Blockers
- None.

## Failed or problematic experiments
- None yet.

## Log
- 2026-11-27: plan approved, with these choices:
  - project root: `~/Desktop/ML Final Project`
  - batch size 8: optional extension
  - main training: Google Colab
- 2026-11-27: environment, data split, model, optimizers, runner and 52 tests done.
  - Smoke test passed on CPU and MPS.
  - Benchmark: MPS takes 1.4–1.8 s per epoch.
  - Pilot done.
  - Local training chosen (D-022).
  - Methodology pre-registered.
