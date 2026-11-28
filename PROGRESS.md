# Progress

Last updated: 2026-11-27.

## Current status
P0–P5 are done.

**Running now** (background, started 20:08 local time):
- All stages are training on MPS: `DEVICE=mps bash scripts/run_experiments.sh all`.
  - Core stages C, D and E are finished. Stage D's automatic best α = 0.99.
  - Extensions X1–X5 are in progress. Log: `experiments/runner_log.txt`.
- Also in progress:
  - pre-flight independent review (read-only);
  - study guide (`docs/study_guide.md`);
  - report draft phase 1 (`report/report.tex`, sections that do not depend on results).

**Written and tested, waiting for final data:**
- `src/analysis.py`, `src/plotting.py` (fig01–fig20), `src/evaluate.py`;
- `demo/app.py`, `src/demo_cli.py`;
- the notebooks;
- `scripts/verify_results.py`, `scripts/generate_results.sh`, `scripts/build_docs.sh`.

**Next, after the runs finish:**
1. `bash scripts/generate_results.sh`
2. `python scripts/verify_results.py`
3. Write `docs/results_analysis.md`.
4. `python -m src.analysis select`, then commit.
5. `python -m src.evaluate` (the test set).
6. Report phase 2, slides, speaker notes, demo script.
7. Final review and verification report.

## Checklist
Acceptance criteria for each phase are in PROJECT_PLAN.md.
- [x] P0 Scaffold: folders, git, plan, progress and decisions files
- [x] P1 Research: docs/paper_analysis.md (about 1,000 lines), docs/original_code_analysis.md (about 850 lines), report/references.bib (16 checked entries)
- [x] P2 Environment and data: .venv (Python 3.13.2, torch 2.15.0), requirements.txt, dataset, split fmnist-50k10k-seed0-0ed7f23a, dataset figures (fig01, fig02), data tests
- [x] P3 Model, optimizers and manual RMSprop, with tests (52 tests pass)
- [x] P4 Training, metrics and runner, with tests (evaluate.py follows in P8)
- [x] P5 Smoke test passed (CPU and MPS); benchmark (MPS about 6x faster than CPU); pilot (5 runs, 2 epochs); docs/methodology.md committed before the main runs
- [ ] P6 Pre-flight independent review. Colab notebook is now optional (D-022)
- [ ] P7 Run all stages locally on MPS (C, D, E done; X1–X5 running)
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
