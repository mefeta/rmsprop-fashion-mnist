# Progress

Last updated: 2026-11-27.

## Current status
Phase 0 (scaffold) is done. Now: the research (Phase 1) runs in parallel with the environment and data work (Phase 2).

## Checklist
Acceptance criteria for each phase are in PROJECT_PLAN.md.
- [x] P0 Scaffold: folders, git, plan, progress and decisions files
- [ ] P1 Research: docs/paper_analysis.md, docs/original_code_analysis.md, report/references.bib
- [ ] P2 Environment and data: .venv, requirements.txt, dataset, split, dataset figures, data tests
- [x] P3 Model, optimizers and manual RMSprop, with tests (52 tests pass)
- [x] P4 Training, metrics and runner, with tests (evaluate.py follows in P8)
- [ ] P5 Smoke test, local CPU/MPS benchmark and pilot; docs/methodology.md committed
- [ ] P6 Colab notebook, bundle and ingest script; pre-flight review; Colab run
- [ ] P7 Ingest the Colab results
- [ ] P8 Analysis: tables, figures, results_analysis.md, model selection, then test evaluation
- [ ] P9 Demo: Streamlit app, CLI fallback, notebook
- [ ] P10 Report, slides, speaker notes and demo script
- [ ] P11 Study guide with at least 30 Q&A
- [ ] P12 Final independent review and verification report

## Blockers
- None yet. The main experiments depend on running the Colab notebook (Phase 6).

## Failed or problematic experiments
- None yet.

## Log
- 2026-11-27: plan approved, with these choices:
  - project root: `~/Desktop/ML Final Project`
  - batch size 8: optional extension
  - main training: Google Colab
