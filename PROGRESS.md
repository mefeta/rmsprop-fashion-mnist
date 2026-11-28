# Progress

Last updated: 2026-11-27.

## Current status (2026-11-27, 20:30 — work paused)

**Experiments.** They were still running in the background on MPS: `DEVICE=mps bash scripts/run_experiments.sh all`.
- Finished at the stop: C, D, E and X1 (all runs completed, none diverged). Stage D's automatic best α = 0.99.
- X2 (batch size 8) had started. X3, X4 and X5 come after it.
- If the process was interrupted, rerun the same command: finished runs are skipped.
- Check progress with `.venv/bin/python -m src.experiment_runner --status`.

**Work paused before these were finished**, so their output files may be missing or incomplete:
- pre-flight review: no report was saved;
- `docs/study_guide.md`;
- `report/report.tex`.

**Next steps, in order:**
1. Wait for all stages. Then run `bash scripts/generate_results.sh` and `.venv/bin/python scripts/verify_results.py`.
2. Write `docs/results_analysis.md`, answering RQ1–5 and H1–4 from the tables.
3. Select the final model:
   - `.venv/bin/python -m src.analysis select`
   - commit `results/summaries/model_selection.json`
   - `.venv/bin/python -m src.evaluate` (uses the test set)
   - commit
4. Documents:
   - Report: phase 1 sections, then results. Use `\input` of `results/tables` and `macros.tex`, and build with `bash scripts/build_docs.sh`.
   - Slides (Beamer, 12 slides), `presentation/speaker_notes.md` and `presentation/demo_script.md`.
5. Study guide (at least 30 Q&A, plus result-specific questions). Fill in the README results section.
6. Final independent review, then `docs/verification_report.md`, then the final smoke test and the final commit.

**Preliminary observations** (core stages only; still to be checked in the analysis; not yet reported):
- No run diverged.
- **Batch size 32:**
  - Training loss falls as β2 rises from 0.8 to 0.99 (0.222 → 0.118).
  - One β2 = 0.999 run (seed 42) had a loss spike at epoch 8: probe loss 0.177 → 0.364, validation accuracy 85.2%. It then recovered.
- **Batch size 128:** β2 from 0.8 to 0.99 is flat, and 0.999 is worst (90.93%).
- **RMSprop vs Adam β1=0:** RMSprop's final training loss is higher in all 3 matched seeds at every β2, and the gap grows with β2.
- **SGD:** 76.25% at learning rate 1e-3, an untuned comparison.

## Checklist
Acceptance criteria for each phase are in PROJECT_PLAN.md.
- [x] P0 Scaffold: folders, git, plan, progress and decisions files
- [x] P1 Research: docs/paper_analysis.md (about 1,000 lines), docs/original_code_analysis.md (about 850 lines), report/references.bib (16 checked entries)
- [x] P2 Environment and data: .venv (Python 3.13.2, torch 2.15.0), requirements.txt, dataset, split fmnist-50k10k-seed0-0ed7f23a, dataset figures (fig01, fig02), data tests
- [x] P3 Model, optimizers and manual RMSprop, with tests (52 tests pass)
- [x] P4 Training, metrics and runner, with tests (evaluate.py follows in P8)
- [x] P5 Smoke test passed (CPU and MPS); benchmark (MPS about 6x faster than CPU); pilot (5 runs, 2 epochs); docs/methodology.md committed before the main runs
- [ ] P6 Pre-flight independent review. Colab notebook is now optional (D-022)
- [x] P7 All stages run locally on MPS (finished 2026-11-27; see the status table)
- [x] P8 Analysis: 111 runs; tables and figures regenerated; verify_results 6/6; docs/results_analysis.md; selection committed (b6492d1), then test evaluation (8009876)
- [x] P9 Demo: Streamlit (AppTest passes for all 6 sections, headless health check ok), CLI fallback works offline, notebook runs headlessly with 0 errors
- [x] P10 Report (9 pages: 8 text + references, clean build), slides (12, clean build), speaker notes (~11 min), demo script
- [x] P11 Study guide: 1,125 lines, 49 Q&A (23 general, 11 code, 15 results), checklist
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
