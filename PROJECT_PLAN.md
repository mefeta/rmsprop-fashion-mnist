# Plan — Investigating RMSprop Hyperparameter Convergence on Fashion-MNIST

## Context
Two-student ML final project. Assignment option: apply a published algorithm or methodology to a new dataset. Paper: Shi, Li, Hong & Sun, *RMSprop Converges with Proper Hyper-Parameter*, ICLR 2021. The written requirements in `docs/requirements_spec.md` are the source of truth.

Three choices change the original requirements:
- **Project root:** `~/Desktop/ML Final Project/`, an empty folder created for the project. Every script quotes paths because the name has spaces.
- **Batch size 8:** an optional extension (X2 below). It uses the same data and epochs as the core runs.
- **Main training runs on Google Colab** (later replaced by local training, D-022). This replaces the spec's "no Colab" rule, so the work splits into three parts:
  1. **Local:** build, test, smoke test, benchmark, pilot, and package a resumable Colab notebook.
  2. **Colab:** click "Run all", then download one results zip.
  3. **Local:** ingest and validate the results, then analysis, test evaluation, demo, report, slides, study guide, and independent verification.
  Nothing that depends on results gets written before real results exist.

## Facts verified while planning
- **Machine:** M2 Pro (8 performance + 4 efficiency cores), 16 GB, macOS 15.7. Python 3.13.2 from Homebrew, plus 3.12.0. git works with identity mefeta. Disk has 105 GB free.
- **LaTeX:** BasicTeX 2026 has pdflatex, bibtex, beamer, natbib, booktabs, siunitx and pgfplots. It does not have latexmk, algorithm2e or algorithmicx.
- **Paper:** the camera-ready PDF is at `~/Downloads/2889_rmsprop_converges_with_proper_.pdf` (10 pages). The appendix is the supplementary zip next to it.
  - Experiments use only MNIST and CIFAR-10, plus a GAN on CIFAR-10. Fashion-MNIST is not among them.
  - Table 2: Adam with ResNet-18 on CIFAR-10, β2 ∈ {0.8, 0.9, 0.95, 0.99}, batch sizes {8, 16, 32}, 100 epochs.
  - The transition point moves toward 1 as batch size shrinks: bs 8 in [0.95, 0.99], bs 16 in [0.9, 0.95], bs 32 in [0.8, 0.9]. The paper misprints the bs 32 case as "16".
  - Theory: η_t = η₁/√t, where t counts updates, but only for the full-batch theorems. The mini-batch Algorithms 1 and 2 use η_{k·n}, which is constant within each epoch (corrected after the code analysis, see D-023). The worst-case condition is 1−β2 ≤ O(n^-3.5), where n is the number of mini-batches per epoch.
- **Upstream code:** `soundsinteresting/RMSprop` at commit `d4eef8f` (2021-01-25).
  - It has **no license**, so we write our own implementation and copy no upstream code.
  - `~/RMSprop` is an existing local clone at this same commit. It is left unchanged.
  - Its "RMSprop" is `optim.Adam(betas=(0, β2), eps=1e-8)`. That is RMSprop plus Adam's bias correction, with v starting at zero. It is not the paper's special initialization.
  - The README says "learning rate is fixed as 1e-3". The code actually sets `lr = 1e-3/√(epoch+1)` after every epoch, so during epoch e (counting from 0) the rate is 1e-3/√max(1, e). This decays per epoch, not per iteration as in the theory.
  - `net.eval()` is called before training, so BatchNorm's running statistics stay at their starting values for the whole run.
  - The model keeps ResNet-18's 1000-class ImageNet output layer on CIFAR-10. No random seeds are set.
  - The SGD script sets momentum = beta_1 = 0, although the README says "with momentum". The MNIST figure uses bs 16, β2 ∈ {0.99, 0.8} and 50 epochs.
- **Mechanism behind H4:** `torch.optim.RMSprop` has no bias correction. Its first steps are about lr/√(1−α)·sign(g): 10× lr at α=0.99 and about 31.6× lr at α=0.999. This decays over roughly 1/(1−α) steps. Adam with β1=0 starts at about lr·sign(g).

## Key decisions (logged in DECISIONS.md with justification)
1. **Environment:**
   - `.venv` built from Homebrew Python 3.13. An existing local venv already runs torch 2.14 on this Python.
   - Install with `python -m pip` and pin exact versions in `requirements.txt`.
   - Colab uses its preinstalled torch. Versions are recorded for every run.
   - pip, matplotlib and torch caches go into `.cache/`, so nothing is written outside the project.
2. **Data:**
   - Load torchvision FashionMNIST into tensors that stay on the device. Shuffle with our own seeded batcher, which behaves like `shuffle=True, drop_last=False`.
   - Split the official training set 50k/10k, stratified by class, with seed 0. Commit the indices, their SHA-256 and the training-only mean/std to `splits/`.
   - Fix a stratified 10k "probe" subset of the training data, used to measure the full gradient norm.
   - Only `evaluate.py` and the demo ever load the official test set.
   - Use full data in every stage. If the Colab benchmark projects the core stages at over 3 hours, one stratified subset is chosen for all stages before any main run, and reported.
3. **Matched seeds:** the same seed gives identical starting weights (built on CPU, with a recorded hash) and an identical batch order, whichever optimizer is used.
4. **Run identity:**
   - Each run lives in `experiments/runs/<readable-id>-<config-hash>/` with config.json, metrics.csv, steps.csv, summary.json, env.json and log.txt. Checkpoints go to `experiments/checkpoints/<id>/{last,best,final}.pt`.
   - The device is left out of the run ID, so a config never runs twice; it is recorded in env.json. The analysis flags any comparison that mixes devices.
   - Completed runs are skipped. Partial runs resume exactly, with RNG and optimizer state restored. Failed and diverged runs are kept.
5. **Numerics:** float32 only, with TF32 turned off. Deterministic algorithms are on: strictly on CPU, warn-only on CUDA (with `CUBLAS_WORKSPACE_CONFIG`) and on MPS.
6. **Selection rules, fixed in advance:** the runner applies these automatically and logs them to `experiments/selections.json`.
   - Stage D's "best α" is the highest mean best-validation accuracy over 3 seeds at bs 128.
   - **Tuned learning rate:**
     - Choose by seed 42 on the grid {1e-4, 1e-3, 1e-2}.
     - If the winner is at the edge of the grid, add one more step ×10 beyond it.
     - The same rule applies to every optimizer.
   - The final model is the 10-epoch config with 3 seeds that has the highest mean best-validation accuracy. Ties go to the lower standard deviation.
   - The demo model is that config's seed-42 checkpoint.
7. **Test isolation:** the selection file is committed to git before any test evaluation runs. Test evaluation runs locally on CPU from the downloaded checkpoints.
8. **Reporting:**
   - Mean ± sample SD over 3 seeds, with each seed's value shown.
   - A difference counts as "consistent" only if it has the same sign in all 3 matched seeds. No p-values.
   - Every number in the report and slides comes from generated `results/tables/*.tex` and `macros.tex` files.
   - Every figure has a sidecar CSV holding exactly the plotted data.
9. **LaTeX:** a script runs pdflatex → bibtex → pdflatex twice. Algorithms are written as numbered equations, so no missing packages, tlmgr or sudo are needed.

## Experiment matrix
Every run uses 50k train / 10k validation, the same CNN, 10 epochs, seeds {42, 123, 2026}, ε=1e-8, and a constant learning rate unless noted. Identical runs are reused automatically.

| Stage | Configurations | New runs | Status |
|---|---|---|---|
| C main | RMSprop α ∈ {0.8, 0.9, 0.95, 0.99, 0.999} × bs {32, 128}, lr 1e-3 | 30 | core |
| D optimizers (bs 128, lr 1e-3) | Adam (0.9, 0.999); SGD with momentum 0; Adam β1=0 at β2=0.99 and at the best α. RMSprop runs at 0.99 and the best α are reused from C | 9–12 | core |
| E learning-rate sensitivity (bs 128) | α ∈ {0.9, 0.99} × lr {1e-4, 1e-2}; lr 1e-3 is reused | 12 | core |
| X1 RQ5 sweep | Adam β1=0 at the remaining β2 values, bs 128 (paired with C for H4) | 9–12 | extension, priority 1 |
| X2 small batch | RMSprop bs 8 × all 5 α | 15 | extension, priority 2 |
| X3 tuned learning rate | Rule 6 applied to Adam, SGD and Adam β1=0; RMSprop comes from E | ~13 | extension, priority 3 |
| X4 schedules (Stage F) | Upstream per-epoch 1/√e and theory per-iteration η₁/√t, each against constant lr, RMSprop α ∈ {0.9, 0.99}; plus Adam β1=0 with the upstream schedule (closest to the paper's code) | 18 | extension, priority 4 |
| X5 matched updates | bs 128 for 40 epochs, which is about the 15.6k steps bs 32 takes in 10 epochs; α ∈ {0.9, 0.99} | 6 | extension, priority 5 |

- **Free equal-update comparison:** every run also evaluates at step counts {391, 1955, 3910}. These are epochs 1, 5 and 10 at bs 128, so batch sizes can be compared at equal updates without extra training.
- **Size:** about 51–54 core runs. For this 105,866-parameter CNN that is likely well under an hour on a Colab GPU. The notebook's benchmark cell measures it first.
- **Order:** the notebook runs stages in the order above, so stopping early still leaves a complete core.

## Metrics and indicators (written into docs/methodology.md and committed before the Colab run)
- **Per epoch, including epoch 0 before any training:**
  - training loss and accuracy (running mean over the epoch)
  - loss, accuracy and full-gradient norm on the probe subset
  - validation loss and accuracy
  - learning rate, cumulative steps, parameter norm, epoch time, non-finite flags
- **Every 10 steps** (`steps.csv`): batch loss, gradient norm, learning rate.
- **Summary per run:**
  - best and final validation accuracy, final training loss, time, steps
  - status (completed / diverged / failed / incomplete) and the failure reason
- **Indicators:**
  - diverged: any non-finite value.
  - unstable: the probe loss rises above 2× its lowest value so far, or the final loss is above the initial loss.
  - Steps and epochs to reach 85% and 88% validation accuracy. These are null if never reached. Both thresholds are sanity-checked against the local pilot.
  - early-spike ratio: the largest batch loss in the first 1000 steps ÷ the initial loss.
  - late oscillation: the coefficient of variation of batch losses in the last epoch.
  - The number of epochs in which the loss went up.
  - These are finite-time empirical measures, not proofs of convergence.

## Phases (each ends with a PROGRESS.md update and a local git commit)
0. **Scaffold:**
   - Folders, `git init`, and a `.gitignore` covering .venv, data, checkpoints (except the final model), `external/`, the paper PDFs and caches.
   - `PROJECT_PLAN.md` (this plan plus acceptance criteria), `PROGRESS.md`, `DECISIONS.md`, `docs/requirements_spec.md`.
1. **Research** (in parallel with the environment setup):
   - `docs/paper_analysis.md`: covers everything in spec §6, citing pages and equations from the local PDF and supplementary.
   - `docs/original_code_analysis.md`:
     - Maps the code to the paper.
     - Uses a fresh upstream clone in `external/`, pinned to `d4eef8f`.
     - Keeps the upstream code, PyTorch's RMSprop and our own implementation clearly apart.
   - A checked `report/references.bib`.
2. **Environment and data:** `.venv`, install and pin, MPS check, download the dataset, split and compute normalization stats, sample and class-distribution figures, the dataset section of the methodology, and data tests.
3. **Model and optimizers:**
   - **CNN:** a test asserts exactly 105,866 parameters.
   - **Optimizer factory:** options A–E from the spec.
   - **`manual_rmsprop.py`:** has an optional bias-correction flag.
     - Tests check it against `torch.optim.RMSprop` over many steps, for several α including 0.999.
     - One test uses a large ε to prove ε is added outside the square root. Another checks that v starts at zero.
     - With bias correction on, it must equal `torch.optim.Adam(betas=(0, β2))`. That proves the paper-code relationship directly.
4. **Training, evaluation, metrics and runner:**
   - YAML configs expanded into a grid, with run reuse, resume, the selection rules and divergence handling.
   - **Tests:**
     - Resuming must match exactly: 1+1 epochs equals 2 epochs.
     - The same seed must give the same results.
     - Starting weights and batch order must be identical across optimizers.
     - Unit tests for the metrics and indicators, and an MPS smoke test that is skipped if MPS is unavailable.
5. **Local Stages A and B:**
   - A smoke-test script.
   - A CPU vs MPS benchmark: one full-data epoch at bs 32 and bs 128 on each device, plus a CPU thread-count check, and a projected local time for the matrix.
   - A tiny pilot in `experiments/pilot/`. Its figures are watermarked "PILOT" and never reported.
   - Then `docs/methodology.md` (research questions, hypotheses, protocol, indicators, selection rules) is finalized and **committed before any main run**.
6. **Colab package and pre-flight review:**
   - **`notebooks/colab_train.ipynb`:**
     - Mounts Drive, shows the GPU and library versions, runs a quick pytest and the benchmark.
     - Has one cell per stage. Each writes to Drive and can be re-run after a disconnect.
     - Ends with a progress table and a results zip.
   - `scripts/make_colab_bundle.sh`, `docs/colab_guide.md` and `scripts/ingest_results.py`.
   - An independent pre-flight review checks the code, configs and methodology against the spec before any Colab time is spent. Every finding is fixed.
   - **Colab step:** upload the bundle to Drive, click "Run all", and download the results zip.
   - Meanwhile, the analysis, plotting and demo code is built on the pilot runs, plus skeletons for the report, slides and study guide.
7. **Ingest:**
   - Check each run's file structure, config hashes, coverage of the expected matrix, statuses, and that devices match.
   - List missing or failed runs honestly, then commit the raw records.
8. **Analysis:**
   - **Tables and figures:**
     - Tables as CSV and LaTeX. All 14 required figures as PNG and PDF, with 1−β2 on a log axis and consistent colours.
     - Extra figures: curves against optimizer steps, and a zoom on the first 1000 steps comparing RMSprop with Adam β1=0.
     - An EMA-weight figure, labelled as a mathematical illustration, not data.
   - `docs/results_analysis.md` answers RQ1–5 and H1–4 one at a time, with observations kept apart from explanations.
   - Freeze and commit the model selection. Only then run test evaluation, the confusion matrix and example predictions.
9. **Demo:**
   - `demo/app.py` in Streamlit, sections A–F, using only recorded runs and real checkpoints.
   - `src/demo_cli.py` as a fallback, and `notebooks/project_analysis.ipynb`.
   - Checked with Streamlit's AppTest, a headless health check and a run with no internet.
10. **Report and slides:**
    - `report/report.tex`: 6–8 pages.
    - `presentation/slides.tex` (12 slides), plus `speaker_notes.md` for 8–12 minutes split between the two students.
    - `demo_script.md` with a fallback plan.
    - Both PDFs built with `scripts/build_docs.sh`, with no undefined references or citations.
11. **Study guide:** `docs/study_guide.md` covers the concepts, a guide to each file and function, an explanation of every equation, and at least 30 Q&A. Some questions are about our own code and results.
12. **Final verification:**
    - An independent review checks every item in spec §19.
    - One completed config is rerun and compared with the recorded run.
    - A separate script recomputes summary values without using `src/analysis.py`.
    - Then `docs/verification_report.md`, fixes, a final smoke run, a final commit, and the §21 status report.

## Verification
- `.venv/bin/python -m pytest -q` passes. It covers data, model, optimizers, training, metrics and the demo's AppTest.
- `bash scripts/run_smoke_test.sh` produces every expected file. Resume matches exactly on CPU. MPS results stay within a documented tolerance of CPU.
- Rerunning one Colab config matches its recorded results within tolerance. The outcome goes in the verification report.
- Table cells recomputed independently from the raw `metrics.csv` files match the tables. Each figure's sidecar CSV matches the raw data.
- **Leakage checks:**
  - The split is disjoint and stratified.
  - Normalization uses training data only.
  - Git history shows the test set was first used after the selection commit.
  - grep shows the training code never touches the test set.
- `scripts/generate_results.sh` rebuilds every table and figure from the raw runs. `scripts/build_docs.sh` builds both PDFs. The demo passes its health check. Every command in the README has been run.

## Risks
- **Colab disconnects or runs out of quota:** results are written to Drive, "Run all" resumes where it stopped, and stages run in priority order.
- **Different GPU types across Colab sessions:** recorded for each run, and flagged in the analysis.
- **No transition visible at bs 32/128:** reported plainly as a finding. X2 (bs 8) tests the regime where the paper saw it.
- **Interrupted work:** PROGRESS.md and DECISIONS.md record the current state, so work can continue later.
- **The Mac may train this tiny CNN about as fast as Colab:** the benchmark checks this, and the same runner works locally (`scripts/run_experiments.sh`).

---

## Acceptance criteria per phase
| Phase | Accepted when |
|---|---|
| P0 Scaffold | All persistent files exist. The git repo has a first commit. |
| P1 Research | `docs/paper_analysis.md` covers every topic in spec §6, with page citations, and separates proved from conjectured claims. `docs/original_code_analysis.md` maps code to paper with file:line at d4eef8f. Every `report/references.bib` entry is checked against a named source. |
| P2 Environment and data | `.venv` works and `requirements.txt` is pinned. The dataset is downloaded and checked. The split file is committed with its hash. The data tests pass. The sample and class-distribution figures exist. |
| P3 Model and optimizers | The model and optimizer tests pass, including manual RMSprop ≡ torch RMSprop and bias-corrected ≡ Adam(β1=0). |
| P4 Training and runner | The training and runner tests pass: exact resume equivalence, same-seed reproducibility, identical initial weights across optimizers, divergence handling. |
| P5 Smoke, benchmark, pilot | The smoke script passes on CPU and MPS. The benchmark JSON and Markdown exist. `docs/methodology.md` is committed before any main run. |
| P6 Colab package | The notebook JSON is valid. The bundle builds. A local simulation of the Colab flow (runner with an external output root, then bundle, then ingest) works. Every finding of the pre-flight review is fixed or documented. |
| P7 Ingest | The ingest report lists coverage per stage. The raw records are committed. |
| P8 Analysis | All tables and figures are regenerated from raw records. `results_analysis.md` answers RQ1–RQ5 and H1–H4. The selection was committed before the test evaluation. |
| P9 Demo | The AppTest passes. The headless health check passes. The CLI fallback works offline. |
| P10 Report and slides | Both PDFs compile with no undefined references or citations. Every number comes from the generated macros or tables. |
| P11 Study guide | It covers all the spec §18 concepts and has at least 30 Q&A, including some about our own code and results. |
| P12 Verification | `docs/verification_report.md` exists. All tests pass. The final smoke run passes. Every reviewer finding is resolved or documented. |

## Definition of done
**Mandatory** (spec §20):
- the paper and code are analysed;
- the data pipeline works;
- the CNN works;
- the optimizers are implemented, and the manual RMSprop is verified;
- training works on CPU or MPS (and on CUDA in Colab);
- the tests pass;
- the core stages (C, D, E) have been run, with raw metrics saved;
- the results are reproducible within documented limits;
- the plots and tables are built;
- RQ1–RQ5 are answered from real data;
- the README is complete;
- the report, slides, speaker notes and demo (or a verified fallback) all exist;
- the study guide and Q&A exist;
- the verification report exists;
- every limitation and every incomplete optional item is documented.

**Optional** (they never block completion):
- extensions X1–X5;
- the tuned-learning-rate comparison;
- matched-update runs beyond the free step-milestone comparison.
