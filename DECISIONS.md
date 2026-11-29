# Decisions log

Each entry records what was decided and why.

## D-001: Project location (2026-11-27)
- `~/Desktop/ML Final Project/` is the project root. It is the empty folder created for this project.
- The path contains spaces, so every script quotes it.

## D-002: Main training on Google Colab (2026-11-27). Superseded by D-022
- The original plan said "no Colab". We then chose to run training on Colab.
- The work is split:
  - **Local machine:** implementation, tests, smoke tests, benchmark, tiny pilots, analysis, test evaluation, demo and documents.
  - **Colab:** the experiment matrix, run through `notebooks/colab_train.ipynb`, which writes its output to Google Drive.
- Results come back as a zip and are checked by `scripts/ingest_results.py`.
- The runner works on any device, so any stage can still run locally.

## D-003: Batch size 8 as an optional extension (2026-11-27)
- The paper found its β2 transition at batch sizes 8–32 on CIFAR-10. The planned grid uses only 32 and 128.
- Batch size 8 is therefore added as extension X2: RMSprop with all 5 β2 values × 3 seeds.
- X2 runs after the core stages, with the same data and the same number of epochs.

## D-004: Python 3.13 virtual environment (2026-11-27)
- Homebrew Python 3.13.2 is the newest interpreter on the machine.
- An existing local venv already runs torch 2.14 on it.
- `.venv` uses `python -m pip`. Exact versions are pinned in `requirements.txt`.
- On Colab, the preinstalled torch is used. Each run records its library versions in `env.json`.

## D-005: In-memory data pipeline (2026-11-27)
- Fashion-MNIST is small (60k images of 28 × 28). All images are converted once to normalized float32 tensors that stay on the training device.
- A seeded batcher draws a new permutation each epoch. This behaves like `DataLoader(shuffle=True, drop_last=False)`.
- It removes per-sample PIL and transform overhead. That overhead would otherwise take most of a tiny CNN's run time.
- No data augmentation is used.

## D-006: Train/validation split (2026-11-27)
- The official 60k training set is split into 50,000 training and 10,000 validation images.
- The split is stratified: 1,000 validation images per class, chosen with numpy `default_rng(0)`.
- The indices, their SHA-256 and the training-only normalization statistics are committed in `splits/`.
- A fixed, stratified "probe" subset of 10,000 training images (1,000 per class) measures full-batch loss and gradient norm the same way in every run.
- The official 10k test set is used only after model selection.

## D-007: Normalization (2026-11-27)
Pixel values are scaled to [0, 1]. Their mean and standard deviation are computed on the 50k training split only.

## D-008: Full data in every stage (2026-11-27)
- No subset is planned.
- A subset would be introduced only if the Colab benchmark projected the core stages to take more than 3 hours. In that case:
  - one stratified subset would be used uniformly in every stage;
  - it would be chosen before any main run;
  - it would be disclosed.

## D-009: Matched seeds (2026-11-27)
- For seed s, the model weights are initialized on CPU with `torch.manual_seed(s)`, using PyTorch's default initialization.
- The batch order comes from a separate generator seeded with s + 1.
- So the same seed gives identical initial weights and an identical batch order, for every optimizer at the same batch size. Each run's config records a hash of its initial weights.

## D-010: Run identity and resumption (2026-11-27)
- Each run directory is named with a readable summary of the config plus an 8-character hash of the canonical config.
- Only experimental fields enter the hash. The device, stage name and logging settings do not.
- When several stages request an identical configuration, it runs only once.
- Completed runs are skipped.
- Incomplete runs resume from `experiments/checkpoints/<id>/last.pt`, which holds the model, optimizer and RNG state.
- Failed and diverged runs are kept.

## D-011: Numerical settings (2026-11-27)
- float32 only, with TF32 disabled.
- cuDNN benchmark mode is off and cuDNN deterministic mode is on.
- `torch.use_deterministic_algorithms(True)` is strict on CPU and warn-only on CUDA and MPS.
- On CUDA, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- ε = 1e-8 for all adaptive optimizers.

## D-012: Selection rules fixed in advance (2026-11-27)
- **(a) Best α for Stage D:** the β2 with the highest mean best-validation accuracy over 3 seeds. Candidates are RMSprop runs at batch size 128, lr 1e-3, constant learning rate.
- **(b) Tuned learning rate for X3:**
  - Pick the best seed-42 validation accuracy on the grid {1e-4, 1e-3, 1e-2}.
  - If the best value is at an edge of the grid, try one extra ×10 step in that direction.
  - Then run seeds 123 and 2026 at the chosen rate.
  - The same rule applies to every optimizer.
- **(c) Final model:** the 10-epoch configuration with all 3 seeds completed and the highest mean best-validation accuracy. A tie goes to the lower SD.
- **(d) Demo model:** the seed-42 best-validation checkpoint of the final configuration.
- The runner applies rules (a) and (b) automatically and logs them in `experiments/selections.json`.

## D-013: Test isolation (2026-11-27)
`results/summaries/model_selection.json` must be committed to git before `src/evaluate.py` touches the test set. The evaluation script checks this.

## D-014: Reporting rules (2026-11-27)
- Mean ± sample SD (ddof = 1) over 3 seeds, with each seed's value shown.
- A difference counts as "consistent" only if it has the same sign in all matched seeds.
- No p-values, because n = 3.
- Figures are saved as PNG and PDF, each with a sidecar CSV of the plotted data.
- Numbers in the report and slides come from generated LaTeX macros.

## D-015: Metrics and stability indicators (2026-11-27)
`docs/methodology.md` defines them, and that file is committed before any main run.

## D-017: LaTeX toolchain (2026-11-27)
- BasicTeX 2026 is installed. It lacks latexmk, algorithm2e and algorithmicx.
- The documents use only installed packages.
- They are built with `scripts/build_docs.sh`: pdflatex → bibtex → pdflatex × 2.
- Algorithms are written as numbered equations.

## D-018: No upstream code reuse (2026-11-27)
- The upstream repository has no license.
- It is cloned to `external/RMSprop-upstream` at commit d4eef8f (git-ignored) for reading and citation only.
- All project code is written independently, from the paper's equations and the PyTorch documentation.

## D-019: Local tool caches (2026-11-27)
`scripts/env.sh` points the pip, matplotlib and torch caches into `.cache/`, so all work stays inside the project folder.

## D-020: Paper files (2026-11-27)
- The camera-ready paper and its supplementary PDF were copied from the local Downloads folder into `references/`. That folder is git-ignored and not redistributed.
- SHA-256 of the paper: 5f794ffac5422299808f42e68e2164b1ba52da307104e1ee4c3216d01b49cc94
- SHA-256 of the supplementary: e6cbeee6c18d3fa3006b10ff71a8744be6e2df5bb2957ed01aea6004f2d1610d

## D-021: Device for the main experiments (2026-11-27, based on the benchmark)
- **Benchmark:** the local benchmark (`results/summaries/benchmark_local.md`) trained one full-data epoch per setting.
  - MPS: 1.8 s per epoch at batch size 32 and 1.4 s at batch size 128.
  - CPU: fastest with 4 threads, at 8.7 s and 7.2 s per epoch. 8 and 12 threads were slower.
- **MPS is reproducible.** Two identical one-epoch runs on MPS gave bitwise identical metrics, logs and weights. After one epoch, CPU and MPS probe losses differ by about 1e-3.
- **Device choice:** all main and extension runs use MPS. Results from different devices are never mixed in one comparison.
- **Projected time on MPS:** about 18 min for the core stages and about 49 min for all stages.

## D-022: Train locally instead of on Colab (2026-11-27). Supersedes D-002
- After the benchmark showed the whole plan takes under an hour on the Mac's GPU, we chose local training.
- Every stage runs on the Mac, so no results transfer or ingest step is needed.
- A Colab notebook stays an optional way to reproduce the runs on other hardware. It is not needed for the results.

## D-023: Learning-rate schedule labels and the X4 per-update arm (2026-11-27, before any X4 run)
- **What the paper says.** The code analysis (`docs/original_code_analysis.md` §10, N1–N2) found that the paper's mini-batch algorithms use a step size η_{k·n}, constant within each epoch (p. 3; supp. printed pp. 15–16 = PDF pp. 5–6). The per-update η1/√t appears only in the full-batch theorems.
- **Upstream schedule.** It has the same per-epoch 1/√k shape, delayed by one epoch.
- **Decisions:**
  - `iter_invsqrt` is relabelled "a per-update reading of η1/√t" with η1 = 1e-3.
  - X4 keeps its pre-registered run plan.
  - Because the per-update arm's average step is 18–32× smaller, its effect will be described mainly as a step-size scale effect, not as a schedule-shape effect.
  - No separate "Algorithm 1" arm is added, because with η1 calibrated to the base rate it would differ from the upstream schedule only by the one-epoch shift.
- **Naming.** `adam_b1zero` is called "paper-code style (Algorithm 2)": RMSprop with zero-initialized v and bias correction.

## D-024: Add a reproduction of the paper (2026-11-29)
- **Why.** The course also asks to "reproduce an existing paper and then perform additional analysis". The Fashion-MNIST study applies the paper to a new dataset but does not re-run the paper's own experiment.
- **What.** We add our Colab reproduction of the paper's Tables 2–3 (ResNet-18 on CIFAR-10) and its extension to CIFAR-100, trained with our separate Colab package (`reproduction/`). The run files, logs, code and notebooks are copied in unchanged, with SHA-256 checksums in `reproduction/MANIFEST.json`.
- **Setting.** The released-code setting on purpose: Adam with β1 = 0, lr 1e-3/√epoch, BatchNorm in evaluation mode, 1000-way output, no augmentation. 20 epochs instead of 100 (Colab time), so Table 3 (epoch 10) is compared directly and Table 2 only approximately.
- **Analysis.** `src/reproduction.py` makes the tables, figures and `repro_macros.tex`. The "threshold" uses the rule written in `reproduction/notes/registered_prediction.md` (smallest β2 reaching 90% of the row's best final training accuracy), applied to seed means.
- **Structure of the project.** Reproduction = CIFAR-10. Additional analysis = the CIFAR-100 prediction, and the Fashion-MNIST study (small CNN, 111 runs).

## D-025: Extra Colab runs: SGD momentum 0 and more seeds (2026-11-28)
- **SGD.** The first SGD runs used `train.py`'s default momentum of 0.9; the released code uses 0 (`docs/original_code_analysis.md`). We added SGD with momentum 0 (batch sizes 16 and 32, 10 epochs) in a separate folder, because run names do not include the momentum. Both are reported; only momentum 0 is compared with the paper.
- **Seeds.** Seed 0 alone is not enough near a threshold (the paper's own SD at batch size 8, β2 = 0.95 is 32 points). Seeds 1–2 were added for CIFAR-10 on both sides of the paper's jumps and of the 90% cutoff (8 settings); seed 1 for CIFAR-100 on both sides of its 90% cutoff (6 settings).
- **Correction before training.** The first list reused the CIFAR-10 settings for CIFAR-100, which put three CIFAR-100 runs far below the cutoff and missed the settings just above it. It was corrected before any of these runs started.
- **Same code.** The training code (now `src/cifar/`) was not changed; the notebooks only choose which runs to start.
