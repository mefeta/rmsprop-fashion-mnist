# Team plan — Taha & Efe (FAST TRACK, due Tue Dec 1)

Protocol and gotchas come from [WORKPLAN.md](WORKPLAN.md) §3–4; how to run things is in [RUN.md](RUN.md).

**Split**
- **Efe = all GPU work on Colab.** Smoke test, both grids (CIFAR-10 first, then CIFAR-100), second seeds, SGD baselines, keeping the runs alive. Owns the "experiments" part of the talk.
- **Taha = everything else.** The paper's theory, the official code check, the toy demo (done), the analysis (scripts done, he runs them), and building/merging the deck. Owns the "theory + verdict" part of the talk.

No code needs writing anymore. What's left is running, reading, analysing, and presenting.

---

## 1. What we cut (one slide of deviations)

| Original plan | Fast track |
|---|---|
| 60–100 epochs | **20 epochs** (divergent runs are stuck at chance long before that; we compare diverge/converge, not final digits) |
| 2–3 seeds everywhere | **1 seed** for the grid, **2nd seed only on borderline cells** |
| Thm 4.1 rate check, Fig 2 loss surface, 100-ep anchor, JS-GAN | **dropped** |
| Written report | **slides only** (unless the course also wants one — check today) |
| SGD baseline (Table 3) | kept, last in the queue (2 short runs) |

## 2. The grids (all on Efe's Colab)

| | CIFAR-10 (reproduction, runs first) | CIFAR-100 (new dataset, runs second) |
|---|---|---|
| batch | 8, 16, 32 | 8, 16, 32 |
| beta2 | 0.8, 0.9, 0.95, 0.99 | 0.8, 0.9, 0.95, 0.99, 0.999 |
| runs | 12 + SGD bs 16/32 (10 ep) | 15 |
| 2nd seed | ~4 cells next to the thresholds | ~4 cells |

One notebook run does both grids in a row (`DATASETS = ["cifar10", "cifar100"]`). If the smoke test shows it won't finish by Sunday morning, Efe adds **Kaggle** as a second GPU (RUN.md step 4) and splits with `SHARD`.

**If behind on Saturday night, drop in this order:** CIFAR-100 bs 8 → second seeds → SGD. Never drop CIFAR-10 bs 8 (the paper's clearest divergence).

## 3. Schedule

| When | Efe (Colab) | Taha (no GPU) |
|---|---|---|
| **Fri Nov 27 (tonight)** | Unzip `MLproj_colab.zip` into `My Drive/MLproj`. Run the **smoke test** (SMOKE = True). Send Taha seconds/epoch + "3 at once" result. | Check the 3 official-code items (RUN.md step 2) on GitHub, so the freeze call is 5 min. Read §1, §4 (Thm 4.1, 4.2, 4.3, Cor 4.1, Remark 2). Run `src/toy/demo.py`. |
| **Sat Nov 28 morning** | **Call (20 min):** agree on the 3 items → freeze `train.py`. Prediction file is in Drive. Set SMOKE = False → **Run all** (both grids). Share `MLproj/results/` with Taha (Viewer). | Same call. Then start the deck: title, problem, theory slides, toy demo slide (Fig 1 + demo figure are ready in `figures/`). |
| **Sat (runs going)** | Keep the tab alive, re-run all after any disconnect. Read §5 + official `cifar_resnet.py`, and our `train.py`: you'll present the setup. Draft your slides: setup/protocol, quirks of the official code, deviations. | Midday + evening: download the partial results, run `tables.py` / `threshold.py` (RUN.md step 6) to catch problems early (e.g. nothing diverges, everything diverges). |
| **Sat evening** | **Call (30 min):** Taha explains the theory, Efe explains the setup/code. Pick borderline cells from the status table → fill `CELLS` → run overnight, then SGD. | Same call. |
| **Sun Nov 29** | Results final **by noon**. Send/sync the `results/` folder. Finish your slides. | Run the analysis on the final results. Make the results slides: Table 2 vs paper, heatmaps, phase transition, threshold vs batch, CIFAR-100 verdict. Merge the deck. |
| **Mon Nov 30** | **Evening: full timed dry run together.** Each asks the other 5 questions about the half he didn't do. | Record a backup video of the live demo. Same dry run. Test the demo on the presenting laptop. |
| **Tue Dec 1** | Present. | Present. |

## 4. Demo (~12–15 min)

| Segment | Who |
|---|---|
| Problem: Adam/RMSprop can diverge (Reddi 2018), yet everyone uses them | Taha |
| The paper's answer: Thm 4.1, Thm 4.3, Remark 2; why dropping bounded gradients matters | Taha |
| **Live:** Reddi toy, small beta2 diverges, large converges; then the Fig 1 phase map | Taha |
| Official code + our setup (quirks, deviations, how a run is classified as diverged) | Efe |
| CIFAR-10: our table next to the paper's, heatmap, SGD comparison | Efe |
| CIFAR-100: the registered prediction → results → verdict; threshold vs batch size | Taha |
| Limitations, Q&A | both |

## 5. Done means

**Efe:** smoke test passed; both grids + 2nd seeds + SGD finished and in one `results/` folder by Sunday noon; your slides; can explain `train.py` line by line.
**Taha:** official-code check done before the freeze; analysis outputs + all result figures; deck merged; live demo tested + backup video.
**Both:** can explain every slide, including the other person's.
