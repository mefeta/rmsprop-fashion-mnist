# MLproj — Colab package

Everything Google Colab needs to run the RMSprop beta2 experiments.

```
MLproj/
  src/train.py        one training run (ResNet-18, RMSprop or SGD, CIFAR-10/100)
  src/common.py       shared helpers (train.py needs it)
  src/sweep.py        runs a whole grid, 3 at a time, skips finished runs
  notebooks/colab_sweep.ipynb   open this in Colab
  notes/registered_prediction.md   our CIFAR-100 prediction (keep it here before any CIFAR-100 run)
  results/            logs land here (one .jsonl per run)
```

## Setup (5 min)

1. Unzip and upload the whole `MLproj` folder to Google Drive so the path is **`My Drive/MLproj`** (keep the folder structure).
2. In Drive, open `MLproj/notebooks/colab_sweep.ipynb` → *Open with Google Colaboratory*.
3. **Runtime → Change runtime type → T4 GPU.**
4. Settings cell: leave `DATASETS = ["cifar10", "cifar100"]`. It runs the CIFAR-10 grid first (reproduction), then CIFAR-100 (new dataset).
5. **Run all.** The first time, `SMOKE = True` runs a ~10 min test and stops by itself. Check you see `on cuda`, falling loss and `[done]`. Send Taha the seconds/epoch from the full-epoch run.
6. Set `SMOKE = False` and **Run all** again to start the real grid.

Nothing to install: PyTorch is already on Colab and CIFAR downloads itself.

## While it runs

- Keep the Colab tab open and the laptop awake (plugged in; `caffeinate -d` on a Mac).
- If Colab disconnects: reconnect and **Run all** again. Finished runs are skipped and unfinished ones resume from their last epoch.
- The "Status table" cell shows every run so far.
- Share `MLproj/results/` with Taha (Viewer) so he can run the analysis on partial results during Saturday.
- Saturday evening: fill `CELLS` (second seeds on the cells next to each jump) and run that cell, then the SGD cell.
- Results final by **Sunday noon**.
- If it's clearly too slow for that, add Kaggle as a second GPU and split the grid with `SHARD = "0/2"` / `"1/2"`.

## Rules

- Don't edit `train.py` once runs have started. Both datasets must go through identical code.
- No AMP, no gradient clipping: both would hide the divergence we're measuring.
