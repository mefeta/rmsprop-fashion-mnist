# How to run everything

Code is done and checked, except training itself (no PyTorch was available where it was written), so **step 1 is a smoke test on Colab.** All training runs on Colab (and optionally Kaggle), not on our laptops.

```
src/train.py            one training run (ResNet-18, RMSprop or SGD, CIFAR-10/100)
src/sweep.py            runs a grid of train.py jobs, several at once, skips finished ones
src/common.py           shared: file names, "diverged" rule, paper numbers
src/toy/reddi.py        Fig 1 phase map (done: figures/fig1_phase_map.png)
src/toy/demo.py         live demo for the talk (done: figures/demo_trajectories.png)
src/analysis/tables.py      Table 2/3 next to the paper + heatmaps
src/analysis/threshold.py   beta2* per batch size, CIFAR-10 vs CIFAR-100 verdict
notebooks/colab_sweep.ipynb Colab/Kaggle runner
notes/registered_prediction.md   the CIFAR-100 prediction (commit before CIFAR-100 runs)
```

---

## Step 1 — Efe, tonight: put the code in Drive + smoke test on Colab (~20 min)

1. Unzip `MLproj_colab.zip` (from Taha) and upload the `MLproj` folder to Google Drive as `My Drive/MLproj`.
2. Open `MLproj/notebooks/colab_sweep.ipynb` from Drive with Colab. Runtime → Change runtime type → **T4 GPU**.
3. Leave `SMOKE = True` (it's the default) and press **Run all**. It stops by itself after the smoke test.
4. Check: `[start] ... on cuda`, loss falling from ~6.9, train acc above chance, `[done]` for every run. The full-epoch line tells you seconds per epoch at bs 32; the last command shows whether 3 runs at once fit and how much each slows down.
5. Send Taha the seconds/epoch and whether 3-at-once fit. If anything crashes, send him the error.

Your laptop does no computing, but **keep it awake with the Colab tab open** while runs go (plugged in, lid open, or `caffeinate -d` in Terminal). Free Colab drops the runtime if the tab goes idle too long.

**Toy demo on the presenting laptop** (no PyTorch needed):
```bash
cd ~/okul/MLproj
python3 -m pip install numpy matplotlib
python3 src/toy/demo.py
python3 src/toy/demo.py --C 20 --beta2 0.9 0.99 0.999
```

## Step 2 — Saturday morning call: check 3 things in the official code, then freeze

Open https://github.com/soundsinteresting/RMSprop/blob/master/cifar_resnet.py and `cifar_resnet_SGD.py` together:

1. **BatchNorm mode.** The official script calls `net.eval()` right after building the net. Search for `net.train()`. If it's never called, keep our default `--bn eval`. If it is called before training, switch the default in `train.py` to `--bn train`.
2. **Output head.** Do they replace `net.fc`? If not, keep `--head official1000`. If they do, use `--head classes`.
3. **SGD learning rate / momentum** in `cifar_resnet_SGD.py`. Our defaults are lr 1e-3, momentum 0.9; change `--lr` / `--momentum` in the SGD cell if theirs differ.

Whatever you decide, both datasets must use the same settings. After this, no more changes to `train.py`.

## Step 3 — Share results with Taha

Efe: in Drive, share `MLproj/results/` with Taha (Viewer). Taha downloads it whenever he wants to run the analysis.
`notes/registered_prediction.md` must be in Efe's `MLproj` folder **before** CIFAR-100 starts (it's in the zip, so it already is).

## Step 4 — Launch the grids (Saturday morning)

**Colab** (Efe):
1. Open `MLproj/notebooks/colab_sweep.ipynb` from Drive with Colab.
2. Runtime → Change runtime type → **T4 GPU**.
3. Settings cell: `DATASETS = ["cifar10", "cifar100"]` (default; CIFAR-10 runs first). Leave `SHARD = "0/1"` if this is your only GPU. In the smoke-test cell set `SMOKE = False`.
4. Runtime → **Run all**. Keep the tab open.
5. If it disconnects: reconnect, Run all again. Finished runs are skipped, unfinished ones resume from their last epoch.

**Kaggle as a second GPU** (optional, doubles speed):
1. kaggle.com → Create → New Notebook → File → Import notebook → upload `colab_sweep.ipynb`.
2. Settings: Accelerator **GPU T4 x2**, Internet **on** (needs phone verification).
3. Upload the `src` folder as a Kaggle Dataset named `mlproj-src` (Add data → Upload), so it appears at `/kaggle/input/mlproj-src/src`. Set `KAGGLE_CODE_DATASET = "/kaggle/input/mlproj-src"` in settings.
4. Use `SHARD = "1/2"` on Kaggle and change Colab to `SHARD = "0/2"`. Each GPU then does half of the grid.
5. At the end run the last cell, download the zip from the Output tab, and copy the `.jsonl` files into `MLproj/results/` on Drive.

**How long:** use the smoke-test epoch time. bs 16 is about 2x bs 32, bs 8 about 4x. Runs that diverge stop early (NaN, or 6 epochs at chance).

## Step 5 — Saturday evening: second seeds on the borderline cells

The status-table cell prints every run. For each dataset and batch size find where accuracy jumps, and put the cell just below and just above the jump in `CELLS` (e.g. `"8:0.95,8:0.99,16:0.9,16:0.95"`). Run that cell overnight, then the SGD cell (Table 3).

## Step 6 — Taha: analysis (laptop, no GPU; `pip install numpy matplotlib`)

Download Efe's `results/` folder into `~/okul/MLproj/results/`, then:
```bash
python src/analysis/tables.py    --results results --epochs 20
python src/analysis/threshold.py --results results --epochs 20
```
You get `results/table2_vs_paper.md`, `table3_vs_paper.md`, `thresholds.csv`, `verdict.md` and `figures/heatmap_*.png`, `phase_transition.png`, `threshold_vs_batch.png`. Those plus `fig1_phase_map.png` and `demo_trajectories.png` are the result slides.

---

## Things to say in the talk (and be ready for questions)

- Table 2 is labelled "Adam" but uses beta1 = 0, so it's RMSprop.
- The official code decays lr per epoch (`lr0/sqrt(1+epoch)`); the paper says per iteration (`1/sqrt(t)`). We follow the code.
- The official code puts BatchNorm in eval mode before training (whatever you found in step 2).
- ImageNet-style ResNet-18 (7x7 stem) on 32x32 images, as in their code.
- The paper's text says "batch size 16" twice in §5; the second one means 32.
- Deviations: 20 epochs instead of 100, 1–2 seeds instead of 3, different GPU. Compare where the jump is, not exact digits.
- The threshold rule (90% of the row's best accuracy) gives exactly the paper's brackets when applied to the paper's own Table 2.
- fp32, no AMP, no gradient clipping: both would hide divergence.
