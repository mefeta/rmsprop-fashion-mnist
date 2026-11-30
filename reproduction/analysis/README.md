# Analysis of the reproduction runs (registered scoring script)

Produced by `src/cifar/analysis/tables.py` and `src/cifar/analysis/threshold.py`, the scoring scripts named in
`reproduction/notes/registered_prediction.md`, on the run files in this folder's parent:

- RMSprop runs: `reproduction/runs/main/*_rmsprop_*.jsonl` (49 runs: seed 0 on the full grid, seeds 1–2 / 1 beside each threshold)
- SGD runs: `reproduction/runs/sgd_momentum0/*.jsonl` (momentum 0, as in the released `cifar_resnet_SGD.py`).
  The first SGD runs (momentum 0.9, in `runs/main/`) are left out of these tables.

```bash
mkdir -p /tmp/score && cp reproduction/runs/main/*_rmsprop_*.jsonl reproduction/runs/sgd_momentum0/*.jsonl /tmp/score/
python src/cifar/analysis/tables.py    --results /tmp/score --figures reproduction/analysis/figures --epochs 20
python src/cifar/analysis/threshold.py --results /tmp/score --figures reproduction/analysis/figures --epochs 20
python src/cifar/toy/reddi.py --out reproduction/analysis/figures/fig1_phase_map.png --csv reproduction/analysis/tables/fig1_phase_map.csv
python src/cifar/toy/demo.py --no-show --out reproduction/analysis/figures/demo_trajectories.png
```

| File | Contents |
|---|---|
| `tables/table2_vs_paper.md` | Train/test accuracy per (batch, β2), mean ± sample SD (ddof = 1) over seeds, next to the paper's Table 2 |
| `tables/table3_vs_paper.md` | Epoch-10 accuracy, RMSprop (β2 = 0.99) vs SGD (momentum 0), next to the paper's Table 3 |
| `tables/thresholds.csv`, `tables/verdict.md` | β2 threshold per (dataset, batch) by the 90%-of-best rule, and the verdict on the CIFAR-100 prediction |
| `tables/summary_cifar10.csv`, `summary_cifar100.csv` | Per-setting means, sample SDs (0 for a single seed) and per-seed values |
| `figures/` | Phase transition, threshold vs batch size, heatmaps, the Reddi phase map (paper Fig. 1) and the live-demo trajectories |

Spreads are sample standard deviations (ddof = 1), the same convention as `src/reproduction.py` (changed on 2026-11-30; earlier versions of these files used the population SD). Means, thresholds and the verdict do not depend on it.
