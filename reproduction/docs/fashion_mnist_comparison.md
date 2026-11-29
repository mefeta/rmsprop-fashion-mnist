# Fashion-MNIST repo (mefeta/rmsprop-fashion-mnist) vs our CIFAR runs — checked 2026-11-28

Repo cloned to `rmsprop-fashion-mnist/` (full history, 28 commits, HEAD 83b2770). Separate project: same paper, Fashion-MNIST, small 2-conv CNN without BatchNorm, torch.optim.RMSprop (no bias correction), constant lr 1e-3, 10 epochs, 3 seeds, 111 runs on an M2 Pro.

## Integrity
- Their results: README β2 × batch table recomputes exactly from the raw summaries; summary.json matches metrics.csv for all 111 runs; no NaN; 7 "unstable" as stated.
- Their test set: selection committed 00:54:35, test evaluation 21 s later, test files touched by one commit only; prediction file recomputes 91.26%; train/val split disjoint (50k/10k), probe set inside train.
- Pre-registration: methodology committed 20:08:22, first run 20:08:30; labels amended at 20:13 while runs were going.
- Not re-executed (no PyTorch available here): these are consistency checks on the records.
- Ours: Efe ran byte-identical train.py/common.py/sweep.py; 29/29 runs, no extras; protocol fields constant; lr schedule and steps/epoch correct every epoch; no NaN; no restarts; logs match JSONL every epoch.

## Findings compared
- Agree: at batch 8, small β2 hurts and the change happens between 0.95 and 0.99 in both (and in the paper). β2 matters less as batch size grows.
- Differ: ours is a phase transition (CIFAR-10 bs 8: 10% → 97.7% train acc, one collapse); theirs is gradual (88.4 → 91.4% val acc, no collapse in 10 epochs). Different model, data and metric (best val acc vs final train acc).
- β2 = 0.999: slightly worse than 0.99 for them, best or tied for us. Likely the optimizer: torch RMSprop without bias correction takes very large first steps at 0.999 (their H4); we use Adam(β1 = 0), which bias-corrects.
- SGD: their SGD (momentum 0, lr 1e-3) is far behind (76% vs 92%), like the paper's Table 3; ours (momentum 0.9) nearly catches up. The paper's SGD gap may depend on momentum.
