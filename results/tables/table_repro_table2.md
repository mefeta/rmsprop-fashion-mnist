CIFAR-10, ResNet-18, final training accuracy (%): ours after 20 epochs (mean ± SD, seeds in brackets) vs the paper's Table 2 after 100 epochs.

| Batch size | Source | β2 = 0.8 | β2 = 0.9 | β2 = 0.95 | β2 = 0.99 |
|---|---|---|---|---|---|
| 8 | ours, 20 epochs | 10.00 (1) | 60.08 (1) | 67.89 ± 2.14 (3) | 97.50 ± 0.53 (3) |
| 8 | paper, 100 epochs | 10.00 | 10.00 | 44.53 | 99.74 |
| 16 | ours, 20 epochs | 61.86 (1) | 61.92 ± 7.58 (3) | 83.90 ± 2.21 (3) | 99.01 ± 0.20 (3) |
| 16 | paper, 100 epochs | 28.70 | 67.27 | 96.38 | 99.75 |
| 32 | ours, 20 epochs | 63.21 ± 1.98 (3) | 81.03 ± 1.14 (3) | 95.77 ± 2.24 (3) | 99.74 (1) |
| 32 | paper, 100 epochs | 66.93 | 96.72 | 99.17 | 99.80 |
