CIFAR-10, ResNet-18, accuracy (%) after 10 epochs: ours (mean ± SD over seeds) vs the paper's Table 3.

| Optimizer | Batch size | Seeds | Train acc. (ours) | Test acc. (ours) | Train acc. (paper) | Test acc. (paper) |
|---|---|---|---|---|---|---|
| RMSprop (Adam, β1 = 0), β2 = 0.99 | 16 | 3 | 95.86 ± 0.25 | 69.95 ± 0.36 | 95.41 | 70.02 |
| RMSprop (Adam, β1 = 0), β2 = 0.99 | 32 | 1 | 97.71 | 70.09 | 97.92 | 70.44 |
| SGD, momentum 0 (as in the released code) | 16 | 1 | 63.87 | 61.24 | 65.89 | 62.62 |
| SGD, momentum 0 (as in the released code) | 32 | 1 | 55.13 | 54.11 | 57.87 | 56.18 |
| SGD, momentum 0.9 (first runs) | 16 | 1 | 91.47 | 70.82 | — | — |
| SGD, momentum 0.9 (first runs) | 32 | 1 | 83.33 | 69.51 | — | — |
