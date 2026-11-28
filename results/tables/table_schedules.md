Learning-rate schedules at batch size 128, base lr 1e-3, 10 epochs (extension X4). The per-update schedule has an 18-32x smaller average step (D-023).

| optimizer | β2 | schedule | best val acc (%) | final train loss | max loss spike | notes |
|---|---|---|---|---|---|---|
| Adam β1=0 | 0.9 | constant | 91.59 ± 0.25 | 0.158 ± 0.002 | 1.09 ± 0.01 | — |
| Adam β1=0 | 0.9 | per-epoch 1/√e (original code) | 91.64 ± 0.17 | 0.176 ± 0.003 | 1.04 ± 0.01 | — |
| Adam β1=0 | 0.99 | constant | 91.61 ± 0.15 | 0.156 ± 0.001 | 1.08 ± 0.02 | — |
| Adam β1=0 | 0.99 | per-epoch 1/√e (original code) | 91.62 ± 0.16 | 0.176 ± 0.002 | 1.04 ± 0.01 | — |
| RMSprop | 0.9 | constant | 91.45 ± 0.20 | 0.163 ± 0.001 | 1.09 ± 0.12 | — |
| RMSprop | 0.9 | per-update 1/√t | 84.55 ± 0.09 | 0.442 ± 0.005 | 1.00 ± 0.00 | — |
| RMSprop | 0.9 | per-epoch 1/√e (original code) | 91.60 ± 0.19 | 0.180 ± 0.002 | 1.03 ± 0.03 | — |
| RMSprop | 0.99 | constant | 91.66 ± 0.20 | 0.163 ± 0.000 | 1.13 ± 0.12 | — |
| RMSprop | 0.99 | per-update 1/√t | 85.03 ± 0.15 | 0.428 ± 0.008 | 1.00 ± 0.00 | — |
| RMSprop | 0.99 | per-epoch 1/√e (original code) | 91.61 ± 0.15 | 0.182 ± 0.001 | 1.03 ± 0.02 | — |
