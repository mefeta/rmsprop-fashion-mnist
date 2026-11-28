Same learning-rate tuning budget for every optimizer (extension X3, batch size 128): grid with seed 42, then 3 seeds at the chosen rate.

| optimizer | seed-42 grid (best val acc %) | chosen lr | fixed lr 1e-3 (%) | tuned lr (%) | chosen lr at grid edge |
|---|---|---|---|---|---|
| RMSprop β2=0.99 | 0.0001: 88.06, 0.001: 91.43, 0.01: 89.12 | 0.001 | 91.66 ± 0.20 | 91.66 ± 0.20 | no |
| Adam (0.9, 0.999) | 0.0001: 88.05, 0.001: 91.54, 0.01: 90.01 | 0.001 | 91.49 ± 0.16 | 91.49 ± 0.16 | no |
| SGD (momentum 0) | 0.0001: 28.60, 0.001: 76.82, 0.01: 86.97, 0.1: 91.23 | 0.1 | 76.25 ± 0.49 | 90.94 ± 0.49 | yes |
| Adam β1=0, β2=0.99 | 0.0001: 87.84, 0.001: 91.53, 0.01: 89.74 | 0.001 | 91.61 ± 0.15 | 91.61 ± 0.15 | no |
