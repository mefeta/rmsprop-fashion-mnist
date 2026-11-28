Paired differences RMSprop − Adam(β1 = 0) at batch size 128, lr 1e-3 (matched seeds: same initial weights and batch order).

| β2 | matched seeds | Δ best val acc (pp) | consistent (acc) | Δ final train loss | consistent (loss) | Δ early spike ratio |
|---|---|---|---|---|---|---|
| 0.8 | 3 | 0.05 ± 0.15 | no | 0.001 ± 0.000 | a > b | 0.00 ± 0.00 |
| 0.9 | 3 | -0.14 ± 0.07 | a < b | 0.005 ± 0.002 | a > b | 0.00 ± 0.00 |
| 0.95 | 3 | 0.08 ± 0.34 | no | 0.007 ± 0.005 | a > b | 0.00 ± 0.00 |
| 0.99 | 3 | 0.05 ± 0.21 | no | 0.007 ± 0.001 | a > b | 0.00 ± 0.00 |
| 0.999 | 3 | -0.50 ± 0.35 | a < b | 0.028 ± 0.010 | a > b | 0.00 ± 0.00 |
