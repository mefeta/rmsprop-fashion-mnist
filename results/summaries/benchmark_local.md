# Benchmark `local` (2026-11-28T00:57:20+00:00)

Machine: macOS-15.7.3-arm64-arm-64bit-Mach-O, torch 2.15.0.
Each measurement: RMSprop (beta2 = 0.99, lr 1e-3, seed 42) on the full 50,000-image training split.

| device | threads | batch size | s / epoch (train) | ms / step | s / evaluation | val acc | peak memory |
|---|---|---|---|---|---|---|---|
| cpu | 4 | 32 | 8.7 | 5.58 | 1.84 | 0.8837 | 1186 MB process RSS |
| cpu | 4 | 128 | 7.2 | 18.35 | 1.73 | 0.8569 | 1258 MB process RSS |
| cpu | 8 | 32 | 12.9 | 8.24 | 1.79 | 0.8837 | 1260 MB process RSS |
| cpu | 8 | 128 | 9.4 | 24.01 | 1.79 | 0.8569 | 1260 MB process RSS |
| cpu | 12 | 32 | 15.7 | 10.03 | 2.16 | 0.8837 | 1260 MB process RSS |
| cpu | 12 | 128 | 11.9 | 30.55 | 2.25 | 0.8569 | 1260 MB process RSS |
| mps | 8 | 32 | 1.8 | 1.16 | 0.43 | 0.8848 | 1123 MB MPS driver |
| mps | 8 | 128 | 1.4 | 3.48 | 0.26 | 0.8574 | 1131 MB MPS driver |

## Projected wall-clock time of the plan (upper bounds of the run counts)

| device | threads | core stages C+D+E | all stages incl. extensions |
|---|---|---|---|
| cpu | 4 | 91 min | 245 min |
| cpu | 8 | 116 min | 326 min |
| cpu | 12 | 145 min | 402 min |
| mps | 8 | 18 min | 49 min |

## CPU vs MPS agreement after the same training (same seed, same batches)

- batch size 32: |probe loss difference| = 7.65e-04, validation accuracy 0.8837 (CPU) vs 0.8848 (MPS)
- batch size 128: |probe loss difference| = 1.75e-03, validation accuracy 0.8569 (CPU) vs 0.8574 (MPS)

Batch size 8 (extension X2) is extrapolated from the measured batch sizes. These are
planning estimates, not experiment results.
