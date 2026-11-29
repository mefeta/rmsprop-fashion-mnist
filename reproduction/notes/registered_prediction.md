# Registered prediction (written 2026-11-27, before any CIFAR training run)

> At the same batch size, CIFAR-100 needs a larger `beta2` than CIFAR-10. A 100-way problem gives a noisier minibatch gradient relative to the mean (bigger `D0/D1`), so the sufficient condition on `1-beta2` in Thm 4.3 tightens. Cells that pass on CIFAR-10 (bs=32, `beta2=0.9`) should fail on CIFAR-100, and the batch-size trend survives: the threshold moves toward 1 as the batch shrinks.

**How it's scored** (`src/analysis/threshold.py`): per batch size, the threshold is where mean train accuracy reaches 90% of the best cell in that row (the rule that reproduces the paper's own reading of Table 2). "Holds" = CIFAR-100 threshold higher at every batch size; "partly" = higher at some, never lower; otherwise "fails".

**If it fails:** the effect is driven by the number of minibatches `n`, not by gradient noise. Report it as a negative result with the same care.

Commit this file before launching the CIFAR-100 grid, so the git timestamp proves it came first.
