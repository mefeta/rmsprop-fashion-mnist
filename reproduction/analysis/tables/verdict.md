# beta2 thresholds

**cifar10**
- bs 8 (n = 6250 minibatches): threshold in (0.95, 0.99], beta2* ≈ 0.9830
- bs 16 (n = 3125 minibatches): threshold in (0.95, 0.99], beta2* ≈ 0.9713
- bs 32 (n = 1563 minibatches): threshold in (0.9, 0.95], beta2* ≈ 0.9337
- fit: (1 - beta2*) ∝ n^-0.98  (theory's worst case: n^-3.5; trend predicted by Remark 2: negative slope)

**cifar100**
- bs 8 (n = 6250 minibatches): threshold in (0.95, 0.99], beta2* ≈ 0.9897
- bs 16 (n = 3125 minibatches): threshold in (0.95, 0.99], beta2* ≈ 0.9734
- bs 32 (n = 1563 minibatches): threshold in (0.9, 0.95], beta2* ≈ 0.9134
- fit: (1 - beta2*) ∝ n^-1.54  (theory's worst case: n^-3.5; trend predicted by Remark 2: negative slope)

## Registered prediction: CIFAR-100 needs a larger beta2 than CIFAR-10 at the same batch size

- bs 8: CIFAR-10 in (0.95, 0.99], beta2* ≈ 0.9830; CIFAR-100 in (0.95, 0.99], beta2* ≈ 0.9897 → CIFAR-100 threshold is **about the same**
- bs 16: CIFAR-10 in (0.95, 0.99], beta2* ≈ 0.9713; CIFAR-100 in (0.95, 0.99], beta2* ≈ 0.9734 → CIFAR-100 threshold is **about the same**
- bs 32: CIFAR-10 in (0.9, 0.95], beta2* ≈ 0.9337; CIFAR-100 in (0.9, 0.95], beta2* ≈ 0.9134 → CIFAR-100 threshold is **about the same**

**Verdict: prediction fails.** Thresholds match (or CIFAR-100 is lower): the effect looks n-driven. Report it as a negative result.
