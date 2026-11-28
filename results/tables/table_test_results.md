Test accuracy of the best-validation checkpoints (mean ± SD over seeds). The test set was used once, after the selection was committed.

| configuration (selected on validation data) | seeds | test accuracy (%) |
|---|---|---|
| selected: rmsprop b2=0.99 bs=32 lr=0.001 constant e=10 | 3 | 91.26 ± 0.17 |
| RMSprop β2=0.99, lr 1e-3 (= rmsprop_b2-0.99_bs128 tuned lr=0.001) | 3 | 91.02 ± 0.04 |
| Adam (0.9, 0.999), lr 1e-3 (= adam_b1-0.9-b2-0.999_bs128 tuned lr=0.001) | 3 | 90.68 ± 0.54 |
| SGD (momentum 0), lr 1e-3 | 3 | 74.79 ± 0.35 |
| Adam β1=0, β2=0.99, lr 1e-3 (= adam_b1zero_b2-0.99_bs128 tuned lr=0.001) | 3 | 90.88 ± 0.17 |
| sgd_m-0_bs128 tuned lr=0.1 | 3 | 89.97 ± 0.60 |
