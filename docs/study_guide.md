# Study guide: RMSprop β2 on Fashion-MNIST

*For Mustafa Efe Arslan and Taha Yagız Yılmaz. Use this guide to learn the ideas, the code and the results of the project, and to prepare for the instructor's questions.*

## Contents
1. How to use this guide
2. Concepts in plain language
3. The key technical point: torch RMSprop, Adam with β1 = 0, and the paper's algorithms
4. Every equation used in the slides
5. Guide to the code
6. Instructor questions and answers (6A general, 6B our code, 6C our results, 6D the reproduction)
7. Before-submission checklist

---

## 1. How to use this guide

### 1.1 Suggested plan
| Step | Read | Goal |
|---|---|---|
| 1 | §1.4, §1.5 and §2 | Explain every concept in your own words. |
| 2 | §3 and §4 | Write every equation on the board and explain every symbol. |
| 3 | §5, with the code open | Find each function in the code and say what it does. |
| 4 | §6 | Answer each question aloud without reading, then check your answer. Practise in pairs: one person asks, the other answers. |
| 5 | §7 | Do every item before you submit. |

### 1.2 Where the numbers come from
- Every number about our results is copied from a generated file, named in square brackets:
  - `[table_rmsprop_beta2_batch]` means `results/tables/table_rmsprop_beta2_batch.md`.
    The `.csv` and `.tex` files hold the same numbers.
  - "results_analysis §2" means Section 2 of `docs/results_analysis.md`.
- The report and the slides take their numbers from `results/tables/macros.tex`.
- Other sources used for this guide: `docs/methodology.md`, `docs/paper_analysis.md`, `docs/original_code_analysis.md`, `DECISIONS.md`, all of `src/`, `demo/app.py`, `tests/` and `configs/`.
- **Never quote a result from memory, and do not round it differently.** If the tables are regenerated, check every number again.
- "91.86 ± 0.34" always means mean ± sample standard deviation over 3 seeds.
- Small worked examples with invented numbers are marked **toy example**.
  They are not results.

### 1.3 Three kinds of statement
Keep these apart, in the guide and in your answers.
- **Observation:** what we measured.
  Example: "at batch size 8 with β2 = 0.8, the training loss rises after epoch 2."
- **Possible explanation:** a reason that fits the observation but was not tested.
  Say "possibly" or "this is consistent with".
- **Mathematics:** true for the formulas, whatever the experiments show.
  Example: "the first step of torch RMSprop is about $\eta/\sqrt{1-\beta_2}$."

### 1.4 Symbols
| Symbol | Meaning | Name in PyTorch or in our code |
|---|---|---|
| $w$ (the paper writes $x$) | all weights of the network | `model.parameters()` |
| $t$ | update counter; $t=1$ is the first optimizer step | `step` in `src/train.py` |
| $g_t$ | mini-batch gradient used at update $t$ | `p.grad` |
| $\eta$ | learning rate (step size) | `lr` |
| $\beta_2$ | weight of the moving average of squared gradients | `alpha` in `torch.optim.RMSprop`; `betas[1]` in Adam; `beta2` in our configs |
| $\beta_1$ | weight of the moving average of gradients (Adam's momentum) | `betas[0]` |
| $v_t$ | moving average of squared gradients ("second moment") | `square_avg` (RMSprop), `exp_avg_sq` (Adam) |
| $m_t$ | moving average of gradients ("first moment") | `exp_avg` (Adam) |
| $\epsilon$ | small constant in the denominator; $10^{-8}$ in all our runs | `eps` |
| $B$ | batch size | `batch_size` |
| $N$ | number of training images, 50,000 | `n_train` |
| $n$ | updates (mini-batches) per epoch, $n=\lceil N/B\rceil$ | `steps_per_epoch` |
| $e$, $k$ | epoch index counted from 0 (our code) or from 1 (the paper) | `epoch` |

All squares, square roots and divisions of vectors are taken **element by element**.
So every weight has its own $v$ and its own effective step size.

### 1.5 The project in ten sentences
1. Shi, Li, Hong & Sun (ICLR 2021) prove that RMSprop with β2 close enough to 1 does not diverge, and they conjecture that a practical critical β2 exists (`docs/paper_analysis.md` §2, §8).
2. Their CIFAR-10 experiment (Table 2) shows a β2 value above which training suddenly works, and this value moves toward 1 when the batch size gets smaller.
3. We apply this experimental idea to **Fashion-MNIST**, which the paper did not use, with a small CNN of 105,866 parameters.
4. The main grid is torch RMSprop with β2 ∈ {0.8, 0.9, 0.95, 0.99, 0.999} and batch size ∈ {8, 32, 128}, learning rate $10^{-3}$, 10 epochs and 3 seeds.
5. Further stages compare Adam, SGD and the "paper-code style" Adam with β1 = 0, sweep and tune the learning rate, try schedules, and train longer (stages D and E, extensions X1–X5).
6. All 111 runs completed on one Apple GPU (MPS), and none diverged (results_analysis §0–1).
7. The clearest finding: **β2 matters more when batches are smaller** (results_analysis §2–3).
8. The β2 intervals where the behaviour changes are the same as in the paper's Table 2, but on our task a small β2 makes training worse, not a total failure (results_analysis §9).
9. The configuration chosen on validation data (RMSprop, β2 = 0.99, batch size 32, lr $10^{-3}$) reaches 91.26 ± 0.17% test accuracy `[table_test_results]`.
10. All results are finite-time, empirical measurements.
    They cannot prove or disprove the paper's convergence theorems.

**The reproduction part, in five sentences** (results_analysis §13, `reproduction/README.md`):
1. We re-ran the paper's own experiment, ResNet-18 on CIFAR-10, in the setting of its released code (Adam with β1 = 0, lr 1e-3/√epoch, BatchNorm kept in eval mode), for 20 epochs instead of 100 (53 runs on Colab).
2. The epoch-10 accuracies match the paper's Table 3: RMSprop β2 = 0.99 at batch size 16 reaches 95.86 ± 0.25% train / 69.95 ± 0.36% test (paper 95.41 / 70.02) `[table_repro_table3]`.
3. Batch size 8 with β2 = 0.8 collapses to chance (10%), and the β2 threshold moves toward 1 as the batch shrinks: 0.95 (bs 32), 0.99 (bs 16), 0.99 (bs 8) `[table_repro_thresholds]`.
4. SGD only matches the paper with momentum 0, as in the released code; with momentum 0.9 it is far better than the paper's SGD.
5. Our prediction that CIFAR-100 needs a larger β2 than CIFAR-10 is not supported: with seed means, the thresholds are the same at every batch size.

---

## 2. Concepts in plain language

Each concept has a short definition, an equation, a tiny example where it helps, and **Where in our project** (file: function).

### 2.1 Gradient descent
- **Definition.** The loss $L(w)$ is one number that says how wrong the model is on the training data.
  The gradient $\nabla L(w)$ is the vector of partial derivatives; it points in the direction in which the loss grows fastest.
  Gradient descent takes a small step in the opposite direction.
- **Equation.** $$w_{t+1}=w_t-\eta\,\nabla L(w_t)$$
- **Toy example.** $L(w)=w^2$, so $\nabla L(w)=2w$.
  Start at $w_0=3$ with $\eta=0.1$: $w_1=3-0.1\cdot6=2.4$, then $w_2=2.4-0.1\cdot4.8=1.92$.
  The weight moves toward the minimum at 0.
  With $\eta=1.1$ instead, $w_1=3-6.6=-3.6$ and $w_2=-3.6+7.92=4.32$: every step overshoots, $\lvert w\rvert$ grows, and the method diverges.
  So the learning rate must not be too large.
- **Where in our project.** We never train with full-batch gradient descent, because a gradient over 50,000 images for every step would be slow.
  But after every epoch we *measure* the full-batch gradient on a fixed set of 10,000 training images: `src/metrics.py: probe_metrics`.
  The paper's Theorem 4.1 is about full-batch RMSprop.

### 2.2 Stochastic gradient descent (SGD)
- **Definition.** SGD replaces the full gradient with the gradient of a small random **mini-batch**.
  This gradient is noisy, but on average it points in the right direction (it is an unbiased estimate).
  We use **random reshuffling**: every epoch visits all 50,000 training images exactly once, in a new random order.
- **Equation.** $$g_t=\frac{1}{B}\sum_{i\in\text{batch}_t}\nabla\ell_i(w_t),\qquad w_{t+1}=w_t-\eta\,g_t$$ where $\ell_i$ is the loss of image $i$.
- **Toy example.** If the per-image gradients were independent, averaging $B$ of them would shrink the noise by a factor $\sqrt B$.
  Batch size 128 against 8: $\sqrt{128/8}=4$, so about 4 times less noise per update, but 16 times fewer updates per epoch.
- **Where in our project.** `src/optimizers.py: build_optimizer` (name `sgd`: `torch.optim.SGD` with momentum 0 and weight decay 0); the update loop in `src/train.py: run_training`; the batches come from `src/data.py: EpochBatcher`.
  SGD appears in `configs/optimizer_comparison.yaml` and `configs/ext_x3_tuned_lr.yaml`.

### 2.3 Momentum
- **Definition.** Momentum keeps a running sum of past gradients and moves along it.
  Directions that stay the same build up speed; directions that keep changing sign cancel out.
- **Equation** (PyTorch's SGD form): $$b_t=\mu\,b_{t-1}+g_t,\qquad w_{t+1}=w_t-\eta\,b_t$$ Adam uses an averaged form, $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$.
- **Toy example.** $\mu=0.9$ and a constant gradient of 1: $b_1=1$, $b_2=1.9$, $b_3=2.71$, … The sum approaches $1/(1-\mu)=10$, so in a steady direction the step becomes up to 10 times larger.
- **Where in our project.** Mostly *not* used, on purpose.
  Our SGD has momentum 0, and torch RMSprop has `momentum=0` (`src/optimizers.py: build_optimizer`).
  The only momentum in our experiments is β1 = 0.9 in the standard Adam baseline.
  Adam with β1 = 0 has none: its $m_t$ equals $g_t$ exactly.

### 2.4 Adaptive learning rates
- **Definition.** Gradients of different weights can have very different sizes.
  One global learning rate is then too large for some weights and too small for others.
  An adaptive method divides each weight's gradient by a running estimate of that weight's typical gradient size, so every weight gets its own effective step size.
- **Equation.** Effective step size of weight $j$: $\eta/(\sqrt{v_{t,j}}+\epsilon)$.
- **Toy example.** Weight A has gradient 100 and weight B has gradient 0.01; $\eta=0.001$.
  SGD moves A by 0.1 and B by 0.00001, a factor of 10,000 apart.
  RMSprop with $v\approx g^2$ moves both by about 0.001.
  Also, if the whole loss is multiplied by a constant $c$, then $g$ and $\sqrt v$ are both multiplied by $c$, so the step does not change (when ε is negligible).
- **Where in our project.** The `denom` line in `src/manual_rmsprop.py: ManualRMSprop.step`; torch RMSprop and Adam through `src/optimizers.py: build_optimizer`.

### 2.5 RMSprop
- **Definition.** RMSprop (Tieleman & Hinton, 2012) keeps an exponential moving average $v$ of each weight's squared gradient and divides the gradient by $\sqrt v$.
- **Equation** (`torch.optim.RMSprop` with momentum 0, `centered=False`):
  $$v_0=0,\qquad v_t=\beta_2\,v_{t-1}+(1-\beta_2)\,g_t^2,\qquad w_t=w_{t-1}-\frac{\eta}{\sqrt{v_t}+\epsilon}\,g_t$$
- **Toy example.** $\beta_2=0.9$, $\eta=0.01$, $g_1=2$: $v_1=0.1\cdot4=0.4$, $\sqrt{v_1}=0.632$, and the step is $0.01\cdot2/0.632=0.0316$, which is $3.16\,\eta$.
  Next, $g_2=1$: $v_2=0.9\cdot0.4+0.1\cdot1=0.46$, $\sqrt{v_2}=0.678$, and the step is $0.01/0.678=0.0147$.
- **Where in our project.** `src/optimizers.py: build_optimizer` (name `rmsprop`, `alpha=beta2`, `eps=1e-8`); `src/manual_rmsprop.py: ManualRMSprop` (an educational copy, used only in tests); `configs/main_experiments.yaml`, `configs/ext_x2_small_batch.yaml` and others.
- **Careful with names.** PyTorch calls β2 `alpha`.
  Some books use α for the learning rate, and the Adam paper calls the step size α.
  In this project, `alpha` always means β2.

### 2.6 Adam
- **Definition.** Adam (Kingma & Ba, 2015) combines RMSprop's $v$ with momentum $m$, and corrects both for starting at zero ("bias correction").
- **Equation.**
  $$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\quad \hat m_t=\frac{m_t}{1-\beta_1^{\,t}},\quad \hat v_t=\frac{v_t}{1-\beta_2^{\,t}},\quad w_t=w_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$
  The usual defaults are $\eta=10^{-3}$, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$.
- **Toy example.** At $t=1$: $\hat m_1=g_1$ and $\hat v_1=g_1^2$, so the first step is $\eta\,g_1/(\lvert g_1\rvert+\epsilon)\approx\eta\cdot\text{sign}(g_1)$, exactly the learning rate in size.
- **Where in our project.** `src/optimizers.py: build_optimizer`, names `adam` (β1 = 0.9, β2 = 0.999) and `adam_b1zero` (β1 = 0, β2 from the config).
  Configs: `optimizer_comparison.yaml`, `ext_x1_rq5_sweep.yaml`, `ext_x3_tuned_lr.yaml`, `ext_x4_schedules.yaml`.

### 2.7 β2 and gradient history
- **Definition.** β2 decides how much of the past is inside $v$.
  If we write out the recursion, every old squared gradient keeps a weight that shrinks geometrically with its age.
- **Equation.**
  $$v_t=\beta_2^{\,t}v_0+\sum_{k=0}^{t-1}\underbrace{(1-\beta_2)\,\beta_2^{\,k}}_{\text{weight}}\,g_{t-k}^2,\qquad \text{memory}\approx\frac{1}{1-\beta_2}\ \text{updates}$$
  - The squared gradient from $k$ updates ago has weight $(1-\beta_2)\beta_2^{\,k}$.
    The newest one ($k=0$) has weight $1-\beta_2$.
  - The weights add up to $1-\beta_2^{\,t}$, which tends to 1.
  - The average age of the weights is $\beta_2/(1-\beta_2)\approx1/(1-\beta_2)$, and the last $1/(1-\beta_2)$ updates carry about 63% of the total weight.
    That is why we call $1/(1-\beta_2)$ the **memory**.
- **Example** (mathematics; "images" = memory × batch size; epochs at batch size 128, where $n=391$):

| β2 | weights for $k=0,1,2$ | memory (updates) | memory in images, bs 8 / bs 128 | memory in epochs, bs 128 |
|---|---|---|---|---|
| 0.8 | 0.2, 0.16, 0.128 | 5 | 40 / 640 | 0.013 |
| 0.9 | 0.1, 0.09, 0.081 | 10 | 80 / 1,280 | 0.026 |
| 0.95 | 0.05, 0.0475, 0.045 | 20 | 160 / 2,560 | 0.051 |
| 0.99 | 0.01, 0.0099, 0.0098 | 100 | 800 / 12,800 | 0.26 |
| 0.999 | 0.001, 0.000999, 0.000998 | 1,000 | 8,000 / 128,000 | 2.56 |

- **Intuition.**
  - **Small β2:** $v$ follows the last few mini-batches, so the step sizes jump with the mini-batch noise.
    In the extreme β2 = 0 (and ε = 0), every weight moves by exactly η in the direction of the sign of its gradient ("signSGD"), and the size information is lost (`docs/paper_analysis.md` §4.3).
  - **Large β2:** $v$ changes slowly, so each weight's step size is almost constant over a short period.
    RMSprop then behaves like SGD with a per-weight learning rate.
- **Where in our project.** `alpha=cfg["beta2"]` in `src/optimizers.py: build_optimizer`; the β2 grids in `configs/*.yaml`; the dashboard section "B.
  RMSprop and β2" (`demo/app.py: rmsprop_section`) and figure 18 (`src/plotting.py: figure_ema_illustration`).
  Both are **mathematical illustrations, not experimental data**.

### 2.8 Learning rate, batch size, epochs and optimizer steps
- **Learning rate η** scales every step. Too small is slow; too large is unstable.
  In our sweep (RMSprop, batch size 128), lr $10^{-4}$ reached only 87.39–87.61% best validation accuracy in 10 epochs, $10^{-3}$ was best (91.45–91.66%), and $10^{-2}$ was worse and had larger loss spikes (89.57–89.77%) `[table_lr_sweep]`.
- **Batch size $B$** is the number of images per update.
  Smaller batches give more updates per epoch and noisier gradients.
- **Epoch vs optimizer step.** An epoch is one pass over all 50,000 training images.
  An optimizer step (update) is one call of `optimizer.step()`.
- **Equation.** $$n=\left\lceil\frac{N}{B}\right\rceil,\qquad N=50{,}000$$
  - $B=8$: 6,250 updates per epoch.
  - $B=32$: 1,563 updates per epoch; the last batch has only 16 images.
  - $B=128$: 391 updates per epoch; the last batch has 80 images.
  - So 10 epochs are 62,500, 15,630 or 3,910 updates.
- **Equal epochs are not equal updates.** Every run is therefore also evaluated after 391, 1,955 and 3,910 updates (epochs 1, 5 and 10 of batch size 128), and extension X5 trains batch size 128 for 40 epochs (15,640 updates, about the 15,630 of batch size 32 in 10 epochs).
- **Where in our project.** `steps_per_epoch = math.ceil(n_train / batch_size)` in `src/train.py: run_training`; the milestones in `src/experiment_runner.py: finalize` (`MILESTONE_EPOCHS_AT_BS128`); `src/data.py: EpochBatcher.__len__`; `tests/test_runner.py::test_milestones_are_the_bs128_epoch_boundaries`.

### 2.9 Cross-entropy (and why there is no softmax before it)
- **Definition.** The network outputs 10 raw scores ("logits") $z_1,\dots,z_{10}$, one per class.
  Softmax turns them into probabilities.
  Cross-entropy is minus the log of the probability given to the true class.
- **Equation.** $$p_c=\frac{e^{z_c}}{\sum_{j=1}^{10}e^{z_j}},\qquad \ell(z,y)=-\log p_y=-z_y+\log\sum_{j=1}^{10}e^{z_j}$$ The batch loss is the mean of $\ell$ over the batch.
- **Toy example.** Three classes, $z=(2,1,0)$, true class 1: $p=(0.665,0.245,0.090)$ and the loss is $-\ln0.665=0.408$.
  A uniform guess over 10 classes gives $-\ln0.1=\ln10\approx2.303$; an untrained network starts near this value.
- **No softmax before the loss.** `F.cross_entropy` applies (log-)softmax itself.
  If the model also applied softmax, softmax would be applied twice: the loss would be computed on the wrong numbers and learning would suffer.
  So `FashionCNN.forward` returns raw logits.
- **Where in our project.** `F.cross_entropy(logits, yb)` in `src/train.py: run_training`; `src/metrics.py: evaluate` and `probe_metrics`; the docstring of `src/model.py: FashionCNN`; `tests/test_model.py::test_output_shape_and_raw_logits`.
  Softmax is applied only to *display* probabilities (`demo/app.py: prediction`, `src/demo_cli.py: main`, `src/evaluate.py: main`).

### 2.10 The CNN (105,866 parameters, layer by layer)
- **Definition.** A convolutional neural network slides small filters over the image.
  A 3 × 3 filter uses the same 9 weights (plus a bias) at every position ("weight sharing"), so it finds a local pattern, such as an edge, anywhere in the image.
  ReLU is $\max(0,x)$.
  A 2 × 2 max-pool keeps the largest of every 2 × 2 block, which halves the height and the width.
- **Equation** (parameter count): a convolution has $C_\text{out}\cdot(C_\text{in}\cdot3\cdot3)+C_\text{out}$ parameters; a fully connected layer has $\text{in}\cdot\text{out}+\text{out}$.

| Layer | Output shape | Parameters |
|---|---|---|
| input (one grayscale image) | 1 × 28 × 28 | 0 |
| conv1: 3 × 3, 16 filters, padding 1, then ReLU | 16 × 28 × 28 | $16\cdot(1\cdot9)+16=160$ |
| max-pool 2 × 2 | 16 × 14 × 14 | 0 |
| conv2: 3 × 3, 32 filters, padding 1, then ReLU | 32 × 14 × 14 | $32\cdot(16\cdot9)+32=4{,}640$ |
| max-pool 2 × 2 | 32 × 7 × 7 | 0 |
| flatten | 1,568 | 0 |
| fc1: fully connected 1568 → 64, then ReLU | 64 | $1568\cdot64+64=100{,}416$ |
| fc2: fully connected 64 → 10 (logits) | 10 | $64\cdot10+10=650$ |
| **total** | | **105,866** |

- **Note.** About 95% of the parameters are in fc1.
  The model has no dropout, batch normalization, weight decay, augmentation or gradient clipping.
  So only the optimizer settings change between runs, and `model.train()` and `model.eval()` give identical outputs.
- **Where in our project.** `src/model.py: FashionCNN`, `build_model`, `count_parameters`, `parameter_hash`; `tests/test_model.py::test_parameter_count` checks 105,866.

### 2.11 Training, validation and testing
- **Training split:** 50,000 images (5,000 per class).
  Its gradients update the weights.
- **Validation split:** 10,000 images (1,000 per class), taken from the official 60,000-image training set.
  It is used for every choice: the best epoch (`best.pt`), the "best α" of Stage D, the tuned learning rates, and the final configuration.
- **Test set:** the official 10,000 images.
  Used once, at the end, only to report the final numbers.
- **Probe subset:** 10,000 of the 50,000 training images (1,000 per class).
  It measures the full-batch training loss, accuracy and gradient norm in the same way in every run.
  It is never used for any choice.
- **Why three sets?** If we chose settings using the test set, the test number would be too optimistic, because the test data would no longer be "unseen".
- **Where in our project.** `src/data.py: make_split`, `create_split`, `load_split`, `load_data`, `load_test_data`; `splits/fashion_mnist_split_seed0.json`; `src/train.py: evaluation_row`; `src/evaluate.py: main`.

### 2.12 Numerical instability and divergence
- **Definition.** Computers store numbers with limited precision (float32 keeps about 7 significant digits).
  A too-large step can make numbers overflow to infinity, and then NaN ("not a number") values appear and spread.
  A very small denominator $\sqrt v$ also gives a huge step; ε protects against division by zero.
- **Our pre-registered definitions** (`docs/methodology.md` §8):
  - **diverged:** any non-finite mini-batch loss or gradient norm (checked every 10 updates), or any non-finite value at the end of an epoch.
    Training stops, and the run is kept with status `diverged`.
  - **unstable:** not diverged, but $\max_{e\ge1}\ \dfrac{L_\text{probe}[e]}{\min_{j<e}L_\text{probe}[j]}>2$, or final probe loss > initial probe loss.
  - **outcome categories,** checked in this order: diverged, unstable, did not reach 85% validation accuracy, normal.
- **Toy example.** Probe losses 2.3, 1.0, 2.5, 0.9 over epochs 0–3.
  At epoch 2 the ratio is $2.5/1.0=2.5>2$, so the run is "unstable".
  This exact case is `tests/test_metrics.py::test_indicators_for_a_spike_and_a_threshold_never_reached`.
- **Our result.** No run diverged; 7 of the 111 runs were flagged unstable (results_analysis §1).
- **Where in our project.** `src/train.py: run_training` (the non-finite checks); `src/metrics.py: stability_indicators`; `src/analysis.py: outcome`; `tests/test_training.py::test_divergence_is_detected_and_recorded` forces divergence with SGD at lr $10^{30}$.
- **Theory vs practice.** In the paper, "divergence" means the gradient norm goes to infinity (paper p.5, Table 1).
  A finite run can only show non-finite numbers, or a loss that grows *during the run*.

### 2.13 Empirical vs theoretical convergence
- **Stationary point.** A point where the gradient is zero, $\nabla L(w)=0$.
  For a non-convex loss it can be a minimum, a saddle point or even a maximum.
  So "converges to a stationary point" does **not** mean "finds the best model".
- **The paper's three behaviours** (paper p.5, Table 1; Remark 3):
  1. divergence: the gradient norm grows to infinity;
  2. convergence to a **bounded region:** the gradient norm eventually becomes small, but not zero;
  3. convergence to **stationary points:** the gradient norm goes to zero.
- **Equation** (Theorem 4.3, simplified; `docs/paper_analysis.md` §7.4):
  $$\min_{1<t\le T}\lVert\nabla f(x_{\text{start of epoch }t})\rVert_1\;\le\;O\!\left(\frac{\log T}{\sqrt T}\right)+O\!\left(Q_{3,3}\sqrt{D_0}\right)$$
  - The first term goes to zero as the number of epochs $T$ grows.
    The second term is the size of the bounded region; it shrinks as β2 → 1 ($Q_{3,3}\to0$), and it is zero in the "realizable" case $D_0=0$ (Corollary 4.1: stationary points).
  - It needs, among other things: step size $\eta_t=\eta_1/\sqrt t$, the special initialization of Algorithm 1, and a β2 that satisfies condition (4), roughly $1-\beta_2\le O(n^{-3.5})$.
- **Why finite curves prove nothing.** The theorems are about $T\to\infty$.
  After 10 epochs anything can still happen: a falling curve can rise later, and a rising curve can fall later.
  Also, our setting does not meet the assumptions: a constant learning rate, zero initialization, β2 far from condition (4), ReLU (not smooth everywhere), and batches that are re-formed every epoch.
- **What we measure instead.** The full-batch gradient norm on the probe set, $\lVert\nabla L_\text{probe}(w)\rVert_2$, after every epoch.
  It is our empirical counterpart of $\lVert\nabla f\rVert$, but it uses the ℓ2 norm (not ℓ1) and a 10,000-image subset.
  In no configuration did it approach zero within 10 epochs (smallest geometric means about 0.4–0.5; results_analysis §10).
- **Correct wording.** Say "the training loss kept decreasing during our 10 epochs" or "this is consistent with convergence to a larger region".
  Do not say "RMSprop converged" or "RMSprop diverged".
- **Where in our project.** `src/metrics.py: probe_metrics` (see its docstring) and `stability_indicators`; `docs/methodology.md` §1 and §8; `docs/paper_analysis.md` §7 and §11.

### 2.14 Experimental reproducibility
- **Seeds.** Every configuration runs with seeds 42, 123 and 2026 (`src/utils.py: SEEDS`).
- **Matched initial weights.** `src/model.py: build_model(seed)` builds the model on the CPU right after `torch.manual_seed(seed)`, inside `torch.random.fork_rng`, so the caller's random state is not changed.
  Every run stores a hash of its initial weights (`parameter_hash` → `init_hash` in `config.json`).
  `scripts/verify_results.py` (check 4) finds exactly one hash per seed over all 111 runs.
- **Matched batch order.** `src/data.py: EpochBatcher` has its own random generator, seeded with seed + 1.
  The order depends only on the seed, not on the optimizer, β2 or learning rate.
- **Deterministic algorithms.** `src/utils.py: configure_numerics` keeps float32, turns TF32 off, sets cuDNN to deterministic mode and calls `torch.use_deterministic_algorithms(True)`.
  This is strict on the CPU, and only gives warnings on MPS and CUDA.
- **MPS vs CPU.** On this Mac's GPU (MPS), two identical one-epoch runs were bitwise identical.
  CPU and MPS differ by about $0.8$–$1.8\times10^{-3}$ in probe loss after one epoch (`docs/methodology.md` §6).
  So results from different devices are never mixed in one comparison, and all 111 runs used MPS (`scripts/verify_results.py`, check 5).
  On other hardware, a rerun should agree within a tolerance, not bit for bit.
- **Other records.** Exact resume is tested on the CPU (`tests/test_training.py::test_resume_gives_exactly_the_same_run`); `env.json` records the software versions of every run; `requirements.txt` pins exact versions.

### 2.15 Data leakage
- **Definition.** Data leakage happens when information from the evaluation data influences training or any choice.
  The reported numbers then look better than they really are.
- **How we prevent it:**
  1. The validation images are a fixed, stratified part of the official training set, disjoint from the 50,000 training images.
     The indices and their SHA-256 are committed in `splits/` and checked every time the data are loaded (`src/data.py: load_split`).
  2. The normalization mean (0.286443) and SD (0.353373) come from the 50,000 training images only (`src/data.py: pixel_stats`).
  3. The probe images are inside the training split and are never used for choices.
  4. Every choice uses validation accuracy, with rules fixed before the main runs (D-012).
  5. The test set is read by `src/data.py: load_test_data`, which only `src/evaluate.py` calls; the demo reads raw test images only to show predictions.
     `evaluate.py` refuses to load the test set unless `results/summaries/model_selection.json` is committed and unchanged.
  6. The selection was committed (b6492d1) **before** the test evaluation (results_analysis §8), and `scripts/verify_results.py` (check 6) checks this order.
  7. Test results were never used to change anything.
- **Toy example of a leak we avoided.** Computing the normalization mean over training + validation + test images, or picking β2 by test accuracy.
- **Where in our project.** The functions above; `tests/test_data.py` (no overlap, stratification, training-only statistics); `tests/test_evaluate.py::test_refuses_to_touch_the_test_set_before_the_selection_is_committed`.

### 2.16 Research limitations
- **Scope:** one dataset, one small CNN, 3 seeds, 10 epochs, and only five β2 values, so the "intervals" are coarse.
- **Gap to the theory:** decaying step size, special initialization and an extreme β2 condition in the theory; a constant learning rate and zero initialization in our main grid.
- **Comparisons:** SGD's tuned learning rate is at the edge of the tried range, and SGD had no momentum.
  The Adam-β1 = 0 comparison (X1) and the schedules (X4) were only run at batch size 128.
- **Stability rule:** it is relative, so it is oversensitive at very small losses (the X5 runs).
- **Hardware:** one machine (MPS); timings are only descriptive.
- **Selection:** a near-tie with β2 = 0.95; one test number per seed.
- **Where in our project.** results_analysis §11; `docs/methodology.md` §12.

---

## 3. The key technical point, explained clearly

Four update rules look almost the same but behave differently in early training.
You must know exactly which one we ran, which one the paper analyses, and which one the paper's code ran.

### 3.1 Four versions side by side
| | Paper, Algorithm 1 (β1 = 0) | Paper, Algorithm 2 (β1 = 0) | `torch.optim.RMSprop` (our `rmsprop`) | `torch.optim.Adam(betas=(0, β2))` (paper code; our `adam_b1zero`) |
|---|---|---|---|---|
| start value of $v$ | $\frac{1}{1-\beta_2}\max_j\nabla f_j(x_0)^2$ (large) | 0 | 0 | 0 |
| bias correction | none (the special start replaces it) | divide $v$ by $1-\beta_2^{(\cdot)}$ | **none** | divide $v$ by $1-\beta_2^{\,t}$ |
| where ε enters | $\sqrt v+\epsilon$ | $\sqrt{\hat v}+\epsilon$ | $\sqrt v+\epsilon$ | $\sqrt{\hat v}+\epsilon$ |
| step size | $\eta_{k\cdot n}=\eta_1/\sqrt{kn}$, constant within epoch $k$ | same | ours: constant $10^{-3}$ (schedules only in X4) | paper code: decayed after every epoch; ours: constant (per-epoch decay in X4) |
| first step (ε negligible) | much smaller than η | about η | about $\eta/\sqrt{1-\beta_2}$ | about η |
| theorem | Thm 4.3, Cor 4.1 | Thm B.1, B.2 | none | Algorithm 2 style |

Sources: `docs/paper_analysis.md` §3.4–3.6 and §7.8; `docs/original_code_analysis.md` §7.

### 3.2 `torch.optim.RMSprop`: three facts
1. **$v$ starts at 0** ($v_0=0$).
2. **No bias correction.** PyTorch counts the steps, but the counter is never used in the update.
3. **ε is added outside the square root:** the denominator is $\sqrt{v_t}+\epsilon$, not $\sqrt{v_t+\epsilon}$.

Our settings: `alpha` = β2, `eps=1e-8`, `momentum=0`, `centered=False`, `weight_decay=0` (`src/optimizers.py: build_optimizer`; checked by `tests/test_optimizers.py::test_factory_uses_the_specified_hyperparameters`).

**Why the ε position can matter (toy example from the test).** β2 = 0.9, η = 0.1, ε = 0.1, $g=0.5$: $v_1=0.1\cdot0.25=0.025$.
Outside: $0.1\cdot0.5/(\sqrt{0.025}+0.1)=0.1937$.
Inside: $0.1\cdot0.5/\sqrt{0.125}=0.1414$.
The two differ, so `test_eps_is_added_outside_the_square_root` can tell which one PyTorch uses.

### 3.3 Adam with β1 = 0 is the paper's code and the paper's Algorithm 2
- With β1 = 0, $m_t=0\cdot m_{t-1}+1\cdot g_t=g_t$ exactly, and $1-\beta_1^{\,t}=1$.
  So the momentum part disappears.
- What remains is RMSprop with zero-initialized $v$ **plus bias correction**: $w_t=w_{t-1}-\eta\,g_t/(\sqrt{v_t/(1-\beta_2^{\,t})}+\epsilon)$.
- The authors' CIFAR-10 code builds exactly this optimizer (`cifar_resnet.py:176,185`, `docs/original_code_analysis.md` §7b).
- It is the paper's **Algorithm 2** with β1 = 0 (supp. p.15), apart from the learning-rate schedule, the exponent convention ($nk+i$ in the paper, $t$ in PyTorch) and the sampling of batches.
- It is **not** Algorithm 1, because it has no special initialization.
  We therefore call it "paper-code style (Algorithm 2)" (D-023).

### 3.4 The paper's Algorithm 1
- **Special initialization:** $v_{1,-1}=\frac{1}{1-\beta_2}\max_j\{\nabla f_j(x_0)\circ\nabla f_j(x_0)\}$.
  It needs a full pass over all $n$ mini-batches before training starts.
  Because of the factor $1/(1-\beta_2)$, $v$ starts *large*, so the first steps are *small*: at most about $\eta\sqrt{(1-\beta_2)/\beta_2}$, for example $0.032\,\eta$ at β2 = 0.999 (`docs/paper_analysis.md` §3.4).
- **Step size $\eta_{k\cdot n}$, constant within an epoch:** in epoch $k$ (counted from 1) every step uses $\eta_1/\sqrt{kn}=(\eta_1/\sqrt n)\cdot(1/\sqrt k)$.
  So the step size decays like $1/\sqrt{\text{epoch}}$.
- **Fixed batches:** the $n$ batch losses $f_0,\dots,f_{n-1}$ are fixed; only their order is shuffled each epoch.
- **No bias correction:** the authors say the special initialization "can also correct the bias" (paper p.3).
- **We did not implement Algorithm 1** (D-023).
  Implementing it is listed as future work (results_analysis §12).

### 3.5 The first step of torch RMSprop is $\eta/\sqrt{1-\beta_2}$
Because $v_0=0$, the first average is $v_1=(1-\beta_2)\,g_1^2$, so $\sqrt{v_1}=\sqrt{1-\beta_2}\,\lvert g_1\rvert$ and
$$\Delta w_1=-\frac{\eta\,g_1}{\sqrt{1-\beta_2}\,\lvert g_1\rvert+\epsilon}\;\approx\;-\frac{\eta}{\sqrt{1-\beta_2}}\,\text{sign}(g_1).$$
- Every weight with a non-zero gradient moves by the same amount, whatever the size of its gradient (as long as $\lvert g_1\rvert\gg\epsilon/\sqrt{1-\beta_2}$, which is about $3.2\times10^{-7}$ at β2 = 0.999).
- For Adam with β1 = 0, $\hat v_1=g_1^2$, so the first step is about η.

| β2 | 0.8 | 0.9 | 0.95 | 0.99 | 0.999 |
|---|---|---|---|---|---|
| first step of torch RMSprop, in units of η | 2.24 | 3.16 | 4.47 | 10.0 | 31.6 |
| first step of Adam(β1 = 0), in units of η | 1 | 1 | 1 | 1 | 1 |

### 3.6 Adam(β1 = 0) = RMSprop with lr and ε multiplied by $\sqrt{1-\beta_2^{\,t}}$
Start from the Adam(β1 = 0) step and multiply the numerator and the denominator by $\sqrt{1-\beta_2^{\,t}}$:
$$\frac{\eta\,g_t}{\sqrt{v_t/(1-\beta_2^{\,t})}+\epsilon}\;=\;\frac{\eta\sqrt{1-\beta_2^{\,t}}\;g_t}{\sqrt{v_t}+\epsilon\sqrt{1-\beta_2^{\,t}}}.$$
- The right-hand side is exactly the torch RMSprop formula, with learning rate $\eta\sqrt{1-\beta_2^{\,t}}$ and epsilon $\epsilon\sqrt{1-\beta_2^{\,t}}$.
  Both optimizers start from $v_0=0$ and update $v$ in the same way.
- So, for the same gradient history, Adam(β1 = 0) is torch RMSprop with a built-in **warm-up factor** $\sqrt{1-\beta_2^{\,t}}$ that rises from $\sqrt{1-\beta_2}$ to 1.
  Equivalently, torch RMSprop's early steps are $1/\sqrt{1-\beta_2^{\,t}}$ times larger.
- How long the difference lasts (mathematics; `docs/original_code_analysis.md` §7):

| β2 | ratio at $t=1$ | $t=10$ | $t=100$ | $t=1{,}000$ | updates until the ratio is ≤ 1.1 |
|---|---|---|---|---|---|
| 0.8 | 2.24 | 1.06 | 1.00 | 1.00 | 8 |
| 0.9 | 3.16 | 1.24 | 1.00 | 1.00 | 17 |
| 0.95 | 4.47 | 1.58 | 1.00 | 1.00 | 35 |
| 0.99 | 10.0 | 3.23 | 1.26 | 1.00 | 175 |
| 0.999 | 31.6 | 10.0 | 3.24 | 1.26 | 1,751 |

- At β2 = 0.999, 1,751 updates are about 4.5 epochs at batch size 128 and 1.1 epochs at batch size 32.
  For β2 ≤ 0.99 the difference lasts at most 175 updates (`docs/original_code_analysis.md` §10, N4).
- **Careful.** The identity compares the two rules for the *same* gradient history.
  In real training, different early steps lead to different weights and therefore to different later gradients.
  So any late difference between the two optimizers comes from their different early trajectories.

### 3.7 How our code checks these facts
- **`src/manual_rmsprop.py: ManualRMSprop`** writes the update in a few readable lines.
  One flag, `bias_correction`, switches between the two versions, and the two versions differ in a single line (`denom`).
- **`tests/test_optimizers.py`:**

| Test | What it checks | Fact |
|---|---|---|
| `test_manual_rmsprop_matches_torch_over_many_steps` (α ∈ {0.8, 0.99, 0.999}, ε ∈ {1e-8, 0.1}) | 50 steps on a tiny network: weights equal after every step (relative tolerance $10^{-6}$), and the internal `square_avg` equal | our equations = torch RMSprop ($v_0=0$, no bias correction, ε outside) |
| `test_bias_corrected_manual_rmsprop_equals_adam_with_beta1_zero` (β2 ∈ {0.9, 0.99, 0.999}) | the bias-corrected manual version and `Adam(betas=(0, β2))` give the same weights after every step | Adam(β1 = 0) = RMSprop + bias correction |
| `test_eps_is_added_outside_the_square_root` | torch and manual results equal the "outside" formula and differ from "inside" (ε = 0.1) | ε position |
| `test_first_update_without_bias_correction_is_lr_over_sqrt_one_minus_beta2` | every weight moves by $\eta/\sqrt{1-\alpha}$, for gradients from $10^{-3}$ to 10 | first step |
| `test_first_update_of_adam_beta1_zero_is_about_lr` | every weight moves by about η | first step with bias correction |
| `test_upstream_schedule_reproduces_the_original_code`, `test_other_schedules` | the values of the three schedules | schedules (§4, E10) |

- **The logic.** The first two tests together show that the *only* difference between our `rmsprop` and our `adam_b1zero` is the bias-correction line.
  The algebra in §3.6 then gives the exact identity.
  The tests are numerical checks on a toy problem (50 steps, float32 tolerances); the algebra is the actual proof.

### 3.8 What this means for our results
- **H4 / RQ5:** RMSprop's final training loss is consistently a little higher than Adam(β1 = 0)'s, and the gap grows with β2; accuracy is within noise except at β2 = 0.999 `[table_rmsprop_vs_adam_b1zero]` (see question C7).
- **β2 = 0.999:** the zero-start warm-up lasts several epochs at batch size 128, one of the two possible reasons why 0.999 is slightly worse (question C3).
- **Comparison with the paper's Table 2:** the paper's numbers come from Adam(β1 = 0) with bias correction; our Stage C uses torch RMSprop, which differs in early training.

---

## 4. Every equation used in the slides

For each equation: the formula, the meaning of every symbol, the idea in plain words, and an example.
Be ready to write each one on the board.
The slides in `presentation/slides.tex` use E1 (the RMSprop update), E4 (the memory), E8 (mean ± SD) and E9 (the Remark 2 bound), plus the CNN shapes of §2.10 and the conjectured β2* (question A20).
The other equations are here because they appear in the report, the dashboard or our explanations, and the instructor may ask about them.
If the slides change, check this list again.

### E1. The RMSprop update (torch.optim.RMSprop, momentum 0)
$$v_0=0,\qquad v_t=\beta_2\,v_{t-1}+(1-\beta_2)\,g_t^2,\qquad w_t=w_{t-1}-\frac{\eta}{\sqrt{v_t}+\epsilon}\,g_t$$
- **Symbols.** $w_t$: the weights after update $t$ (the slides write $x_t$, as the paper does).
  $g_t$: the mini-batch gradient.
  $v_t$: the moving average of squared gradients.
  $\beta_2$: its weight (PyTorch `alpha`).
  $\eta$: the learning rate.
  $\epsilon=10^{-8}$: protects against division by zero.
  Everything is element by element.
- **In words.** Keep a running average of each weight's squared gradient, and divide the gradient by its square root.
  Weights whose recent gradients were large take smaller steps; weights whose recent gradients were small take larger steps.
- **Example.** §2.5: with β2 = 0.9 and η = 0.01, gradients 2 and then 1 give steps of 0.0316 and 0.0147.
- **In code.** `src/manual_rmsprop.py: ManualRMSprop.step`: `square_avg.mul_(alpha).addcmul_(grad, grad, value=1 - alpha)` is the $v_t$ line, and `p.addcdiv_(grad, denom, value=-lr)` is the $w_t$ line.

### E2. Adam with bias correction
$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,$$
$$\hat m_t=\frac{m_t}{1-\beta_1^{\,t}},\qquad \hat v_t=\frac{v_t}{1-\beta_2^{\,t}},\qquad w_t=w_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$
- **Symbols.** $m_t$: moving average of gradients (momentum) with weight $\beta_1$.
  $\hat m_t$, $\hat v_t$: bias-corrected versions.
  $\beta_1^{\,t}$ means β1 to the power $t$.
  $m_0=v_0=0$.
- **In words.** Adam = momentum + RMSprop's scaling + a correction for starting the averages at zero.
  With β1 = 0, $m_t=g_t$, so Adam becomes "RMSprop + bias correction" (§3.3).
- **Toy example** (β1 = 0, β2 = 0.9, η = 0.01, gradients 2 then 1).
  Step 1: $\hat v_1=0.4/0.1=4$, so the step is $0.01\cdot2/2=0.01=\eta$.
  Step 2: $\hat v_2=0.46/0.19=2.42$, so the step is $0.01/1.556=0.00643$.
  Torch RMSprop took 0.0316 and 0.0147: larger by $3.16=1/\sqrt{0.1}$ and $2.29=1/\sqrt{0.19}$, exactly the factor $1/\sqrt{1-\beta_2^{\,t}}$ of §3.6.

### E3. EMA weights
$$v_t=\beta_2^{\,t}v_0+\sum_{k=0}^{t-1}(1-\beta_2)\,\beta_2^{\,k}\,g_{t-k}^2,\qquad \sum_{k=0}^{t-1}(1-\beta_2)\,\beta_2^{\,k}=1-\beta_2^{\,t}$$
- **Symbols.** $k$: the age of a squared gradient (how many updates ago).
  $(1-\beta_2)\beta_2^{\,k}$: its weight inside $v_t$.
- **In words.** $v_t$ is a weighted average of past squared gradients.
  The newest one counts most, and older ones fade away geometrically.
- **Example.** β2 = 0.9: weights 0.1, 0.09, 0.081, …; β2 = 0.99: 0.01, 0.0099, 0.0098, … (table in §2.7).
- **The zero-start bias.** With $v_0=0$, if every squared gradient were the same number $G$, then $v_t=(1-\beta_2^{\,t})\,G<G$.
  Early averages are too small.
  Bias correction divides by $1-\beta_2^{\,t}$ to undo exactly this.
- **Figure.** Figure 18, left panel (`src/plotting.py: figure_ema_illustration`) is a **mathematical illustration, not data**.

### E4. The memory
$$\text{memory}\;\approx\;\frac{1}{1-\beta_2}\ \text{updates}$$
- **Why.** The average age of the EMA weights is $\beta_2/(1-\beta_2)\approx1/(1-\beta_2)$.
  The last $1/(1-\beta_2)$ updates carry $1-\beta_2^{1/(1-\beta_2)}\approx1-1/e\approx63\%$ of the weight (for β2 = 0.99: $1-0.99^{100}=0.634$).
- **Example.** 5, 10, 20, 100 and 1,000 updates for β2 = 0.8, 0.9, 0.95, 0.99 and 0.999.
  Multiply by the batch size to get images: at batch size 8 and β2 = 0.8, only about 40 images.
  Divide by $n$ to get epochs: 1,000 updates at batch size 128 are 2.56 epochs.
- **In words.** β2 sets the time window over which RMSprop measures "the typical size" of each gradient.

### E5. The first-step size
$$\lvert\Delta w_1\rvert=\frac{\eta\,\lvert g_1\rvert}{\sqrt{1-\beta_2}\,\lvert g_1\rvert+\epsilon}\;\approx\;\frac{\eta}{\sqrt{1-\beta_2}}\quad\text{(torch RMSprop)},\qquad \lvert\Delta w_1\rvert\approx\eta\quad\text{(Adam, any }\beta_1\text{)}$$
- **Symbols.** $\Delta w_1$: the change of one weight at the first update.
- **In words.** Because $v$ starts at 0, the first average is only $(1-\beta_2)g_1^2$, which is too small, so the first step is too large.
  It does not depend on the size of the gradient.
- **Example.** 2.24η, 3.16η, 4.47η, 10η and 31.6η for β2 = 0.8, 0.9, 0.95, 0.99 and 0.999 (§3.5).
  At β2 = 0.999 and lr $10^{-3}$, every weight moves by about 0.032 in the first update.

### E6. Cross-entropy
$$\ell(z,y)=-\log\frac{e^{z_y}}{\sum_{c=1}^{10}e^{z_c}}=-z_y+\log\sum_{c=1}^{10}e^{z_c},\qquad L=\frac{1}{B}\sum_{i=1}^{B}\ell\big(z^{(i)},y^{(i)}\big)$$
- **Symbols.** $z$: the 10 logits of one image.
  $y$: its true class.
  $z^{(i)},y^{(i)}$: logits and label of image $i$ in the batch.
  $L$: the batch loss (the mean).
- **In words.** The loss is small when the network gives a high probability to the true class.
  It is $\ln10\approx2.30$ for a uniform guess and 0 for a perfect, fully confident answer.
- **Example.** §2.9: logits (2, 1, 0) with the first class true give a loss of 0.408.
- **In code.** `F.cross_entropy` (mean over the batch) in `src/train.py: run_training`; `reduction="sum"` and division by the number of images in `src/metrics.py: evaluate` and `probe_metrics`.

### E7. Accuracy
$$\text{acc}=\frac{1}{N}\sum_{i=1}^{N}\mathbf 1\!\left[\arg\max_c z^{(i)}_c=y^{(i)}\right]$$
- **Symbols.** $\mathbf 1[\cdot]$ is 1 if the statement is true and 0 otherwise.
  $\arg\max_c z_c$ is the class with the largest logit (the prediction).
  $N$: the number of images evaluated.
- **In words.** The fraction of images whose predicted class is correct.
- **Example.** The demo model has 91.26% test accuracy (results_analysis §8): 9,126 of the 10,000 test images are correct.
  Per-class accuracy uses only the images of one class: Shirt 74.7% means 747 of the 1,000 shirt images.
- **In code.** `src/metrics.py: evaluate`; `src/evaluate.py: score` (overall and per class) and `confusion_matrix`.

### E8. Mean ± sample standard deviation, and the "consistent" rule
$$\bar x=\frac{1}{n}\sum_{i=1}^{n}x_i,\qquad s=\sqrt{\frac{1}{n-1}\sum_{i=1}^{n}\left(x_i-\bar x\right)^2}$$
- **Symbols.** $x_i$: the value for seed $i$; $n=3$ seeds.
  We divide by $n-1=2$ ("sample" SD, `ddof=1`), because the mean was estimated from the same three numbers.
- **Example (real numbers).** The three seeds of the selected configuration have best validation accuracies 92.17, 91.92 and 91.50% (`results/summaries/model_selection.json`).
  Mean: 91.863.
  Deviations: 0.307, 0.057, −0.363.
  Squares: 0.0942, 0.0032, 0.1318; sum 0.2293; divided by 2: 0.1146; square root: 0.339.
  Result: **91.86 ± 0.34**, the value in `[table_rmsprop_beta2_batch]`.
- **"Consistent" difference.** For two configurations $a$ and $b$, compute $d_s=a_s-b_s$ for each matched seed $s\in\{42,123,2026\}$ (same initial weights and batch order).
  The difference is called *consistent* only if all three $d_s$ have the same sign (`src/analysis.py: paired_difference`).
- **No p-values.** With $n=3$ they would be misleading (`docs/methodology.md` §10).

### E9. The Remark 2 bound, with a numeric example
$$1-\beta_2\;\le\;O\!\left(n^{-3.5}\right)\qquad\text{(worst case; paper p.6, Remark 2)}$$
- **Symbols.** $n$: mini-batches per epoch.
  $O(\cdot)$: "at most a constant times"; the constant is hidden.
- **In words.** This is a **sufficient** condition: if β2 is this close to 1 (and all other assumptions hold), Theorem 4.3 applies.
  It is not necessary: it does not say that smaller β2 must fail.
  Its direction says that more mini-batches per epoch (smaller batches) need a β2 closer to 1.
- **Numeric example** (hidden constant set to 1; `docs/paper_analysis.md` §7.9):
  - batch size 128: $n=391$, $391^{3.5}\approx1.18\times10^{9}$, so $1-\beta_2\lesssim8.5\times10^{-10}$, that is, $\beta_2\gtrsim0.99999999915$;
  - batch size 32: $n=1{,}563$, so $1-\beta_2\lesssim6.6\times10^{-12}$;
  - our largest β2 = 0.999 has $1-\beta_2=10^{-3}$, about $1.2\times10^{6}$ times too large for $n=391$.
    The paper's own experiments are just as far from the bound.
- **With the constants.** Condition (4) also hides a factor $d^{3/2}D_1$ ($d$ = number of parameters).
  With $d=105{,}866$ and $D_1=1$, the allowed $1-\beta_2$ at $n=391$ is about $5.7\times10^{-19}$.
  Such a β2 cannot even be stored in float32: it would round to exactly 1.0.
- **Take-away.** The theorem is qualitative ("some β2 < 1 provably works"), not a recipe for choosing β2.
  The authors say the gap to practice is an open question (Remark 2).

### E10. The three learning-rate schedules
$$\text{constant: }\eta_t=\eta,\qquad \text{per-epoch (original code): }\eta^{(e)}=\frac{\eta}{\sqrt{\max(1,e)}},\qquad \text{per-update: }\eta_t=\frac{\eta}{\sqrt t}$$
- **Names in our code:** `constant`, `upstream_epoch_invsqrt` and `iter_invsqrt`.
- **Symbols.** $\eta=10^{-3}$ (the base rate).
  $e$: epoch index counted from 0.
  $t$: update counter from 1.
  The original code sets the rate to $\eta/\sqrt{1+e}$ *after* epoch $e$, so epochs 0 and 1 both use η.
- **The paper's Algorithm 1** uses $\eta_{k\cdot n}=\eta_1/\sqrt{kn}$ in epoch $k$ (counted from 1): constant within an epoch, with a $1/\sqrt{\text{epoch}}$ shape.
  The upstream (original-code) schedule has the same shape, delayed by one epoch and with a different constant.
- **Values** (mathematics):

| | epoch 0 | epoch 1 | epoch 2 | epoch 3 | epoch 9 |
|---|---|---|---|---|---|
| constant | $10^{-3}$ | $10^{-3}$ | $10^{-3}$ | $10^{-3}$ | $10^{-3}$ |
| upstream_epoch_invsqrt | $10^{-3}$ | $10^{-3}$ | $7.07\times10^{-4}$ | $5.77\times10^{-4}$ | $3.33\times10^{-4}$ |

  - iter_invsqrt: $10^{-3}$ at $t=1$, $10^{-4}$ at $t=100$, $5.06\times10^{-5}$ at $t=391$ (end of epoch 1 at batch size 128) and $1.60\times10^{-5}$ at $t=3{,}910$.
  - Average over 10 epochs at batch size 128: $10^{-3}$ (constant), about $5.7\times10^{-4}$ (upstream) and about $3.16\times10^{-5}$ (per update).
    So the per-update schedule's steps are 18–32 times smaller on average (D-023; `docs/original_code_analysis.md` §10, N2).
- **In words.** The original code lowers the rate once per epoch.
  The per-update reading lowers it after every update, so it becomes very small very quickly.
  The paper uses the per-update form only for its full-batch theorems.
- **In code.** `src/optimizers.py: learning_rate`, called before every update in `src/train.py: run_training`.
  Tests: `test_upstream_schedule_reproduces_the_original_code` and `test_other_schedules`.

### E11. The identity behind RQ5 (§3.6)
$$\frac{\eta\,g_t}{\sqrt{v_t/(1-\beta_2^{\,t})}+\epsilon}=\frac{\eta\sqrt{1-\beta_2^{\,t}}\;g_t}{\sqrt{v_t}+\epsilon\sqrt{1-\beta_2^{\,t}}}$$
- **In words.** Adam(β1 = 0) is torch RMSprop whose learning rate and ε are multiplied by the warm-up factor $\sqrt{1-\beta_2^{\,t}}$.
  Figure 18, right panel, plots $1/\sqrt{1-\beta_2^{\,t}}$ (mathematical illustration).

### E12. The empirical indicators
$$\text{spike ratio}=\max_{e\ge1}\frac{L_\text{probe}[e]}{\min_{j<e}L_\text{probe}[j]},\qquad \text{plateau ratio}=\frac{L[E-3]-L[E]}{L[E-3]},\qquad \lVert\nabla L_\text{probe}(w)\rVert_2=\sqrt{\sum_j\Big(\frac{\partial L_\text{probe}}{\partial w_j}\Big)^2}$$
- **Symbols.** $L_\text{probe}[e]$: probe loss after epoch $e$ (epoch 0 = before training).
  $E$: the last epoch.
  $L_\text{probe}(w)$: mean loss over the 10,000 probe images.
- **In words.** A spike ratio above 2 flags a run as unstable.
  A plateau ratio below 0.05 means the probe loss fell by less than 5% over the last three epochs; a *negative* plateau ratio means it went *up*.
  The gradient norm measures how far the weights are from a stationary point of the probe loss.
- **In code.** `src/metrics.py: stability_indicators`, `src/analysis.py: plateau_ratio`, `src/metrics.py: probe_metrics` and `global_grad_norm`.

---

## 5. Guide to the code

### 5.1 Every source file and its important functions
| File | Purpose | Important functions and classes |
|---|---|---|
| `src/utils.py` | Shared helpers | `resolve_device` ("auto": CUDA, then MPS, then CPU); `configure_numerics` (float32, TF32 off, deterministic algorithms); `synchronize` (wait for the GPU so timings are honest); `stable_hash` (8-character SHA-256 of a configuration, used in the run id); `tensors_hash` (fingerprint of weights); `write_json`, `write_csv` (atomic writes: temporary file, then rename); `environment_info` (versions saved in `env.json`); `SEEDS = (42, 123, 2026)` |
| `src/data.py` | Data, split, normalization, batches | `load_raw`; `stratified_pick`, `make_split` (stratified split with numpy seed 0, plus the probe subset); `split_digest` (SHA-256 of the indices); `pixel_stats` (training-only mean and SD); `create_split`; `load_split` (checks the SHA-256); `normalize`; `load_data` (training, validation and probe tensors on the device); `load_test_data` (test set, for `evaluate.py` only); `EpochBatcher`; `main` (`--create-split`) |
| `src/model.py` | The CNN | `FashionCNN` (`forward` returns raw logits); `build_model(seed)` (same seed, same weights; built on the CPU); `count_parameters`; `parameter_hash` |
| `src/optimizers.py` | Optimizers and schedules | `build_optimizer` (`rmsprop`, `adam`, `adam_b1zero`, `sgd`, `manual_rmsprop`); `learning_rate` (`constant`, `upstream_epoch_invsqrt`, `iter_invsqrt`) |
| `src/manual_rmsprop.py` | Educational RMSprop | `ManualRMSprop.step` (with an optional bias correction); used only by the tests |
| `src/metrics.py` | Evaluation and indicators | `evaluate` (mean loss and accuracy); `probe_metrics` (full-batch loss, accuracy and gradient norm, gradients cleared afterwards); `global_grad_norm`; `global_param_norm`; `all_finite`; `stability_indicators` (spike ratio, `unstable`, epochs and steps to 85/88/90%, early spike ratio, late batch-loss CV, loss-increase epochs) |
| `src/train.py` | Train one configuration | `run_training` (the training loop, records, checkpoints, resume, divergence checks); `evaluation_row` (validation and probe metrics, weight norm, non-finite flag); `build_summary` |
| `src/experiment_runner.py` | Turn YAML stages into runs | `canonicalize`, `finalize` (config hash, run id, milestones); `expand_grid`; `load_stage`; `seed_major` (all configurations of seed 42 first); `Runner` with `run_stage`, `ensure` (skip finished runs), `train`, `select_best_mean` (rule a), `run_tune_lr` and `_best_lr` (rule b), `record_selection`; `print_status`; `main` (command line) |
| `src/analysis.py` | Tables, key numbers, final selection | `load_runs` (one row per run, with record checks); `outcome`; `pick`; `aggregate` (mean ± sample SD); `paired_difference`; `plateau_ratio`; `add_derived`; `coverage`; `write_table` (CSV, Markdown, LaTeX); `KeyNumbers` (writes `macros.tex`); `make_tables`; `candidates_for_selection` and `select_final_model` (rules c and d); `reference_run_ids`; `run_all`; `main` (`all`, `tables`, `select`, `coverage`) |
| `src/plotting.py` | Figures | `save_figure` (PNG + PDF + sidecar CSV); `make_dataset_figures` (fig01–02); `figure_beta2_curves` (fig03–05, fig11); `figure_final_acc_vs_beta2` (fig06); `figure_seed_spread` (fig07); `figure_heatmap_batch_beta2` (fig08); `figure_heatmap_lr_beta2` (fig09); `figure_optimizer_comparison` (fig10); `figure_training_time` (fig12); `figure_loss_vs_steps` (fig15); `figure_early_transient` (fig16); `figure_rmsprop_vs_adam_b1zero` (fig17); `figure_ema_illustration` (fig18, mathematical illustration); `figure_schedules` (fig19); `figure_equal_updates` (fig20); `figure_confusion_matrix` (fig13) and `figure_example_predictions` (fig14), called by `evaluate.py`; `make_result_figures` |
| `src/evaluate.py` | The one-time test evaluation | `selection_commit` (is the selection file committed and unchanged?); `load_checkpoint`; `predict`; `score`; `confusion_matrix`; `evaluate_groups` (also checks each checkpoint against its `summary.json`); `save_demo_model` (`models/final_model.pt`); `main` |
| `src/benchmark.py` | Speed benchmark and cost projection | `measure` (trains RMSprop, β2 = 0.99, for a few epochs per device and batch size); `project` (projected time of the whole plan); `to_markdown`; `main` |
| `src/demo_cli.py` | Command-line demo, a fallback if Streamlit fails | `load_final_model`; `main` (prints the key tables and predicts one test image) |
| `src/__init__.py` | Marks `src` as a Python package | — |
| `demo/app.py` | Streamlit dashboard | `runs_table`, `final_model`, `test_images`, `show_figure`, `show_table`; the six sections `overview`, `rmsprop_section` (mathematical illustration), `explorer`, `comparison`, `prediction`, `conclusions` |
| `scripts/verify_results.py` | Independent checks of the results | 6 checks; it deliberately does not import `src/analysis.py` |

### 5.2 The end-to-end flow
1. **YAML** (`configs/*.yaml`).
   One file per stage.
   It gives the stage name, the `base` settings, a `grid` (or several `groups`) to expand into all combinations, optional `selections` (Stage D's `${best_alpha}`), or a `procedure` (X3's learning-rate tuning).
   Example: `configs/main_experiments.yaml` expands 5 β2 × 2 batch sizes × 3 seeds = 30 runs.
2. **Runner, run id = config hash** (`python -m src.experiment_runner --config configs/<stage>.yaml`).
   `Runner.run_stage` expands the grid, resolves selections, and calls `finalize` for each configuration: `canonicalize` fills defaults and blanks out unused hyperparameters, the milestones 391/1,955/3,910 are added, `stable_hash` hashes only the `IDENTITY_FIELDS`, and the run id becomes `readable_name-hash`.
   Runs are ordered seed by seed (`seed_major`), and `ensure` skips any run that is already completed or diverged.
3. **`run_training`** (`src/train.py`).
   Set the numerics; build the model from the seed and record `init_hash`; build the optimizer and the `EpochBatcher` (seed + 1); evaluate once before training (epoch 0).
   Then, for every mini-batch: set the learning rate from the schedule, `zero_grad`, forward pass, `F.cross_entropy`, `backward`; every 10 updates log the loss and gradient norm and check them; `optimizer.step()`; evaluate at the milestones.
   After every epoch: validation and probe metrics, the running training loss, `best.pt` if the validation accuracy improved, `last.pt` for resume, and a provisional `summary.json`.
4. **Records** (`experiments/runs/<run_id>/`, see §5.3).
   They are never edited by hand, and failed or diverged runs are kept.
5. **Analysis** (`python -m src.analysis all`, or `bash scripts/generate_results.sh`).
   `load_runs` reads every run folder and checks the records; `add_derived` computes the plateau ratio and other derived values; `make_tables` aggregates by configuration (`aggregate`) and computes paired differences (`paired_difference`); `KeyNumbers` collects the numbers quoted in the report; `results/summaries/all_runs.csv` holds one row per run.
6. **Figures and tables.** `write_table` writes `results/tables/*.csv|md|tex`; `KeyNumbers.save` writes `results/tables/macros.tex`; `src/plotting.py: make_result_figures` writes `results/figures/figXX.png|pdf|csv`.
7. **Selection** (`python -m src.analysis select`).
   `select_final_model` applies rule (c) and writes `results/summaries/model_selection.json`: the selected configuration, the demo run (rule d), all ranked candidates, and the list of run groups to evaluate.
   **This file was committed (b6492d1) before step 8.**
8. **Evaluate on the test set** (`python -m src.evaluate`).
   It checks the commit, loads the test set, evaluates every `best.pt` in the list, and writes `results/summaries/test_results.json`, `table_test_results`, figures 13 and 14, `demo_test_predictions.csv`, and `models/final_model.pt` + `.json`.
   It ran once (commit 8009876).
9. **Demo** (`.venv/bin/streamlit run demo/app.py`, fallback `python -m src.demo_cli`).
   It loads only saved results and `models/final_model.pt`; nothing is trained.
- **Plus independent verification:** `.venv/bin/python scripts/verify_results.py` re-checks the summaries, one table, the heatmap data, the initial-weight hashes, the device and the test-set order (6/6 passed; `results/summaries/verification_checks.json`).

### 5.3 What one run writes
| File | Content |
|---|---|
| `config.json` | the full configuration, run id, config hash, hash of the initial weights, `n_train`, `steps_per_epoch` |
| `env.json` | software and hardware of every session that worked on the run |
| `metrics.csv` | one row per evaluation: `epoch` rows (epoch 0 = before training) and `milestone` rows; validation loss and accuracy, probe loss, accuracy and gradient norm, weight norm, learning rate, training loss and accuracy (epoch rows), times |
| `steps.csv` | every 10 updates: the mini-batch loss before the update, the gradient norm, the learning rate |
| `summary.json` | status, best and final metrics, stability indicators, timings |
| `log.txt` | human-readable log |
| `experiments/checkpoints/<run_id>/` | `best.pt` (best validation accuracy), `final.pt` (after the last epoch), `last.pt` (resume state, deleted when the run completes) |

### 5.4 What each test file checks
| Test file | What it checks |
|---|---|
| `tests/test_data.py` | split sizes 50,000/10,000/10,000, no overlap, 60,000 covered, stratified; split reproducible from its seed; normalization from the training split only; tensor shapes and standardization; stratified subsets; `EpochBatcher` uses every image once per epoch, is reproducible and resumable |
| `tests/test_model.py` | output shape and raw logits; 105,866 parameters; same seed, same weights; the global random state is left alone; backward pass and update work |
| `tests/test_optimizers.py` | the equivalences of §3.7, the optimizer factory, the schedules |
| `tests/test_training.py` | all records are written; exact resume; same seed gives identical results; optimizers start from the same weights and batches; divergence is detected; MPS ≈ CPU (needs an Apple GPU) |
| `tests/test_runner.py` | the run id ignores the stage and the measurement settings; unused hyperparameters are ignored; milestones; stage files expand to the planned runs and share runs; best-α rule; tuned-lr edge extension; train once, then skip; invalid configs rejected |
| `tests/test_metrics.py` | loss and accuracy on known values; probe gradient = full-batch gradient, cleared afterwards; indicator cases |
| `tests/test_analysis.py` | sample SD over completed seeds; the consistent-sign rule; outcome order; selection needs 3 seeds and breaks ties by SD; safe macro keys |
| `tests/test_evaluate.py` | test evaluation matches a direct computation; a checkpoint must match its summary; confusion-matrix counts; refusal before the selection commit |
| `tests/test_demo.py` | every dashboard section renders without errors (Streamlit `AppTest`) |

### 5.5 Key figures and what kind they are
| Figure | What it shows | Kind |
|---|---|---|
| fig03 | training loss vs epoch for each β2, one panel per batch size | empirical |
| fig08 | best validation accuracy, batch size × β2 (heatmap) | empirical; the colour scale covers only the observed range |
| fig11 | full-batch probe gradient norm vs epoch | empirical |
| fig10 | optimizers at the same learning rate | empirical |
| fig16 | first 1,000 updates: RMSprop vs Adam β1 = 0 | empirical |
| fig18 | EMA weights and the RMSprop / Adam(β1 = 0) step ratio | **mathematical illustration, not data** |
| fig19 | learning-rate schedules | empirical |
| fig20 | equal epochs vs equal updates | empirical |
| fig13 | confusion matrix of the demo model | empirical (test set) |

### 5.6 Useful commands (run from the project folder; quote the path)
| Task | Command |
|---|---|
| Unit tests | `.venv/bin/python -m pytest -q` |
| Smoke test | `bash scripts/run_smoke_test.sh` |
| Status of all stages | `.venv/bin/python -m src.experiment_runner --status` |
| Tables and figures | `bash scripts/generate_results.sh` |
| Independent checks | `.venv/bin/python scripts/verify_results.py` |
| Dashboard | `.venv/bin/streamlit run demo/app.py` |
| Demo fallback | `.venv/bin/python -m src.demo_cli --index 0` |

---

## 6. Instructor questions and answers

How to practise: read the question, answer aloud in your own words, then compare with the answer below.
The answers are short on purpose; give the file reference if the instructor asks "where is that in your code?".
Section 6C uses only numbers from `docs/results_analysis.md` and `results/tables/`.

### 6A. General and methodological questions

#### A1. Why did you select this paper?
The paper is about RMSprop, one of the most widely used optimizers, and it asks a simple question with a clear practical meaning: can the choice of β2 decide whether RMSprop works?
It combines theory (Theorem 4.3, Corollary 4.1, Remark 2) with an experiment that is cheap to repeat on a new dataset: a β2 × batch-size grid (Table 2; `docs/paper_analysis.md` §9.3).
The authors' code is public, so we could check exactly what they ran (`docs/original_code_analysis.md`, commit d4eef8f).
The paper also lets us practise an important research skill: separating what is proved from what is only observed (`docs/paper_analysis.md` §8). **[Add your own reason here, for example the course topic that interested you.]**

#### A2. Why did you select Fashion-MNIST?
Fashion-MNIST has 70,000 grayscale 28 × 28 images of clothing in 10 balanced classes (Xiao et al., 2017; `docs/methodology.md` §3).
It is harder than MNIST, so the accuracy is not saturated: our runs reach about 88–92% best validation accuracy, which leaves room for differences between settings `[table_rmsprop_beta2_batch]`.
It is small enough that all stages fit into about an hour on the Mac's GPU (methodology §11), so we could afford 3 seeds and five extensions.
Like CIFAR-10's training set, our training split has 50,000 images, so at batch sizes 8 and 32 we have the same number of mini-batches per epoch as the paper (6,250 and 1,563); this matters because the theory's β2 condition depends on $n$ (`docs/original_code_analysis.md` §9).
Equal $n$ does not mean equal thresholds, because the model and the data differ.
Fashion-MNIST appears nowhere in the paper, its appendix or its code. **[Add any other reason you had.]**

#### A3. What makes this an application to a new dataset?
The paper's experiments use a toy problem, MNIST, CIFAR-10 with ResNet-18, and a GAN on CIFAR-10 (`docs/paper_analysis.md` §9).
We take its experimental design (sweep β2 for several batch sizes and find the interval where training changes) and run it on Fashion-MNIST with our own model and our own code.
We did not copy the authors' code, which has no license (D-018); everything was written from the paper's equations and the PyTorch documentation.
We also add things the paper does not have: a validation split, three matched seeds, a pre-registered protocol, a test set used once, and extensions (Adam β1 = 0 vs torch RMSprop, learning rates, schedules, equal updates).
So the question "does the paper's empirical pattern appear on another dataset?" is new, even though the method comes from the paper.

#### A4. What does β2 control?
β2 is the weight of the moving average $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$ of each weight's squared gradient (§2.7).
It controls the length of the memory of past gradients: about $1/(1-\beta_2)$ updates, so 5 updates at β2 = 0.8 and 1,000 at 0.999.
Because each weight's step is $\eta/(\sqrt{v_t}+\epsilon)$, β2 decides how quickly the step size reacts to new gradients.
A small β2 makes the step size follow the noise of single mini-batches; a large β2 makes it smooth but slow to react.
In `torch.optim.RMSprop` it is called `alpha` (`src/optimizers.py: build_optimizer`).

#### A5. What happens when β2 approaches 1?
The memory $1/(1-\beta_2)$ becomes very long, so $v_t$ changes slowly and each weight's step size is almost constant over many updates.
RMSprop then behaves like SGD with a fixed per-weight learning rate, and the averaging of mini-batch noise works again; this is the paper's intuition for why a large β2 helps (`docs/paper_analysis.md` §4.3, §5.2).
In the theory, the bounded region of Theorem 4.3 shrinks as β2 → 1, because its constant $Q_{3,3}$ goes to zero.
There are costs: without bias correction the early steps are larger (31.6η at the start for β2 = 0.999) and the warm-up lasts longer (about 1,750 updates above 1.1×), and a long memory reacts slowly when gradient sizes change (§3.6).
In our runs, β2 = 0.999 was slightly worse than 0.99 in final training loss at every batch size (results_analysis §2).

#### A6. Why is β2 = 1 not an appropriate standard RMSprop configuration?
With β2 = 1 the update becomes $v_t=v_{t-1}$: new gradients never enter $v$, so nothing is adaptive any more.
In torch RMSprop, $v$ starts at 0, so it would stay 0 forever and every step would be $\eta\,g/\epsilon$, that is $10^{8}\,\eta\,g$ with ε = $10^{-8}$; training would blow up at the first update.
(`torch.optim.RMSprop` only checks that `alpha` ≥ 0, so it would accept 1; `torch.optim.Adam` rejects β2 = 1 because its bias correction would divide by $1-1^t=0$; our `ManualRMSprop.__init__` rejects `alpha` ≥ 1.)
The paper's Algorithm 1 is also undefined at β2 = 1, because its initialization contains $1/(1-\beta_2)$.
With a positive start value and ε = 0, β2 = 1 turns RMSprop into SGD with a fixed per-weight learning rate (paper p.5), which is no longer RMSprop. The theorems need β2 close to 1, but strictly below 1.

#### A7. Why did you use a CNN?
Images have local structure, and a convolution uses the same small 3 × 3 filter at every position, so it learns local patterns with few weights (§2.10).
Our CNN is small (105,866 parameters), so one epoch takes 1.4–1.8 s on the Mac's GPU and all 111 runs were affordable (methodology §11).
It has no dropout, batch normalization, weight decay or augmentation, so only the optimizer settings change between runs (`src/model.py`).
A small model is also easy to explain line by line.
The paper used ResNet-18 for CIFAR-10 and a small CNN for MNIST, so a CNN keeps us close to its setting while staying cheap.

#### A8. How does RMSprop differ from Adam?
Both keep the moving average $v_t$ of squared gradients and divide by $\sqrt{v_t}+\epsilon$.
Adam adds two things: momentum, a moving average $m_t$ of the gradients with weight β1 (0.9 by default), and bias correction, which divides $m_t$ by $1-\beta_1^{\,t}$ and $v_t$ by $1-\beta_2^{\,t}$ (§2.6, E2).
Torch RMSprop has neither, when its own `momentum` argument is 0 as in all our runs.
With β1 = 0, Adam's $m_t$ equals $g_t$ exactly, so Adam(β1 = 0) is RMSprop plus bias correction (§3.3).
Note that torch RMSprop's `momentum` argument is not Adam's β1: it averages the already-scaled step (`docs/original_code_analysis.md` §7c).

#### A9. Why does the original code use Adam with β1 = 0?
The paper defines RMSprop as "the special case of Adam with β1 = 0" (paper p.3), and the CIFAR-10 code builds exactly that: `torch.optim.Adam(..., betas=(0, β2))` (`cifar_resnet.py:176,185`; `docs/original_code_analysis.md` §7b).
This gives RMSprop with zero initialization and bias correction, which is the paper's Algorithm 2 (supp. p.15), covered by Theorems B.1 and B.2.
Bias correction plays a similar role to Algorithm 1's special initialization, which the authors say "can also correct the bias" (paper p.3), and no PyTorch optimizer implements that initialization.
The authors do not give their reason in the code, so this is our interpretation.
It matters for us because our main optimizer, torch RMSprop, behaves differently in early training; that is why we added extension X1.

#### A10. What is bias correction?
When $v$ starts at 0, the early averages are too small: if every squared gradient were $G$, then $v_t=(1-\beta_2^{\,t})G$ instead of $G$ (E3).
Bias correction divides by $1-\beta_2^{\,t}$, so the estimate is right from the first update: $\hat v_t=v_t/(1-\beta_2^{\,t})$.
For example, at β2 = 0.99 the first average is $v_1=0.01\,g_1^2$, and $\hat v_1=g_1^2$.
Without it (torch RMSprop), the first step is $\eta/\sqrt{1-\beta_2}$ instead of η, which is 10 times larger at β2 = 0.99.
The correction factor goes to 1 as $t$ grows, so the two versions differ only early: until the ratio is below 1.1 takes about 175 updates at β2 = 0.99 and 1,750 at 0.999 (§3.6).

#### A11. How did you define convergence empirically?
We avoided calling any curve "converged".
Instead, before the main runs we fixed empirical indicators (`docs/methodology.md` §8; `src/metrics.py: stability_indicators`): diverged (non-finite values), unstable (a probe-loss spike above 2× its running minimum, or a final loss above the initial one), epochs to reach 85/88/90% validation accuracy, the number of epochs in which the probe loss went up, the plateau ratio over the last three epochs, and the trend of the full-batch gradient norm.
Every run falls into one of four pre-registered categories: diverged, unstable, did not reach 85%, or normal (`src/analysis.py: outcome`).
A run that plateaus at poor accuracy does not count as successfully optimized.
The full-batch gradient norm on the probe set is our empirical counterpart of the theorems' $\lVert\nabla f\rVert$.

#### A12. Can your experiments prove convergence?
No. Convergence in the theorems is a statement about $T\to\infty$, and we train for 10 (or 40) epochs; a curve can change after we stop. The theorems also need conditions we do not meet: a decaying step size $\eta_1/\sqrt t$, the special initialization, a β2 that satisfies condition (4) (about $1-\beta_2\le10^{-9}$ for $n=391$ even before constants), and fixed batches (`docs/paper_analysis.md` §11.2).
We also measure a different quantity: the ℓ2 norm of the gradient on a 10,000-image probe subset, not the ℓ1 norm of the full gradient.
In no configuration did the gradient norm approach zero (smallest geometric means about 0.4–0.5; results_analysis §10).
So we only describe finite-time behaviour that is "consistent with" or "not consistent with" the paper's picture.

#### A13. How did you prevent data leakage?
1. The validation images are a fixed, stratified part of the official training set, disjoint from the 50,000 training images; the indices and their SHA-256 are committed in `splits/` and checked at every load (`src/data.py: load_split`; `tests/test_data.py`).
2. The normalization statistics come from the 50,000 training images only (`src/data.py: pixel_stats`; `test_normalization_uses_training_split_only`).
3. Every choice (best epoch, best α, tuned learning rate, final configuration) uses validation accuracy, with rules fixed in advance (D-012).
4. `src/evaluate.py` refuses to load the test set unless `results/summaries/model_selection.json` is committed and unchanged; only it and the demo read the test files.
5. The selection was committed (b6492d1) before the test evaluation (8009876), and `scripts/verify_results.py` checks this order.
6. No test result was ever used to change anything.

#### A14. Why did you use multiple random seeds?
One run can be lucky or unlucky, because the initial weights and the batch order change the result.
With 3 seeds (42, 123, 2026) we report mean ± sample SD and see the spread; in the β2 × batch-size table the SD of best validation accuracy is between 0.03 and 0.51 points `[table_rmsprop_beta2_batch]`.
The seeds are matched: the same seed gives the same initial weights and batch order for every optimizer and β2, so we compare configurations seed by seed and call a difference "consistent" only if all three seeds agree in sign (`src/analysis.py: paired_difference`).
Three seeds are too few for p-values, so we report none (methodology §10).
More seeds are future work.

#### A15. Why might batch size affect the results?
(1) Noise: a smaller batch gives a noisier gradient.
(2) Number of updates: one epoch has $n=\lceil50{,}000/B\rceil$ updates, which is 6,250 at $B=8$, 1,563 at 32 and 391 at 128.
(3) Memory in images: β2's memory is about $1/(1-\beta_2)$ updates, so at $B=8$ and β2 = 0.8 the step sizes depend on only about 40 images.
(4) Theory: Remark 2's sufficient condition $1-\beta_2\le O(n^{-3.5})$ gets stricter as $n$ grows, so smaller batches "need" a β2 closer to 1 (paper p.7).
Our data go in that direction (results_analysis §3).
Because equal epochs are not equal updates, we also compared at equal numbers of updates (milestones and X5).

#### A16. How did you ensure fair optimizer comparisons?
For the same seed, every optimizer starts from the same initial weights (checked with a hash in every run; `scripts/verify_results.py` check 4) and sees the same batch order (`src/data.py: EpochBatcher`).
The data, epochs, ε ($10^{-8}$), weight decay (none), precision (float32) and device (MPS) are the same.
We report two comparisons: one shared learning rate of $10^{-3}$ (Stage D), clearly labelled as untuned and unfair to SGD, and the same tuning budget for every optimizer (X3, rule D-012 b: a seed-42 grid {1e-4, 1e-3, 1e-2}, plus one ×10 step if the winner is at an edge).
Differences are computed seed by seed.
What remains unfair: SGD's chosen rate (0.1) is again at the edge of what was tried, SGD has no momentum, and every run is only 10 epochs long (results_analysis §5, §11).

#### A17. What are the limitations of your project?
- Scope: one dataset, one small CNN, 3 seeds (so only "consistent sign" claims, no significance tests), 10 epochs, and a five-value β2 grid, so the intervals are coarse (results_analysis §11).
- Gap to the theory: the theorems assume a decaying step size, the special initialization and a β2 far closer to 1 than any value we used; our main grid uses a constant learning rate and zero initialization.
- Comparisons: SGD's tuned rate is at the edge of the tried range and SGD had no momentum; X1 (Adam β1 = 0) and X4 (schedules) were run only at batch size 128.
- The "unstable" rule is relative, so it is oversensitive at very small losses (X5).
- One machine (MPS): bitwise reproducible there, expected to agree only within a tolerance elsewhere; timings are only descriptive.
- Selection: the selected configuration is a near-tie with β2 = 0.95, and each seed gives a single test number.
- We did not measure the theory's constants ($D_0$, $D_1$, $L$) or check condition (4).

#### A18. What happens if the results disagree with the original paper?
We report the disagreement as it is: the protocol was fixed in advance, so we cannot change the analysis to make it agree (`docs/methodology.md`, change log).
A disagreement is a result: it tells us where the paper's empirical pattern carries over and where it does not.
In our case the β2 intervals agree with Table 2, but there is no collapse: our small-β2 runs at batch size 8 end at 84.30% and 85.77% final validation accuracy after 10 epochs (and are still getting worse), while the paper's stayed at 10% (results_analysis §9).
We list possible reasons without claiming them as proven: an easier dataset, a small CNN without batch normalization against ResNet-18 with batch normalization frozen in eval mode, 10 against 100 epochs, a constant against a decaying learning rate, and torch RMSprop against Adam β1 = 0.
Also, Table 2 is itself an empirical result (a coarse grid, a few runs), so a different outcome on another problem does not contradict any theorem.

#### A19. How can the project be improved?
- More seeds (so that statistical tests become meaningful), longer training with a decaying learning rate, and a finer β2 grid between 0.95 and 0.99 at batch size 8 (results_analysis §12).
- Implement the paper's Algorithm 1 initialization, to separate the effect of the initialization from the effect of β2.
- Other architectures (with batch normalization) and harder datasets, for example CIFAR-10 with a small ResNet, to see whether our "softer" behaviour becomes the paper's collapse.
- A wider SGD learning-rate range, and SGD with momentum.
- Two further ideas from this guide (not in the analysis): run Adam β1 = 0 at batch size 8, where the β2 effect is strongest, and add an absolute threshold to the "unstable" rule.

#### A20. What exactly does the paper prove, and what is only conjectured?
Proved, under the paper's assumptions (`docs/paper_analysis.md` §7–8): full-batch RMSprop reaches stationary points for any β2 in (0, 1) (Theorem 4.1); randomly shuffled RMSprop with step size $\eta_1/\sqrt t$, the special initialization and a β2 close enough to 1 (condition (4)) reaches a bounded region that shrinks as β2 → 1 (Theorem 4.3); in the realizable case ($D_0=0$) it reaches stationary points (Corollary 4.1).
Remark 2 says that condition (4) means $1-\beta_2\le O(n^{-3.5})$ in the worst case.
Conjectured or only empirical: that a practical critical threshold β2* exists (abstract), that zero initialization behaves the same in the long run (p.3), and the "divergence" side of the phase transition, which rests on Reddi et al.'s example (Reddi et al., 2018) and on simulations. The theorem gives a *sufficient* condition, not a necessary one: it does not say that a smaller β2 must fail. The authors themselves note a large gap between their bound and practical β2 values (Remark 2).

#### A21. Your main grid uses a constant learning rate, but the theory needs a decaying one. Why?
Our research question is empirical: how does β2 affect RMSprop as people commonly use it, and a constant learning rate is a common default.
A constant rate also keeps one less variable changing between stages.
We tested schedules separately in X4: the original code's per-epoch $1/\sqrt e$ schedule gave the same accuracy as a constant rate, and the per-update $1/\sqrt t$ reading was much worse, mainly because its steps were 18–32 times smaller `[table_schedules]`, D-023.
Even with a decaying rate, our runs would still not satisfy the theorems (zero initialization, condition (4), batches re-formed every epoch), so a schedule alone would not make them a test of the theorem.
We list this gap as a limitation.

#### A22. Why is your main optimizer torch RMSprop and not the paper code's Adam with β1 = 0?
Our plan uses standard `torch.optim.RMSprop` for the primary experiments, with β2 mapped to `alpha` (`docs/methodology.md` §5).
This is the optimizer that PyTorch users get when they ask for "RMSprop", so the results are useful in practice.
We did not ignore the paper's version: `adam_b1zero` is in Stage D and, in extension X1, at all five β2 values at batch size 128, paired seed by seed with the RMSprop runs.
That comparison found nearly the same accuracy, but a consistently higher training loss for RMSprop (question C7).
The schedules of X4 also include Adam β1 = 0 with the original code's per-epoch schedule, the closest match to the authors' setup.

#### A23. Why did you write the methodology before running the experiments?
If the research questions, indicators, thresholds and selection rules are chosen after seeing the results, it becomes easy (even without meaning to) to pick the analysis that looks best.
So `docs/methodology.md` was committed to git before any main run; the commit history shows the date.
Every later change needs a dated entry in its change log: for example, the relabelling of `iter_invsqrt` and the pre-declaration (D-023) that X4's per-update arm would be read as a scale effect, both made before any X4 run.
The validation-accuracy thresholds (85/88/90%) were fixed after a 2-epoch pilot and before that commit; pilot runs are never reported as results (methodology §8).

### 6B. Questions about our code

#### B1. What does `EpochBatcher` do, and why did you not use `DataLoader`?
`src/data.py: EpochBatcher` produces the mini-batch indices.
Every call of `epoch()` draws a new random permutation of all training indices with `torch.randperm` and splits it into batches of `batch_size`; the last batch may be smaller, as with `DataLoader(shuffle=True, drop_last=False)` (`tests/test_data.py::test_batcher_uses_every_sample_once_per_epoch`).
It uses its own `torch.Generator`, seeded with seed + 1 in `src/train.py: run_training`, so the order depends only on the seed, not on the optimizer, β2, the learning rate or other code that uses randomness.
The permutation does not even depend on the batch size: the same seed gives the same image order at batch sizes 8, 32 and 128, only cut into batches differently.
Its generator state is saved in `last.pt` (`state_dict`, `load_state_dict`) for exact resume.
We did not use `DataLoader` because all images fit on the GPU as one tensor; this removes the per-image overhead that would dominate the run time of such a small CNN (D-005).

#### B2. Why do the probe gradients not leak into training?
`src/metrics.py: probe_metrics` computes the full-batch gradient on the 10,000 probe images by calling `backward()` chunk by chunk, so it does write into `p.grad`.
But it calls `model.zero_grad(set_to_none=True)` before and after, so these gradients are deleted before it returns; `tests/test_metrics.py::test_probe_metrics_equal_the_full_batch_gradient` checks that every `p.grad` is `None` afterwards.
It never calls `optimizer.step()`, so the optimizer state ($v$) is never touched.
In the training loop every update starts with `optimizer.zero_grad(set_to_none=True)` and a fresh `backward()` on the mini-batch (`src/train.py: run_training`), so only mini-batch gradients are ever used.
The evaluations also do not use the batcher's random generator, so they cannot change the batch order.
Finally, the probe images belong to the training split anyway, and probe numbers are never used for any choice.

#### B3. How is a run identified, and how do you avoid training the same configuration twice?
`src/experiment_runner.py: finalize` first calls `canonicalize`, which fills in defaults and blanks out hyperparameters the optimizer does not use (for example β2 for SGD).
It then hashes only the experimental fields listed in `IDENTITY_FIELDS` (optimizer, learning rate, β1, β2, momentum, ε, weight decay, batch size, epochs, seed, schedule, split id, model, loss and a few more) with `src/utils.py: stable_hash` (SHA-256 of JSON with sorted keys, first 8 hex characters).
The run id is a readable name plus this hash, for example `rmsprop_b2-0.99_bs32_lr0.001_const_e10_s42-37f24cb9`.
The stage name, device and logging settings are not part of the hash, so when Stage C and Stage D ask for the same configuration they get the same run id (`tests/test_runner.py::test_run_id_ignores_stage_and_measurement_settings`).
`Runner.ensure` skips a run whose `summary.json` says completed or diverged, and `run_stage` removes duplicates inside a stage (D-010).
That is why the shared configurations were trained only once (111 unique runs; results_analysis §1).

#### B4. How does resume work, and how do you know it is exact?
After every epoch, `src/train.py: run_training` writes `experiments/checkpoints/<run_id>/last.pt` atomically (temporary file, then rename).
It holds the weights, the optimizer state (including $v$), the batcher's generator state, the epoch, the update count, the best validation accuracy and all metric rows.
On restart, if `last.pt` exists and its config hash matches, everything is restored, and step-log rows written after the checkpoint are dropped because that epoch will be repeated.
An unreadable `last.pt` (for example, half-written after a crash) is moved aside and the run starts again.
When a run completes, `final.pt` is written and `last.pt` is deleted.
`tests/test_training.py::test_resume_gives_exactly_the_same_run` trains 3 epochs in one go, and 1 + 2 epochs with a resume in between, and checks that the metrics (except timings), the step logs and the final weights are identical (on the CPU).

#### B5. What does `test_bias_corrected_manual_rmsprop_equals_adam_with_beta1_zero` prove?
The test trains two copies of a tiny network (Linear 5→8, Tanh, Linear 8→3) for 50 steps on changing mini-batches: one copy with `torch.optim.Adam(betas=(0, β2))`, the other with our `ManualRMSprop(bias_correction=True)`, for β2 ∈ {0.9, 0.99, 0.999} (`tests/test_optimizers.py`).
After every step, all weights must agree within a relative tolerance of $10^{-6}$.
`ManualRMSprop` has no momentum, so this shows that Adam with β1 = 0 is RMSprop with zero-initialized $v$ plus bias correction, with ε added after the corrected square root.
Together with `test_manual_rmsprop_matches_torch_over_many_steps` (the same class *without* bias correction equals torch RMSprop), it shows that bias correction is the only difference between our `rmsprop` and our `adam_b1zero`.
It does not prove anything about convergence or about Fashion-MNIST: it is a numerical check of the update rules on a toy problem.
The exact identity of §3.6 then follows by algebra.

#### B6. Why does `evaluate.py` refuse to run before the selection commit?
`src/evaluate.py: main` first calls `selection_commit()`, which asks git whether `results/summaries/model_selection.json` is tracked (`git ls-files --error-unmatch`) and unchanged since the last commit (`git diff --quiet HEAD`).
If not, the script stops with an error before `load_test_data` is ever called (the flag `--allow-uncommitted` exists only for testing the code).
The reason is test isolation (D-013): a commit is a dated record that the choice was fixed before anyone saw a test result, and an edited, uncommitted selection file would break that link.
The commit hash is stored in `results/summaries/test_results.json`, and `scripts/verify_results.py` checks that the test evaluation happened after the first commit of the selection file.
`tests/test_evaluate.py::test_refuses_to_touch_the_test_set_before_the_selection_is_committed` checks the refusal by making the test fail if `load_test_data` is called.

#### B7. How do the selection rules (a)–(d) work in the code?
- **(a) Best α for Stage D** (`src/experiment_runner.py: Runner.select_best_mean`): among RMSprop runs at batch size 128, lr $10^{-3}$, constant, 10 epochs, the β2 with the highest mean best validation accuracy over the 3 seeds; a β2 with a diverged seed is not eligible, a missing seed makes the selection wait, and a tie goes to the lower SD.
  It chose 0.99, logged in `experiments/selections.json`.
- **(b) Tuned learning rate for X3** (`Runner.run_tune_lr`, `Runner._best_lr`): seed 42 on {1e-4, 1e-3, 1e-2}; if the winner is at an edge, one more ×10 step beyond that edge; diverged runs are not eligible (in the code, a tie goes to the smaller rate); then seeds 123 and 2026 at the chosen rate.
- **(c) Final model** (`src/analysis.py: candidates_for_selection`, `select_final_model`): among all 10-epoch configurations with 3 completed seeds, the highest mean best validation accuracy, with ties going to the lower SD; written to `results/summaries/model_selection.json`.
- **(d) Demo model:** the seed-42 best-validation checkpoint of (c), saved by `src/evaluate.py: save_demo_model` as `models/final_model.pt`.
- All four rules use validation data only and were fixed before the main runs (D-012; `tests/test_runner.py`, `tests/test_analysis.py`).

#### B8. How do you guarantee identical initial weights for every optimizer?
`src/model.py: build_model(seed)` creates the model on the CPU right after `torch.manual_seed(seed)`, inside `torch.random.fork_rng`, so the caller's global random state is not changed (`tests/test_model.py::test_build_model_leaves_global_random_state_alone`).
Because the model is built on the CPU and moved to the GPU only afterwards, the initial weights are the same on every device.
Every run stores `init_hash`, a SHA-256 of the initial weights (`parameter_hash`), in `config.json` and `summary.json`.
`scripts/verify_results.py` (check 4) confirms one hash per seed over all 111 runs.
`tests/test_training.py::test_optimizers_start_from_the_same_weights_and_batches` also checks that RMSprop and Adam see the same first mini-batch loss for the same seed.

#### B9. How is divergence detected, and what happens to a diverged run?
In `src/train.py: run_training`, every 10 updates (`log_every`) the mini-batch loss and the global gradient norm are logged; if either is not finite (NaN or infinity), the status becomes `diverged` and training stops before that update is applied.
At the end of each epoch, `evaluation_row` also checks the probe loss, the probe gradient norm, the validation loss, the weight norm and all weights, and any non-finite value also means `diverged`.
A diverged run is kept with all its records and a `failure_reason` in `summary.json`; raw records are never deleted or edited (D-010).
It is not eligible for any selection rule.
`tests/test_training.py::test_divergence_is_detected_and_recorded` forces a divergence with SGD at lr $10^{30}$.
In our experiments, no run diverged.

#### B10. Why is there a `ManualRMSprop` if the experiments use `torch.optim.RMSprop`?
`src/manual_rmsprop.py: ManualRMSprop` writes the RMSprop update in a few readable lines, so we can explain the algorithm without reading PyTorch's internal code.
Our plan asks for it: a small, documented implementation, compared with `torch.optim.RMSprop` over several consecutive updates, with checks of the ε position and the zero start.
The tests also compare its bias-corrected version with `torch.optim.Adam(betas=(0, β2))`, so they confirm exactly what our two main optimizers compute (§3.7).
It is registered as `manual_rmsprop` in `src/optimizers.py`, but no experiment uses it (methodology §5).
It also rejects invalid settings, such as `alpha` ≥ 1.

#### B11. How can someone check that a number in the report comes from the raw records?
Each run folder in `experiments/runs/` holds `metrics.csv`, `steps.csv` and `summary.json`, which are never edited by hand.
`src/analysis.py` reads only these files, aggregates them (`aggregate`, `paired_difference`), and writes the tables in `results/tables/` and the file `macros.tex`, from which the report takes its numbers.
Every figure has a sidecar CSV with exactly the plotted numbers (`src/plotting.py: save_figure`).
`scripts/verify_results.py` works independently (it does not import `src/analysis.py`): it re-checks every summary against its `metrics.csv`, recomputes the 15 cells of the β2 × batch-size table and the heatmap data from the raw summaries, and passed 6/6 checks (`results/summaries/verification_checks.json`).
So a number can be followed back: report → macro or table → `results/summaries/all_runs.csv` → `summary.json` → `metrics.csv`.

### 6C. Questions about our results

#### C1. What happens at batch size 8 when β2 ≤ 0.95?
The epoch training loss is lowest at epoch 2 (β2 = 0.8), 2–3 (0.9) or 4–5 (0.95) and then *rises*; the probe loss went up in 4–6 of the 10 epochs per seed, and over the last three epochs it rose by about 10–15% on average over seeds (2–33% in single runs) (mean plateau ratio −0.10 to −0.15; results_analysis §2).
The full-batch gradient norm at the end is large and grows as β2 shrinks: geometric means 12.8 (β2 = 0.8), 5.5 (0.9) and 2.1 (0.95), against 0.52 (0.99) and 0.46 (0.999) (results_analysis §2, fig11).
The final training loss is 0.516, 0.400 and 0.296, against 0.145 at β2 = 0.99 `[table_rmsprop_beta2_batch]`.
With β2 ≥ 0.99, the training loss keeps falling and the gradient norm stays near its initial value (about 0.3–0.6).
A possible explanation (not proven): with a short memory (about 5 updates, or 40 images, at β2 = 0.8), each weight's step size follows the mini-batch noise, which may keep the weights moving inside a large region instead of settling.
This is qualitatively like the paper's bounded region that shrinks as β2 → 1, but it is an analogy, not a test of the theorem.
No run diverged.

#### C2. Why does the heatmap of best validation accuracy understate the effect of β2?
The heatmap (fig08) shows the *best* validation accuracy over the 10 epochs, i.e. the peak.
At batch size 8 with a small β2 the peak comes early (epochs 1–2 for β2 = 0.8) and the model then gets worse, so the best value hides the later decline (results_analysis §2).
Compare the measures at batch size 8 between β2 = 0.8 and 0.99: best validation accuracy rises from 88.38 to 91.35% (about 3 points), but final validation accuracy rises from 84.30 to 90.76% (about 6.5 points), final training loss falls from 0.516 to 0.145, and the gradient norm from 12.8 to 0.52 `[table_rmsprop_beta2_batch]`, results_analysis §2.
So when you present, show the training-loss curves (fig03) and the gradient norm (fig11) next to the heatmap. A warning in the other direction: the heatmap's colour scale covers only the observed range, so small differences can *look* large (`src/plotting.py: figure_heatmap_batch_beta2`); always read the numbers.

#### C3. Why is β2 = 0.999 slightly worse than 0.99?
Observation: the final training loss at β2 = 0.999 is higher than at 0.99 in all three seeds at batch sizes 8, 32 and 128 (0.169 vs 0.145, 0.160 vs 0.118, 0.200 vs 0.163), and at batch size 128 the best validation accuracy is lower in 3/3 seeds (90.93 vs 91.66%) `[table_rmsprop_beta2_batch]`, results_analysis §2.
There are two possible explanations, and the study does not separate them: (1) torch RMSprop has no bias correction, so the first steps are about 31.6× lr, and they stay above 1.1× the bias-corrected size for about 1,750 updates (about 4.5 epochs at batch size 128); (2) a memory of about 1,000 updates reacts slowly when gradient sizes change.
A hint, not a test: with bias correction (Adam β1 = 0), the gap between 0.999 and 0.99 is smaller (final training loss 0.172 vs 0.156; best validation accuracy 91.42 vs 91.61%) than for torch RMSprop (0.200 vs 0.163; 90.93 vs 91.66%) `[table_optimizers_fixed_lr]`, so both mechanisms may play a role.
This result goes against H1 ("a larger β2 is more stable") at the top of our grid.

#### C4. Why is batch size 128 flat?
At batch size 128, β2 from 0.8 to 0.99 gives best validation accuracy of 91.45–91.66% and final training loss of 0.163–0.164, with seed SDs of 0.20–0.45 points `[table_rmsprop_beta2_batch]`.
The paired training-loss difference between 0.99 and 0.8 is mixed across seeds; only the gradient norm is lower for 0.99 in 3/3 seeds (results_analysis §2).
Only β2 = 0.999 is worse (90.93%).
A possible explanation: each update averages 128 images, so the gradients are less noisy, and there are only 391 updates per epoch; Remark 2's direction says that fewer mini-batches per epoch need a smaller β2, so every β2 from 0.8 up may already be "large enough" here.
We cannot say what happens below 0.8, or with much longer training at β2 values other than 0.9 and 0.99 (X5 used only those two).

#### C5. Do your results match the paper's Table 2? What is different?
The intervals coincide, but the quantities differ: at batch size 8 our late-training loss trend changes between β2 = 0.95 and 0.99, and at batch size 32 between 0.8 and 0.9 (in 2 of 3 seeds), the same intervals in which the paper's CIFAR-10 accuracy jumps (Table 2; results_analysis §9; the paper's misprinted "batch size 16" must be read as 32, `docs/paper_analysis.md` §9.3). Our accuracy changes gradually, so we saw no phase transition in the paper's sense; with only four shared grid points the coincidence is weak evidence.
The direction also matches: smaller batches need a larger β2.
What is different: (1) no collapse — the paper's small-β2 runs at batch size 8 stayed at 10% (chance level), while ours end at 84.30–85.77% final validation accuracy after 10 epochs, still getting worse, and instead get worse over time; (2) β2 = 0.999 and batch size 128 were not in the paper's grid; for us, 0.999 is slightly worse and batch size 128 shows no β2 effect.
Be careful: a five-value grid only gives coarse intervals, the paper's setting differs (Adam β1 = 0, ResNet-18 with eval-mode batch normalization, 100 epochs, a decaying learning rate), and a matching interval is a qualitative agreement, not a confirmation of a theorem.
Also, our Adam-β1 = 0 comparison (X1) was only run at batch size 128, so we did not test whether the paper's optimizer would collapse at batch size 8 on our data.

#### C6. SGD was far behind at the shared learning rate. Is that fair?
At lr $10^{-3}$, the same for all optimizers, SGD reaches only 76.25 ± 0.49% best validation accuracy and never reaches 88% in 10 epochs, against 91.49–91.66% for RMSprop (β2 = 0.99), Adam, and Adam β1 = 0 (β2 = 0.99) `[table_optimizers_fixed_lr]`, results_analysis §5.
That comparison is unfair to SGD, which needs a much larger learning rate, so it is labelled as a fixed-learning-rate comparison only.
With the same tuning budget (X3), SGD's seed-42 grid gave 28.60% (1e-4), 76.82% (1e-3) and 86.97% (1e-2); the best was at the edge, so the pre-registered single ×10 extension tried 0.1 (91.23%), and three seeds at 0.1 give 90.94 ± 0.49% `[table_tuned_lr]`.
So with equal tuning, SGD is 0.5–0.7 points behind on validation after 10 epochs (results_analysis §5).
Because 0.1 is again the edge of what was tried, and SGD had no momentum, our tuned result may underestimate SGD.
On the test set: 74.79 ± 0.35% at lr $10^{-3}$ and 89.97 ± 0.60% at lr 0.1 `[table_test_results]`.

#### C7. What did you find when comparing RMSprop with Adam β1 = 0?
At batch size 128 and lr $10^{-3}$, paired by seed `[table_rmsprop_vs_adam_b1zero]`: the difference in best validation accuracy (RMSprop − Adam β1 = 0) is within about ±0.15 points for β2 ≤ 0.99 (with a small consistent −0.14 at 0.9), and −0.50 ± 0.35 points at 0.999 (consistent).
RMSprop's final training loss is higher in all three seeds at every β2, and the gap grows with β2: +0.001, +0.005, +0.007, +0.007 and +0.028.
In the first ~100 updates, RMSprop's mini-batch loss drops slightly faster; then the curves overlap, and no early loss spike was seen (fig16; results_analysis §6).
Mechanism (mathematics, §3.6): Adam β1 = 0 is torch RMSprop with the learning rate and ε multiplied by $\sqrt{1-\beta_2^{\,t}}$, so RMSprop's early steps are larger, and its warm-up lasts longer at a larger β2.
So H4 is supported for the training loss (small but consistent) and mostly not supported for accuracy.

#### C8. What did the learning-rate schedules show?
At batch size 128 (X4, `[table_schedules]`): the original code's per-epoch $1/\sqrt e$ schedule gives the same best validation accuracy as a constant rate (RMSprop 91.60 ± 0.19 and 91.61 ± 0.15 vs 91.45 ± 0.20 and 91.66 ± 0.20 at β2 = 0.9 and 0.99), a slightly higher final training loss (about 0.18 vs 0.16, because the late steps are smaller), and smoother training (max spike ratio 1.03–1.04 vs 1.08–1.13).
The per-update $1/\sqrt t$ schedule is much worse: 84.55 ± 0.09% and 85.03 ± 0.15%, with a final training loss of about 0.43.
Before running X4 we declared (D-023) that this arm would be read as a step-size **scale** effect, because its average learning rate is 18–32 times smaller than the others.
So it does not show that the $1/\sqrt t$ *shape* is bad.
None of these runs reproduces the theoretical setting (results_analysis §7).

#### C9. What did X5 show, and why were 4 of its 6 runs flagged "unstable"?
X5 trained batch size 128 for 40 epochs (15,640 updates) to compare it with batch size 32 for 10 epochs (15,630 updates) `[table_matched_updates]`.
Best validation accuracy: 91.95 ± 0.08 vs 91.56 ± 0.22% at β2 = 0.9, and 91.83 ± 0.09 vs 91.86 ± 0.34% at β2 = 0.99.
So batch size 32's advantage at equal epochs largely disappears at equal updates (results_analysis §3).
The 40-epoch runs nearly fit the training data (final training loss 0.020 ± 0.001).
Four of the six were flagged "unstable" (spike ratios 2.05–3.21×) because our rule is relative: at such a small loss, a doubling is a small absolute change.
The flag is reported as defined, but it is not comparable with the 10-epoch flags, and this is a limitation of the rule (results_analysis §1, §11).

#### C10. What is the test accuracy of your selected configuration, and how sure are you that it is the best one?
Rule D-012 (c) picked RMSprop, β2 = 0.99, batch size 32, lr $10^{-3}$, constant, 10 epochs, with mean best validation accuracy 91.86 ± 0.34%; on the test set its three best-validation checkpoints reach 91.26 ± 0.17% `[table_test_results]`.
It was effectively tied with β2 = 0.95 at batch size 32 (91.85 ± 0.25%); the rule simply takes the higher mean, and the 0.01-point difference is far smaller than the seed SD (results_analysis §8).
So we do not claim that 0.99 is better than 0.95 at batch size 32.
We did not evaluate β2 = 0.95 on the test set, and we must not do it now to "choose again", because that would use the test set for selection.
The selection was committed (b6492d1) before the test set was first loaded.

#### C11. Which classes are hardest for your model?
The demo model (seed 42 of the selected configuration) has 91.26% test accuracy (fig13; results_analysis §8).
Shirt is the hardest class (74.7% correct), followed by Pullover (84.3%) and Coat (86.7%).
The largest confusions are Shirt → T-shirt/top (117 images), T-shirt/top → Shirt (75), Shirt → Coat (72) and Pullover → Shirt (69).
These are upper-body garments that look similar in small 28 × 28 grayscale images.
This is a property of the data and the model, and it is not related to β2.

#### C12. Does the learning rate interact with β2?
For RMSprop at batch size 128 `[table_lr_sweep]`: lr $10^{-4}$ is too slow (87.39 ± 0.49 and 87.61 ± 0.40% best validation accuracy for β2 = 0.9 and 0.99), $10^{-3}$ is best (91.45 ± 0.20 and 91.66 ± 0.20%), and $10^{-2}$ is worse and spikier (89.77 ± 0.25 and 89.57 ± 0.47%; mean max spike ratio 1.31 and 1.53; one unstable run). β2 = 0.99 beats 0.9 consistently at $10^{-4}$ and $10^{-3}$, but the sign is mixed at $10^{-2}$ (results_analysis §4).
The learning rate changes accuracy by about 4 points, while β2 changes it by only about 0.2 points here.
So H3 is only weakly supported: with 3 seeds, this interaction is suggestive, not established.

#### C13. Why is the test accuracy lower than the validation accuracy?
For the selected configuration, the mean best validation accuracy is 91.86% and the test accuracy 91.26%, a drop of about 0.6 points (results_analysis §8).
This is expected: both the configuration and the checkpoint epoch were chosen by validation accuracy, so the validation number is optimistically biased (we picked the best-looking point among many).
The test set was never used for any choice, so 91.26 ± 0.17% is the honest estimate.
The same pattern appears for a reference configuration: RMSprop β2 = 0.99 at batch size 128 has 91.66% validation and 91.02 ± 0.04% test accuracy `[table_optimizers_fixed_lr]`, `[table_test_results]`.

#### C14. Did any run diverge? Which runs were "unstable"?
No run diverged: all 111 runs completed with finite values (results_analysis §1).
Seven runs were flagged unstable by the pre-registered rule (a probe-loss spike above 2× its running minimum): X2 batch size 8, β2 = 0.8, seed 2026 (4.50×); C batch size 32, β2 = 0.999, seed 42 (2.09×), where at epoch 8 the probe loss rose from 0.177 to 0.364 and validation accuracy fell to 85.2% before both recovered; E lr $10^{-2}$, β2 = 0.99, seed 42 (2.41×); and 4 of the 6 X5 runs (2.05–3.21×).
The X5 flags happen at very small losses and are not comparable with the others (C9).
"Unstable" is a descriptive flag for a finite run, not a statement about divergence in the theorems' sense.

#### C15. Per update or per epoch: which batch size learns faster?
After the same 3,910 updates `[table_equal_updates]`: batch size 128 (10 epochs) reaches 90.66–91.23% validation accuracy, batch size 32 (2.5 epochs) 89.76–90.19%, and batch size 8 (0.63 epochs) 86.47–87.75%.
So per update, larger batches make more progress, because each update uses more images.
Per epoch, batch size 32 matches or beats 128 for β2 ≥ 0.9, and batch size 8 is behind unless β2 ≥ 0.99 (results_analysis §3).
This is why the number of updates is a confounder when we compare accuracy *between* batch sizes; it does not change the β2 ranking *within* one batch size.

### 6D. Questions about the reproduction (ResNet-18, CIFAR)

#### D1. Which part of your project is the reproduction, and which is the additional analysis?
The reproduction re-runs the paper's own experiment: ResNet-18 on CIFAR-10, compared with its Tables 2 and 3 (`reproduction/`, results_analysis §13).
The additional analysis has two parts: the CIFAR-100 prediction, and the Fashion-MNIST study with 111 runs (sections B–F of the demo).

#### D2. Why did you copy the strange settings of the released code, like frozen BatchNorm?
To reproduce the paper's numbers, we need the paper's setting, and the paper's numbers come from that code (`docs/original_code_analysis.md`).
A "cleaner" ResNet would test a different setting. The frozen BatchNorm, the 1000-way output layer, Adam with β1 = 0 and the per-epoch learning-rate decay are all in the released code; we re-implemented them without copying its code (it has no license).

#### D3. You trained 20 epochs, the paper 100. Is that still a reproduction?
For Table 3, yes: it reports epoch 10, and our runs pass epoch 10, so the comparison is direct and matches within 0.5 points for RMSprop.
For Table 2, only approximately: our values at β2 = 0.99 are close (97.5–99.7% vs 99.7–99.8%), but some middle settings were still improving at epoch 20 (bs 32, β2 = 0.9: 76.25% at epoch 10, 81.03% at epoch 20, paper 96.72% after 100). That is why our thresholds are one grid step higher at batch sizes 16 and 32.

#### D4. How did you define the "threshold"?
Per batch size, the smallest β2 whose final training accuracy reaches 90% of the best one in that row (seed means).
We wrote this rule down before the CIFAR-100 runs (`reproduction/notes/registered_prediction.md`). Applied to the paper's own Table 2, it gives the paper's reading (0.99, 0.95, 0.9), which is a good check of the rule (`tests/test_reproduction.py`).

#### D5. Why are there SGD runs with momentum 0.9 and with momentum 0?
The first SGD runs used our training script's default, momentum 0.9. The released code uses momentum 0, although its README says "with momentum".
With momentum 0 we match the paper's Table 3 (63.87% vs 65.89% train at batch size 16); with 0.9 we get 91.47%. We report both and compare only momentum 0 with the paper (D-025).

#### D6. Why do some settings have 3 seeds and others only 1?
Colab time was limited. Seed 0 covers the whole grid; extra seeds were added only next to the thresholds, where one run is least reliable (the paper's own SD at batch size 8, β2 = 0.95 is 32 points).
On CIFAR-10, our seeds agree on which side of the cutoff each setting is, but single runs can vary a lot near it (bs 16, β2 = 0.9: 53.8–68.8%).

#### D7. Your CIFAR-100 prediction failed. Is that a problem?
No. A pre-stated prediction is useful because it can fail.
With seed 0 alone it looked "partly" true, but a second seed moved two settings across the cutoff, and with seed means the thresholds are equal to CIFAR-10's.
This fits the idea that the threshold depends on the number of mini-batches per epoch (both datasets have 50,000 training images, so the count is equal), not on the number of classes. With two seeds, a small effect is not excluded.

#### D8. Does the reproduction explain why Fashion-MNIST did not collapse?
Partly. In the paper's setting, the collapse at batch size 8, β2 = 0.8 happens by epoch 6, so 10 epochs would have been enough to see one. Training length alone is therefore an unlikely reason.
The remaining differences (dataset, architecture with frozen BatchNorm, optimizer variant, schedule) were not separated.

---

## 7. Before-submission checklist

Tick every item yourselves.

### 7.1 Re-run and check
- [ ] **Tests:** `.venv/bin/python -m pytest -q`.
  Every test should pass (the MPS test needs an Apple GPU; the dashboard tests need Streamlit).
- [ ] **Demo:** `.venv/bin/streamlit run demo/app.py`, open http://localhost:8501 and visit all six sections.
  Try the prediction demo with a few test images.
  Also try the fallback `.venv/bin/python -m src.demo_cli --index 0`, and test both without internet before the presentation.
- [ ] **Independent checks:** `.venv/bin/python scripts/verify_results.py` must report 6/6 checks passed.
  The script rewrites `results/summaries/verification_checks.json`; commit that file if it changed.
- [ ] Optional: `bash scripts/run_smoke_test.sh` (a tiny 2-epoch pipeline check; not a result).

### 7.2 Read the report and the slides against the tables
- [ ] Every number in the report, the slides and the speaker notes matches `results/tables/*.md` or `results/tables/macros.tex` exactly.
- [ ] Note: the gradient-norm values in `macros.tex` (keys `...-gradnorm`) are *arithmetic* means ± SD, for example 12.995 at batch size 8, β2 = 0.8, while `docs/results_analysis.md` quotes *geometric* means (12.8).
  Use one of them consistently and say which.
- [ ] Every "consistent" means "same sign in all three matched seeds".
- [ ] Observations and possible explanations are clearly separated, and no slide says "RMSprop converged" or "diverged" in the theorem's sense.
- [ ] Figure 18 and the dashboard's β2 section are labelled as mathematical illustrations.
- [ ] Every equation on the slides is in §4 of this guide, and you can explain each symbol.

### 7.3 Check the names and fill in the last placeholders
- [ ] Your names, the course (Machine Learning CS436/536), the university (Binghamton University), the instructor (Adnan Siraj Rakin) and the date (5 December 2026) are correct in `README.md`, the report and the slides.
- [ ] This guide: the "[Add your own reason here]" parts of A1 and A2, if you use them.

### 7.4 Be able to explain every decision in `DECISIONS.md`
| Decision | What to say in one sentence |
|---|---|
| D-001 Project location | `~/Desktop/ML Final Project`; every script quotes the path because it contains spaces. |
| D-002 Training on Colab (replaced by D-022) | The first plan; it was dropped when the benchmark showed that the Mac's GPU runs everything in under an hour. |
| D-003 Batch size 8 as an extension | The paper saw its β2 transition at batch sizes 8–32 on CIFAR-10, so batch size 8 tests that regime. |
| D-004 Python 3.13 venv | It was the newest interpreter on the machine; exact versions are pinned in `requirements.txt`. |
| D-005 In-memory data pipeline | The data are small, so they stay on the GPU as tensors; the batcher behaves like a shuffling `DataLoader` without its per-image overhead. |
| D-006 Train/validation split | 50,000/10,000, stratified with seed 0, hash-checked; a probe subset for full-batch measurements; the test set only after selection. |
| D-007 Normalization | Mean and SD from the training split only, to avoid leakage. |
| D-008 Full data in every stage | The benchmark showed the full data were affordable, so no subset was needed. |
| D-009 Matched seeds | The same seed gives the same initial weights and batch order for every optimizer, which allows paired comparisons. |
| D-010 Run identity and resumption | The run id is a hash of the experimental fields; identical configurations run once; unfinished runs resume exactly; failed runs are kept. |
| D-011 Numerical settings | float32, TF32 off, deterministic algorithms, ε = $10^{-8}$ for every adaptive optimizer. |
| D-012 Selection rules fixed in advance | So that no rule could be chosen after seeing the results (rules a–d, question B7). |
| D-013 Test isolation | The selection file must be committed before `evaluate.py` touches the test set (question B6). |
| D-014 Reporting rules | Mean ± sample SD with each seed shown, the consistent-sign rule, no p-values with n = 3. |
| D-015 Metrics and indicators | Defined in `docs/methodology.md` and committed before any main run. |
| D-017 LaTeX toolchain | BasicTeX without extra algorithm packages, so algorithms are written as numbered equations. |
| D-018 No upstream code reuse | The authors' repository has no license, so we only read and cite it. |
| D-019 Local tool caches | All caches stay inside the project folder (`scripts/env.sh`). |
| D-020 Paper files | The PDFs are kept locally, not redistributed, with their SHA-256 recorded. |
| D-021 Device for the main experiments | The benchmark showed MPS is fast and reproducible on this machine; devices are never mixed in one comparison. |
| D-022 Train locally | The whole plan takes under an hour on the Mac's GPU, so Colab was not needed; it remains an optional way to reproduce the runs. |
| D-023 Schedule labels and X4's per-update arm | The per-update $\eta_1/\sqrt t$ is not the paper's mini-batch schedule; its result was pre-declared as a scale effect; `adam_b1zero` is "Algorithm 2 style". |
| D-024 Add a reproduction | The course also asks for a reproduction; the ResNet-18 / CIFAR runs re-create the paper's Tables 2–3 in the released-code setting, copied in unchanged with checksums. |
| D-025 Extra Colab runs | SGD with momentum 0 (as in the released code) and more seeds next to the thresholds; the seed list was corrected before training. |

### 7.5 Final preparation
- [ ] Practise all questions in §6 aloud, especially A6, A12, A13, B5, B6, C3, C5 and C10.
- [ ] Both students can explain every part; do not split the project so that each person knows only half.
- [ ] Commit everything, and check that `git status` is clean before you submit.
