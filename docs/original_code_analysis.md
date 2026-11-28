# Original code analysis: `soundsinteresting/RMSprop` at commit d4eef8f

*Written on 2026-11-27 for spec §6 (Phase One). This file covers the upstream code and how it maps to the paper. The paper itself is analysed in `docs/paper_analysis.md`.*

**Sources (all read-only):**
- Upstream clone: `external/RMSprop-upstream/`, at commit `d4eef8feb28afcbf79a8bb787834e08f04749e07`.
- The paper: `references/shi2021_rmsprop_iclr.pdf` (10 pages), cited as "p. N".
- The supplementary appendix: `references/shi2021_rmsprop_supplementary.pdf` (32 PDF pages), cited as "Supp. p. N". Its pages are numbered 11–42, so the printed number is the PDF page + 10. We cite the printed number.
- PyTorch 2.14.1 sources in an existing local venv (`torch/optim/rmsprop.py`, `torch/optim/adam.py` and others), cited as `rmsprop.py:L`, `adam.py:L`, and so on.
- The PyTorch documentation pages for RMSprop and Adam. The "stable" URL now redirects to the 2.15 docs.

**Labels used in this file:**

| Label | Meaning |
|---|---|
| **[code]** | Verified by reading the upstream file at the pinned commit (`file:line`). |
| **[run]** | Verified by a small computation we ran ourselves. These are scratch checks, not project code. Appendix A lists them. |
| **[paper]** | Stated in the paper or the supplementary, with a page reference. |
| **[proved] / [conjectured] / [empirical]** | The status of a convergence claim, as the paper itself presents it. |
| **Not determinable** | Neither the code nor the paper settles the question. |

We **did not run** the upstream scripts. Every statement about what they do comes from reading the code, plus the checks in Appendix A.

**Licence rule:** the repository has no licence (§1). This file never reproduces more than one or two short lines of it at a time, each with attribution. Everything else is described in our own words with a `file:line` reference.

## Notation (read this first)

| Symbol | Meaning |
|---|---|
| θ | The vector of all trainable weights. The paper writes it as *x*. |
| t | The update counter: t = 1 is the first optimizer step, t = 2 the second, and so on. |
| g_t | The mini-batch gradient used at update t. |
| η | The learning rate, also called the step size. The PyTorch docs write it as γ ("lr"). |
| β2 | Decay rate of the moving average of squared gradients. **PyTorch's RMSprop calls it `alpha`.** |
| β1 | Decay rate of Adam's moving average of the gradients (its "first moment"). β1 = 0 switches it off. |
| v_t | The moving average of squared gradients (the "second moment"). |
| m_t | The moving average of gradients. |
| ε | A small constant added to the denominator. |
| n | The number of mini-batches per epoch. |
| e | The epoch index counted from 0, as in the code's `for epoch in range(...)`. |
| k | The epoch index counted from 1, as in the paper's Algorithm 1, so k = e + 1. |

All squares, square roots, products and divisions of vectors are taken element by element (the paper writes "∘"). So every weight gets its own effective step size.

---

## 1. Repository facts

**Repository and commit**

| Item | Value | How verified |
|---|---|---|
| URL | https://github.com/soundsinteresting/RMSprop | The paper links it on p. 8 [paper]; `git remote -v` [code] |
| Pinned commit | `d4eef8feb28afcbf79a8bb787834e08f04749e07` | `git -C external/RMSprop-upstream log -1` [code] |
| Commit date | 2021-01-25 11:39:53 +0800 | Same command |
| Author, message | "Huijun", "updated parameter setting of toy model" | Same command |
| Is it still the newest commit? | Yes. On 2026-11-27 the remote `HEAD` is the same SHA. | `git ls-remote` [run] |
| GitHub metadata | Created 2020-09-25. Last push 2021-01-25T03:39:54Z. Default branch `master`. **`"license": null`.** | GitHub REST API, 2026-11-27 [run] |
| History | 18 commits between 2020-09-25 and 2021-01-25 | `git log` [code] |

When the analysed files last changed:
- `cifar_resnet.py` and `cifar_resnet_SGD.py`: commit 4fef75c (2020-10-03).
- `losssurface/*.py`: commit 991ee92 (2020-10-02).
- `README.md`: commit 5fa5064 (2020-10-05).
- The two 2021 commits touch only MATLAB files: e469949 changed `reddiexample.m` ("fixed an issue pointed out by Juntang"), and d4eef8f changed `nonrealizable.m` [code].

**Licence status: none.**
- None of the 24 tracked files is a `LICENSE` or `COPYING` file [code], and GitHub's API reports `license: null` [run].
- GitHub's documentation on licensing a repository says that without a licence, "the default copyright laws apply, meaning that you retain all rights to your source code", and that "no one may reproduce, distribute, or create derivative works from your work". It also says GitHub users may view and fork a public repository (https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository, read 2026-11-27).

What this means for us:
- We may read the code and cite it, but we may not copy, adapt or redistribute it.
- This matches DECISIONS.md D-018. The clone sits in the git-ignored `external/` folder.
- Our implementation (`src/`) is written from the paper's equations and the PyTorch documentation.
- This document quotes at most one or two short upstream lines at a time, each with attribution.

**Inventory of the 24 tracked files** [code]

| Path | Lines | Purpose (our description) | Paper item, per the README | In our scope? |
|---|---|---|---|---|
| `README.md` | 34 | Lists the files and which figure or table each one produces | — | yes |
| `cifar_resnet.py` | 190 | ResNet-18 on CIFAR-10, trained with `torch.optim.Adam` with β1 = 0 | Tables 2–3, Adam columns (README:26). Also Supp. Figure A1(a), which the README does not mention. | **yes, the main file** |
| `cifar_resnet_SGD.py` | 191 | The same script with `torch.optim.SGD` | Tables 2–3, SGD column. Also Supp. Figure A1(b). | yes |
| `losssurface/mnist.py` | 220 | Trains a small CNN on MNIST with Adam (β1 = 0) for β2 ∈ {0.99, 0.8}, saving a checkpoint every epoch | Figure 2 (README:34) | yes |
| `losssurface/network.py` | 133 | Model classes. Only `CNNMnist` is used. | Figure 2 | yes |
| `losssurface/modeloperations.py` | 175 | Arithmetic on network weights viewed as vectors, plus helpers the pipeline never uses | Figure 2 | yes |
| `losssurface/model2data.py` | 162 | Builds the 2-D plane, the loss grid and the trajectory coordinates, and saves them as `.txt` | Figure 2 | yes |
| `losssurface/instructions.txt` | 1 | A single sentence | — | yes |
| `reddiexample.m` | 102 | Counter-example (1): a phase diagram over β2 and C | Figure 1 | brief only |
| `realizable.m` | 156 | A realizable toy problem | "Figure A2" per the README; Figure A3 in the supplementary | brief only |
| `nonrealizable.m` | 75 | A non-realizable toy problem, run with RMSprop, AMSGrad and SGD | "Figure A3" per the README; Figure A4 in the supplementary | brief only |
| `JS-GAN-code/` (13 files) | 1,687 (`wc -l`) | GAN training and evaluation (FID, IS, PRD) | Table 4 (Supp. p. 12) | no, out of scope |

---

## 2. README claims vs the actual code

| README line | What the README says (paraphrased unless quoted) | What the code or paper shows | Verdict |
|---|---|---|---|
| 2 | The repository is the official implementation of "RMSprop can converge with proper hyper-parameter". | The paper's title is "RMSprop Converges with Proper Hyper-Parameter" (p. 1). The paper links this repository (p. 8). | Title wording differs |
| 6 | `cifar_resnet.py` is the RMSprop/Adam code for CIFAR-10 on ResNet, Section 5. | Adam with β1 = 0 (`cifar_resnet.py:176,185`). Section 5 is on pp. 7–9. | Accurate |
| 8 | `cifar_resnet_SGD.py` is "SGD algorithm with momentum". | `momentum=beta_1` with `beta_1 = 0` (`cifar_resnet_SGD.py:176,186`), so this is plain SGD. | **Inaccurate** |
| 10 | `reddiexample.m` runs Adam on counter-example (1) of Reddi et al., Section 1. | β1 = 0 (`reddiexample.m:65`). Eq. (1) is on p. 1 and Figure 1 on p. 2. | Accurate |
| 12 | The "JSGAN-code folder" is for Appendix A.1. | The folder is named `JS-GAN-code`. In the camera-ready supplementary the GAN experiments are **A.2** (Supp. p. 12); A.1 is "Comparison of RMSprop and SGD". | Folder name and appendix number differ |
| 14 | `realizable.m` is for "the realizable example (6), presented in Appendix A.2". | The camera-ready supplementary has this example as problem **(5)** in **A.3** (Supp. p. 12). Its equation (6) is the condition of Theorem B.2 (Supp. p. 15). | Numbering differs |
| 16 | `nonrealizable.m` is for Appendix A.3. | The non-realizable example is **A.4** (Supp. pp. 13–14). | Numbering differs |
| 18 | "Losssurface folder" | The folder is `losssurface`, in lower case. | Name differs |
| 20 | The scripts do not depend on other scripts, and need only standard packages such as PyTorch. | `losssurface/mnist.py:11` imports `network`. `model2data.py:12–13` imports `modeloperations` and `network`. `modeloperations.py:8` needs scikit-learn. `JS-GAN-code` is several modules, and its `fid.py` imports TensorFlow. | True only for the CIFAR and MATLAB files |
| 24 | Figure 1 comes from running `reddiexample.m` with its default settings. | The top-level function calls `plot_map()` (`reddiexample.m:16`), which sweeps β2 and C and saves `result.png` (line 59). | Accurate |
| 26 | Tables 2 and 3 come from "cifar_renet.py and cifar_renet_SGD.py". | The files are `cifar_resnet.py` and `cifar_resnet_SGD.py`. | Typo, twice |
| 26 | Each setting (β2 and batch size) was run 3 times, and the mean and SD computed. | There is no loop over settings or repetitions. β2 and the batch size are hard-coded constants (`cifar_resnet.py:160,177`). No seeds are set. The repository contains no code that aggregates runs. | **Cannot be verified from the code** |
| 26 | "The learning rate is fixed as 1e-3 in this experiment." | The rate starts at 1e-3 (`cifar_resnet.py:185`) but is reset to 1e-3/√(1+epoch) after every epoch (`cifar_resnet.py:94–96`). See §3.8. | **Inaccurate** |
| 28 | Table 4 comes from the JS-GAN code, 3 repetitions per β2; see `readme_gan.txt`. | `readme_gan.txt` exists. By default `vanillaGAN.py` uses Adam with β1 = 0.5 and decays the learning rate after 50k iterations (§6). | Partly accurate |
| 30 | Figure A2 comes from `realizable.m`; the default β2 = 0.999 gives "Figure A2(d)". | In the camera-ready supplementary, the panels for β2 = 0.1, 0.9, 0.99 and 0.999 are **Figure A3** (Supp. p. 13). Figure A2 there is an illustration of the update direction. `realizable.m:10` does use β2 = 0.999. | Figure number differs |
| 32 | Figure A3 comes from `nonrealizable.m`; the default (RMSprop, β2 = 0.999) gives "Figure A3(a)", and changing the algorithm gives the other panels. | The camera-ready figure is **Figure A4** (Supp. p. 14), and its panels differ by starting point and plot type, not by algorithm. `nonrealizable.m:9–19` runs RMSprop, AMSGrad and SGD together in one figure. | Matches neither the current code nor the figure numbering |
| 34 | Figure 2 comes from the loss-surface experiment; "see instruction.txt". | The file is `losssurface/instructions.txt` and holds one sentence, with no run order. No plotting script for Figure 2 exists at the pinned commit (§5.6). | Partly accurate |

The README says nothing about three paper items:
- **Table 3's "10-th epoch" measurement.** See §3.9.
- **Supp. Figure A1 (300 epochs).** It needs the epoch count at `cifar_resnet.py:186` changed from 100 to 300.
- **Supp. Figure A5 (ρ histograms).** No code for it exists in the repository: a search for "rho" finds nothing [code].

---

## 3. Walkthrough of `cifar_resnet.py`

### 3.1 Execution order [code]

The file is a script: everything below line 151 runs at import time.

| Lines | Content |
|---|---|
| 1–10 | Imports |
| 12–13 | CIFAR-10 class names |
| 17–49 | Helpers `imshow`, `show_some_pictures`, `random_test`, **never called** (§3.12) |
| 51–125 | `train(...)` |
| 127–149 | `train_accuracy`, `test_accuracy` |
| 152–158 | Device selection and memory printout |
| 160 | Batch size |
| 162–174 | Data |
| 176–177 | β1 and β2 |
| 180–183 | Model |
| 184–185 | Loss and optimizer |
| 186 | The `train(...)` call for 100 epochs |
| 188–189 | Saving the final weights |

### 3.2 Data [code]

- CIFAR-10 comes from torchvision and downloads to `./data` (lines 166–167, 171–172). It has 50,000 training and 10,000 test images, with exactly 5,000 training and 1,000 test images per class (CIFAR-10 dataset page, https://cave.cs.toronto.edu/kriz/cifar.html, read 2026-11-27).
- **Preprocessing** (lines 162–164): `ToTensor()` scales pixels to [0, 1]. `Normalize` then uses mean 0.5 and SD 0.5 for each RGB channel, mapping each pixel x to 2x − 1, so inputs lie in [−1, 1]. These are fixed constants, not statistics computed from CIFAR-10.
- **No augmentation**: there is no random crop or flip. Training and test images get the same transform.
- **Training loader** (lines 168–169): `shuffle=True`, `num_workers=0`. It keeps the default `drop_last=False`, so the last, smaller mini-batch is kept. At batch size 32 an epoch has ⌈50,000/32⌉ = 1,563 mini-batches, and the last one holds 16 images [run].
- **Test loader** (lines 173–174): `shuffle=False`.

### 3.3 Model [code, run]

- **Line 180:** `torch.hub.load('pytorch/vision:v0.6.0', 'resnet18', pretrained=False)` (upstream `cifar_resnet.py:180`, d4eef8f). This downloads torchvision's model code at the git tag v0.6.0 and builds ResNet-18 with random weights.
- **The v0.6.0 definition** (`torchvision/models/resnet.py` at tag v0.6.0, read 2026-11-27) has:
  - `num_classes=1000` as its default;
  - a 7×7 convolution with stride 2, then a 3×3 max-pool with stride 2;
  - `BasicBlock` layers `[2, 2, 2, 2]`, then adaptive average pooling and `fc = Linear(512, num_classes)`;
  - Kaiming-normal initialization for convolutions, and BatchNorm weight 1 and bias 0.
- **Consequences**, checked with torchvision 0.29.2, whose ResNet-18 has the same architecture:
  1. **1000 outputs for a 10-class problem.** On a 32×32 batch the output shape is (batch, 1000) [run].
     - `nn.CrossEntropyLoss` (line 184) applies a softmax over all 1000 outputs. A uniform prediction would therefore give a loss of ln 1000 ≈ 6.91, against ln 10 ≈ 2.30 for a 10-way head.
     - The accuracy functions take the argmax over all 1000 outputs (lines 134, 146). Predicting an index ≥ 10 always counts as wrong.
  2. **Parameter count** [run]:
     - 11,689,512 with the 1000-way head and 11,181,642 with a 10-way head.
     - The difference is 507,870 = 990 unused output rows × (512 weights + 1 bias).
     - The 990 extra rows get gradients only through the softmax normalization.
  3. **Spatial size.** The ImageNet-style stem (stride-2 convolution plus max-pool) shrinks a 32×32 image to 8×8, and after `layer4` the feature map is 1×1 [run].
- **An unused CIFAR-style ResNet.** The repository also contains a CIFAR-style ResNet-18 in `losssurface/network.py:100–133`, with a 3×3 stride-1 stem, no max-pool and 10 outputs. The CIFAR scripts do not use it.
- **Settings the paper does not state.** The paper says only "we use ResNet-18" (p. 8). The 1000-way head and the eval-mode BatchNorm (next section) are not mentioned.

### 3.4 BatchNorm and `net.eval()` [code, run]

**The fact.** Line 181 calls `net.eval()`. Nothing in `cifar_resnet.py` or `cifar_resnet_SGD.py` ever calls `net.train()` [code: grep finds only line 181].

**The mechanism**, in torch 2.14.1:
- A BatchNorm layer uses the statistics of the current mini-batch only in training mode. In eval mode it normalizes with its stored running statistics (`batchnorm.py:196–203`).
- It updates those stored statistics only in training mode (`batchnorm.py:205–209`).
- The stored statistics start at mean 0 and variance 1 (`reset_running_stats`, `batchnorm.py:91–97`).

**What this means here.** The ResNet-18 has **20** BatchNorm layers [run]. For the whole run, each one computes

```
y = γ · (x − 0) / √(1 + 1e-5) + β  ≈  γ·x + β        (per channel)
```

The learnable scale γ starts at 1 and the shift β at 0, and both are still updated by the optimizer.

We checked this directly [run]. We put a fresh ResNet-18 in eval mode and took two Adam(β1 = 0) steps. Afterwards all 20 layers still had running mean 0, running variance 1 and `num_batches_tracked` 0, but `bn1.weight` (γ) had changed.

**Consequences.** We describe them without guessing whether they were intended.
1. **No batch-statistics normalization at any time.** In effect, the network trains as a ResNet-18 whose BatchNorm layers are plain learnable per-channel affine maps (a scale and a shift).
2. **No train/eval mismatch.** Training and evaluation use the same function, so the logged accuracies (§3.9) measure exactly the network being trained.
3. **No coupling between samples.** Each image's loss depends only on that image and the weights, not on the other images in its mini-batch. The mini-batch loss is therefore an average of fixed per-sample functions, which is the finite-sum structure f = Σ_j f_j of the paper's eq. (3) (p. 3). In training mode, BatchNorm would make each sample's loss depend on its batch-mates.
4. **The paper does not mention this setting** (p. 8). Table 2's numbers are for this configuration. Whether the β2 transition would look the same with training-mode BatchNorm is **not determinable** from the code.
5. torchvision's ResNet-18 has no dropout, so eval mode changes only the BatchNorm layers.

### 3.5 Optimizer [code]

- **Line 185:** `optim.Adam(net.parameters(), lr=0.001, betas=(beta_1, beta_2), eps=1e-08, weight_decay=0, amsgrad=False)` (upstream `cifar_resnet.py:185`, d4eef8f).
- **Values:** `beta_1 = 0` (line 176). `beta_2 = 0.9` at this commit (line 177). ε = 10⁻⁸, no weight decay, no AMSGrad.
- **Other settings require editing the file.** There is no command-line interface and no loop, so the other β2 values and batch sizes of Table 2 can only come from editing lines 177 and 160.
- torch's Adam accepts β1 = 0 because it requires 0 ≤ β1 < 1 (`adam.py:62–63`). The update equations are in §7(b).

### 3.6 Loss [code]

`nn.CrossEntropyLoss()` (line 184), with the default reduction: the mean over the mini-batch.

### 3.7 Training loop [code]

- **Each mini-batch** (lines 64–75): move the data to the device, `zero_grad`, forward pass, loss, `backward`, `optimizer.step()`. That is one update per mini-batch.
- **Globals.** `train()` reads the global names `optimizer`, `criterion` and `trainloader`, which are defined later at module level.
- **Update counts** [run]: one run of 100 epochs makes 156,300 updates at batch size 32, 312,500 at 16 and 625,000 at 8.

### 3.8 Learning-rate schedule [code, run]

- **The code.** After every epoch, lines 94–96 run `p['lr'] = initial_lr/np.sqrt(1+epoch)` (upstream `cifar_resnet.py:96`, d4eef8f). Here `initial_lr = 0.001` (line 186), and the condition `epoch % 1 == 0` (line 94) is always true.
- **The effect.** The optimizer starts with lr = 10⁻³ (line 185). The end of epoch e writes the rate that epoch e + 1 will use, so:

```
learning rate during epoch e (counted from 0) = 10⁻³ / √max(1, e)
```

This formula holds for every epoch e = 0, …, 99 [run].

| Epoch e (from 0) | Learning rate used during epoch e | Relative to 10⁻³ | Value written at the end of epoch e (line 96) |
|---|---|---|---|
| 0 | 1.000000e-3 | 1.0000 | 1.000000e-3 |
| 1 | 1.000000e-3 | 1.0000 | 7.071068e-4 |
| 2 | 7.071068e-4 | 0.7071 | 5.773503e-4 |
| 3 | 5.773503e-4 | 0.5774 | 5.000000e-4 |
| 4 | 5.000000e-4 | 0.5000 | 4.472136e-4 |
| 5 | 4.472136e-4 | 0.4472 | 4.082483e-4 |
| … | … | … | … |
| 99 (last) | 1.005038e-4 | 0.1005 | 1.000000e-4 (never used) |

*Computed in pure Python by replaying lines 94–96 [run].*

What the table shows:
- **Epochs 0 and 1 both use 10⁻³.** Over 100 epochs the rate falls tenfold.
- **The README's "fixed" claim is wrong** (README:26).
- **The decay is per epoch, not per update.** The rate stays constant inside each epoch.
- **SGD uses the same schedule.** `cifar_resnet_SGD.py` has the same `train()`, so its learning rate decays the same way.

**Comparison with the paper's schedule.**
- The main text says "we choose η_t = η₁/√t" (p. 4).
- Algorithm 1, however, writes the step size as **η_{k∗n}**, used for every inner step i of outer loop k (p. 3, Algorithm 1). Appendix C states: "for each epoch, the step size stays the same" (Supp. p. 16).
- So in the stochastic setting the theory's step size is η₁/√(k·n) throughout epoch k, constant within the epoch.
- Up to the constant factor, the paper's step in 1-indexed epoch k = e + 1 is therefore proportional to 1/√(e+1): 1, 0.7071, 0.5774, 0.5, 0.4472, 0.4082 for e = 0…5. The code's sequence (third column above) is **the same sequence delayed by one epoch**.
- The paper does not say how η₁/√n would be calibrated to the code's 10⁻³. **Not determinable.**
- The paper never states the learning rate used in its CIFAR experiments: not its value, not its schedule (pp. 7–9; Supp. pp. 11–12) [paper]. Only the README (fixed 10⁻³) and the code (above) give it.

### 3.9 Logging, and what "train acc." in Table 2 can mean [code, run]

**What is logged** (lines 55, 78–93):
- `check_interval = 1000`, and a check runs when `i % 1000 == 999`, that is, at every 1000th mini-batch *within* an epoch.
- `running_loss` is reset at the start of each epoch (line 63) and after each check (line 93).
- At each check, the code records three things:
  - the sum of the 1,000 mini-batch losses since the last reset, divided by 1000, which is their mean (line 85). This is a running average taken while the weights change, not a full-dataset loss;
  - the accuracy on **all 50,000 training images** (`train_accuracy`, lines 86 and 127–137);
  - the accuracy on **all 10,000 test images** (`test_accuracy`, lines 88 and 139–149).
- Both accuracies are computed under `torch.no_grad()` with the network still in eval mode (§3.4). Each value is appended as one line to its text file (lines 90–92).

**Checks per epoch** [run]:

| Batch size | Mini-batches per epoch | Checks per epoch | Logged values per 100-epoch run | Mini-batches after the epoch's last check |
|---|---|---|---|---|
| 8 | 6,250 | 6 | 600 | 250 |
| 16 | 3,125 | 3 | 300 | 125 |
| 32 | 1,563 | 1 | 100 | 563 |
| > 50 | < 1,000 | **0** | 0 | — |

- `batch_number = int(6000*8/(batchsize*check_interval))` (line 56) gives 6, 3 and 1 at batch sizes 8, 16 and 32, matching the table. It is used only for the plot's x-axis (line 100).
- At batch size 128, as in our project, the check would never fire.

**"Average training accuracy" (p. 8) and "train acc." (Table 2).**

*Determinable from the code:*
1. **What a single logged training-accuracy value is.** It is the percentage of all 50,000 training images that the current network classifies correctly, in eval mode, at a check point. It is **not** a running average of mini-batch accuracies during training; the code never computes such a quantity.
2. **How many values a run produces:** 600, 300 or 100 (table above).
3. **The last logged value is not the final model's accuracy.** It is measured before the last 250, 125 or 563 mini-batches of epoch 100. The script saves the final weights (lines 188–189) but never evaluates them.
4. **Nothing in the repository repeats runs, sets seeds, or computes means or SDs.**

*Stated outside the code:*
- README:26 says each setting was run 3 times and the mean and SD reported.
- Table 2 shows mean ± SD (p. 8).
- The paper itself does not give the number of runs for Tables 2–3 [paper: searched pp. 1–10]. The supplementary does state 3 repetitions, but only for the GAN (Supp. p. 12).

*Not determinable:*
- **Which logged value(s) of each run enter a Table 2 cell:** the last value, the best value, or an average over some window.
- **What "average" means on p. 8.** The README makes "the mean over the 3 runs" the most direct reading, but the code cannot confirm it, nor rule out extra averaging inside a run.
- **Which SD:** sample (n − 1) or population (n).
- **Whether every run used exactly this committed code.**
- **Which torch, torchvision and GPU versions were used.**

*An observation about Table 2:*
- Several cells are exactly **10.00 ± 0.00**: training and test accuracy at batch size 8, β2 = 0.8 and 0.9 (p. 8).
- This is the accuracy of predicting one class for every image, because both CIFAR-10 sets are class-balanced.
- The code's argmax would produce it, for example, if a run's outputs became all-equal or all-NaN. In torch 2.15.0, `torch.max` returns index 0 for such rows [run].
- Which of these happened is **not determinable**.

**Table 3, "at the 10-th epoch"** (pp. 8–9):
- At batch size 32 this is presumably the 10th logged value, measured after 9 × 1,563 + 1,000 = 15,067 updates, not after 10 full epochs (15,630 updates).
- At batch size 16, epoch 10 has three logged values, measured after 29,125, 30,125 and 31,125 updates. Which one (or their mean) is used is **not determinable**.

### 3.10 Seeds and determinism [code]

- `cifar_resnet.py` sets **no random seed**: there is no `torch.manual_seed`, `np.random.seed` or `random.seed`. It also sets no cuDNN determinism flag. The only seeds in the whole repository outside `JS-GAN-code` are in `losssurface/mnist.py:161–165` [code: grep].
- **Consequences:**
  - Repeated runs differ in initial weights and data order, and possibly in GPU arithmetic.
  - A run cannot be reproduced exactly.
  - The run-to-run spread behind Table 2's SDs mixes all these sources of randomness.

### 3.11 Outputs [code]

- **Six files per run**, all named like `Exp1-<what>-beta1=0;beta2=0.9;bs=32`:
  - three `.txt` files, opened at lines 52–54: training loss, test accuracy and training accuracy;
  - three `.png` files (lines 102–125).
- **The training-accuracy plot also shows the test curve.** Both plots draw on figure 2 (lines 110 and 119).
- **One file is never closed explicitly.** Only the first two text files are closed (lines 97–98), so the training-accuracy file relies on the interpreter to flush and close it at exit.
- **The final weights go to `./cifar_net.pth`** (lines 188–189). The name contains neither β2 nor the batch size, so each run overwrites the previous run's weights in the same working directory.

### 3.12 Deprecated and unused calls [code, run]

| Call | Where | Ever executed? | Status in torch 2.14.1 |
|---|---|---|---|
| `dataiter.next()` | Lines 26 and 36, inside `show_some_pictures` and `random_test` | **No.** Neither helper is ever called [code: grep] | The DataLoader iterator defines only `__next__` (`torch/utils/data/dataloader.py:720`), so `.next()` would raise `AttributeError` if called |
| `Net()` and `torch.load(PATH)` | Lines 42–43, in `random_test` | No | `Net` is not defined anywhere in the file, and `PATH` is assigned only at line 188, so this would also fail |
| `torch.cuda.memory_cached(0)` | Line 158, **module level** | **Yes**, every time CUDA is available | Still present but marked deprecated with a `FutureWarning`. It returns `memory_reserved` (`torch/cuda/memory.py:608–614`). It warns but does not crash. |
| Comment "print every 2000 mini-batches" | Line 79 | — | Stale: the interval is 1000 (line 55) |

`torch.cuda.memory_cached` also appears in `losssurface/mnist.py:172` and `losssurface/model2data.py:161`. Both are inside main blocks and are executed on CUDA.

We did not check whether the v0.6.0 hub entry point still loads under current torch and torchvision; that is not determined here.

---

## 4. `cifar_resnet_SGD.py`: differences from `cifar_resnet.py` [code]

`diff cifar_resnet.py cifar_resnet_SGD.py` shows only three changes:

| Line(s) in the SGD file | Change |
|---|---|
| 177 | `beta_2 = 1`. SGD never uses it. Adam would have refused it anyway, since it requires β2 < 1 (`adam.py:64–65`), but Adam is not called. |
| 185 | The Adam line is commented out. |
| 186 | `optim.SGD(net.parameters(), lr=0.001, momentum=beta_1, dampening=0, weight_decay=0, nesterov=False)` (upstream `cifar_resnet_SGD.py:186`, d4eef8f). With `beta_1 = 0` (line 176) this is **plain SGD**: θ_t = θ_{t−1} − η·g_t. |
| 187 | The output file names drop β2. |

**Everything else is identical:**
- the 1000-way ResNet-18 in eval mode;
- the same data, loss, logging and absence of seeds;
- the same per-epoch decay of the learning rate, so SGD also runs at 10⁻³/√max(1, e).

README:8 says "with momentum", but the code uses momentum 0. The paper calls this column just "SGD" and never states a momentum value (pp. 8–9).

---

## 5. `losssurface/` (MNIST, paper Figure 2)

### 5.1 The pipeline [code]

1. **`mnist.py`** trains the network and saves one checkpoint per epoch for each β2, in `./raw_data/<YYYY-MM-DD-HH>/` (lines 178–185, 69–70).
2. **`model2data.py`** reads a **hard-coded** folder, `./raw_data/2020-10-02-08/` (line 145). It writes `surface.txt`, `x.txt`, `y.txt`, `x_grid.txt`, `y_grid.txt` and `betatwo.txt` into that same folder (lines 126–131).
3. **No script at the pinned commit draws Figure 2** from these files (§5.6).
4. `instructions.txt` contains a single sentence saying the scripts make the loss-surface plot. It gives no run order.

### 5.2 `mnist.py` [code]

**Data:**
- MNIST, normalized with mean 0.1307 and SD 0.3081 (lines 175–177). Batch size 16 (`for batchsize in [16]`, line 186).
- The training loader shuffles (lines 189–190). An epoch has 60,000/16 = 3,750 mini-batches [run]. The supplementary uses the same n = 3,750 for its ρ histograms (Supp. p. 14).
- The test loader also shuffles (lines 196–197); a non-shuffling version is commented out (lines 194–195). Shuffling does not change accuracy.

**Seeds** (lines 161–165): NumPy, torch and CUDA are all seeded with 0, and `cudnn.deterministic = True`. They are set **once**, before the loop over β2.

**Runs:**
- `for beta_2 in [0.99, 0.8]` (line 200), with `beta_1 = 0` (line 203).
- Model `CNNMnist` (lines 205–206).
- Optimizer `optim.Adam(lr=0.001, betas=(beta_1, beta_2), eps=1e-08, …)` (line 214).
- **50 epochs** (line 216).
- The same per-epoch learning-rate decay as the CIFAR script (lines 102–104).

**Checkpoints:**
- Saved at the **start** of every epoch (lines 69–70), as `betatwo<β2>epoch<e>cifar_net.pth`.
- That gives 50 files per β2. File 0 holds the initial weights, and file 49 the weights after 49 epochs.
- **The weights after the 50th epoch are never saved.**

**Logging:**
- `check_interval = 2000` (line 60). At 3,750 mini-batches per epoch, that means one check per epoch, at mini-batch 2,000 [run].
- Each check computes test and training accuracy over the full sets (lines 94–95, 136–158).
- **`mnist.py` never calls `net.eval()`.** The only occurrence, line 210, is commented out. So dropout (§5.3) is **active during these accuracy evaluations**, and the logged accuracies are noisy.
- Smaller points:
  - `batch_number` (line 61) is computed but never used.
  - The plots are saved in the working directory, not in the run folder (lines 116, 125, 133).
  - The training-accuracy plot is labelled "test accuracy(%)" (line 131).
  - The `classes` tuple (lines 15–16) holds CIFAR-10 class names and is unused.
  - `dataiter.next()` appears only in the never-called helpers (lines 29, 39).

**The two runs do not start from the same weights** [code]. In one execution:
1. The seed is set once (lines 161–164).
2. Both networks are built inside the β2 loop (line 206), so the β2 = 0.8 network is built **after** the entire β2 = 0.99 run.
3. That run consumes random numbers. Each shuffled epoch draws a seed from torch's global generator: `RandomSampler.__iter__` calls `torch.empty((), dtype=torch.int64).random_()` when no generator is given (`torch/utils/data/sampler.py:162–165` in 2.14.1). Dropout during training draws random numbers too.
4. So **one execution of the committed script produces two different initial weight vectors.**

The caption of Figure 2 says: "Two trajectories start from the same initialization" (p. 8). The two statements agree only if the published trajectories were produced in some way other than one execution of this script, for example two separate executions. What was actually done is **not determinable**.

### 5.3 The model, `network.py` [code, run]

**`CNNMnist`** (lines 8–24) is the only class the pipeline uses:

| Layer | Details | Output shape |
|---|---|---|
| Input | — | 1 × 28 × 28 |
| `conv1` | 1 → 10 channels, 5×5 kernel | 10 × 24 × 24 |
| max-pool 2, ReLU | — | 10 × 12 × 12 |
| `conv2` | 10 → 20 channels, 5×5 kernel | 20 × 8 × 8 |
| `Dropout2d` (p = 0.5, the default) | line 13 | 20 × 8 × 8 |
| max-pool 2, ReLU | — | 20 × 4 × 4 |
| flatten | — | 320 |
| `fc1`, ReLU | 320 → 50 | 50 |
| dropout (p = 0.5) | line 22, follows `self.training` | 50 |
| `fc2` | 50 → 10 | 10 |
| `log_softmax` | line 24 | 10 |

- **Parameter count** [run, by arithmetic]: 260 + 5,020 + 16,050 + 510 = **21,840**.
- **No BatchNorm**, so the network has no buffers.
- **The log-softmax is applied twice.** The model returns log-probabilities, and then `nn.CrossEntropyLoss` (`mnist.py:213`, `model2data.py:31`) applies log-softmax again. This is harmless. log_softmax(z) = z − logsumexp(z), and the outputs of log_softmax already have logsumexp 0, so applying it a second time changes nothing. The loss equals the ordinary cross-entropy.
- **Unused classes:**
  - `Twohiddenlayerfc` (lines 26–37) appears only in the self-test of `modeloperations.py`.
  - `BasicBlock`, `Bottleneck` and `Resnet` (lines 40–133) form a CIFAR-style ResNet-18 with 10 outputs that no script uses.
  - Lines 52–53 and 70 hold comments in Chinese describing the shortcut connections; they have no effect on the code.

### 5.4 `modeloperations.py`: networks as vectors [code]

The pipeline uses only two functions, which `model2data.py` calls 11 and 10 times:
- **`scalar_mul(c, nets)`** (lines 23–30) returns a copy of the first network whose parameters are Σ_j c_j·θ_j, a linear combination of networks. It combines parameters only, not buffers; `CNNMnist` has none.
- **`inner_p(a, b)`** (lines 34–48) returns Σ over all parameter tensors of the element-wise products, the Euclidean inner product ⟨θ_a, θ_b⟩. Hence ‖θ‖ = √⟨θ, θ⟩.

**Unused by the pipeline:** `mul`, `add`, `net_flatten`, `model_std`, `model_star`, `weight_params_pca`, `grad_over_model`, `rbk` and `nabla_1rbk`. Two of them have visible slips, which do not matter because they are never called:
- `net_flatten` indexes `w_keys[0]` inside its loop (line 57).
- `model_std` builds its "center of mass" with all-zero weights (lines 74–75).

The file imports scikit-learn (line 8).

### 5.5 `model2data.py`: plane, loss grid, projection [code]

**Anchor points.** Let *A* be the β2 value that `os.listdir` happens to return first and *B* the other (lines 103–117). Their order is saved in `betatwo.txt` (line 131).

```
θ_S = first checkpoint of run A   (A's initial weights)        lines 38–40
θ_M = last checkpoint of run A    (A after 49 epochs)
θ_E = last checkpoint of run B    (B after 49 epochs)

c  = (θ_S + θ_M + θ_E) / 3                                     line 52
e1 = (c − θ_S) / ‖c − θ_S‖                                     lines 53, 55–56
u  = (θ_M − θ_E) − ⟨e1, θ_M − θ_E⟩ · e1 ;   e2 = u / ‖u‖       lines 58–60  (Gram–Schmidt)
L  = max(‖θ_S − θ_M‖, ‖θ_S − θ_E‖, ‖θ_M − θ_E‖)                lines 42–47, 54
```

- e1 and e2 are orthonormal, and the plane c + span{e1, e2} contains all three anchor points exactly.
- **Loss grid** (lines 65–75; called with a 20 × 20 grid at line 125). For i, j ∈ {0, …, 19}, the code evaluates the loss at θ_ij = c + a_i·L·e1 + a_j·L·e2, where a_i = 2(i − 9.5)/20 ∈ {−0.95, −0.85, …, 0.95}. That is 400 loss evaluations.
- **Where the loss is measured:**
  - The loss (lines 23–34) is the mean cross-entropy over the loader passed in. The main block passes the **MNIST training set**, in batches of 30,000 (lines 151–155, 162), even though the parameter is named `test_loader`.
  - The networks are in eval mode (`load_models`, line 20, and copies made by `scalar_mul` inherit it), so **dropout is off**.
- **Trajectory projection** (lines 78–89). For every saved checkpoint θ of both runs, the code computes x = ⟨θ − c, e1⟩/L and y = ⟨θ − c, e2⟩/L. This is an orthogonal projection onto the plane, measured in units of L. The distance from the plane is thrown away.
- **Limits of the picture:**
  - It is a 2-D slice through three points of a 21,840-dimensional weight space. Away from those three anchors it does not show the loss along the actual paths.
  - The paper's statement that the large-β2 trajectory "converges to minima" while the small-β2 one "diverges" (p. 8) is an **[empirical]** observation from this picture.
  - Run B's starting point is not an anchor. If it differs from θ_S, as §5.2 implies for one execution, it appears only through its projection.
- Both runs must have the same number of checkpoints (lines 119–121).

### 5.6 History notes [code]

- **The deleted plotting script.** A 35-line `parameterplot.py` existed in commit 47ec4e2 (2020-09-28) and was deleted in commit 885ea24 (2020-10-02). It drew a filled contour of log(loss) with both trajectories, and read a run folder dated `2020-09-24-16`. It is not in the pinned tree.
- **An earlier `mnist.py`** (47ec4e2, at the repository root) differed from the pinned one in three ways:
  - it used **β1 = 0.1**;
  - it set **no seed**;
  - it saved checkpoints after every update.
- **Which run folder?** The current `model2data.py:145` reads `2020-10-02-08`. Line 144 holds a commented-out Windows path to `2020-09-24-16`.
- **Which run produced the published Figure 2 is not determinable.**

### 5.7 Settings the paper does not state for Figure 2

- The paper gives only "MNIST", β2 = 0.8 and β2 = 0.99, and the projection idea (p. 8).
- The model, batch size, number of epochs and learning rate come only from the code: `CNNMnist`, 16, 50, and 10⁻³ with per-epoch decay.
- Supp. A.5 (Figure A5, Supp. p. 14) uses MNIST, batch size 16 and β2 = 0.99, the same setting as `mnist.py`'s first run. The repository has **no code that computes ρ₁, ρ₂ or ρ₃**.

---

## 6. MATLAB and JS-GAN code (out of scope; brief)

Spec §6 says not to spend time on these, so we only record facts that could matter for citations.

| File | What it does [code] | Paper item | Differences from the paper's text |
|---|---|---|---|
| `reddiexample.m` | Counter-example (1) in a fixed cyclic order: the gradient is C when t mod C = 1, otherwise −1 (lines 79–88). β1 = 0 (line 65). Step 1/√k per iteration (lines 64, 93). v starts at 100·C (lines 76–77). No ε. Iterates are clipped to [−1, 1] (lines 94–99). It sweeps β2 = 1 − 10^(−i/10) for i = 1…40 and C = 2…32 over 10⁶ iterations, and labels a run "convergent" when the mean of log₁₀\|x + 1\| over the last quarter is below −2 (lines 20, 30–36). | Figure 1 (p. 2): β1 = 0, η_t = 1/√t | The caption says "distance between x and −1 is smaller than 0.01 on average after 750000 iterations". The code averages log-distances, which is a geometric-mean criterion. The caption does not state how v is initialized. |
| `realizable.m` | One call (line 10): β2 = 0.999, x₁ = 0.01, η₁ = 0.1, step η₁/√k per iteration (line 149), v₀ = 0 (line 120). The components are used in a fixed cyclic order: a random permutation is computed but never used (lines 122, 125, 128). | Supp. problem (5) and Figure A3(d) (Supp. pp. 12–13) | All gradients are half of those in problem (5). RMSprop with v₀ = 0 and ε = 0 is unaffected by that scaling. The supplementary says the runs start at x₁ = 1 (Supp. p. 12); the code starts at 0.01. |
| `nonrealizable.m` | Runs RMSprop, AMSGrad and SGD together (lines 9–19) for 10⁷ iterations, with the step η₁/√(10·⌈k/10⌉) (lines 68, 70). That step stays constant within each pass over the 10 components, which is exactly the η_{k·n} form of Algorithm 1 with n = 10. v starts from the squared component gradients at the starting point (line 39). | Supp. A.4 and Figure A4 (Supp. pp. 13–14) | The code uses `dev = 100`. Its component gradients are 5× the derivatives of A.4's f_j with a = 100. The supplementary states a = 10 (Supp. p. 14). The plot shows x − x*, which matches Figure A4's middle panel. |
| `JS-GAN-code/` | `vanillaGAN.py` trains both networks with `torch.optim.Adam` (lines 68–69). Defaults: β1 = 0.5 and β2 = 0.999 (lines 175–176); learning rate 2e-4 (lines 173–174) with **linear decay to 0 from iteration 50,000** (lines 83–85, 179; `utils.py:7–11`); 100k iterations (line 168); seed 1 (lines 185, 191–193). | Table 4 (Supp. p. 12) | It runs RMSprop only if launched with `--beta1 0`, and the example command (`readme_gan.txt:11`) does not pass it. The supplementary says the learning rate is fixed at 0.0002. `readme_gan.txt` names files that do not exist (`disc_resblocksbnorm.py`, `fid_tf.py`), and `prd_score.py` imports a module `prd` that is not in the folder. |

---

## 7. Mathematical comparison of the update rules

We compare four rules: (a) the paper, (b) the upstream code, (c) PyTorch's RMSprop, and (d) our implementation. Notation is in the table at the top. "Step" always means one optimizer update.

### (a) The paper's Algorithm 1 with β1 = 0, which is RMSprop [paper, p. 3]

```
Problem:  minimize f(x) = Σ_{j=0}^{n−1} f_j(x),   f_j = loss of the j-th (fixed) sample batch   (eq. 3, p. 3)

Initialize:  v_{1,−1} = (1/(1−β2)) · max_j { ∇f_j(x_0) ∘ ∇f_j(x_0) }      (element-wise max over the n batches)
             m_{1,−1} = (1/(1−β1)) · ∇f(x_0)        (irrelevant when β1 = 0, because then m_{k,i} = g_{k,i})

for k = 1, 2, …                                    (epochs)
    draw a random permutation τ_k of {0, …, n−1}
    for i = 0, …, n−1                              (steps within the epoch)
        g_{k,i}   = ∇f_{τ_{k,i}}(x_{k,i})
        v_{k,i}   = β2 · v_{k,i−1} + (1 − β2) · g_{k,i}²
        x_{k,i+1} = x_{k,i} − η_{k·n} · g_{k,i} / ( √v_{k,i} + ε )
    x_{k+1,0} = x_{k,n};   v_{k+1,−1} = v_{k,n−1}

Step size:  η_t = η₁/√t (p. 4), applied as η_{k·n} = η₁/√(k·n) for all n steps of epoch k
            (Algorithm 1 writes η_{k∗n}; Supp. p. 16: "for each epoch, the step size stays the same")
ε:          any ε ≥ 0; the results hold even for ε = 0 (p. 4)
```

**Points to note:**
- **No bias correction.** The authors "replaced the bias correction step in (Kingma & Ba, 2015) with a special initialization" (p. 3). They argue the two "will have the same asymptotic behavior" (p. 3).
- **ε sits outside the square root**, as typeset (p. 3).
- **Two typesetting oddities.** The update's momentum term carries a stray subscript l ("m_{l,k,i}", p. 3). The initialization factor 1/(1−β2) appears as typeset, but in the proof of Theorem 4.3 the initialization term is written β2^{n(k−1)}·(g_{α,1,−1,J})², with no visible 1/(1−β2) factor (Supp. p. 28). We report Algorithm 1 as typeset and leave this notational question to `docs/paper_analysis.md`. Our experiments do not depend on it.
- **The initialization requires a full pass before training.** It takes the maximum over all n mini-batch gradients at x_0. No PyTorch optimizer does this.
- **The same algorithm with zero initialization.** Appendix B gives **Algorithm 2**, "Randomly shuffled Adam with zero initialization and bias correction" (Supp. p. 15). It has the same loop, but m_{1,−1} = v_{1,−1} = 0 and the update is

  ```
  x_{k,i+1} = x_{k,i} − η_{k∗n} · ( m_{k,i} / (1 − β1^{nk+i}) ) / ( √( v_{k,i} / (1 − β2^{nk+i}) ) + ε )
  ```

  Theorems B.1 and B.2 **[proved]** state convergence results for this version "with some minor modifications in the beginning stages", namely a finite t_init (Supp. pp. 15–16). Note one difference of convention: the exponent nk + i equals n at the very first step (k = 1, i = 0), whereas PyTorch's exponent t equals 1 there.

### (b) The upstream implementation: `torch.optim.Adam` with β1 = 0 [code, run]

```
m_0 = 0,  v_0 = 0                                                     adam.py:178–184
for t = 1, 2, …   (t counts every update since the start; adam.py:414)
    m_t = β1·m_{t−1} + (1−β1)·g_t  =  g_t   exactly, since β1 = 0     adam.py:456 (lerp with weight 1)
    v_t = β2·v_{t−1} + (1 − β2)·g_t²                                  adam.py:475
    bias correction for m:  1 − β1^t = 1 − 0^t = 1                    adam.py:530, 533
    v̂_t = v_t / (1 − β2^t)                                            adam.py:531, 535
    θ_t = θ_{t−1} − η_e · g_t / ( √v̂_t + ε )                          adam.py:544–546
          (ε is added AFTER the bias-corrected square root)

η_e = 10⁻³/√max(1, e) during epoch e (cifar_resnet.py:94–96, 185);  ε = 10⁻⁸ (cifar_resnet.py:185)
Mini-batches: DataLoader(shuffle=True), which draws a new sample-level permutation each epoch (cifar_resnet.py:168–169)
```

- **m_t = g_t is exact, not approximate.** In float32, for both PyTorch code paths (single-tensor and `foreach`), `exp_avg` equalled the gradient bit for bit at every step [run]. On CUDA, PyTorch uses the `foreach` path by default: the choice is made at `adam.py:938` through `optimizer.py:170–195`, and `cuda` is a foreach-capable device (`torch/utils/_foreach_utils.py:8–10`). That path (`adam.py:704–798`) implements the same equations.
- **(b) is Algorithm 2 with β1 = 0, except for three things:**
  1. the learning-rate schedule;
  2. the exponent convention (t vs nk + i);
  3. sampling: the DataLoader re-forms the batches every epoch, while Algorithm 2 permutes n fixed batches.
- **(b) is not Algorithm 1**: it has no special initialization.
- The PyTorch docs page for Adam (2.15) shows the same algorithm box, with m₀ = v₀ = 0, bias correction, and ε added after √v̂_t.

### (c) `torch.optim.RMSprop` with momentum = 0, centered = False, weight_decay = 0 [code]

```
v_0 = 0                                                    rmsprop.py:123–125 (docstring line 210)
for t = 1, 2, …
    v_t = α·v_{t−1} + (1 − α)·g_t²                         rmsprop.py:316     (α = the paper's β2)
    θ_t = θ_{t−1} − η · g_t / ( √v_t + ε )                 rmsprop.py:325, 330, 339 (docstring 228–229)
```

- **No bias correction.** The step counter is incremented (`rmsprop.py:305`) but never used in the update.
- **ε sits outside the square root.** The docstring says so: the implementation "takes the square root of the gradient average before adding epsilon (note that TensorFlow interchanges these two operations)" (`rmsprop.py:239–243`).
- **Defaults:** lr = 10⁻², α = 0.99, ε = 10⁻⁸ (`rmsprop.py:34–36`). The PyTorch docs page (2.15) shows the same box: v₀ = 0, no (1 − α^t) term, and θ_t = θ_{t−1} − γ·g_t/(√v_t + ε).
- **PyTorch's `momentum` argument is not Adam's β1.** If set above 0, it accumulates the already-normalized step g/(√v + ε) (`rmsprop.py:332–337`). Adam's β1 averages the raw gradient before normalization (`adam.py:456`). We use momentum = 0, so the difference does not arise.

### (d) Our implementation [code: project `src/`, read 2026-11-27]

- **Primary: (c).** `src/optimizers.py:30–32` builds `torch.optim.RMSprop` with `alpha` = β2, momentum 0, `centered=False`, weight decay 0 and ε = 1e-8 (D-011). Stage C uses a constant η = 10⁻³ (`configs/main_experiments.yaml:7,12`).
- **"Paper-style" comparison: (b)'s update rule.** `src/optimizers.py:37–38` builds `torch.optim.Adam(betas=(0, β2))`. It runs with our schedule: constant, except in extension X4.
- **Educational version.** `src/manual_rmsprop.py:29–73` has v₀ = 0 (line 57) and the moving average at line 62.
  - With `bias_correction=False` it computes `√v + ε` (lines 68–69), which is (c).
  - With `bias_correction=True` it computes `√v/√(1−β2^t) + ε` in the same order of operations as `adam.py:544` (line 66), which is (b)'s update.
- **Tests.** `tests/test_optimizers.py` checks five things:
  - manual = torch RMSprop over many steps;
  - bias-corrected manual = `Adam(betas=(0, β2))`;
  - ε is added outside the square root;
  - the first-step sizes;
  - the upstream schedule's values.

  Result: **18 passed** on 2026-11-27, with torch 2.15.0 in `.venv` [run].
- **Schedules** (`src/optimizers.py:47–65`):
  - `constant`;
  - `upstream_epoch_invsqrt` = η/√max(1, e), which matches §3.8;
  - `iter_invsqrt` = η/√t per update. See §10, note N1.
- **Sampling.** A seeded in-memory batcher draws a new permutation of samples each epoch and keeps the last partial batch (D-005).
- **Not implemented, by design:** Algorithm 1's special initialization.

### Comparison table

| Property | (a) Paper, Algorithm 1 (β1 = 0) | (b) Upstream: Adam(β1 = 0) | (c) torch RMSprop | (d) Ours |
|---|---|---|---|---|
| v at the start | max_j ∇f_j(x₀)² / (1−β2), which needs a full pass at x₀ (p. 3) | 0 (`adam.py:182–184`) | 0 (`rmsprop.py:123–125`) | 0 for all optimizers (via (b), (c) and `manual_rmsprop.py:57`) |
| Bias correction | None; replaced by the initialization (p. 3) | v̂ = v/(1−β2^t); the m-correction equals 1 (`adam.py:530–535`) | None | RMSprop: none. Adam(0, β2): as in (b). Manual: optional flag. |
| ε placement | η/(√v + ε) (p. 3) | η/(√v̂ + ε), after the corrected root (`adam.py:544`) | η/(√v + ε) (`rmsprop.py:325–330`) | As in (c), or as in (b) for Adam(0, β2) |
| ε value | Any ε ≥ 0; the results hold for ε = 0 (p. 4) | 1e-8 (`cifar_resnet.py:185`) | Default 1e-8 | 1e-8 (D-011) |
| Momentum | None (β1 = 0) | None: m_t = g_t exactly | None (momentum = 0) | None for RMSprop, Adam(0, β2) and SGD. The standard Adam baseline uses β1 = 0.9. |
| Step-size schedule | η₁/√(k·n), constant within epoch k (p. 3, p. 4, Supp. p. 16) | 10⁻³/√max(1, e), per epoch (`cifar_resnet.py:94–96`) | Whatever the caller sets | Constant 10⁻³ in the main grid. The upstream and per-update schedules appear only in X4. |
| Sampling | Each epoch, a random permutation of n **fixed** batch functions | DataLoader shuffle: samples are re-permuted every epoch, so batch membership changes, and the last batch is smaller | — (optimizer only) | Seeded sample-level permutation each epoch, last partial batch kept (D-005) |
| Objective per step | One batch function f_{τ_{k,i}}; f is a sum over batches | Mean cross-entropy over a mini-batch | — | Mean cross-entropy over a mini-batch |
| Weight decay | None | 0 | 0 (default) | 0 |

### An exact identity linking (b) and (c)

Suppose both optimizers have seen the same gradient history. Then their v_t are identical, because both start at 0 and use the same moving average with α = β2. The Adam(β1 = 0) step can be rewritten as:

```
η·g_t / ( √(v_t/(1−β2^t)) + ε )  =  η√(1−β2^t) · g_t / ( √v_t + ε√(1−β2^t) )
```

**So Adam(β1 = 0, η, ε) is exactly torch RMSprop with a time-varying learning rate η·√(1−β2^t) and a time-varying ε·√(1−β2^t)** [algebra; also checked numerically: after 200 steps, the bias-corrected manual RMSprop and torch Adam(0, β2) differed by at most 1.1e-16 in float64; run].

In words, the "paper-style" optimizer is RMSprop with a built-in learning-rate **warm-up** factor √(1−β2^t). The factor starts at √(1−β2) and rises to 1.

### First-step size (derivation)

At the first update, both (b) and (c) have v_1 = (1−β2)·g_1², because v_0 = 0.

- **(c) torch RMSprop:**

  ```
  Δθ_1 = −η·g_1 / ( √(1−β2)·|g_1| + ε )  ≈  −( η / √(1−β2) ) · sign(g_1),   when ε ≪ √(1−β2)·|g_1|
  ```

- **(b) Adam with β1 = 0:** v̂_1 = (1−β2)g_1² / (1−β2) = g_1², so

  ```
  Δθ_1 = −η·g_1 / ( |g_1| + ε )  ≈  −η · sign(g_1),   when ε ≪ |g_1|
  ```

- **(a) Algorithm 1 as typeset**, assuming every |∇f_j(x₀)| equals the same |g|. Here η_n = η₁/√n is the step size of the first epoch (k = 1). Then v_{1,0} = β2·g²/(1−β2) + (1−β2)·g², so

  ```
  Δ = −η_n · sign(g) / √( β2/(1−β2) + 1 − β2 )  ≈  −η_n · √((1−β2)/β2) · sign(g)   for β2 near 1
  ```

Measured first steps with torch [run]:
- torch RMSprop moved each weight by 2.2361, 3.1623, 10.0000 and 31.6228 × lr for α = 0.8, 0.9, 0.99 and 0.999. These equal 1/√(1−α).
- Adam(0, β2) moved each weight by 1.000000 × lr.

### Illustration table (mathematical illustration, not experimental data)

> **Mathematical illustration, not experimental data.** It assumes the gradient magnitude |g| is the same at every step (and, for column group (a), the same for every batch), ε → 0, and a constant learning rate η. Computed in pure Python with `/opt/homebrew/bin/python3` [run].
>
> **Formulas.** With zero initialization, v_t = (1 − β2^t)·g². The update size relative to η is |Δθ_t|/η:
> - (c) torch RMSprop: **1/√(1 − β2^t)**
> - (b) Adam(β1 = 0): **1** at every t
> - (a) Algorithm 1 as typeset: **1/√( β2^t/(1−β2) + 1 − β2^t )**

| β2 | (c) t = 1 | (c) t = 10 | (c) t = 100 | (c) t = 1000 | (b) any t | (a) t = 1 | (a) t = 10 | (a) t = 100 | (a) t = 1000 |
|---|---|---|---|---|---|---|---|---|---|
| 0.8 | 2.2361 | 1.0584 | 1.0000 | 1.0000 | 1 | 0.4880 | 0.8364 | 1.0000 | 1.0000 |
| 0.9 | 3.1623 | 1.2391 | 1.0000 | 1.0000 | 1 | 0.3315 | 0.4916 | 0.9999 | 1.0000 |
| 0.95 | 4.4721 | 1.5786 | 1.0030 | 1.0000 | 1 | 0.2291 | 0.2843 | 0.9481 | 1.0000 |
| 0.99 | 10.0000 | 3.2339 | 1.2559 | 1.0000 | 1 | 0.1005 | 0.1051 | 0.1639 | 0.9979 |
| 0.999 | 31.6228 | 10.0225 | 3.2409 | 1.2576 | 1 | 0.0316 | 0.0318 | 0.0332 | 0.0521 |

How to read the table:
1. **Column group (c) is the warm-up ratio.** By the identity above, the ratio (c)/(b) = 1/√(1−β2^t) holds for *any* gradient history, given the same v_t. Only column group (a) depends on the constant-magnitude assumption.
2. **How long the transient lasts.** The ratio is still about 1.26 after 1/(1−β2) steps, because β2^{1/(1−β2)} ≈ e⁻¹. It falls within 10% of 1 only after about 1.75/(1−β2) steps. Exactly, torch RMSprop's ratio reaches ≤ 1.1 after 8, 17, 35, 175 and 1,751 steps for β2 = 0.8, 0.9, 0.95, 0.99 and 0.999 [run].
3. **In our epochs**, at batch size 128 (391 steps per epoch) and 32 (1,563), β2 = 0.999 keeps the ratio above 1.1 for about 4.5 epochs at bs 128 and 1.1 epochs at bs 32. For β2 ≤ 0.99 it lasts at most 0.45 epochs [run].
4. **Algorithm 1 as typeset does the opposite of torch RMSprop.** Its first steps are *smaller* than η. Neither torch optimizer implements it.
5. **When ε matters.** At the first step, ε is negligible for torch RMSprop when |g| ≫ ε/√(1−β2), which is about 3.2e-7 for β2 = 0.999 and ε = 1e-8. For Adam(β1 = 0) it is negligible when |g| ≫ ε. ε also guarantees that a weight whose gradients have so far all been exactly 0 gets a zero update instead of 0/0.

---

## 8. Code-to-paper mapping

Status values:
- **match**: the code does what the paper says;
- **partial**: it agrees in substance with stated differences;
- **mismatch**: the code contradicts the paper;
- **missing**: no code exists for it.

| # | Paper element | Code location (d4eef8f) | Status | Notes |
|---|---|---|---|---|
| 1 | "RMSProp is the special case of Adam with β1 = 0" (p. 3) | `cifar_resnet.py:176,185`; `losssurface/mnist.py:203,214` | match | torch Adam with β1 = 0 gives m_t = g_t exactly (§7b) |
| 2 | Second-moment update v ← β2·v + (1−β2)·g² (Algorithm 1, p. 3) | torch `adam.py:475`, called from `cifar_resnet.py:185` | match | — |
| 3 | Special initialization of v (Algorithm 1, p. 3) | Zero initialization (`adam.py:182–184`) | **mismatch** | The code follows Algorithm 2's zero initialization (Supp. p. 15), which the paper treats separately (Theorems B.1/B.2 [proved]) |
| 4 | No bias correction in Algorithm 1 (p. 3) | Bias correction 1−β2^t (`adam.py:531–544`) | **mismatch** with Algorithm 1; match with Algorithm 2 | Algorithm 2's exponent is nk + i; torch's is t (§7a) |
| 5 | ε added outside the square root; ε may be 0 (pp. 3–4) | `adam.py:544`; ε = 1e-8 at `cifar_resnet.py:185` | match | 1e-8 is one of the paper's "typical" values (p. 4) |
| 6 | Step size η_t = η₁/√t (p. 4), applied per epoch as η_{k∗n} (p. 3; Supp. p. 16) | 10⁻³/√max(1, e) (`cifar_resnet.py:94–96`) | partial | It decays per epoch like 1/√epoch but is delayed by one epoch relative to 1/√k. The η₁/√n ↔ 10⁻³ calibration is not stated. The README claims a fixed rate. |
| 7 | Random shuffling, a permutation of n fixed batches each epoch (Algorithm 1, p. 3) | `DataLoader(shuffle=True)` (`cifar_resnet.py:168–169`) | partial | Samples, not batches, are re-permuted; the last batch is smaller |
| 8 | Finite sum f = Σ_j f_j (eq. 3, p. 3) | Mean cross-entropy per mini-batch (`cifar_resnet.py:184`) | partial | Different scaling convention. With eval-mode BatchNorm, the per-sample losses are fixed functions (§3.4). |
| 9 | CIFAR-10 (p. 8) | `cifar_resnet.py:166–174` | match | No augmentation; normalization 0.5/0.5 |
| 10 | ResNet-18 (p. 8) | `cifar_resnet.py:180–181` | partial | ImageNet-style torchvision v0.6.0 model with a **1000-way head** and **BatchNorm in eval mode throughout**. The paper mentions neither. |
| 11 | β2 ∈ {0.8, 0.9, 0.95, 0.99} (p. 8) | `cifar_resnet.py:177` (= 0.9 at this commit) | match, by editing | No loop or CLI |
| 12 | Batch sizes {8, 16, 32} (p. 8) | `cifar_resnet.py:160` (= 32) | match, by editing | — |
| 13 | 100 epochs (p. 8; Table 2 caption) | `cifar_resnet.py:186` | match | Supp. Figure A1 needs 300, which means editing the same line |
| 14 | "without explicit regularization" (p. 8) | `weight_decay=0` (line 185); no augmentation (lines 162–164) | match | — |
| 15 | Table 2 "train acc." / "test acc." (p. 8) | Full-set accuracies every 1000 mini-batches (`cifar_resnet.py:79–92, 127–149`) | partial | Which logged values feed the table is not determinable (§3.9) |
| 16 | Mean ± SD over runs (Table 2; README:26 says 3 runs) | — | **missing** | No repetition loop, seeds or aggregation code |
| 17 | Table 2/3 "SGD" column (pp. 8–9) | `cifar_resnet_SGD.py:186` | match, with a caveat | Momentum 0 and the same decaying learning rate. README:8's "with momentum" is wrong. |
| 18 | Table 3, accuracy "at the 10-th epoch" (p. 9) | Same logging | partial | At bs 16 there are three values in epoch 10; which one is used is not determinable |
| 19 | Supp. Figure A1: bs 32, β2 = 0.99, 300 epochs (Supp. p. 12) | Both CIFAR scripts | partial | Needs edits to lines 160, 177 and 186; the README does not mention it |
| 20 | Figure 2, MNIST trajectories for β2 = 0.8 vs 0.99 (p. 8) | `losssurface/mnist.py`, `model2data.py` | partial | (i) The "same initialization" claim is not what a single execution produces (§5.2). (ii) The plotting code is absent (§5.6). (iii) The loss is computed on the training set with dropout off. (iv) The trajectory is sampled once per epoch, and its end point is after 49 of the 50 epochs. |
| 21 | Supp. Figure A5, ρ₁/ρ₂/ρ₃ histograms (Supp. p. 14) | — | **missing** | The training setting matches `mnist.py`'s β2 = 0.99 run, but nothing computes ρ |
| 22 | Figure 1, phase diagram (p. 2) | `reddiexample.m` | partial | η_t = 1/√t and β1 = 0 match. The convergence test is a geometric-mean version of the caption's criterion. v starts at 100·C. |
| 23 | Supp. problem (5) and Figure A3 (Supp. pp. 12–13) | `realizable.m` | partial | x₁ = 0.01 vs 1; gradients scaled by ½; cyclic order |
| 24 | Supp. A.4 and Figure A4 (Supp. pp. 13–14) | `nonrealizable.m` | partial | dev = 100 corresponds to a = 100, against a = 10 in the text. Per-epoch η_{k·n} step. |
| 25 | Table 4, GAN (Supp. p. 12) | `JS-GAN-code/vanillaGAN.py` | partial (out of scope) | Defaults: β1 = 0.5 and linear learning-rate decay, against the text's "RMSprop" and "fix the learning rate" |
| 26 | Theory's condition on β2 relative to n (Theorem 4.3, eq. 4; Remark 2, pp. 6–7) | — | not checked | The experiments use a fixed β2 grid. No code evaluates condition (4) or the ρ constants. |
| 27 | Conjectured critical β2* (p. 1, abstract) | Tables 2–3 via the CIFAR scripts | **[conjectured]** in the paper, **[empirical]** support | Finite-epoch accuracies are empirical indicators, not convergence proofs |

---

## 9. Differences between the original setup and our project

| Aspect | Upstream CIFAR scripts | Upstream MNIST (`losssurface/mnist.py`) | Our project |
|---|---|---|---|
| Dataset | CIFAR-10: 50,000 training / 10,000 test, RGB 32×32 | MNIST: 60,000 / 10,000, greyscale 28×28 | **Fashion-MNIST**: 50,000 training / 10,000 validation (a stratified split of the official 60,000) / 10,000 test, greyscale 28×28 (D-006). It appears nowhere in the paper, the supplementary or the repository [code and paper: grep]. |
| Normalization | Fixed 0.5 / 0.5 per channel | Fixed 0.1307 / 0.3081 | Mean and SD of the 50k training split (D-007) |
| Augmentation | None | None | None (D-005) |
| Model | torchvision ResNet-18 (v0.6.0), 1000-way head, 11,689,512 parameters | `CNNMnist`, 21,840 parameters, two dropout layers | `FashionCNN` (`src/model.py`), 105,866 parameters [run, by arithmetic], **no BatchNorm, no dropout** |
| BatchNorm | 20 layers, **eval mode for the whole run** (§3.4) | None | **None**, so train/eval mode has no effect on our CNN |
| Optimizers | Adam(β1 = 0, β2 ∈ {0.8, …, 0.99}); SGD with momentum 0 | Adam(β1 = 0, β2 ∈ {0.99, 0.8}) | **torch RMSprop** as primary, α ∈ {0.8, 0.9, 0.95, 0.99, 0.999}. Also Adam(0, β2) ("paper-style"), Adam(0.9, 0.999), SGD with momentum 0, and a manual RMSprop used only to check understanding (spec §9; `src/optimizers.py`) |
| ε | 1e-8 | 1e-8 | 1e-8 (D-011) |
| Learning rate | Starts at 1e-3, then 1e-3/√max(1, e) per epoch | Same | **Constant 1e-3** in Stages C and D. Stage E uses {1e-4, 1e-3, 1e-2}. The upstream per-epoch schedule (and a per-update one) appear **only in optional extension X4**. |
| Epochs | 100 (300 for Supp. Figure A1) | 50 | 10 (X5: 40) |
| Batch sizes | 8, 16, 32 (p. 8); 32 at this commit | 16 | 32 and 128 (core); 8 (extension X2, D-003) |
| Mini-batches per epoch, n | 6,250 / 3,125 / 1,563 | 3,750 | 1,563 (bs 32), 391 (bs 128), 6,250 (bs 8) |
| Sampling | DataLoader shuffle, last partial batch kept | Same | Seeded in-memory permutation per epoch, last partial batch kept (D-005) |
| Seeds | **None** | 0, set once for both runs | 42, 123 and 2026. A given seed gives identical initial weights and batch order for every optimizer (D-009). |
| Determinism | Not set | `cudnn.deterministic` | float32, TF32 off, deterministic algorithms (D-011) |
| Repeats | 3 per setting, per the README only (no code) | 1 per β2 | 3 seeds per configuration, with each seed reported (D-014) |
| Evaluation during training | Full training-set and **test-set** accuracy every 1000 mini-batches | Test and training accuracy every 2000 mini-batches, dropout on | Training (running mean), probe-subset and **validation** metrics. **The test set is used only after model selection is committed** (D-013). |
| Reported statistic | Mean ± SD (README) | — | Mean ± sample SD (ddof = 1), each seed shown, no p-values (D-014) |

**Implications for interpretation.**
- **Equal n at equal batch size.**
  - Our training split, like CIFAR-10's training set, has 50,000 images, so n is identical at equal batch size: 1,563 at bs 32 and 6,250 at bs 8.
  - The theory's β2 threshold depends on n (Theorem 4.3, condition (4), and Remark 2, pp. 6–7), so this makes the comparison of batch sizes cleaner.
  - Equal n does **not** imply equal thresholds, though: the constants D₀ and D₁ (Assumption 1.1, p. 2), the model and the data all differ.
- **The upstream accuracies come from an unusual configuration.** It combines eval-mode BatchNorm, a 1000-way head, an ImageNet stem on 32×32 inputs, no augmentation, unseeded runs and a decaying learning rate. Our absolute accuracies are therefore not comparable with Table 2's. Only qualitative patterns, such as "is there a β2 transition, and does it move with batch size?", can be compared, and even those only cautiously.
- **The schedule is a real difference.** Our main grid uses a constant learning rate, so the upstream decay (10× over 100 epochs; 3× over the first 10) is absent from our core results.
- **"Training accuracy" means different things.**
  - Upstream, it is a full pass over the training set in eval mode at a check point.
  - Our per-epoch "training accuracy" is a running mean over the epoch's mini-batches.
  - Our closest analogue to the upstream quantity is the accuracy on the probe subset (10,000 training images, measured after each epoch; D-006).

---

## 10. Notes for the experiment design

These are suggestions only. This analysis does not change the methodology by itself.

**N1. The theory's step size is constant within each epoch.**
- *Finding:* Algorithms 1 and 2 index the step size as η_{k∗n} (p. 3; Supp. p. 15), and Appendix C states "for each epoch, the step size stays the same" (Supp. p. 16). The per-update reading η_t = η₁/√t is exact only for the full-batch Theorems 4.1 and 4.2 (n = 1, p. 6) and for the toy scripts `reddiexample.m` and `realizable.m`.
- *Where we currently say otherwise:*
  - `src/optimizers.py:56–57` documents `iter_invsqrt` as "the schedule in the paper's theorems … t counts optimizer updates".
  - `PROJECT_PLAN.md` ("Facts verified while planning") says "Theory: η_t = η₁/√t per iteration".
  - `configs/ext_x4_schedules.yaml` calls `iter_invsqrt` "the per-update schedule of the paper's theorems".
- *Suggestions:*
  - Relabel `iter_invsqrt` as "a per-update reading of η_t = η₁/√t".
  - Optionally add an "Algorithm 1" schedule: η₁/√(k·n), constant within 1-indexed epoch k. `nonrealizable.m:68` uses exactly this form with n = 10.
  - Record the choice in DECISIONS.md.
  - Note that the upstream schedule is the per-epoch 1/√k shape delayed by one epoch (§3.8).

**N2. X4's per-update arm also changes the overall step size.**
- With η₁ = 1e-3, `iter_invsqrt` lowers the rate to 5.06e-5 by the end of epoch 1 at bs 128, and to 1.60e-5 by epoch 10. Its mean over 10 epochs is 3.16e-5, against 5.71e-4 for the upstream schedule and 1e-3 for the constant rate [run].
- So X4 would mostly compare a roughly 18–32× smaller average step, not a schedule *shape*.
- Algorithm 1's η₁/√(kn) with η₁ = 1e-3 would be equally small.
- *Suggestion:* decide in advance how η₁ is calibrated, for example so that the first epoch uses 1e-3, and log the decision in DECISIONS.md before X4 runs. Otherwise describe X4's result as a scale effect.

**N3. Wording for "paper-style Adam".**
- `Adam(betas=(0, β2))` is RMSprop with zero initialization and bias correction, which is the paper's **Algorithm 2** (Supp. p. 15). It is covered by Theorems B.1/B.2 **[proved]**.
- It is not Algorithm 1: it has no special initialization. `PROJECT_PLAN.md` already says so; the report should say it too.
- *Suggestion:* call it "paper-code style (Algorithm 2 style)" rather than "the paper's algorithm".

**N4. The mechanism behind H4 and RQ5, stated exactly.**
- Adam(β1 = 0) is torch RMSprop with a warm-up factor √(1−β2^t) on the learning rate and on ε (§7).
- So any difference in late training can only come from the early trajectory having been different.
- For α = 0.999, the warm-up ratio stays above 1.1 for 1,751 steps: about 4.5 epochs at bs 128 and 1.1 at bs 32. For α ≤ 0.99 it lasts at most 175 steps [run].
- *Suggestion:* the planned zoom on the first 1000 steps and the RQ5 text should use this, and label it as a mathematical explanation, kept separate from the observations.

**N5. Do not cite Figure 2 as an identical-initialization comparison produced by this code.**
- One execution of `mnist.py` gives the two β2 runs different initial weights (§5.2), and the plotting script is missing (§5.6).
- Our matched-seed design (D-009) is what genuinely provides identical initialization.

**N6. Caveats when comparing with Table 2.**
- The report and slides should list the configuration differences (§9) whenever they set our results beside Table 2:
  - eval-mode BatchNorm;
  - the 1000-way head;
  - no seeds;
  - test accuracy monitored during training;
  - the decaying learning rate;
  - a "train acc." defined as a full-pass accuracy.
- *Suggestion:* our probe-subset accuracy, not the running-mean training accuracy, is the like-for-like quantity.

**N7. Batch size 8 (X2) matches the paper's n exactly.** At bs 8, n = 6,250 in both setups (§9). That is a useful argument for X2 in the report, provided it carries the caveat that equal n does not imply equal thresholds.

**N8. Do not repeat the README's claims.** The README says the learning rate was fixed and that SGD used momentum. Both are false at the pinned commit (§2). Cite the code lines instead.

**N9. PyTorch versions.**
- `.venv` has torch 2.15.0, while this document cites 2.14.1, as instructed.
- `diff` shows that `rmsprop.py` and `adam.py` differ between the two versions only by one import line and the functional-API docstrings [run]. So the update math is identical, and the cited line numbers shift by +1 in 2.15.0.
- The torch version on Colab is recorded for each run (D-004). No action is needed.

**N10. An open question for `docs/paper_analysis.md` or the study guide.** Algorithm 1's typeset initialization factor 1/(1−β2) seems inconsistent with the initialization term in the proof (§7a; p. 3 vs Supp. p. 28). This does not affect our experiments, because we never implement Algorithm 1.

**N11. Suggested DECISIONS.md entries:**
1. The schedule names and definitions (N1, N2).
2. "Paper-style Adam = Algorithm 2 style (zero initialization plus bias correction), not Algorithm 1" (N3).
3. The comparability caveats for any comparison with the paper's Table 2 or Figure 2 (N5, N6).

---

## Appendix A. Verification log

All checks ran on 2026-11-27. Scratch scripts were temporary and are **not** project code. The permanent versions of the optimizer checks are the project's own `tests/test_optimizers.py`.

| What | How | Result |
|---|---|---|
| Pinned commit, date, author | `git -C external/RMSprop-upstream log -1` | `d4eef8f…`, 2021-01-25 11:39:53 +0800, Huijun |
| Remote still at the pinned commit | `git ls-remote https://github.com/soundsinteresting/RMSprop.git HEAD` | Same SHA |
| Licence | Tracked files contain no licence file; GitHub API `repos/soundsinteresting/RMSprop` | `license: null` |
| Algorithm 1 and Algorithm 2 formulas | Page renders with `pdftoppm` (p. 3 at 600 dpi; Supp. p. 15) | Step η_{k∗n}; ε outside the root; initialization as in §7a; exponent nk + i in Algorithm 2 |
| Learning-rate table | Pure Python, replaying `cifar_resnet.py:94–96` | Table in §3.8; closed form holds for e = 0…99 |
| Illustration table and transient lengths | Pure Python (`/opt/homebrew/bin/python3 -I -c …`) | Tables in §7 |
| Adam(β1 = 0): m_t = g_t; first steps; identity with bias-corrected RMSprop | torch 2.15.0, float64 and float32, both code paths | Bit-for-bit equality; first steps 1/√(1−α)·lr vs 1.000000·lr; max difference 1.1e-16 over 200 steps |
| BatchNorm in eval mode | torchvision 0.29.2 `resnet18(weights=None)` in eval mode, 2 Adam steps on random 32×32 inputs | 20 BatchNorm layers; running mean 0, variance 1, counter 0; γ updated; output (4, 1000); 8×8 after the stem, 1×1 after `layer4` |
| Parameter counts | Same, with `num_classes` = 1000 or 10 | 11,689,512 vs 11,181,642 |
| `torch.max` on NaN or constant rows | torch 2.15.0 | Index 0 |
| Project optimizer tests | `.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_optimizers.py` | 18 passed |
| torch 2.14.1 vs 2.15.0 optimizer sources | `diff` | Docstring and import differences only |

## Appendix B. Limits of this analysis

- **We did not execute any upstream script**, neither Python nor MATLAB, and did not download CIFAR-10 or MNIST. Behaviour that depends on a run (hub loading under current library versions, actual training curves) is not determined here.
- **The authors' PyTorch and torchvision versions, hardware and exact commands are not determinable.** The hub tag `v0.6.0` fixes only the model-definition code that gets downloaded, not the installed torch.
- **Whether the published tables and figures came from exactly these committed files is not determinable.** The CIFAR scripts were last changed on 2020-10-03, the loss-surface scripts on 2020-10-02, and the camera-ready PDF was created on 2021-06-03 (`pdfinfo`).
