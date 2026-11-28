# Paper analysis: "RMSprop converges with proper hyper-parameter" (ICLR 2021)

These are research notes for the project *Investigating RMSprop Hyperparameter Convergence on Fashion-MNIST*. They were written on 2026-11-27. A separate file, `docs/original_code_analysis.md`, analyses the official code in detail.

## How to read this document

**Page numbers.** "supp. p.X" in this file is the PDF page of the supplementary file. The printed page number is 10 higher: for example, supp. p.5 is printed p.15. Other project files cite printed numbers.

**Sources**
- The paper: `references/shi2021_rmsprop_iclr.pdf` (camera-ready version, 10 pages).
- The appendix: `references/shi2021_rmsprop_supplementary.pdf` (32 pages).
- The official code, cited only where the paper refers to its experiments: `external/RMSprop-upstream/` at commit `d4eef8feb28afcbf79a8bb787834e08f04749e07`.
- The installed PyTorch 2.15.0 source in `.venv`, for facts about `torch.optim.RMSprop` and `torch.optim.Adam`.

**Citation format**
- (paper p.X, ...) means page X of the 10-page paper PDF. The printed page numbers equal the PDF page numbers.
- (supp. p.X, ...) means page X of the 32-page supplementary PDF. The appendix continues the paper's page numbering, so the number printed at the bottom of supp. p.X is X + 10. For example, supp. p.13 shows "23".
- `file:line` means a line in the upstream repository at the pinned commit, or in the installed PyTorch source.

**Labels**
- **[Proved]**: a theorem, corollary or lemma in the paper or appendix proves it, under its stated assumptions. We checked the statements and some of the algebra, but we did not re-derive the 20+ pages of proofs line by line. So "Proved" means "the authors give a proof".
- **[Conjectured]**: the authors call it a conjecture, or they state it without a proof.
- **[Empirical]**: only experiments or simulations support it.
- *(our calculation)*: arithmetic or algebra we did ourselves from the paper's formulas. The paper does not make these statements.

---

## 1. Bibliographic information

| Field | Value | Source |
|---|---|---|
| Title | RMSprop converges with proper hyper-parameter | paper p.1. The title is typeset in small capitals. The ICLR 2021 website writes it with this capitalization. |
| Authors, in order | Naichen Shi, Dawei Li, Mingyi Hong, Ruoyu Sun | paper p.1 |
| Affiliations | Shi: IOE, University of Michigan (part of the work was done as an intern with Ruoyu Sun). Li: ISE, University of Illinois at Urbana-Champaign. Hong: ECE, University of Minnesota – Twin Cities. Sun: University of Illinois at Urbana-Champaign, corresponding author. | paper p.1, footnotes |
| Venue and year | International Conference on Learning Representations (ICLR), 2021. Every page carries the header "Published as a conference paper at ICLR 2021". The ICLR site lists it as a 2021 poster. | paper p.1; https://iclr.cc/virtual/2021/poster/3374 |
| OpenReview id | `3UDSdyIcBDA` | The ICLR page links to https://openreview.net/forum?id=3UDSdyIcBDA |
| Links | https://openreview.net/pdf?id=3UDSdyIcBDA , https://par.nsf.gov/biblio/10273075 , https://github.com/soundsinteresting/RMSprop | spec §1; the paper gives the GitHub link (paper p.8, Sec.5) |
| Code version analysed | Commit `d4eef8feb28afcbf79a8bb787834e08f04749e07`, dated 2021-01-25, message "updated parameter setting of toy model". The repository has no license file at this commit. | `git log` and file listing of `external/RMSprop-upstream` |
| Funding | NSF grant CMMI-1727757 (M. Hong) | paper p.9, Sec.7 |

**Local files.** The SHA-256 values come from `DECISIONS.md` D-020. We recomputed them on 2026-11-27 and they are identical.

| File | Pages | SHA-256 |
|---|---|---|
| `references/shi2021_rmsprop_iclr.pdf` | 10 | `5f794ffac5422299808f42e68e2164b1ba52da307104e1ee4c3216d01b49cc94` |
| `references/shi2021_rmsprop_supplementary.pdf` | 32 | `e6cbeee6c18d3fa3006b10ff71a8744be6e2df5bb2957ed01aea6004f2d1610d` |

**Things to be careful about**
- **NSF record.** The NSF PAR record has the title "RMSPROP CONVERGES WITH PROPER HYPERPARAMETER", the publication date 2021-04-01 and the award ID 1727757. However, it lists only two authors ("Naichen Shi, Dawei Li"). Do not copy its author list.
- **Older title.** The upstream README calls the paper "RMSprop can converge with proper hyper-parameter" (`README.md:2`). That is an older title.
- **Cite the camera-ready version.** The acknowledgement thanks two readers "for pointing out some mistakes on openreview in the earlier versions". It also thanks a colleague who "helped check some proof of Theorem 4.3" (paper p.9, Sec.7).
- **Blocked sites.** OpenReview and DBLP showed bot-check pages when we checked them. We confirmed the OpenReview id through the link on the ICLR page instead.

---

## 2. Summary and contributions

### 2.1 One-paragraph summary

RMSprop divides each coordinate of the gradient by the square root of a moving average of recent squared gradients. The weight of that average is the hyper-parameter β2.

Reddi et al. (2018) showed that RMSprop and Adam can fail even on simple convex problems. So in theory RMSprop looked unreliable, although it works well in practice (paper p.1, Sec.1). Shi, Li, Hong and Sun argue that the gap comes from the *order* in which things are chosen. The counterexamples fix β2 first and then build a bad problem, but practitioners fix the problem first and then tune β2 (paper p.5, Sec.3).

For a fixed finite-sum problem, they prove the following about randomly shuffled RMSprop with step size $\eta_t=\eta_1/\sqrt t$, once β2 is close enough to 1:
- In general, it reaches a region where the gradient is small.
- In the realizable (interpolation) regime, it reaches stationary points.
- The rate is $O(\log T/\sqrt T)$ in the number of epochs $T$.

The proofs do not assume bounded gradients. This lets the authors describe a change from divergence (small β2) to non-divergence (large β2) (paper p.1, Abstract; p.6–7, Sec.4).

The proven condition on β2 is very strict: $1-\beta_2\le O(n^{-3.5})$ in the worst case, where $n$ is the number of mini-batches (paper p.6, Remark 2). That is far from the values people use.

The experiments cover a toy problem, MNIST, CIFAR-10 with ResNet-18, and a GAN. They show accuracy jumping once β2 passes a value, and that value moves toward 1 as the batch size shrinks (paper p.8, Table 2). From this, the authors conjecture that a practical critical threshold $\beta_2^*$ exists (paper p.1, Abstract).

### 2.2 Contributions

The authors list three contributions (paper p.2–3, Sec.1.1). The body of the paper adds more.

1. **β2 behaves like a problem-dependent hyper-parameter, not a universal constant.** It is "closer to" the step size of gradient descent than to the momentum coefficient of the heavy-ball method (paper p.3, Sec.1.1).
   - This is an interpretation. It rests on Thm 4.3 together with the divergence example of Reddi et al. (2018).
2. **Convergence results.**
   - For realizable problems, RMSprop converges to stationary points (Cor 4.1). **[Proved]**
   - For non-realizable problems, it converges to a bounded region (Thm 4.3). **[Proved]**
   - Together with the divergence example, this "indicates" a phase transition that depends on β2 (paper p.3, Sec.1.1). The divergence side is not proved in this paper; see Section 8.
3. **No bounded-gradient assumption.** The authors write: "To our best knowledge, we are the first to prove the convergence of RMSprop and some of Adam without any form of assumption about the boundedness of the gradient norm" (paper p.3, Sec.1.1).
   - The theorems are **[Proved]**.
   - The claim to be first is the authors' own statement.
4. **Full-batch results.** Full-batch RMSprop converges for every β2 in (0,1) (Thm 4.1). Full-batch Adam converges when $\beta_1<\sqrt{\beta_2}<1$ (Thm 4.2) (paper p.6, Sec.4.1). **[Proved]**
5. **Adam with a small β1** (Thm 4.4; paper p.7). **[Proved]**
6. **The usual zero-initialized, bias-corrected Adam** (Thm B.1, B.2; supp. p.5, App.B). **[Proved]**
7. **Experiments** (paper p.8–9, Sec.5; supp. p.1–5, App.A). **[Empirical]**

---

## 3. Background: gradient descent, SGD, RMSprop and Adam

### 3.1 Symbols used in this document

| Symbol | Meaning |
|---|---|
| $x\in\mathbb{R}^d$ | The parameters being optimized (for a neural network, all its weights). $d$ is the number of parameters (paper p.3, Eq. 3). |
| $f(x)=\sum_{j=0}^{n-1}f_j(x)$ | The objective, a **sum** of $n$ pieces (paper p.3, Eq. 3). |
| $f_j$ | "The loss contributed by the $j$-th sample batch" (paper p.3, Sec.2). |
| $n$ | The number of pieces $f_j$, that is, the number of mini-batches per epoch. $n=1$ means full batch (paper p.3, Sec.2). |
| $\nabla f$, $\nabla f_j$ | Gradients: vectors of partial derivatives. |
| $\circ$ | Coordinate-wise multiplication. Division and square roots of vectors are also taken coordinate-wise (paper p.3, Sec.2). |
| $k$ | The outer-loop counter, that is, the epoch number, $k=1,2,\dots$ (paper p.3, Algorithm 1). |
| $i$ | The inner-loop counter inside an epoch, $i=0,\dots,n-1$ (paper p.3, Algorithm 1). |
| $\tau_{k,i}$ | Which batch is used at step $i$ of epoch $k$. $(\tau_{k,0},\dots,\tau_{k,n-1})$ is a fresh random permutation of $\{0,\dots,n-1\}$ in every epoch (paper p.3, Algorithm 1). |
| $x_{k,i}, m_{k,i}, v_{k,i}$ | The parameters, the first moment ("first order momentum") and the second moment ("second order momentum") at epoch $k$, step $i$ (paper p.3, Sec.2). |
| $l$ | A coordinate index, used in the appendix: $x_{l,k,i}$ is coordinate $l$ of $x_{k,i}$ (supp. p.6, Sec.C). |
| $\eta_t$, $\eta_1$ | The step size (learning rate) and its starting value, with $\eta_t=\eta_1/\sqrt t$ (paper p.4, Sec.2). |
| $\beta_1,\beta_2$ | The moving-average weights for $m$ and $v$. RMSprop means $\beta_1=0$ (paper p.3, Sec.2). |
| $\epsilon$ | A small non-negative constant added to $\sqrt v$ (paper p.4, Sec.2). |
| $T$ | The number of epochs over which a theorem's bound is stated (Section 4.4). |
| $L$ | The Lipschitz constant of the gradient, also called the smoothness constant (Section 6). |
| $f^*$ | A lower bound of $f$. |
| $D_0, D_1$ | Constants in the growth condition, Eq. (2) (paper p.2, Assumption 1.1). |
| $\lVert g\rVert_1=\sum_l\lvert g_l\rvert$, $\lVert g\rVert_2=\sqrt{\sum_l g_l^2}$ | The ℓ1 and ℓ2 norms (lengths) of a vector. |
| $O(\cdot)$ | "At most a constant times". The constant is hidden. |

### 3.2 Gradient descent and stochastic gradient descent

**Gradient descent (GD)** moves against the full gradient:
$$x_{t+1}=x_t-\eta_t\,\nabla f(x_t).$$
- The gradient points uphill, so a small step against it lowers $f$.
- The step size must not be too large. The paper's example is "a step size < 2/L for GD where L is a problem dependent parameter" (paper p.5, Sec.3).

**Stochastic gradient descent (SGD)** replaces the full gradient with the gradient of one mini-batch:
$$x_{t+1}=x_t-\eta_t\,\nabla f_{j_t}(x_t).$$
- The paper uses **random reshuffling**: each epoch visits every batch exactly once, in a new random order (paper p.3, Algorithm 1).
- A single mini-batch gradient points in a "distorted" direction. In SGD, these distortions cancel over many steps "since the stochastic gradient is an unbiased estimate of the gradient" (paper p.4, Sec.3).
- One detail: because $f$ is a sum, the *average* batch gradient is $\nabla f/n$, which still points in the same direction as $\nabla f$.

### 3.3 Why adaptive learning rates help

- **The original motivation.** The RMSprop lecture slides explain that "the magnitude of the gradient can be very different for different weights and can change during learning", which "makes it hard to choose a single global learning rate". The proposed fix is to "keep a moving average of the squared gradient for each weight" and divide the gradient by its square root (Tieleman & Hinton, 2012, Lecture 6e slides).
  - The slides use $\text{MeanSquare}(w,t)=0.9\,\text{MeanSquare}(w,t-1)+0.1\,(\partial E/\partial w)^2$. In the paper's notation, that is $\beta_2=0.9$, and no ε appears on that slide.
- **What this does** *(our explanation)*. Each coordinate's step becomes roughly $\eta\times(\text{gradient})/(\text{typical size of recent gradients})$, which is about $\eta$ in size. So coordinates with tiny gradients still move, and coordinates with huge gradients do not jump too far.
  - *(our calculation)*: if ε = 0 and the loss is multiplied by a constant $c>0$, then $g\to cg$, $v\to c^2v$ and $g/\sqrt v$ is unchanged. RMSprop does not care about the overall scale of the loss.
- **What the paper says.**
  - The paper calls this "the spirit of RMSprop, which is to use adaptive step size to accelerate convergence" (paper p.4, Sec.2.1).
  - It says "it is the adaptive ability that distinguishes RMSprop from SGD" (paper p.5, Sec.3).
- **What the paper does not prove.** It states that "the theoretical advantage of adaptive gradient methods (including RMSprop and AdaGrad) over SGD is a long standing question". It focuses on convergence instead (paper p.5, Sec.3). AdaGrad is an earlier adaptive method (Duchi et al., 2011).
- **The paper's evidence that adaptivity helps is only empirical.** At epoch 10, Adam (β1 = 0, β2 = 0.99) has far higher accuracy than SGD (paper p.9, Table 3). Over 300 epochs, SGD catches up on training accuracy only slowly (supp. p.2, Fig. A1). **[Empirical]**

### 3.4 RMSprop as the paper defines it (Algorithm 1 with β1 = 0)

The paper presents "Randomly Shuffled Adam" (paper p.3, Sec.2 / Algorithm 1). "RMSProp is the special case of Adam with $\beta_1=0$" (paper p.3, Sec.2).

**Algorithm 1, written out.** $x_0$ is the starting point.

- **Initialization:**
$$m_{1,-1}=\frac{1}{1-\beta_1}\,\nabla f(x_0),\qquad v_{1,-1}=\frac{1}{1-\beta_2}\,\max_j\{\nabla f_j(x_0)\circ\nabla f_j(x_0)\}.$$
- **For each epoch $k=1,2,\dots$:** draw a random permutation $(\tau_{k,0},\dots,\tau_{k,n-1})$ of $\{0,\dots,n-1\}$. Then, for $i=0,\dots,n-1$:
$$m_{k,i}=\beta_1 m_{k,i-1}+(1-\beta_1)\,\nabla f_{\tau_{k,i}}$$
$$v_{k,i}=\beta_2 v_{k,i-1}+(1-\beta_2)\,\nabla f_{\tau_{k,i}}\circ\nabla f_{\tau_{k,i}}$$
$$x_{k,i+1}=x_{k,i}-\frac{\eta_{k\ast n}}{\sqrt{v_{k,i}}+\epsilon}\circ m_{k,i}$$
- **At the end of the epoch:** carry the state over, $x_{k+1,0}=x_{k,n}$, $v_{k+1,-1}=v_{k,n-1}$, $m_{k+1,-1}=m_{k,n-1}$.

**Notes on the printed algorithm**
- **A typo.** The printed update has "$m_{l,k,i}$". The extra $l$ is the coordinate index of the appendix (supp. p.6, Sec.C), so the intended symbol is $m_{k,i}$.
- **Where the gradient is evaluated.** The algorithm writes $\nabla f_{\tau_{k,i}}$ without an argument. The appendix defines the gradients at the current iterate $x_{k,i}$ (supp. p.6, Sec.C).

**RMSprop, that is, β1 = 0.** Write $g_{k,i}=\nabla f_{\tau_{k,i}}(x_{k,i})$ for the mini-batch gradient. Then $m_{k,i}=g_{k,i}$ and the algorithm becomes:
$$v_{k,i}=\beta_2\,v_{k,i-1}+(1-\beta_2)\,g_{k,i}\circ g_{k,i},\qquad x_{k,i+1}=x_{k,i}-\frac{\eta_{kn}}{\sqrt{v_{k,i}}+\epsilon}\circ g_{k,i}.$$
With β1 = 0, the starting value of $m$ plays no role.

**How $m$ and $v$ start (the special initialization).** The exact formula is the one shown above (paper p.3, Algorithm 1):
- **Coordinate by coordinate.** The "max over $j$" compares vectors, so the natural reading is coordinate by coordinate. For each parameter $l$, $v_{1,-1}$ takes the largest squared partial derivative over all batches at $x_0$, divided by $1-\beta_2$. The paper does not spell this out.
- **The full-batch proof uses the same idea.** With $n=1$, the proof of Thm 4.1 starts from "the initial condition $v_{i,0}=(1-\beta_2)^{-1}g_{i,0}^2$" (supp. p.8, App.D).
- **Why the authors use it.** "We replaced the bias correction step in (Kingma & Ba, 2015) with a special initialization on $m_{1,-1}$ and $v_{1,-1}$. This initialization can also correct the bias, but has cleaner results" (paper p.3, Sec.2).
- **The claim that initialization does not matter in the long run.** They add: "RMSprop with zero initialization or our initialization will have the same asymptotic behavior" (paper p.3, Sec.2). **[Conjectured]** The paper states this without a theorem for zero initialization *without* bias correction. The appendix proves results for zero initialization *with* bias correction (Algorithm 2; Section 7.8).

**What the special initialization does in practice** *(our calculation)*
- **v starts large.** Because of the factor $1/(1-\beta_2)$, $v$ starts as a large over-estimate.
- **So the first steps are small.** At the first step, $v_{1,0}\ge\beta_2\max_j g_j^2/(1-\beta_2)$. So each coordinate moves by at most $\eta\sqrt{(1-\beta_2)/\beta_2}$. For β2 = 0.999, that is about $0.032\,\eta$.
- **How long the effect lasts.** The initial term in $v$ shrinks by a factor β2 per step. It falls below one squared maximal gradient after about $\ln(1-\beta_2)/\ln\beta_2$ steps. That is about 458 steps for β2 = 0.99 and 6,904 steps for β2 = 0.999.
- **PyTorch is the opposite.** It starts $v$ at zero, which gives *large* first steps (Section 3.6).

**Is ε present? Yes, outside the square root.** The denominator is $\sqrt{v_{k,i}}+\epsilon$ (paper p.3, Algorithm 1).
- The authors write: "We allow ε to be an arbitrary non-negative constant; in particular, our result holds even for ε = 0."
- They note that ε "is typically chosen to be $10^{-6}$ or even $10^{-8}$" and is "much smaller than $\sqrt{v_{k,i}}$" (paper p.4, Sec.2).
- Thm 4.1 explicitly sets ε = 0 (paper p.6, Thm 4.1).
- The authors criticise analyses that need a *large* ε. With a large ε, "the effective step size is primarily controlled by ε", which "essentially transforms RMSprop back to SGD" (paper p.4, Sec.2.1).

**What $n$, $k$ and $i$ index**
- $n$ is the number of batch losses $f_j$, that is, mini-batches per epoch.
- $k$ counts epochs (outer loops).
- $i=0,\dots,n-1$ counts steps inside an epoch.
- There are $n$ parameter updates per epoch.
- **The batches are fixed.** The batch losses $f_0,\dots,f_{n-1}$ are fixed functions. Only their **order** is reshuffled each epoch (paper p.3, Algorithm 1).

**The step size inside an epoch** is $\eta_{k\ast n}$, the same for all $n$ steps of epoch $k$ (Section 4.4).

### 3.5 Adam

**Adam in Algorithm 1** ($\beta_1>0$) keeps a moving average $m$ of the gradients (momentum) and uses $m$ instead of $g$ in the update (paper p.3, Algorithm 1).

**Standard Adam** is defined by Kingma & Ba (2015, Algorithm 1). It starts from $m_0=v_0=0$ and uses **bias correction**:
$$\hat m_t=\frac{m_t}{1-\beta_1^{\,t}},\qquad \hat v_t=\frac{v_t}{1-\beta_2^{\,t}},\qquad \theta_t=\theta_{t-1}-\alpha\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$
- Here $t=1,2,\dots$ counts all steps and $\alpha$ is the step size.
- The suggested defaults are α = 0.001, β1 = 0.9, β2 = 0.999 and ε = $10^{-8}$.
- Why correct the bias? A zero start makes $v_t$ too small early on. Dividing by $1-\beta_2^t$ undoes this.

**The appendix version.** The appendix writes this zero-start, bias-corrected Adam with random shuffling as Algorithm 2 (supp. p.5, App.B).
- The printed bias-correction exponent is $nk+i$. At the very first step ($k=1$, $i=0$), that equals $n$ rather than 1. We read this as an indexing slip.

**Adam with β1 = 0 is not PyTorch RMSprop** *(our calculation)*. With β1 = 0 and bias correction, Adam's update can be rewritten as
$$\frac{g_t}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}=\sqrt{1-\beta_2^t}\cdot\frac{g_t}{\sqrt{v_t}+\epsilon\sqrt{1-\beta_2^t}}.$$
- So "Adam with β1 = 0" equals zero-start RMSprop with a step-dependent learning rate $\eta\sqrt{1-\beta_2^t}$ and a step-dependent $\epsilon\sqrt{1-\beta_2^t}$.
- Early in training, it takes much smaller steps than `torch.optim.RMSprop`. The two agree only when $t\gg1/(1-\beta_2)$.
- The upstream CIFAR-10 code uses exactly this Adam call: `optim.Adam(..., betas=(beta_1, beta_2), eps=1e-08, ...)` with `beta_1 = 0` (`cifar_resnet.py:176`, `cifar_resnet.py:185`). See `docs/original_code_analysis.md`.

### 3.6 Four versions side by side

| | Paper, Alg. 1 with β1 = 0 (Thm 4.1, 4.3, Cor 4.1) | Paper, Alg. 2 with β1 = 0 (Thm B.1, B.2) | `torch.optim.RMSprop` (our main optimizer) | `torch.optim.Adam`, betas = (0, β2) (upstream CIFAR code) |
|---|---|---|---|---|
| Starting $v$ | $\frac{1}{1-\beta_2}\max_j\nabla f_j(x_0)^2$ | 0 | 0 (`rmsprop.py:124-126`) | 0 (`adam.py:183`) |
| Bias correction | None (the special start replaces it) | Divide $v$ by $1-\beta_2^{(\cdot)}$ | None (`rmsprop.py:317-342`) | Divide $v$ by $1-\beta_2^t$ (`adam.py:532-545`) |
| Where ε enters | $\sqrt v+\epsilon$ | $\sqrt{\hat v}+\epsilon$ | $\sqrt v+\epsilon$ (`rmsprop.py:326-331`) | $\sqrt v/\sqrt{1-\beta_2^t}+\epsilon$ (`adam.py:545`) |
| Step size | $\eta_1/\sqrt{kn}$, constant within epoch $k$ | same | Our choice (constant $10^{-3}$ in Stage C) | Decayed after every epoch in the upstream code (`cifar_resnet.py:96`) |
| Data order | Fixed batches, new order each epoch | same | Our pipeline draws a new permutation of samples each epoch (DECISIONS.md D-005) | `DataLoader(..., shuffle=True)` (`cifar_resnet.py:169`) |

**Size of the first step** *(our calculation)*. The table gives the first step per coordinate as a multiple of the learning rate, assuming ε is negligible.
- PyTorch RMSprop: $v_1=(1-\beta_2)g^2$, so the step is $\eta/\sqrt{1-\beta_2}$.
- Adam with β1 = 0: $\hat v_1=g^2$, so the step is $\eta$.
- Paper's Alg. 1: bounded as in Section 3.4.

| β2 | PyTorch RMSprop (zero start) | Adam, β1 = 0 (bias corrected) | Paper Alg. 1 (special start), at most |
|---|---|---|---|
| 0.8 | 2.24 | 1 | 0.50 |
| 0.9 | 3.16 | 1 | 0.33 |
| 0.95 | 4.47 | 1 | 0.23 |
| 0.99 | 10.0 | 1 | 0.10 |
| 0.999 | 31.6 | 1 | 0.032 |

The appendix proves that "for any version of RMSprop", each coordinate moves by at most $\eta_t/\sqrt{1-\beta_2}$ per iteration (supp. p.6, Lemma C.1) **[Proved]**. PyTorch's zero start almost reaches this bound at the first step.

---

## 4. β2: an exponential moving average of squared gradients

### 4.1 The weights $(1-\beta_2)\beta_2^{\,j}$

Write $g_t$ for the gradient at step $t$, and drop the epoch indices. Unrolling $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$ gives *(our calculation)*
$$v_t=\beta_2^{\,t}\,v_0+\sum_{j=0}^{t-1}(1-\beta_2)\,\beta_2^{\,j}\,g_{t-j}^2 .$$
- **Recent gradients count most.** The newest squared gradient gets weight $1-\beta_2$. The one before gets $(1-\beta_2)\beta_2$, the next $(1-\beta_2)\beta_2^2$, and so on. Old gradients fade away geometrically.
- **The weights sum to $1-\beta_2^{\,t}$**, which tends to 1. So $v_t$ is a weighted average of recent squared gradients, plus a fading memory of the start value $v_0$.
- **With a zero start, $v_t$ is too small at first.** With $v_0=0$ (PyTorch), if all $g^2$ equalled a constant $G$, then $v_t=(1-\beta_2^{\,t})G<G$. This is the bias that Adam's correction removes.

### 4.2 Effective memory of about $1/(1-\beta_2)$ steps

*(our calculation)*
- **The average age of the weights.** The weights $(1-\beta_2)\beta_2^{\,j}$ form a geometric distribution with mean age $\beta_2/(1-\beta_2)\approx1/(1-\beta_2)$ steps.
- **How much weight the recent past carries.** The last $1/(1-\beta_2)$ steps carry about $1-1/e\approx63\%$ of the total weight.
- **β2 sets the time window.** It is the time window over which RMSprop measures the typical size of the gradient.

| β2 | Memory $1/(1-\beta_2)$ (steps) | Half-life (steps) | Memory in epochs, bs 128 ($n=391$) | bs 32 ($n=1563$) | bs 8 ($n=6250$) |
|---|---|---|---|---|---|
| 0.8 | 5 | 3.1 | 0.013 | 0.003 | 0.0008 |
| 0.9 | 10 | 6.6 | 0.026 | 0.006 | 0.0016 |
| 0.95 | 20 | 13.5 | 0.051 | 0.013 | 0.003 |
| 0.99 | 100 | 69 | 0.26 | 0.064 | 0.016 |
| 0.999 | 1000 | 693 | 2.56 | 0.64 | 0.16 |

The values of $n$ come from 50,000 training images: $\lceil 50000/128\rceil=391$, $\lceil 50000/32\rceil=1563$ and $50000/8=6250$.

### 4.3 What small and large β2 do to the update

- **β2 = 0 (no memory).** With ε = 0, RMSprop becomes **signSGD**: every coordinate moves by exactly $\eta$ in the direction of the sign of its gradient. All information about the gradient's size is lost (paper p.4, Sec.3).
- **Small β2 (short memory).** $v$ follows the latest gradient closely, so the update is close to the sign of the gradient.
  - The appendix plots the map $g\mapsto g/\sqrt{\beta_2+(1-\beta_2)g^2}$. It is a straight line when β2 = 1 and looks more and more like a step function as β2 shrinks.
  - "After taking expectation, $\mathbb{E}\big[g/\sqrt{\beta_2+(1-\beta_2)g^2}\big]$ can be far away from $\mathbb{E}[g]$" (supp. p.3, Fig. A2). This is the "distortion" that can make RMSprop diverge (Section 5.2).
- **Large β2 (long memory).** $v$ changes slowly, so within a short stretch of steps each coordinate's step size is almost fixed. The method then behaves like SGD with a per-coordinate learning rate, and the SGD-style averaging of noise works again.
  - "In the extreme case that β2 = 1 and ε = 0, RMSprop reduces to SGD" (paper p.5, Sec.3).
  - *(our note)*: this needs a positive starting $v$. The paper's starting formula contains $1/(1-\beta_2)$, which is undefined at β2 = 1. A zero start, as in PyTorch, would keep $v=0$ forever.
- **Still adaptive.** As long as β2 < 1, "RMSprop still retains the ability to adapt v to gradient square norm", because new gradients keep entering and old ones decay exponentially (paper p.5, Sec.3).

### 4.4 The learning rate and the schedule $\eta_t=\eta_1/\sqrt t$

**What the theorems assume**
- All convergence theorems use the diminishing step size $\eta_t=\eta_1/\sqrt t$ and a constant β2: "we choose $\eta_t=\eta_1/\sqrt t$ and fix β2 to be a constant that is independent of the iteration count" (paper p.4, Sec.2; Thm 4.1–4.4 on p.6–7).
- A constant learning rate is **not** covered.

**Does $t$ count iterations or epochs?**
- **Inside the algorithm, $t$ counts iterations, but the schedule only changes once per epoch.**
  - Algorithm 1 uses $\eta_{k\ast n}$ for all $n$ steps of epoch $k$ (paper p.3, Algorithm 1). With $t=kn$, that is $\eta_1/\sqrt{kn}=(\eta_1/\sqrt n)\cdot(1/\sqrt k)$.
  - The appendix says "for each epoch, the step size stays the same" (supp. p.6, Sec.C).
  - The proof of Thm 4.3 writes the step in epoch $k$ as $\eta_1/\sqrt{nk}$ (supp. p.26, Eq. 40).
  - So in effect, the step size decays like one over the square root of the **epoch** number.
- **In the theorem bounds, $T$ counts epochs.** In Thm 4.3, Cor 4.1 and Thm 4.4, the minimum is over epochs $t\le T$ of the full gradient at the start of the epoch. The proof writes it as $\min_{k\in[t_{init},T]}$ of $\nabla f(x_{k,0})$ (supp. p.27, App.F).
  - For full batch ($n=1$, Thm 4.1 and 4.2), iterations and epochs are the same, and "T > 0 is the total iteration number" (paper p.6, Thm 4.1).
- **In Figure 1, $t$ counts iterations.** The caption says "Step size is set as $\eta_t=1/\sqrt t$" (paper p.2, Fig. 1). The toy script multiplies the step by `(k)^(-0.5)`, where `k` is the iteration counter (`reddiexample.m:93`).
- **In the CIFAR-10 code, the learning rate decays once per epoch.** After every epoch, the code sets `p['lr'] = initial_lr/np.sqrt(1+epoch)` (`cifar_resnet.py:96`).
  - The README says instead: "The learning rate is fixed as 1e-3 in this experiment" (`README.md:26`). The README and the code disagree.
  - The paper itself does not state the learning rate of its CIFAR or MNIST experiments.
  - Details are in `docs/original_code_analysis.md`.

**Why $1/\sqrt t$?** The proof of Thm 4.3 adds up the progress made in each epoch.
- The useful progress is proportional to $\sum_k 1/\sqrt k\ge2(\sqrt T-\sqrt{t_{init}-1})$.
- The error terms are proportional to $\sum_k 1/k\le\log\frac{T+1}{t_{init}}$ (supp. p.26, App.F).
- Dividing the second by the first gives the $\log T/\sqrt T$ rate.
- *(our remark)*: classical stochastic approximation uses step sizes with $\sum\eta_t=\infty$ and $\sum\eta_t^2<\infty$ (Robbins & Monro, 1951). The $1/\sqrt t$ schedule fails the second condition only "by a logarithm", and that logarithm is the $\log T$ in the rate.

**What the learning rate does in the theory** *(our reading of the formulas)*
- **The β2 condition does not involve the learning rate.** Condition (4) contains $d$, $n$, $D_1$ and β2, but not $\eta_1$ (paper p.6, Eq. 4).
- **The learning rate only changes the constants of the rate.** $\eta_1$ enters the constants $Q_{1,3}$ and $Q_{2,3}$ (supp. p.27, Eqs. 43–44, through $C_6=L\eta_1^2(\dots)$ in Eq. 42).
- **Untested.** The paper does not test whether the observed β2 transition moves when the learning rate changes. That question is "not stated" in the paper.

---

## 5. The problem the paper studies

### 5.1 The Reddi et al. (2018) counterexample

The paper quotes this one-dimensional example (paper p.1, Sec.1 / Eq. 1):
$$f_t(x)=\begin{cases}Cx, & t \bmod C=1\\ -x, & \text{otherwise}\end{cases}\qquad x\in[-1,1].$$
- **The best point is $x=-1$** *(our calculation)*. Over one period of $C$ steps, the losses add up to $Cx-(C-1)x=x$, which is smallest at $x=-1$.
- **What Reddi et al. proved.** "They proved the divergence under the condition $\beta_2\le\min\{C^{-\frac{4}{C-2}},\,1-(\frac{9}{2C})^2\}$". "For instance, when C = 10, then the algorithm diverges if β2 < 0.3" (paper p.1, Sec.1).
  - *(our calculation)*: for $C=10$, $\min\{10^{-0.5},\,1-0.45^2\}=\min\{0.316,\,0.798\}=0.316$.
- **What "diverges" means here.** In this example, "divergence" means *not converging to the optimum*. The problem is restricted to $[-1,1]$, so "divergence to infinity cannot happen" (paper p.7, Remark 3).

### 5.2 Why RMSprop and Adam can fail when β2 is small

- **The distortion.** "For RMSprop, at a given iteration the scaling constant $1/\sqrt v$ in the update direction may cause larger gradient distortion than the standard SGD. The distortion can be so significant that the average updating direction falls outside the dual cone of the true gradient" (paper p.4, Sec.3).
  - In plain words, the average step can point uphill instead of downhill.
- **The extreme case, β2 = 0 and ε = 0 (signSGD), on problem (1)** (paper p.4–5, Sec.3):
  - In each period of $C$ iterations, one step sees the large gradient $C$ and moves $x$ left.
  - The other $C-1$ steps see the small gradient $-1$ and move $x$ right.
  - All steps have the same length. So the period's net effect is $C-2$ steps to the right, toward $x=+1$, which is the *worst* point.
  - The size information ("one big push vs many small pushes") was thrown away.
- **Why a large β2 fixes this.** A large β2 keeps the step length nearly the same over the whole period. The steps then stay proportional to the gradients, as in SGD, and the one large gradient outweighs the many small ones. "Intuitively, a large β2 can control the distortion on update directions" (paper p.5, Sec.3).

### 5.3 Figure 1: the phase diagram (transition ≈ 0.955 for C = 10)

**Setup** (paper p.2, Fig. 1)
- RMSprop (Adam with β1 = 0) is run on problem (1) for many values of $C$ and β2, with step size $\eta_t=1/\sqrt t$.
- A run counts as "convergence" if "the distance between x and −1 is smaller than 0.01 on average after 750000 iterations", and as "divergence" otherwise.
- The horizontal axis is $-\log_{10}(1-\beta_2)$, from 0 to 4, that is, β2 from 0 to 0.9999.
- $C$ goes up to about 34 (read from the plot).

**Findings**
- "For instance, when C = 10, the transition point of β2 is roughly 0.955: the algorithm converges if β2 > 0.956 but diverges if β2 < 0.955" (paper p.2, Sec.1). **[Empirical]**
  - *(our calculation)*: β2 = 0.955 sits at $-\log_{10}(0.045)\approx1.35$ on the horizontal axis.
- The boundary curve "slopes upward": a larger $C$ needs a β2 closer to 1 (paper p.2, Sec.1). **[Empirical]**
- The caption says: "For each choice of β2, there exists a counter example, but for each counter example in which Adam diverges, there exists a larger β2 that can make Adam converge" (paper p.2, Fig. 1).

**The gap.** For $C=10$, Reddi et al.'s proof covers only β2 ≤ 0.316. The simulation diverges up to about 0.955. The paper notes that "there is a gap between the lower bound of β2 and the upper bound of β2 in the counter-example" (paper p.6, Remark 1).

**The conjecture.** This picture leads to the paper's first conjecture: "RMSprop converges if β2 is large enough" (paper p.2, Sec.1). **[Conjectured]** at that point. Section 8 explains how far the paper proves it.

### 5.4 "Problem-dependent" vs "universal" hyper-parameters

- **Two kinds of hyper-parameters.** The paper distinguishes:
  - "problem-dependent hyper-parameters such as step size in GD";
  - "universal constants such as momentum coefficient in heavy ball method".
  
  It concludes that "β2 is closer to the first type" (paper p.3, Sec.1.1).
  - Its footnote adds that the momentum coefficient also depends on the problem if you want the *best* rate, but not if you only want convergence (paper p.3, footnote 1).
- **What problem-dependent means here.** It means that the right β2 depends on the problem, just as a safe GD step size $<2/L$ depends on the problem's smoothness $L$ (paper p.5, Sec.3).
- **No contradiction with Reddi et al.** Reddi et al.'s Theorem 3 says that "for any constant β1 and β2 there exists a divergent example". This does not conflict with the new results, "since here we choose β2 to be problem-dependent" (paper p.5, Sec.3).
  - In plain words, the order of choices matters:
    - **Reddi et al.:** first fix β2, then an opponent picks a problem, so RMSprop can fail.
    - **Shi et al.:** first fix the problem, then pick β2 close enough to 1, so RMSprop does not diverge.

---

## 6. Assumptions

### 6.1 The list

| Assumption | Used by | Plain words |
|---|---|---|
| Finite sum $f=\sum_{j=0}^{n-1}f_j$, with $x\in\mathbb{R}^d$ unconstrained (paper p.3, Eq. 3) | All | The training loss is a sum of $n$ batch losses. |
| Lower bounded: $f\ge f^*$ | Thm 4.1–4.4 | The loss cannot go to $-\infty$. Cross-entropy is $\ge0$, for example. |
| $L$-smooth: $\lVert\nabla f(x)-\nabla f(y)\rVert\le L\lVert x-y\rVert$. Thm 4.1 and 4.2 ask this of $f$. Thm 4.3 and 4.4 ask it of every $f_j$ ("all $\nabla f_j$ is L-Lipschitz continuous"). | Thm 4.1–4.4 (paper p.6–7) | The gradient cannot change too fast; the loss surface has bounded curvature. |
| Growth condition (2) with constants $D_0,D_1$ (paper p.2, Assumption 1.1) | Thm 4.3, Cor 4.1 ($D_0=0$), Thm 4.4 | Mini-batch gradients are not too large compared with the full gradient (Section 6.2). |
| Step size $\eta_t=\eta_1/\sqrt t$; β2 constant; ε ≥ 0 (paper p.4, Sec.2) | All | A diminishing learning rate. Thm 4.1 uses ε = 0. |
| β2 satisfies condition (4) (paper p.6) | Thm 4.3, Cor 4.1 | β2 is very close to 1 (Section 7.9). |
| Random reshuffling of fixed batches; special initialization (paper p.3, Algorithm 1) | Thm 4.1, 4.3, Cor 4.1, 4.4 | Algorithm 2 (zero start + bias correction) has its own theorems B.1 and B.2. |

### 6.2 The growth condition (Assumption 1.1, Eq. 2)

$$\sum_{j=0}^{n-1}\lVert\nabla f_j(x)\rVert_2^2\;\le\;D_1\,\lVert\nabla f(x)\rVert_2^2+D_0\qquad\text{for all }x.$$

- **In words:** add up the squared lengths of all $n$ mini-batch gradients. That total is at most $D_1$ times the squared length of the full gradient, plus a constant $D_0$.
- **What $D_1$ measures.** $D_1$ says how much larger the batch gradients can be than the full gradient. It is a measure of noise relative to signal.
- **What $D_0$ measures.** At a stationary point of $f$ ($\nabla f=0$), the condition says $\sum_j\lVert\nabla f_j\rVert^2\le D_0$. So $D_0$ bounds how much the batches still disagree when the full gradient is zero.
- **Realizable and non-realizable problems.** "We divide optimization problems into 2 classes: realizable problems where $D_0=0$ and non-realizable problems where $D_0>0$" (paper p.2, Sec.1).
- **The strong growth condition (SGC).** With $D_0=0$, the condition is called the "strong growth condition" (SGC; Vaswani et al., 2019). "When $\lVert\nabla f(x)\rVert=0$, under SGC we have $\lVert\nabla f_j(x)\rVert=0$ for all $j$" (paper p.2, Sec.1).
- **Examples.**
  - "For linear regression problems, SGC holds if the linear model can fit all data" (paper p.2, Sec.1).
  - "SGC can be viewed as a simple condition that models overparameterized neural networks capable of interpolating all data points" (paper p.2, Sec.1).

### 6.3 Interpolation and non-interpolation in plain words

- **Interpolation (realizable, $D_0=0$).**
  - The model is flexible enough to fit every training example perfectly *at the same time*. So there is a parameter vector at which every batch loss is at its minimum, and every batch gradient is zero.
  - Near that point, no batch pulls the parameters away. The mini-batch noise disappears exactly at the solution, so an optimizer can come to rest there.
  - The paper uses "realizable problems" and "interpolation regime" for the same thing (paper p.3, Sec.1.1).
- **Non-interpolation (non-realizable, $D_0>0$).**
  - No single parameter vector makes every batch happy.
  - At the best compromise, the full gradient is zero, but each batch still pulls in its own direction.
  - A stochastic method keeps receiving these pulls, so the realistic goal is to stay in a small region around the compromise, not at a single point.
- **A toy example** (supp. p.3–4, App.A.4). $f_0(x)=(x-a)^2$ and $f_j(x)=-0.1\,(x-\tfrac{10}{9}a)^2$ for $j=1,\dots,9$. Their sum is $f(x)=\tfrac{1}{10}x^2-\tfrac19a^2$, with its minimum at $x^*=0$.
  - *(our check)*: $\nabla f_0(0)=-2a\ne0$, so the batches disagree at the optimum and $D_0>0$.
- **The realizable examples** *(our check)*:
  - In problem (5) of App.A.3 ($f_0=10x^2$ and $f_j=-x^2$), every $\nabla f_j$ vanishes at $x=0$.
  - The paper also says problem (1) "satisfies the strong growth condition" (paper p.7, after Cor 4.1).

### 6.4 No bounded-gradient assumption

- **What other proofs assumed.** Earlier convergence proofs for Adam-type methods assume that the gradients stay bounded. The paper says that "all the aforementioned works require the gradient to be bounded" (paper p.4, Sec.2.1).
- **This paper does not.** The abstract says that "our results do not depend on 'bounded gradient' assumption" (paper p.1, Abstract).
- **Why this matters.** "with added assumptions on bounded gradients, the gradients cannot diverge, while the counter-example shows that the gradient can" (paper p.3, Sec.1.1). The bounded-gradient assumption "eliminates the possibility of divergence of gradients a priori" (paper p.7, Remark 3).
  - So you could not even state a "divergence vs non-divergence" transition if you assumed bounded gradients.
- **Other assumptions the paper avoids** (paper p.4, Sec.2.1):
  - a large ε;
  - all noisy gradients having the same sign, which De et al. (2018) assumed;
  - conditions on the iterates that "cannot be checked a priori" (Chen et al., 2019).

---

## 7. The theorems in plain words

### 7.1 What "convergence" means in this paper

The paper separates three behaviours (paper p.7, Remark 3; p.5, Table 1):

1. **Divergence to infinity** ("divergence"): "the gradient norm keeps increasing to infinity during training" (paper p.5, Table 1).
2. **Convergence to a bounded region** ("non-divergence"): "the gradient norm falls below a certain level but not close to 0" (paper p.5, Table 1).
3. **Convergence to critical points**: "the gradient norm can decrease to zero after infinite iterations" (paper p.5, Table 1).

**What a stationary point is.** A **stationary point** (the paper also says **critical point**) is a point $x$ with $\nabla f(x)=0$, where gradient descent cannot move.
- For non-convex losses such as neural networks, a stationary point can be a local minimum, a saddle point or even a maximum.
- So "converging to a stationary point" does **not** mean "finding the best model".

**Convergence to a stationary point** means, in Cor 4.1, that the smallest full-gradient norm seen so far goes to 0 as training continues.

**Convergence to a bounded region** means, in Thm 4.3, that the smallest full-gradient norm seen so far eventually drops below a level, but that level does not go to zero.
- The "region" is the set of points with a gradient that small.
- The level shrinks as β2 → 1 or as $D_0\to0$.
- The paper compares this with SGD: "the 'convergence' of constant-stepsize SGD is in the sense of 'converging to a region with size proportional to the noise variance'" (paper p.7, Remark 3).

**Two technical points that are easy to miss**
- **The bounds are about the best epoch so far** (a minimum over $t\le T$), not the last epoch. They say "some epoch among the first $T$ had a small gradient". They do not say that the iterates settle down.
- **The bounds use the ℓ1 norm** $\lVert\nabla f\rVert_1$, the sum of the absolute values of all $d$ partial derivatives.

**A different meaning of "divergence".** Reddi et al. use "divergence" to mean "not converging to critical points". This paper reserves it for "diverging to infinity", because "not converging to critical points" would also include the good case of staying in a small region (paper p.7, Remark 3).

### 7.2 Theorem 4.1: full-batch RMSprop (paper p.6, Sec.4.1)

- **Conditions:**
  - $n=1$, so every step uses the full gradient;
  - $f$ is $L$-smooth and bounded below by $f^*$;
  - β1 = 0 and ε = 0;
  - $\eta_t=\eta_1/\sqrt t$;
  - **any** β2 in (0, 1).
- **Rate:** $\min_{t\in(1,T]}\lVert\nabla f_t\rVert_1\le O(\log T/\sqrt T)$, where "T > 0 is the total iteration number". Here $\nabla f_t$ means $\nabla f(x_t)$ (supp. p.6, Sec.C).
- **Conclusion:** with exact gradients, RMSprop converges to stationary points for every β2. **[Proved]** (supp. p.7–10, App.D)
- **In plain words:**
  - The β2 problem is caused by **mini-batch noise**, not by RMSprop itself.
  - The paper compares full-batch RMSprop to sign GD, which also converges without a bounded-gradient assumption (paper p.6, Sec.4.1).
  - It contrasts this with De et al. (2019), who needed bounded gradients (paper p.6, Sec.4.1).

### 7.3 Theorem 4.2: full-batch Adam (paper p.6, Sec.4.1)

- **Conditions:** the same as Thm 4.1, plus $\beta_1<\sqrt{\beta_2}<1$. The paper says this constraint "is often satisfied in practice".
- **Rate:** $\min_{t\in(1,T]}\lVert\nabla f_t\rVert_1\le O(\log T/\sqrt T)$.
- **Conclusion:** full-batch Adam converges to stationary points. **[Proved]** (supp. p.10–12, App.E)

### 7.4 Theorem 4.3: large-β2 shuffled RMSprop reaches a bounded region (paper p.6, Sec.4.2)

- **Conditions:**
  - problem (3);
  - $f\ge f^*$;
  - every $\nabla f_j$ is $L$-Lipschitz;
  - the growth condition (2) holds;
  - $\eta_t=\eta_1/\sqrt t$;
  - β2 satisfies **condition (4)**:

$$T_2(\beta_2)\;\triangleq\;\sqrt{\frac{10dn}{\beta_2^{\,n}}}\;d\,n\,D_1\left((1-\beta_2)\,\frac{\frac{4n^2}{\beta_2^{\,n}}-1}{2}+\left(\frac{1}{\sqrt{\beta_2^{\,n}}}-1\right)\right)\;\le\;\frac{\sqrt2-1}{2\sqrt2}\approx0.146 .$$

- **Rate:**
$$\min_{t\in(1,T]}\ \min\Big\{\lVert\nabla f_{nt}\rVert_1,\ \lVert\nabla f_{nt}\rVert_2^2\sqrt{\tfrac{D_1d}{D_0}}\Big\}\;\le\;O\!\left(\frac{\log T}{\sqrt T}\right)+O\!\left(Q_{3,3}\sqrt{D_0}\right),\qquad\forall\,T\ge4 .$$
  - "$Q_{3,3}>0$ is a β2-dependent constant that goes to zero in the limit as β2 → 1".
  - Here $\nabla f_{nt}$ is the full gradient at the start of epoch $t$, and $T$ counts epochs (supp. p.27, App.F).
  - The proof uses $t_{init}=4$ for Algorithm 1, which is why the bound holds for $T\ge4$ (supp. p.27).
- **Conclusion:**
  - If β2 is close enough to 1, some epoch reaches a point whose gradient is at most about $Q_{3,3}\sqrt{D_0}$, up to a term that vanishes as $T$ grows. So the method does not diverge. **[Proved]** (supp. p.12–27, App.F)
  - The leftover term is zero when $D_0=0$ (Cor 4.1). It also shrinks as β2 → 1.
  - *(our algebra from supp. p.26–27, Eqs. 39 and 45)*: $Q_{3,3}=4\,T_2(\beta_2)\sqrt{dn/D_1}$, so it goes to zero exactly because $T_2(\beta_2)\to0$ as β2 → 1.
- **What the two parts of condition (4) measure** *(our reading)*:
  - The first part, $(1-\beta_2)(\dots)$, measures how much $v$ can change within one epoch.
  - The second part, $1/\sqrt{\beta_2^{\,n}}-1$, measures how much $v$ can shrink over one epoch's $n$ steps.
  - Both vanish as β2 → 1.

### 7.5 Remarks 1–3 (paper p.6–7)

- **Remark 1.** Thm 4.3 and Reddi et al. together separate large-β2 RMSprop (bounded region) from small-β2 RMSprop (can diverge).
  - There is a gap between the two β2 ranges.
  - "We do not try to provide tight bounds on the threshold of β2, as our main goal is to show a qualitative difference" (paper p.6).
- **Remark 2.**
  - "Condition (4) in Theorem 4.3 implies that $1-\beta_2\le O(n^{-3.5})$" (paper p.6).
  - The appendix introduces three problem-dependent numbers $\rho_1,\rho_2,\rho_3$ and improves the condition to roughly $1-\beta_2\lesssim O(1/(n\rho_1\rho_2\rho_3))$. "For the worst case, the bound is $O(n^{-3.5})$" (paper p.6–7).
    - The printed text has "$1-\beta_2\ge$". It should be "≤", because the appendix's expansion is $T_2(\beta_2)\sim O((1-\beta_2)n\rho_1\rho_2\rho_3)$, which must be small (supp. p.25, App.F).
  - "In actual training process, $\rho_1$, $\rho_2$, and $\rho_3$ may not reach their upper bounds, thus the threshold of β2 can be lower in practice" (paper p.7).
  - The dependence on $n$ "suggests that as n increases, the required hyper-parameter β2 should be larger", because "more minibatches means larger noise in the stochastic gradient" (paper p.7).
  - "There is a gap between our theoretical bound of β2 and the empirical transition point, and it is an interesting future question to close this gap" (paper p.7).
- **Remark 3.**
  - It defines the three behaviours of Section 7.1.
  - It says that "for non-realizable cases, the phase transition is from divergence to non-divergence".
  - It warns that non-divergence has a bad sub-case ("bounded but huge region") and a good sub-case ("a bounded region dependent on some parameters").
  - It calls the bounded-region result meaningful because "the size of the region goes to zero as the noise variance goes to 0 or $D_0$ goes to 0" (paper p.7).

### 7.6 Corollary 4.1: realizable problems reach stationary points (paper p.7)

- **Conditions:** the assumptions of Thm 4.3, plus (2) with $D_0=0$ (SGC).
- **Rate:** $\min_{t\in(1,T]}\lVert\nabla f_{nt}\rVert_1\le O(\log T/\sqrt T)$ for all $T\ge4$.
- **Conclusion:** in the interpolation regime, large-β2 shuffled RMSprop converges to stationary points. **[Proved]**
- **In plain words:** this explains Figure 1. Problem (1) satisfies SGC, "and thus there is always a range of β2 inside which RMSprop converges. We just need to tune β2 larger" (paper p.7).

### 7.7 Theorem 4.4: Adam with small β1 and large β2 (paper p.7)

- **Conditions:** the same as Thm 4.3, but with Adam, and with $T_1(\beta_1,\beta_2)+T_2(\beta_2)<1-\frac{1}{\sqrt2}\approx0.293$, where
$$T_1(\beta_1,\beta_2)=\sqrt{\frac{5dn}{\beta_2^{\,n}}}\;d\,n^2D_1\,\frac{\beta_1}{\beta_2^{\,n}}\left(\frac{1-\beta_1}{1-\beta_1^{\,n}}+1\right).$$
- **Rate:** $\min_{t\in[1,T]}\lVert\nabla f_{nt}\rVert_1\le O(\log T/\sqrt T)+O(Q_{3,5}\sqrt{D_0})$ for all $T\ge4$. $Q_{3,5}$ "approaches 0 in the limit $T_1+T_2\to0$".
- **Conclusion:** Adam with a small enough β1 and a large enough β2 reaches a bounded region. **[Proved]** (supp. p.27–32, App.G)
- **How small β1 must be** *(our calculation)*. Near β2 = 1 with a small β1, $T_1\approx2\sqrt5\,d^{3/2}D_1n^{5/2}\beta_1$. So the theorem needs $\beta_1\lesssim0.066/(d^{3/2}D_1n^{5/2})$. That is about $2\times10^{-8}$ for $n=391$, even with $d=D_1=1$. So it covers only tiny β1, nothing like the default 0.9.
- **The authors' own conjecture.** "We conjecture that the same convergence can be proved for a large range of β1, but we are not able to prove that for now" (paper p.7). **[Conjectured]**

### 7.8 Appendix B: the usual zero-initialized, bias-corrected versions (supp. p.5–6)

- **Thm B.1.** Full-batch Adam with zero initialization and bias correction, with $\beta_1<\sqrt{\beta_2}<1$, has $\min_{t\in(t_{init},T]}\lVert\nabla f_t\rVert_1\le O(\log T/\sqrt T)$, where $t_{init}=\max\{1,\lceil\log_{\beta_1}\frac14\rceil\}$. **[Proved]**
- **Thm B.2.** The shuffled, zero-initialized, bias-corrected version with $T_1+T_2<1-1/\sqrt2$ (Eq. 6) has $\min_{t\in[t_{init},T]}\lVert\nabla f_{nt}\rVert_1\le O(\log T/\sqrt T)+O(Q_{3,5}\sqrt{D_0})$. **[Proved]**
  - It is titled as an Adam result, but its statement says "randomly shuffled RMSprop".
  - Its $T_1$ is "defined in (59)".
  - Setting β1 = 0 makes $T_1=0$. So this covers Adam with β1 = 0 *and bias correction*.
- **What is not covered.** Neither appendix theorem covers zero initialization **without** bias correction, which is what `torch.optim.RMSprop` does. The paper only argues informally that initialization does not matter asymptotically (paper p.3, Sec.2). **[Conjectured]**

### 7.9 How strict is the worst-case β2 condition? A numeric example

**Step 1: the order of magnitude, with the hidden constant set to 1.** Remark 2 says condition (4) implies $1-\beta_2\le O(n^{-3.5})$. Use $n^{3.5}=n^3\sqrt n$:

- **Batch size 128 on 50,000 images.** $n=\lceil50000/128\rceil=\lceil390.6\rceil=391$.
  - $391^3=59{,}776{,}471$ and $\sqrt{391}\approx19.774$, so $391^{3.5}\approx59{,}776{,}471\times19.774\approx1.18\times10^9$.
  - So $1-\beta_2\lesssim8.5\times10^{-10}$, that is, $\beta_2\gtrsim0.99999999915$.
- **Batch size 32.** $n=\lceil50000/32\rceil=\lceil1562.5\rceil=1563$.
  - $1563^3=3{,}818{,}360{,}547$ and $\sqrt{1563}\approx39.535$, so $1563^{3.5}\approx1.51\times10^{11}$.
  - So $1-\beta_2\lesssim6.6\times10^{-12}$, that is, $\beta_2\gtrsim0.9999999999934$.
- **Comparison with our grid.** Our largest β2 is 0.999, so $1-\beta_2=10^{-3}$. That is about $1.2\times10^{6}$ times too large for $n=391$ and $1.5\times10^{8}$ times too large for $n=1563$.
- **The paper's own experiments are just as far away.** Its CIFAR-10 runs at batch size 32 also have $n=1563$. There β2 = 0.99 is about $1.5\times10^9$ times too large.

**Step 2: the hidden constants** *(our calculation)*. Near β2 = 1 we can approximate $\beta_2^{-n}\approx1$ and $1/\sqrt{\beta_2^{\,n}}-1\approx n(1-\beta_2)/2$. Then
$$T_2(\beta_2)\approx\sqrt{10dn}\cdot dnD_1\cdot(1-\beta_2)\,\frac{4n^2+n-1}{2}\approx2\sqrt{10}\,d^{3/2}D_1\,n^{7/2}(1-\beta_2),$$
so condition (4) becomes approximately
$$1-\beta_2\;\le\;\frac{0.0232}{d^{3/2}\,D_1\,n^{7/2}}.$$

**The $O(n^{-3.5})$ hides the factor $d^{3/2}D_1$.**
- $d$ is the number of trainable parameters.
- $D_1$ is the unknown constant of the growth condition.

Solving (4) exactly by bisection gives the largest allowed $1-\beta_2$:

| $n$ | $d=1$, $D_1=1$ | $d=105{,}866$ (our planned CNN, PROJECT_PLAN.md P3), $D_1=1$ |
|---|---|---|
| 391 (bs 128) | $1.96\times10^{-11}$ | $5.7\times10^{-19}$ |
| 1563 (bs 32) | $1.53\times10^{-13}$ | $4.5\times10^{-21}$ |
| 6250 (bs 8) | $1.20\times10^{-15}$ | $3.5\times10^{-23}$ |

- **$D_1=1$ is only for illustration.** The true $D_1$ of our problem is unknown.
- **Some of these values cannot be stored as numbers.** The gap between 1 and the largest float32 number below 1 is $2^{-24}\approx6.0\times10^{-8}$. Every β2 in this table would round to exactly 1.0 in float32. The $d=105{,}866$ column is even below float64's gap of $2^{-53}\approx1.1\times10^{-16}$.

**Step 3: the refined condition and the paper's own estimate**
- **The refined condition.** The appendix defines the three numbers that refine (4) (supp. p.13, App.F, Eqs. 14–16):
  - $\rho_1\in[1,\sqrt n]$ measures how similar the batch gradient sizes are;
  - $\rho_2\in[1,n]$ is the ratio of the largest to the average squared batch gradient;
  - $\rho_3\in[0,\sqrt n\,\rho_1]\subseteq[0,n]$ measures how aligned the batch gradients are.
  
  With the worst cases $\rho_1=\sqrt n$, $\rho_2=n$, $\rho_3=n$, the refined $T_2$ of supp. p.24 (Eq. 37) equals condition (4) exactly, and $n\rho_1\rho_2\rho_3=n^{3.5}$ *(our check)*.
- **The paper's own estimate.** On MNIST with batch size 16 ($n=3750$) and β2 = 0.99, the authors measured histograms of the ρ's (supp. p.4–5, App.A.5):
  - The maxima suggest $\rho_1\rho_2\rho_3\approx O(n)$, so "our bound for β2 is approximately $1-O(n^{-2})$".
  - The bulk values ($\rho_1\approx10$, $\rho_2\approx200$, $\rho_3\approx0.01$, product ≈ 20) suggest "$\beta_2\approx1-O(n^{-1.5})$".
  - *(our calculation)*: for $n=3750$, $n^{-2}\approx7.1\times10^{-8}$ and $n^{-1.5}\approx4.4\times10^{-6}$. Both are far below the $1-\beta_2=10^{-2}$ actually used.
  - The authors admit: "This suggested β2 is still larger than the practically used β2, and we leave it as a future work to close this gap" (supp. p.5, App.A.5).

**Step 4: what else the O(·) hides** *(our reading of supp. p.26–27, Eqs. 39–45)*
- **The β2 condition** depends on $d$, $n$ and $D_1$ only, not on $L$, $\eta_1$ or $D_0$.
- **The constant of the $\log T/\sqrt T$ term** depends on:
  - $L$, $\eta_1$, $d$, $n$, $D_1$;
  - the starting gap $f(x_{4,0})-f^*$;
  - factors $1/(1-\beta_2)$ through $C_6$ (Eq. 42).
  
  So pushing β2 toward 1 shrinks the leftover region, but it makes the guaranteed speed worse.
- **The leftover term** is $O(Q_{3,3}\sqrt{D_0})$, with $Q_{3,3}=4T_2(\beta_2)\sqrt{dn/D_1}$.

**Conclusion.** The theorem is a *qualitative* statement: some β2 < 1 provably works. It is not a recipe for choosing β2. Remark 1 says so (paper p.6).

### 7.10 Summary of the theorems

| Result | Setting | Condition on β2 (and β1) | Rate | Conclusion |
|---|---|---|---|---|
| Thm 4.1 (p.6) | full batch, RMSprop, ε = 0 | any $\beta_2\in(0,1)$ | $O(\log T/\sqrt T)$ | stationary points |
| Thm 4.2 (p.6) | full batch, Adam | $\beta_1<\sqrt{\beta_2}<1$ | $O(\log T/\sqrt T)$ | stationary points |
| Thm 4.3 (p.6) | shuffled RMSprop, (2) | (4), worst case $1-\beta_2\le O(n^{-3.5})$ | $O(\log T/\sqrt T)+O(Q_{3,3}\sqrt{D_0})$ | bounded region |
| Cor 4.1 (p.7) | as Thm 4.3, $D_0=0$ | (4) | $O(\log T/\sqrt T)$ | stationary points |
| Thm 4.4 (p.7) | shuffled Adam, (2) | $T_1+T_2<1-1/\sqrt2$ | $O(\log T/\sqrt T)+O(Q_{3,5}\sqrt{D_0})$ | bounded region |
| Thm B.1, B.2 (supp. p.5) | zero start + bias correction | as Thm 4.2 / Thm 4.4 | the same, from $t_{init}$ on | the same |

---

## 8. What is proved and what is conjectured

### 8.1 Status of the main claims

| Claim | Status | Where |
|---|---|---|
| Full-batch RMSprop converges to stationary points for every β2 | **[Proved]** | Thm 4.1, paper p.6 |
| Large-β2 shuffled RMSprop does not diverge (bounded region) | **[Proved]** | Thm 4.3, paper p.6 |
| Large β2 plus SGC gives stationary points | **[Proved]** | Cor 4.1, paper p.7 |
| Adam with tiny β1 and large β2 reaches a bounded region | **[Proved]** | Thm 4.4, paper p.7 |
| Each coordinate moves by at most $\eta_t/\sqrt{1-\beta_2}$ per step, for any RMSprop version | **[Proved]** | Lemma C.1, supp. p.6 |
| Small β2 makes RMSprop fail on problem (1) | Proved by Reddi et al. (2018), quoted, not re-proved | paper p.1 |
| Small β2 can make the iterates go to infinity (unconstrained problem) | **[Empirical]**. Figure A3 shows the distance to the optimum growing for β2 = 0.1 and 0.9. No divergence theorem appears in the appendix. | supp. p.3, Fig. A3 |
| "A phase transition from divergence to non-divergence" | Partly proved. The non-divergence side is Thm 4.3. The divergence side rests on Reddi et al.'s example and on simulations. | paper p.1, Abstract; p.7, Remark 3 |
| A critical threshold $\beta_2^*$ exists such that RMSprop works well only if $1>\beta_2\ge\beta_2^*$ | **[Conjectured]** | paper p.1, Abstract |
| "RMSprop converges if β2 is large enough" | **[Conjectured]** on p.2. Then proved for realizable problems under the assumptions ("We indeed prove this conjecture (see Corollary 4.1)", p.5). For non-realizable problems, only a bounded region is proved (Thm 4.3). | paper p.2, p.5 |
| The required β2 grows with $n$ (smaller batches need a larger β2) | The *sufficient* condition grows with $n$ **[Proved]**. That the actual transition moves this way is **[Empirical]** (Table 2). | paper p.7, Remark 2; p.8, Table 2 |
| Zero initialization (without bias correction) has the same asymptotic behaviour | **[Conjectured]**: stated as a fact, no theorem | paper p.3, Sec.2 |
| "Random shuffling is not a key factor, and the proof works for other settings" | **[Conjectured]**: stated, not shown | paper p.5, Sec.4 |
| Convergence holds for a large range of β1 (Adam) | **[Conjectured]**, open | paper p.7 |
| RMSprop has a theoretical advantage over SGD (β2 < 1 better than β2 = 1) | Open; not addressed | paper p.5, Sec.3 |
| Adam/RMSprop trains much faster than SGD early on in this setting | **[Empirical]** | paper p.9, Table 3; supp. p.2, Fig. A1 |

### 8.2 The critical threshold β2* and the phase transition

**What the paper proves**
- For each fixed problem satisfying the assumptions, every β2 above an explicit (and extremely strict) value avoids divergence. This is a **sufficient** condition.

**What it does not prove**
- That below some value RMSprop **must** fail on that same problem (a matching *necessary* condition).
- That a sharp threshold $\beta_2^*$ exists for real networks.

The divergence results available are of a different kind. They say that for a fixed β2 *some* problem exists on which RMSprop fails (Reddi et al.; paper p.5, Sec.3).

**For non-realizable problems, the transition is only from divergence to non-divergence**, not to convergence at a point (paper p.7, Remark 3). The toy non-realizable example shows RMSprop staying "at some distance dependent on β2 away from the optimum" (supp. p.4, App.A.4).

**The abstract and the conclusion use different strengths of language**
- The abstract says: "we conjecture that in practice there is a critical threshold $\beta_2^*$" (paper p.1).
- The conclusion says: "These findings reveal that there is a critical threshold of β2 regarding the convergence behavior of RMSprop, and the phase transition is supported by the numerical experiments" (paper p.9, Sec.6).

Read "reveal" in the light of the abstract: the threshold is a conjecture supported by experiments, not a theorem.

### 8.3 Open problems named by the authors

1. Prove convergence of Adam "for a large range of β1" (paper p.7).
2. Close the "gap between our theoretical bound of β2 and the empirical transition point" (paper p.7, Remark 2; supp. p.5, App.A.5).
3. Give tight bounds on the threshold. The authors did not try to (paper p.6, Remark 1).
4. Prove "the theoretical advantage of RMSprop over SGD", a "long standing question" (paper p.5, Sec.3).

### 8.4 Later work (outside this paper)

A later NeurIPS 2022 paper shares two authors (Shi and Sun) with this one: Zhang, Chen, Shi, Sun and Luo (2022). Its abstract states that "when the 2nd-order momentum parameter β2 is large and 1st-order momentum parameter $\beta_1<\sqrt{\beta_2}<1$, Adam converges to the neighborhood of critical points", and "as β2 increases, our convergence result can cover any $\beta_1\in[0,1)$ including $\beta_1=0.9$" (Zhang et al., 2022, abstract on the NeurIPS proceedings page). This addresses open problem 1.

We only read the abstract, not the paper.

---

## 9. The experiments

### 9.1 Figure 1: the counterexample (paper p.2)

**Setup**
- Problem (1) on $[-1,1]$, with β1 = 0 and $\eta_t=1/\sqrt t$, for many $C$ and β2.
- Success means the distance to −1 is below 0.01 on average after 750,000 iterations.

**Finding**
- For every $C$, a large enough β2 converges. The transition for $C=10$ is about 0.955, and the boundary moves toward 1 as $C$ grows. **[Empirical]** Details are in Section 5.3.

### 9.2 Figure 2: MNIST trajectories, β2 = 0.8 vs 0.99 (paper p.8)

**Setup**
- Two RMSprop runs on MNIST start from the same initialization, with β2 = 0.8 and β2 = 0.99.
- Both trajectories are projected onto the plane spanned by the common starting point and the two end points.
- The plot shows loss contours on that plane (paper p.8, Fig. 2).

**Finding**
- "We observe different behaviors: while the trajectory of β2 = 0.8 moves away from the bottom of the basin, for larger β2 the trajectory stays in the level set and has decreasing loss values" (paper p.8, Sec.5).
- The caption says "the small-β2-trajectory diverges" and that the difference "suggests a phase transition for β2 in (0.8, 0.99)". **[Empirical]**

**Not stated in the paper:** the network, batch size, learning rate, number of epochs and number of runs. `README.md:34` says the figure comes from the `losssurface` folder; see `docs/original_code_analysis.md`.

### 9.3 Table 2: ResNet-18 on CIFAR-10 (paper p.8)

**Setup** (paper p.8, Sec.5)
- ResNet-18 (He et al., 2016) on CIFAR-10 (Krizhevsky, 2009).
- β2 ∈ {0.8, 0.9, 0.95, 0.99}, batch size ∈ {8, 16, 32}.
- "With different batch sizes 8, 16, 32, we run each algorithm for 100 epochs without explicit regularization".
- The caption calls the optimizer "Adam". The paper's text does not state β1. The code sets `beta_1 = 0` (`cifar_resnet.py:176`), and Fig. A1 calls the same setting "RMSprop".

The numbers below are copied from the PDF text and checked against a rendered image of the page:

| Batch size | Measure | β2 = 0.8 | β2 = 0.9 | β2 = 0.95 | β2 = 0.99 | SGD |
|---|---|---|---|---|---|---|
| 8 | train acc. | 10.00±0.00 | 10.00±0.00 | 44.53±32.09 | 99.74±0.06 | 100.00±0.00 |
| 8 | test acc. | 10.00±0.00 | 10.00±0.00 | 42.02±29.59 | 70.23±0.26 | 70.37±0.45 |
| 16 | train acc. | 28.70±32.39 | 67.27±8.98 | 96.38±1.35 | 99.75±0.05 | 99.98±0.02 |
| 16 | test acc. | 27.64±30.55 | 62.71±7.71 | 70.11±0.90 | 70.43±0.15 | 69.45±0.38 |
| 32 | train acc. | 66.93±3.07 | 96.72±1.36 | 99.17±0.42 | 99.80±0.14 | 81.50±1.57 |
| 32 | test acc. | 62.99±2.13 | 70.05±1.40 | 71.92±0.50 | 71.34±0.60 | 68.92±1.12 |

**The paper's reading** (paper p.8, Sec.5)
- "First, for fixed batch size, there is a transition point of β2 above which the accuracy suddenly jumps."
- "Second, the transition point is closer to 1 as the batch size decreases."
- The transitions are:
  - **batch size 8:** in [0.95, 0.99] (train accuracy 44.53% → 99.74%);
  - **batch size 16:** in [0.9, 0.95] (67.27% → 96.38%);
  - **batch size 32:** in [0.8, 0.9].
- "As batch size increases from 8 to 16 and then 32, then transition point decreases from 0.99 to 0.95 and then to 0.9."
- The authors explain the first phenomenon by Thm 4.3 and Cor 4.1, and the second by Remark 2 (a smaller $n$ needs a smaller β2). **[Empirical]**

**A misprint in Section 5.** The text says "For batch size 16, the transition point lies in [0.9, 0.95]" and then again "For batch size 16, the transition point lies in [0.8, 0.9]" (paper p.8, Sec.5). The second sentence must mean **batch size 32**. Both the next sentence ("from 8 to 16 and then 32 ... decreases from 0.99 to 0.95 and then to 0.9") and Table 2's batch-size-32 row (66.93% → 96.72% between β2 = 0.8 and 0.9) confirm this.

So the brief's summary "bs8 in [0.95,0.99], bs16 in [0.9,0.95], bs32 in [0.8,0.9]" matches the paper once the misprint is corrected. Nothing in the paper contradicts it.

**Our observations on the table** *(our calculation / reading)*
- **Total failure.** 10.00% is exactly the accuracy of always predicting one class on CIFAR-10's balanced classes. So the batch-size-8 runs with β2 ≤ 0.9 learned nothing. The paper does not say whether their losses became NaN.
- **The ± values are not defined in the paper.** `README.md:26` says each setting was run "3 times" and reports "the mean and standard deviation".
  - The batch-size-16, β2 = 0.8 entries fit this exactly. Three runs at 10%, 10% and 66.10% give a mean of 28.70 and a sample standard deviation (ddof = 1) of 32.39 for training accuracy. Runs at 10%, 10% and 62.92% give 27.64 ± 30.55 for test accuracy.
  - So two of the three runs probably failed completely and one trained partly. This is our inference, not stated in the paper.
- **The transition is not equally sharp everywhere.** At batch size 16, training accuracy rises in steps (28.70 → 67.27 → 96.38). At batch size 32, β2 = 0.8 still reaches 66.93%. The "transition" is a judgment on a 4-value grid.
- **Test accuracy hardly changes above the transition.** At batch size 32: 70.05 (β2 = 0.9), 71.92 (0.95), 71.34 (0.99). The best test accuracy is at β2 = 0.95, not 0.99.
- **The SGD column.** The paper does not give the SGD settings. `README.md:8` calls the script "SGD algorithm with momentum". At this commit, the script passes `momentum=beta_1` with `beta_1 = 0` (`cifar_resnet_SGD.py:176`, `cifar_resnet_SGD.py:186`). See `docs/original_code_analysis.md`.

### 9.4 Table 3: SGD vs Adam at epoch 10 (paper p.9)

**Setup**
- The same setting as Table 2, read at the 10th epoch.
- Only batch sizes 16 and 32, and only β2 = 0.99.

| Batch size | Measure | β2 = 0.99 | SGD |
|---|---|---|---|
| 16 | train acc. | 95.41±0.81 | 65.89±1.28 |
| 16 | test acc. | 70.02±0.17 | 62.62±1.26 |
| 32 | train acc. | 97.92±0.23 | 57.87±0.70 |
| 32 | test acc. | 70.44±0.19 | 56.18±0.86 |

**Finding.** "As Table 3 shows, the accuracy of Adam is much higher than SGD at the 10-th epoch" (paper p.8, Sec.5). **[Empirical]** This is evidence about early speed, not about convergence.

### 9.5 Appendix experiments

**A.1, Figure A1 (supp. p.1–2)**
- *Setup:* ResNet-18 on CIFAR-10, batch size 32, 300 epochs, RMSprop with β2 = 0.99 vs SGD.
- *Finding:* "although SGD manages to achieve 100% training accuracy finally, it takes substantially more time for SGD to converge. The test accuracy of SGD is not as high as RMSprop as well in this case" (supp. p.2). **[Empirical]**
  - One curve per method. The number of runs is not stated.

**A.2, GAN, Table 4 (supp. p.2)**
- *Setup:* DCGAN on CIFAR-10 with the "Jensen-Shannon distance as the loss metric".
  - "In particular, a 5-layer CNN and a 7-layer CNN are used as the generator and the discriminator, respectively."
  - The learning rate is 0.0002 for both networks, with 100K iterations, and "for each β2, 3 repetitions are conducted".
- *Finding:* "The performance of RMSprop indeed benefits from larger choice of β2". **[Empirical]**
  - FID scores: β2 = 0.9: 41.57±1.00; 0.95: 39.92±1.10; 0.99: 38.94±0.77; 0.995: 39.09±0.57; 0.999: 38.26±1.16.
  - Lower FID means better samples. That is the standard convention; the appendix does not spell it out.
  - *Our reading:* only 0.9 is clearly worse. The values for 0.99, 0.995 and 0.999 differ by less than one standard deviation.
  - The batch size is not stated in the appendix.

**A.3, the realizable toy problem, Figures A2 and A3 (supp. p.2–3)**
- *Setup:* $\min_x f(x)=x^2=10x^2+\sum_{j=1}^9(-x^2)$ (Eq. 5): one strong positive gradient signal and nine weak negative ones.
  - The runs start from $x_1=1$ with $v_0=0$. Note that this toy experiment uses a **zero** start for $v$, as PyTorch does.
- *Finding:* the distance to the optimum grows for β2 = 0.1 (plotted over $10^5$ iterations) and β2 = 0.9 (over $10^6$ iterations).
  - For β2 = 0.99, it shrinks, drops sharply after about $5.7\times10^5$ iterations, and then stays at about $10^{-4}$.
  - For β2 = 0.999, it shrinks slowly (from about $10^{1}$ to about $10^{0.7}$ over $10^6$ iterations).
  - "The phase transition point is between 0.9 and 0.99 for toy problem (5)" (supp. p.3, Fig. A3). **[Empirical]**
  - *Our reading:* "converges" for β2 = 0.999 is an extrapolation of a slowly falling curve. After $10^6$ iterations, the distance is still larger than at the start.

**A.4, the non-realizable toy problem, Figure A4 (supp. p.3–4)**
- *Setup:* the example of Section 6.3 with $a=10$, run with RMSprop, AMSGrad and SGD for $10^7$ iterations, with $\eta_t=0.1/\sqrt t$.
- *Finding:*
  - "SGD converges". "AMSGrad also converges slowly to $x^\star$".
  - "RMSprop fails to converge to the global minimum in $1\times10^7$ iterations ... x moves away from the global optimum even if we set the initialization to be $x_0=x^\star$". "x stays at some distance dependent on β2 away from the optimum" (supp. p.4). **[Empirical]**
  - The β2 used for RMSprop is not stated in the appendix. `README.md:32` says the script's default is RMSprop with β2 = 0.999; the README numbers the figures differently.
- *A problem with the text:* the paragraph ends with "when β2 becomes closer to zero, the distance is smaller". This seems to contradict Thm 4.3, whose region size $Q_{3,3}\sqrt{D_0}$ shrinks as β2 → **1**. We could not tell which one the authors meant.

**A.5, histograms of ρ1, ρ2, ρ3, Figure A5 (supp. p.4–5)**
- *Setup:* MNIST, batch size 16 ($n=3750$), β2 = 0.99, measured per coordinate "in the beginning epochs of training".
- *Finding:* the ρ's stay well below their worst-case values, so the practical bound is roughly $1-O(n^{-2})$ to $1-O(n^{-1.5})$. That is still far from the β2 values used in practice (Section 7.9). **[Empirical]**

### 9.6 What the paper does not state about its experiments

The following are "not stated" in the paper or appendix:
- the learning rate of the MNIST and CIFAR-10 runs;
- β1 for Tables 2–3;
- the number of runs and the meaning of ± for Tables 2–3;
- data augmentation and normalization;
- the network and hyper-parameters for Figure 2;
- whether training accuracy was measured in train or eval mode;
- the SGD settings;
- the ε values;
- the β2 used in Figure A4.

The upstream README and code fill in some of these. Some of what they say disagrees with each other (Section 4.4 and 9.3; `README.md:26` vs `cifar_resnet.py:96`). See `docs/original_code_analysis.md`.

---

## 10. What the experiments show, and what they cannot establish

**What they show** **[Empirical]**
- In the settings tested, β2 matters a lot. Too small a β2 gives failed or poor training, and a large enough β2 trains well:
  - on the counterexample: Figure 1;
  - on CIFAR-10 with ResNet-18: Table 2;
  - on the toy problem: Figure A3;
  - for GAN quality: Table 4.
- In Table 2, the β2 at which training starts to work moves toward 1 as the batch size shrinks (as $n$ grows). That is the direction Remark 2 predicts.
- Adam with β1 = 0 trains much faster than SGD in the first 10 epochs on CIFAR-10 (Table 3).

**What they cannot establish**
1. **Convergence.** Every run is finite (100 epochs; 750,000 iterations for Figure 1; $10^6$–$10^7$ for the toys). Finite curves cannot prove convergence or divergence in the sense of the theorems (paper p.5, Table 1 defines both via infinitely many iterations).
2. **The theorems' quantity was not measured.** The theorems bound the full-gradient norm. The experiments report accuracy (Table 2–3), FID (Table 4), or distance to a known optimum (toys). Nobody measured $\lVert\nabla f\rVert_1$, $D_0$, $D_1$ or $L$, or checked condition (4). The ρ histograms (App.A.5) are the only link.
3. **The experiments lie outside the theorems' conditions.** Every experimental β2 is far outside condition (4) (Section 7.9). So the experiments cannot "confirm the theorems". They can only show behaviour that is *qualitatively similar* to them.
   - *(our observation)*: ResNet-18 with ReLU activations is not differentiable everywhere, so its loss is not $L$-smooth in the strict sense. The paper does not discuss this.
4. **Few runs, no statistics.** The README says 3 runs per setting (`README.md:26`); the paper does not say. There are no confidence intervals or tests. Some entries have huge spreads (for example 28.70±32.39), which suggests mixed outcomes across runs.
5. **A coarse grid.** Four β2 values locate a "transition" only inside intervals such as [0.9, 0.95]. With 4 values, one cannot tell a sharp threshold from a smooth change.
6. **One architecture and dataset per claim.** Table 2 uses only ResNet-18 on CIFAR-10. Figure 2 uses one MNIST network. Nothing shows the pattern carries over to other models or datasets.
7. **Only one learning rate**, per the README. Whether the transition moves with the learning rate is untested.
8. **Only β1 = 0** (Tables 2–3). The Adam case with the usual β1 = 0.9 is not tested.
9. **The gap with theory is huge.** The empirical transitions (0.8–0.99) differ from the worst-case bound ($1-\beta_2\approx10^{-9}$ to $10^{-12}$ before constants) by many orders of magnitude. The authors acknowledge this gap (paper p.7, Remark 2).
10. **Projections can mislead.** Figure 2 is a 2-D projection of a very high-dimensional path, for one pair of runs.
11. **A hidden implementation detail.** Both CIFAR-10 scripts call `net.eval()` before training (`cifar_resnet.py:181`, `cifar_resnet_SGD.py:181`), and neither script calls `.train()` anywhere (our grep).
    - So the ResNet-18 behind Tables 2–3 was apparently trained with its BatchNorm layers in evaluation mode. The paper does not mention this.
    - The consequences are discussed in `docs/original_code_analysis.md` (§3.4). It is one more reason not to treat Table 2 as a measurement of "RMSprop on a standard ResNet-18".

---

## 11. Relevance to our project

### 11.1 Our setting compared with the paper's

| | Paper (theory) | Paper (CIFAR experiments) | Our project |
|---|---|---|---|
| Data | finite sum of $n$ batch losses | CIFAR-10, 50,000 training images | Fashion-MNIST (Xiao et al., 2017). 50,000 training / 10,000 validation, stratified (DECISIONS.md D-006). |
| Model | any $L$-smooth $f_j$ | ResNet-18 | small CNN, 105,866 parameters planned (PROJECT_PLAN.md P3) |
| Optimizer | Alg. 1, β1 = 0 | Adam with β1 = 0, bias corrected (Section 3.5) | `torch.optim.RMSprop`, momentum 0: $v_0=0$, no bias correction, ε = 1e-8 outside the square root (`rmsprop.py:124-126`, `:317`, `:326-331`) |
| β2 | satisfies (4) | 0.8, 0.9, 0.95, 0.99 | α = β2 ∈ {0.8, 0.9, 0.95, 0.99, 0.999} (spec §10, Stage C) |
| Step size | $\eta_1/\sqrt t$ | decayed every epoch in the code (`cifar_resnet.py:96`) | mostly a constant $10^{-3}$. Stage F optionally tests an inverse-square-root schedule. |
| Batch size → $n$ | any $n$ | 8, 16, 32 → 6250, 3125, 1563 | 32, 128 (and 8 as an extension) → 1563, 391 (6250) |
| Length | $T\to\infty$ epochs | 100 epochs (156,300–625,000 steps) | 10 epochs (3,910 steps at bs 128; 15,630 at bs 32; 62,500 at bs 8) |

### 11.2 Theoretical conditions our setting does not satisfy

| Condition in the theorems | Our setting | Consequence |
|---|---|---|
| Diminishing step size $\eta_t=\eta_1/\sqrt t$ (paper p.4) | Constant learning rate in most stages | No theorem applies. Even SGD with a constant step only reaches a noise-sized region (paper p.7, Remark 3). |
| Special start of $v$ (Alg. 1), or zero start **with** bias correction (Alg. 2) | Zero start, **no** bias correction | Covered by no theorem. The paper only argues informally that the start does not matter asymptotically (paper p.3). Our runs are short, so the start does matter (Section 11.5). |
| Condition (4): $1-\beta_2$ tiny (worst case $O(n^{-3.5})$) | Smallest $1-\beta_2$ is $10^{-3}$ | Not satisfied by any run, by a factor of $10^6$–$10^8$ before constants (Section 7.9). |
| Fixed batches $f_0,\dots,f_{n-1}$; only their order is shuffled (paper p.3) | A new permutation of *samples* each epoch, so batches change; the last batch is smaller (80 images at bs 128, 16 at bs 32) (D-005) | Not the setting analysed. The authors say shuffling "is not a key factor" (paper p.5) but give no proof for this case. |
| Each $\nabla f_j$ is $L$-Lipschitz | *(our observation)*: if the CNN uses ReLU or max-pooling, the loss is not differentiable everywhere. If it uses BatchNorm, each batch loss depends on which samples share the batch. | Technically violated. This is common to almost all deep-learning uses of these theorems, including the paper's own experiments. |
| Realizable ($D_0=0$) for stationary points; otherwise only a bounded region | Unknown. If the CNN cannot fit all 50,000 training labels, $D_0>0$. | At best, the theory would promise a bounded region (Thm 4.3), and only if all the other conditions held. We do not measure $D_0$ or $D_1$. |
| $T\to\infty$; bounds on the best epoch's full-gradient ℓ1 norm | 10 epochs; we mainly record loss and accuracy | Our curves cannot confirm or refute the bounds. The closest quantity we record is the gradient norm on the fixed 10,000-image probe set (D-006). That is still not the theorem's quantity (a subset; possibly a different norm). |

**Conditions our setting does satisfy**
- ε ≥ 0 is allowed (paper p.4).
- The loss is bounded below (cross-entropy ≥ 0).
- β1 = 0 (momentum 0).
- The data are reshuffled every epoch.

### 11.3 What our experiments can test

All of the following are empirical questions, not tests of the theorems.
1. **RQ1.** Does β2 noticeably change training stability and accuracy of PyTorch RMSprop on Fashion-MNIST within a fixed 10-epoch budget? Is there an abrupt change (a "transition") anywhere in our 5-value grid? This tests whether the *qualitative* pattern of Table 2 appears on a different, easier dataset and a smaller model.
2. **RQ2.** Does the β2 effect depend on batch size, in the direction of Remark 2 (more batches per epoch → larger β2 needed)?
   - Equal epochs mean different numbers of steps: 3,910 vs 15,630 vs 62,500. That confounds this comparison.
3. **RQ3.** Does the learning rate interact with β2? The paper does not address this, and its β2 condition does not contain $\eta_1$.
4. **RQ5.** How much do zero-start RMSprop and bias-corrected Adam with β1 = 0 differ *in finite time*? The paper claims only that the start does not matter asymptotically (paper p.3). Section 3.5 gives the exact algebraic difference.
5. **Stage F.** Does an inverse-square-root schedule, which is closer to the theory, change the β2 picture compared with a constant rate? Even then, the theorems still do not apply, because of the start value, condition (4) and the changing batches.

### 11.4 What our experiments cannot test

- Theorems 4.1–4.4 and Corollary 4.1, because their conditions do not hold and they are asymptotic statements with unknown constants.
- Whether a critical threshold $\beta_2^*$ exists in the paper's sense. A 5-value grid with 3 seeds can only locate an interval where behaviour changes.
- The realizable vs non-realizable distinction, unless $D_0$ is estimated. A training loss that stays well above zero would only *hint* at $D_0>0$.
- Whether our results carry over to other models, datasets or optimizers.

### 11.5 Points to keep in mind when reading our results *(our calculations)*

- **The first step is large with a zero start.** PyTorch RMSprop's first step per coordinate is about $\eta/\sqrt{1-\alpha}$:
  - 2.2 × lr for α = 0.8;
  - 10 × lr for α = 0.99;
  - 31.6 × lr for α = 0.999.
  
  The paper's initialization would instead start with *small* steps (Section 3.6). So early loss spikes at large α may come from the zero start, not from β2's "memory".
- **The zero-start bias lasts long at α = 0.999.** If gradient sizes stayed constant, steps would be inflated by $1/\sqrt{1-\beta_2^{\,t}}$ at step $t$.
  - For α = 0.999 at batch size 128 ($n=391$), $1-\beta_2^{\,t}$ is only 0.32 after epoch 1 (steps about 1.76× too large) and 0.98 after epoch 10.
  - Reaching 0.99 takes about 4,600 steps, which is about 11.8 epochs. That is longer than our whole 10-epoch run.
  - At batch size 32, it takes about 2.9 epochs. For α ≤ 0.99, it takes at most about 1.2 epochs.
- **The memory is a large part of an epoch at α = 0.999.** At batch size 128, it is about 1,000 steps, about 2.6 epochs. For α ≤ 0.95, it is less than 0.06 epochs (Section 4.2).
- **Comparing with the paper's Table 2.** That table comes from Adam with β1 = 0 and bias correction, not from `torch.optim.RMSprop`. Our Stage D option D (paper-style Adam) is the closest match to it. Our Stage C runs test "standard PyTorch RMSprop".

---

## 12. Glossary

| Term | Meaning |
|---|---|
| Adaptive optimizer | An optimizer that gives each parameter its own effective step size, based on past gradients (RMSprop, Adam, AdaGrad). |
| AdaGrad | An adaptive method that divides by the square root of the *sum* of all past squared gradients (Duchi et al., 2011). |
| AMSGrad | The variant of Adam proposed by Reddi et al. (2018). It keeps $v$ from decreasing (paper p.4, Sec.2.1). |
| Batch / mini-batch | The group of training examples used for one gradient step. In the paper, $f_j$ is the loss of batch $j$. |
| β1 | The moving-average weight of the gradient (momentum) in Adam. RMSprop has β1 = 0. |
| β2 (PyTorch: `alpha`) | The moving-average weight of the squared gradient. Its memory is about $1/(1-\beta_2)$ steps. |
| Bias correction | Dividing $m_t$ and $v_t$ by $1-\beta^t$ to undo the effect of starting them at zero (Kingma & Ba, 2015). |
| Bounded region (convergence to) | The gradient eventually becomes small but not zero. Here: below a level proportional to $Q_{3,3}\sqrt{D_0}$ (Thm 4.3). |
| Critical point = stationary point | A point where the gradient is zero. |
| Divergence (in this paper) | The gradient norm goes to infinity (paper p.5, Table 1). |
| Dual cone of the gradient | Here, the directions that do not point uphill. Leaving it means the average step increases the loss (paper p.4). |
| Epoch | One pass over all $n$ batches. |
| ε (epsilon) | A small constant added to $\sqrt v$ to avoid division by zero. In the paper and in PyTorch, it is outside the square root. |
| EMA (exponential moving average) | $v_t=\beta v_{t-1}+(1-\beta)(\text{new value})$. Older values get geometrically smaller weights. |
| FID | Fréchet Inception Distance, a GAN quality score; lower is better. |
| Full batch | Using all data for every step ($n=1$). |
| Growth condition (2) | $\sum_j\lVert\nabla f_j\rVert^2\le D_1\lVert\nabla f\rVert^2+D_0$ (Assumption 1.1). |
| Interpolation regime | The model can fit all training data at once, so all batch gradients vanish together ($D_0=0$). |
| Iteration / step | One parameter update. |
| $L$-smooth (gradient Lipschitz) | $\lVert\nabla f(x)-\nabla f(y)\rVert\le L\lVert x-y\rVert$: the gradient changes at a bounded rate. |
| Non-realizable | $D_0>0$: the batches disagree even at the best point. |
| $O(\cdot)$ | "At most a constant times". The constant is hidden and may be very large. |
| Phase transition (here) | A change in qualitative behaviour (divergence → non-divergence, or poor → good accuracy) as β2 crosses some value. |
| Problem-dependent hyper-parameter | A hyper-parameter whose safe value depends on the problem, like the GD step size $<2/L$. |
| Random reshuffling | Visiting every batch once per epoch in a fresh random order (sampling without replacement). |
| Realizable | $D_0=0$; the same as the strong growth condition. |
| RMSprop | Divide each gradient coordinate by the square root of an EMA of its squared values (Tieleman & Hinton, 2012). |
| SGC (strong growth condition) | The growth condition with $D_0=0$ (Vaswani et al., 2019, as cited on paper p.2). |
| signSGD | Moving each coordinate by a fixed amount in the direction of the sign of its gradient. It is RMSprop with β2 = 0 and ε = 0. |
| Universal hyper-parameter | A value that works for all problems, like a standard momentum coefficient (paper p.3). |
| ℓ1 / ℓ2 norm | The sum of absolute values / the square root of the sum of squares of a vector's entries. |

---

## 13. Citation verification, problems found, and notes for the experiment design

### 13.1 Citation verification table for `report/references.bib`

DBLP and OpenReview showed bot-check pages when we checked them, so we verified every entry against another authoritative source. The exact URL used is also written as a `% verified:` comment above each entry in the `.bib` file.

| Key | Reference | Verified against | Notes |
|---|---|---|---|
| shi2021rmsprop | Shi, Li, Hong, Sun. RMSprop converges with proper hyper-parameter. ICLR 2021 | https://iclr.cc/virtual/2021/poster/3374 (title, four authors in order, "2021 Poster", link to OpenReview forum 3UDSdyIcBDA) and the camera-ready PDF p.1 | The NSF PAR record lists only two authors, so do not use it for authors. |
| tieleman2012rmsprop | Tieleman & Hinton. Lecture 6e: rmsprop: Divide the gradient by a running average of its recent magnitude. Neural Networks for Machine Learning (Coursera), 2012 | https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf (slide title; PDF created 2012-10-09); https://www.cs.toronto.edu/~tijmen/csc321/ (lists "Lecture 6e: Rmsprop: ..." with videos hosted on Coursera) | The slides name Geoffrey Hinton (with Nitish Srivastava and Kevin Swersky) as presenter and credit the method to "Tijmen Tieleman, unpublished". The author order "Tieleman and Hinton" follows the paper's own reference list (paper p.10). The slides say "Lecture 6e". We found no source for the number "6.5" used in the brief. |
| kingma2015adam | Kingma & Ba. Adam: A Method for Stochastic Optimization. ICLR 2015 | https://export.arxiv.org/api/query?id_list=1412.6980 (arXiv record, comment: "Published as a conference paper at the 3rd International Conference for Learning Representations, San Diego, 2015") | Algorithm 1 and the defaults were also checked in the arXiv PDF (v9, p.2). |
| reddi2018convergence | Reddi, Kale, Kumar. On the Convergence of Adam and Beyond. ICLR 2018 | https://www.iclr.cc/Conferences/2018/Schedule?showEvent=370 (listed as an Oral, links OpenReview ryQu7f-RZ); arXiv 1904.09237 ("Appeared in ICLR 2018") | The ICLR pages write "Sashank Reddi". arXiv writes "Sashank J. Reddi". |
| xiao2017fashion | Xiao, Rasul, Vollgraf. Fashion-MNIST. arXiv:1708.07747, 2017 | https://export.arxiv.org/api/query?id_list=1708.07747 | Primary category cs.LG. |
| lecun1998gradient | LeCun, Bottou, Bengio, Haffner. Gradient-based learning applied to document recognition. Proc. IEEE 86(11):2278–2324, 1998 | https://api.crossref.org/works/10.1109/5.726791 | Crossref gives initials only. It spells "Lecun"; the bib uses the usual "LeCun". |
| krizhevsky2009learning | Krizhevsky. Learning Multiple Layers of Features from Tiny Images. Tech. report, 2009 | https://www.cs.toronto.edu/~kriz/cifar.html (asks users to cite this report) and the report PDF (title page dated April 8, 2009) | The PDF does not print an institution. "University of Toronto" comes from the hosting site. |
| he2016deep | He, Zhang, Ren, Sun. Deep Residual Learning for Image Recognition. CVPR 2016, pp. 770–778 | https://api.crossref.org/works/10.1109/CVPR.2016.90 ; CVF open-access page agrees | |
| paszke2019pytorch | Paszke et al. (21 authors). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 2019 (vol. 32) | https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html and its official BibTeX | The official BibTeX has empty pages, so pages are omitted. |
| hunter2007matplotlib | Hunter. Matplotlib: A 2D Graphics Environment. Computing in Science & Engineering 9(3):90–95, 2007 | https://api.crossref.org/works/10.1109/MCSE.2007.55 | |
| robbins1951stochastic | Robbins & Monro. A Stochastic Approximation Method. Ann. Math. Statist. 22(3):400–407, 1951 | https://api.crossref.org/works/10.1214/aoms/1177729586 | |
| duchi2011adaptive | Duchi, Hazan, Singer. Adaptive Subgradient Methods for Online Learning and Stochastic Optimization. JMLR 12:2121–2159, 2011 | https://jmlr.org/papers/v12/duchi11a.html | JMLR gives issue/number 61. |
| zou2019sufficient | Zou, Shen, Jie, Zhang, Liu. A Sufficient Condition for Convergences of Adam and RMSProp. CVPR 2019 | https://api.crossref.org/works/10.1109/CVPR.2019.01138 (pp. 11119–11127) | The CVF open-access page gives pp. 11127–11135. The bib uses the DOI record's pages. |
| defossez2022simple | Défossez, Bottou, Bach, Usunier. A Simple Convergence Proof of Adam and Adagrad. TMLR 2022 | https://jmlr.org/tmlr/papers/bib/ZPQhzTSWA7.bib (official TMLR listing, Oct 2022); arXiv 2003.02395 ("final TMLR version") | |
| zhang2022adam | Zhang, Chen, Shi, Sun, Luo. Adam Can Converge Without Any Modification On Update Rules. NeurIPS 2022 (vol. 35), pp. 28386–28399 | https://proceedings.neurips.cc/paper_files/paper/2022/hash/b6260ae5566442da053e5ab5d691067a-Abstract-Conference.html and its official BibTeX | DOI 10.52202/068431-2058. |
| ioffe2015batch | Ioffe & Szegedy. Batch Normalization. ICML 2015, PMLR 37:448–456 | https://proceedings.mlr.press/v37/ioffe15.html | |

All 16 requested entries were verified. None was left out.

### 13.2 Typos and inconsistencies found in the paper

1. **"Batch size 16" appears twice** in Section 5 (paper p.8). The second one means batch size 32 (Section 9.3).
2. **Algorithm 1 writes $m_{l,k,i}$** in the update; it should be $m_{k,i}$ (paper p.3).
3. **Remark 2 prints "$1-\beta_2\ge O(1/(n\rho_1\rho_2\rho_3))$".** It should be "≤" (paper p.7; supp. p.25).
4. **Remark 2 gives $\rho_2\in[0,n]$ and $\rho_3\in[1,\sqrt n]$** (paper p.6). The appendix gives $\rho_2\in[1,n]$ and $0\le\rho_3\le\sqrt n\rho_1\le n$ (supp. p.13).
   - Only the appendix ranges reproduce the stated worst case $n^{-3.5}$, since $n\cdot\sqrt n\cdot n\cdot n=n^{3.5}$.
   - The measured $\rho_3\approx0.01$ (supp. p.5) also contradicts "$\rho_3\ge1$".
5. **Remark 3 points to "Appendix A.2"** for an example that diverges to infinity (paper p.7). In the supplementary, A.2 is the GAN experiment; the toy example with growing distance is A.3.
6. **A.4 says "when β2 becomes closer to zero, the distance is smaller"** (supp. p.4). That seems to contradict Thm 4.3 (the region shrinks as β2 → 1).
7. **Algorithm 2's bias-correction exponent $nk+i$** equals $n$ at the first step (supp. p.5).
8. **Thm B.2 is titled for Adam** but says "randomly shuffled RMSprop" (supp. p.5).
9. **The appendix says "$C_5$ proportional to $\sqrt{T_2}$"**, but Eq. (39) makes $C_5$ proportional to $T_2$ (supp. p.26–27).
10. **The abstract calls $\beta_2^*$ a conjecture**; the conclusion says the findings "reveal" it (paper p.1 vs p.9).
11. **The same setting has two names.** Table 2's caption says "Adam", while Figure A1 calls the same setting "RMSprop" (paper p.8; supp. p.2).
12. **Upstream README mismatches.** Its title, figure numbers and appendix numbers differ from the camera-ready version (`README.md:2`, `README.md:12-16`, `README.md:30-32`). Its "learning rate is fixed" contradicts `cifar_resnet.py:96`.

### 13.3 Notes for the experiment design

These are suggestions only. They do not change the methodology.

1. **Learning-rate schedule (Stage F).**
   - The README says the CIFAR learning rate was "fixed as 1e-3" (`README.md:26`), but the code resets it after every epoch to `initial_lr/np.sqrt(1+epoch)` (`cifar_resnet.py:96`).
   - Algorithm 1 uses yet another form, $\eta_1/\sqrt{kn}$ in epoch $k$.
   - Stage F should state exactly which of these it imitates, and should not call any of them "the paper's setting". The code analysis (`docs/original_code_analysis.md`) should settle what the code really does.
2. **The zero-start transient at α = 0.999.** At batch size 128, PyTorch RMSprop with α = 0.999 stays in its zero-start warm-up for most of a 10-epoch run (Section 11.5), and its first step is about 31.6 × lr.
   - We suggest that `docs/methodology.md` names this as a known confound for α = 0.999.
   - Logging the mean of $v$ (or the effective step size) in the first epoch would help explain early spikes. This is optional.
3. **Wording for the report.**
   - Describe our experiments as testing the paper's *empirical* claims (the Table 2 pattern; the direction of Remark 2), not Thm 4.3 or Cor 4.1.
   - Avoid "critical threshold β2*". Say "the β2 interval in which behaviour changes".
4. **Comparing with Table 2.** Table 2 is Adam with β1 = 0 and bias correction. Stage D option D (paper-style Adam) is the right comparison. Stage C (PyTorch RMSprop) is a different optimizer in early training (Section 3.5).
5. **The misprint.** Cite the batch-32 transition as "[0.8, 0.9] (printed as 'batch size 16' on p.8; a misprint)".
6. **Bibliography style.** The `.bib` uses `url` and `doi` fields, which classic `plain` silently drops.
   - `natbib.sty`, `plainnat.bst` and `unsrtnat.bst` are installed in the BasicTeX 2026 tree (checked with `kpsewhich`).
   - A scratch test document citing all 16 keys compiled with no BibTeX or LaTeX warnings under both `plain` and `plainnat`. `plainnat` printed the URLs and DOIs.
7. **Library version.** The PyTorch line numbers in this document come from torch 2.15.0 in `.venv`. D-004 mentions torch 2.14 in the students' older environment. Line numbers may differ between versions; the behaviour (zero start, ε outside the square root, no bias correction) does not.
8. **Possible exam questions.** The inconsistencies in Section 13.2 (especially items 3, 4 and 6) are good material for the study guide. Students may be asked about the $O(n^{-3.5})$ bound and why it is so far from practice.
