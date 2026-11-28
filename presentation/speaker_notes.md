# Speaker notes

These are notes for `presentation/slides.pdf` (12 slides). Build the slides with `bash scripts/build_docs.sh slides`.

## How to use these notes
- **Length.** About 11 minutes, including a 2-minute live demo on slide 11. Without the demo, it is about 9 minutes.
- **"Say" text.** These are suggested words. The sentences are short on purpose. You may read them at first. Then practise with a timer until you can say them freely.
- **Speak slowly.** Pause after each slide title. Point at the figure while you talk about it.
- **Questions.** Each slide ends with likely questions and one-line answers. The section numbers in brackets tell you where to read more, for example [results_analysis §2] means `docs/results_analysis.md`, section 2.
- **Numbers.** The numbers on the slides come from `results/tables/macros.tex`. The numbers in these notes come from the files named under each slide. Do not change a number without checking that file.

## Suggested speaker split
This split only decides **who speaks**. Change it as you like.

| # | Slide | Speaker | Time | Clock |
|---|---|---|---|---|
| 1 | Title | Mustafa Efe Arslan and Taha Yagız Yılmaz | 0:30 | 0:30 |
| 2 | Problem and motivation | Mustafa Efe Arslan | 0:45 | 1:15 |
| 3 | The paper | Mustafa Efe Arslan | 1:05 | 2:20 |
| 4 | RMSprop and the role of β2 | Mustafa Efe Arslan | 1:00 | 3:20 |
| 5 | Fashion-MNIST | Taha Yagız Yılmaz | 0:35 | 3:55 |
| 6 | A small CNN | Taha Yagız Yılmaz | 0:30 | 4:25 |
| 7 | Experimental methodology | Taha Yagız Yılmaz | 0:50 | 5:15 |
| 8 | Effect of β2 on training | Taha Yagız Yılmaz | 1:10 | 6:25 |
| 9 | Batch size and learning rate | Mustafa Efe Arslan | 0:55 | 7:20 |
| 10 | Optimizer comparison | Mustafa Efe Arslan | 0:50 | 8:10 |
| 11 | Live demo | Taha Yagız Yılmaz talks and clicks; Mustafa Efe Arslan keeps the fallback terminal ready | 2:00 | 10:10 |
| 12 | Conclusions and limitations | Taha Yagız Yılmaz, then Mustafa Efe Arslan | 1:00 | 11:10 |

Each student speaks for about 5.5 minutes.

## How to say the symbols
| Written | Say |
|---|---|
| β2, β1 | "beta two", "beta one" |
| η, ε | "eta", "epsilon" |
| 10⁻³ (also written 1e-3) | "ten to the minus three" |
| ± | "plus or minus" |
| RMSprop, SGD, ICLR | "R-M-S-prop", "S-G-D", "I-C-L-R" |
| CIFAR-10, MNIST | "see-far ten", "em-nist" |

---

## Slide 1: Title (0:30) Mustafa Efe Arslan and Taha Yagız Yılmaz
**Goal:** introduce yourselves and the topic in one breath.

**Say:**
> **Mustafa Efe Arslan:** Good morning. My name is Mustafa Efe Arslan.
>
> **Taha Yagız Yılmaz:** And my name is Taha Yagız Yılmaz.
>
> **Mustafa Efe Arslan:** Our project is about RMSprop, an optimizer for neural networks. We chose a paper from ICLR 2021. It studies one setting of RMSprop, called beta two. We applied its experiments to a new dataset, Fashion-MNIST. We will explain the idea, show our results, and give a short live demo.

**Likely questions:**
- *Which assignment option is this?* Apply a machine learning algorithm from a published paper to a new dataset [requirements_spec §1].

---

## Slide 2: Problem and motivation (0:45) Mustafa Efe Arslan
**Goal:** theory says RMSprop can fail; practice says it works. Why?

**Say:**
> RMSprop is a widely used optimizer. It gives each weight its own step size.
>
> In 2018, Reddi and co-authors showed a problem. RMSprop and Adam can fail, even on very simple convex problems.
>
> But in practice, RMSprop usually trains neural networks well. So theory and practice do not agree.
>
> The paper we chose explains this gap with one hyper-parameter, called beta two.
>
> Our question is: how does beta two change RMSprop training on a new dataset? And does the effect depend on the batch size and the learning rate?

**Likely questions:**
- *What does "fail" mean in Reddi et al.?* On a simple one-dimensional convex problem, RMSprop with a small β2 does not reach the best point [paper_analysis §5.1].
- *What is a hyper-parameter?* A setting we choose before training, like the learning rate or β2. The model does not learn it.
- *Why RMSprop and not Adam?* The paper studies RMSprop. Adam with β1 = 0 is almost the same method, and we compare both on slide 10.
- *What are your research questions?* Five: the effect of β2, its link with batch size, the learning rate, a comparison with Adam and SGD, and RMSprop vs Adam with β1 = 0 [methodology §2].

---

## Slide 3: The paper (1:05) Mustafa Efe Arslan
**Goal:** the main theorem in plain words, the experiment table, and its limits.

**Say:**
> The paper is by Shi, Li, Hong and Sun.
>
> Their main idea is about order. The old counterexample first fixes beta two, and then builds a bad problem. In practice, we first have the problem, and then we tune beta two.
>
> Theorem 4.3 says: if beta two is close enough to one, RMSprop does not diverge. It reaches a region with small gradients. This region shrinks as beta two goes to one.
>
> *(Point at the table.)* This is their CIFAR-10 experiment. With batch size 8, beta two of 0.8 or 0.9 gives only ten percent. That is chance level. With 0.99, it gives almost one hundred percent. So smaller batches need a larger beta two.
>
> But the proven condition is very strict. And a critical beta two is only a conjecture.

**Likely questions:**
- *What does "converge" mean in the paper?* Not "find the best model". The smallest full-gradient norm seen so far becomes small: inside a bounded region in general, and going to zero when the model can fit all data (Corollary 4.1) [paper_analysis §7.1].
- *How strict is the condition?* In the worst case 1 − β2 ≤ O(n^−3.5). For n = 391 mini-batches that is about 10^−9, if the hidden constant is 1. Practical values such as 0.99 are far from it [paper_analysis §7.9].
- *Does your experiment test the theorem?* No. Our β2 values and our constant learning rate are outside its assumptions. We only compare the behaviour qualitatively.
- *Why does a smaller batch need a larger β2?* A smaller batch means more mini-batches n per epoch and more noise. The paper's sufficient condition gets stricter as n grows (Remark 2) [paper_analysis §7.5].
- *Which optimizer did the paper really use?* The table says Adam. The code sets β1 = 0, so it is RMSprop with bias correction [paper_analysis §9.3].
- *Why exactly 10%?* CIFAR-10 has 10 balanced classes, so always predicting one class gives 10%.
- *Does the paper prove that small β2 must fail?* No. It proves the large-β2 side. The failure side rests on Reddi et al.'s example and on experiments [paper_analysis §8.2].

**Numbers from:** `docs/paper_analysis.md` §9.3 (copied from the paper's Table 2) and §7.9.

---

## Slide 4: RMSprop and the role of β2 (1:00) Mustafa Efe Arslan
**Goal:** the update rule, what β2 does, and the bias-correction detail. The figure is **not data**.

**Say:**
> This is the RMSprop update. For each weight, v is a moving average of squared gradients. Beta two decides how much of the old average we keep. The step is the gradient divided by the square root of v. So weights with large recent gradients take smaller steps.
>
> Beta two sets the memory: about one over one minus beta two updates. That is 5 updates for 0.8, and 1000 for 0.999. The left plot shows this. Both plots are a mathematical illustration, not data.
>
> The paper's code used Adam with beta one equal to zero. That is RMSprop plus a bias correction. Without it, RMSprop's first steps are larger, for example ten times at 0.99.

**Likely questions:**
- *Why is ε outside the square root?* PyTorch's RMSprop and the paper both define it that way. It only prevents division by zero; we use 10^−8 [methodology §5].
- *Why is the memory about 1/(1 − β2)?* The weights (1 − β2)·β2^k fall geometrically. Their average age is β2/(1 − β2), which is about 1/(1 − β2) [paper_analysis §4.2].
- *What does bias correction do?* v starts at zero, so early values of v are too small. Adam divides v by 1 − β2^t. RMSprop does not, so its first update is 1/√(1 − β2) times Adam(β1 = 0)'s: 10 times at 0.99 and about 31.6 times at 0.999. At 0.999, its updates stay more than 1.1 times larger for about 1,750 updates [results_analysis §2, §6].
- *What happens if β2 is very small?* v follows only the latest gradients, so each step is close to the sign of the gradient, and the size information is lost [paper_analysis §4.3].
- *In PyTorch, where is β2?* It is the `alpha` argument of `torch.optim.RMSprop`.
- *Did you write RMSprop yourselves?* There is an educational version in `src/manual_rmsprop.py`. Tests check that it matches `torch.optim.RMSprop`. The experiments use the PyTorch version.
- *Is the plot real data?* No. It is computed from the formulas only.

---

## Slide 5: Fashion-MNIST (0:35) Taha Yagız Yılmaz
**Goal:** the dataset and the clean split.

**Say:**
> Thank you. Now our setup.
>
> We use Fashion-MNIST: 70,000 small grayscale images of clothes, in 10 classes. The paper did not use this dataset.
>
> We split the official training images into 50,000 for training and 10,000 for validation. Each class has the same number of images.
>
> We used the 10,000 test images only at the end, after we chose our final model. We used no data augmentation.

**Likely questions:**
- *Why Fashion-MNIST?* The paper did not use it, it has the same image format as MNIST, and it is small enough to run many settings with 3 seeds on a laptop.
- *Why a validation set?* To choose settings without the test set. The test set was used only after the model choice was saved in git [methodology §9].
- *Which classes are hard?* Shirt is the hardest (74.7% test accuracy for the demo model), then Pullover (84.3%) and Coat (86.7%). They look alike [results_analysis §8].
- *How did you normalize the images?* Pixels are scaled to [0, 1], then standardized with the mean 0.286 and SD 0.353 of the 50,000 training images only [methodology §3].
- *What is the "probe" set?* A fixed set of 10,000 training images. We use it to measure the full-batch loss and gradient norm in the same way in every run [methodology §3].

---

## Slide 6: A small CNN (0:30) Taha Yagız Yılmaz
**Goal:** a simple model, the same for every run.

**Say:**
> Our model is a small CNN: two convolution layers with ReLU and max-pooling, then two fully connected layers. It has 105,866 parameters.
>
> There is no dropout, no batch normalization and no weight decay. So only the optimizer settings change between runs. And with the same seed, every optimizer starts from exactly the same weights.

**Likely questions:**
- *Why not ResNet-18, like the paper?* We wanted many controlled runs with 3 seeds on one laptop. This CNN trains one epoch in about 1.4–1.8 seconds on the laptop's GPU (batch size 128 and 32) [methodology §11].
- *Why no batch normalization?* It changes how training behaves. Without it, only the optimizer settings change.
- *Why is there no softmax layer?* PyTorch's cross-entropy loss applies log-softmax itself. A second softmax would be a bug.
- *Where are most of the parameters?* In the first fully connected layer: 1568 × 64 + 64 = 100,416.
- *Why do the image sizes go 28 → 14 → 7?* Padding 1 keeps the size after each 3 × 3 convolution, and each 2 × 2 max-pool halves it.

**Numbers from:** `docs/methodology.md` §4 and `src/model.py`.

---

## Slide 7: Experimental methodology (0:50) Taha Yagız Yılmaz
**Goal:** a fair, pre-planned design.

**Say:**
> This is our experiment plan. The main experiment is RMSprop with five beta two values and three batch sizes: 8, 32 and 128. We also tested three learning rates, and we compared four optimizers. Every setting ran with three seeds.
>
> Runs with the same seed start from the same weights and see the batches in the same order. So we can compare them in pairs.
>
> We fixed the plan and the rules before the main runs. In total there are 111 runs. All of them finished, and none diverged.

**Likely questions:**
- *Why only 3 seeds?* Compute time. That is why a difference counts as "consistent" only when all 3 seeds agree, and why we report no p-values [methodology §10].
- *What does "diverged" mean?* A NaN or infinite loss or gradient. None of the 111 runs had this [results_analysis §1].
- *What is an "unstable" run?* Our pre-set rule: the probe loss jumps above 2 times its lowest earlier value, or ends above its start. 7 of the 111 runs were flagged [results_analysis §1].
- *How did you avoid tuning on the test set?* The model choice was committed to git (commit b6492d1) before the test set was first loaded, and a script checks this [results_analysis §8].
- *Where did the runs happen?* On one laptop GPU (Apple M2 Pro, MPS) with PyTorch and float32 [results_analysis §1].
- *What does "pre-registered" mean?* The protocol was written and committed before the main runs, so we could not choose the metrics after seeing the results [methodology, top].
- *What is the "equal tuning budget"?* For each optimizer: seed 42 on learning rates 10^−4, 10^−3 and 10^−2, one extra ×10 step if the best one is at the edge, then 3 seeds at the chosen rate [methodology §9].

**Numbers from:** `results/tables/macros.tex` (`runs-total`, `runs-diverged`) and `results/tables/table_coverage.md`.

---

## Slide 8: Effect of β2 on training (1:10) Taha Yagız Yılmaz
**Goal:** the key result. Point at the left panel.

**Say:**
> This is our main result. Each panel is one batch size. Each line is one beta two. Lower is better.
>
> Look at batch size 8, on the left. With beta two of 0.95 or less, the loss first goes down. But after epoch 2 to 5, it goes up again. With 0.99 and 0.999, it keeps going down. At the end, the loss is about 0.52 for beta two 0.8, and 0.15 for 0.99.
>
> At batch size 32, only 0.8 levels off. At batch size 128, the lines are almost the same, up to 0.99.
>
> Two more points. No run diverged. And 0.999 ends a little higher than 0.99, at every batch size. So a larger beta two is not always better.

**Likely questions:**
- *Is the rising loss overfitting?* No. Overfitting means the training loss falls while validation gets worse. Here the training loss itself goes up.
- *Is this the paper's failure?* Not quite. The paper's runs stayed at 10%. Ours end at about 84–86% final validation accuracy at β2 = 0.8–0.9 after 10 epochs, and training gets worse over time [results_analysis §9].
- *Why could a small β2 hurt with small batches?* A possible reason, not proven: with a short memory, the step sizes follow the noise of the last few small batches, so the weights keep moving in a larger region [results_analysis §2].
- *Why is 0.999 slightly worse?* We did not test this. Two possible reasons. First, there is no bias correction: the first update is about 31.6 times Adam(β1 = 0)'s, and the updates stay more than 1.1 times larger for about 1,750 updates. Second, a long memory reacts slowly when the gradient sizes change. Our study does not separate the two [results_analysis §2].
- *Did the gradient norm also grow?* Yes. At batch size 8 with β2 ≤ 0.95, the full-batch gradient norm grows. With β2 ≥ 0.99 it stays low. At the end it is 12.8 at β2 = 0.8 and 0.52 at 0.99; these are **geometric means** over seeds, as in `fig11`. (`macros.tex` gives **arithmetic means** ± SD instead: 13.0 ± 2.6 and 0.52 ± 0.04.) [results_analysis §2]
- *Is 10 epochs enough?* Enough to see the trend, but not to claim convergence. It is a finite-time observation.
- *Is "0.999 is worse" consistent?* Yes for the final training loss: higher in all 3 seeds at batch sizes 8, 32 and 128 [results_analysis §2].
- *What happened in the unstable run at batch size 32, β2 = 0.999?* Seed 42, epoch 8: the probe loss rose from 0.177 to 0.364 and validation accuracy fell to 85.2%. Then both recovered [results_analysis §1].

**Numbers from:** `results/tables/table_rmsprop_beta2_batch.md` (final training loss 0.516 ± 0.019 at β2 = 0.8 and 0.145 ± 0.007 at β2 = 0.99, batch size 8) and `results/figures/fig03_train_loss_vs_epoch.csv` (lowest mean loss at epochs 2, 3 and 4 for β2 = 0.8, 0.9 and 0.95).

---

## Slide 9: Batch size and learning rate (0:55) Mustafa Efe Arslan
**Goal:** the β2 effect depends on batch size; the learning rate matters more.

**Say:**
> Thank you. Now batch size and learning rate. The numbers show the best validation accuracy.
>
> On the left: smaller batches need a larger beta two. At batch size 8, the behaviour changes between 0.95 and 0.99. At batch size 32, it changes between 0.8 and 0.9. These are the intervals where the paper's accuracy jumps. But our accuracy changes slowly, so we did not see a sudden jump, a phase transition. At batch size 128, there is no clear effect up to 0.99.
>
> On the right: the learning rate matters more. It changes the accuracy by about 4 points, and beta two by only about 0.2 points. Ten to the minus three was best.
>
> Please read the numbers, not only the colours.

**Likely questions:**
- *Is it fair to compare batch sizes at equal epochs?* Partly not: batch size 128 makes fewer updates per epoch. With equal updates (40 epochs at batch size 128), it reaches 91.95 ± 0.08% against 91.56 ± 0.22% for batch size 32 at β2 = 0.9. The β2 ranking inside one batch size does not change [results_analysis §3; `table_matched_updates`].
- *Do the learning rate and β2 interact?* Only weakly. β2 = 0.99 beats 0.9 in all seeds at 10^−4 and 10^−3, but not at 10^−2. With 3 seeds this is only a hint [results_analysis §4].
- *Why is 10^−2 worse?* The steps are bigger and spikier: the loss spikes are larger, and one run was flagged unstable [`table_lr_sweep`].
- *Why no batch size 16?* It was not in our plan. We used 32 and 128 from the requirements, plus 8, the paper's smallest, as an extension.
- *Why do small differences look large in the heatmap?* The colour scale covers only the observed range. The numbers are what matter.

**Numbers from:** `results/tables/table_rmsprop_beta2_batch.md`, `table_lr_sweep.md`, `table_matched_updates.md`; the "4 points vs 0.2 points" summary is in `docs/results_analysis.md` §4.

---

## Slide 10: Optimizer comparison (0:50) Mustafa Efe Arslan
**Goal:** a fair comparison needs tuning. RMSprop ≈ Adam(β1 = 0).

**Say:**
> Now the optimizers. At the same learning rate, RMSprop and both Adam versions are almost equal, around 91.5 percent. SGD reaches only 76 percent.
>
> But that is not fair to SGD, because it needs a larger learning rate. With the same tuning budget, SGD reaches about 91 percent, with learning rate 0.1.
>
> At batch size 128, RMSprop and Adam with beta one equal to zero, the version in the paper's code, give almost the same accuracy. RMSprop's final training loss is a little higher, in every seed.
>
> So no optimizer is best in every case.

*(Handover:)* "Taha Yagız Yılmaz will now show the live demo."

**Likely questions:**
- *Could SGD do even better?* Maybe. Its best rate, 0.1, was at the edge of what we tried, and our rule allowed only one extra step. We also used no momentum [results_analysis §5].
- *Why is RMSprop's training loss higher than Adam's with β1 = 0?* Probably its larger early updates without bias correction. The gap grows with β2, which fits a longer warm-up at large β2: at 0.999, RMSprop's updates stay more than 1.1 times larger for about 1,750 updates, against at most 175 updates for β2 ≤ 0.99. This is not proven [results_analysis §6].
- *Does this agree with the paper?* Partly. The paper also found Adam ahead of SGD at epoch 10, but our gap after tuning is much smaller: 0.5–0.7 points [results_analysis §5].
- *What were the test accuracies?* Selected RMSprop configuration 91.26 ± 0.17%, Adam 90.68 ± 0.54%, tuned SGD 89.97 ± 0.60% [`table_test_results`].
- *Does the paper's choice of Adam(β1 = 0) explain your differences from the paper?* We cannot say. We compared the two only at batch size 128, where Adam(β1 = 0) changes our results very little. It is untested at batch size 8, where our main difference from the paper (no collapse) appears, so we cannot rule it out [results_analysis §6].

**Numbers from:** `results/tables/table_optimizers_fixed_lr.md`, `table_tuned_lr.md`, `table_rmsprop_vs_adam_b1zero.md`, `table_test_results.md`.

---

## Slide 11: Live demo (2:00) Taha Yagız Yılmaz talks and clicks; Mustafa Efe Arslan keeps the fallback terminal ready
**Goal:** show that the results are real and recorded. Follow the **2-minute version** in `presentation/demo_script.md`.

**Say (start):**
> Now a short live demo. The dashboard only loads saved results and the saved final model. Nothing is trained now, and it works without internet.

**Say (end):**
> That was the demo. Now our conclusions.

**If the demo fails:** say "The live demo is not working, so we show the same saved results in the terminal." Mustafa Efe Arslan then runs the fallback from `demo_script.md`. If nothing works, say "The demo shows the same saved results as our slides," and go on to slide 12.

The **random image** button in section E works (fixed on 2026-11-28 and covered by a test). Check it once in rehearsal.

**Likely questions:**
- *Is anything trained during the demo?* No. The app reads the saved run records and the saved model.
- *Does the explorer show settings you did not run?* No. You can only choose settings we actually ran. Nothing is interpolated.
- *Which model makes the predictions?* Seed 42 of the selected setting: RMSprop, β2 = 0.99, batch size 32, learning rate 10^−3. Its test accuracy is 91.26% [`models/final_model.json`].
- *Why is the test accuracy lower than the validation accuracy?* We chose the setting and the epoch on validation data, so validation is a bit optimistic. The drop is about 0.6 points [results_analysis §8].

---

## Slide 12: Conclusions and limitations (1:00) Taha Yagız Yılmaz, then Mustafa Efe Arslan
**Goal:** the main findings, said modestly, and honest limits.

**Say:**
> **Taha Yagız Yılmaz:** To conclude. Beta two matters more when batches are small. At batch size 8, only beta two of 0.99 or more kept the training loss falling. The change happens where the paper's accuracy jumps, but our accuracy changes slowly: no phase transition, and no collapse within 10 epochs. And 0.999 was a little worse than 0.99. Our selected model reached about 91.3 percent test accuracy.
>
> **Mustafa Efe Arslan:** Our study has limits: one dataset, one small network, three seeds and ten epochs. We used a constant learning rate, but the theory assumes a decaying one. And finite training curves cannot prove convergence. Next: more seeds, a finer beta two grid, and harder datasets. Thank you. We are happy to take your questions.

**Likely questions:**
- *Did you prove convergence?* No. A finite experiment cannot prove it. Our full-batch gradient norms did not get close to zero: the smallest geometric means over seeds were about 0.4–0.5 [results_analysis §10].
- *Why did you not see the paper's collapse?* We did not test this. Possible reasons: an easier dataset, a small CNN without BatchNorm instead of ResNet-18, and 10 instead of 100 epochs. At batch size 128, the optimizer version (Adam with β1 = 0) and the learning-rate schedule changed our accuracy very little. None of these factors was tested at batch size 8, where the difference is largest, so we cannot say which matters. Our small-β2 runs were still getting worse at epoch 10, so with 100 epochs they might collapse too [results_analysis §9].
- *What is your practical advice?* For our setting: avoid a small β2 with small batches. β2 = 0.99 worked well at every batch size we tried.
- *How sure are you?* We only claim differences where all 3 seeds agree. There are no significance tests, one dataset and one model [results_analysis §11].
- *Why was batch size 32 selected?* The pre-set rule picks the highest mean best validation accuracy: 91.86 ± 0.34% for β2 = 0.99 at batch size 32. It was practically tied with β2 = 0.95 (91.85 ± 0.25%) [results_analysis §8].
- *What would you do next?* More seeds, a finer β2 grid between 0.95 and 0.99 at batch size 8, the paper's special initialization, and CIFAR-10 with a small ResNet [results_analysis §12].

**Numbers from:** `results/tables/macros.tex` (`test-0-acc` = 91.26 ± 0.17) and `docs/results_analysis.md` §§8–12.

---

## If you are short of time
- **Slide 6:** say one sentence: "A small CNN with 105,866 parameters, the same for every run."
- **Slide 3:** skip the "order matters" part.
- **Slide 11:** use only sections C and E of the demo (about 1 minute).

## Handover lines
- After slide 4, Mustafa Efe Arslan: "Taha Yagız Yılmaz will now explain our setup."
- After slide 8, Taha Yagız Yılmaz: "Mustafa Efe Arslan will show the other results."
- After slide 10, Mustafa Efe Arslan: "Taha Yagız Yılmaz will now show the live demo."
- On slide 12, Taha Yagız Yılmaz starts and Mustafa Efe Arslan finishes.
