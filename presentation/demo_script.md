# Live demo script

This is a step-by-step guide for the live demo on slide 11. Run every command from the project root.

- **What the demo is.** A Streamlit dashboard (`demo/app.py`). It loads only saved results (`experiments/runs/`, `results/`) and the saved final model (`models/final_model.pt`). Nothing is trained during the demo, and it works without internet.
- **Roles (only a suggestion).** [Student B] talks and clicks. [Student A] watches the time and keeps a second terminal ready for the fallback. This does not say who did which part of the work.
- **Two versions.**
  - The **short version** (2 minutes, Section 3) is the one for slide 11.
  - The **full tour** (about 6 minutes, Section 4) is for rehearsal and for questions.

All expected outputs below were checked on 2026-11-28 on this laptop.

---

## 1. Checklist before the presentation
Do this on the presentation laptop, on the day of the talk.

1. Open Terminal and go to the project:
   ```bash
   cd ~/Desktop/"ML Final Project"
   ```
   Optional but recommended: run `source scripts/env.sh` once in every new terminal. It keeps tool caches, such as matplotlib's, inside the project folder (DECISIONS.md D-019).
2. Run the demo tests:
   ```bash
   .venv/bin/python -m pytest -q tests/test_demo.py
   ```
   Expected: `6 passed`, one test per section A–F (about 1 second). These tests only open each section. They do not click anything, so also do step 4.
3. Check the command-line fallback:
   ```bash
   .venv/bin/python -m src.demo_cli --index 0
   ```
   Expected at the end:
   ```
   Final model: rmsprop_b2-0.99_bs32_lr0.001_const_e10_s42-37f24cb9  (validation 92.17%, test 91.26%)
   Test image 0: true = Ankle boot, predicted = Ankle boot (100.0%) -> correct
   ```
4. Open the app once (Section 2) and click through A–F as in Section 4. In section E, click **random image** once to check that a new test image appears.
5. **Work offline.** Turn off Wi-Fi and repeat steps 3 and 4. Everything the demo needs is on the laptop:
   - the dataset in `data/FashionMNIST/`;
   - the model in `models/final_model.pt`;
   - the run records in `experiments/runs/`;
   - the tables and figures in `results/`.

   Only the two web links on page A need the internet. You do not need to click them.
6. Prepare the windows:
   - a browser tab at http://localhost:8501, open on section A, zoomed to 125–150% (Cmd and +);
   - a second terminal at the project root, for the fallback;
   - `presentation/slides.pdf` in full-screen mode;
   - a Finder window on `results/figures/`.
7. Turn on Do Not Disturb, close other apps and tabs, and connect the charger.
8. Optional: prepare the notebook fallback (Section 6, fallback B, option 2).

---

## 2. Start the app
```bash
cd ~/Desktop/"ML Final Project"
.venv/bin/streamlit run demo/app.py
```
Then open **http://localhost:8501** in the browser.

- **The browser does not open by itself**, because `.streamlit/config.toml` sets `headless = true`. Type the address.
- Start the app **from the project root**, so that Streamlit finds `.streamlit/config.toml`.
- Wait until the terminal prints the address, for example `Local URL: http://localhost:8501`. The first page can take a few seconds.
- If the terminal shows another port, for example 8502, an older app is still running. Use the address the terminal shows, or stop the old app.
- Move between the sections with the **Section** buttons in the left sidebar. The sidebar also says "Precomputed results only; nothing is trained during the demo."
- To stop the app, press **Ctrl+C** in the terminal.

**Tip:** start the app before the talk and leave the tab open on section A. On slide 11 you then only switch windows (Cmd+Tab).

---

## 3. Short version (2 minutes, slide 11)

**0:00–0:10. Switch to the browser.**
> Now a short live demo. The dashboard only loads saved results and the saved final model. Nothing is trained now, and it works without internet.

**0:10–0:35. Section B: the β2 slider.**
- Click **B. RMSprop and β2**. Drag the **β2** slider to about 0.8, then to about 0.999.
- The plot titles show "memory ≈ 5 updates", then "memory ≈ 1,000 updates".
> This page is a mathematical illustration, not data. With beta two 0.8, RMSprop remembers about 5 updates. With 0.999, it remembers about 1,000.

**0:35–1:15. Section C: the key result, from the recorded runs.**
- Click **C. Experiment explorer**.
- Set **optimizer** to **rmsprop**. The other boxes change to β2 0.8, batch size 8, learning rate 0.001, "constant, 10".
- Set **curve** to **train_loss**. All three lines go up after epoch 2.
- Set **β2** to **0.99**. All three lines keep going down.
> These are our recorded runs, one line per seed. With beta two 0.8 at batch size 8, the training loss goes up after epoch 2. With 0.99, it keeps going down. The best validation accuracy is 88.38 percent with 0.8, and 91.35 percent with 0.99.

**1:15–1:50. Section E: predictions of the final model.**
- Click **E. Prediction demo**. Test image 0 is shown: Ankle boot, predicted Ankle boot (100.0%).
- Type **49** in the index box and press Enter: Pullover, predicted Shirt (72.6%), incorrect.
> This is our final model on test images. Image 0 is an ankle boot, and the prediction is correct. Image 49 is a pullover, but the model says shirt. These classes look alike.

**1:50–2:00. Back to the slides.**
> That was the demo. Now our conclusions.

In the short version, typing one index is enough; the **random image** button is optional.

---

## 4. Full tour (about 6 minutes)

### A. Project overview
- **Click:** A. Project overview. It is the first page.
- **You see:**
  - the paper (authors, ICLR 2021, links);
  - the objective;
  - the dataset text with sample images;
  - the model text with "105,866 parameters";
  - the class-distribution figure;
  - the "Experiment stages" table.
- **Say:** "This page summarizes the project: the paper, the dataset and our small CNN. The table shows every experiment stage. All planned runs finished, and none diverged."
- **If asked:** the stage rows add up to more than 111 runs, because identical settings are shared between stages and trained only once (DECISIONS.md D-010).

### B. RMSprop and β2 (mathematical illustration)
- **Click:** B. RMSprop and β2.
- **Point at** the formula, then at the yellow box: "Mathematical illustration: the plots below are computed from the formulas, not from experiments."
- **Do:** drag the **β2** slider, which starts at 0.99, to about 0.8, then to about 0.999, then back to 0.99. For exact values, click the slider handle and use the arrow keys (one press = 0.0005).
- **You see** these plot titles:

  | β2 | Left plot: memory | Right plot: RMSprop's first step vs Adam(β1 = 0)'s |
  |---|---|---|
  | 0.8 | ≈ 5 updates | ≈ 2.2× larger |
  | 0.99 | ≈ 100 updates | ≈ 10.0× larger |
  | 0.999 | ≈ 1,000 updates | ≈ 31.6× larger |

- **Say:** "This is not data. It only shows the formula. Beta two sets how long RMSprop remembers old gradients. The right plot compares RMSprop's step with Adam's step when beta one is zero. RMSprop has no bias correction, so its first step is larger, about 31.6 times at 0.999. Then the ratio falls back toward 1."

### C. Experiment explorer (recorded runs only)
- **Click:** C. Experiment explorer.
- **Do:**
  1. **optimizer:** choose **rmsprop**. The default is adam.
  2. The other boxes now show β2 = 0.8, batch size = 8, learning rate = 0.001, and "constant, 10". Keep them.
  3. **curve:** choose **train_loss**.
- **You see:**
  - three lines, one per seed (42, 123, 2026), with their lowest point at epoch 2 and then going up;
  - a table with one row per seed;
  - the line "Best validation accuracy: 88.38% ± 0.35 (mean ± SD over 3 seeds)".
- **Do:** change **β2** to **0.99**. The batch size stays 8.
- **You see:** all three lines keep going down until epoch 10, and "Best validation accuracy: 91.35% ± 0.03".
- **Optional:** choose the curve **probe_grad_norm**. At β2 = 0.8 the full-batch gradient norm grows; at 0.99 it stays low. Each line is one seed (no averaging).
- **Say:** "You can only choose settings that we really ran. Nothing is interpolated. At batch size 8, beta two 0.8 makes the training loss go up, and 0.99 keeps it going down."
- **Other settings, if asked:**
  - optimizer **sgd**: batch size 128 only, learning rates 0.0001, 0.001, 0.01 and 0.1 (no β2 box);
  - rmsprop, β2 0.99, batch size 128, learning rate 0.001, schedule "constant, 40": the 40-epoch runs.

### D. Results comparison
- **Click:** D. Results comparison.
- **Show the tabs:**
  - "β2 × batch size": table and heatmap;
  - "optimizers": table and figure (batch size 128);
  - "learning rate": table and heatmap (batch size 128);
  - "RMSprop vs Adam β1=0": table and the early-training figure (batch size 128 only);
  - "equal updates": table and figure.
- **At the bottom**, "Stability outcomes (pre-registered categories)" shows: did not reach 85%: 9, normal: 95, unstable: 7 (`results/summaries/all_runs.csv`).
- **If asked about "did not reach 85%":** these are 4 SGD runs at learning rates 0.0001 and 0.001, and the 5 runs with the per-update 1/√t schedule (`results/summaries/all_runs.csv`).
- **Say:** "All numbers here come from the generated tables. The RMSprop and Adam comparison was run at batch size 128 only."

### E. Prediction demo (final model)
- **Click:** E. Prediction demo.
- **You see** the model line: "Model rmsprop_b2-0.99_bs32_lr0.001_const_e10_s42-37f24cb9 (rmsprop b2=0.99 bs=32 lr=0.001 constant e=10), best epoch 7: validation accuracy 92.17%, test accuracy 91.26%."
- **Do:** type an index in the box "test image index (0–9,999)" and press Enter, or use the − and + buttons.

  | Index | True class | Predicted | What to say |
  |---|---|---|---|
  | 0 | Ankle boot | Ankle boot (100.0%), correct | This is the default image. |
  | 4 | Shirt | Shirt (58.4%), correct | The model is unsure: T-shirt/top is second (34.9%). |
  | 49 | Pullover | Shirt (72.6%), incorrect | A typical mistake between similar classes. |

- **Scroll down** to the confusion matrix. "Shirt is the hardest class."
- **Click random image** to show a new test image, if there is time.
- **Say:** "This is the final model, chosen on validation data only. It is right on about 91 percent of the test images. Most mistakes are between shirts, T-shirts, pullovers and coats."
- **Source:** `results/summaries/demo_test_predictions.csv`. The same predictions appear in the app and in the command-line demo.

### F. Conclusions
- **Click:** F. Conclusions. The page shows `docs/results_analysis.md`.
- **Show** "0. Summary" at the top. Then scroll to "9. Comparison with the original paper" and "11. Limitations".
- **Say:** "This page shows our full results analysis. It has the same conclusions as the slides."

---

## 5. Fixed issue: the "random image" button
- **What happened.** Before 2026-11-28, clicking **random image** in section E showed an error, because the app changed the index box's value after the box was already drawn.
- **Fix.** The button now uses a callback that runs before the page is drawn again. The test `tests/test_demo.py::test_prediction_section_widgets_work` clicks the button and checks that it works.
- **Rehearsal check (checklist step 4):** the button should show a new test image without any error. If it ever fails, type an index instead, or use the command-line fallback with `--random` (Section 6, fallback A).

---

## 6. If Streamlit fails: fallbacks
Try these in order. Say: "The live demo is not working, so we show the same saved results another way."

### Fallback A: the command line (fastest)
In the second terminal, at the project root:
```bash
.venv/bin/python -m src.demo_cli --index 0
```
It prints three result tables (β2 × batch size; optimizers at the same learning rate; test results). Then it prints the final model's prediction for test image 0, with a text bar chart:
```
Final model: rmsprop_b2-0.99_bs32_lr0.001_const_e10_s42-37f24cb9  (validation 92.17%, test 91.26%)
Test image 0: true = Ankle boot, predicted = Ankle boot (100.0%) -> correct
  Ankle boot   100.0%  ########################################
  ...
```
For a random test image, saved as a picture:
```bash
.venv/bin/python -m src.demo_cli --random --save results/figures/demo_prediction.png
open results/figures/demo_prediction.png
```
- `--random` picks a new image each time. The terminal shows its index.
- `--save` writes the image with its probability bars to `results/figures/demo_prediction.png`. This file is a demo output, not a project result. You may delete it after the talk.
- `open` is the macOS command that shows the picture.
- `--index 49 --no-tables` shows a mistake (Pullover predicted as Shirt, 72.6%) without printing the tables.
- The first `--save` may print "Matplotlib is building the font cache" and take a few seconds. Run it once during the checklist.

### Fallback B: the analysis notebook
`notebooks/project_analysis.ipynb` only reads saved records. It shows the main tables and figures, recomputes one table cell from the raw run files, and predicts 12 test images with the final model.
- **Option 1, live.** Open the notebook in Cursor (installed on this laptop) or VS Code. Choose the kernel `.venv` (Python 3.13) and click **Run All**. It takes a few seconds.
- **Option 2, prepared before the talk** (no live kernel needed):
  ```bash
  .venv/bin/jupyter execute --output=project_analysis_executed notebooks/project_analysis.ipynb
  ```
  This saves `notebooks/project_analysis_executed.ipynb` with all outputs. During the talk, open that file in Cursor and scroll.
- Jupyter Notebook and JupyterLab are **not** installed in `.venv`, so `jupyter notebook` does not work.

### Fallback C: static figures
The figures in `results/figures/` are real outputs (PNG and PDF). Open them in Finder, or for example:
```bash
open results/figures/fig03_train_loss_vs_epoch.png
```

| Figure | What it shows |
|---|---|
| `fig03_train_loss_vs_epoch` | Training loss per epoch for each β2 and batch size (the key result) |
| `fig08_heatmap_batch_beta2` | Best validation accuracy, batch size × β2 |
| `fig09_heatmap_lr_beta2` | Best validation accuracy, learning rate × β2 (batch size 128) |
| `fig10_optimizer_comparison` | Optimizers at the same and at tuned learning rates (batch size 128) |
| `fig13_confusion_matrix` | The final model on the test set |
| `fig14_example_predictions` | Correct and incorrect test predictions of the final model |
| `fig18_ema_illustration` | **Mathematical illustration** of β2: formulas, not data |

### Fallback D: no demo
Go on with the slides. Say: "The demo shows the same saved results as our slides." Slide 8 has the key result.

---

## 7. After the presentation
- Stop the app with Ctrl+C.
- If you used `--save` or fallback B, option 2, you may delete the extra files: `results/figures/demo_prediction.png` and `notebooks/project_analysis_executed.ipynb`.
