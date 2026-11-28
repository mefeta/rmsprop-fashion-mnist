# Optional: reproduce the experiments on Google Colab

The results in the report were produced **locally** on the Mac's Apple GPU (MPS). The students chose this after the benchmark showed that every stage takes under an hour there (DECISIONS.md D-021, D-022).

Use Colab only if you want to rerun the experiments on different hardware. Colab results agree with the local results within a small numerical tolerance, not bit for bit. So keep them separate: never put Colab runs and local runs into the same comparison.

## Steps
1. **Build the code bundle on the Mac** (in the project folder):
   ```bash
   bash scripts/make_colab_bundle.sh      # creates dist/rmsprop_colab_bundle.zip
   ```
2. **Upload it to Google Drive.** Open Google Drive and create the folder `RMSprop-Final-Project` in *My Drive*. Upload `dist/rmsprop_colab_bundle.zip` into it.
3. **Open the notebook** at https://colab.research.google.com, then *File → Upload notebook* and choose `notebooks/colab_train.ipynb`.
4. **Choose a GPU:** *Runtime → Change runtime type → GPU → Save*.
5. **Run it:** *Runtime → Run all*, and allow Google Drive access when Colab asks. Keep the browser tab open.
   - The notebook writes everything to `My Drive/RMSprop-Final-Project/outputs/`, so a disconnect loses nothing.
   - If Colab disconnects or you reach a usage limit, open the notebook again later and *Run all* again. Finished runs are skipped, and unfinished runs continue from their last epoch.
6. **Download the results.** The last cell creates `rmsprop_results_<time>.zip` in the same Drive folder. Download it.
7. **Look at the results separately.** For example, unzip the file to a folder outside `experiments/`, then run:
   ```bash
   .venv/bin/python -m src.experiment_runner --status --output-root <unzipped folder>/outputs
   ```

## Rules
- Run only one Colab notebook at a time per output folder. Two notebooks writing the same records can corrupt them.
- Do not edit `configs/` or `splits/` on Colab. Different settings would produce different run identities.
- Colab's preinstalled PyTorch version is used, and every run records it in its `env.json`.
