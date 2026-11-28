"""Command-line fallback for the demo, in case Streamlit does not work during the presentation.

  python -m src.demo_cli                   show the key result tables and one prediction (test image 0)
  python -m src.demo_cli --index 123       predict a given test image
  python -m src.demo_cli --random --save results/figures/demo_prediction.png

Works offline: it uses the saved final model (models/final_model.pt), the local dataset files
and the generated tables. Nothing is trained.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from src.data import CLASS_NAMES, load_raw, normalize
from src.model import FashionCNN
from src.utils import PROJECT_ROOT, RESULTS_DIR

MODEL_PATH = PROJECT_ROOT / "models" / "final_model.pt"


def load_final_model():
    if not MODEL_PATH.exists():
        raise SystemExit("models/final_model.pt is missing: run `python -m src.evaluate` after model selection.")
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = FashionCNN()
    model.load_state_dict(state["model"])
    return model.eval(), state["meta"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=int, default=0, help="test image index (0-9999)")
    parser.add_argument("--random", action="store_true", help="pick a random test image")
    parser.add_argument("--save", help="also save the image with its prediction as PNG")
    parser.add_argument("--no-tables", action="store_true")
    args = parser.parse_args(argv)

    if not args.no_tables:
        for name in ("table_rmsprop_beta2_batch", "table_optimizers_fixed_lr", "table_test_results"):
            path = RESULTS_DIR / "tables" / f"{name}.md"
            if path.exists():
                print(path.read_text())

    model, meta = load_final_model()
    images, labels = load_raw(train=False, download=False)
    index = int(np.random.default_rng().integers(len(images))) if args.random else args.index
    x = normalize(images[index:index + 1], meta["normalization"]["mean"], meta["normalization"]["std"])
    with torch.no_grad():
        probs = model(x).softmax(dim=1)[0].numpy()
    pred, true = int(probs.argmax()), int(labels[index])
    print(f"Final model: {meta['run_id']}  (validation {100 * meta['val_acc']:.2f}%, test {100 * meta['test_acc']:.2f}%)")
    print(f"Test image {index}: true = {CLASS_NAMES[true]}, predicted = {CLASS_NAMES[pred]} "
          f"({100 * probs[pred]:.1f}%) -> {'correct' if pred == true else 'incorrect'}")
    for c in np.argsort(-probs):
        print(f"  {CLASS_NAMES[c]:<12} {100 * probs[c]:5.1f}%  {'#' * int(round(40 * probs[c]))}")
    if args.save:
        from src.plotting import INK, plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw={"width_ratios": [1, 1.6]})
        ax1.imshow(images[index], cmap="gray", vmin=0, vmax=255)
        ax1.axis("off")
        ax1.set_title(f"test image {index}\ntrue: {CLASS_NAMES[true]}", fontsize=9, color=INK)
        ax2.barh(range(10), probs, color="#2a78d6", height=0.6)
        ax2.set_yticks(range(10), CLASS_NAMES)
        ax2.invert_yaxis()
        ax2.set_xlim(0, 1)
        ax2.set_xlabel("predicted probability")
        ax2.grid(axis="y", visible=False)
        fig.tight_layout()
        fig.savefig(args.save)
        print(f"saved {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
