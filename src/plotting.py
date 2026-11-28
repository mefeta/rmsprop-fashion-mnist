"""Figure style and figure functions.

Every figure is saved as PNG and PDF, together with a sidecar CSV holding exactly the
plotted numbers, so each figure can be traced back to the raw records.

Colors follow a validated palette, checked with the dataviz validator against a white surface:
- optimizers are categorical, in a fixed order;
- beta2 values are ordered, so they use one blue ramp from light to dark;
- heatmaps use the sequential blue ramp.
Lines are thin, gridlines are solid hairlines, and figures with two or more series always get a legend.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils import RESULTS_DIR  # noqa: E402

FIGURES_DIR = RESULTS_DIR / "figures"

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Categorical slots (fixed order, never cycled).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OPTIMIZER_COLORS = {"rmsprop": SERIES[0], "adam_b1zero": SERIES[1], "adam": SERIES[2], "sgd": SERIES[3],
                    "rmsprop_best": SERIES[4]}
OPTIMIZER_LABELS = {"rmsprop": "RMSprop (torch)", "adam_b1zero": "Adam, β1 = 0 (paper-code style)",
                    "adam": "Adam (0.9, 0.999)", "sgd": "SGD (no momentum)"}
# Ordinal ramp for the ordered beta2 values (validated with --ordinal against white).
BETA2_COLORS = {0.8: "#86b6ef", 0.9: "#5598e7", 0.95: "#2a78d6", 0.99: "#1c5cab", 0.999: "#0d366b"}
# Sequential ramp for heatmaps (light = low, dark = high).
SEQUENTIAL_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
                   "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]

STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK, "axes.titlesize": 10, "axes.titleweight": "regular", "axes.labelsize": 9,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "lines.markersize": 5, "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK_SECONDARY,
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9, "text.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 200, "savefig.bbox": "tight",
}
plt.rcParams.update(STYLE)


def save_figure(fig, name: str, table: pd.DataFrame, out_dir: Path = FIGURES_DIR, note: str | None = None) -> Path:
    """Save <name>.png, <name>.pdf and <name>.csv (the plotted numbers) and close the figure."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if note:
        fig.text(0.0, -0.02, note, fontsize=7, color=MUTED, ha="left", va="top", transform=fig.transFigure)
    fig.savefig(out_dir / f"{name}.png")
    fig.savefig(out_dir / f"{name}.pdf")
    table.to_csv(out_dir / f"{name}.csv", index=False)
    plt.close(fig)
    return out_dir / f"{name}.png"


def watermark(fig, text: str = "PILOT — not a result") -> None:
    """Large diagonal label on figures made from pilot or smoke-test data."""
    fig.text(0.5, 0.5, text, fontsize=28, color="#e34948", alpha=0.25, ha="center", va="center",
             rotation=25, transform=fig.transFigure, zorder=10)


# ----------------------------------------------------------------------------- dataset figures
def figure_dataset_samples(images: np.ndarray, labels: np.ndarray, indices: np.ndarray, class_names,
                           per_class: int = 8, seed: int = 0, out_dir: Path = FIGURES_DIR) -> Path:
    """Random training-split examples of every class (raw pixels; brighter = higher intensity)."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(class_names), per_class, figsize=(6.0, 7.2),
                             gridspec_kw={"wspace": 0.06, "hspace": 0.06})
    shown = []
    for c, name in enumerate(class_names):
        pool = indices[labels[indices] == c]
        for j, i in enumerate(rng.choice(pool, size=per_class, replace=False)):
            ax = axes[c, j]
            ax.imshow(images[i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            shown.append({"class_id": c, "class_name": name, "train_index": int(i)})
        axes[c, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8, color=INK_SECONDARY, labelpad=6)
    fig.suptitle(f"Fashion-MNIST: {per_class} random training images per class (28 × 28 grayscale)",
                 fontsize=10, color=INK, y=0.92)
    return save_figure(fig, "fig01_dataset_samples", pd.DataFrame(shown), out_dir)


def figure_class_distribution(counts: dict[str, list[int]], class_names, out_dir: Path = FIGURES_DIR) -> Path:
    """Images per class in each split (small multiples, one series each)."""
    fig, axes = plt.subplots(1, len(counts), figsize=(6.5, 3.0), sharey=True, gridspec_kw={"wspace": 0.3})
    positions = np.arange(len(class_names))
    for ax, (split, values) in zip(axes, counts.items()):
        ax.barh(positions, values, height=0.6, color=SERIES[0])
        ax.set_title(f"{split}\n{sum(values):,} images", fontsize=9, color=INK)
        ax.set_xlim(0, max(values) * 1.15)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}K" if v >= 1000 else f"{v:g}"))
        ax.set_xlabel("images per class")
    axes[0].set_yticks(positions, class_names)
    axes[0].invert_yaxis()
    per_class = ", ".join(f"{values[0]:,} per class ({split.split()[0].lower()})" for split, values in counts.items()
                          if len(set(values)) == 1)
    fig.suptitle(f"Class balance: {per_class}", fontsize=10, color=INK, y=1.07)
    table = pd.DataFrame({"class_name": list(class_names), **{split: values for split, values in counts.items()}})
    return save_figure(fig, "fig02_class_distribution", table, out_dir)


def make_dataset_figures(out_dir: Path = FIGURES_DIR) -> list[Path]:
    from src.data import CLASS_NAMES, load_raw, load_split

    images, labels = load_raw(train=True)
    _, test_labels = load_raw(train=False)
    split = load_split()
    labels_np, test_np = labels.numpy(), test_labels.numpy()
    counts = {
        "Training split": np.bincount(labels_np[split["train"]], minlength=10).tolist(),
        "Validation split": np.bincount(labels_np[split["val"]], minlength=10).tolist(),
        "Test set (official)": np.bincount(test_np, minlength=10).tolist(),
    }
    return [figure_dataset_samples(images.numpy(), labels_np, split["train"], CLASS_NAMES, out_dir=out_dir),
            figure_class_distribution(counts, CLASS_NAMES, out_dir=out_dir)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Make figures.")
    parser.add_argument("what", choices=["dataset"])
    args = parser.parse_args()
    if args.what == "dataset":
        for path in make_dataset_figures():
            print(path)


if __name__ == "__main__":
    main()
