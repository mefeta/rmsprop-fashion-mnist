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
import math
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


# ============================================================================= result figures
# Everything below reads only experiment records (via src.analysis) and never invents a value:
# configurations without completed runs are left out or marked "not run".
BETA2_TICKS = (0.8, 0.9, 0.95, 0.99, 0.999)
SCHEDULE_COLORS = {"constant": SERIES[0], "upstream_epoch_invsqrt": SERIES[1], "iter_invsqrt": SERIES[2]}
SCHEDULE_LABELS = {"constant": "constant", "upstream_epoch_invsqrt": "per-epoch 1/√e (original code)",
                   "iter_invsqrt": "per-update 1/√t"}
SEED_COLORS = {42: SERIES[0], 123: SERIES[1], 2026: SERIES[2]}
# Ordinal neutral ramp for batch sizes (light = small batch), checked with the validator's --ordinal mode.
BATCH_COLORS = {8: "#a3a29c", 32: "#6e6d68", 128: "#0b0b0b"}


def _completed(df):
    return df[df["status"] == "completed"]


def _curve(df_runs, column: str, kind: str = "epoch", min_epoch: float = 1, geometric: bool = False) -> pd.DataFrame | None:
    """Mean, SD and number of completed runs per evaluation point.

    With geometric=True (for positive, skewed quantities on a log axis) the statistics are computed
    on log10 of the values; the returned "low"/"high" columns are 10^(mean ± SD) of the logs."""
    from src.analysis import load_metrics
    frames = []
    for run_id in _completed(df_runs)["run_id"]:
        m = load_metrics(run_id)
        m = m[(m["kind"] == kind) & (m["epoch"] >= min_epoch)]
        frames.append(m[["epoch", "step", column]])
    if not frames:
        return None
    data = pd.concat(frames)
    if geometric:
        data = data[data[column] > 0].assign(**{column: np.log10(data[column])})
    grouped = data.groupby("epoch")
    out = pd.DataFrame({"epoch": grouped["epoch"].first().values, "step": grouped["step"].first().values,
                        "mean": grouped[column].mean().values, "sd": grouped[column].std(ddof=1).values,
                        "n": grouped[column].count().values})
    if geometric:
        sd_log = out["sd"].fillna(0.0)
        out["low"], out["high"] = 10 ** (out["mean"] - sd_log), 10 ** (out["mean"] + sd_log)
        out["mean"] = 10 ** out["mean"]
        out = out.rename(columns={"sd": "sd_log10"})
    return out


def _band(ax, x, mean, sdev, color, label, **kwargs):
    ax.plot(x, mean, color=color, label=label, **kwargs)
    if sdev is not None and np.isfinite(np.asarray(sdev, dtype=float)).any():
        ax.fill_between(x, np.asarray(mean) - np.asarray(sdev), np.asarray(mean) + np.asarray(sdev),
                        color=color, alpha=0.12, linewidth=0)


def _beta2_axis(ax):
    """x = 1 - beta2 on a log scale, increasing beta2 to the right, labelled with beta2."""
    ax.set_xscale("log")
    ax.set_xlim(0.3, 0.0007)
    ax.set_xticks([1 - b for b in BETA2_TICKS], [f"{b:g}" for b in BETA2_TICKS])
    ax.minorticks_off()
    ax.set_xlabel("β2  (spaced by 1 − β2 on a log scale)")


def _batch_sizes(df):
    from src.analysis import rmsprop_bs_grid
    return sorted(int(b) for b in _completed(rmsprop_bs_grid(df))["batch_size"].unique())


def figure_beta2_curves(df, column: str, name: str, ylabel: str, title: str, min_epoch: float = 1,
                        logy: bool = False, scale: float = 1.0):
    """One panel per batch size, one line per beta2 (mean ± SD over seeds), RMSprop lr 1e-3."""
    from src.analysis import rmsprop_bs_grid
    grid = rmsprop_bs_grid(df)
    sizes = _batch_sizes(df)
    if not sizes:
        return None
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.3 * len(sizes), 3.0), sharey=True, squeeze=False)
    rows = []
    for ax, bs in zip(axes[0], sizes):
        for beta2 in BETA2_TICKS:
            c = _curve(grid[(grid["batch_size"] == bs) & (grid["beta2"] == beta2)], column, min_epoch=min_epoch,
                       geometric=logy)
            if c is None:
                continue
            if logy:
                ax.plot(c["epoch"], c["mean"], color=BETA2_COLORS[beta2], label=f"β2 = {beta2:g}")
                ax.fill_between(c["epoch"], c["low"], c["high"], color=BETA2_COLORS[beta2], alpha=0.12, linewidth=0)
            else:
                _band(ax, c["epoch"], scale * c["mean"], scale * c["sd"], BETA2_COLORS[beta2], f"β2 = {beta2:g}")
            rows += [{"batch_size": bs, "beta2": beta2, **r} for r in c.to_dict("records")]
        ax.set_title(f"batch size {bs}\n{math.ceil(50_000 / bs):,} updates per epoch")
        ax.set_xlabel("epoch")
        if logy:
            ax.set_yscale("log")
    axes[0][0].set_ylabel(ylabel)
    axes[0][-1].legend(loc="best")
    fig.suptitle(title, y=1.1)
    stats = ("geometric mean over seeds, bands = ×/÷ 1 geometric SD" if logy
             else "mean over seeds, bands = ± 1 SD")
    return save_figure(fig, name, pd.DataFrame(rows), note=f"RMSprop (torch), lr 1e-3, constant; lines = {stats}.")


def figure_final_acc_vs_beta2(df):
    """Final validation accuracy vs beta2: mean ± SD and each seed, one panel per batch size."""
    from src.analysis import rmsprop_bs_grid
    grid = _completed(rmsprop_bs_grid(df))
    sizes = _batch_sizes(df)
    if not sizes:
        return None
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.3 * len(sizes), 3.0), sharey=True, squeeze=False)
    rows = []
    for ax, bs in zip(axes[0], sizes):
        part = grid[grid["batch_size"] == bs]
        stats = part.groupby("beta2")["final_val_acc"].agg(["mean", "std", "count"]).reset_index()
        x = 1 - stats["beta2"]
        ax.errorbar(x, 100 * stats["mean"], yerr=100 * stats["std"].fillna(0), color=SERIES[0], marker="o",
                    markersize=5, capsize=3, linewidth=1.5)
        ax.scatter(1 - part["beta2"], 100 * part["final_val_acc"], s=10, color=MUTED, zorder=3, label="each seed")
        _beta2_axis(ax)
        ax.set_title(f"batch size {bs}")
        rows += [{"batch_size": bs, "beta2": r.beta2, "mean": r.mean, "sd": r.std, "n": r.count}
                 for r in stats.itertuples()]
    axes[0][0].set_ylabel("final validation accuracy (%)")
    axes[0][-1].legend(loc="lower left")
    fig.suptitle("Final (epoch-10) validation accuracy vs β2", y=1.03)
    return save_figure(fig, "fig06_final_val_acc_vs_beta2", pd.DataFrame(rows),
                       note="RMSprop (torch), lr 1e-3. Error bars = ± 1 SD over seeds; gray dots = individual seeds.")


def figure_seed_spread(df):
    """Best validation accuracy of every seed, with the mean ± SD, for each beta2 and batch size."""
    from src.analysis import rmsprop_bs_grid
    grid = _completed(rmsprop_bs_grid(df))
    sizes = _batch_sizes(df)
    if not sizes:
        return None
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.3 * len(sizes), 3.0), sharey=True, squeeze=False)
    rows = []
    for ax, bs in zip(axes[0], sizes):
        part = grid[grid["batch_size"] == bs]
        positions = {b: i for i, b in enumerate(BETA2_TICKS)}
        for beta2, group in part.groupby("beta2"):
            values = 100 * group["best_val_acc"]
            mean, sdev = values.mean(), values.std(ddof=1)
            x = positions[beta2]
            ax.plot([x - 0.25, x + 0.25], [mean, mean], color=INK, linewidth=1.5)
            if not np.isnan(sdev):
                ax.plot([x, x], [mean - sdev, mean + sdev], color=INK, linewidth=1.0)
            for seed, value in zip(group["seed"], values):
                ax.scatter(x + {42: -0.12, 123: 0.0, 2026: 0.12}.get(int(seed), 0), value, s=22,
                           color=SEED_COLORS.get(int(seed), MUTED), edgecolor=SURFACE, linewidth=1, zorder=3)
                rows.append({"batch_size": bs, "beta2": beta2, "seed": int(seed), "best_val_acc": value / 100})
        ax.set_xticks(range(len(BETA2_TICKS)), [f"{b:g}" for b in BETA2_TICKS])
        ax.set_xlabel("β2")
        ax.set_title(f"batch size {bs}")
    axes[0][0].set_ylabel("best validation accuracy (%)")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=f"seed {s}") for s, c in SEED_COLORS.items()]
    handles.append(plt.Line2D([], [], color=INK, label="mean ± 1 SD"))
    axes[0][-1].legend(handles=handles, loc="lower right")
    fig.suptitle("Seed-to-seed spread of the best validation accuracy", y=1.03)
    return save_figure(fig, "fig07_seed_spread", pd.DataFrame(rows),
                       note="Same seed = same initial weights and same batch order for every β2 (matched comparison).")


def _heatmap(ax, matrix, sds, row_labels, col_labels, status_notes):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL_BLUE)
    finite = matrix[np.isfinite(matrix)]
    vmin, vmax = (finite.min(), finite.max()) if finite.size else (0, 1)
    if vmin == vmax:
        vmin, vmax = vmin - 0.5, vmax + 0.5
    image = ax.imshow(np.where(np.isfinite(matrix), matrix, np.nan), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                level = (matrix[i, j] - vmin) / (vmax - vmin)
                color = SURFACE if level > 0.55 else INK
                text = f"{matrix[i, j]:.2f}" + (f"\n± {sds[i, j]:.2f}" if np.isfinite(sds[i, j]) else "")
                if status_notes[i][j]:
                    text += f"\n{status_notes[i][j]}"
                ax.text(j, i, text, ha="center", va="center", fontsize=7.5, color=color)
            else:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=SURFACE, edgecolor=GRID, hatch="///"))
                ax.text(j, i, status_notes[i][j] or "not run", ha="center", va="center", fontsize=7.5, color=MUTED)
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = ax.figure.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7, colors=MUTED)
    bar.set_label("color scale spans only the range shown (%)", fontsize=7, color=MUTED)
    return vmin, vmax


def _grid_matrix(part, row_key, rows_values, col_key, col_values, metric="best_val_acc"):
    matrix = np.full((len(rows_values), len(col_values)), np.nan)
    sds = np.full_like(matrix, np.nan)
    notes = [["" for _ in col_values] for _ in rows_values]
    table = []
    for i, rv in enumerate(rows_values):
        for j, cv in enumerate(col_values):
            group = part[(part[row_key] == rv) & (part[col_key] == cv)]
            done = _completed(group)
            n_div = int((group["status"] == "diverged").sum())
            if len(done):
                matrix[i, j] = 100 * done[metric].mean()
                if len(done) > 1:
                    sds[i, j] = 100 * done[metric].std(ddof=1)
            note = []
            if n_div:
                note.append(f"{n_div} diverged")
            if len(group) and len(done) < len(group) - n_div:
                note.append(f"{len(group) - len(done) - n_div} unfinished")
            notes[i][j] = ", ".join(note)
            table.append({row_key: rv, col_key: cv, "mean_pct": matrix[i, j], "sd_pct": sds[i, j],
                          "n_completed": len(done), "n_diverged": n_div})
    return matrix, sds, notes, table


def figure_heatmap_batch_beta2(df):
    from src.analysis import rmsprop_bs_grid
    grid = rmsprop_bs_grid(df)
    sizes = sorted(int(b) for b in grid["batch_size"].unique())
    if not sizes:
        return None
    matrix, sds, notes, table = _grid_matrix(grid, "batch_size", sizes, "beta2", list(BETA2_TICKS))
    fig, ax = plt.subplots(figsize=(6.0, 0.75 * len(sizes) + 1.2))
    _heatmap(ax, matrix, sds, [f"bs {s}" for s in sizes], [f"{b:g}" for b in BETA2_TICKS], notes)
    ax.set_xlabel("β2")
    ax.set_ylabel("batch size")
    ax.set_title("Best validation accuracy (%): batch size × β2 (RMSprop, lr 1e-3)")
    return save_figure(fig, "fig08_heatmap_batch_beta2", pd.DataFrame(table),
                       note="Cells: mean ± SD over seeds. The color scale covers only the observed range, so small "
                            "differences look large; read the numbers. Hatched = not run.")


def figure_heatmap_lr_beta2(df):
    from src.analysis import lr_sweep
    sweep = lr_sweep(df)
    if sweep.empty:
        return None
    lrs = [0.0001, 0.001, 0.01]
    betas = [0.9, 0.99]
    matrix, sds, notes, table = _grid_matrix(sweep, "lr", lrs, "beta2", betas)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    _heatmap(ax, matrix, sds, [f"{v:g}" for v in lrs], [f"{b:g}" for b in betas], notes)
    ax.set_xlabel("β2")
    ax.set_ylabel("learning rate")
    ax.set_title("Best validation accuracy (%): learning rate × β2")
    return save_figure(fig, "fig09_heatmap_lr_beta2", pd.DataFrame(table),
                       note="RMSprop, batch size 128, 10 epochs. Mean ± SD over seeds.")


def _optimizer_label(row) -> str:
    if row["optimizer"] == "rmsprop":
        return f"RMSprop β2={row['beta2']:g}"
    if row["optimizer"] == "adam_b1zero":
        return f"Adam β1=0, β2={row['beta2']:g}"
    return OPTIMIZER_LABELS[row["optimizer"]]


def figure_optimizer_comparison(df):
    """Validation accuracy curves and best accuracy of the optimizers at the same fixed learning rate,
    plus the tuned-learning-rate results (extension X3) when they exist."""
    from src.analysis import fixed_lr_optimizers
    fixed = fixed_lr_optimizers(df)
    fixed = fixed[(fixed["optimizer"].isin(["adam", "sgd"])) | (fixed["beta2"] == 0.99)]
    if _completed(fixed).empty:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.3, 1]})
    rows = []
    order = ["rmsprop", "adam_b1zero", "adam", "sgd"]
    for opt in order:
        part = fixed[fixed["optimizer"] == opt]
        c = _curve(part, "val_acc", min_epoch=1)
        if c is None:
            continue
        label = _optimizer_label(part.iloc[0])
        _band(ax1, c["epoch"], 100 * c["mean"], 100 * c["sd"], OPTIMIZER_COLORS[opt], label)
        rows += [{"panel": "curve", "optimizer": label, **r} for r in c.to_dict("records")]
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("validation accuracy (%)")
    ax1.set_title("Same learning rate (1e-3), batch size 128")
    ax1.legend(loc="lower right")
    # best accuracy: fixed lr vs tuned lr (X3)
    tuned = _tuned_runs(df)
    for k, opt in enumerate(order):
        for variant, frame, marker in (("fixed lr 1e-3", fixed[fixed["optimizer"] == opt], "o"),
                                       ("tuned lr", tuned.get(opt, pd.DataFrame()), "s")):
            done = _completed(frame) if len(frame) else frame
            if len(done) == 0:
                continue
            values = 100 * done["best_val_acc"]
            offset = -0.15 if variant.startswith("fixed") else 0.15
            ax2.errorbar(k + offset, values.mean(), yerr=values.std(ddof=1) if len(values) > 1 else 0,
                         marker=marker, color=OPTIMIZER_COLORS[opt], capsize=3, markersize=6, linewidth=1.2,
                         markerfacecolor=OPTIMIZER_COLORS[opt] if marker == "o" else SURFACE)
            rows.append({"panel": "best", "optimizer": opt, "variant": variant, "mean": values.mean(),
                         "sd": values.std(ddof=1) if len(values) > 1 else None, "n": len(values),
                         "lr": float(done["lr"].iloc[0])})
    ax2.set_xticks(range(len(order)), ["RMSprop\nβ2=0.99", "Adam β1=0\nβ2=0.99", "Adam", "SGD"])
    ax2.set_ylabel("best validation accuracy (%)")
    ax2.set_title("Fixed vs tuned learning rate")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=INK_SECONDARY, label="fixed lr 1e-3")]
    if tuned:
        handles.append(plt.Line2D([], [], marker="s", linestyle="", color=INK_SECONDARY, markerfacecolor=SURFACE,
                                  label="tuned lr (X3)"))
    ax2.legend(handles=handles, loc="lower left")
    fig.suptitle("Optimizer comparison", y=1.03)
    return save_figure(fig, "fig10_optimizer_comparison", pd.DataFrame(rows),
                       note="Mean ± 1 SD over seeds. A fixed common learning rate is not a fair test of SGD; see the tuned results.")


def _tuned_runs(df) -> dict:
    from src.analysis import pick
    from src.utils import EXPERIMENTS_DIR, read_json
    path = EXPERIMENTS_DIR / "selections.json"
    out = {}
    if not path.exists():
        return out
    for name, sel in read_json(path).items():
        if not name.startswith("tuned_lr:"):
            continue
        arm = sel["arm"]
        cond = {k: v for k, v in arm.items() if k in ("optimizer", "beta2", "momentum")}
        if arm["optimizer"] == "adam":
            cond.pop("beta2", None)
        out[arm["optimizer"]] = pick(df, schedule="constant", epochs=10, batch_size=128, lr=sel["selected"],
                                     train_subset=None, **cond)
    return out


def figure_gradient_norm(df):
    return figure_beta2_curves(df, "probe_grad_norm", "fig11_gradient_norm",
                               "full-batch gradient norm (probe set)",
                               "Norm of the full-batch training gradient (10,000 probe images)", min_epoch=0, logy=True)


def figure_training_time(df):
    from src.analysis import fixed_lr_optimizers, rmsprop_bs_grid
    rows = []
    grid = _completed(rmsprop_bs_grid(df))
    for bs, group in grid.groupby("batch_size"):
        rows.append({"label": f"RMSprop, bs {int(bs)}", "mean": group["mean_epoch_train_time_s"].mean(),
                     "sd": group["mean_epoch_train_time_s"].std(ddof=1), "n": len(group)})
    fixed = _completed(fixed_lr_optimizers(df))
    for opt in ("adam_b1zero", "adam", "sgd"):
        group = fixed[fixed["optimizer"] == opt]
        if len(group):
            rows.append({"label": f"{OPTIMIZER_LABELS[opt].split(' (')[0]}, bs 128",
                         "mean": group["mean_epoch_train_time_s"].mean(),
                         "sd": group["mean_epoch_train_time_s"].std(ddof=1), "n": len(group)})
    if not rows:
        return None
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(5.2, 0.42 * len(table) + 1.0))
    y = np.arange(len(table))
    ax.barh(y, table["mean"], height=0.55, color=SERIES[0])
    for yi, (m, s) in enumerate(zip(table["mean"], table["sd"])):
        ax.text(m + 0.03, yi, f"{m:.2f} s", va="center", fontsize=8, color=INK_SECONDARY)
    ax.set_yticks(y, table["label"])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("training time per epoch (s)")
    ax.set_xlim(0, table["mean"].max() * 1.25)
    ax.set_title("Training time per epoch (Apple M2 Pro GPU, MPS)")
    return save_figure(fig, "fig12_training_time", table,
                       note="Mean over all completed runs of each group; evaluation time excluded. Timings are descriptive only.")


def figure_loss_vs_steps(df, window: int = 25):
    """Smoothed mini-batch training loss against optimizer updates (equal-update view), per batch size."""
    from src.analysis import load_steps, rmsprop_bs_grid
    grid = _completed(rmsprop_bs_grid(df))
    sizes = _batch_sizes(df)
    if not sizes:
        return None
    fig, ax_list = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    rows = []
    for ax, beta2 in zip(ax_list, (0.9, 0.999)):
        for bs in sizes:
            runs = grid[(grid["batch_size"] == bs) & (grid["beta2"] == beta2)]
            curves = []
            for run_id in runs["run_id"]:
                s = load_steps(run_id)
                curves.append(s.set_index("step")["batch_loss"].rolling(window, min_periods=1).mean())
            if not curves:
                continue
            mean = pd.concat(curves, axis=1).mean(axis=1)
            mean = mean[mean.index > 0]
            ax.plot(mean.index, mean.values, color=BATCH_COLORS.get(bs, INK), label=f"batch size {bs}", linewidth=1.3)
            rows += [{"beta2": beta2, "batch_size": bs, "step": int(k), "smoothed_batch_loss": float(v)}
                     for k, v in mean.iloc[::10].items()]
        ax.set_xscale("log")
        ax.set_xlabel("optimizer updates (log scale)")
        ax.set_title(f"β2 = {beta2:g}")
    ax_list[0].set_ylabel(f"mini-batch loss (moving mean of {window} logs)")
    ax_list[1].legend(loc="upper right")
    fig.suptitle("Training loss against the number of updates", y=1.03)
    return save_figure(fig, "fig15_loss_vs_updates", pd.DataFrame(rows),
                       note="RMSprop, lr 1e-3, mean over seeds of the smoothed logged mini-batch losses (logged every 10 updates).")


def figure_early_transient(df):
    """First 1,000 updates: RMSprop (no bias correction) vs Adam beta1 = 0 (bias correction), batch size 128."""
    from src.analysis import load_steps, pick
    fig, ax_list = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    rows = []
    found = False
    for ax, beta2 in zip(ax_list, (0.99, 0.999)):
        for opt in ("rmsprop", "adam_b1zero"):
            runs = _completed(pick(df, optimizer=opt, beta2=beta2, batch_size=128, lr=0.001, schedule="constant",
                                   epochs=10, train_subset=None))
            curves = [load_steps(r).set_index("step")["batch_loss"] for r in runs["run_id"]]
            if not curves:
                continue
            found = True
            data = pd.concat(curves, axis=1)
            data = data[data.index <= 1000]
            mean, sdev = data.mean(axis=1), data.std(axis=1, ddof=1)
            _band(ax, mean.index, mean.values, sdev.values, OPTIMIZER_COLORS[opt],
                  f"{OPTIMIZER_LABELS[opt]} (n={data.shape[1]})", linewidth=1.2)
            rows += [{"beta2": beta2, "optimizer": opt, "step": int(k), "mean_batch_loss": float(m),
                      "sd": float(s) if np.isfinite(s) else None} for k, m, s in zip(mean.index, mean, sdev)]
        ax.set_xlabel("optimizer updates")
        ax.set_title(f"β2 = {beta2:g}, batch size 128")
    if not found:
        plt.close(fig)
        return None
    ax_list[0].set_ylabel("mini-batch loss (logged every 10 updates)")
    ax_list[1].legend(loc="upper right")
    fig.suptitle("Early training: RMSprop vs Adam with β1 = 0", y=1.03)
    return save_figure(fig, "fig16_early_transient", pd.DataFrame(rows),
                       note="Same seeds = same initial weights and batches. Bands = ± 1 SD over seeds.")


def figure_rmsprop_vs_adam_b1zero(df):
    from src.analysis import pick
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    rows = []
    for opt in ("rmsprop", "adam_b1zero"):
        part = _completed(pick(df, optimizer=opt, batch_size=128, lr=0.001, schedule="constant", epochs=10,
                               train_subset=None))
        part = part[part["beta2"].isin(BETA2_TICKS)]
        if part.empty:
            continue
        stats = part.groupby("beta2")["best_val_acc"].agg(["mean", "std", "count"]).reset_index()
        ax.errorbar(1 - stats["beta2"], 100 * stats["mean"], yerr=100 * stats["std"].fillna(0), marker="o",
                    color=OPTIMIZER_COLORS[opt], label=OPTIMIZER_LABELS[opt], capsize=3, markersize=5)
        rows += [{"optimizer": opt, "beta2": r.beta2, "mean": r.mean, "sd": r.std, "n": r.count}
                 for r in stats.itertuples()]
    if not rows or len({r["optimizer"] for r in rows}) < 2:
        plt.close(fig)
        return None
    _beta2_axis(ax)
    ax.set_ylabel("best validation accuracy (%)")
    ax.legend(loc="lower left")
    ax.set_title("RMSprop vs Adam with β1 = 0 (batch size 128, lr 1e-3)")
    return save_figure(fig, "fig17_rmsprop_vs_adam_b1zero", pd.DataFrame(rows),
                       note="Mean ± 1 SD over matched seeds (same initial weights and batches).")


def figure_ema_illustration():
    """Mathematical illustration (not data): EMA weights and the RMSprop / Adam(beta1=0) step ratio."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    rows = []
    k = np.arange(0, 2001)
    for beta2 in BETA2_TICKS:
        weights = (1 - beta2) * beta2 ** k
        ax1.plot(k, weights, color=BETA2_COLORS[beta2], label=f"β2 = {beta2:g} (memory ≈ {1 / (1 - beta2):.0f})")
        t = np.arange(1, 5001)
        ratio = 1 / np.sqrt(1 - beta2 ** t)
        ax2.plot(t, ratio, color=BETA2_COLORS[beta2], label=f"β2 = {beta2:g}")
        rows += [{"panel": "weights", "beta2": beta2, "k": int(i), "value": float(weights[i])} for i in (0, 10, 100, 1000)]
        rows += [{"panel": "ratio", "beta2": beta2, "t": int(i), "value": float(ratio[i - 1])} for i in (1, 10, 100, 1000)]
    ax1.set_yscale("log")
    ax1.set_ylim(1e-6, 0.5)
    ax1.set_xlabel("age of the squared gradient k (updates ago)")
    ax1.set_ylabel("weight (1 − β2)·β2^k")
    ax1.set_title("How much each past gradient counts")
    ax1.legend(fontsize=7)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("update t")
    ax2.set_ylabel("RMSprop step ÷ Adam(β1=0) step")
    ax2.set_title("Effect of missing bias correction: 1/√(1 − β2^t)")
    fig.suptitle("Mathematical illustration (formulas, not experimental data)", y=1.03)
    return save_figure(fig, "fig18_ema_illustration", pd.DataFrame(rows),
                       note="Left: weights of the exponential moving average. Right: ratio of the update sizes for equal "
                            "gradient histories (ε ignored).")


def figure_schedules(df):
    from src.analysis import pick
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    rows = []
    for schedule in ("constant", "upstream_epoch_invsqrt", "iter_invsqrt"):
        part = pick(df, optimizer="rmsprop", beta2=0.99, batch_size=128, lr=0.001, schedule=schedule, epochs=10,
                    train_subset=None)
        c_lr = _curve(part, "lr", min_epoch=1)
        c_acc = _curve(part, "val_acc", min_epoch=0)
        if c_lr is None or c_acc is None:
            continue
        ax1.plot(c_lr["epoch"], c_lr["mean"], color=SCHEDULE_COLORS[schedule], marker="o", markersize=3,
                 label=SCHEDULE_LABELS[schedule])
        _band(ax2, c_acc["epoch"], 100 * c_acc["mean"], 100 * c_acc["sd"], SCHEDULE_COLORS[schedule],
              SCHEDULE_LABELS[schedule])
        rows += [{"schedule": schedule, "metric": "lr_last_update_of_epoch", **r} for r in c_lr.to_dict("records")]
        rows += [{"schedule": schedule, "metric": "val_acc", **r} for r in c_acc.to_dict("records")]
    if not rows:
        plt.close(fig)
        return None
    ax1.set_yscale("log")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("learning rate at the end of the epoch")
    ax1.set_title("Learning-rate schedules")
    ax1.legend(fontsize=7)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("validation accuracy (%)")
    ax2.set_title("RMSprop β2 = 0.99, batch size 128")
    fig.suptitle("Constant vs decreasing learning rate (extension X4)", y=1.03)
    return save_figure(fig, "fig19_schedules", pd.DataFrame(rows),
                       note="Base lr 1e-3. The per-update schedule has an 18-32x smaller average step (declared in advance).")


def figure_equal_updates(df):
    """Validation accuracy against updates for every batch size (including the 40-epoch runs of X5)."""
    from src.analysis import pick
    fig, ax_list = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    rows = []
    for ax, beta2 in zip(ax_list, (0.9, 0.99)):
        for bs, epochs in ((8, 10), (32, 10), (128, 10), (128, 40)):
            part = pick(df, optimizer="rmsprop", beta2=beta2, batch_size=bs, lr=0.001, schedule="constant",
                        epochs=epochs, train_subset=None)
            c = _curve(part, "val_acc", min_epoch=1)
            if c is None:
                continue
            style = "--" if epochs == 40 else "-"
            label = f"batch size {bs}" + (" (40 epochs)" if epochs == 40 else "")
            ax.plot(c["step"], 100 * c["mean"], linestyle=style, color=BATCH_COLORS[bs], label=label, linewidth=1.4)
            rows += [{"beta2": beta2, "batch_size": bs, "epochs": epochs, **r} for r in c.to_dict("records")]
        ax.set_xscale("log")
        ax.set_xlabel("optimizer updates (log scale)")
        ax.set_title(f"β2 = {beta2:g}")
    if not rows:
        plt.close(fig)
        return None
    ax_list[0].set_ylabel("validation accuracy (%)")
    ax_list[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Equal epochs vs equal updates", y=1.03)
    return save_figure(fig, "fig20_equal_updates", pd.DataFrame(rows),
                       note="Points = end of each epoch; mean over seeds. Dashed = batch size 128 trained for 40 epochs (X5).")


def figure_confusion_matrix(matrix, class_names, run_id: str, accuracy: float):
    """Test-set confusion matrix of the final (demo) model; colors = fraction of each true class."""
    from matplotlib.colors import LinearSegmentedColormap
    matrix = np.asarray(matrix)
    cmap = LinearSegmentedColormap.from_list("seq_blue0", ["#ffffff"] + SEQUENTIAL_BLUE)
    fraction = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    image = ax.imshow(fraction, cmap=cmap, vmin=0, vmax=1)
    rows = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if matrix[i, j]:
                ax.text(j, i, f"{matrix[i, j]}", ha="center", va="center", fontsize=7,
                        color=SURFACE if fraction[i, j] > 0.55 else INK)
            rows.append({"true": class_names[i], "predicted": class_names[j], "count": int(matrix[i, j]),
                         "fraction_of_true_class": float(fraction[i, j])})
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7, colors=MUTED)
    bar.set_label("fraction of the true class", fontsize=8, color=MUTED)
    ax.set_title(f"Test-set confusion matrix of the final model (accuracy {100 * accuracy:.2f}%)")
    return save_figure(fig, "fig13_confusion_matrix", pd.DataFrame(rows),
                       note=f"Model: {run_id}, best-validation checkpoint. Numbers = test images (1,000 per class).")


def figure_example_predictions(images, labels, preds, probs, class_names, n_each: int = 8, seed: int = 0):
    """Randomly chosen correct and incorrect test predictions of the final model (no cherry-picking)."""
    rng = np.random.default_rng(seed)
    correct, wrong = np.flatnonzero(preds == labels), np.flatnonzero(preds != labels)
    fig, axes = plt.subplots(2, n_each, figsize=(7.4, 2.9), gridspec_kw={"hspace": 0.9, "wspace": 0.15})
    rows = []
    for row, (kind, pool) in enumerate((("correct", correct), ("incorrect", wrong))):
        chosen = rng.choice(pool, size=min(n_each, len(pool)), replace=False) if len(pool) else []
        for ax in axes[row]:
            ax.axis("off")
        for ax, i in zip(axes[row], chosen):
            ax.imshow(images[i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(f"true: {class_names[labels[i]]}\npred: {class_names[preds[i]]}\np = {probs[i, preds[i]]:.2f}",
                         fontsize=6.3, color=INK)
            rows.append({"row": kind, "test_index": int(i), "true": class_names[labels[i]],
                         "predicted": class_names[preds[i]], "probability": float(probs[i, preds[i]])})
        axes[row][0].text(-0.35, 0.5, kind.capitalize(), transform=axes[row][0].transAxes, rotation=90,
                          ha="center", va="center", fontsize=9, color=INK_SECONDARY)
    fig.suptitle("Final model on test images: random correct (top) and random incorrect (bottom) predictions", y=1.08)
    return save_figure(fig, "fig14_example_predictions", pd.DataFrame(rows),
                       note="Examples drawn at random (seed 0) from all correct / incorrect test predictions.")


def make_result_figures(df) -> list[Path]:
    """All experiment figures that the available records support (test-set figures are made by src/evaluate.py)."""
    makers = [
        lambda: figure_beta2_curves(df, "train_loss", "fig03_train_loss_vs_epoch", "training loss (epoch mean)",
                                    "Training loss vs epoch for different β2"),
        lambda: figure_beta2_curves(df, "val_acc", "fig04_val_acc_vs_epoch", "validation accuracy (%)",
                                    "Validation accuracy vs epoch for different β2", scale=100),
        lambda: figure_beta2_curves(df, "val_loss", "fig05_val_loss_vs_epoch", "validation loss",
                                    "Validation loss vs epoch for different β2"),
        lambda: figure_final_acc_vs_beta2(df),
        lambda: figure_seed_spread(df),
        lambda: figure_heatmap_batch_beta2(df),
        lambda: figure_heatmap_lr_beta2(df),
        lambda: figure_optimizer_comparison(df),
        lambda: figure_gradient_norm(df),
        lambda: figure_training_time(df),
        lambda: figure_loss_vs_steps(df),
        lambda: figure_early_transient(df),
        lambda: figure_rmsprop_vs_adam_b1zero(df),
        figure_ema_illustration,
        lambda: figure_schedules(df),
        lambda: figure_equal_updates(df),
    ]
    paths = []
    for make in makers:
        try:
            path = make()
            if path:
                paths.append(path)
        except Exception as exc:  # one failing figure must not hide the others
            print(f"figure failed: {exc!r}")
            raise
    return paths
