#!/usr/bin/env python3
"""Turn the grid into a number: the beta2 threshold per (dataset, batch size).

  python src/analysis/threshold.py --results results --epochs 20

For each (dataset, bs) row of RMSprop runs:
  * a cell "passes" if its mean train accuracy reaches --pass-frac (default 0.9) of the best
    cell in that row. 0.9 reproduces the paper's own reading of Table 2
    (bs 8: [0.95, 0.99], bs 16: [0.9, 0.95], bs 32: [0.8, 0.9]; 67% counts as "not yet")
  * bracket = (largest failing beta2, smallest beta2 from which every larger beta2 passes)
  * beta2* = where mean train acc crosses that level, by linear interpolation
    on the log10(1 - beta2) axis (always inside the bracket)
Then compares CIFAR-100 with CIFAR-10 for the registered prediction and fits
log(1 - beta2*) against log(n), n = number of minibatches per epoch (Remark 2).

Writes results/thresholds.csv, results/verdict.md,
       figures/phase_transition.png, figures/threshold_vs_batch.png
"""
import argparse
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import CHANCE, N_TRAIN, load_all  # noqa: E402


def lg(b2):
    return -math.log10(1.0 - b2)          # 0.9 -> 1, 0.99 -> 2, 0.999 -> 3


def row_threshold(cells, pass_frac=0.9):
    """cells: sorted list of (beta2, mean_train_acc). Returns (lo, hi, beta2_star)."""
    best = max(acc for _, acc in cells)
    half = best * pass_frac
    passes = [acc >= half for _, acc in cells]
    hi_idx = None
    for i in range(len(cells)):
        if all(passes[i:]):
            hi_idx = i
            break
    if hi_idx is None:                                   # even the largest beta2 fails
        return cells[-1][0], None, None
    if hi_idx == 0:                                      # every beta2 passes
        return None, cells[0][0], None
    (b_lo, a_lo), (b_hi, a_hi) = cells[hi_idx - 1], cells[hi_idx]
    x_lo, x_hi = lg(b_lo), lg(b_hi)
    frac = (half - a_lo) / (a_hi - a_lo) if a_hi != a_lo else 0.5
    x_star = x_lo + min(max(frac, 0.0), 1.0) * (x_hi - x_lo)
    return b_lo, b_hi, 1.0 - 10 ** (-x_star)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--figures", default="figures")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--pass-frac", type=float, default=0.9)
    a = p.parse_args()

    runs = [r for r in load_all(a.results) if r["opt"] == "rmsprop" and (r["epochs"] >= a.epochs or r["stop"])]
    if not runs:
        sys.exit("no finished RMSprop runs")
    by = defaultdict(list)
    for r in runs:
        by[(r["dataset"], r["bs"], r["beta2"])].append(r)
    datasets = sorted({k[0] for k in by})

    T = {}
    lines = ["dataset,bs,n_minibatches,beta2_lo,beta2_hi,beta2_star,minus_log10_1m_star"]
    for ds in datasets:
        for bs in sorted({k[1] for k in by if k[0] == ds}):
            cells = sorted((b2, float(np.mean([r["train_acc"] for r in by[(ds, bs, b2)]])))
                           for (d, b, b2) in by if d == ds and b == bs)
            lo, hi, star = row_threshold(cells, a.pass_frac)
            n = math.ceil(N_TRAIN / bs)
            T[(ds, bs)] = (lo, hi, star, n)
            lines.append(f"{ds},{bs},{n},{'' if lo is None else f'{lo:g}'},{'' if hi is None else f'{hi:g}'},"
                         f"{'' if star is None else f'{star:.5f}'},{'' if star is None else f'{lg(star):.3f}'}")
    path = os.path.join(a.results, "thresholds.csv")
    open(path, "w").write("\n".join(lines) + "\n")
    print("wrote", path)

    # ---- verdict text
    def desc(t):
        lo, hi, star, _ = t
        if hi is None:
            return f"> {lo:g} (never trains in our grid)"
        if lo is None:
            return f"<= {hi:g} (trains at every beta2 we tried)"
        return f"in ({lo:g}, {hi:g}], beta2* ≈ {star:.4f}"

    V = ["# beta2 thresholds", ""]
    for ds in datasets:
        V.append(f"**{ds}**")
        for bs in sorted({k[1] for k in T if k[0] == ds}):
            V.append(f"- bs {bs} (n = {T[(ds, bs)][3]} minibatches): threshold {desc(T[(ds, bs)])}")
        stars = [(T[(ds, bs)][3], T[(ds, bs)][2]) for bs in sorted({k[1] for k in T if k[0] == ds})
                 if T[(ds, bs)][2] is not None]
        if len(stars) >= 2:
            x = np.log10([s[0] for s in stars])
            y = np.log10([1 - s[1] for s in stars])
            slope = np.polyfit(x, y, 1)[0]
            V.append(f"- fit: (1 - beta2*) ∝ n^{slope:.2f}  (theory's worst case: n^-3.5; "
                     f"trend predicted by Remark 2: negative slope)")
        V.append("")

    if "cifar10" in datasets and "cifar100" in datasets:
        V.append("## Registered prediction: CIFAR-100 needs a larger beta2 than CIFAR-10 at the same batch size")
        V.append("")
        verdicts = []
        for bs in sorted({k[1] for k in T if k[0] == "cifar10"} & {k[1] for k in T if k[0] == "cifar100"}):
            t10, t100 = T[("cifar10", bs)], T[("cifar100", bs)]
            # compare on the log axis using bracket ends when no point estimate exists
            def pos(t):
                lo, hi, star, _ = t
                if star is not None:
                    return lg(star)
                return lg(lo) + 0.5 if hi is None else lg(hi) - 0.5
            d = pos(t100) - pos(t10)
            same_bracket = (t10[0], t10[1]) == (t100[0], t100[1])
            v = "higher" if d > 0.05 and not same_bracket else ("lower" if d < -0.05 and not same_bracket else "about the same")
            verdicts.append(v)
            V.append(f"- bs {bs}: CIFAR-10 {desc(t10)}; CIFAR-100 {desc(t100)} → CIFAR-100 threshold is **{v}**")
        V.append("")
        if all(v == "higher" for v in verdicts):
            V.append("**Verdict: prediction holds at every batch size.** The threshold tracks gradient noise, not only n.")
        elif any(v == "higher" for v in verdicts) and not any(v == "lower" for v in verdicts):
            V.append("**Verdict: partly holds** (higher at some batch sizes, same at others). Say which, and check with 2nd seeds.")
        else:
            V.append("**Verdict: prediction fails.** Thresholds match (or CIFAR-100 is lower): the effect looks n-driven. "
                     "Report it as a negative result.")
    path = os.path.join(a.results, "verdict.md")
    open(path, "w").write("\n".join(V) + "\n")
    print("wrote", path)
    print("\n".join(V))

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle
    plotstyle.setup()
    os.makedirs(a.figures, exist_ok=True)

    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.4), sharey=True, squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        bss = sorted({k[1] for k in by if k[0] == ds}, reverse=True)
        for c, bs in enumerate(bss):
            col = plotstyle.SERIES[c]
            b2s = sorted({k[2] for k in by if k[0] == ds and k[1] == bs})
            xs = [lg(b) for b in b2s]
            means = [np.mean([r["train_acc"] for r in by[(ds, bs, b)]]) for b in b2s]
            ax.plot(xs, means, "-o", color=col, label=f"batch {bs}", zorder=3)
            for b in b2s:
                seeds = [r["train_acc"] for r in by[(ds, bs, b)]]
                if len(seeds) > 1:
                    ax.scatter([lg(b)] * len(seeds), seeds, s=18, color=col, alpha=0.45, zorder=2, linewidths=0)
        ax.axhline(CHANCE[ds], color=plotstyle.INK2, linestyle=":", linewidth=1)
        ax.text(min(lg(k[2]) for k in by if k[0] == ds), CHANCE[ds] + 2,
                "chance", color=plotstyle.INK2, fontsize=9)
        allb = sorted({k[2] for k in by if k[0] == ds})
        ax.set_xticks([lg(b) for b in allb], [f"{b:g}" for b in allb])
        ax.set_xlabel("β2 (log scale in 1−β2)")
        ax.set_title(ds.upper())
        ax.set_ylim(0, 102)
    axes[0][0].set_ylabel(f"train accuracy after {a.epochs} epochs (%)")
    axes[0][-1].legend(loc="lower right")
    fig.suptitle("Accuracy jumps once β2 passes a threshold", fontweight="bold", y=1.02)
    path = os.path.join(a.figures, "phase_transition.png")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for c, ds in enumerate(datasets):
        pts = sorted((T[k][3], T[k]) for k in T if k[0] == ds)
        xs, ys, lo_err, hi_err = [], [], [], []
        for n, (lo, hi, star, _) in pts:
            if star is None:
                continue
            xs.append(n)
            ys.append(lg(star))
            lo_err.append(lg(star) - lg(lo))
            hi_err.append(lg(hi) - lg(star))
        col = plotstyle.SERIES[c]
        shift = 1.0 + 0.03 * (c - (len(datasets) - 1) / 2)       # small x offset so bars don't overlap
        xs = [x * shift for x in xs]
        if xs:
            ax.errorbar(xs, ys, yerr=[lo_err, hi_err], fmt="-o", color=col, capsize=4, label=ds.upper())
        for n, (lo, hi, star, _) in pts:                    # open-ended rows drawn as arrows
            if star is None and hi is None:
                ax.annotate("", xy=(n, lg(lo) + 0.4), xytext=(n, lg(lo)),
                            arrowprops=dict(arrowstyle="->", color=col))
            if star is None and lo is None:
                ax.annotate("", xy=(n, lg(hi) - 0.4), xytext=(n, lg(hi)),
                            arrowprops=dict(arrowstyle="->", color=col))
    ax.set_xscale("log")
    ns = sorted({T[k][3] for k in T})
    ax.set_xticks(ns, [f"{n}\n(bs {N_TRAIN // n if N_TRAIN % n == 0 else math.ceil(N_TRAIN / n)})" for n in ns])
    ax.minorticks_off()
    yt = [0.5, 0.8, 0.9, 0.95, 0.99, 0.999]
    ax.set_yticks([lg(b) for b in yt], [f"{b:g}" for b in yt])
    ax.set_xlabel("minibatches per epoch, n")
    ax.set_ylabel("threshold β2*  (bars = grid bracket)")
    ax.set_title("More minibatches → β2 must be closer to 1")
    ax.legend(loc="upper left")
    path = os.path.join(a.figures, "threshold_vs_batch.png")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
