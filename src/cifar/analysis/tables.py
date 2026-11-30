#!/usr/bin/env python3
"""Table 2 / Table 3 reproduction + accuracy heatmaps.

  python src/analysis/tables.py --results results --epochs 20

Writes
  results/summary_<dataset>.csv     mean / sample SD (ddof=1) per (opt, bs, beta2), plus per-seed values
  results/table2_vs_paper.md        CIFAR-10 table next to the paper's numbers
  results/table3_vs_paper.md        epoch-10 RMSprop(0.99) vs SGD
  figures/heatmap_<dataset>.png     train accuracy, batch size x beta2
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import CHANCE, PAPER_TABLE2, PAPER_TABLE3, load_all  # noqa: E402


def group(runs):
    g = defaultdict(list)
    for r in runs:
        g[(r["dataset"], r["opt"], r["bs"], r["beta2"])].append(r)
    out = {}
    for k, rs in g.items():
        tr = np.array([r["train_acc"] for r in rs])
        te = np.array([r["test_acc"] for r in rs])
        # sample SD (ddof=1) over seeds, the same convention as src/reproduction.py; 0 for a single seed
        sd = (lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0)
        out[k] = {"n": len(rs), "train": tr.mean(), "train_sd": sd(tr), "test": te.mean(),
                  "test_sd": sd(te), "n_div": sum(r["status"] == "diverged" for r in rs),
                  "seeds_train": tr.tolist(), "runs": rs}
    return out


def cell(m):
    if m is None:
        return "—"
    sd = f"±{m['train_sd']:.1f}" if m["n"] > 1 else ""
    div = f" ({m['n_div']}/{m['n']} div)" if m["n_div"] else ""
    return f"{m['train']:.1f}{sd} / {m['test']:.1f}{div}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--figures", default="figures")
    p.add_argument("--epochs", type=int, default=20, help="only count runs that finished this many epochs (SGD: 10 is fine)")
    a = p.parse_args()

    runs = [r for r in load_all(a.results) if r["epochs"] >= a.epochs or r["stop"] or r["opt"] == "sgd"]
    if not runs:
        sys.exit(f"no finished runs in {a.results}")
    G = group(runs)
    datasets = sorted({k[0] for k in G})

    for ds in datasets:
        path = os.path.join(a.results, f"summary_{ds}.csv")
        with open(path, "w") as f:
            f.write("dataset,opt,bs,beta2,n_seeds,train_mean,train_sd,test_mean,test_sd,n_diverged,train_per_seed\n")
            for k in sorted(k for k in G if k[0] == ds):
                m = G[k]
                f.write(f"{k[0]},{k[1]},{k[2]},{k[3]:g},{m['n']},{m['train']:.2f},{m['train_sd']:.2f},"
                        f"{m['test']:.2f},{m['test_sd']:.2f},{m['n_div']},"
                        f"\"{' '.join(f'{x:.2f}' for x in m['seeds_train'])}\"\n")
        print("wrote", path)

    # ---- Table 2 vs paper (CIFAR-10) and the same layout for CIFAR-100
    lines = []
    for ds in datasets:
        b2s = sorted({k[3] for k in G if k[0] == ds and k[1] == "rmsprop"})
        bss = sorted({k[2] for k in G if k[0] == ds}, reverse=False)
        lines.append(f"## {ds}: train acc / test acc after {a.epochs} epochs (ours)"
                     + ("  vs paper (100 epochs)" if ds == "cifar10" else ""))
        lines.append("")
        lines.append("| batch | " + " | ".join(f"β2={b:g}" for b in b2s) + " | SGD (10 epochs) |")
        lines.append("|---" * (len(b2s) + 2) + "|")
        for bs in bss:
            ours = [cell(G.get((ds, "rmsprop", bs, b))) for b in b2s]
            sgd = [k for k in G if k[0] == ds and k[1] == "sgd" and k[2] == bs]
            ours.append(cell(G[sgd[0]]) if sgd else "—")
            lines.append(f"| {bs} ours | " + " | ".join(ours) + " |")
            if ds == "cifar10" and bs in PAPER_TABLE2:
                pap = [("%.1f / %.1f" % PAPER_TABLE2[bs][b]) if b in PAPER_TABLE2[bs] else "—" for b in b2s]
                pap.append("%.1f / %.1f" % PAPER_TABLE2[bs]["sgd"])
                lines.append(f"| {bs} paper | " + " | ".join(pap) + " |")
        lines.append("")
        lines.append(f"Chance = {CHANCE[ds]:.0f}%. '(k/n div)' = k of n seeds diverged (NaN or stuck at chance).")
        lines.append("")
    path = os.path.join(a.results, "table2_vs_paper.md")
    open(path, "w").write("\n".join(lines))
    print("wrote", path)
    print("\n".join(lines))

    # ---- Table 3: epoch-10 accuracy, RMSprop(0.99) vs SGD
    t3 = ["## Accuracy at epoch 10: RMSprop (β2=0.99) vs SGD", "",
          "| dataset | batch | RMSprop train / test | SGD train / test | paper RMSprop | paper SGD |",
          "|---|---|---|---|---|---|"]
    for ds in datasets:
        for bs in sorted({k[2] for k in G if k[0] == ds}):
            def ep10(opt, b2):
                rs = [r for r in runs if r["dataset"] == ds and r["opt"] == opt and r["bs"] == bs
                      and (opt == "sgd" or r["beta2"] == b2) and r["train_acc_ep10"] is not None]
                if not rs:
                    return "—"
                return f"{np.mean([r['train_acc_ep10'] for r in rs]):.1f} / {np.mean([r['test_acc_ep10'] for r in rs]):.1f}"
            pr = PAPER_TABLE3.get(bs) if ds == "cifar10" else None
            t3.append(f"| {ds} | {bs} | {ep10('rmsprop', 0.99)} | {ep10('sgd', 0)} | "
                      + (("%.1f / %.1f" % pr["rmsprop0.99"]) if pr else "—") + " | "
                      + (("%.1f / %.1f" % pr["sgd"]) if pr else "—") + " |")
    path = os.path.join(a.results, "table3_vs_paper.md")
    open(path, "w").write("\n".join(t3) + "\n")
    print("wrote", path)

    # ---- heatmaps
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    import plotstyle
    plotstyle.setup()
    cmap = LinearSegmentedColormap.from_list("seq", plotstyle.SEQ)
    os.makedirs(a.figures, exist_ok=True)
    for ds in datasets:
        b2s = sorted({k[3] for k in G if k[0] == ds and k[1] == "rmsprop"})
        bss = sorted({k[2] for k in G if k[0] == ds and k[1] == "rmsprop"})
        if not b2s:
            continue
        M = np.full((len(bss), len(b2s)), np.nan)
        for i, bs in enumerate(bss):
            for j, b in enumerate(b2s):
                m = G.get((ds, "rmsprop", bs, b))
                if m:
                    M[i, j] = m["train"]
        fig, ax = plt.subplots(figsize=(1.5 * len(b2s) + 2, 1.1 * len(bss) + 1.6))
        ax.grid(False)
        im = ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i, bs in enumerate(bss):
            for j, b in enumerate(b2s):
                m = G.get((ds, "rmsprop", bs, b))
                if not m:
                    continue
                txt = f"{m['train']:.1f}"
                if m["n"] > 1:
                    txt += f"\n±{m['train_sd']:.1f}"
                if m["n_div"]:
                    txt += f"\n{m['n_div']}/{m['n']} div"
                ax.text(j, i, txt, ha="center", va="center", fontsize=10,
                        color="white" if m["train"] > 55 else plotstyle.INK)
        ax.set_xticks(range(len(b2s)), [f"{b:g}" for b in b2s])
        ax.set_yticks(range(len(bss)), [str(b) for b in bss])
        ax.set_xlabel("β2")
        ax.set_ylabel("batch size")
        ax.set_title(f"{ds.upper()}: train accuracy (%) after {a.epochs} epochs")
        fig.colorbar(im, ax=ax, label="train acc (%)", shrink=0.85)
        path = os.path.join(a.figures, f"heatmap_{ds}.png")
        fig.savefig(path)
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
