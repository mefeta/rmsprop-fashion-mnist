#!/usr/bin/env python3
"""Live demo for the talk: same Reddi counter-example, a few beta2 values side by side.

  python src/toy/demo.py                       # C=10, beta2 = 0.5, 0.9, 0.99, opens a window
  python src/toy/demo.py --C 20 --beta2 0.9 0.999
  python src/toy/demo.py --no-show             # just save figures/demo_trajectories.png

Runs in a couple of seconds on a laptop CPU. Only needs numpy + matplotlib.
What to say: the minimiser is x* = -1. Small beta2 -> x drifts to the wrong end (+1)
and stays there (diverges in Reddi's sense). Large beta2 -> x goes to -1.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from reddi import reddi_bound, simulate  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--C", type=int, default=10)
    p.add_argument("--beta2", type=float, nargs="+", default=[0.5, 0.9, 0.99])
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--out", default="figures/demo_trajectories.png")
    a = p.parse_args()

    if a.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotstyle
    plotstyle.setup()

    t = np.unique(np.geomspace(1, a.steps, 1500).astype(int))   # log-spaced, so early steps show
    b2 = np.array(a.beta2)
    score, traj = simulate(b2, np.full(len(b2), a.C), a.steps, record_at=t)

    print(f"Reddi counter-example, C = {a.C}, minimiser x* = -1, {a.steps:,} steps")
    print(f"Reddi et al. prove divergence for beta2 <= {reddi_bound(a.C):.3f}")
    for b, s, xe in zip(b2, score, traj[-1]):
        print(f"  beta2 = {b:<6g} final x = {xe:+.4f}   ->  {'CONVERGES' if s < -2 else 'DIVERGES'}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, b in enumerate(b2):
        ok = score[k] < -2
        # earlier lines drawn thicker, so runs stuck at the same value stay visible
        ax.plot(t, traj[:, k], color=plotstyle.SERIES[k % len(plotstyle.SERIES)],
                linewidth=2 + 1.8 * (len(b2) - 1 - k), zorder=2 + k,
                label=f"β2 = {b:g}  ({'converges' if ok else 'diverges'})")
    ax.axhline(-1, color=plotstyle.INK2, linestyle="--", linewidth=1)
    ax.text(t[-1], -0.93, "optimum x* = -1", ha="right", color=plotstyle.INK2)
    ax.set_xscale("log")
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlabel("iteration t")
    ax.set_ylabel("x_t")
    ax.set_title(f"RMSprop on the Reddi counter-example (C = {a.C})")
    ax.legend(loc="center left")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out)
    print("saved", a.out)
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
