#!/usr/bin/env python3
"""Fig 1 of the paper: RMSprop on the Reddi et al. (2018) counter-example.

Port of the official reddiexample.m, vectorised over every (beta2, C) pair at once.

Problem: x in [-1, 1], f_t(x) = C*x if t mod C == 1, else -x.
Average f(x) = x/C, so the minimiser is x* = -1.
RMSprop (beta1 = 0, no epsilon), step size eta_t = 1/sqrt(t), projection onto [-1, 1]:
    v_t = beta2 v_{t-1} + (1 - beta2) g_t^2
    x_{t+1} = clip(x_t - g_t / (sqrt(t) sqrt(v_t)), -1, 1)
Same choices as the MATLAB file: x_1 = 100 (clipped after the first step),
v_0 = 100*C, beta2 = 1 - 10^(-i/10) for i = 1..40, C = 2..32, 1e6 steps.
A run "converges" if mean(log10|x_t + 1|) over the last quarter < -2,
i.e. x stays within ~0.01 of -1 on average.

Reddi et al.'s sufficient condition for divergence (quoted in the paper, §1):
    beta2 <= min{ C^(-4/(C-2)), 1 - (9/(2C))^2 }

Usage: python src/toy/reddi.py [--steps 1000000] [--out figures/fig1_phase_map.png]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import plotstyle  # noqa: E402


def simulate(beta2, C, steps, record_at=None):
    """beta2, C: 1-D arrays of the same length (one entry per run).
    Returns the convergence score per run (mean log10|x+1| over the last quarter),
    and optionally the trajectory at the (sorted) iterations in `record_at`."""
    beta2 = np.asarray(beta2, float)
    Cf = np.asarray(C, float)
    Ci = np.asarray(C, int)
    x = np.full_like(beta2, 100.0)
    v = 100.0 * Cf
    one_minus = 1.0 - beta2
    start = int(0.75 * steps)
    score = np.zeros_like(beta2)
    traj = []
    rec = list(record_at) if record_at is not None else []
    ri = 0
    g = np.empty_like(beta2)
    with np.errstate(divide="ignore"):
        for k in range(1, steps + 1):
            hit = (k % Ci) == 1                   # the one "big" gradient per cycle
            np.copyto(g, -1.0)
            g[hit] = Cf[hit]
            v *= beta2
            v += one_minus * g * g
            x -= g / (np.sqrt(k) * np.sqrt(v))
            np.clip(x, -1.0, 1.0, out=x)
            if k >= start:
                score += np.log10(np.abs(x + 1.0))
            while ri < len(rec) and rec[ri] == k:
                traj.append(x.copy())
                ri += 1
    score /= (steps - start + 1)
    return score, (np.array(traj) if rec else None)


def reddi_bound(C):
    C = np.asarray(C, float)
    return np.minimum(C ** (-4.0 / (C - 2.0)), 1.0 - (9.0 / (2.0 * C)) ** 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--out", default="figures/fig1_phase_map.png")
    p.add_argument("--csv", default="results/fig1_phase_map.csv")
    a = p.parse_args()

    i = np.arange(1, 41)
    b2_grid = 1.0 - 10.0 ** (-i / 10.0)
    C_grid = np.arange(2, 33)
    B2, CC = np.meshgrid(b2_grid, C_grid, indexing="ij")
    t0 = time.time()
    score, _ = simulate(B2.ravel(), CC.ravel(), a.steps)
    conv = score < -2
    print(f"{B2.size} runs x {a.steps} steps in {time.time() - t0:.0f}s; "
          f"{conv.sum()} converge, {(~conv).sum()} diverge")

    os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
    with open(a.csv, "w") as f:
        f.write("beta2,C,score,converged\n")
        for b, c, s, ok in zip(B2.ravel(), CC.ravel(), score, conv):
            f.write(f"{b:.6f},{c},{s:.4f},{int(ok)}\n")

    # smallest beta2 that converges, per C (the empirical threshold)
    conv2 = conv.reshape(B2.shape)
    for c_show in (4, 10, 20, 32):
        j = list(C_grid).index(c_show)
        ok = np.where(conv2[:, j])[0]
        print(f"  C={c_show:2d}: converges for beta2 >= {b2_grid[ok[0]]:.4f}" if len(ok) else f"  C={c_show}: never")

    plotstyle.setup()
    import matplotlib.pyplot as plt
    xs = -np.log10(1.0 - B2.ravel())
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(xs[conv], CC.ravel()[conv], marker="o", s=22, facecolors="none",
               edgecolors=plotstyle.CONVERGED, linewidths=1.2, label="converges")
    ax.scatter(xs[~conv], CC.ravel()[~conv], marker="+", s=30, color=plotstyle.DIVERGED,
               linewidths=1.2, label="diverges")
    Cc = np.arange(5, 33)
    bound = reddi_bound(Cc)
    m = bound > 0
    ax.plot(-np.log10(1 - bound[m]), Cc[m], "--", color=plotstyle.INK2, linewidth=1.5,
            label="Reddi et al. sufficient\ncondition for divergence")
    ax.set_xlabel(r"$-\log_{10}(1-\beta_2)$   (right = $\beta_2$ closer to 1)")
    ax.set_ylabel("C (counter-example size)")
    ax.set_title("RMSprop on the Reddi counter-example")
    top = ax.secondary_xaxis("top", functions=(lambda t: t, lambda t: t))
    ticks = [0.5, 0.9, 0.99, 0.999, 0.9999]
    top.set_xticks([-np.log10(1 - t) for t in ticks])
    top.set_xticklabels([str(t) for t in ticks])
    top.set_xlabel(r"$\beta_2$")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
