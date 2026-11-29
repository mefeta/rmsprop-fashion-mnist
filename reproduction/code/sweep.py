#!/usr/bin/env python3
"""Run a grid of train.py jobs, several at once on one GPU, skipping finished runs.

Examples
  # Taha, CIFAR-10 grid, 3 runs at a time on this GPU
  python src/sweep.py --dataset cifar10 --jobs 3

  # Efe, CIFAR-100 grid (adds beta2 = 0.999)
  python src/sweep.py --dataset cifar100 --beta2 0.8 0.9 0.95 0.99 0.999 --jobs 3

  # split one grid over two GPUs (e.g. Colab + Kaggle): run shard 0/2 on one, 1/2 on the other
  python src/sweep.py --dataset cifar10 --shard 0/2

  # second seed only on chosen cells (bs:beta2)
  python src/sweep.py --dataset cifar10 --seeds 1 --cells 8:0.95,8:0.99,16:0.9,16:0.95

  # SGD baselines for Table 3
  python src/sweep.py --dataset cifar10 --opt sgd --bs 16 32 --epochs 10

Anything after "--" is passed straight to train.py (e.g. -- --bn train).
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import is_done, read_rows, run_name, summarize  # noqa: E402


def main():
    argv = sys.argv[1:]
    passthru = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthru = argv[:i], argv[i + 1:]

    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    p.add_argument("--opt", choices=["rmsprop", "sgd"], default="rmsprop")
    p.add_argument("--bs", type=int, nargs="+", default=[32, 16, 8])
    p.add_argument("--beta2", type=float, nargs="+", default=[0.8, 0.9, 0.95, 0.99])
    p.add_argument("--cells", default="", help="comma list bs:beta2, overrides --bs x --beta2")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--jobs", type=int, default=3, help="runs at the same time on this GPU")
    p.add_argument("--shard", default="0/1", help="i/k: run every k-th job starting at i")
    p.add_argument("--order", choices=["fast-first", "long-first"], default="fast-first")
    p.add_argument("--stop-dead", type=int, default=6)
    p.add_argument("--out", default="results")
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--data-root", default="data")
    p.add_argument("--logs", default="logs")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    if a.opt == "sgd":
        cells = [(bs, 0.0) for bs in a.bs]
    elif a.cells:
        cells = [(int(c.split(":")[0]), float(c.split(":")[1])) for c in a.cells.split(",")]
    else:
        cells = [(bs, b2) for bs in a.bs for b2 in a.beta2]
    jobs = [(bs, b2, seed) for seed in a.seeds for (bs, b2) in cells]
    jobs.sort(key=lambda j: (-j[0], j[2], j[1]) if a.order == "fast-first" else (j[0], j[2], j[1]))
    si, sk = (int(x) for x in a.shard.split("/"))
    jobs = jobs[si::sk]

    todo = []
    for bs, b2, seed in jobs:
        name = run_name(a.dataset, a.opt, bs, b2, seed)
        if is_done(read_rows(os.path.join(a.out, name + ".jsonl")), a.epochs):
            print(f"[skip] {name}")
        else:
            todo.append((bs, b2, seed, name))
    print(f"{len(todo)} runs to do, {a.jobs} at a time")
    if a.dry_run or not todo:
        for t in todo:
            print("  ", t[3])
        return

    # download once, before parallel jobs race for it
    subprocess.run([sys.executable, os.path.join(HERE, "train.py"), "--dataset", a.dataset,
                    "--data-root", a.data_root, "--download-only"], check=True)
    os.makedirs(a.logs, exist_ok=True)

    running, t_start = [], time.time()
    queue = list(todo)
    while queue or running:
        while queue and len(running) < a.jobs:
            bs, b2, seed, name = queue.pop(0)
            cmd = [sys.executable, os.path.join(HERE, "train.py"), "--dataset", a.dataset,
                   "--opt", a.opt, "--bs", str(bs), "--beta2", str(b2), "--seed", str(seed),
                   "--epochs", str(a.epochs), "--stop-dead", str(a.stop_dead), "--out", a.out,
                   "--ckpt-dir", a.ckpt_dir, "--data-root", a.data_root] + passthru
            logf = open(os.path.join(a.logs, name + ".log"), "a")
            running.append((subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT), name, logf, time.time()))
            print(f"[launch] {name}", flush=True)
        time.sleep(5)
        still = []
        for proc, name, logf, t0 in running:
            if proc.poll() is None:
                still.append((proc, name, logf, t0))
                continue
            logf.close()
            rows = read_rows(os.path.join(a.out, name + ".jsonl"))
            mins = (time.time() - t0) / 60
            if proc.returncode != 0 or not rows:
                print(f"[FAIL] {name} exit {proc.returncode} - see {a.logs}/{name}.log", flush=True)
            else:
                s = summarize(rows)
                print(f"[done] {name}: train {s['train_acc']:.2f} test {s['test_acc']:.2f} "
                      f"{s['status']} ({s['epochs']} ep, {mins:.1f} min)", flush=True)
        running = still
    print(f"all done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
