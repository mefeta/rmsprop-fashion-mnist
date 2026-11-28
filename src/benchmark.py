"""Measure training speed per device and batch size, and project the cost of the experiment plan.

  python -m src.benchmark --devices cpu mps --batch-sizes 32 128 --cpu-threads 4 8 --tag local
  python -m src.benchmark --devices cuda cpu --batch-sizes 32 128 --tag colab --output-root <drive folder>

Each measurement trains RMSprop (beta2 = 0.99, lr 1e-3, seed 42) on the full training split for
`--epochs` epochs and records the time per epoch, time per evaluation and memory. Run records go to
<output-root>/benchmark/<tag>-<time>/; the summary goes to <summary-dir>/benchmark_<tag>.{json,md}.
"""
from __future__ import annotations

import argparse
import math
import resource
import statistics
import sys
import time
from pathlib import Path

import torch

from src.data import load_data, load_split
from src.experiment_runner import finalize
from src.train import run_training
from src.utils import EXPERIMENTS_DIR, RESULTS_DIR, environment_info, resolve_device, utc_now, write_json

# Upper bounds of the planned run counts (PROJECT_PLAN.md): (stage, batch size, runs, epochs).
PLAN = [
    ("C main", 32, 15, 10), ("C main", 128, 15, 10),
    ("D optimizers", 128, 12, 10), ("E lr sweep", 128, 12, 10),
    ("X1 RQ5 sweep", 128, 12, 10), ("X2 small batch", 8, 15, 10),
    ("X3 tuned lr", 128, 16, 10), ("X4 schedules", 128, 18, 10), ("X5 matched updates", 128, 6, 40),
]
CORE_STAGES = {"C main", "D optimizers", "E lr sweep"}
EVALS_PER_RUN_EXTRA = 3  # milestone evaluations


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e6 if sys.platform == "darwin" else rss / 1e3  # bytes on macOS, KiB on Linux


def measure(device, batch_size: int, epochs: int, out_dir: Path, data, split: dict, threads: int) -> dict:
    cfg = finalize({"optimizer": "rmsprop", "beta2": 0.99, "lr": 1e-3, "batch_size": batch_size, "epochs": epochs,
                    "seed": 42, "stage": "benchmark", "milestone_steps": []}, split["split_id"], len(data.y_train))
    tag = f"{device.type}-t{threads}-bs{batch_size}"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    summary = run_training(cfg, out_dir / tag / "run", out_dir / tag / "ckpt", data, device,
                           log=lambda message: print(f"  [{tag}] {message}", flush=True))
    wall = time.perf_counter() - t0
    result = {
        "device": device.type, "threads": threads, "batch_size": batch_size, "epochs": epochs,
        "steps_per_epoch": summary["steps_per_epoch"],
        "train_s_per_epoch": summary["mean_epoch_train_time_s"],
        "eval_s_per_evaluation": summary["eval_time_s"] / (epochs + 1),
        "ms_per_step": 1000 * summary["mean_epoch_train_time_s"] / summary["steps_per_epoch"],
        "samples_per_s": len(data.y_train) / summary["mean_epoch_train_time_s"],
        "wall_s": wall,
        "val_acc": summary["final_val_acc"],
        "final_probe_loss": summary["final_probe_loss"],
        "peak_rss_mb_process": peak_rss_mb(),
    }
    if device.type == "mps":
        result["mps_driver_allocated_mb"] = torch.mps.driver_allocated_memory() / 1e6
    if device.type == "cuda":
        result["cuda_peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 1e6
        result["gpu"] = torch.cuda.get_device_name()
    return result


def project(results: list[dict], n_train: int) -> list[dict]:
    """Projected wall-clock time of the plan for each measured device / thread setting.

    Unmeasured batch sizes use a straight-line fit ms_per_step = a + b * batch_size.
    """
    groups: dict = {}
    for r in results:
        groups.setdefault((r["device"], r["threads"]), []).append(r)
    projections = []
    for (device, threads), rs in groups.items():
        xs, ys = [r["batch_size"] for r in rs], [r["ms_per_step"] for r in rs]
        if len(set(xs)) > 1:
            mx, my = statistics.fmean(xs), statistics.fmean(ys)
            b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
            a = my - b * mx
        else:
            a, b = 0.0, ys[0] / xs[0]
        eval_s = statistics.fmean(r["eval_s_per_evaluation"] for r in rs)
        rows = []
        for stage, batch_size, runs, epochs in PLAN:
            measured = next((r for r in rs if r["batch_size"] == batch_size), None)
            steps = math.ceil(n_train / batch_size)
            train_epoch = measured["train_s_per_epoch"] if measured else steps * max(a + b * batch_size, 0.01) / 1000
            per_run = epochs * train_epoch + (epochs + 1 + EVALS_PER_RUN_EXTRA) * eval_s
            rows.append({"stage": stage, "batch_size": batch_size, "runs": runs, "epochs": epochs,
                         "minutes_per_run": per_run / 60, "minutes": runs * per_run / 60,
                         "extrapolated": measured is None})
        projections.append({"device": device, "threads": threads, "rows": rows,
                            "core_minutes": sum(r["minutes"] for r in rows if r["stage"] in CORE_STAGES),
                            "all_minutes": sum(r["minutes"] for r in rows)})
    return projections


def to_markdown(report: dict) -> str:
    lines = [f"# Benchmark `{report['tag']}` ({report['created']})", "",
             f"Machine: {report['environment']['platform']}, torch {report['environment']['torch']}.",
             "Each measurement: RMSprop (beta2 = 0.99, lr 1e-3, seed 42) on the full 50,000-image training split.",
             "", "| device | threads | batch size | s / epoch (train) | ms / step | s / evaluation | val acc | peak memory |",
             "|---|---|---|---|---|---|---|---|"]
    for r in report["results"]:
        memory = (f"{r['mps_driver_allocated_mb']:.0f} MB MPS driver" if "mps_driver_allocated_mb" in r else
                  f"{r['cuda_peak_allocated_mb']:.0f} MB CUDA peak" if "cuda_peak_allocated_mb" in r else
                  f"{r['peak_rss_mb_process']:.0f} MB process RSS")
        lines.append(f"| {r['device']} | {r['threads']} | {r['batch_size']} | {r['train_s_per_epoch']:.1f} | "
                     f"{r['ms_per_step']:.2f} | {r['eval_s_per_evaluation']:.2f} | {r['val_acc']:.4f} | {memory} |")
    lines += ["", "## Projected wall-clock time of the plan (upper bounds of the run counts)", "",
              "| device | threads | core stages C+D+E | all stages incl. extensions |", "|---|---|---|---|"]
    for p in report["projections"]:
        lines.append(f"| {p['device']} | {p['threads']} | {p['core_minutes']:.0f} min | {p['all_minutes']:.0f} min |")
    if report.get("agreement"):
        lines += ["", "## CPU vs MPS agreement after the same training (same seed, same batches)", ""]
        for item in report["agreement"]:
            lines.append(f"- batch size {item['batch_size']}: |probe loss difference| = {item['abs_probe_loss_diff']:.2e}, "
                         f"validation accuracy {item['val_acc_cpu']:.4f} (CPU) vs {item['val_acc_mps']:.4f} (MPS)")
    lines += ["", "Batch size 8 (extension X2) is extrapolated from the measured batch sizes. These are",
              "planning estimates, not experiment results."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--devices", nargs="+", default=["cpu", "mps"])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[32, 128])
    parser.add_argument("--cpu-threads", nargs="+", type=int, default=None, help="thread counts to try on CPU")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--tag", default="local")
    parser.add_argument("--output-root", default=str(EXPERIMENTS_DIR))
    parser.add_argument("--summary-dir", default=str(RESULTS_DIR / "summaries"))
    args = parser.parse_args(argv)

    split = load_split()
    default_threads = torch.get_num_threads()
    out_dir = Path(args.output_root) / "benchmark" / f"{args.tag}-{time.strftime('%Y%m%d-%H%M%S')}"
    results = []
    for name in args.devices:
        try:
            device = resolve_device(name)
        except RuntimeError as exc:
            print(f"skipping {name}: {exc}")
            continue
        data = load_data(device)
        for threads in (args.cpu_threads or [default_threads]) if device.type == "cpu" else [default_threads]:
            torch.set_num_threads(threads)
            for batch_size in args.batch_sizes:
                results.append(measure(device, batch_size, args.epochs, out_dir, data, split, threads))
        torch.set_num_threads(default_threads)
        del data

    agreement = []
    for batch_size in args.batch_sizes:
        cpu = next((r for r in results if r["device"] == "cpu" and r["batch_size"] == batch_size
                    and r["threads"] == (args.cpu_threads or [default_threads])[0]), None)
        mps = next((r for r in results if r["device"] == "mps" and r["batch_size"] == batch_size), None)
        if cpu and mps:
            agreement.append({"batch_size": batch_size, "val_acc_cpu": cpu["val_acc"], "val_acc_mps": mps["val_acc"],
                              "abs_probe_loss_diff": abs(cpu["final_probe_loss"] - mps["final_probe_loss"])})
    report = {"created": utc_now(), "tag": args.tag, "environment": environment_info(torch.device("cpu")),
              "default_threads": default_threads, "results": results,
              "projections": project(results, split["sizes"]["train"]), "agreement": agreement, "plan": PLAN,
              "run_records": str(out_dir)}
    summary_dir = Path(args.summary_dir)
    write_json(summary_dir / f"benchmark_{args.tag}.json", report)
    (summary_dir / f"benchmark_{args.tag}.md").write_text(to_markdown(report))
    print(to_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
