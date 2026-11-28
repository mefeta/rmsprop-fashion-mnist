"""Train one configuration and record everything the analysis needs.

Files written to run_dir:
  config.json   resolved configuration, run id, config hash, hash of the initial weights
  env.json      software and hardware of every session that worked on the run
  metrics.csv   one row per evaluation: kind "epoch" (epoch 0 = before any update) or "milestone"
                (evaluation after a fixed number of updates, the same for every batch size)
  steps.csv     every `log_every` updates: mini-batch loss, gradient norm, learning rate
  summary.json  status, best and final metrics, stability indicators, timings
  log.txt       human-readable log (written by the experiment runner)
Checkpoints in ckpt_dir:
  last.pt       full resume state (model, optimizer, batch order, records). Deleted once the run completes.
  best.pt       weights at the best validation accuracy (used for model selection and the demo)
  final.pt      weights after the last epoch
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data import EpochBatcher, FashionMNISTData
from src.metrics import (all_finite, evaluate, global_grad_norm, global_param_norm, probe_metrics,
                         stability_indicators)
from src.model import build_model, parameter_hash
from src.optimizers import build_optimizer, learning_rate
from src.utils import (configure_numerics, environment_info, read_csv, read_json, synchronize, utc_now,
                       write_csv, write_json)

METRIC_COLUMNS = ["kind", "epoch", "step", "lr", "train_loss", "train_acc", "probe_loss", "probe_acc",
                  "probe_grad_norm", "val_loss", "val_acc", "param_norm", "train_time_s", "eval_time_s",
                  "nonfinite"]
STEP_COLUMNS = ["step", "epoch", "batch_loss", "grad_norm", "lr"]
FINAL_STATUSES = ("completed", "diverged")


def evaluation_row(kind: str, epoch, step: int, lr: float, model, data: FashionMNISTData) -> dict:
    """Validation loss/accuracy, probe loss/accuracy/full-gradient norm and the weight norm."""
    val = evaluate(model, data.x_val, data.y_val)
    probe = probe_metrics(model, data.x_probe, data.y_probe)
    row = {"kind": kind, "epoch": epoch, "step": step, "lr": lr,
           "probe_loss": probe["loss"], "probe_acc": probe["acc"], "probe_grad_norm": probe["grad_norm"],
           "val_loss": val["loss"], "val_acc": val["acc"], "param_norm": global_param_norm(model)}
    finite = all(math.isfinite(row[k]) for k in ("probe_loss", "probe_grad_norm", "val_loss", "param_norm"))
    row["nonfinite"] = not (finite and all_finite(model))
    return row


def _read_step_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for raw in read_csv(path):
        rows.append({"step": int(raw["step"]), "epoch": int(raw["epoch"]), "batch_loss": float(raw["batch_loss"]),
                     "grad_norm": float(raw["grad_norm"]), "lr": float(raw["lr"])})
    return rows


def _save_atomic(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run_training(cfg: dict, run_dir, ckpt_dir, data: FashionMNISTData, device: torch.device,
                 log=print, max_epochs_this_session: int | None = None) -> dict:
    """Train `cfg` (a finalized config from src.experiment_runner) and return its summary.

    If ckpt_dir/last.pt exists, training resumes exactly where it stopped: model weights,
    optimizer state, the batch-order generator and all records are restored.
    `max_epochs_this_session` stops early on purpose (used by the resume test).
    """
    run_dir, ckpt_dir = Path(run_dir), Path(ckpt_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    configure_numerics(device)

    n_train = len(data.y_train)
    batch_size, epochs = cfg["batch_size"], cfg["epochs"]
    steps_per_epoch = math.ceil(n_train / batch_size)
    milestones = set(cfg.get("milestone_steps") or [])
    log_every = int(cfg.get("log_every") or 10)

    # Same seed -> same initial weights (built on CPU) and the same batch order for every optimizer.
    model = build_model(cfg["seed"])
    init_hash = parameter_hash(model)
    model.to(device)
    optimizer = build_optimizer(cfg, model.parameters())
    batcher = EpochBatcher(n_train, batch_size, seed=cfg["seed"] + 1, device=device)

    env = read_json(run_dir / "env.json") if (run_dir / "env.json").exists() else {"sessions": []}
    env["sessions"].append(environment_info(device))
    write_json(run_dir / "env.json", env)
    write_json(run_dir / "config.json", {**cfg, "init_hash": init_hash, "n_train": n_train,
                                         "steps_per_epoch": steps_per_epoch})

    last_path = ckpt_dir / "last.pt"
    state = None
    if last_path.exists():
        try:
            state = torch.load(last_path, map_location="cpu", weights_only=True)
        except Exception as exc:  # e.g. a half-written file after a Colab disconnect: keep it, start again
            aside = last_path.with_name(f"last.pt.unreadable-{int(time.time())}")
            os.replace(last_path, aside)
            log(f"could not read {last_path.name} ({exc!r}); moved it to {aside.name} and restarted the run")
    if state is not None:
        if state["config_hash"] != cfg["config_hash"]:
            raise RuntimeError(f"{last_path} belongs to a different configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        batcher.load_state_dict(state["batcher"])
        start_epoch, step, best_val_acc = state["epoch"], state["step"], state["best_val_acc"]
        metric_rows, timing, started = state["metric_rows"], state["timing"], state["started"]
        # Rows logged after the checkpoint belong to an epoch that will be repeated.
        step_rows = [r for r in _read_step_rows(run_dir / "steps.csv") if r["step"] < step]
        log(f"resuming after epoch {start_epoch} (step {step})")
    else:
        start_epoch, step, best_val_acc = 0, 0, -1.0
        timing, started, step_rows = {"train_s": 0.0, "eval_s": 0.0}, utc_now(), []
        t0 = time.perf_counter()
        metric_rows = [evaluation_row("epoch", 0, 0, learning_rate(cfg["schedule"], cfg["lr"], 0, 1), model, data)]
        timing["eval_s"] += time.perf_counter() - t0
        write_csv(run_dir / "metrics.csv", metric_rows, METRIC_COLUMNS)
        write_csv(run_dir / "steps.csv", step_rows, STEP_COLUMNS)

    status, failure_reason, diverged_at = "incomplete", None, None
    epochs_this_session = 0
    for epoch in range(start_epoch, epochs):
        if max_epochs_this_session is not None and epochs_this_session >= max_epochs_this_session:
            break
        model.train()
        epoch_start, milestone_eval_s = time.perf_counter(), 0.0
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), dtype=torch.long, device=device)
        new_step_rows, lr = [], cfg["lr"]
        for idx in batcher.epoch():
            lr = learning_rate(cfg["schedule"], cfg["lr"], epoch, step + 1)
            for group in optimizer.param_groups:
                group["lr"] = lr
            xb, yb = data.x_train[idx], data.y_train[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            if step % log_every == 0:
                batch_loss, grad_norm = loss.item(), global_grad_norm(model)
                new_step_rows.append({"step": step, "epoch": epoch + 1, "batch_loss": batch_loss,
                                      "grad_norm": grad_norm, "lr": lr})
                if not (math.isfinite(batch_loss) and math.isfinite(grad_norm)):
                    status, diverged_at = "diverged", step
                    failure_reason = f"non-finite mini-batch loss or gradient at step {step} (epoch {epoch + 1})"
                    break
            optimizer.step()
            step += 1
            loss_sum += loss.detach() * len(yb)
            correct += (logits.detach().argmax(dim=1) == yb).sum()
            if step in milestones:
                synchronize(device)
                t0 = time.perf_counter()
                metric_rows.append(evaluation_row("milestone", round(step / steps_per_epoch, 4), step, lr, model, data))
                model.train()
                milestone_eval_s += time.perf_counter() - t0
        synchronize(device)
        train_s = time.perf_counter() - epoch_start - milestone_eval_s
        timing["train_s"] += train_s
        timing["eval_s"] += milestone_eval_s
        step_rows.extend(new_step_rows)
        if status == "diverged":
            break

        t0 = time.perf_counter()
        row = evaluation_row("epoch", epoch + 1, step, lr, model, data)
        row["train_loss"] = loss_sum.item() / n_train
        row["train_acc"] = correct.item() / n_train
        row["train_time_s"] = train_s
        row["eval_time_s"] = time.perf_counter() - t0
        timing["eval_s"] += row["eval_time_s"]
        metric_rows.append(row)
        epochs_this_session += 1
        if row["nonfinite"] or not math.isfinite(row["train_loss"]):
            status, diverged_at = "diverged", step
            failure_reason = f"non-finite values at the end of epoch {epoch + 1}"
            break
        if row["val_acc"] > best_val_acc:
            best_val_acc = row["val_acc"]
            _save_atomic({"model": model.state_dict(), "epoch": epoch + 1, "step": step,
                          "val_acc": best_val_acc, "run_id": cfg["run_id"]}, ckpt_dir / "best.pt")
        write_csv(run_dir / "metrics.csv", metric_rows, METRIC_COLUMNS)
        write_csv(run_dir / "steps.csv", step_rows, STEP_COLUMNS)
        _save_atomic({"config_hash": cfg["config_hash"], "model": model.state_dict(),
                      "optimizer": optimizer.state_dict(), "batcher": batcher.state_dict(),
                      "epoch": epoch + 1, "step": step, "best_val_acc": best_val_acc,
                      "metric_rows": metric_rows, "timing": timing, "started": started}, last_path)
        write_json(run_dir / "summary.json", build_summary(cfg, "incomplete", None, None, metric_rows, step_rows,
                                                           timing, started, init_hash, steps_per_epoch, step, device))
        log(f"epoch {epoch + 1}/{epochs}  step {step}  lr {lr:.3g}  train_loss {row['train_loss']:.4f}  "
            f"val_acc {row['val_acc']:.4f}  probe_grad_norm {row['probe_grad_norm']:.3g}  "
            f"({train_s:.1f}s train, {row['eval_time_s']:.1f}s eval)")
    else:
        status = "completed"

    write_csv(run_dir / "metrics.csv", metric_rows, METRIC_COLUMNS)
    write_csv(run_dir / "steps.csv", step_rows, STEP_COLUMNS)
    if status == "completed":
        _save_atomic({"model": model.state_dict(), "epoch": epochs, "step": step, "run_id": cfg["run_id"]},
                     ckpt_dir / "final.pt")
        last_path.unlink(missing_ok=True)
    summary = build_summary(cfg, status, failure_reason, diverged_at, metric_rows, step_rows, timing, started,
                            init_hash, steps_per_epoch, step, device)
    write_json(run_dir / "summary.json", summary)
    if status == "diverged":
        log(f"DIVERGED: {failure_reason}")
    return summary


def build_summary(cfg, status, failure_reason, diverged_at, metric_rows, step_rows, timing, started,
                  init_hash, steps_per_epoch, step, device) -> dict:
    epoch_rows = [r for r in metric_rows if r["kind"] == "epoch"]
    trained = epoch_rows[1:]
    best = max(trained, key=lambda r: r["val_acc"]) if trained else None
    final = trained[-1] if trained else None
    summary = {
        "run_id": cfg["run_id"],
        "status": status,
        "failure_reason": failure_reason,
        "diverged_at_step": diverged_at,
        "config_hash": cfg["config_hash"],
        "init_hash": init_hash,
        "split_id": cfg["split_id"],
        "first_requested_by_stage": cfg.get("stage"),
        "optimizer": cfg["optimizer"],
        "beta1": cfg.get("beta1"),
        "beta2": cfg.get("beta2"),
        "momentum": cfg.get("momentum"),
        "batch_size": cfg["batch_size"],
        "lr": cfg["lr"],
        "schedule": cfg["schedule"],
        "epochs": cfg["epochs"],
        "seed": cfg["seed"],
        "train_subset": cfg.get("train_subset"),
        "device": str(device),
        "epochs_completed": len(trained),
        "steps": step,
        "steps_per_epoch": steps_per_epoch,
        "best_val_acc": best["val_acc"] if best else None,
        "best_epoch": best["epoch"] if best else None,
        "final_val_acc": final["val_acc"] if final else None,
        "final_val_loss": final["val_loss"] if final else None,
        "final_train_loss": final["train_loss"] if final else None,
        "final_train_acc": final["train_acc"] if final else None,
        "initial_probe_loss": epoch_rows[0]["probe_loss"],
        "final_probe_loss": final["probe_loss"] if final else None,
        "final_probe_acc": final["probe_acc"] if final else None,
        "initial_probe_grad_norm": epoch_rows[0]["probe_grad_norm"],
        "final_probe_grad_norm": final["probe_grad_norm"] if final else None,
        **stability_indicators(metric_rows, step_rows),
        "train_time_s": timing["train_s"],
        "eval_time_s": timing["eval_s"],
        "mean_epoch_train_time_s": timing["train_s"] / max(1, len(trained)),
        "started": started,
        "finished": utc_now() if status in FINAL_STATUSES else None,
    }
    return summary
