import pytest
import torch

from conftest import CPU, make_cfg
from src.train import run_training
from src.utils import read_csv

TIMING = ("train_time_s", "eval_time_s")


def train(tmp_path, data, name="run", **overrides):
    cfg = make_cfg(data, **overrides)
    summary = run_training(cfg, tmp_path / name, tmp_path / f"{name}_ckpt", data, CPU, log=lambda m: None)
    return cfg, summary


def without_timing(rows):
    return [{k: v for k, v in row.items() if k not in TIMING} for row in rows]


def test_short_run_writes_all_records(tmp_path, small_data):
    _, summary = train(tmp_path, small_data)
    run = tmp_path / "run"
    for name in ("config.json", "env.json", "metrics.csv", "steps.csv", "summary.json"):
        assert (run / name).exists(), name
    assert summary["status"] == "completed" and summary["steps"] == 20
    metric_rows = read_csv(run / "metrics.csv")
    assert [int(r["epoch"]) for r in metric_rows if r["kind"] == "epoch"] == [0, 1, 2]
    assert [int(r["step"]) for r in metric_rows if r["kind"] == "milestone"] == [5]
    assert [int(r["step"]) for r in read_csv(run / "steps.csv")] == list(range(0, 20, 2))
    assert (tmp_path / "run_ckpt" / "best.pt").exists() and (tmp_path / "run_ckpt" / "final.pt").exists()
    assert not (tmp_path / "run_ckpt" / "last.pt").exists()
    assert summary["final_probe_loss"] < summary["initial_probe_loss"]


def test_resume_gives_exactly_the_same_run(tmp_path, small_data):
    _, full = train(tmp_path, small_data, name="full", epochs=3)
    cfg = make_cfg(small_data, epochs=3)
    partial = run_training(cfg, tmp_path / "res", tmp_path / "res_ckpt", small_data, CPU, log=lambda m: None,
                           max_epochs_this_session=1)
    assert partial["status"] == "incomplete" and (tmp_path / "res_ckpt" / "last.pt").exists()
    resumed = run_training(cfg, tmp_path / "res", tmp_path / "res_ckpt", small_data, CPU, log=lambda m: None)
    assert resumed["status"] == "completed"
    assert without_timing(read_csv(tmp_path / "full" / "metrics.csv")) == \
        without_timing(read_csv(tmp_path / "res" / "metrics.csv"))
    assert read_csv(tmp_path / "full" / "steps.csv") == read_csv(tmp_path / "res" / "steps.csv")
    final_a = torch.load(tmp_path / "full_ckpt" / "final.pt", weights_only=True)["model"]
    final_b = torch.load(tmp_path / "res_ckpt" / "final.pt", weights_only=True)["model"]
    assert all(torch.equal(final_a[k], final_b[k]) for k in final_a)


def test_same_seed_gives_identical_results(tmp_path, small_data):
    train(tmp_path, small_data, name="a", epochs=1)
    train(tmp_path, small_data, name="b", epochs=1)
    assert without_timing(read_csv(tmp_path / "a" / "metrics.csv")) == \
        without_timing(read_csv(tmp_path / "b" / "metrics.csv"))
    assert read_csv(tmp_path / "a" / "steps.csv") == read_csv(tmp_path / "b" / "steps.csv")


def test_optimizers_start_from_the_same_weights_and_batches(tmp_path, small_data):
    _, rmsprop = train(tmp_path, small_data, name="rmsprop", optimizer="rmsprop", epochs=1)
    _, adam = train(tmp_path, small_data, name="adam", optimizer="adam", epochs=1)
    _, other_seed = train(tmp_path, small_data, name="seed123", optimizer="rmsprop", epochs=1, seed=123)
    assert rmsprop["init_hash"] == adam["init_hash"] != other_seed["init_hash"]
    # Same weights and the same first mini-batch -> the same loss before the first update.
    first = lambda name: read_csv(tmp_path / name / "steps.csv")[0]["batch_loss"]  # noqa: E731
    assert first("rmsprop") == first("adam") != first("seed123")


def test_divergence_is_detected_and_recorded(tmp_path, small_data):
    _, summary = train(tmp_path, small_data, optimizer="sgd", lr=1e30, log_every=1, epochs=2)
    assert summary["status"] == "diverged"
    assert summary["diverged_at_step"] is not None and "non-finite" in summary["failure_reason"]


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_mps_training_matches_cpu_closely(tmp_path):
    from src.data import load_data
    mps = torch.device("mps")
    data_mps = load_data(mps, train_subset=1000, probe_size=200)
    data_cpu = load_data(CPU, train_subset=1000, probe_size=200)
    cfg = make_cfg(data_cpu, epochs=1)
    on_mps = run_training(cfg, tmp_path / "mps", tmp_path / "mps_ckpt", data_mps, mps, log=lambda m: None)
    on_cpu = run_training(cfg, tmp_path / "cpu", tmp_path / "cpu_ckpt", data_cpu, CPU, log=lambda m: None)
    assert on_mps["status"] == "completed" and on_mps["init_hash"] == on_cpu["init_hash"]
    assert on_mps["final_probe_loss"] == pytest.approx(on_cpu["final_probe_loss"], abs=1e-3)
