import pytest

from src.experiment_runner import Runner, finalize, load_stage
from src.utils import CONFIGS_DIR, read_json, write_json


def test_run_id_ignores_stage_and_measurement_settings():
    base = {"optimizer": "rmsprop", "beta2": 0.99, "lr": 1e-3, "batch_size": 128, "seed": 42}
    a = finalize({**base, "stage": "C"}, "split", 50_000)
    b = finalize({**base, "stage": "D", "log_every": 5, "probe_size": 5000}, "split", 50_000)
    assert a["run_id"] == b["run_id"]
    assert finalize({**base, "beta2": 0.9}, "split", 50_000)["run_id"] != a["run_id"]
    assert finalize({**base, "seed": 123}, "split", 50_000)["run_id"] != a["run_id"]


def test_unused_hyperparameters_do_not_change_identity():
    sgd = {"optimizer": "sgd", "lr": 1e-2, "batch_size": 128, "seed": 42}
    assert finalize({**sgd, "beta2": 0.5}, "s", 50_000)["run_id"] == finalize(sgd, "s", 50_000)["run_id"]


def test_milestones_are_the_bs128_epoch_boundaries():
    c = finalize({"optimizer": "rmsprop", "beta2": 0.9, "lr": 1e-3, "batch_size": 32, "seed": 42}, "s", 50_000)
    assert c["milestone_steps"] == [391, 1955, 3910]


def planned(stage_file, root):
    runner = Runner(root, dry_run=True, quiet=True)
    pending = runner.run_stage(load_stage(CONFIGS_DIR / stage_file))
    return [c["run_id"] for c, _ in runner.plan], pending


def test_stage_files_expand_to_the_planned_runs(tmp_path):
    main, _ = planned("main_experiments.yaml", tmp_path)
    assert len(main) == len(set(main)) == 30
    sweep, _ = planned("learning_rate_sweep.yaml", tmp_path)
    assert len(sweep) == 18 and len(set(sweep) & set(main)) == 6  # the lr = 1e-3 runs are shared
    optimizers, pending = planned("optimizer_comparison.yaml", tmp_path)
    assert len(optimizers) == 12 and pending  # best_alpha cannot be chosen before Stage C exists
    assert len(set(optimizers) & set(main)) == 3
    for name in ("ext_x1_rq5_sweep.yaml", "ext_x2_small_batch.yaml", "ext_x4_schedules.yaml",
                 "ext_x5_matched_updates.yaml"):
        ids, _ = planned(name, tmp_path)
        assert len(ids) == len(set(ids)) > 0


def fake_summary(runner, cfg, best_val_acc, status="completed"):
    c = runner.finalize(cfg)
    write_json(runner.runs_dir / c["run_id"] / "summary.json",
               {"run_id": c["run_id"], "status": status, "best_val_acc": best_val_acc})
    return c


def test_best_alpha_selection_rule(tmp_path):
    runner = Runner(tmp_path, dry_run=False, quiet=True, device="cpu")
    spec = load_stage(CONFIGS_DIR / "optimizer_comparison.yaml")["selections"]["best_alpha"]
    accs = {0.8: 0.88, 0.9: 0.90, 0.95: 0.905, 0.99: 0.89, 0.999: 0.95}
    for beta2, acc in accs.items():
        for seed in spec["seeds"]:
            status = "diverged" if (beta2 == 0.999 and seed == 123) else "completed"
            fake_summary(runner, {**spec["where"], "beta2": beta2, "seed": seed}, acc, status)
    assert runner.select_best_mean("best_alpha", spec) == 0.95  # 0.999 is excluded (one seed diverged)
    recorded = read_json(tmp_path / "selections.json")["best_alpha"]
    assert recorded["selected"] == 0.95 and len(recorded["candidates"]) == 5


def test_tuned_lr_extends_the_grid_at_an_edge(tmp_path, monkeypatch):
    runner = Runner(tmp_path, dry_run=False, quiet=True, device="cpu")
    accs = {1e-4: 0.70, 1e-3: 0.80, 1e-2: 0.85, 1e-1: 0.83}
    trained = []

    def fake_train(c):
        trained.append((c["lr"], c["seed"]))
        write_json(runner.runs_dir / c["run_id"] / "summary.json",
                   {"run_id": c["run_id"], "status": "completed", "best_val_acc": accs[c["lr"]] - 0.001 * (c["seed"] != 42)})

    monkeypatch.setattr(runner, "train", fake_train)
    stage = {"stage": "t", "base": {"epochs": 10, "batch_size": 128},
             "procedure": {"lr_grid": [1e-4, 1e-3, 1e-2], "tuning_seed": 42, "final_seeds": [42, 123, 2026],
                           "extend_edge": True, "arms": [{"optimizer": "sgd", "momentum": 0.0}]}}
    assert runner.run_stage(stage) == []
    assert (0.1, 42) in trained, "the best grid value was on the edge, so x10 must be tried"
    selection = read_json(tmp_path / "selections.json")["tuned_lr:sgd_m-0_bs128"]
    assert selection["selected"] == 0.01
    assert {(0.01, 123), (0.01, 2026)} <= set(trained)


def test_runner_trains_once_and_then_skips(tmp_path):
    stage = {"stage": "tiny", "base": {"epochs": 1, "train_subset": 1000, "probe_size": 200, "milestone_steps": []},
             "grid": {"optimizer": ["rmsprop"], "beta2": [0.9, 0.99], "batch_size": [100], "lr": [0.001], "seed": [42]}}
    first = Runner(tmp_path, device="cpu", quiet=True)
    first.run_stage(stage)
    assert first.counts["completed"] == 2
    second = Runner(tmp_path, device="cpu", quiet=True)
    second.run_stage(stage)
    assert second.counts["skipped"] == 2 and second.counts["completed"] == 0
    assert (tmp_path / "runner_log.txt").exists()


@pytest.mark.parametrize("bad", [{"optimizer": "rmsprop"}, {"optimizer": "nadam", "beta2": 0.9}])
def test_invalid_configs_are_rejected(bad):
    with pytest.raises((ValueError, KeyError)):
        finalize({"lr": 1e-3, "batch_size": 32, "seed": 1, **bad}, "s", 50_000)
