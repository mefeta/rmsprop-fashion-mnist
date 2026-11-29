"""Tests of the reproduction analysis (src/reproduction.py) and of the copied Colab records."""
import hashlib
import json

import pytest

from src import reproduction as rep


def test_threshold_rule_on_the_papers_table2():
    # Applied to the paper's own Table 2, the rule gives the paper's reading: 0.99, 0.95, 0.9.
    expected = {8: 0.99, 16: 0.95, 32: 0.9}
    for bs, want in expected.items():
        row = {b: v[0] for b, v in rep.PAPER_TABLE2[bs].items() if b != "sgd"}
        assert rep.threshold(row) == want


def test_threshold_uses_90_percent_of_the_best():
    assert rep.threshold({0.9: 80.0, 0.95: 90.0, 0.99: 100.0}) == 0.95
    assert rep.threshold({0.9: 89.99, 0.99: 100.0}) == 0.99


def test_verdict_follows_the_registered_scoring():
    c10 = {8: 0.95, 16: 0.95, 32: 0.9}
    assert rep.verdict(c10, {8: 0.99, 16: 0.99, 32: 0.95}) == "holds"
    assert rep.verdict(c10, {8: 0.99, 16: 0.95, 32: 0.9}) == "partly"
    assert rep.verdict(c10, c10) == "fails"
    assert rep.verdict(c10, {8: 0.999, 16: 0.9, 32: 0.9}) == "fails"   # higher once, lower once


def test_half_written_last_line_is_ignored(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps({"epoch": 1}) + "\n" + '{"epoch": 2, "train')
    assert rep.read_rows(path) == [{"epoch": 1}]


def test_manifest_matches_the_copied_files():
    manifest = json.loads((rep.REPRO_DIR / "MANIFEST.json").read_text())
    assert manifest["files"], "empty manifest"
    for rel, digest in manifest["files"].items():
        assert hashlib.sha256((rep.REPRO_DIR / rel).read_bytes()).hexdigest() == digest, rel
    for rel, digest in manifest["training_code"]["files"].items():   # src/cifar/: the code that trained the runs
        assert hashlib.sha256((rep.PROJECT_ROOT / rel).read_bytes()).hexdigest() == digest, rel


def test_records_load_completely():
    df = rep.load_runs()
    assert len(df) == 53
    assert not df["nan"].any()
    assert set(df.loc[df["optimizer"] == "sgd", "momentum"]) == {0.0, 0.9}
    finished = (df["epochs"] == 20) | (df["stop"] == "dead") | ((df["optimizer"] == "sgd") & (df["epochs"] == 10))
    assert finished.all(), df.loc[~finished, "run"].tolist()


@pytest.mark.parametrize("bs, paper", [(16, (95.41, 70.02)), (32, (97.92, 70.44))])
def test_table3_rmsprop_close_to_the_paper(bs, paper):
    df = rep.load_runs()
    part = df[(df["dataset"] == "cifar10") & (df["optimizer"] == "rmsprop") & (df["batch_size"] == bs) & (df["beta2"] == 0.99)]
    assert abs(part["train_acc_ep10"].mean() - paper[0]) < 1.0
    assert abs(part["test_acc_ep10"].mean() - paper[1]) < 1.0
