"""Evaluation logic on synthetic data. The real test set is used only after the model selection is committed."""
import numpy as np
import pytest
import torch

from src import evaluate
from src.evaluate import confusion_matrix, evaluate_groups
from src.model import build_model
from src.utils import write_json


def fake_run(root, run_id, model, val_acc=0.5, seed=42):
    (root / "checkpoints" / run_id).mkdir(parents=True)
    torch.save({"model": model.state_dict(), "epoch": 3, "val_acc": val_acc, "run_id": run_id},
               root / "checkpoints" / run_id / "best.pt")
    write_json(root / "runs" / run_id / "summary.json", {"best_val_acc": val_acc, "seed": seed})


def test_evaluate_groups_matches_a_direct_computation(tmp_path):
    model = build_model(0).eval()
    fake_run(tmp_path, "run-a", model)
    x, y = torch.randn(30, 1, 28, 28), torch.randint(0, 10, (30,))
    selection = {"evaluate": [{"label": "g", "run_ids": ["run-a"]}], "demo_run_id": "run-a"}
    runs, groups, demo_logits = evaluate_groups(selection, x, y, tmp_path, torch.device("cpu"))
    with torch.no_grad():
        expected = (model(x).argmax(1) == y).float().mean().item()
    assert runs[0]["test_acc"] == pytest.approx(expected)
    assert groups[0]["n"] == 1 and groups[0]["test_acc_sd"] is None
    assert demo_logits.shape == (30, 10)


def test_checkpoint_must_match_its_summary(tmp_path):
    fake_run(tmp_path, "run-b", build_model(1), val_acc=0.5)
    write_json(tmp_path / "runs" / "run-b" / "summary.json", {"best_val_acc": 0.6, "seed": 42})
    selection = {"evaluate": [{"label": "g", "run_ids": ["run-b"]}]}
    with pytest.raises(RuntimeError):
        evaluate_groups(selection, torch.randn(4, 1, 28, 28), torch.zeros(4, dtype=torch.long), tmp_path,
                        torch.device("cpu"))


def test_confusion_matrix_counts():
    labels = np.array([0, 0, 1, 2, 2, 2])
    preds = np.array([0, 1, 1, 2, 0, 2])
    m = confusion_matrix(preds, labels, num_classes=3)
    assert m.tolist() == [[1, 1, 0], [0, 1, 0], [1, 0, 2]]
    assert m.sum() == len(labels)


def test_refuses_to_touch_the_test_set_before_the_selection_is_committed(tmp_path, monkeypatch):
    selection = tmp_path / "model_selection.json"
    write_json(selection, {"evaluate": [], "demo_run_id": None})
    monkeypatch.setattr(evaluate, "SELECTION_PATH", selection)
    monkeypatch.setattr(evaluate, "selection_commit", lambda path=None: None)
    monkeypatch.setattr(evaluate, "load_test_data", lambda *a, **k: pytest.fail("test set loaded"))
    with pytest.raises(SystemExit):
        evaluate.main([])
