import numpy as np
import pandas as pd
import pytest

from src.analysis import KeyNumbers, aggregate, candidates_for_selection, outcome, paired_difference


def runs(values, status=None, **fields):
    rows = []
    for i, (seed, value) in enumerate(zip((42, 123, 2026), values)):
        rows.append({"seed": seed, "best_val_acc": value, "status": (status or ["completed"] * 3)[i],
                     "unstable": False, **fields})
    return pd.DataFrame(rows)


def test_aggregate_uses_sample_sd_over_completed_seeds():
    df = runs([0.90, 0.91, 0.95], status=["completed", "completed", "diverged"], config_key="a")
    out = aggregate(df, ["config_key"], ["best_val_acc"]).iloc[0]
    assert out["n_completed"] == 2 and out["n_diverged"] == 1
    assert out["best_val_acc_mean"] == pytest.approx(0.905)
    assert out["best_val_acc_sd"] == pytest.approx(np.std([0.90, 0.91], ddof=1))


def test_paired_difference_consistency_rule():
    a, b = runs([0.91, 0.92, 0.93]), runs([0.90, 0.90, 0.92])
    assert paired_difference(a, b, "best_val_acc")["consistent"] is True
    c = runs([0.89, 0.95, 0.95])
    result = paired_difference(c, b, "best_val_acc")
    assert result["consistent"] is False and result["direction"] == "mixed"


def test_outcome_categories_follow_the_preregistered_order():
    assert outcome({"status": "diverged", "unstable": True}) == "diverged"
    assert outcome({"status": "completed", "unstable": True, "epochs_to_val_85": 1}) == "unstable"
    assert outcome({"status": "completed", "unstable": False, "epochs_to_val_85": None}) == "did not reach 85%"
    assert outcome({"status": "completed", "unstable": False, "epochs_to_val_85": 2}) == "normal"


def test_selection_needs_three_completed_seeds_and_breaks_ties_by_sd():
    df = pd.concat([
        runs([0.92, 0.92, 0.92], config_key="steady", epochs=10, train_subset=None),
        runs([0.90, 0.92, 0.94], config_key="noisy", epochs=10, train_subset=None),
        runs([0.99, 0.99, 0.99], status=["completed", "completed", "diverged"], config_key="diverged",
             epochs=10, train_subset=None),
        runs([0.99, 0.99, 0.99], config_key="forty", epochs=40, train_subset=None),
    ])
    ranked = candidates_for_selection(df)
    assert list(ranked["config_key"])[:2] == ["steady", "noisy"]  # equal means, lower SD first
    assert "diverged" not in set(ranked["config_key"]) and "forty" not in set(ranked["config_key"])


def test_key_numbers_reject_unsafe_keys():
    keys = KeyNumbers()
    keys.add("C-bs128-b0.99-bestval", "91.00 ± 0.10")
    with pytest.raises(ValueError):
        keys.add("bad key", "1")
