from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).parents[1] / "code/scripts/run_human_signature_audit.py"
SPEC = importlib.util.spec_from_file_location("human_audit", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(audit)


def test_ordered_bins_are_complete_balanced_and_stable_with_ties() -> None:
    values = np.array([3, 1, 1, 5, 2, 4, 4, 2, 6, 0, 7, 8])
    bins = audit.ordered_bins(values, 5)
    assert set(bins) == {1, 2, 3, 4, 5}
    counts = np.bincount(bins)[1:]
    assert counts.max() - counts.min() <= 1
    assert np.array_equal(bins, audit.ordered_bins(values, 5))


def test_clean_participant_applies_predefined_rules_and_reconciles() -> None:
    raw = pd.DataFrame(
        {
            "anon_id": [1] * 9,
            "nth_play": [1] * 9,
            "trial": list(range(1, 10)),
            "xpos": [100] * 9,
            "ypos": [100] * 9,
            "flanker_direction": ["L"] * 9,
            "response_direction": ["L", "L", "R", "X", None, "L", "L", "L", "L"],
            "response_time": [500, 510, 520, 500, 500, 249, 530, 540, 5000],
            "stimulus_layout": [0] * 9,
            "target_direction": ["L"] * 9,
        }
    )
    cleaned, report = audit.clean_participant(raw)
    assert report["missing_response_removed"] == 1
    assert report["invalid_response_removed"] == 1
    assert report["rt_below_250ms_or_nonfinite_removed"] == 1
    assert report["rt_10mad_outlier_removed"] == 1
    assert len(cleaned) == 5
    assert cleaned["correct"].tolist() == [True, True, False, True, True]
    assert cleaned["congruency"].astype(str).eq("congruent").all()


def test_repeat_consistency_counts_pair_categories() -> None:
    data = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 1],
            "age_group": pd.Categorical(["20-29"] * 4, audit.AGE_GROUPS, ordered=True),
            "target_direction": ["L"] * 4,
            "flanker_direction": ["L"] * 4,
            "stimulus_layout": [0] * 4,
            "xpos": [100] * 4,
            "ypos": [100] * 4,
            "response_direction": ["L", "L", "R", "U"],
            "correct": [True, True, False, False],
        }
    )
    summary, stimuli = audit.repeat_consistency(data)
    row = summary.iloc[0]
    assert len(stimuli) == 1
    assert row["total_pairs"] == 6
    assert row["same_response_pairs"] == 1
    assert row["inconsistent_pairs"] == 5
    assert row["correct_correct"] == 1
    assert row["correct_incorrect"] == 4
    assert row["incorrect_incorrect_different_response"] == 1


def test_h3_and_h4_bins_reconcile_to_raw_trials() -> None:
    rows = []
    for condition in ["congruent", "incongruent"]:
        for i in range(50):
            rows.append(
                {
                    "user_id": 1,
                    "age_group": "20-29",
                    "congruency": condition,
                    "correct": i % 7 != 0,
                    "rt_s": 0.4 + i * 0.01 + (0.05 if condition == "incongruent" else 0),
                }
            )
    data = pd.DataFrame(rows)
    rng = np.random.default_rng(1)
    _, _, h3_qc, _ = audit.analyze_h3(data, rng)
    _, _, h4_qc, _ = audit.analyze_h4(data, rng)
    assert h3_qc["valid"].all()
    assert h4_qc["valid"].all()


def test_serial_dependence_uses_only_consecutive_trials_within_game() -> None:
    data = pd.DataFrame({
        "user_id": [1] * 6, "age_group": ["20-29"] * 6,
        "nth_play": [1, 1, 1, 2, 2, 2], "trial": [1, 2, 4, 1, 2, 3],
        "correct": [True, False, True, True, True, False],
        "congruency": ["congruent", "incongruent", "congruent", "incongruent", "congruent", "incongruent"],
        "response_direction": ["L", "R", "U", "D", "D", "L"],
        "target_direction": ["L", "L", "U", "D", "D", "R"],
        "flanker_direction": ["L", "R", "U", "L", "D", "L"],
        "rt_s": [.5, .6, .7, .8, .9, 1.0],
    })
    cells, _, _ = audit.analyze_serial_dependence(data, np.random.default_rng(1))
    # Valid transitions are game 1: 1->2 and game 2: 1->2, 2->3.
    counts = cells[cells["factor"].eq("previous_accuracy")]["n_transitions"].sum()
    assert counts == 3
