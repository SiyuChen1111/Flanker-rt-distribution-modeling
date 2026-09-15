import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "code/scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_d0_choice_rule_harmonization_audit import analyze_h4_estimable, make_d0, outcome_proportions


def test_d0_changes_only_choice_at_frozen_readout_event():
    frame = pd.DataFrame(
        {
            "pred_choice": [0],
            "target_label": [0],
            "decision_time": [0.01],
            "readout_step": [1],
            "pred_rt": [0.51],
        }
    )
    trajectory = np.array([[[0.8, 0.2], [0.3, 0.9], [2.0, 0.1]]], dtype=np.float32)
    result = make_d0(frame, trajectory)
    assert int(result.loc[0, "legacy_pred_choice"]) == 0
    assert int(result.loc[0, "pred_choice"]) == 1
    assert float(result.loc[0, "decision_time"]) == 0.01
    assert float(result.loc[0, "pred_rt"]) == 0.51


def test_post_readout_states_cannot_change_d0_choice():
    frame = pd.DataFrame(
        {"pred_choice": [0], "target_label": [1], "decision_time": [0.0], "readout_step": [0], "pred_rt": [0.4]}
    )
    first = np.array([[[0.1, 0.9], [4.0, 0.0]]], dtype=np.float32)
    second = np.array([[[0.1, 0.9], [0.0, 9.0]]], dtype=np.float32)
    assert int(make_d0(frame, first).loc[0, "pred_choice"]) == 1
    assert int(make_d0(frame, second).loc[0, "pred_choice"]) == 1


def test_h4_excludes_participants_with_fewer_than_five_correct_trials_in_a_cell():
    data = pd.DataFrame(
        {
            "user_id": ["a"] * 12 + ["b"] * 10,
            "age_group": ["young"] * 22,
            "congruency": ["congruent"] * 6 + ["incongruent"] * 6 + ["congruent"] * 8 + ["incongruent"] * 2,
            "correct": [True] * 22,
            "rt_s": np.linspace(0.3, 0.8, 22),
        }
    )
    bins, metrics, eligibility = analyze_h4_estimable(data)
    assert set(metrics["user_id"]) == {"a"}
    assert len(bins) == 5
    assert not bool(eligibility.loc[eligibility["user_id"].eq("b"), "eligible_h4"].iloc[0])


def test_fast_slow_outcomes_are_reported_only_for_incongruent_trials():
    trial = pd.DataFrame(
        {
            "congruency": ["congruent", "incongruent"],
            "model_correct": [True, False],
            "first_leader_wrong": [False, True],
            "any_wrong_leader": [False, True],
            "rt_outcome_class": ["not_classified", "FAST ERROR"],
        }
    )
    summary = outcome_proportions(trial, "test")
    congruent = summary[summary["condition"].eq("congruent")].iloc[0]
    incongruent = summary[summary["condition"].eq("incongruent")].iloc[0]
    assert np.isnan(congruent["fast_error_proportion"])
    assert incongruent["fast_error_proportion"] == 1.0
