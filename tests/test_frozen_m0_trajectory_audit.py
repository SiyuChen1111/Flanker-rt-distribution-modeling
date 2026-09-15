from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).parents[1] / "code/scripts/run_frozen_m0_h1_h6_and_trajectory_audit.py"
SPEC = importlib.util.spec_from_file_location("m0_audit", SCRIPT)
m0 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(m0)


def test_trajectory_classifies_wrong_entry_then_correction() -> None:
    frame = pd.DataFrame({
        "row_index": [1], "analysis_group": ["young_20_29"], "target_label": [0],
        "congruency": [1], "model_correct": [True], "decision_time": [.03], "threshold": [.12],
    })
    trajectory = np.array([[[.01, .02, 0, 0], [.03, .05, 0, 0], [.08, .06, 0, 0], [.14, .07, 0, 0]]])
    trial, summary = m0.trajectory_diagnostics(frame, trajectory)
    assert trial.iloc[0]["first_leader_wrong"]
    assert trial.iloc[0]["trajectory_class"] == "WRONG-ENTRY -> CORRECTED"
    assert summary.loc[summary["scope"].eq("incongruent"), "pC_final_correct_given_first_wrong"].iloc[0] == 1.0
