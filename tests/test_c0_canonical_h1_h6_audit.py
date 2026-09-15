import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "code/scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_c0_canonical_h1_h6_audit import trajectory_audit


def test_trajectory_audit_never_uses_postcommitment_recovery_as_choice():
    frame = pd.DataFrame(
        {
            "analysis_group": ["young_20_29"], "row_index": [1], "user_id": ["u"],
            "target_label": [0], "flanker_label": [1], "readout_step": [1], "pred_choice": [1],
            "decision_time": [.01], "pred_rt": [.41], "congruency": [1], "threshold": [.5],
        }
    )
    states = np.array([[[.1, .8], [.2, .9], [1.2, .1]]], dtype=np.float32)
    evidence = states.copy()
    result = trajectory_audit(frame, states, evidence).iloc[0]
    assert result["trajectory_class"] == "WRONG-COMMITMENT -> ERROR"
    assert bool(result["postcommit_target_recovery"])
    assert int(result["committed_winner"]) == 1
    assert np.isclose(result["wrong_state_peak_before_commitment"], 0.8)


def test_precommitment_wrong_entry_then_target_commitment_is_corrected():
    frame = pd.DataFrame(
        {
            "analysis_group": ["young_20_29"], "row_index": [1], "user_id": ["u"],
            "target_label": [0], "flanker_label": [1], "readout_step": [2], "pred_choice": [0],
            "decision_time": [.02], "pred_rt": [.42], "congruency": [1], "threshold": [.5],
        }
    )
    states = np.array([[[.1, .8], [.4, .6], [.9, .2]]], dtype=np.float32)
    result = trajectory_audit(frame, states, states).iloc[0]
    assert result["first_meaningful_leader_wrong"]
    assert result["trajectory_class"] == "WRONG-ENTRY -> PRE-COMMITMENT CORRECTED"
    assert not bool(result["postcommit_target_recovery"])
    assert np.isclose(result["wrong_state_peak_before_commitment"], 0.8)
