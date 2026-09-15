"""Small deterministic checks for the persistent B_choice mechanism."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/scripts"))
from run_persistent_choice_trace_comparison import (
    apply_history_input, apply_a_control, boundaries, update_trace,
)


def test_direction_state_is_zero_sum_and_uncrossed_resets():
    h = update_trace(np.zeros(4), 2, .75, True)
    assert np.isclose(h.sum(), 0.0)
    assert np.allclose(update_trace(h, None, .75, False), 0.0)


def test_beta_zero_leaves_input_unchanged():
    x = np.arange(40, dtype=np.float32).reshape(10, 4)
    y, delta = apply_history_input(x, np.array([.75, -.25, -.25, -.25]), 0.0)
    assert np.array_equal(y, x)
    assert np.array_equal(delta, np.zeros_like(delta))


def test_input_change_is_channel_zero_sum_and_bound_scales_with_beta():
    x = np.tile(np.arange(4, dtype=np.float32), (10, 1))
    y, delta = apply_history_input(x, np.array([.75, -.25, -.25, -.25]), .08)
    assert np.allclose(delta.sum(axis=1), 0.0)
    assert np.max(np.abs(delta)) <= .08 * max(np.ptp(x, axis=1).mean(), 1e-3) + 1e-7
    assert y.shape == x.shape


def test_a_control_changes_rt_only():
    d = pd.DataFrame({
        "user_id": ["a", "a", "a"], "nth_play": [1, 1, 1],
        "trial": [1, 2, 3], "congruency": [0, 1, 0],
        "pred_choice": [1, 1, 2], "crossed": [True, True, True],
        "pred_rt": [.5, .6, .7], "decision_time": [.3, .4, .5],
        "nondecision_time": [.2, .2, .2], "is_training": [True, True, False],
    })
    out = apply_a_control(d, training_mask=d.is_training.to_numpy(bool))
    assert np.array_equal(out.pred_choice, d.pred_choice)
    assert np.array_equal(out.crossed, d.crossed)
    assert np.array_equal(out.decision_time, d.decision_time)
    assert np.array_equal(out.nondecision_time, d.nondecision_time)
    assert not np.array_equal(out.pred_rt, d.pred_rt)


def test_boundaries_include_trial_gap_and_session_change():
    d = pd.DataFrame({
        "user_id": ["a", "a", "a", "a"], "nth_play": [1, 1, 1, 2],
        "trial": [1, 2, 4, 1],
    })
    assert boundaries(d).tolist() == [True, False, True, True]
