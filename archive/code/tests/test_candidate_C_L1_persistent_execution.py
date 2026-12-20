from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "code/scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_candidate_C_L1_persistent_execution import (
    ar_state,
    boundaries,
    calibrate_alpha,
    segment_indices,
    shuffled_state,
    sigmoid,
)


def test_alpha_calibration_is_exact_and_rho_free() -> None:
    for p_bar in (0.0025, 0.005, 0.01, 0.02, 0.04):
        for lam in (0.0, np.log(2.0), np.log(4.0)):
            alpha, expected = calibrate_alpha(p_bar, lam)
            assert np.isfinite(alpha)
            assert abs(expected - p_bar) < 1e-12


def test_state_resets_and_future_innovations_are_causal() -> None:
    frame = pd.DataFrame({
        "user_id": [1] * 5 + [1] * 3 + [2] * 3,
        "nth_play": [10] * 5 + [11] * 3 + [10] * 3,
        "trial": [1, 2, 3, 5, 6, 1, 2, 3, 1, 2, 3],
    })
    reset = boundaries(frame)
    assert reset.tolist() == [True, False, False, True, False, True, False, False, True, False, False]
    initial = np.arange(len(frame), dtype=float) + 10
    epsilon = np.linspace(-1, 1, len(frame))
    z = ar_state(reset, initial, epsilon, .75)
    assert np.array_equal(z[reset], initial[reset])
    changed = epsilon.copy(); changed[7:] = 1e6
    z_changed = ar_state(reset, initial, changed, .75)
    assert np.array_equal(z[:7], z_changed[:7])


def test_shuffle_preserves_each_segment_exactly() -> None:
    reset = np.array([True, False, False, True, False, True])
    z = np.array([1., 2., 3., 4., 5., 6.])
    ranks = np.array([.5, .1, .9, .8, .2, .3])
    shuffled = shuffled_state(z, ranks, reset)
    for idx in segment_indices(reset):
        assert np.array_equal(np.sort(shuffled[idx]), np.sort(z[idx]))


def test_logistic_mapping_is_finite_in_extreme_tails() -> None:
    p = sigmoid(np.array([-1000., 0., 1000.]))
    assert np.isfinite(p).all()
    assert p[0] == 0 and p[1] == .5 and p[2] == 1
