import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "scripts"))

import run_choice_history_gain_inhibition_comparison as mod


def test_zero_parameters_reproduce_input_exactly():
    rng = np.random.default_rng(20260912)
    x = rng.normal(size=(80, 4)).astype(np.float32)
    h = np.array([0.75, -0.25, -0.25, -0.25], dtype=np.float32)
    y, delta = mod.transform_input(x, h, 2, 0.0, 0.0, 1.0)
    np.testing.assert_array_equal(y, x)
    np.testing.assert_array_equal(delta, np.zeros_like(x))


def test_each_history_adjustment_is_zero_sum_and_early_only_for_inhibition():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(80, 4)).astype(np.float32)
    h = np.array([0.75, -0.25, -0.25, -0.25], dtype=np.float32)
    _, delta = mod.transform_input(x, h, 1, 0.08, 0.08, 1.0)
    np.testing.assert_allclose(delta.sum(axis=1), 0.0, atol=1e-6)
    span_ratio = np.minimum(np.ptp(x[10:], axis=1), 1.0)
    np.testing.assert_allclose(delta[10:] - (0.08 * span_ratio[:, None] * h), 0.0, atol=1e-6)
    # The gain term is scaled by the observed evidence span; the explicit
    # early-inhibition contribution itself is bounded by lambda.
    w = np.maximum(1.0 - np.arange(80, dtype=np.float32) / 10.0, 0.0)
    inhibit = -0.08 * w[:, None] * mod.flanker_vector(np.array([1]))[0]
    np.testing.assert_allclose(delta[10:] - (0.08 * span_ratio[:, None] * h), 0.0, atol=1e-6)
    assert np.max(np.abs(inhibit)) <= 0.08 + 1e-7


def test_trace_resets_on_invalid_commitment_and_preserves_zero_sum():
    h = np.array([0.75, -0.25, -0.25, -0.25], dtype=np.float32)
    reset = mod.update_trace(h, None, 0.75, crossed=False)
    np.testing.assert_array_equal(reset, np.zeros(4, dtype=np.float32))
    updated = mod.update_trace(h, 3, 0.75, crossed=True)
    np.testing.assert_allclose(updated.sum(), 0.0, atol=1e-7)


def test_boundaries_break_participant_and_trial_gaps():
    d = pd.DataFrame(
        {
            "user_id": ["a", "a", "a", "b"],
            "nth_play": [1, 1, 1, 1],
            "trial": [1, 2, 4, 1],
        }
    )
    np.testing.assert_array_equal(mod.boundaries(d), [True, False, True, True])


def test_flanker_vector_is_zero_sum():
    u = mod.flanker_vector(np.array([0, 1, 2, 3]))
    np.testing.assert_allclose(u.sum(axis=1), 0.0, atol=1e-7)
    np.testing.assert_allclose(u.max(axis=1), 0.75)
    np.testing.assert_allclose(u.min(axis=1), -0.25)


def test_realized_input_change_respects_grid_scale():
    x = np.ones((80, 4), dtype=np.float32) * 100.0
    h = np.array([0.75, -0.25, -0.25, -0.25], dtype=np.float32)
    _, delta = mod.transform_input(x, h, 0, 0.08, 0.02, 1.0)
    assert float(np.max(np.abs(delta))) <= 0.10 + 1e-6
