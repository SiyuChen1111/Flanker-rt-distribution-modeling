"""Deterministic regression tests for the dual-timescale history model."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "scripts"))

import run_dual_state_outcome_history_model as mod


def _toy_trials() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["a"] * 5 + ["b"] * 2,
            "nth_play": [1, 1, 1, 1, 2, 1, 1],
            "trial": [1, 2, 4, 5, 1, 1, 2],
            "age_group": ["20-29"] * 7,
            "congruency": [0, 1, 1, 0, 1, 0, 1],
            "crossed": [True] * 7,
            "model_correct": [True, False, True, False, True, True, False],
            "pred_choice": [0, 1, 2, 3, 0, 1, 2],
            "commitment_step": [10, 11, 12, 13, 14, 15, 16],
            "pred_rt": [.40, .45, .50, .55, .60, .65, .70],
            "nondecision_time": [.20] * 7,
            "is_training": [True, True, True, False, False, True, False],
        }
    )


def test_eta_is_repeatable_zero_sum_and_one_direction_per_trial():
    eta = mod.make_eta(6, seed=2026091401)
    repeated = mod.make_eta(6, seed=2026091401)
    assert eta.shape == (6, 4)
    np.testing.assert_array_equal(eta, repeated)
    np.testing.assert_allclose(eta.sum(axis=1), 0.0, atol=5e-7)
    np.testing.assert_allclose(np.max(np.abs(eta), axis=1), 1.0, atol=1e-7)
    assert np.all(np.ptp(eta, axis=1) > 0)

    # A trial-level eta must broadcast as one fixed direction over WW time.
    x = np.tile(np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32), (20, 1))
    _, delta = mod.apply_slow_state_to_evidence(
        x, vulnerability=1.0, eta=eta[0], target_label=0, flanker_label=1,
        gamma=0.05, pi=0.0,
    )
    normalized = delta / np.ptp(x, axis=1)[:, None]
    np.testing.assert_allclose(
        normalized, np.repeat(normalized[[0]], len(normalized), axis=0), atol=1e-7
    )


def test_evidence_delta_is_zero_sum_and_bounded_by_declared_span():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(80, 4)).astype(np.float32)
    eta = mod.make_eta(1, seed=12)[0]
    y, delta = mod.apply_slow_state_to_evidence(
        x, vulnerability=1.0, eta=eta, target_label=0, flanker_label=2,
        gamma=0.10, pi=0.5,
    )
    np.testing.assert_allclose(y, x + delta, atol=1e-7)
    np.testing.assert_allclose(delta.sum(axis=1), 0.0, atol=1e-6)
    span = np.ptp(x, axis=1)
    assert np.all(np.max(np.abs(delta), axis=1) <= 0.10 * span + 1e-6)


def test_pure_flanker_term_is_zero_for_congruent_and_ends_at_100_ms():
    x = np.tile(np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32), (20, 1))
    eta = np.array([.75, -.25, -.25, -.25], dtype=np.float32)

    _, congruent_delta = mod.apply_slow_state_to_evidence(
        x, vulnerability=1.0, eta=eta, target_label=2, flanker_label=2,
        gamma=0.10, pi=1.0,
    )
    np.testing.assert_array_equal(congruent_delta, np.zeros_like(x))

    _, incongruent_delta = mod.apply_slow_state_to_evidence(
        x, vulnerability=1.0, eta=eta, target_label=0, flanker_label=2,
        gamma=0.10, pi=1.0,
    )
    assert incongruent_delta[0, 2] > 0
    assert incongruent_delta[0, 0] < 0
    np.testing.assert_allclose(incongruent_delta[10:], 0.0, atol=1e-7)


def test_discovery_cdf_is_frozen_and_uncertainty_is_monotone():
    discovery = np.array([.10, .20, .30, .40, .50])
    age = np.array(["20-29"] * 5)
    condition = np.array([0] * 5)
    mask = np.array([True, True, True, False, False])
    calibration = mod.fit_discovery_cdf(discovery, age, condition, mask)
    margins = np.array([.05, .15, .25, .45, .60])
    percentile = mod.ecdf_probability(margins, calibration)
    uncertainty = 1.0 - percentile

    assert np.all(np.diff(percentile) >= 0)
    assert np.all(np.diff(uncertainty) <= 0)
    assert np.all((percentile >= 0) & (percentile <= 1))

    # Validation values are never part of the fitted empirical CDF.
    changed_validation = margins * 1000
    np.testing.assert_array_equal(
        mod.ecdf_probability(margins, calibration),
        mod.ecdf_probability(
            margins,
            mod.fit_discovery_cdf(discovery, age, condition, mask),
        ),
    )
    assert not np.array_equal(
        mod.ecdf_probability(changed_validation, calibration), percentile
    )


def test_ecdf_uses_midranks_and_clips_outside_discovery_support():
    values = np.array([.10, .20, .20, .40])
    calibration = mod.fit_discovery_cdf(
        values, ["20-29"] * 4, [0] * 4, [True] * 4
    )
    probability = mod.ecdf_probability(
        np.array([-.10, .10, .20, .40, .90]), calibration
    )
    assert np.isclose(probability[0], 0.5 / len(values))
    assert np.isclose(probability[2], 0.5)
    assert np.isclose(probability[-1], 1.0 - 0.5 / len(values))
    assert np.all((probability >= 0.0) & (probability <= 1.0))


def test_difficulty_innovation_increases_as_commitment_margin_shrinks():
    values = np.linspace(.0, 1.0, 101)
    calibration = mod.fit_discovery_cdf(
        values, ["20-29"] * len(values), [0] * len(values), [True] * len(values)
    )
    innovation = mod.difficulty_innovation(
        np.array([.90, .50, .10]), calibration
    )
    assert np.all(np.isfinite(innovation))
    assert innovation[0] < innovation[1] < innovation[2]


def test_slow_state_reset_is_independent_of_previous_segment():
    a = mod.update_slow_state(100.0, innovation=0.5, rho=0.75, reset=True)
    b = mod.update_slow_state(-100.0, innovation=0.5, rho=0.75, reset=True)
    assert np.isclose(a, b)

    continued_a = mod.update_slow_state(1.0, innovation=0.5, rho=0.75, reset=False)
    continued_b = mod.update_slow_state(-1.0, innovation=0.5, rho=0.75, reset=False)
    assert not np.isclose(continued_a, continued_b)


def test_slow_state_update_is_used_on_the_next_trial_only():
    innovations = np.array([1.0, -0.5, 0.25])
    used = []
    state = 0.0
    for innovation in innovations:
        used.append(state)
        state = mod.update_slow_state(
            state, innovation=innovation, rho=0.75, reset=False
        )

    assert used[0] == 0.0
    assert np.isclose(
        used[1], mod.update_slow_state(0.0, rho=.75, innovation=1.0, reset=False)
    )
    assert not np.isclose(used[1], innovations[1])


def test_awareness_changes_only_rt_and_respects_segment_boundaries():
    frame = _toy_trials()
    signal = np.array([0., 1., .5, .25, .75, 0., 1.])
    out, state, _ = mod.apply_awareness_rt(
        frame, uncertainty=signal, rho_a=0.10, b_a=0.10,
        discovery_mask=frame.is_training.to_numpy(bool),
    )

    for column in ["pred_choice", "commitment_step", "crossed", "model_correct"]:
        np.testing.assert_array_equal(out[column], frame[column])
    assert not np.array_equal(out.pred_rt, frame.pred_rt)

    # Rows 0, 2, 4 and 5 start new segments. Their current RT cannot inherit
    # awareness from the preceding row.
    starts = np.array([0, 2, 4, 5])
    np.testing.assert_allclose(out.loc[starts, "awareness_state"], 0.0, atol=1e-12)


def test_internal_awareness_isolated_from_oracle_correctness():
    frame = _toy_trials()
    internal_signal = np.linspace(0.1, 0.7, len(frame))
    first, first_state, centers = mod.apply_awareness_rt(
        frame, uncertainty=internal_signal, rho_a=0.10, b_a=0.10,
        discovery_mask=frame.is_training.to_numpy(bool),
    )
    mutated = frame.copy()
    mutated["model_correct"] = ~mutated.model_correct
    second, second_state, _ = mod.apply_awareness_rt(
        mutated, uncertainty=internal_signal, rho_a=0.10, b_a=0.10,
        discovery_mask=mutated.is_training.to_numpy(bool), centers=centers,
    )
    np.testing.assert_array_equal(first.pred_rt, second.pred_rt)
    np.testing.assert_array_equal(first_state, second_state)

    oracle, _, _ = mod.apply_awareness_rt(
        frame, uncertainty=(~frame.model_correct).astype(float).to_numpy(),
        rho_a=0.10, b_a=0.10,
        discovery_mask=frame.is_training.to_numpy(bool),
    )
    assert not np.array_equal(first.pred_rt, oracle.pred_rt)


def test_outcome_history_lag_pairs_do_not_cross_gap_or_session():
    frame = _toy_trials()
    result = mod.outcome_history_participants(frame, source="model", lag=1)
    # Valid adjacent pairs are a:1->2, a:4->5 and b:1->2. The trial gap and
    # session boundary must not be bridged.
    assert int(result.n_pairs.sum()) == 3


def test_within_segment_shuffle_is_keyed_and_preserves_each_multiset():
    frame = _toy_trials()
    values = np.array([10., 11., 20., 21., 30., 40., 41.])
    shuffled = mod.shuffle_within_segments(values, frame, seed=2026091401)
    repeated = mod.shuffle_within_segments(values, frame, seed=2026091401)
    np.testing.assert_array_equal(shuffled, repeated)

    for indexes in ([0, 1], [2, 3], [4], [5, 6]):
        np.testing.assert_array_equal(
            np.sort(shuffled[indexes]), np.sort(values[indexes])
        )


def test_rho_zero_is_static_control_not_persistent():
    assert not mod.is_persistent_rho(0.0)
    assert mod.is_persistent_rho(0.60)
    assert mod.is_persistent_rho(0.75)
    assert mod.is_persistent_rho(0.90)


def test_seed_gate_requires_four_of_five_seeds():
    assert mod.seed_gate([True, True, True, True, False])["status"] == "passed"
    assert mod.seed_gate([True, True, True, True, True])["status"] == "passed"
    assert mod.seed_gate([True, True, True, False, False])["status"] == "failed"
    assert mod.seed_gate([True, True, True, True])["status"] != "passed"
