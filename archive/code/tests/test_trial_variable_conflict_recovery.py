from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "code/scripts/run_trial_variable_conflict_recovery.py"
sys.path.insert(0, str(SCRIPT.parent))
spec = importlib.util.spec_from_file_location("trial_variable_conflict_recovery", SCRIPT)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def test_recovery_signal_uses_flanker_for_incongruent_and_best_competitor_for_congruent():
    current = np.array(
        [
            [[1.0, 3.0, 0.0], [1.0, 3.0, 0.0]],
            [[2.0, 4.0, 3.0], [2.0, 4.0, 3.0]],
        ]
    )
    final = np.array(
        [
            [[5.0, 1.0, 0.0], [5.0, 1.0, 0.0]],
            [[6.0, 1.0, 2.0], [6.0, 1.0, 2.0]],
        ]
    )
    raw, early, late = mod.compute_recovery_raw(
        current, final, target=[0, 0], flanker=[1, 0], early_steps=2
    )
    np.testing.assert_allclose(early, [-2.0, -2.0])
    np.testing.assert_allclose(late, [4.0, 5.0])
    np.testing.assert_allclose(raw, [6.0, 7.0])


def test_recovery_signal_api_cannot_receive_human_outcomes():
    names = set(inspect.signature(mod.compute_recovery_raw).parameters)
    forbidden = {"human_correct", "human_response", "human_rt", "true_rt", "model_correct"}
    assert not names & forbidden


def test_scaler_is_fit_to_supplied_training_values_only():
    center, scale = mod.fit_recovery_scaler([0.0, 1.0, 2.0, 3.0])
    assert center == pytest.approx(1.5)
    assert scale == pytest.approx(1.5)
    amplitude = mod.apply_recovery_scaler([center], center, scale)
    assert amplitude.item() == pytest.approx(1.0)


def test_recovery_blend_zero_is_current_and_positive_is_bounded():
    current = np.zeros((2, 3, 2), dtype=np.float32)
    final = np.ones_like(current)
    recovered0, blend0 = mod.blend_recovery(current, final, [1.0, 2.0], [0.0, 0.5, 1.0], 0.0)
    np.testing.assert_array_equal(recovered0, current)
    np.testing.assert_array_equal(blend0, 0.0)
    recovered, blend = mod.blend_recovery(current, final, [1.0, 2.0], [0.0, 0.5, 1.0], 0.8)
    assert blend.min() >= 0.0 and blend.max() <= 0.9
    np.testing.assert_allclose(recovered[:, :, 0], blend)


def test_placebo_preserves_distribution_and_stimulus_identity_within_stratum():
    amplitude = np.repeat([0.2, 0.6, 1.1, 1.7], 2)
    stimulus = np.repeat(["a", "b", "c", "d"], 2)
    shuffled, audit = mod.make_stimulus_placebo(
        amplitude,
        stimulus,
        ["young_20_29"] * 8,
        [1] * 8,
        seed=17,
    )
    np.testing.assert_allclose(np.sort(shuffled), np.sort(amplitude))
    assert audit.distribution_max_abs_diff.max() == pytest.approx(0.0)
    for stim in np.unique(stimulus):
        assert np.unique(shuffled[stimulus == stim]).size == 1


def test_fold_signal_scaler_has_no_participant_overlap():
    signal = pd.DataFrame(
        {
            "user_id": ["a"] * 4 + ["b"] * 4,
            "recovery_raw": np.arange(8, dtype=float),
            "subset_stimulus_id": [f"s{i}" for i in range(8)],
            "analysis_group": ["young_20_29"] * 8,
            "congruency": [0, 0, 1, 1] * 2,
        }
    )
    splits = pd.DataFrame(
        {
            "fold": [0, 0],
            "user_id": ["a", "b"],
            "role": ["train", "test"],
        }
    )
    by_fold, scalers, audit = mod.make_fold_signals({0: signal}, splits, seed=0)
    assert by_fold[0]["train_mask"].tolist() == [True] * 4 + [False] * 4
    assert by_fold[0]["test_mask"].tolist() == [False] * 4 + [True] * 4
    expected_center, expected_scale = mod.fit_recovery_scaler(np.arange(4, dtype=float))
    assert scalers.center_train_only.item() == pytest.approx(expected_center)
    assert scalers.scale_iqr_train_only.item() == pytest.approx(expected_scale)
    assert audit.distribution_max_abs_diff.max() == pytest.approx(0.0)


def test_mechanism_contrast_counts_paired_seed_directions():
    rows = []
    for seed, focal, placebo in [(0, 0.8, 1.0), (1, 1.2, 1.0)]:
        for candidate, score in [("trial_varying_recovery", focal), ("shuffled_placebo", placebo), ("fixed_recovery", 1.1), ("current", 1.3)]:
            rows.append(
                {
                    "seed_id": seed,
                    "candidate_id": candidate,
                    "continuous_joint_score": score,
                    "young_incongruent_fast_error_gap": score,
                    "young_incongruent_median_rt_gap_s": score,
                }
            )
    got = mod.make_mechanism_contrasts(pd.DataFrame(rows))
    row = got[(got.comparator == "shuffled_placebo") & (got.metric == "continuous_joint_score")].iloc[0]
    assert row.mean_delta_focal_minus_comparator == pytest.approx(0.0)
    assert row.focal_better_seed_rate == pytest.approx(0.5)


def test_layer_scaling_uses_training_trials_only():
    raw = {
        "final": np.array(
            [
                [0.0, 2.0],
                [0.0, 4.0],
                [0.0, 2000.0],
            ],
            dtype=np.float32,
        )
    }
    scaled, rows = mod.train_scaled_layers(raw, np.array([True, True, False]))
    # Training class SDs are 1 and 2, so the frozen scale is 1.5;
    # the extreme held-out value must not change it.
    assert rows[0]["value"] == pytest.approx(1.5)
    np.testing.assert_allclose(scaled["final"][0], [-2 / 3, 2 / 3])


def test_stable_cache_join_does_not_use_rt_or_correctness_as_keys():
    source = inspect.getsource(mod.build_cache_index)
    key_block = source.split("keys =", 1)[1].split("if left.duplicated", 1)[0]
    assert "true_rt" not in key_block
    assert "human_correct" not in key_block


def test_placebo_superiority_requires_both_seed_and_fold_stability():
    seed_rows, fold_rows = [], []
    for seed in range(10):
        for candidate, score in [("trial_varying_recovery", 0.9 if seed < 8 else 1.1), ("shuffled_placebo", 1.0)]:
            seed_rows.append({"seed_id": seed, "candidate_id": candidate, "continuous_joint_score": score})
            for fold in range(4):
                fold_score = 0.9 if (candidate == "trial_varying_recovery" and fold < 3) else 1.0
                fold_rows.append({"seed_id": seed, "fold": fold, "candidate_id": candidate, "continuous_score": fold_score})
    got = mod.make_placebo_superiority_audit(pd.DataFrame(seed_rows), pd.DataFrame(fold_rows)).iloc[0]
    assert bool(got.seed_8_of_10_pass)
    assert bool(got.fold_3_of_4_pass)
