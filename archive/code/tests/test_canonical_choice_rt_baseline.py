import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "code/scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from canonical_choice_rt import CANONICAL_CHOICE_RULE, apply_canonical_readout
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig, apply_readout


def _base(legacy_choice: int = 0) -> pd.DataFrame:
    return pd.DataFrame({"pred_choice": [legacy_choice], "target_label": [0]})


def test_manifest_and_api_forbid_legacy_choice_semantics():
    manifest_path = Path(__file__).resolve().parents[1] / "configs/canonical_baseline_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["model_id"] == "C0v2_causal_commitment_baseline"
    assert manifest["status"] == "CANONICAL BASELINE FOR FUTURE MODEL DEVELOPMENT"
    assert manifest["decision_semantics"]["choice_rule"] == "winner_at_commitment_completion"
    assert manifest["guardrails"]["legacy_choice_allowed"] is False
    assert "choice_rule" not in inspect.signature(apply_canonical_readout).parameters


def test_choice_and_decision_time_share_the_first_qualifying_event():
    trajectory = np.array(
        [[[0.80, 0.10], [0.75, 0.20], [0.20, 0.85], [0.10, 0.90]]], dtype=np.float32
    )
    result = apply_canonical_readout(
        _base(legacy_choice=1),
        {"trajectory": trajectory, "evidence_traj": trajectory},
        cfg=ReadoutConfig("sustained_crossing", sustained_k=2, margin=0.20),
        threshold=0.50,
        dt_ms=10,
        t0_seconds=0.30,
    )
    assert int(result.loc[0, "window_start_step"]) == 0
    assert int(result.loc[0, "commitment_step"]) == 1
    assert int(result.loc[0, "readout_step"]) == 1
    assert int(result.loc[0, "pred_choice"]) == 0
    assert np.isclose(float(result.loc[0, "decision_time"]), 0.01)
    assert np.isclose(float(result.loc[0, "pred_rt"]), 0.31)


def test_trajectory_strictly_after_recorded_commitment_cannot_change_readout():
    trajectory = np.array(
        [[[0.80, 0.10], [0.75, 0.20], [0.20, 0.85], [0.10, 0.90]]], dtype=np.float32
    )
    cfg = ReadoutConfig("sustained_crossing", sustained_k=2, margin=0.20)
    original = apply_canonical_readout(
        _base(), {"trajectory": trajectory, "evidence_traj": trajectory},
        cfg=cfg, threshold=0.50, dt_ms=10, t0_seconds=0.0,
    )
    mutated = trajectory.copy()
    commitment = int(original.loc[0, "commitment_step"])
    mutated[:, commitment + 1 :, :] = np.array(
        [[[0.10, 0.90], [0.10, 0.90]]], dtype=np.float32
    )
    reread = apply_canonical_readout(
        _base(), {"trajectory": mutated, "evidence_traj": mutated},
        cfg=cfg, threshold=0.50, dt_ms=10, t0_seconds=0.0,
    )
    assert int(reread.loc[0, "readout_step"]) == int(original.loc[0, "readout_step"])
    assert int(reread.loc[0, "pred_choice"]) == int(original.loc[0, "pred_choice"])


def test_prefix_through_commitment_is_sufficient():
    trajectory = np.array(
        [[[0.80, 0.10], [0.75, 0.20], [0.20, 0.85], [0.10, 0.90]]], dtype=np.float32
    )
    cfg = ReadoutConfig("sustained_crossing", sustained_k=2, margin=0.20)
    full = apply_canonical_readout(
        _base(), {"trajectory": trajectory, "evidence_traj": trajectory},
        cfg=cfg, threshold=0.50, dt_ms=10, t0_seconds=0.0,
    )
    commitment = int(full.loc[0, "commitment_step"])
    prefix = trajectory[:, : commitment + 1, :]
    prefix_result = apply_canonical_readout(
        _base(), {"trajectory": prefix, "evidence_traj": prefix},
        cfg=cfg, threshold=0.50, dt_ms=10, t0_seconds=0.0,
    )
    for column in ["pred_choice", "window_start_step", "commitment_step", "readout_step"]:
        assert int(prefix_result.loc[0, column]) == int(full.loc[0, column])
    assert np.isclose(float(prefix_result.loc[0, "decision_time"]), float(full.loc[0, "decision_time"]))


def test_commitment_is_completion_of_the_full_sustained_window():
    trajectory = np.array(
        [[[0.80, 0.10], [0.75, 0.20], [0.20, 0.85], [0.10, 0.90]]], dtype=np.float32
    )
    result = apply_canonical_readout(
        _base(), {"trajectory": trajectory, "evidence_traj": trajectory},
        cfg=ReadoutConfig("sustained_crossing", sustained_k=2, margin=0.20),
        threshold=0.50, dt_ms=10, t0_seconds=0.0,
    )
    start = int(result.loc[0, "window_start_step"])
    end = int(result.loc[0, "commitment_step"])
    winner = int(result.loc[0, "pred_choice"])
    assert end == start + 1
    assert np.array_equal(trajectory[0, start : end + 1].argmax(axis=1), [winner, winner])
    assert np.all(trajectory[0, start : end + 1, winner] > 0.50)
    assert result.loc[0, "choice_rule"] == CANONICAL_CHOICE_RULE


def test_threshold_margin_sustained_k_and_minimum_time_are_enforced():
    trajectory = np.array(
        [[[0.90, 0.10], [0.85, 0.10], [0.62, 0.48], [0.72, 0.30], [0.70, 0.25]]],
        dtype=np.float32,
    )
    result = apply_canonical_readout(
        _base(),
        {"trajectory": trajectory, "evidence_traj": trajectory},
        cfg=ReadoutConfig("sustained_crossing", min_decision_time=0.02, sustained_k=2, margin=0.20),
        threshold=0.60,
        dt_ms=10,
        t0_seconds=0.0,
    )
    assert int(result.loc[0, "window_start_step"]) == 3
    assert int(result.loc[0, "readout_step"]) == 4
    assert np.isclose(float(result.loc[0, "decision_time"]), 0.04)


def test_later_target_recovery_cannot_replace_an_early_wrong_commitment():
    early_wrong_then_target = np.array(
        [[[0.20, 0.80], [0.25, 0.75], [0.90, 0.20], [0.95, 0.10]]], dtype=np.float32
    )
    outputs = {"trajectory": early_wrong_then_target, "evidence_traj": early_wrong_then_target}
    cfg = ReadoutConfig("sustained_crossing", sustained_k=2, margin=0.10)
    canonical = apply_canonical_readout(
        _base(legacy_choice=0), outputs, cfg=cfg, threshold=0.50, dt_ms=10, t0_seconds=0.0
    )
    legacy = apply_readout(
        _base(legacy_choice=0), outputs, cfg=cfg, threshold=0.50, dt_ms=10, t0_seconds=0.0,
        choice_rule="trajectory_max_choice",
    )
    assert int(canonical.loc[0, "pred_choice"]) == 1
    assert int(legacy.loc[0, "pred_choice"]) == 0

    mutated = early_wrong_then_target.copy()
    mutated[:, 2:, :] = np.array([[[5.0, 0.0], [9.0, 0.0]]], dtype=np.float32)
    mutated_result = apply_canonical_readout(
        _base(legacy_choice=0),
        {"trajectory": mutated, "evidence_traj": mutated},
        cfg=cfg,
        threshold=0.50,
        dt_ms=10,
        t0_seconds=0.0,
    )
    assert int(mutated_result.loc[0, "readout_step"]) == int(canonical.loc[0, "readout_step"])
    assert int(mutated_result.loc[0, "pred_choice"]) == int(canonical.loc[0, "pred_choice"])


def test_fixed_seed_produces_identical_canonical_inputs_and_outputs():
    def simulate(seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        trajectory = rng.normal(size=(1, 8, 4)).astype(np.float32)
        trajectory[:, :2, 2] += 4.0
        return apply_canonical_readout(
            _base(),
            {"trajectory": trajectory, "evidence_traj": trajectory},
            cfg=ReadoutConfig("sustained_crossing", sustained_k=2, margin=0.0),
            threshold=1.0,
            dt_ms=10,
            t0_seconds=0.2,
        )

    first = simulate(20260530)
    second = simulate(20260530)
    pd.testing.assert_frame_equal(first, second)
