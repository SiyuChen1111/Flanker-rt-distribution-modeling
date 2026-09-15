#!/usr/bin/env python3
"""Dual-timescale outcome-history diagnostic on the frozen C0v2 model.

The slow state perturbs only the four-channel evidence presented to Wong-Wang.
The awareness state is applied only after the causal decision and therefore
cannot change the model choice, commitment, or accumulator trajectory.  Human
responses are used for evaluation only.  The oracle branch is an explicitly
labelled upper-bound control and is never eligible to become the retained model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from plot_model_evaluation_standard import (
    BLUE,
    ORANGE,
    GRAY,
    interval,
    make_all_figures,
    prepare,
    save,
)
from run_evidence_mechanism_screen import (
    ROOT,
    digest,
    dump,
    parameters,
    participant_metrics,
    recovery_features,
    simulate,
)
from run_persistent_choice_trace_comparison import load as load_frozen_c0v2


OUT = ROOT / "artifacts/results/dual_state_outcome_history_20260914_v1"
HUMAN_HISTORY = (
    ROOT
    / "artifacts/results/history_evaluation_reassessment_20260911"
    / "human_recomputed/participant_history_contrasts.csv"
)
FROZEN_INPUTS = (
    ROOT
    / "artifacts/results/evidence_mechanism_screen_20260911_final_v3"
    / "frozen_inputs.npz"
)
FROZEN_TRIALS = (
    ROOT
    / "artifacts/results/history_evaluation_reassessment_20260911"
    / "models/C0v2/evaluated_trials.csv.gz"
)
CANONICAL_MASK = (
    ROOT
    / "artifacts/results/history_evaluation_reassessment_20260911"
    / "matched_canonical_mask.csv"
)

RHO_S_GRID = (0.0, 0.60, 0.75, 0.90)
PI_GRID = (0.0, 0.50, 1.0)
GAMMA_GRID = (0.0, 0.025, 0.050, 0.075, 0.100)
RHO_A_GRID = (0.0, 0.10, 0.25)
B_A_GRID = (0.0, 0.050, 0.100, 0.150)
SEEDS = (2026091401, 2026091402, 2026091403, 2026091404, 2026091405)
BOOTSTRAP_SEED = 20260914
MIN_PARTICIPANTS = 38
EPS = 1e-7


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sequence_boundaries(frame: pd.DataFrame) -> np.ndarray:
    """True at participant, session, or physical trial discontinuities."""
    return (
        frame.user_id.astype(str).ne(frame.user_id.astype(str).shift())
        | frame.nth_play.ne(frame.nth_play.shift())
        | frame.trial.diff().ne(1)
    ).to_numpy(bool)


def is_persistent_rho(rho: float) -> bool:
    """Whether a slow-state configuration carries information beyond lag one."""
    return bool(float(rho) > EPS)


def shuffle_within_segments(
    values: Sequence[float],
    frame: pd.DataFrame,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    """Permute values inside physical segments while preserving each multiset."""
    values = np.asarray(values)
    if len(values) != len(frame):
        raise ValueError("values and frame length differ")
    shuffled = values.copy()
    segment = sequence_boundaries(frame).cumsum()
    rng = np.random.default_rng(int(seed))
    for label in np.unique(segment):
        indexes = np.flatnonzero(segment == label)
        shuffled[indexes] = values[indexes[rng.permutation(len(indexes))]]
    return shuffled


def make_eta(n_trials: int, seed: int) -> np.ndarray:
    """Return reproducible, per-trial, zero-sum direction fields.

    Each vector has maximum absolute magnitude one.  This normalization makes
    ``gamma`` an actual upper bound relative to the instantaneous evidence span.
    """
    if int(n_trials) < 0:
        raise ValueError("n_trials must be non-negative")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1]))
    # Keep this normalization in float64.  With a full 33k-trial draw,
    # float32 centering can leave row sums above the declared tolerance.
    eta = rng.normal(size=(int(n_trials), 4)).astype(np.float64)
    eta -= eta.mean(axis=1, keepdims=True)
    scale = np.max(np.abs(eta), axis=1, keepdims=True)
    eta = np.divide(eta, scale, out=np.zeros_like(eta), where=scale > 0)
    np.testing.assert_allclose(eta.sum(axis=1), 0.0, atol=1e-12)
    if len(eta) and float(np.max(np.abs(eta))) > 1.0 + 1e-7:
        raise AssertionError("eta normalization failed")
    return eta


def _make_autonomous_innovations(n_trials: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0]))
    return rng.normal(size=int(n_trials)).astype(np.float32)


def _normalize_zero_sum(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64).reshape(4).copy()
    value -= value.mean()
    scale = float(np.max(np.abs(value)))
    if scale > 1.0:
        value /= scale
    return value


def apply_slow_state_to_evidence(
    input_row: np.ndarray,
    vulnerability: float,
    eta: np.ndarray,
    target_label: int,
    flanker_label: int,
    gamma: float,
    pi: float,
    *,
    early_steps: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply bounded general variability and early target/flanker competition."""
    x = np.asarray(input_row, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 4:
        raise ValueError("input_row must have shape [time, 4]")
    if not 0.0 <= float(vulnerability) <= 1.0:
        raise ValueError("vulnerability must be in [0, 1]")
    if not 0.0 <= float(gamma) <= 0.10 + EPS:
        raise ValueError("gamma must be in [0, .10]")
    if not 0.0 <= float(pi) <= 1.0:
        raise ValueError("pi must be in [0, 1]")
    if not 0 <= int(target_label) < 4 or not 0 <= int(flanker_label) < 4:
        raise ValueError("target/flanker labels must index four channels")

    random_direction = _normalize_zero_sum(eta)
    flanker_direction = np.zeros(4, dtype=np.float32)
    if int(target_label) != int(flanker_label):
        flanker_direction[int(flanker_label)] = 1.0
        flanker_direction[int(target_label)] = -1.0
    window = np.maximum(
        1.0 - np.arange(x.shape[0], dtype=np.float32) / max(int(early_steps), 1),
        0.0,
    )
    mixed = (
        (1.0 - np.float32(pi)) * random_direction[None, :]
        + np.float32(pi) * window[:, None] * flanker_direction[None, :]
    )
    span = np.ptp(x, axis=1).astype(np.float32)
    delta = (
        np.float32(gamma)
        * np.float32(vulnerability)
        * span[:, None]
        * mixed
    ).astype(np.float32)
    np.testing.assert_allclose(delta.sum(axis=1), 0.0, atol=3e-6)
    if np.any(np.abs(delta) > 0.100001 * span[:, None] + 3e-6):
        raise AssertionError("evidence adjustment exceeds the declared 10% cap")
    return x + delta, delta


def fit_discovery_cdf(
    values: Sequence[float],
    age_group: Sequence[object],
    congruency: Sequence[object],
    discovery_mask: Sequence[bool],
) -> dict[str, np.ndarray]:
    """Fit empirical reference distributions using discovery rows only."""
    values = np.asarray(values, dtype=float)
    ages = np.asarray(age_group).astype(str)
    conditions = np.asarray(congruency).astype(int)
    mask = np.asarray(discovery_mask, dtype=bool)
    if not (len(values) == len(ages) == len(conditions) == len(mask)):
        raise ValueError("CDF inputs must have equal length")
    usable = mask & np.isfinite(values)
    result: dict[str, np.ndarray] = {
        "__global__": np.sort(values[usable].astype(float))
    }
    if not len(result["__global__"]):
        raise ValueError("No finite discovery values for CDF calibration")
    for age in np.unique(ages):
        for condition in (0, 1):
            take = usable & (ages == age) & (conditions == condition)
            if take.any():
                result[f"{age}|{condition}"] = np.sort(values[take].astype(float))
    return result


def _cdf_values(
    calibration: Mapping[str, np.ndarray] | Sequence[float],
    age_group: object | None,
    congruency: int | None,
) -> np.ndarray:
    if isinstance(calibration, Mapping):
        key = f"{age_group}|{int(congruency)}" if age_group is not None and congruency is not None else "__global__"
        values = calibration.get(key, calibration.get("__global__"))
        if values is None:
            raise KeyError(f"No CDF values for {key}")
    else:
        values = calibration
    values = np.asarray(values, dtype=float)
    values = np.sort(values[np.isfinite(values)])
    if not len(values):
        raise ValueError("Empty empirical CDF")
    return values


def ecdf_probability(
    value: float | np.ndarray,
    calibration: Mapping[str, np.ndarray] | Sequence[float],
    age_group: object | None = None,
    congruency: int | None = None,
) -> float | np.ndarray:
    """Mid-rank empirical CDF, bounded away from exactly zero and one."""
    reference = _cdf_values(calibration, age_group, congruency)
    query = np.asarray(value, dtype=float)
    left = np.searchsorted(reference, query, side="left")
    right = np.searchsorted(reference, query, side="right")
    probability = (left + right) / (2.0 * len(reference))
    probability = np.clip(probability, 0.5 / len(reference), 1.0 - 0.5 / len(reference))
    probability = np.where(np.isfinite(query), probability, np.nan)
    return float(probability) if query.ndim == 0 else probability


def difficulty_innovation(
    margin: float | np.ndarray,
    calibration: Mapping[str, np.ndarray] | Sequence[float],
    age_group: object | None = None,
    congruency: int | None = None,
    *,
    clip: float = 3.0,
) -> float | np.ndarray:
    """Map a small commitment margin to a positive normal-score innovation."""
    percentile = ecdf_probability(margin, calibration, age_group, congruency)
    innovation = norm.ppf(1.0 - np.asarray(percentile, dtype=float))
    innovation = np.clip(innovation, -float(clip), float(clip))
    return float(innovation) if np.asarray(margin).ndim == 0 else innovation


def update_slow_state(
    previous_z: float,
    rho: float,
    innovation: float,
    *,
    crossed: bool = True,
    reset: bool = False,
) -> float:
    """Advance the slow state after the current trial; invalid trials reset it."""
    if reset or not crossed or not np.isfinite(innovation):
        return 0.0
    if not 0.0 <= float(rho) <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    return float(
        float(rho) * float(previous_z)
        + math.sqrt(max(0.0, 1.0 - float(rho) ** 2)) * float(innovation)
    )


def _center_state(
    frame: pd.DataFrame,
    state: np.ndarray,
    discovery_mask: np.ndarray,
) -> pd.Series:
    table = pd.DataFrame(
        {
            "age_group": frame.age_group.astype(str).to_numpy(),
            "congruency": frame.congruency.to_numpy(int),
            "state": np.asarray(state, float),
        }
    )
    return table.loc[discovery_mask].groupby(["age_group", "congruency"]).state.mean()


def apply_awareness_rt(
    frame: pd.DataFrame,
    uncertainty: Sequence[float],
    rho_a: float,
    b_a: float,
    discovery_mask: Sequence[bool] | None = None,
    centers: pd.Series | None = None,
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Apply a one-trial-lag awareness state to RT and to no decision output."""
    out = frame.copy().reset_index(drop=True)
    uncertainty = np.asarray(uncertainty, dtype=float)
    if len(uncertainty) != len(out):
        raise ValueError("uncertainty and frame length differ")
    if not 0.0 <= float(rho_a) <= 1.0 or float(b_a) < 0:
        raise ValueError("invalid awareness parameters")
    if discovery_mask is None:
        discovery = out.is_training.to_numpy(bool)
    else:
        discovery = np.asarray(discovery_mask, dtype=bool)
    if len(discovery) != len(out):
        raise ValueError("discovery mask and frame length differ")

    boundary = sequence_boundaries(out)
    crossed = out.crossed.to_numpy(bool)
    state = np.zeros(len(out), dtype=float)
    history_available = np.zeros(len(out), dtype=bool)
    current = 0.0
    available = False
    for i in range(len(out)):
        if boundary[i]:
            current = 0.0
            available = False
        state[i] = current
        history_available[i] = available
        if crossed[i] and np.isfinite(uncertainty[i]):
            current = float(rho_a) * current + (1.0 - float(rho_a)) * float(uncertainty[i])
            available = True
        else:
            current = 0.0
            available = False

    if centers is None:
        calibration_mask = discovery & crossed & history_available & np.isfinite(state)
        centers = _center_state(out, state, calibration_mask)
    keys = pd.MultiIndex.from_arrays(
        [out.age_group.astype(str), out.congruency.to_numpy(int)]
    )
    centered = state - centers.reindex(keys).to_numpy(float)
    if np.isnan(centered).any():
        fallback = float(np.nanmean(state[discovery]))
        centered = np.where(np.isfinite(centered), centered, state - fallback)
    adjustment = np.where(history_available & crossed, float(b_a) * centered, 0.0)
    effective_ndt = out.nondecision_time.to_numpy(float) + adjustment
    if np.any(effective_ndt[crossed] <= 0):
        raise ValueError("Awareness adjustment makes nondecision time non-positive")

    old_choice = out.pred_choice.to_numpy(copy=True)
    old_commitment = out.commitment_step.to_numpy(copy=True)
    old_crossing = crossed.copy()
    base_rt = out.pred_rt.to_numpy(float)
    out["awareness_state"] = state
    out["awareness_history_available"] = history_available
    out["awareness_centered"] = centered
    out["awareness_rt_adjustment_s"] = adjustment
    out["pred_rt"] = np.where(crossed, base_rt + adjustment, np.nan)
    np.testing.assert_allclose(out.pred_choice, old_choice, equal_nan=True)
    np.testing.assert_array_equal(out.commitment_step, old_commitment)
    np.testing.assert_array_equal(out.crossed.to_numpy(bool), old_crossing)
    return out, state, centers


def outcome_history_participants(
    frame: pd.DataFrame,
    source: str = "model",
    lag: int = 1,
) -> pd.DataFrame:
    """Participant-level post-error error and correct-RT contrasts."""
    if int(lag) < 1:
        raise ValueError("lag must be positive")
    d = frame.sort_values(["user_id", "nth_play", "trial"], kind="stable").reset_index(drop=True).copy()
    boundary = sequence_boundaries(d)
    d["_physical_segment"] = boundary.cumsum()
    if source == "model":
        choice_col, correct_col, rt_col = "pred_choice", "model_correct", "pred_rt"
        valid = d.crossed.to_numpy(bool) & d[choice_col].notna().to_numpy() & d[correct_col].notna().to_numpy()
    elif source == "human":
        choice_col, correct_col, rt_col = "response_label", "human_correct", "human_rt"
        valid = d[choice_col].notna().to_numpy() & d[correct_col].notna().to_numpy()
    else:
        raise ValueError("source must be 'model' or 'human'")
    valid &= np.isfinite(pd.to_numeric(d[rt_col], errors="coerce").to_numpy(float))
    previous_valid = np.r_[False, valid[:-1]]
    d["_run"] = (
        boundary | ~valid | ~previous_valid
    ).cumsum()
    group = d.groupby("_run", sort=False)
    previous_correct = group[correct_col].shift(int(lag))
    eligible = valid & previous_correct.notna().to_numpy()
    q = d.loc[eligible].copy()
    q["_previous_error"] = 1.0 - previous_correct.loc[eligible].to_numpy(float)
    q["_current_error"] = 1.0 - q[correct_col].to_numpy(float)
    rows: list[dict[str, object]] = []
    for (uid, training), g in q.groupby(["user_id", "is_training"], sort=False):
        row: dict[str, object] = {
            "source": source,
            "user_id": str(uid),
            "split": "discovery" if bool(training) else "validation",
            "lag": int(lag),
            "n_pairs": int(len(g)),
            "n_previous_errors": int(g._previous_error.eq(1).sum()),
            "n_current_errors": int(g._current_error.eq(1).sum()),
        }
        means = g.groupby("_previous_error")._current_error.mean()
        row["outcome_error_delta"] = means.get(1.0, np.nan) - means.get(0.0, np.nan)
        correct = g[g._current_error.eq(0) & np.isfinite(g[rt_col])]
        means_rt = correct.groupby("_previous_error")[rt_col].mean()
        row["outcome_rt_delta_s"] = means_rt.get(1.0, np.nan) - means_rt.get(0.0, np.nan)
        for condition in (0, 1):
            cell = g[g.congruency.eq(condition)]
            means_condition = cell.groupby("_previous_error")._current_error.mean()
            row[f"outcome_error_delta_current{condition}"] = (
                means_condition.get(1.0, np.nan) - means_condition.get(0.0, np.nan)
            )
            row[f"n_current_errors_current{condition}"] = int(cell._current_error.eq(1).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def seed_gate(statuses: Iterable[object] | pd.DataFrame, required: int = 4) -> dict[str, object]:
    """Require a predeclared number of independent seeds to pass."""
    if isinstance(statuses, pd.DataFrame):
        if "seed" in statuses and "status" in statuses:
            values = [
                "passed" if g.status.eq("passed").all() else "not_evaluable" if g.status.eq("not_evaluable").any() else "failed"
                for _, g in statuses.groupby("seed", sort=False)
            ]
        elif "status" in statuses:
            values = statuses.status.tolist()
        else:
            raise ValueError("DataFrame needs a status column")
    else:
        values = list(statuses)
    normalized = [
        "passed" if (v is True or str(v).lower() == "passed") else
        "not_evaluable" if (v is None or str(v).lower() in {"not_evaluable", "nan", "none"}) else
        "failed"
        for v in values
    ]
    passed = normalized.count("passed")
    evaluable = len(normalized) - normalized.count("not_evaluable")
    required = int(required)
    expected = 5 if required == 4 else required
    status = (
        "not_evaluable" if len(normalized) < expected else
        "passed" if passed >= required else
        "not_evaluable" if evaluable < required else
        "failed"
    )
    return {
        "status": status,
        "passed_seeds": passed,
        "evaluable_seeds": evaluable,
        "total_seeds": len(normalized),
        "required_seeds": required,
        "expected_seeds": expected,
    }


def _precommit_margin(states: np.ndarray, commitment: Sequence[int], window: int = 10) -> np.ndarray:
    values = np.asarray(states, dtype=float)
    commitment = np.asarray(commitment, dtype=int)
    result = np.full(len(values), np.nan)
    for i, step in enumerate(commitment):
        stop = max(1, min(int(step), values.shape[1]))
        start = max(0, stop - int(window))
        top = np.sort(values[i, start:stop], axis=1)[:, -2:]
        result[i] = np.mean(top[:, 1] - top[:, 0])
    return result


def _commitment_margin(states: np.ndarray, commitment: Sequence[int]) -> np.ndarray:
    values = np.asarray(states, dtype=float)
    commitment = np.asarray(commitment, dtype=int)
    step = np.clip(commitment, 0, values.shape[1] - 1)
    at_commitment = values[np.arange(len(values)), step]
    top = np.sort(at_commitment, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def _calibration_for_rows(
    values: np.ndarray,
    calibration: Mapping[str, np.ndarray],
    frame: pd.DataFrame,
    *,
    innovation: bool,
) -> np.ndarray:
    result = np.full(len(frame), np.nan)
    for i, (value, age, condition) in enumerate(
        zip(values, frame.age_group.astype(str), frame.congruency.to_numpy(int))
    ):
        if not np.isfinite(value):
            continue
        if innovation:
            result[i] = difficulty_innovation(value, calibration, age, int(condition))
        else:
            result[i] = 1.0 - ecdf_probability(value, calibration, age, int(condition))
    return result


def _awareness_calibration(
    frame: pd.DataFrame,
    commitment_margin: Sequence[float],
    discovery_mask: Sequence[bool],
) -> dict[str, np.ndarray]:
    discovery = np.asarray(discovery_mask, dtype=bool)
    eligible = discovery & frame.crossed.to_numpy(bool)
    return fit_discovery_cdf(
        commitment_margin,
        frame.age_group,
        frame.congruency,
        eligible,
    )


def _slow_candidate(
    frame: pd.DataFrame,
    inputs: np.ndarray,
    t0: np.ndarray,
    model_parameters: pd.DataFrame,
    *,
    source: str,
    rho: float,
    gamma: float,
    pi: float,
    seed: int,
    difficulty_cdf: Mapping[str, np.ndarray],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Run a chronological candidate, batched across independent segments."""
    if source not in {"internal", "autonomous"}:
        raise ValueError("source must be internal or autonomous")
    d = frame.reset_index(drop=True).copy()
    boundary = sequence_boundaries(d)
    segment = boundary.cumsum() - 1
    position = pd.Series(segment).groupby(segment, sort=False).cumcount().to_numpy(int)
    z_by_segment = np.zeros(int(segment.max()) + 1, dtype=float)
    history_by_segment = np.zeros(int(segment.max()) + 1, dtype=bool)
    # Key random fields by immutable trial identity, so discovery-only and
    # full-data reruns use exactly the same draw for the same trial.
    trial_ids = d.trial_id.to_numpy(int)
    keyed_n = int(trial_ids.max()) + 1 if len(trial_ids) else 0
    eta = make_eta(keyed_n, seed)[trial_ids]
    autonomous = _make_autonomous_innovations(keyed_n, seed)[trial_ids]
    output: list[pd.DataFrame] = []
    input_gap = np.full((len(d), inputs.shape[1]), np.nan, dtype=np.float32)
    state_gap = np.full_like(input_gap, np.nan)
    slow_z = np.full(len(d), np.nan)
    vulnerability = np.full(len(d), np.nan)
    innovation_used = np.full(len(d), np.nan)
    precommit = np.full(len(d), np.nan)
    commit_margin = np.full(len(d), np.nan)
    delta_max = np.zeros(len(d), dtype=np.float32)

    for sequence_position in range(int(position.max()) + 1):
        indexes = np.flatnonzero(position == sequence_position)
        if not len(indexes):
            continue
        z_before = z_by_segment[segment[indexes]]
        available = history_by_segment[segment[indexes]]
        v = np.where(available, norm.cdf(z_before), 0.0)
        effective = np.empty_like(inputs[indexes])
        for local, global_index in enumerate(indexes):
            effective[local], delta = apply_slow_state_to_evidence(
                inputs[global_index],
                float(v[local]),
                eta[global_index],
                int(d.target_label.iloc[global_index]),
                int(d.flanker_label.iloc[global_index]),
                float(gamma),
                float(pi),
            )
            delta_max[global_index] = float(np.max(np.abs(delta)))
        batch, states = simulate(
            d.iloc[indexes].reset_index(drop=True),
            effective,
            model_parameters,
            t0[indexes],
        )
        batch["_global_index"] = indexes
        output.append(batch)
        target = batch.target_label.to_numpy(int)
        flanker = batch.flanker_label.to_numpy(int)
        local_rows = np.arange(len(indexes))
        input_gap[indexes] = effective[local_rows, :, target] - effective[local_rows, :, flanker]
        state_gap[indexes] = states[local_rows, :, target] - states[local_rows, :, flanker]
        pre = _precommit_margin(states, batch.commitment_step)
        cmargin = _commitment_margin(states, batch.commitment_step)
        precommit[indexes] = pre
        commit_margin[indexes] = cmargin
        slow_z[indexes] = z_before
        vulnerability[indexes] = v
        crossed = batch.crossed.to_numpy(bool)
        for local, global_index in enumerate(indexes):
            if source == "autonomous":
                innovation = float(autonomous[global_index])
            else:
                innovation = float(
                    difficulty_innovation(
                        pre[local],
                        difficulty_cdf,
                        str(d.age_group.iloc[global_index]),
                        int(d.congruency.iloc[global_index]),
                    )
                )
            innovation_used[global_index] = innovation
            z_by_segment[segment[global_index]] = update_slow_state(
                z_before[local], rho, innovation, crossed=bool(crossed[local])
            )
            history_by_segment[segment[global_index]] = bool(crossed[local])

    result = pd.concat(output, ignore_index=True).sort_values("_global_index").drop(columns="_global_index").reset_index(drop=True)
    if not np.array_equal(result.trial_id.to_numpy(int), d.trial_id.to_numpy(int)):
        raise AssertionError("Sequential output lost trial identity")
    result["slow_source"] = source
    result["slow_rho"] = float(rho)
    result["persistence_class"] = (
        "zero_history" if float(gamma) == 0 else
        "persistent" if is_persistent_rho(rho) else
        "immediate_one_lag"
    )
    result["slow_gamma"] = float(gamma)
    result["slow_pi"] = float(pi)
    result["seed"] = int(seed)
    result["slow_z"] = slow_z
    result["vulnerability"] = vulnerability
    result["difficulty_innovation"] = innovation_used
    result["precommit_margin"] = precommit
    result["commitment_margin"] = commit_margin
    result["input_delta_max"] = delta_max
    trace = {
        "trial_id": result.trial_id.to_numpy(np.int64),
        "input_gap": input_gap,
        "state_gap": state_gap,
        "slow_z": slow_z.astype(np.float32),
        "vulnerability": vulnerability.astype(np.float32),
        "difficulty_innovation": innovation_used.astype(np.float32),
        "precommit_margin": precommit.astype(np.float32),
        "commitment_margin": commit_margin.astype(np.float32),
        "eta": eta,
        "input_delta_max": delta_max,
    }
    return result, trace


def _bootstrap(values: Sequence[float]) -> tuple[float, float, float, int]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.choice(x, size=(2000, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975)), int(len(x))


def _history_fit(
    human: pd.DataFrame,
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    split: str,
    metric: str,
    lag: int = 1,
) -> dict[str, object]:
    h = human[(human.split == split) & (human.lag == lag)].set_index("user_id")
    b = baseline[(baseline.split == split) & (baseline.lag == lag)].set_index("user_id")
    c = candidate[(candidate.split == split) & (candidate.lag == lag)].set_index("user_id")
    pair = pd.concat([h[metric], b[metric], c[metric]], axis=1, keys=["human", "base", "candidate"]).dropna()
    baseline_error = np.abs(pair.base - pair.human)
    candidate_error = np.abs(pair.candidate - pair.human)
    gain = baseline_error - candidate_error
    mean, low, high, n = _bootstrap(gain)
    candidate_effect = float(pair.candidate.mean()) if len(pair) else np.nan
    human_effect = float(pair.human.mean()) if len(pair) else np.nan
    return {
        "split": split,
        "lag": int(lag),
        "metric": metric,
        "n": n,
        "human_effect": human_effect,
        "baseline_effect": float(pair.base.mean()) if len(pair) else np.nan,
        "candidate_effect": candidate_effect,
        "baseline_mae": float(baseline_error.mean()) if len(pair) else np.nan,
        "candidate_mae": float(candidate_error.mean()) if len(pair) else np.nan,
        "relative_improvement": float(1.0 - candidate_error.mean() / baseline_error.mean()) if len(pair) and baseline_error.mean() > 0 else np.nan,
        "gain": mean,
        "ci_low": low,
        "ci_high": high,
        "proportion_improved": float((gain > 0).mean()) if len(pair) else np.nan,
        "direction_match": bool(candidate_effect * human_effect > 0) if np.isfinite(candidate_effect * human_effect) else False,
        "status": "not_evaluable" if n < MIN_PARTICIPANTS else "pending",
    }


def _participant_metric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = participant_metrics(frame.copy())
    metrics["inc_fast_ae"] = np.abs(metrics.model_inc_caf1 - metrics.human_inc_caf1)
    return metrics


def _protection_gates(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    split: str,
) -> pd.DataFrame:
    b = baseline[baseline.split == split].set_index("user_id")
    c = candidate[candidate.split == split].set_index("user_id").reindex(b.index)
    rows: list[dict[str, object]] = []
    for metric, tolerance in [
        ("inc_caf_rmse", 0.005),
        ("inc_fast_ae", 0.010),
        ("inc_error_correct_s_ae", 0.005),
        ("inc_quantile_mae", 0.005),
        ("con_quantile_mae", 0.005),
        ("inc_error_ae", 0.005),
        ("con_error_ae", 0.005),
    ]:
        pair = pd.concat([b[metric], c[metric]], axis=1, keys=["base", "candidate"]).dropna()
        value = float((pair.candidate - pair.base).mean()) if len(pair) else np.nan
        status = "not_evaluable" if len(pair) < MIN_PARTICIPANTS else "passed" if value <= tolerance else "failed"
        rows.append({"split": split, "check": metric, "value": value, "tolerance": tolerance, "n": len(pair), "status": status})
    for metric, tolerance in [
        ("state_capture_rate", 0.050),
        ("state_recovery_rate", 0.020),
        ("crossing_rate", 0.001),
    ]:
        pair = pd.concat([b[metric], c[metric]], axis=1, keys=["base", "candidate"]).dropna()
        value = float((pair.base - pair.candidate).mean()) if len(pair) else np.nan
        status = "not_evaluable" if len(pair) < MIN_PARTICIPANTS else "passed" if value <= tolerance else "failed"
        rows.append({"split": split, "check": metric, "value": value, "tolerance": tolerance, "n": len(pair), "status": status})
    direction = (c.model_inc_caf5 - c.model_inc_caf1).dropna()
    rows.append(
        {
            "split": split,
            "check": "fast_error_direction",
            "value": float(direction.mean()) if len(direction) else np.nan,
            "tolerance": 0.0,
            "n": len(direction),
            "status": "not_evaluable" if len(direction) < MIN_PARTICIPANTS else "passed" if direction.mean() > 0 else "failed",
        }
    )
    return pd.DataFrame(rows)


def _slow_seed_evaluation(
    human: pd.DataFrame,
    base_history: pd.DataFrame,
    candidate_history: pd.DataFrame,
    base_metrics: pd.DataFrame,
    candidate_metrics: pd.DataFrame,
    split: str,
) -> tuple[dict[str, object], pd.DataFrame]:
    primary = _history_fit(
        human, base_history, candidate_history, split=split, metric="outcome_error_delta"
    )
    condition_rows = []
    for condition in (0, 1):
        metric = f"outcome_error_delta_current{condition}"
        fit = _history_fit(human, base_history, candidate_history, split=split, metric=metric)
        # Congruent C0v2 errors are absent in this cache.  That cell is a
        # diagnostic until a candidate creates enough actual current errors.
        candidates = candidate_history[(candidate_history.split == split) & (candidate_history.lag == 1)]
        n_errors = int(candidates.get(f"n_current_errors_current{condition}", pd.Series(dtype=float)).sum())
        fit["current_condition"] = condition
        fit["current_error_count"] = n_errors
        if n_errors < 5:
            fit["status"] = "not_evaluable"
        condition_rows.append(fit)
    guards = _protection_gates(base_metrics, candidate_metrics, split)
    guards_ok = not guards.status.eq("failed").any()
    overall_pass = (
        primary["status"] != "not_evaluable"
        and bool(primary["direction_match"])
        and float(primary["relative_improvement"]) >= 0.05
        and float(primary["proportion_improved"]) > 0.5
        and float(primary["ci_low"]) > 0
    )
    condition_evaluable = all(row["status"] != "not_evaluable" for row in condition_rows)
    condition_direction = condition_evaluable and all(
        np.isfinite(row["candidate_effect"]) and float(row["candidate_effect"]) > 0
        for row in condition_rows
    )
    status = (
        "not_evaluable" if primary["status"] == "not_evaluable" or not condition_evaluable else
        "passed" if overall_pass and condition_direction and guards_ok else
        "failed"
    )
    primary.update(
        status=status,
        guards_pass=guards_ok,
        both_current_conditions_evaluable=condition_evaluable,
        both_current_conditions_positive=condition_direction,
    )
    return primary, pd.concat([guards, pd.DataFrame(condition_rows)], ignore_index=True, sort=False)


def _rt_seed_evaluation(
    human: pd.DataFrame,
    base_history: pd.DataFrame,
    candidate_history: pd.DataFrame,
    base_metrics: pd.DataFrame,
    candidate_metrics: pd.DataFrame,
    split: str,
) -> tuple[dict[str, object], pd.DataFrame]:
    primary = _history_fit(
        human, base_history, candidate_history, split=split, metric="outcome_rt_delta_s"
    )
    guards = _protection_gates(base_metrics, candidate_metrics, split)
    guards_ok = not guards.status.eq("failed").any()
    passed = (
        primary["status"] != "not_evaluable"
        and bool(primary["direction_match"])
        and float(primary["relative_improvement"]) >= 0.05
        and float(primary["proportion_improved"]) > 0.5
        and float(primary["ci_low"]) > 0
        and guards_ok
    )
    primary.update(
        status="not_evaluable" if primary["status"] == "not_evaluable" else "passed" if passed else "failed",
        guards_pass=guards_ok,
    )
    return primary, guards


def _load_human_targets() -> pd.DataFrame:
    table = pd.read_csv(HUMAN_HISTORY, dtype={"user_id": str})
    return table[(table.scope == "full") & (~table.shuffled.astype(bool))].copy()


def _save_cdf(path: Path, calibration: Mapping[str, np.ndarray]) -> None:
    arrays = {key.replace("|", "__"): np.asarray(value, dtype=np.float32) for key, value in calibration.items()}
    np.savez_compressed(path, **arrays)


def _write_model(
    folder: Path,
    trials: pd.DataFrame,
    trace: Mapping[str, np.ndarray],
    *,
    figures: bool,
) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    trials.to_csv(folder / "evaluated_trials.csv.gz", index=False)
    serializable = {key: np.asarray(value) for key, value in trace.items()}
    serializable["trial_id"] = trials.trial_id.to_numpy(np.int64)
    np.savez_compressed(folder / "competition_trajectories.npz", **serializable)
    _participant_metric_frame(trials).to_csv(folder / "participant_metrics.csv", index=False)
    histories = pd.concat(
        [outcome_history_participants(trials, "model", lag) for lag in range(1, 6)],
        ignore_index=True,
    )
    histories.to_csv(folder / "outcome_history_participants.csv", index=False)
    if figures:
        validation = trials[~trials.is_training.to_numpy(bool)].copy()
        make_all_figures(
            validation,
            folder / "figures",
            folder.name,
            folder / "competition_trajectories.npz",
        )


def _trace_for_baseline(frame: pd.DataFrame, inputs: np.ndarray, states: np.ndarray) -> dict[str, np.ndarray]:
    n = np.arange(len(frame))
    target = frame.target_label.to_numpy(int)
    flanker = frame.flanker_label.to_numpy(int)
    return {
        "trial_id": frame.trial_id.to_numpy(np.int64),
        "input_gap": (inputs[n, :, target] - inputs[n, :, flanker]).astype(np.float32),
        "state_gap": (states[n, :, target] - states[n, :, flanker]).astype(np.float32),
        "precommit_margin": _precommit_margin(states, frame.commitment_step).astype(np.float32),
        "commitment_margin": _commitment_margin(states, frame.commitment_step).astype(np.float32),
    }


def _aggregate_grid(table: pd.DataFrame, group: Sequence[str], required_seeds: int) -> pd.DataFrame:
    rows = []
    for keys, values in table.groupby(list(group), sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        gate = seed_gate(values[["seed", "status"]], required_seeds)
        rows.append(
            {
                **dict(zip(group, keys)),
                **gate,
                "mean_candidate_mae": float(values.candidate_mae.mean()),
                "mean_relative_improvement": float(values.relative_improvement.mean()),
                "mean_effect": float(values.candidate_effect.mean()),
                "all_protection_pass": bool(values.guards_pass.all()),
            }
        )
    return pd.DataFrame(rows)


def _candidate_name(source: str, rho: float, pi: float, gamma: float, seed: int) -> str:
    return f"slow_{source}_rho{int(round(rho*100)):03d}_pi{int(round(pi*100)):03d}_gamma{int(round(gamma*1000)):03d}_seed{seed}"


def _make_mechanism_figures(models: list[tuple[str, pd.DataFrame]], out: Path) -> None:
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, data in models:
        validation = data[~data.is_training.to_numpy(bool)]
        if "vulnerability" not in validation:
            # Time-only location controls store the realized state in their
            # trace file and have no evidence-state column in the trial table.
            continue
        by_position = validation.groupby("sequence_position", as_index=False).agg(
            vulnerability=("vulnerability", "mean"),
            awareness=("awareness_state", "mean") if "awareness_state" in validation else ("vulnerability", lambda x: np.nan),
        )
        axes[0].plot(by_position.sequence_position, by_position.vulnerability, label=name)
        if "awareness_state" in validation:
            axes[1].plot(by_position.sequence_position, by_position.awareness, label=name)
        rows.append(by_position.assign(candidate=name))
    axes[0].set(xlabel="Position within continuous segment", ylabel="Mean vulnerability", title="Slow state")
    axes[1].set(xlabel="Position within continuous segment", ylabel="Mean awareness state", title="Fast state")
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, out, "dual_state_trajectories")
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(out / "dual_state_trajectory_values.csv", index=False)


def _smoke_subset(frame: pd.DataFrame, inputs: np.ndarray, t0: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    boundary = sequence_boundaries(frame)
    segment = boundary.cumsum()
    meta = frame.assign(_segment=segment).groupby("_segment", sort=False).agg(
        training=("is_training", "first"), age=("age_group", "first")
    )
    selected: list[int] = []
    for training in (True, False):
        for age in frame.age_group.astype(str).unique():
            available = meta[(meta.training.astype(bool) == training) & (meta.age.astype(str) == age)].index[:1]
            selected.extend(available.tolist())
    mask = np.isin(segment, selected)
    indexes = np.flatnonzero(mask)
    return frame.iloc[indexes].reset_index(drop=True), inputs[indexes], t0[indexes]


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(SEEDS[0])
    output = Path(args.output_dir).resolve()
    if args.smoke and output == OUT.resolve():
        output = OUT.with_name(OUT.name + "_smoke")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing result directory: {output}")
    output.mkdir(parents=True)
    (output / "models").mkdir()

    frame, inputs, t0 = load_frozen_c0v2()
    if args.smoke:
        frame, inputs, t0 = _smoke_subset(frame, inputs, t0)
    model_parameters = parameters()
    discovery = frame.is_training.to_numpy(bool)
    human = _load_human_targets()
    seeds = SEEDS[:1] if args.smoke else SEEDS
    rho_grid = (0.75,) if args.smoke else RHO_S_GRID
    pi_grid = (0.0, 0.5, 1.0) if args.smoke else PI_GRID
    gamma_grid = (0.0, 0.05) if args.smoke else GAMMA_GRID
    rho_a_grid = (0.0, 0.10) if args.smoke else RHO_A_GRID
    b_a_grid = (0.0, 0.10) if args.smoke else B_A_GRID
    required_seeds = min(4, len(seeds))

    sources = [FROZEN_INPUTS, FROZEN_TRIALS, CANONICAL_MASK, HUMAN_HISTORY]
    provenance = {str(path.relative_to(ROOT)): sha256(path) for path in sources}
    protocol = {
        "model": "dual-timescale outcome history",
        "n_trials": len(frame),
        "participants": int(frame.user_id.nunique()),
        "discovery_trials": int(discovery.sum()),
        "validation_trials": int((~discovery).sum()),
        "slow_sources": ["internal commitment competition", "autonomous AR(1)"],
        "rho_s_grid": list(rho_grid),
        "pi_grid": list(pi_grid),
        "gamma_grid": list(gamma_grid),
        "rho_a_grid": list(rho_a_grid),
        "b_a_grid_seconds": list(b_a_grid),
        "seeds": list(seeds),
        "required_seed_passes": required_seeds,
        "slow_state_timing": "state before trial t affects trial t; trial t innovation updates t+1",
        "difficulty": "mean top1-top2 state margin during the last ten pre-commitment steps; crossed C0v2 discovery rows only; age-by-congruency midrank ECDF then inverse-normal score",
        "rho_zero_interpretation": "immediate one-lag/static vulnerability control; only rho>0 is called persistent",
        "order_control": "within physical segments, permute the same realized vulnerability multiset while retaining trial-keyed eta",
        "awareness": "1 - frozen C0v2 discovery ECDF of top1-top2 state margin at commitment",
        "oracle": "previous model objective error; upper-bound control only; never retention-eligible",
        "evidence_cap": "per-channel absolute adjustment <= 10% of instantaneous four-channel input span; zero-sum",
        "reset": "participant, session, physical trial gap, or uncrossed model trial",
        "human_inputs_in_generation": False,
        "source_sha256": provenance,
        "smoke": bool(args.smoke),
    }
    dump(output / "protocol.json", protocol)
    dump(output / "status.json", {"completed": False, "phase": "parent_replay"})

    baseline, baseline_states = simulate(frame, inputs, model_parameters, t0)
    for column in ["pred_choice", "commitment_step", "crossed"]:
        np.testing.assert_allclose(baseline[column], frame[column], equal_nan=True, atol=0)
    np.testing.assert_allclose(baseline.pred_rt, frame.pred_rt, equal_nan=True, atol=1e-7)
    baseline_trace = _trace_for_baseline(baseline, inputs, baseline_states)
    _write_model(output / "models/C0v2", baseline, baseline_trace, figures=True)
    baseline_metrics = _participant_metric_frame(baseline)
    baseline_history = pd.concat(
        [outcome_history_participants(baseline, "model", lag) for lag in range(1, 6)],
        ignore_index=True,
    )
    human.to_csv(output / "human_outcome_targets.csv", index=False)

    difficulty_raw = baseline_trace["precommit_margin"].astype(float)
    commitment_raw = baseline_trace["commitment_margin"].astype(float)
    cdf_discovery = discovery & baseline.crossed.to_numpy(bool)
    difficulty_cdf = fit_discovery_cdf(
        difficulty_raw, baseline.age_group, baseline.congruency, cdf_discovery
    )
    awareness_cdf = fit_discovery_cdf(
        commitment_raw, baseline.age_group, baseline.congruency, cdf_discovery
    )
    _save_cdf(output / "difficulty_discovery_cdf.npz", difficulty_cdf)
    _save_cdf(output / "awareness_discovery_cdf.npz", awareness_cdf)
    calibration_rows = []
    for kind, calibration in [("difficulty", difficulty_cdf), ("awareness", awareness_cdf)]:
        for key, values in calibration.items():
            calibration_rows.append(
                {
                    "kind": kind,
                    "cell": key,
                    "n": len(values),
                    "min": float(np.min(values)),
                    "median": float(np.median(values)),
                    "max": float(np.max(values)),
                }
            )
    pd.DataFrame(calibration_rows).to_csv(output / "discovery_cdf_summary.csv", index=False)

    # Stage 1a: rho=.75 selects the evidence mixture and magnitude.  Only
    # discovery sessions are simulated and scored during selection.
    discovery_frame = frame.loc[discovery].reset_index(drop=True)
    discovery_inputs = inputs[discovery]
    discovery_t0 = t0[discovery]
    discovery_baseline = baseline.loc[discovery].reset_index(drop=True)
    discovery_base_metrics = _participant_metric_frame(discovery_baseline)
    discovery_base_history = pd.concat(
        [outcome_history_participants(discovery_baseline, "model", lag) for lag in range(1, 6)],
        ignore_index=True,
    )
    grid_rows: list[dict[str, object]] = []
    grid_gates: list[pd.DataFrame] = []
    for source in ("internal", "autonomous"):
        for pi in pi_grid:
            for gamma in gamma_grid:
                if gamma == 0 and pi != 0:
                    continue
                for seed in seeds:
                    candidate, _ = _slow_candidate(
                        discovery_frame,
                        discovery_inputs,
                        discovery_t0,
                        model_parameters,
                        source=source,
                        rho=0.75,
                        gamma=gamma,
                        pi=pi,
                        seed=seed,
                        difficulty_cdf=difficulty_cdf,
                    )
                    candidate_metrics = _participant_metric_frame(candidate)
                    candidate_history = pd.concat(
                        [outcome_history_participants(candidate, "model", lag) for lag in range(1, 6)],
                        ignore_index=True,
                    )
                    summary, gates = _slow_seed_evaluation(
                        human,
                        discovery_base_history,
                        candidate_history,
                        discovery_base_metrics,
                        candidate_metrics,
                        "discovery",
                    )
                    summary.update(source=source, rho=0.75, pi=pi, gamma=gamma, seed=seed, stage="mixture")
                    grid_rows.append(summary)
                    gates["source"] = source
                    gates["rho"] = 0.75
                    gates["pi"] = pi
                    gates["gamma"] = gamma
                    gates["seed"] = seed
                    grid_gates.append(gates)
                    print("mixture", source, pi, gamma, seed, summary["status"], flush=True)
    mixture_table = pd.DataFrame(grid_rows)
    mixture_aggregate = _aggregate_grid(
        mixture_table, ["source", "pi", "gamma"], required_seeds
    )
    mixture_aggregate["nonzero"] = mixture_aggregate.gamma > 0
    locked_mixture: dict[str, dict[str, object]] = {}
    for source in ("internal", "autonomous"):
        eligible = mixture_aggregate[
            (mixture_aggregate.source == source)
            & mixture_aggregate.nonzero
            & (mixture_aggregate.status == "passed")
        ].sort_values(["mean_candidate_mae", "gamma", "pi"])
        if eligible.empty:
            eligible = mixture_aggregate[
                (mixture_aggregate.source == source) & mixture_aggregate.nonzero
            ].sort_values(["mean_candidate_mae", "gamma", "pi"])
            status = "diagnostic_lock"
        else:
            status = "eligible"
        if not eligible.empty:
            row = eligible.iloc[0]
            locked_mixture[source] = {
                "pi": float(row.pi),
                "gamma": float(row.gamma),
                "status": status,
            }

    # Stage 1b: with mixture fixed, select rho on discovery sessions only.
    rho_rows: list[dict[str, object]] = []
    for source, mixture in locked_mixture.items():
        for rho in rho_grid:
            for seed in seeds:
                # Reuse summary rows already evaluated at rho=.75.
                reuse = mixture_table[
                    (mixture_table.source == source)
                    & np.isclose(mixture_table.rho, rho)
                    & np.isclose(mixture_table.pi, mixture["pi"])
                    & np.isclose(mixture_table.gamma, mixture["gamma"])
                    & (mixture_table.seed == seed)
                ]
                if len(reuse):
                    row = reuse.iloc[0].to_dict()
                else:
                    candidate, _ = _slow_candidate(
                        discovery_frame,
                        discovery_inputs,
                        discovery_t0,
                        model_parameters,
                        source=source,
                        rho=rho,
                        gamma=float(mixture["gamma"]),
                        pi=float(mixture["pi"]),
                        seed=seed,
                        difficulty_cdf=difficulty_cdf,
                    )
                    cm = _participant_metric_frame(candidate)
                    ch = pd.concat(
                        [outcome_history_participants(candidate, "model", lag) for lag in range(1, 6)],
                        ignore_index=True,
                    )
                    row, gates = _slow_seed_evaluation(
                        human,
                        discovery_base_history,
                        ch,
                        discovery_base_metrics,
                        cm,
                        "discovery",
                    )
                    row.update(source=source, rho=rho, pi=mixture["pi"], gamma=mixture["gamma"], seed=seed, stage="rho")
                    gates["source"] = source
                    gates["rho"] = rho
                    gates["pi"] = mixture["pi"]
                    gates["gamma"] = mixture["gamma"]
                    gates["seed"] = seed
                    grid_gates.append(gates)
                rho_rows.append(row)
                print("rho", source, rho, seed, row["status"], flush=True)
    rho_table = pd.DataFrame(rho_rows)
    rho_aggregate = _aggregate_grid(rho_table, ["source", "rho", "pi", "gamma"], required_seeds)
    locked_slow: dict[str, dict[str, object]] = {}
    for source in ("internal", "autonomous"):
        eligible = rho_aggregate[
            (rho_aggregate.source == source) & (rho_aggregate.status == "passed")
        ].sort_values(["mean_candidate_mae", "rho"])
        if eligible.empty:
            eligible = rho_aggregate[rho_aggregate.source == source].sort_values(
                ["mean_candidate_mae", "rho"]
            )
            status = "diagnostic_lock"
        else:
            status = "eligible"
        if not eligible.empty:
            row = eligible.iloc[0]
            locked_slow[source] = {
                "source": source,
                "rho": float(row.rho),
                "pi": float(row.pi),
                "gamma": float(row.gamma),
                "discovery_status": status,
                "discovery_mae": float(row.mean_candidate_mae),
            }
    eligible_locks = [
        value for value in locked_slow.values()
        if value["discovery_status"] == "eligible"
    ]
    winner_pool = eligible_locks if eligible_locks else list(locked_slow.values())
    discovery_winner = min(
        winner_pool,
        key=lambda value: (value["discovery_mae"], value["gamma"], value["rho"]),
    ) if winner_pool else None

    mixture_table.to_csv(output / "discovery_mixture_grid.csv", index=False)
    mixture_aggregate.to_csv(output / "discovery_mixture_seed_summary.csv", index=False)
    rho_table.to_csv(output / "discovery_rho_grid.csv", index=False)
    rho_aggregate.to_csv(output / "discovery_rho_seed_summary.csv", index=False)
    if grid_gates:
        pd.concat(grid_gates, ignore_index=True).to_csv(output / "discovery_protection_gates.csv", index=False)
    dump(
        output / "locked_parameters.json",
        {"mixture": locked_mixture, "slow": locked_slow, "discovery_winner": discovery_winner},
    )

    # Generate both discovery-locked slow sources on all rows.  Validation never
    # changes their parameters or selects their random seed.
    validation_rows: list[dict[str, object]] = []
    validation_gates: list[pd.DataFrame] = []
    lag_details: list[pd.DataFrame] = [human.assign(candidate="Human_full")]
    saved_slow: dict[tuple[str, int], tuple[pd.DataFrame, dict[str, np.ndarray]]] = {}
    for source, lock in locked_slow.items():
        for seed in seeds:
            candidate, trace = _slow_candidate(
                frame,
                inputs,
                t0,
                model_parameters,
                source=source,
                rho=float(lock["rho"]),
                gamma=float(lock["gamma"]),
                pi=float(lock["pi"]),
                seed=seed,
                difficulty_cdf=difficulty_cdf,
            )
            history = pd.concat(
                [outcome_history_participants(candidate, "model", lag) for lag in range(1, 6)],
                ignore_index=True,
            )
            candidate_metrics = _participant_metric_frame(candidate)
            summary, gates = _slow_seed_evaluation(
                human,
                baseline_history,
                history,
                baseline_metrics,
                candidate_metrics,
                "validation",
            )
            name = _candidate_name(source, float(lock["rho"]), float(lock["pi"]), float(lock["gamma"]), seed)
            summary.update(candidate=name, source=source, rho=lock["rho"], pi=lock["pi"], gamma=lock["gamma"], seed=seed)
            validation_rows.append(summary)
            gates["candidate"] = name
            gates["seed"] = seed
            validation_gates.append(gates)
            lag_details.append(history.assign(candidate=name))
            _write_model(
                output / "models" / name,
                candidate,
                trace,
                figures=seed == seeds[0],
            )
            saved_slow[(source, seed)] = (candidate, trace)
            print("validation", name, summary["status"], flush=True)

    validation_table = pd.DataFrame(validation_rows)
    validation_table.to_csv(output / "slow_validation_by_seed.csv", index=False)
    slow_seed_summary = _aggregate_grid(
        validation_table,
        ["source", "rho", "pi", "gamma"],
        required_seeds,
    ) if len(validation_table) else pd.DataFrame()
    slow_seed_summary.to_csv(output / "slow_validation_seed_summary.csv", index=False)
    if validation_gates:
        pd.concat(validation_gates, ignore_index=True).to_csv(output / "protection_gates.csv", index=False)

    winner_passed = False
    if discovery_winner is not None and not slow_seed_summary.empty:
        match = slow_seed_summary[
            (slow_seed_summary.source == discovery_winner["source"])
            & np.isclose(slow_seed_summary.rho, discovery_winner["rho"])
            & np.isclose(slow_seed_summary.pi, discovery_winner["pi"])
            & np.isclose(slow_seed_summary.gamma, discovery_winner["gamma"])
        ]
        winner_passed = bool(len(match) and match.iloc[0].status == "passed")

    # Stage 2: time-only internal-monitoring and objective-error upper-bound
    # controls.  They run even after a slow-state miss, but cannot be retained in
    # that case.
    time_grid_rows: list[dict[str, object]] = []
    time_gate_rows: list[pd.DataFrame] = []
    time_locked: dict[str, dict[str, object]] = {}
    time_saved: list[tuple[str, pd.DataFrame]] = []
    if discovery_winner is not None:
        winner_source = str(discovery_winner["source"])
        for awareness_source in ("internal", "oracle"):
            for rho_a in rho_a_grid:
                for b_a in b_a_grid:
                    for seed in seeds:
                        slow, trace = saved_slow[(winner_source, seed)]
                        parent_history = pd.concat(
                            [outcome_history_participants(slow, "model", lag) for lag in range(1, 6)],
                            ignore_index=True,
                        )
                        parent_metrics = _participant_metric_frame(slow)
                        if awareness_source == "internal":
                            parent_awareness_cdf = _awareness_calibration(
                                slow, trace["commitment_margin"], discovery
                            )
                            uncertainty = _calibration_for_rows(
                                trace["commitment_margin"].astype(float),
                                parent_awareness_cdf,
                                slow,
                                innovation=False,
                            )
                        else:
                            uncertainty = np.where(
                                slow.crossed.to_numpy(bool),
                                1.0 - slow.model_correct.to_numpy(float),
                                np.nan,
                            )
                        adjusted, awareness_state, centers = apply_awareness_rt(
                            slow, uncertainty, rho_a, b_a, discovery
                        )
                        history = pd.concat(
                            [outcome_history_participants(adjusted, "model", lag) for lag in range(1, 6)],
                            ignore_index=True,
                        )
                        summary, gates = _rt_seed_evaluation(
                            human,
                            parent_history,
                            history,
                            parent_metrics,
                            _participant_metric_frame(adjusted),
                            "discovery",
                        )
                        summary.update(
                            awareness_source=awareness_source,
                            rho_a=rho_a,
                            b_a=b_a,
                            seed=seed,
                        )
                        time_grid_rows.append(summary)
                        gates["awareness_source"] = awareness_source
                        gates["rho_a"] = rho_a
                        gates["b_a"] = b_a
                        gates["seed"] = seed
                        time_gate_rows.append(gates)
        time_grid = pd.DataFrame(time_grid_rows)
        time_grid.to_csv(output / "awareness_discovery_grid.csv", index=False)
        time_aggregate = _aggregate_grid(
            time_grid, ["awareness_source", "rho_a", "b_a"], required_seeds
        )
        time_aggregate.to_csv(output / "awareness_discovery_seed_summary.csv", index=False)
        for awareness_source in ("internal", "oracle"):
            eligible = time_aggregate[
                (time_aggregate.awareness_source == awareness_source)
                & (time_aggregate.status == "passed")
            ].sort_values(["mean_candidate_mae", "b_a", "rho_a"])
            if eligible.empty:
                eligible = time_aggregate[time_aggregate.awareness_source == awareness_source].sort_values(
                    ["mean_candidate_mae", "b_a", "rho_a"]
                )
                status = "diagnostic_lock"
            else:
                status = "eligible"
            if len(eligible):
                row = eligible.iloc[0]
                time_locked[awareness_source] = {
                    "rho_a": float(row.rho_a),
                    "b_a": float(row.b_a),
                    "discovery_status": status,
                    "oracle": awareness_source == "oracle",
                }
        dump(output / "locked_awareness_parameters.json", time_locked)
        if time_gate_rows:
            pd.concat(time_gate_rows, ignore_index=True).to_csv(output / "awareness_discovery_protection_gates.csv", index=False)

        awareness_validation_rows: list[dict[str, object]] = []
        for awareness_source, lock in time_locked.items():
            for seed in seeds:
                slow, trace = saved_slow[(winner_source, seed)]
                parent_history = pd.concat(
                    [outcome_history_participants(slow, "model", lag) for lag in range(1, 6)],
                    ignore_index=True,
                )
                parent_metrics = _participant_metric_frame(slow)
                if awareness_source == "internal":
                    parent_awareness_cdf = _awareness_calibration(
                        slow, trace["commitment_margin"], discovery
                    )
                    uncertainty = _calibration_for_rows(
                        trace["commitment_margin"].astype(float),
                        parent_awareness_cdf,
                        slow,
                        innovation=False,
                    )
                else:
                    uncertainty = np.where(
                        slow.crossed.to_numpy(bool),
                        1.0 - slow.model_correct.to_numpy(float),
                        np.nan,
                    )
                adjusted, awareness_state, centers = apply_awareness_rt(
                    slow, uncertainty, float(lock["rho_a"]), float(lock["b_a"]), discovery
                )
                history = pd.concat(
                    [outcome_history_participants(adjusted, "model", lag) for lag in range(1, 6)],
                    ignore_index=True,
                )
                summary, gates = _rt_seed_evaluation(
                    human,
                    parent_history,
                    history,
                    parent_metrics,
                    _participant_metric_frame(adjusted),
                    "validation",
                )
                name = f"dual_{winner_source}_{awareness_source}_rhoa{int(round(float(lock['rho_a'])*100)):03d}_ba{int(round(float(lock['b_a'])*1000)):03d}_seed{seed}"
                summary.update(candidate=name, awareness_source=awareness_source, seed=seed, **lock)
                if awareness_source == "oracle":
                    summary["retention_eligible"] = False
                else:
                    summary["retention_eligible"] = bool(winner_passed)
                awareness_validation_rows.append(summary)
                adjusted["awareness_source"] = awareness_source
                trace_out = dict(trace)
                trace_out["awareness_state"] = awareness_state.astype(np.float32)
                trace_out["uncertainty"] = uncertainty.astype(np.float32)
                _write_model(
                    output / "models" / name,
                    adjusted,
                    trace_out,
                    figures=seed == seeds[0],
                )
                lag_details.append(history.assign(candidate=name))
                time_saved.append((name, adjusted))
        awareness_validation = pd.DataFrame(awareness_validation_rows)
        awareness_validation.to_csv(output / "awareness_validation_by_seed.csv", index=False)
        if len(awareness_validation):
            _aggregate_grid(
                awareness_validation,
                ["awareness_source", "rho_a", "b_a"],
                required_seeds,
            ).to_csv(output / "awareness_validation_seed_summary.csv", index=False)

        # Location control: exactly the winner's slow state, applied only to
        # baseline RT.  The first seed is fixed in advance; it cannot alter any
        # baseline error transition.
        first_seed = seeds[0]
        _, winner_trace = saved_slow[(winner_source, first_seed)]
        best_control: tuple[float, pd.DataFrame, np.ndarray] | None = None
        for coefficient in b_a_grid:
            control, state, _ = apply_awareness_rt(
                baseline,
                winner_trace["vulnerability"],
                0.0,
                coefficient,
                discovery,
            )
            history = pd.concat(
                [outcome_history_participants(control, "model", lag) for lag in range(1, 6)],
                ignore_index=True,
            )
            fit = _history_fit(
                human,
                baseline_history,
                history,
                split="discovery",
                metric="outcome_rt_delta_s",
            )
            if best_control is None or float(fit["candidate_mae"]) < best_control[0]:
                best_control = (float(fit["candidate_mae"]), control, state)
        if best_control is not None:
            _, control, state = best_control
            control_name = "slow_state_time_only_location_control"
            control_trace = dict(baseline_trace)
            control_trace["awareness_state"] = state.astype(np.float32)
            control_trace["vulnerability"] = winner_trace["vulnerability"]
            _write_model(output / "models" / control_name, control, control_trace, figures=True)
            time_saved.append((control_name, control))

    histories = pd.concat(lag_details, ignore_index=True)
    histories.to_csv(output / "history_lag_participant_values.csv", index=False)
    summary_rows = []
    for keys, values in histories.groupby(["candidate", "split", "lag"], sort=False):
        for metric in ["outcome_error_delta", "outcome_rt_delta_s", "outcome_error_delta_current0", "outcome_error_delta_current1"]:
            mean, low, high, n = _bootstrap(values[metric])
            summary_rows.append(
                {
                    "candidate": keys[0],
                    "split": keys[1],
                    "lag": keys[2],
                    "metric": metric,
                    "mean": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "n_participants": n,
                }
            )
    pd.DataFrame(summary_rows).to_csv(output / "history_lag_summary.csv", index=False)
    if time_saved:
        _make_mechanism_figures(time_saved[:3], output)

    slow_formal = bool(winner_passed)
    internal_formal = False
    awareness_validation_file = output / "awareness_validation_seed_summary.csv"
    if awareness_validation_file.exists():
        aw = pd.read_csv(awareness_validation_file)
        match = aw[aw.awareness_source == "internal"]
        internal_formal = bool(slow_formal and len(match) and match.iloc[0].status == "passed")
    conclusion = (
        "慢速证据状态通过验证，内部不确定度时间状态也通过。"
        if internal_formal
        else "慢速证据状态通过，但内部不确定度时间状态未通过。"
        if slow_formal
        else "慢速证据状态没有通过预设验证；后续时间结果只能作为诊断，不能把组合模型判为成功。"
    )
    report = (
        "# 双时间尺度结果历史模型\n\n"
        f"本轮使用 {len(frame):,} 条连续试次和 {frame.user_id.nunique()} 名参与者。"
        "所有参数只根据较早 session 锁定，较晚 session 没有参与调参。\n\n"
        f"{conclusion}\n\n"
        "慢速状态比较了模型内部竞争困难和自主波动两种来源；它只改变进入 Wong–Wang 的证据。"
        "短暂状态比较了模型自身不确定度与完美知道上一题正误的上限；它只改变下一题反应时间。"
        "上限对照无论表现如何都不进入正式模型。\n\n"
        "完整逐试次结果、状态轨迹、保护检查和统一图形位于本目录。"
    )
    (output / "report_zh.md").write_text(report, encoding="utf-8")
    for path, expected in provenance.items():
        if sha256(ROOT / path) != expected:
            raise AssertionError(f"Frozen source changed during run: {path}")
    dump(
        output / "status.json",
        {
            "completed": True,
            "smoke": bool(args.smoke),
            "parent_replay": True,
            "slow_discovery_winner": discovery_winner,
            "slow_validation_passed": slow_formal,
            "internal_awareness_validation_passed": internal_formal,
            "oracle_retention_eligible": False,
            "source_unchanged": True,
        },
    )
    print(json.dumps({"output": str(output), "slow_passed": slow_formal, "dual_passed": internal_formal}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--smoke", action="store_true", help="Run a small, noninferential end-to-end check")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
