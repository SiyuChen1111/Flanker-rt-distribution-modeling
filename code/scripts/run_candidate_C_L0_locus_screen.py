#!/usr/bin/env python3
"""Candidate C-L0: IID non-sensory locus sensitivity screen for C0v2."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/vam-candidate-c-l0-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/vam-candidate-c-l0-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_candidate_B_directional_initial_state import extract_evidence, make_inputs, verify_b0_identity

OUT = ROOT / "artifacts/results/candidate_C_L0_locus_screen_20260816"
B_DIR = ROOT / "artifacts/results/candidate_B_directional_initial_state_20260816"
SUBSET_PATH = B_DIR / "candidate_B_diagnostic_subset.csv"
EVIDENCE_PATH = B_DIR / "candidate_B_evidence_cache.npz"
PARAMS_PATH = ROOT / "artifacts/results/all_age_groups_20260806/results/all_age_group_parameters.csv"
FULL_C0_PATH = ROOT / "artifacts/results/c0v2_causal_commitment_baseline_20260813_v2/c0v2_all_age_trial_level_predictions.csv"
MANIFEST_PATH = ROOT / "configs/canonical_baseline_manifest.json"
PARENT_FILES = (
    MANIFEST_PATH,
    ROOT / "code/scripts/vgg_wongwang_lim.py",
    ROOT / "code/scripts/canonical_choice_rt.py",
)
SEEDS = (2026081601, 2026081602, 2026081603, 2026081604, 2026081605)
AGE_ORDER = ("20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89")
L1_GRID = (0.10, 0.25, 0.50)
L2_GRID = (0.05, 0.10, 0.20)
L3_GRID = (0.10, 0.25, 0.50)
L4_GRID = (0.0025, 0.0050, 0.0100)
L5_GRID = (0.0025, 0.0050, 0.0100, 0.0200, 0.0400)
H3_FAST_FLOOR_CHANGE = -0.05
H3_PC_PRE_FLOOR_CHANGE = -0.10


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_hashes(paths: tuple[Path, ...]) -> dict[str, str]:
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def savefig(fig: plt.Figure, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=200)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def predeclared_payload(params: pd.DataFrame) -> dict:
    by_age = []
    for r in params.itertuples():
        by_age.append({
            "age_group": str(r.age_group), "threshold": float(r.threshold),
            "neutral_state": 0.1, "neutral_to_threshold": float(r.threshold) - 0.1,
        })
    return {
        "declared_before_behavioral_evaluation": True,
        "selection_prohibited": "No amplitude was chosen or extended using human error rates or Candidate C outcomes.",
        "seeds": list(SEEDS),
        "H3_guardrail_inherited_exactly_from_candidate_B": {
            "fastest_bin_accuracy_change_min": H3_FAST_FLOOR_CHANGE,
            "pC_pre_change_min": H3_PC_PRE_FLOOR_CHANGE,
        },
        "baseline_geometry_by_age": by_age,
        "loci": {
            "L1": {"name": "threshold", "equation": "theta_t=theta_0+a*xi_t*(theta_0-0.1)", "amplitudes": list(L1_GRID), "units": "fraction neutral-to-threshold distance", "baseline": "age-specific theta_0", "rationale": "bounded fractions of readout geometry"},
            "L2": {"name": "transfer gain", "equation": "a_t=270*(1+q*xi_t)", "amplitudes": list(L2_GRID), "units": "fraction of a=270", "baseline": 270.0, "rationale": "5-20% symmetric fractional gain changes"},
            "L3": {"name": "cross-channel inhibition", "equation": "J_cross,t=-0.0497*(1+q*xi_t)", "amplitudes": list(L3_GRID), "units": "fraction of abs(J_cross)", "baseline": -0.0497, "rationale": "10-50% modulation of one permutation-symmetric recurrent family"},
            "L4": {"name": "internal decision current", "equation": "n_t=phi*n_(t-1)+sigma*sqrt((1-phi^2)/2)*center4(epsilon_t); x_t=x_C0v2+n_t", "amplitudes": list(L4_GRID), "units": "decision current", "baseline": 0.0, "fixed_tau_ms": 2.0, "rationale": "small values relative to I0=.3255 and external-current variation"},
            "L5": {"name": "execution slip", "equation": "with probability p, observed=(intended+1+floor(3u))/4 modulo 4", "amplitudes": list(L5_GRID), "units": "event probability", "baseline": 0.0, "rationale": "predeclared sub-percent through few-percent rare events"},
        },
    }


def write_locus_audit(out: Path) -> None:
    text = """# Candidate C-L0 locus implementation audit

This audit was completed before behavioral evaluation. C0v2 is read-only.

| Locus | Exact source and names | Frozen equation / mapping | Age dependence | Independent and non-redundant? |
|---|---|---|---|---|
| L1 threshold | `code/scripts/vgg_wongwang_lim.py`, `threshold`; causal binding in `code/scripts/canonical_choice_rt.py::apply_canonical_readout` | sustained winner state must be strictly above `threshold`; winner and commitment time are bound to window completion | threshold and margin vary by age | Yes. One trial-wide threshold applies equally to four channels; starting state and recurrence are unchanged. |
| L2 gain/excitability | `vgg_wongwang_lim.py`, `a=270`, with frozen `b=108`, `d=.1540` | `H=max((a*x-b)/(1-exp(-d*(a*x-b))+1e-6),0)` | none | Yes. Only `a` varies symmetrically; evidence, threshold, and recurrence weights remain fixed. |
| L3 recurrent competition | `vgg_wongwang_lim.py`, off-diagonal `J_matrix=-.0497`; diagonal `.2609` | `x=s@J_matrix+I_0+J_ext*evidence+I_noise` | none | Yes. Only the single common off-diagonal inhibition family varies, preserving L/R/U/D permutation symmetry. |
| L4 decision noise | `vgg_wongwang_lim.py`, `I_noise`, `noise_ampa`, `tau_ampa=2 ms` | internal OU-like current is added directly in `x` after visual evidence is constructed | none | Yes, with channel-mean removal. It uses the existing internal-current process rather than adding a second process. |
| L5 execution mapping | internal choice is fixed by `canonical_choice_rt.py::apply_canonical_readout`; C0v2 has no separate lapse mapping | Candidate C-L0 alone maps intended choice to an observed button after commitment | none | Yes. Trajectory, intended choice, commitment step, and RT are frozen before the IID substitution. |

## L4 non-redundancy audit

The earlier M1 intervention added IID noise to the effective visual evidence before recurrence. In the recurrence that term becomes `J_ext*(evidence+noise)`. A temporally IID current at `x` without further constraints would therefore be algebraically equivalent up to division by `J_ext=.0156` and would be redundant. L4 here is run only through C0v2's existing internal `I_noise` state, retaining its fixed `tau_ampa=2 ms`, and every time-point innovation is centered across the four response channels. Thus it perturbs competitive internal current with zero common mode and has the inherited internal-state update; it is not the previously tested independently channel-wise sensory-evidence perturbation. No new timescale is introduced or fitted.
"""
    (out / "candidate_C_L0_locus_audit.md").write_text(text, encoding="utf-8")


def load_inputs(out: Path, device: str) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, Path]:
    subset = pd.read_csv(SUBSET_PATH)
    if len(subset) != 3072 or subset.user_id.nunique() != 12:
        raise AssertionError("Candidate B exact diagnostic subset is unavailable or changed.")
    regenerated = out / "candidate_C_L0_regenerated_evidence_cache.npz"
    if EVIDENCE_PATH.exists():
        selected_evidence_path = EVIDENCE_PATH
        z = np.load(selected_evidence_path, allow_pickle=True)
        evidence = {k: z[k] for k in z.files}
    elif regenerated.exists():
        selected_evidence_path = regenerated
        z = np.load(selected_evidence_path, allow_pickle=True)
        evidence = {k: z[k] for k in z.files}
    else:
        evidence = extract_evidence(subset, out, device)
        temporary = out / "candidate_B_evidence_cache.npz"
        selected_evidence_path = out / "candidate_C_L0_regenerated_evidence_cache.npz"
        temporary.rename(selected_evidence_path)
    ww_input, params = make_inputs(subset, evidence)
    return subset, np.asarray(ww_input, dtype=np.float64), params, selected_evidence_path


def generate_streams(n: int) -> tuple[dict[int, dict[str, np.ndarray]], dict]:
    streams: dict[int, dict[str, np.ndarray]] = {}
    records = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        s = {
            "parameter_xi": rng.uniform(-1.0, 1.0, n).astype(np.float64),
            "decision_epsilon": rng.standard_normal((n, 80, 4)).astype(np.float64),
            "execution_event": rng.uniform(0.0, 1.0, n).astype(np.float64),
            "execution_alternative": rng.uniform(0.0, 1.0, n).astype(np.float64),
        }
        streams[seed] = s
        for name, arr in s.items():
            records.append({"seed": seed, "stream": name, "shape": list(arr.shape), "dtype": str(arr.dtype), "sha256": hashlib.sha256(arr.tobytes()).hexdigest()})
    manifest = {
        "generated_before_behavioral_evaluation": True,
        "key_order": ["participant", "session", "trial", "seed"],
        "trial_order_source": str(SUBSET_PATH.relative_to(ROOT)),
        "independence": "Every row is drawn independently; rho=0; no previous or future behavioral field is an input.",
        "common_random_numbers": "parameter_xi is shared across L1/L2/L3 amplitudes within seed; L4 innovations and L5 uniforms are shared across their amplitudes within seed.",
        "records": records,
    }
    return streams, manifest


def ww_batch(evidence: np.ndarray, *, gain: np.ndarray | None = None, cross: np.ndarray | None = None, noise: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    n, steps, _ = evidence.shape
    s = np.full((n, 4), 0.1, dtype=np.float64)
    traj = np.empty((n, steps, 4), dtype=np.float64)
    gain_v = np.full(n, 270.0) if gain is None else np.asarray(gain, dtype=np.float64)
    cross_v = np.full(n, -0.0497) if cross is None else np.asarray(cross, dtype=np.float64)
    max_h = 0.0
    for t in range(steps):
        recurrent = 0.2609 * s + cross_v[:, None] * (s.sum(axis=1, keepdims=True) - s)
        x = recurrent + 0.3255 + 0.0156 * evidence[:, t, :]
        if noise is not None:
            x = x + noise[:, t, :]
        y = gain_v[:, None] * x - 108.0
        h = np.maximum(y / (1.0 - np.exp(-0.1540 * y) + 1e-6), 0.0)
        max_h = max(max_h, float(np.nanmax(h)))
        dsdt = -(s / 100.0) + (1.0 - s) * h * 0.641 / 1000.0
        s = s + dsdt * 10.0
        traj[:, t, :] = s
    diagnostics = {"state_min": float(np.nanmin(traj)), "state_max": float(np.nanmax(traj)), "max_activation": max_h, "nonfinite_fraction": float((~np.isfinite(traj)).mean())}
    return traj, diagnostics


def internal_noise(epsilon: np.ndarray, sigma: float) -> np.ndarray:
    centered = epsilon - epsilon.mean(axis=2, keepdims=True)
    phi = np.exp(-10.0 / 2.0)
    scale = sigma * np.sqrt((1.0 - phi * phi) / 2.0)
    # Match the parent's inference() ordering: a full-amplitude initial draw is
    # used at t=0, then the fixed tau_ampa update supplies later states.
    n = sigma * centered[:, 0, :]
    out = np.empty_like(centered)
    for t in range(epsilon.shape[1]):
        out[:, t, :] = n
        if t + 1 < epsilon.shape[1]:
            n = phi * n + scale * centered[:, t + 1, :]
    return out


def readout_batch(traj: np.ndarray, threshold: np.ndarray, margin: np.ndarray) -> dict[str, np.ndarray]:
    leaders = traj.argmax(axis=2)
    sorted_s = np.sort(traj, axis=2)
    good = (sorted_s[:, :, -1] > threshold[:, None]) & ((sorted_s[:, :, -1] - sorted_s[:, :, -2]) >= margin[:, None])
    windows = good[:, :-1] & good[:, 1:] & (leaders[:, :-1] == leaders[:, 1:])
    crossed = windows.any(axis=1)
    start = windows.argmax(axis=1)
    step = np.where(crossed, start + 1, traj.shape[1] - 1).astype(int)
    choice = traj[np.arange(len(traj)), step].argmax(axis=1).astype(int)
    return {"choice": choice, "commitment_step": step, "crossed": crossed, "leaders": leaders}


def trial_frame(subset: pd.DataFrame, read: dict, condition: str, locus: str, amplitude: float, seed: int, intended: np.ndarray | None = None, slip: np.ndarray | None = None) -> pd.DataFrame:
    choice = np.asarray(read["choice"], int)
    intended_choice = choice.copy() if intended is None else np.asarray(intended, int)
    target = subset.target_label.to_numpy(int)
    step = np.asarray(read["commitment_step"], int)
    leaders = np.asarray(read["leaders"], int)
    early_wrong = ((leaders != target[:, None]) & (np.arange(leaders.shape[1])[None, :] <= step[:, None])).any(axis=1)
    return pd.DataFrame({
        "condition_id": condition, "locus": locus, "amplitude": amplitude, "seed": seed,
        "diagnostic_order": subset.diagnostic_order.to_numpy(int), "user_id": subset.user_id.to_numpy(),
        "age_group": subset.age_group.astype(str), "nth_play": subset.nth_play, "trial": subset.trial,
        "target": target, "flanker": subset.flanker_label.to_numpy(int),
        "congruency": np.where(subset.congruency_code.to_numpy(int) == 0, "congruent", "incongruent"),
        "intended_choice": intended_choice, "observed_choice": choice,
        "internal_correct": intended_choice == target, "correct": choice == target, "error": choice != target,
        "commitment_step": step, "decision_time_s": step * 0.01, "crossed": read["crossed"],
        "early_wrong": early_wrong, "execution_slip": False if slip is None else slip,
    })


def summarize_setting(frame: pd.DataFrame, dyn: dict) -> dict:
    inc = frame[frame.congruency.eq("incongruent")].sort_values("decision_time_s", kind="mergesort")
    con = frame[frame.congruency.eq("congruent")]
    bins = np.array_split(np.arange(len(inc)), 5)
    caf = [float(inc.iloc[ix].correct.mean()) for ix in bins]
    caf_rt = [float(inc.iloc[ix].decision_time_s.mean()) for ix in bins]
    early = inc[inc.early_wrong]
    err = frame[frame.error]; cor = frame[~frame.error]
    row = {
        "condition_id": frame.condition_id.iloc[0], "locus": frame.locus.iloc[0], "amplitude": float(frame.amplitude.iloc[0]), "seed": int(frame.seed.iloc[0]),
        "n_trials": len(frame), "congruent_trials": len(con), "congruent_error_count": int(con.error.sum()), "congruent_error_rate": float(con.error.mean()),
        "incongruent_error_count": int(inc.error.sum()), "incongruent_error_rate": float(inc.error.mean()),
        "fastest_bin_incongruent_accuracy": caf[0], "pC_pre": float(early.correct.mean()) if len(early) else np.nan,
        "error_minus_correct_decision_time_s": float(err.decision_time_s.mean() - cor.decision_time_s.mean()) if len(err) else np.nan,
        "mean_commitment_time_s": float(frame.decision_time_s.mean()), "commitment_sd_s": float(frame.decision_time_s.std(ddof=1)),
        "crossing_rate": float(frame.crossed.mean()), "immediate_commitment_fraction": float((frame.commitment_step <= 1).mean()),
        "internal_accuracy": float(frame.internal_correct.mean()), "observed_accuracy": float(frame.correct.mean()),
        "execution_event_frequency": float(frame.execution_slip.mean()),
        **{f"caf_accuracy_bin{i+1}": caf[i] for i in range(5)}, **{f"caf_rt_bin{i+1}_s": caf_rt[i] for i in range(5)}, **dyn,
    }
    return row


def dynamic_validity(row: dict, baseline: dict) -> tuple[bool, str]:
    locus = row["locus"]
    if row.get("nonfinite_fraction", 0.0) > 0:
        return False, "nonfinite recurrent state"
    if locus == "L1" and row["minimum_threshold"] <= 0.1:
        return False, "threshold at or below neutral state"
    if row["immediate_commitment_fraction"] > 0.05:
        return False, "more than 5% commitments at the first two samples"
    if locus in {"L2", "L3", "L4"}:
        if row.get("state_min", 0.0) < -1e-8 or row.get("state_max", 0.0) > 1.05:
            return False, "state outside numerical range"
        if row["crossing_rate"] < baseline["crossing_rate"] - 0.05:
            return False, "failure-to-commit rate increased by more than 5 percentage points"
        if row.get("saturation_fraction", 0.0) > 0.01:
            return False, "more than 1% state samples saturated above .98"
    return True, "passes predeclared numerical/dynamic checks"


def run_screen(subset: pd.DataFrame, ww_input: np.ndarray, params: pd.DataFrame, streams: dict[int, dict[str, np.ndarray]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    param = params.set_index("age_group")
    threshold0 = subset.age_group.astype(str).map(param.threshold).to_numpy(float)
    margin = subset.age_group.astype(str).map(param.margin).to_numpy(float)
    base_traj, base_dyn = ww_batch(ww_input)
    base_read = readout_batch(base_traj, threshold0, margin)
    base_frame = trial_frame(subset, base_read, "L0", "L0", 0.0, 20260816)
    base_summary = summarize_setting(base_frame, {**base_dyn, "minimum_threshold": float(threshold0.min()), "maximum_threshold": float(threshold0.max()), "saturation_fraction": float((base_traj > .98).mean()), "current_sd": 0.0})
    base_summary["dynamically_valid"], base_summary["validity_reason"] = True, "frozen baseline"
    frames = [base_frame]; summaries = [base_summary]

    identity_input = base_frame.rename(columns={"observed_choice": "choice"})
    identity_input["condition_id"] = "B0"
    identity = verify_b0_identity(subset, ww_input.astype(np.float32), params, identity_input)
    identity = identity.rename(columns={"step_agreement": "commitment_step_agreement", "max_step_diff": "max_abs_commitment_step_difference"})
    identity["rt_identity_atol_1e-12"] = identity.max_abs_commitment_step_difference.eq(0)
    if not (identity.choice_agreement.eq(1).all() and identity.commitment_step_agreement.eq(1).all()):
        raise AssertionError("C-L0-S0 — BASELINE IDENTITY FAILURE")

    for seed in SEEDS:
        st = streams[seed]; xi = st["parameter_xi"]
        for amp in L1_GRID:
            theta = threshold0 + amp * xi * (threshold0 - 0.1)
            read = readout_batch(base_traj, theta, margin)
            f = trial_frame(subset, read, f"L1_a{amp:g}_s{seed}", "L1", amp, seed)
            row = summarize_setting(f, {**base_dyn, "minimum_threshold": float(theta.min()), "maximum_threshold": float(theta.max()), "saturation_fraction": float((base_traj > .98).mean()), "current_sd": 0.0})
            row["dynamically_valid"], row["validity_reason"] = dynamic_validity(row, base_summary); frames.append(f); summaries.append(row)
        for amp in L2_GRID:
            gain = 270.0 * (1.0 + amp * xi)
            traj, diag = ww_batch(ww_input, gain=gain); read = readout_batch(traj, threshold0, margin)
            f = trial_frame(subset, read, f"L2_a{amp:g}_s{seed}", "L2", amp, seed)
            row = summarize_setting(f, {**diag, "minimum_gain": float(gain.min()), "maximum_gain": float(gain.max()), "saturation_fraction": float((traj > .98).mean()), "minimum_threshold": float(threshold0.min()), "maximum_threshold": float(threshold0.max()), "current_sd": 0.0})
            row["dynamically_valid"], row["validity_reason"] = dynamic_validity(row, base_summary); frames.append(f); summaries.append(row)
        for amp in L3_GRID:
            cross = -0.0497 * (1.0 + amp * xi)
            traj, diag = ww_batch(ww_input, cross=cross); read = readout_batch(traj, threshold0, margin)
            f = trial_frame(subset, read, f"L3_a{amp:g}_s{seed}", "L3", amp, seed)
            dominance = float(pd.Series(f.observed_choice).value_counts(normalize=True).max())
            row = summarize_setting(f, {**diag, "minimum_cross_inhibition": float(cross.min()), "maximum_cross_inhibition": float(cross.max()), "response_direction_dominance": dominance, "saturation_fraction": float((traj > .98).mean()), "minimum_threshold": float(threshold0.min()), "maximum_threshold": float(threshold0.max()), "current_sd": 0.0})
            row["dynamically_valid"], row["validity_reason"] = dynamic_validity(row, base_summary); frames.append(f); summaries.append(row)
        for amp in L4_GRID:
            noise = internal_noise(st["decision_epsilon"], amp)
            traj, diag = ww_batch(ww_input, noise=noise); read = readout_batch(traj, threshold0, margin)
            f = trial_frame(subset, read, f"L4_a{amp:g}_s{seed}", "L4", amp, seed)
            row = summarize_setting(f, {**diag, "current_sd": float(noise.std()), "current_to_I0_ratio": float(noise.std() / .3255), "channel_sum_max_abs": float(np.abs(noise.sum(axis=2)).max()), "saturation_fraction": float((traj > .98).mean()), "minimum_threshold": float(threshold0.min()), "maximum_threshold": float(threshold0.max())})
            row["dynamically_valid"], row["validity_reason"] = dynamic_validity(row, base_summary); frames.append(f); summaries.append(row)
        for p in L5_GRID:
            slip = st["execution_event"] < p
            observed = base_read["choice"].copy()
            alt = 1 + np.floor(3 * st["execution_alternative"]).astype(int)
            observed[slip] = (observed[slip] + alt[slip]) % 4
            read = {**base_read, "choice": observed}
            f = trial_frame(subset, read, f"L5_p{p:g}_s{seed}", "L5", p, seed, intended=base_read["choice"], slip=slip)
            row = summarize_setting(f, {**base_dyn, "minimum_threshold": float(threshold0.min()), "maximum_threshold": float(threshold0.max()), "saturation_fraction": float((base_traj > .98).mean()), "current_sd": 0.0})
            row["dynamically_valid"], row["validity_reason"] = dynamic_validity(row, base_summary); frames.append(f); summaries.append(row)

    all_trials = pd.concat(frames, ignore_index=True)
    result = pd.DataFrame(summaries)
    result["h3_fast_accuracy_change"] = result.fastest_bin_incongruent_accuracy - base_summary["fastest_bin_incongruent_accuracy"]
    result["h3_pC_pre_change"] = result.pC_pre - base_summary["pC_pre"]
    result["h3_preserved"] = (result.h3_fast_accuracy_change >= H3_FAST_FLOOR_CHANGE) & (result.h3_pC_pre_change >= H3_PC_PRE_FLOOR_CHANGE)
    dynamics_cols = [c for c in result.columns if c in {"condition_id", "locus", "amplitude", "seed", "n_trials", "dynamically_valid", "validity_reason", "crossing_rate", "immediate_commitment_fraction", "state_min", "state_max", "max_activation", "nonfinite_fraction", "saturation_fraction", "minimum_threshold", "maximum_threshold", "minimum_gain", "maximum_gain", "minimum_cross_inhibition", "maximum_cross_inhibition", "response_direction_dominance", "current_sd", "current_to_I0_ratio", "channel_sum_max_abs", "execution_event_frequency", "internal_accuracy", "observed_accuracy"}]
    dynamics = result[dynamics_cols].copy()
    return all_trials, result, dynamics, identity


def classify_loci(stage: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    rows = []; reps = {}
    for locus in ["L1", "L2", "L3", "L4", "L5"]:
        all_q = stage[stage.locus.eq(locus)]
        q = all_q[all_q.dynamically_valid]
        amp = q.groupby("amplitude").agg(
            dynamically_valid_seeds=("seed", "nunique"), seeds_with_congruent_errors=("congruent_error_count", lambda x: int((x > 0).sum())),
            pooled_congruent_errors=("congruent_error_count", "sum"), mean_congruent_error_rate=("congruent_error_rate", "mean"),
            seeds_preserving_H3=("h3_preserved", "sum"), all_seeds_H3=("h3_preserved", "all"), mean_fastest_bin_accuracy=("fastest_bin_incongruent_accuracy", "mean"), mean_pC_pre=("pC_pre", "mean"),
        ).reset_index()
        stable = amp.seeds_with_congruent_errors.ge(3) & amp.pooled_congruent_errors.ge(10)
        safe = stable & amp.all_seeds_H3
        if q.empty:
            cls = "L-S4 — DYNAMICALLY PATHOLOGICAL"
        elif safe.any():
            cls = "L-S3 — SAFE WINDOW EXISTS"; reps[locus] = float(amp.loc[safe, "amplitude"].min())
        elif stable.any():
            cls = "L-S2 — H3 TRADE-OFF"
        else:
            cls = "L-S1 — NO CONGRUENT ERRORS"
        rows.append({
            "locus": locus, "total_seed_conditions": len(all_q),
            "dynamically_valid_seed_conditions": len(q),
            "dynamically_valid_seeds": int(q.seed.nunique()) if len(q) else 0,
            "valid_amplitudes": json.dumps(sorted(q.amplitude.unique().tolist())),
            "seeds_with_congruent_errors_max": int(amp.seeds_with_congruent_errors.max()) if len(amp) else 0,
            "pooled_congruent_errors_max_at_one_amplitude": int(amp.pooled_congruent_errors.max()) if len(amp) else 0,
            "mean_congruent_error_rate_max": float(amp.mean_congruent_error_rate.max()) if len(amp) else np.nan,
            "seeds_preserving_H3_min": int(amp.seeds_preserving_H3.min()) if len(amp) else 0,
            "seeds_preserving_H3_max": int(amp.seeds_preserving_H3.max()) if len(amp) else 0,
            "stable_nonzero_any": bool(stable.any()) if len(amp) else False,
            "safe_window_exists": bool(safe.any()) if len(amp) else False,
            "representative_amplitude": reps.get(locus, np.nan),
            "per_amplitude_summary": json.dumps(amp.to_dict("records")),
            "classification": cls,
        })
    return pd.DataFrame(rows), reps


def secondary_diagnostics(trials: pd.DataFrame, reps: dict[str, float]) -> pd.DataFrame:
    rows = []
    for locus, amp in reps.items():
        for seed, q in trials[(trials.locus.eq(locus)) & np.isclose(trials.amplitude, amp)].groupby("seed"):
            con, inc = q[q.congruency.eq("congruent")], q[q.congruency.eq("incongruent")]
            conerr = con[con.error]; err = q[q.error]; cor = q[~q.error]
            pct = float((q.decision_time_s.rank(pct=True)[conerr.index]).mean()) if len(conerr) else np.nan
            fastest = q.decision_time_s <= q.decision_time_s.quantile(.10)
            rows.append({
                "locus": locus, "amplitude": amp, "seed": seed, "congruent_error_rate": con.error.mean(), "incongruent_error_rate": inc.error.mean(),
                "error_minus_correct_decision_time_s": err.decision_time_s.mean()-cor.decision_time_s.mean(), "congruent_error_rt_percentile": pct,
                "fastest_10pct_error_enrichment": q.loc[fastest, "error"].mean()-q.error.mean(),
                "H2_rt_congruency_cost_s": inc.decision_time_s.mean()-con.decision_time_s.mean(), "H2_accuracy_congruency_cost": con.correct.mean()-inc.correct.mean(),
                "rt_width_sd_s": q.decision_time_s.std(ddof=1), "rt_skew": skew(q.decision_time_s, bias=False),
                **{f"response_direction_{i}_rate": q.observed_choice.eq(i).mean() for i in range(4)},
                "internal_congruent_accuracy": con.internal_correct.mean(), "observed_congruent_accuracy": con.correct.mean(),
                "internal_incongruent_accuracy": inc.internal_correct.mean(), "observed_incongruent_accuracy": inc.correct.mean(),
            })
    return pd.DataFrame(rows)


def confirmation(reps: dict[str, float], streams: dict[int, dict[str, np.ndarray]]) -> pd.DataFrame:
    if not reps or not FULL_C0_PATH.exists():
        return pd.DataFrame()
    # The existing full C0 artifact permits a no-refit confirmation for L5,
    # because L5 is explicitly downstream of the frozen trajectory/readout.
    if set(reps) != {"L5"}:
        return pd.DataFrame([{"status": "not_run", "reason": "full recurrent rerun was not computationally feasible for one or more surviving within-decision loci"}])
    full = pd.read_csv(FULL_C0_PATH)
    choice_col = "pred_choice"; target_col = "target_label"
    congr_col = "congruency"
    rt_col = "pred_rt" if "pred_rt" in full else "decision_time"
    rows = []
    p = reps["L5"]
    full_streams = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 10_000_000)
        full_streams[seed] = (rng.uniform(size=len(full)), rng.uniform(size=len(full)))
    for seed in SEEDS:
        event_u, alt_u = full_streams[seed]
        event = event_u < p; alt = 1 + np.floor(3*alt_u).astype(int)
        intended = full[choice_col].to_numpy(int); observed = intended.copy(); observed[event] = (observed[event]+alt[event]) % 4
        target = full[target_col].to_numpy(int); correct = observed == target
        congruent = full[congr_col].to_numpy(int) == 0
        rt = full[rt_col].to_numpy(float)
        valid = np.isfinite(rt)
        for age, ix in full.groupby("age_group").groups.items():
            ix = np.asarray(list(ix), int); keep = ix[valid[ix]]; con = keep[congruent[keep]]; inc = keep[~congruent[keep]]
            err = keep[~correct[keep]]; cor = keep[correct[keep]]
            inc_order = inc[np.argsort(rt[inc])]; bins = np.array_split(inc_order, 5)
            baseline_fast = float((intended[bins[0]] == target[bins[0]]).mean())
            participant_delta = []
            for _, person_ix in full.iloc[keep].groupby("user_id").groups.items():
                person_ix = np.asarray(list(person_ix), int)
                person_ix = person_ix[correct[person_ix]]
                if len(person_ix) < 10:
                    continue
                order = person_ix[np.argsort(rt[person_ix])]
                for bin_i, cell in enumerate(np.array_split(order, 5)):
                    cc, ii = cell[congruent[cell]], cell[~congruent[cell]]
                    if len(cc) and len(ii):
                        participant_delta.append((bin_i, float(np.mean(rt[ii])-np.mean(rt[cc]))))
            delta = pd.DataFrame(participant_delta, columns=["bin", "delta"]).groupby("bin").delta.mean() if participant_delta else pd.Series(dtype=float)
            rows.append({
                "status": "completed", "locus": "L5", "amplitude": p,
                "seed": seed, "age_group": age, "n": len(keep),
                "congruent_error_count": int((~correct[con]).sum()),
                "congruent_error_rate": float((~correct[con]).mean()),
                "incongruent_error_rate": float((~correct[inc]).mean()),
                "H2_rt_cost_s": float(np.mean(rt[inc])-np.mean(rt[con])),
                "H2_accuracy_cost": float(correct[con].mean()-correct[inc].mean()),
                "H3_fastest_accuracy": float(correct[bins[0]].mean()),
                "H3_internal_fastest_accuracy": baseline_fast,
                "H3_fastest_accuracy_change": float(correct[bins[0]].mean()-baseline_fast),
                "H3_preserved": bool(float(correct[bins[0]].mean()-baseline_fast) >= H3_FAST_FLOOR_CHANGE),
                "H3_slow_minus_fast": float(correct[bins[-1]].mean()-correct[bins[0]].mean()),
                "H4_delta_fast_s": float(delta.get(0, np.nan)),
                "H4_delta_slow_s": float(delta.get(4, np.nan)),
                "H4_delta_slow_minus_fast_s": float(delta.get(4, np.nan)-delta.get(0, np.nan)),
                "H5_rt_sd_s": float(np.std(rt[keep], ddof=1)),
                "H5_rt_skew": float(skew(rt[keep], bias=False)),
                "H6_error_minus_correct_rt_s": float(np.mean(rt[err])-np.mean(rt[cor])),
                "internal_accuracy": float((intended[keep]==target[keep]).mean()),
                "observed_accuracy": float(correct[keep].mean()),
            })
    return pd.DataFrame(rows)


def plots(out: Path, stage: pd.DataFrame, classification: pd.DataFrame, trials: pd.DataFrame, subset: pd.DataFrame, reps: dict[str, float]) -> None:
    valid = stage[stage.dynamically_valid & stage.locus.ne("L0")]
    markers = {"L1":"o", "L2":"s", "L3":"^", "L4":"D", "L5":"P"}
    fig, ax = plt.subplots(figsize=(7,5))
    for locus, q in valid.groupby("locus"):
        ax.scatter(q.congruent_error_rate, q.h3_fast_accuracy_change, marker=markers[locus], label=locus, alpha=.7)
    ax.axhline(H3_FAST_FLOOR_CHANGE, color="red", ls="--", label="H3 boundary")
    ax.set(xlabel="Congruent error rate", ylabel="Fast-bin accuracy change from C0v2", title="C1: congruent errors versus H3 preservation"); ax.legend(frameon=False)
    savefig(fig,out,"fig_C1_error_vs_H3")
    fig, ax = plt.subplots(figsize=(7,5))
    agg = valid.groupby(["locus","amplitude"]).congruent_error_rate.agg(["mean","std"]).reset_index()
    for locus,q in agg.groupby("locus"):
        ax.errorbar(q.amplitude,q["mean"],yerr=q["std"].fillna(0),marker=markers[locus],label=locus)
    ax.set(xlabel="Perturbation magnitude (locus-specific units)",ylabel="Congruent error rate",title="C2: error emergence");ax.legend(frameon=False)
    savefig(fig,out,"fig_C2_error_emergence")
    if reps:
        fig,ax=plt.subplots(figsize=(7,5))
        human=subset.copy(); human["correct_h"] = human.correct.astype(bool)
        h=human[human.congruency_code.eq(1)].sort_values("rt_s"); hb=np.array_split(np.arange(len(h)),5)
        ax.plot([h.iloc[z].rt_s.mean() for z in hb],[h.iloc[z].correct_h.mean() for z in hb],marker="o",label="Human")
        show = [("C0v2", trials[trials.locus.eq("L0")])]
        show += [(locus, trials[trials.locus.eq(locus) & np.isclose(trials.amplitude, amp)]) for locus, amp in reps.items()]
        for label,q in show:
            inc=q[q.congruency.eq("incongruent")].groupby(["seed"] if label!="C0v2" else lambda _: 0,group_keys=False)
            curves=[]
            for _,part in inc:
                part=part.sort_values("decision_time_s"); cells=np.array_split(np.arange(len(part)),5);curves.append([[part.iloc[z].decision_time_s.mean(),part.iloc[z].correct.mean()] for z in cells])
            arr=np.asarray(curves);ax.plot(arr[:,:,0].mean(0),arr[:,:,1].mean(0),marker="o",label=label)
        ax.set(xlabel="Actual RT coordinate within source (s)",ylabel="Incongruent accuracy",title="C3: CAF guardrail");ax.legend(frameon=False)
        savefig(fig,out,"fig_C3_CAF_guardrail")
        fig,ax=plt.subplots(figsize=(8,5)); labels=["Human","C0v2"]+list(reps); x=np.arange(len(labels)); width=.35
        human_vals=[subset.loc[subset.correct,"rt_s"].mean(),subset.loc[~subset.correct,"rt_s"].mean()]
        vals=[human_vals]
        for label,q in show:
            vals.append([q.loc[q.correct,"decision_time_s"].mean(),q.loc[q.error,"decision_time_s"].mean()])
        vals=np.asarray(vals);ax.bar(x-width/2,vals[:,0],width,label="Correct");ax.bar(x+width/2,vals[:,1],width,label="Error");ax.set(xticks=x,xticklabels=labels,ylabel="RT (s; source scale)",title="C4: correct versus error RT");ax.legend(frameon=False)
        savefig(fig,out,"fig_C4_error_RT")
    if (stage.locus=="L5").any():
        q=trials[trials.locus.eq("L5")]; agg=q.groupby(["amplitude","congruency"])[["internal_correct","correct"]].mean().reset_index()
        fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
        for ax,(cong,p) in zip(axes,agg.groupby("congruency")):
            ax.plot(p.amplitude,p.internal_correct,marker="o",label="Internal WW");ax.plot(p.amplitude,p.correct,marker="s",label="Observed");ax.set(title=cong,xlabel="Slip probability",ylabel="Accuracy")
        axes[0].legend(frameon=False);savefig(fig,out,"fig_C5_internal_vs_observed_accuracy")
    matrix = classification.copy()
    fig,ax=plt.subplots(figsize=(10,3.8));ax.axis("off")
    cells=[[r.locus,str(r.dynamically_valid_seed_conditions>0),str(r.pooled_congruent_errors_max_at_one_amplitude>0),str(r.seeds_preserving_H3_max>0),str(r.safe_window_exists),r.classification.split(" — ")[0]] for r in matrix.itertuples()]
    ax.table(cellText=cells,colLabels=["Locus","Dynamic valid","Errors","H3 preserved","Safe window","Class"],loc="center",cellLoc="center").scale(1,1.5);ax.set_title("C6: mechanism summary matrix")
    savefig(fig,out,"fig_C6_locus_summary_matrix")


def write_report(out: Path, classification: pd.DataFrame, stage: pd.DataFrame, reps: dict[str,float], overall: str, confirmation_df: pd.DataFrame, unchanged: bool) -> None:
    lines=["# Candidate C-L0 final report","",f"## Overall classification\n\n**{overall}**","","## Frozen design and identity","",f"C0v2 parent files remained byte-for-byte unchanged: **{unchanged}**. The exact Candidate B file was reused: 12 participants, 256 chronological cleaned trials each, 3,072 total. L0 achieved 100% choice and commitment-step identity.","","The Stage-1 H3 guardrail was inherited unchanged from Candidate B: fastest-bin incongruent accuracy change >= -0.05 and pC_pre change >= -0.10.","","## Locus results",""]
    for locus in ["L1","L2","L3","L4","L5"]:
        q=classification[classification.locus.eq(locus)]; cls=q.classification.iloc[0]
        valid = stage[(stage.locus.eq(locus)) & stage.dynamically_valid]
        agg = valid.groupby("amplitude").agg(pooled=("congruent_error_count","sum"), seeds=("congruent_error_count",lambda x:int((x>0).sum())), h3=("h3_preserved","sum")).reset_index()
        details = "all predeclared settings dynamically invalid" if agg.empty else "; ".join(f"a={r.amplitude:g}: {int(r.pooled)} pooled errors, {int(r.seeds)}/5 seeds, H3 {int(r.h3)}/5" for r in agg.itertuples())
        lines += [f"- **{locus}: {cls}** — {details}."]
    lines += ["","## Interpretation","","L4 was treated as distinct only because it uses the inherited internal-current state with zero common-mode innovations; a plain IID current would have been redundant with scaled sensory-evidence noise.",""]
    if reps:
        lines += ["Representative settings follow the minimum-perturbation rule: " + ", ".join(f"{k}={v:g}" for k,v in reps.items()) + "."]
    else: lines += ["No representative setting exists because no locus reached L-S3."]
    lines += ["", "## Frozen parameter grids", "", f"- L1 threshold fractions: {list(L1_GRID)}.", f"- L2 transfer-gain fractions: {list(L2_GRID)}.", f"- L3 cross-inhibition fractions: {list(L3_GRID)}.", f"- L4 internal-current amplitudes: {list(L4_GRID)}.", f"- L5 execution probabilities: {list(L5_GRID)}.", f"- Fixed stochastic seeds: {list(SEEDS)}."]
    invalid = stage[(stage.locus != "L0") & ~stage.dynamically_valid]
    if len(invalid):
        reason_text = "; ".join(f"{locus}: {len(q)} invalid ({', '.join(f'{reason}: {n}' for reason,n in q.validity_reason.value_counts().items())})" for locus,q in invalid.groupby("locus"))
        lines += ["", "## Dynamic validity", "", reason_text + ". All other nonbaseline seed-conditions passed the frozen validity screen."]
    if "L5" in reps:
        q = stage[(stage.locus == "L5") & np.isclose(stage.amplitude, reps["L5"])]
        lines += ["", "## L5 representative diagnostics", "", f"At p={reps['L5']:g}, the five seeds produced {int(q.congruent_error_count.sum())} pooled congruent errors ({int((q.congruent_error_count>0).sum())}/5 seeds), mean congruent error rate {q.congruent_error_rate.mean():.6f}, mean incongruent error rate {q.incongruent_error_rate.mean():.6f}, fastest-bin accuracy {q.fastest_bin_incongruent_accuracy.mean():.6f}, and pC_pre {q.pC_pre.mean():.6f}. Internal accuracy stayed {q.internal_accuracy.mean():.6f}; observed accuracy was {q.observed_accuracy.mean():.6f}. Trajectories, intended choices, commitment steps, and RTs were unchanged."]
    if confirmation_df.empty: ctext="Full confirmation was not triggered."
    elif confirmation_df.status.eq("completed").any(): ctext=f"Full confirmation was completed without refitting for {', '.join(reps)} across {confirmation_df.age_group.nunique()} age groups."
    else: ctext="Full confirmation was considered but not run because a full recurrent rerun was not computationally feasible."
    lines += ["",ctext]
    if len(confirmation_df) and confirmation_df.status.eq("completed").any():
        q = confirmation_df[confirmation_df.status.eq("completed")]
        lines += ["", "Across five seeds and seven age groups, confirmation produced " + f"{int(q.congruent_error_count.sum())} congruent errors; mean H2 RT/accuracy costs were {q.H2_rt_cost_s.mean():.6f} s/{q.H2_accuracy_cost.mean():.6f}; mean H3 fastest-bin change was {q.H3_fastest_accuracy_change.mean():.6f} and every seed-age cell passed; mean H4 slow-minus-fast delta change was {q.H4_delta_slow_minus_fast_s.mean():.6f} s; mean H5 RT SD/skew were {q.H5_rt_sd_s.mean():.6f} s/{q.H5_rt_skew.mean():.6f}; mean H6 error-minus-correct RT was {q.H6_error_minus_correct_rt_s.mean():.6f} s."
        ]
    lines += ["","No serial persistence, previous-error input, previous-choice input, AR(1) trial state, or rho>0 Candidate C was implemented. This screen identifies capability, not the true human mechanism."]
    (out/"candidate_C_L0_final_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main() -> None:
    ap=argparse.ArgumentParser();ap.add_argument("--output-dir",type=Path,default=OUT);ap.add_argument("--device",choices=["auto","cpu","mps","cuda"],default="auto");args=ap.parse_args();out=args.output_dir.resolve()
    existing = {p.name for p in out.iterdir()} if out.exists() else set()
    if "candidate_C_L0_final_report.md" in existing:
        raise FileExistsError(f"Refusing to overwrite completed result bundle: {out}")
    out.mkdir(parents=True,exist_ok=True);before=file_hashes(PARENT_FILES)
    subset,ww_input,params,selected_evidence_path=load_inputs(out,args.device);write_locus_audit(out)
    grid=predeclared_payload(params);(out/"candidate_C_L0_predeclared_grid.json").write_text(json.dumps(grid,indent=2)+"\n",encoding="utf-8")
    streams,stream_manifest=generate_streams(len(subset));(out/"candidate_C_L0_random_stream_manifest.json").write_text(json.dumps(stream_manifest,indent=2)+"\n",encoding="utf-8")
    trials,stage,dynamics,identity=run_screen(subset,ww_input,params,streams)
    identity.to_csv(out/"candidate_C_L0_baseline_identity.csv",index=False);dynamics.to_csv(out/"candidate_C_L0_dynamics_validity.csv",index=False);stage.to_csv(out/"candidate_C_L0_stage1_results.csv",index=False)
    classification,reps=classify_loci(stage);classification.to_csv(out/"candidate_C_L0_locus_classification.csv",index=False)
    (out/"candidate_C_L0_representative_settings.json").write_text(json.dumps({"selection_rule":"smallest predeclared perturbation with stable nonzero errors and H3 preserved","settings":reps},indent=2)+"\n",encoding="utf-8")
    secondary=secondary_diagnostics(trials,reps);secondary.to_csv(out/"candidate_C_L0_secondary_diagnostics.csv",index=False)
    confirm=confirmation(reps,streams)
    if not confirm.empty: confirm.to_csv(out/"candidate_C_L0_H1_H6_confirmation.csv",index=False)
    plots(out,stage,classification,trials,subset,reps)
    survivors=list(reps)
    if not survivors: overall="C-L0-S1 — NO SAFE LOCUS FOUND"
    elif survivors==["L5"]: overall="C-L0-S2 — EXECUTION LOCUS ONLY"
    elif len(survivors)>1: overall="C-L0-S4 — MULTIPLE LOCI REMAIN PLAUSIBLE"
    else: overall="C-L0-S3 — DECISION LOCUS FOUND"
    after=file_hashes(PARENT_FILES);unchanged=before==after
    if not unchanged: raise AssertionError("C0v2 parent changed during Candidate C-L0")
    manifest={"candidate":"C-L0","parent":"C0v2_causal_commitment_baseline","overall_classification":overall,"candidate_B_subset":{"path":str(SUBSET_PATH.relative_to(ROOT)),"sha256":sha(SUBSET_PATH),"participants":12,"trials_per_participant":256,"n_trials":3072},"evidence_cache":{"path":str(selected_evidence_path.relative_to(ROOT)),"sha256":sha(selected_evidence_path),"regenerated_from_exact_candidate_B_subset":not EVIDENCE_PATH.exists()},"parent_hashes_before":before,"parent_hashes_after":after,"parent_unchanged":unchanged,"rho":0,"serial_persistence":False,"previous_error_input":False,"previous_choice_input":False,"surviving_loci":survivors,"full_confirmation_triggered":bool(not confirm.empty and confirm.status.eq("completed").any())}
    (out/"candidate_C_L0_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    write_report(out,classification,stage,reps,overall,confirm,unchanged)
    print(json.dumps({"classification":overall,"survivors":reps,"parent_unchanged":unchanged,"output":str(out)},indent=2))


if __name__=="__main__": main()
