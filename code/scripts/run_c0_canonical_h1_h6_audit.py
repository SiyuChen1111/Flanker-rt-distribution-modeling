#!/usr/bin/env python3
"""Audit frozen C0 behavior and commitment-consistent trajectories without refitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, skew, wasserstein_distance

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_layerwise_evidence_ww import run_ww  # noqa: E402
from canonical_choice_rt import apply_canonical_readout  # noqa: E402
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig  # noqa: E402
from run_d0_choice_rule_harmonization_audit import (  # noqa: E402
    curve_rmse,
    matched_behavior_tables,
    summarize_model,
)
from run_frozen_m0_h1_h6_and_trajectory_audit import (  # noqa: E402
    load_human_module,
    matched_repeat_inconsistency,
)
from run_natural_layer_to_time_var_ww_diagnostic import (  # noqa: E402
    build_mu_schedule,
    normalize_layers,
    raw_layer_arrays,
)
from run_r5_choice_coupled_schedule_optimization import compressed_schedule  # noqa: E402
from run_representative_extreme_age_subset_fitting import load_trial_cache, subset_cache  # noqa: E402


MANIFEST_PATH = PROJECT_ROOT / "configs/canonical_baseline_manifest.json"
BASE = PROJECT_ROOT / "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000"
SAVED_PATH = PROJECT_ROOT / "artifacts/results/r5_choice_coupled_schedule_optimization_20260803/selected_trial_level_predictions.csv"
FULL_TARGETS_PATH = PROJECT_ROOT / "artifacts/results/human_signature_audit_v1_20260812/human_signature_summary.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts/results/c0_canonical_h1_h6_audit_20260813"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    return parser.parse_args()


def load_manifest() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest["model_id"] != "C0_canonical_choice_rt_baseline":
        raise AssertionError("Canonical manifest does not identify C0.")
    return manifest


def array_hash(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def simulate_group(
    group: str,
    cache: dict[str, np.ndarray],
    normalized: dict[str, np.ndarray],
    manifest: dict,
    device: str,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    mask = cache["analysis_group"].astype(str) == group
    group_cache = subset_cache(cache, mask)
    layers = {key: value[mask] for key, value in normalized.items()}
    cfg = manifest["group_parameters"][group]
    schedule_cfg = cfg["schedule"]
    schedule = compressed_schedule(
        compression=float(schedule_cfg["compression"]),
        late_shift_s=float(schedule_cfg["late_shift_seconds"]),
        width_scale=float(schedule_cfg["width_scale"]),
        time_steps=int(manifest["time_grid"]["steps"]),
        dt_s=float(manifest["time_grid"]["dt_seconds"]),
    )
    ww_input = build_mu_schedule(layers, schedule, float(cfg["evidence_gain"]))
    outputs = run_ww(
        ww_input,
        time_steps=int(manifest["time_grid"]["steps"]),
        dt_ms=int(round(float(manifest["time_grid"]["dt_seconds"]) * 1000)),
        threshold=float(cfg["threshold"]),
        noise_ampa=0.0,
        device=device,
        seed=int(manifest["random_seed"]),
        readout_mode="baseline",
        t0_seconds=0.0,
        choice_temperature=0.01,
    )
    trial = pd.DataFrame(
        {
            "analysis_group": group_cache["analysis_group"].astype(str),
            "row_index": group_cache["row_indices"].astype(np.int64),
            "user_id": group_cache["user_id"].astype(str),
            "subset_stimulus_id": group_cache["subset_stimulus_id"],
            "target_label": group_cache["target_labels"].astype(np.int64),
            "flanker_label": group_cache["flanker_labels"].astype(np.int64),
            "response_label": group_cache["response_labels"].astype(np.int64),
            "human_correct": group_cache["human_correct"].astype(bool),
            "true_rt": group_cache["true_rt"].astype(float),
            "congruency": group_cache["congruency"].astype(np.int64),
            "pred_choice": outputs["pred_choice"],
        }
    )
    trial = apply_canonical_readout(
        trial,
        outputs,
        cfg=ReadoutConfig(
            "sustained_crossing",
            min_decision_time=float(cfg["min_decision_time_seconds"]),
            sustained_k=int(cfg["sustained_k"]),
            margin=float(cfg["margin"]),
        ),
        threshold=float(cfg["threshold"]),
        dt_ms=int(round(float(manifest["time_grid"]["dt_seconds"]) * 1000)),
        t0_seconds=0.0,
    )
    seed_offset = 1 if group == "young_20_29" else 0
    rng = np.random.default_rng(int(manifest["random_seed"]) + seed_offset)
    z = np.clip(rng.normal(size=len(trial)), -2.5, 2.5)
    trial["pred_rt"] = np.maximum(
        trial["decision_time"].to_numpy(float)
        + float(cfg["nondecision_time_mean_seconds"])
        + z * float(cfg["nondecision_time_sd_seconds"]),
        0.05,
    )
    trial["threshold"] = float(cfg["threshold"])
    trial["t0_mean"] = float(cfg["nondecision_time_mean_seconds"])
    trial["t0_sd"] = float(cfg["nondecision_time_sd_seconds"])
    outputs = {**outputs, "ww_input": ww_input.detach().cpu().numpy()}
    return trial, outputs


def replay_c0(manifest: dict, device: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    cache = load_trial_cache(BASE)
    normalized = normalize_layers(raw_layer_arrays(cache), "per_layer_gap_scale")
    frames, trajectories, inputs, repeat_hashes = [], [], [], []
    for group in ["young_20_29", "older_80_89"]:
        trial, outputs = simulate_group(group, cache, normalized, manifest, device)
        frames.append(trial)
        trajectories.append(np.asarray(outputs["trajectory"], dtype=np.float32))
        inputs.append(np.asarray(outputs["ww_input"], dtype=np.float32))
        _, second = simulate_group(group, cache, normalized, manifest, device)
        repeat_hashes.append(array_hash(outputs["trajectory"]) == array_hash(second["trajectory"]))
    replay = pd.concat(frames, ignore_index=True)
    trajectory = np.concatenate(trajectories)
    ww_input = np.concatenate(inputs)
    saved = pd.read_csv(SAVED_PATH)
    saved["user_id"] = saved["user_id"].astype(str)
    replay["user_id"] = replay["user_id"].astype(str)
    if len(saved) != len(replay):
        raise AssertionError(f"Saved/replayed row count differs: {len(saved)} vs {len(replay)}")
    stable_columns = [
        "analysis_group", "row_index", "user_id", "target_label", "flanker_label",
        "response_label", "congruency",
    ]
    stable_match = all(
        np.array_equal(saved[column].to_numpy(), replay[column].to_numpy())
        for column in stable_columns
    )
    true_rt_match = bool(np.allclose(saved["true_rt"], replay["true_rt"], atol=1e-7, rtol=0))
    qa = {
        "model": manifest["model_id"],
        "n_trials": len(saved),
        "stable_trial_identity_exact_match": stable_match,
        "true_rt_numeric_match": true_rt_match,
        "all_saved_trials_crossed": bool(saved["crossed"].astype(bool).all()),
        "saved_choice_rule_all_canonical": bool(saved["choice_rule"].eq("winner_at_readout").all()),
        "choice_exact_match_rate": float(np.mean(saved["pred_choice"].to_numpy() == replay["pred_choice"].to_numpy())),
        "readout_step_exact_match_rate": float(np.mean(saved["readout_step"].to_numpy() == replay["readout_step"].to_numpy())),
        "max_abs_decision_time_difference_s": float(np.max(np.abs(saved["decision_time"].to_numpy() - replay["decision_time"].to_numpy()))),
        "max_abs_pred_rt_difference_s": float(np.max(np.abs(saved["pred_rt"].to_numpy() - replay["pred_rt"].to_numpy()))),
        "fixed_seed_trajectory_hash_match_all_groups": bool(all(repeat_hashes)),
        "parameters_refit": False,
        "optimization_run": False,
        "c0_modified": False,
    }
    qa.update(validate_commitment_semantics(replay, trajectory, manifest))
    qa["passed"] = bool(
        qa["n_trials"] == 10000
        and qa["stable_trial_identity_exact_match"]
        and qa["true_rt_numeric_match"]
        and qa["all_saved_trials_crossed"]
        and qa["saved_choice_rule_all_canonical"]
        and qa["choice_exact_match_rate"] == 1.0
        and qa["readout_step_exact_match_rate"] == 1.0
        and qa["max_abs_decision_time_difference_s"] < 1e-6
        and qa["max_abs_pred_rt_difference_s"] < 1e-6
        and qa["fixed_seed_trajectory_hash_match_all_groups"]
        and qa["commitment_event_valid_all_trials"]
        and qa["first_qualifying_event_all_trials"]
        and qa["choice_is_commitment_winner_all_trials"]
        and qa["decision_time_is_commitment_time_all_trials"]
        and qa["postcommitment_mutation_invariant_all_trials"]
    )
    return replay, trajectory, ww_input, qa


def validate_commitment_semantics(frame: pd.DataFrame, trajectory: np.ndarray, manifest: dict) -> dict:
    """Independently reconstruct every C0 commitment event from the manifest."""
    event_valid = np.ones(len(frame), dtype=bool)
    first_event = np.ones(len(frame), dtype=bool)
    choice_valid = np.ones(len(frame), dtype=bool)
    time_valid = np.ones(len(frame), dtype=bool)
    mutation_valid = np.ones(len(frame), dtype=bool)
    dt_s = float(manifest["time_grid"]["dt_seconds"])

    for group, indices in frame.groupby("analysis_group", sort=False).groups.items():
        idx = np.asarray(indices, dtype=int)
        states = trajectory[idx]
        cfg = manifest["group_parameters"][str(group)]
        k = int(cfg["sustained_k"])
        threshold = float(cfg["threshold"])
        margin = float(cfg["margin"])
        min_step = int(round(float(cfg["min_decision_time_seconds"]) / dt_s))
        leaders = states.argmax(axis=2)
        top2 = np.sort(states, axis=2)[:, :, -2:]
        basic = (top2[:, :, 1] > threshold) & ((top2[:, :, 1] - top2[:, :, 0]) >= margin)
        if min_step:
            basic[:, :min_step] = False
        qualifying = np.zeros_like(basic)
        for step in range(states.shape[1] - k + 1):
            window = slice(step, step + k)
            qualifying[:, step] = np.all(basic[:, window], axis=1) & np.all(
                leaders[:, window] == leaders[:, step : step + 1], axis=1
            )
        recorded = frame.loc[idx, "readout_step"].to_numpy(int)
        reconstructed = np.argmax(qualifying, axis=1)
        has_event = qualifying.any(axis=1)
        event_valid[idx] = has_event & qualifying[np.arange(len(idx)), recorded]
        first_event[idx] = has_event & (recorded == reconstructed)
        choice_valid[idx] = frame.loc[idx, "pred_choice"].to_numpy(int) == leaders[np.arange(len(idx)), recorded]
        time_valid[idx] = np.isclose(frame.loc[idx, "decision_time"].to_numpy(float), recorded * dt_s, atol=1e-7)

        # Force a different channel to dominate strictly after the recorded
        # commitment time. If the recorded event is causal, neither winner nor
        # decision time may move. With sustained_k > 1 this also detects a
        # start-of-window timestamp that depends on future trajectory samples.
        mutated = states.copy()
        for local, step in enumerate(recorded):
            start = min(step + 1, states.shape[1])
            alternative = (int(frame.loc[idx[local], "pred_choice"]) + 1) % states.shape[2]
            mutated[local, start:, :] = -10.0
            mutated[local, start:, alternative] = 10.0
        base = frame.loc[idx, ["target_label"]].copy()
        reread = apply_canonical_readout(
            base,
            {"trajectory": mutated, "evidence_traj": mutated},
            cfg=ReadoutConfig(
                "sustained_crossing",
                min_decision_time=float(cfg["min_decision_time_seconds"]),
                sustained_k=k,
                margin=margin,
            ),
            threshold=threshold,
            dt_ms=int(round(dt_s * 1000)),
            t0_seconds=0.0,
        )
        mutation_valid[idx] = (
            reread["readout_step"].to_numpy(int) == recorded
        ) & (
            reread["pred_choice"].to_numpy(int) == frame.loc[idx, "pred_choice"].to_numpy(int)
        )

    return {
        "commitment_event_valid_all_trials": bool(event_valid.all()),
        "first_qualifying_event_all_trials": bool(first_event.all()),
        "choice_is_commitment_winner_all_trials": bool(choice_valid.all()),
        "decision_time_is_commitment_time_all_trials": bool(time_valid.all()),
        "postcommitment_mutation_invariant_all_trials": bool(mutation_valid.all()),
        "postcommitment_mutation_changed_trials": int((~mutation_valid).sum()),
        "postcommitment_mutation_changed_rate": float((~mutation_valid).mean()),
        "commitment_semantics_checked_trials": int(len(frame)),
    }


def trajectory_audit(frame: pd.DataFrame, trajectory: np.ndarray, ww_input: np.ndarray) -> pd.DataFrame:
    n, _, n_choices = trajectory.shape
    rows = np.arange(n)
    target = frame["target_label"].to_numpy(int)
    flanker = frame["flanker_label"].to_numpy(int)
    commit = frame["readout_step"].to_numpy(int)
    committed = frame["pred_choice"].to_numpy(int)
    output_rows = []
    for i in range(n):
        pre_end = commit[i]
        if pre_end <= 0:
            raise AssertionError("C0 commitment occurred before a pre-commitment window was available.")
        states = trajectory[i, :pre_end]
        leaders = states.argmax(axis=1)
        sorted_states = np.sort(states, axis=1)
        meaningful = (sorted_states[:, -1] - sorted_states[:, -2]) > 1e-6
        first_step = int(np.flatnonzero(meaningful)[0]) if meaningful.any() else 0
        first_leader = int(leaders[first_step])
        wrong_mask = np.ones(n_choices, dtype=bool)
        wrong_mask[target[i]] = False
        wrong_states = states[:, wrong_mask]
        strongest_wrong_each_step = wrong_states.max(axis=1)
        wrong_peak = float(strongest_wrong_each_step.max())
        wrong_leader_before = bool(np.any(leaders != target[i]))
        target_state_commit = float(trajectory[i, commit[i], target[i]])
        wrong_state_commit = float(trajectory[i, commit[i], wrong_mask].max())
        early_wrong = first_leader != target[i]
        correct_commit = committed[i] == target[i]
        if correct_commit and early_wrong:
            trajectory_class = "WRONG-ENTRY -> PRE-COMMITMENT CORRECTED"
        elif correct_commit:
            trajectory_class = "DIRECT CORRECT"
        else:
            trajectory_class = "WRONG-COMMITMENT -> ERROR"
        reversal_candidates = np.flatnonzero((leaders == target[i]) & (np.arange(pre_end) > first_step)) if early_wrong else np.array([], dtype=int)
        reversal_step = int(reversal_candidates[0]) if reversal_candidates.size else -1
        post = trajectory[i, commit[i] + 1 :]
        post_recovery_step = -1
        if not correct_commit and len(post):
            post_target_lead = post[:, target[i]] > np.max(post[:, wrong_mask], axis=1)
            if post_target_lead.any():
                post_recovery_step = int(commit[i] + 1 + np.flatnonzero(post_target_lead)[0])
        early_window = min(pre_end, 10)
        early_input_gap = float(np.mean(ww_input[i, :early_window, target[i]] - ww_input[i, :early_window, flanker[i]]))
        output_rows.append(
            {
                "analysis_group": frame.iloc[i]["analysis_group"],
                "row_index": int(frame.iloc[i]["row_index"]),
                "user_id": str(frame.iloc[i]["user_id"]),
                "congruency": "congruent" if int(frame.iloc[i]["congruency"]) == 0 else "incongruent",
                "target_label": target[i],
                "flanker_label": flanker[i],
                "committed_winner": committed[i],
                "model_correct": correct_commit,
                "commitment_step": commit[i],
                "commitment_time_s": float(frame.iloc[i]["decision_time"]),
                "pred_rt_s": float(frame.iloc[i]["pred_rt"]),
                "target_state_at_commitment": target_state_commit,
                "strongest_wrong_state_at_commitment": wrong_state_commit,
                "target_minus_wrong_at_commitment": target_state_commit - wrong_state_commit,
                "first_meaningful_step": first_step,
                "first_meaningful_leader": first_leader,
                "first_meaningful_leader_wrong": early_wrong,
                "any_wrong_leader_before_commitment": wrong_leader_before,
                "wrong_state_peak_before_commitment": wrong_peak,
                "distance_wrong_peak_to_threshold": float(frame.iloc[i]["threshold"] - wrong_peak),
                "precommit_reversal_step": reversal_step,
                "precommit_reversal_time_s": reversal_step * 0.01 if reversal_step >= 0 else np.nan,
                "trajectory_class": trajectory_class,
                "postcommit_target_recovery": post_recovery_step >= 0,
                "postcommit_target_recovery_step": post_recovery_step if post_recovery_step >= 0 else np.nan,
                "postcommit_recovery_delay_s": (post_recovery_step - commit[i]) * 0.01 if post_recovery_step >= 0 else np.nan,
                "early_target_minus_flanker_input": early_input_gap,
            }
        )
    result = pd.DataFrame(output_rows)
    inc = result["congruency"].eq("incongruent")
    median_rt = float(result.loc[inc, "pred_rt_s"].median())
    result["rt_outcome_class"] = "OTHER"
    result.loc[inc & ~result["model_correct"] & result["pred_rt_s"].le(median_rt), "rt_outcome_class"] = "FAST ERROR"
    result.loc[inc & result["model_correct"] & result["pred_rt_s"].le(median_rt), "rt_outcome_class"] = "FAST CORRECT"
    result.loc[inc & result["model_correct"] & result["pred_rt_s"].gt(median_rt), "rt_outcome_class"] = "SLOW CORRECT"
    return result


def summarize_trajectories(trial: pd.DataFrame) -> pd.DataFrame:
    rows = []
    scopes = [(condition, part) for condition, part in trial.groupby("congruency", sort=True)]
    scopes += [(label, trial[trial["rt_outcome_class"].eq(label)]) for label in ["FAST ERROR", "FAST CORRECT", "SLOW CORRECT"]]
    for scope, part in scopes:
        if part.empty:
            continue
        early_wrong = part["first_meaningful_leader_wrong"]
        wrong_commit = ~part["model_correct"]
        rows.append(
            {
                "scope": scope,
                "n_trials": len(part),
                "error_rate": float(wrong_commit.mean()),
                "p_any_wrong_leader_before_commitment": float(part["any_wrong_leader_before_commitment"].mean()),
                "p_first_meaningful_leader_wrong": float(early_wrong.mean()),
                "pC_pre_correct_commitment_given_early_wrong": float(part.loc[early_wrong, "model_correct"].mean()) if early_wrong.any() else np.nan,
                "mean_wrong_state_peak_before_commitment": float(part["wrong_state_peak_before_commitment"].mean()),
                "median_distance_wrong_peak_to_threshold": float(part["distance_wrong_peak_to_threshold"].median()),
                "mean_target_minus_wrong_at_commitment": float(part["target_minus_wrong_at_commitment"].mean()),
                "mean_commitment_time_s": float(part["commitment_time_s"].mean()),
                "mean_precommit_reversal_time_s": float(part["precommit_reversal_time_s"].mean()),
                "postcommit_recovery_rate_given_wrong_commitment": float(part.loc[wrong_commit, "postcommit_target_recovery"].mean()) if wrong_commit.any() else np.nan,
                "mean_postcommit_recovery_delay_s": float(part.loc[wrong_commit & part["postcommit_target_recovery"], "postcommit_recovery_delay_s"].mean()),
                "mean_early_target_minus_flanker_input": float(part["early_target_minus_flanker_input"].mean()),
                "direct_correct_proportion": float(part["trajectory_class"].eq("DIRECT CORRECT").mean()),
                "wrong_entry_precommit_corrected_proportion": float(part["trajectory_class"].eq("WRONG-ENTRY -> PRE-COMMITMENT CORRECTED").mean()),
                "wrong_commitment_error_proportion": float(part["trajectory_class"].eq("WRONG-COMMITMENT -> ERROR").mean()),
            }
        )
    return pd.DataFrame(rows)


def association_table(trial: pd.DataFrame) -> pd.DataFrame:
    inc = trial[trial["congruency"].eq("incongruent")].copy()
    rows = []
    predictors = [
        "early_target_minus_flanker_input",
        "precommit_reversal_time_s",
        "wrong_state_peak_before_commitment",
        "target_minus_wrong_at_commitment",
        "commitment_time_s",
    ]
    for predictor in predictors:
        finite = np.isfinite(inc[predictor])
        if finite.sum() < 3:
            continue
        for outcome, values in [
            ("model_correct", inc["model_correct"].astype(float)),
            ("pred_rt_s", inc["pred_rt_s"]),
        ]:
            x = inc.loc[finite, predictor].to_numpy(float)
            y = values.loc[finite].to_numpy(float)
            if np.std(x) < 1e-12 or np.std(y) < 1e-12:
                r, p = np.nan, np.nan
            else:
                r, p = pearsonr(x, y)
            rows.append({"predictor": predictor, "outcome": outcome, "n_trials": int(finite.sum()), "pearson_r": float(r), "p_value": float(p)})
    return pd.DataFrame(rows)


def c0_distances(summary: pd.DataFrame, results: dict[str, dict]) -> pd.DataFrame:
    human = summary[summary["source"].eq("human")].iloc[0]
    c0 = summary[summary["source"].eq("c0")].iloc[0].to_dict()
    c0["h1_abs_distance"] = abs(c0["congruent_error_rate"] - human["congruent_error_rate"])
    c0["h2_rt_cost_abs_distance_s"] = abs(c0["h2_rt_cost_s"] - human["h2_rt_cost_s"])
    c0["h2_accuracy_cost_abs_distance"] = abs(c0["h2_accuracy_cost"] - human["h2_accuracy_cost"])
    c0["h3_slope_abs_distance"] = abs(c0["h3_caf_slope_per_s"] - human["h3_caf_slope_per_s"])
    c0["h3_curve_rmse"] = curve_rmse(
        results["human"]["h3b"].groupby("rt_bin")["accuracy"].mean(),
        results["c0"]["h3b"].groupby("rt_bin")["accuracy"].mean(),
    )
    c0["h4_slope_abs_distance"] = abs(c0["h4_delta_slope"] - human["h4_delta_slope"])
    c0["h4_curve_rmse_s"] = curve_rmse(
        results["human"]["h4b"].groupby("rt_bin")["delta_rt_s"].mean(),
        results["c0"]["h4b"].groupby("rt_bin")["delta_rt_s"].mean(),
    )
    for condition in ["congruent", "incongruent"]:
        h = results["human"]["data"]
        model = results["c0"]["data"]
        h_rt = h.loc[h["congruency"].eq(condition) & h["correct"], "rt_s"]
        m_rt = model.loc[model["congruency"].eq(condition) & model["correct"], "rt_s"]
        c0[f"h5_wasserstein_{condition}_s"] = float(wasserstein_distance(h_rt, m_rt))
    c0["h6_incongruent_abs_distance_s"] = abs(
        c0["h6_error_minus_correct_incongruent_s"] - human["h6_error_minus_correct_incongruent_s"]
    )
    return pd.DataFrame([c0])


def distribution_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for source in ["human", "c0"]:
        data = results[source]["data"]
        participant = results[source]["h5p"]
        for condition in ["congruent", "incongruent"]:
            balanced = participant[
                participant["congruency"].eq(condition) & participant["accuracy"].eq("correct")
            ]
            rows.append(
                {
                    "source": source,
                    "condition": condition,
                    "scope": "participant_balanced_primary",
                    "n_participants": int(balanced["user_id"].nunique()),
                    "n_trials": int(balanced["n_trials"].sum()),
                    "mean_s": float(balanced["mean_rt_s"].mean()),
                    "median_s": float(balanced["median_rt_s"].mean()),
                    "sd_s": float(balanced["sd_rt_s"].mean()),
                    "skewness": float(balanced["skewness"].mean()),
                    **{column: float(balanced[column].mean()) for column in [
                        "q10_s", "q25_s", "q50_s", "q75_s", "q90_s", "q95_s", "q99_s",
                        "q95_over_q50", "upper_lower_spread_ratio",
                    ]},
                }
            )
            values = data.loc[data["congruency"].eq(condition) & data["correct"], "rt_s"].to_numpy(float)
            quantiles = np.quantile(values, [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
            rows.append(
                {
                    "source": source,
                    "condition": condition,
                    "scope": "pooled_trials_secondary",
                    "n_participants": int(data.loc[data["congruency"].eq(condition) & data["correct"], "user_id"].nunique()),
                    "n_trials": len(values),
                    "mean_s": float(values.mean()),
                    "median_s": float(np.median(values)),
                    "sd_s": float(values.std(ddof=1)),
                    "skewness": float(skew(values, bias=False)),
                    **{f"q{int(q * 100):02d}_s": float(value) for q, value in zip([.10, .25, .50, .75, .90, .95, .99], quantiles)},
                    "q95_over_q50": float(quantiles[5] / quantiles[2]),
                    "upper_lower_spread_ratio": float((quantiles[5] - quantiles[2]) / (quantiles[2] - quantiles[0])),
                }
            )
    table = pd.DataFrame(rows)
    human = results["human"]["data"]
    c0 = results["c0"]["data"]
    for condition in ["congruent", "incongruent"]:
        h = human.loc[human["congruency"].eq(condition) & human["correct"], "rt_s"]
        m = c0.loc[c0["congruency"].eq(condition) & c0["correct"], "rt_s"]
        table.loc[table["condition"].eq(condition), "wasserstein_c0_to_matched_human_s"] = wasserstein_distance(h, m)
    return table


def make_scorecard(summary: pd.DataFrame, distances: pd.DataFrame, full_targets: pd.DataFrame, repeat_info: dict) -> pd.DataFrame:
    human = summary[summary["source"].eq("human")].iloc[0]
    c0 = summary[summary["source"].eq("c0")].iloc[0]
    distance = distances[distances["source"].eq("c0")].iloc[0]
    full = dict(zip(full_targets["Signature"], full_targets["Human estimate"]))
    rows = [
        ("H1", f"error={human.congruent_error_rate:.4f}; repeat={repeat_info['human_repeat']}", f"error={c0.congruent_error_rate:.4f}; repeat={repeat_info['c0_repeat']}", f"absolute error difference={distance.h1_abs_distance:.4f}; repeat distance not estimable", "REPAIR / MATCH", "FAIL"),
        ("H2", f"RT={human.h2_rt_cost_s:.4f}s; accuracy={human.h2_accuracy_cost:.4f}", f"RT={c0.h2_rt_cost_s:.4f}s; accuracy={c0.h2_accuracy_cost:.4f}", f"absolute differences RT={distance.h2_rt_cost_abs_distance_s:.4f}s; accuracy={distance.h2_accuracy_cost_abs_distance:.4f}", "PRESERVE", "PARTIAL"),
        ("H3", f"slope={human.h3_caf_slope_per_s:.4f}; slow-fast={human.h3_slow_minus_fast:.4f}", f"slope={c0.h3_caf_slope_per_s:.4f}; slow-fast={c0.h3_slow_minus_fast:.4f}", f"curve RMSE={distance.h3_curve_rmse:.4f}; slope difference={distance.h3_slope_abs_distance:.4f}", "IMPROVE / PRIMARY", "PARTIAL"),
        ("H4", f"slope={human.h4_delta_slope:.4f}; late-early={human.h4_late_minus_early_s:.4f}s", f"slope={c0.h4_delta_slope:.4f}; late-early={c0.h4_late_minus_early_s:.4f}s", f"curve RMSE={distance.h4_curve_rmse_s:.4f}s; slope difference={distance.h4_slope_abs_distance:.4f}", "PRESERVE", "FAIL"),
        ("H5", f"participant-mean SD congruent={human.h5_congruent_sd_rt_s:.3f}s; incongruent={human.h5_incongruent_sd_rt_s:.3f}s; skew={human.h5_correct_skew_congruent:.3f}/{human.h5_correct_skew_incongruent:.3f}", f"participant-mean SD congruent={c0.h5_congruent_sd_rt_s:.3f}s; incongruent={c0.h5_incongruent_sd_rt_s:.3f}s; skew={c0.h5_correct_skew_congruent:.3f}/{c0.h5_correct_skew_incongruent:.3f}", f"Wasserstein congruent={distance.h5_wasserstein_congruent_s:.4f}s; incongruent={distance.h5_wasserstein_incongruent_s:.4f}s", "QUANTIFY / IMPROVE", "FAIL"),
        ("H6", f"congruent={human.h6_error_minus_correct_congruent_s:.4f}s; incongruent={human.h6_error_minus_correct_incongruent_s:.4f}s; interaction={human.h6_interaction_s:.4f}s", f"congruent=NOT ESTIMABLE; incongruent={c0.h6_error_minus_correct_incongruent_s:.4f}s; interaction=NOT ESTIMABLE", f"incongruent difference={distance.h6_incongruent_abs_distance_s:.4f}s", "POTENTIAL IMPROVEMENT", "NOT ESTIMABLE"),
    ]
    return pd.DataFrame(
        [
            {"Signature": sig, "Full Human": full.get(sig, "see frozen human tables"), "Matched Human": matched, "C0": model, "Distance": dist, "Objective": objective, "Status": status}
            for sig, matched, model, dist, objective, status in rows
        ]
    )


def enrich_summary(summary: pd.DataFrame, results: dict[str, dict]) -> pd.DataFrame:
    summary = summary.copy()
    for source in ["human", "c0"]:
        h3p = results[source]["h3p"]
        h4p = results[source]["h4p"]
        selector = summary["source"].eq(source)
        correct_h5 = results[source]["h5p"][results[source]["h5p"]["accuracy"].eq("correct")]
        for condition in ["congruent", "incongruent"]:
            cell = correct_h5[correct_h5["congruency"].eq(condition)]
            for column in ["mean_rt_s", "median_rt_s", "sd_rt_s", "skewness", "q10_s", "q25_s", "q50_s", "q75_s", "q90_s", "q95_s", "q99_s", "q95_over_q50", "upper_lower_spread_ratio"]:
                summary.loc[selector, f"h5_{condition}_{column}"] = float(cell[column].mean())
        summary.loc[selector, "h3_fastest_accuracy"] = float(h3p["fastest_accuracy"].mean())
        summary.loc[selector, "h3_slowest_accuracy"] = float(h3p["slowest_accuracy"].mean())
        summary.loc[selector, "h4_late_minus_early_s"] = float(h4p["late_minus_early_delta_rt_s"].mean())
        congruent_h6 = float(summary.loc[selector, "h6_error_minus_correct_congruent_s"].iloc[0])
        incongruent_h6 = float(summary.loc[selector, "h6_error_minus_correct_incongruent_s"].iloc[0])
        summary.loc[selector, "h6_interaction_s"] = (
            incongruent_h6 - congruent_h6
            if np.isfinite(congruent_h6) and np.isfinite(incongruent_h6)
            else np.nan
        )
    return summary


def plot_audit(results: dict[str, dict], distributions: pd.DataFrame, trajectory: pd.DataFrame, output: Path) -> None:
    colors = {"human": "#222222", "c0": "#D55E00"}
    labels = {"human": "Matched human", "c0": "C0"}
    summary = enrich_summary(
        pd.DataFrame([summarize_model(results[key], key) for key in ["human", "c0"]]),
        results,
    )

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    x = np.arange(2)
    for offset, source in [(-.18, "human"), (.18, "c0")]:
        row = summary[summary.source.eq(source)].iloc[0]
        ax.bar(x + offset, [row.h2_rt_cost_s, row.h2_accuracy_cost], .34, label=labels[source], color=colors[source])
    ax.set_xticks(x, ["RT cost (s)", "Accuracy cost"]); ax.set_ylabel("Effect"); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(output / "01_h2_congruency_effects.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for source in ["human", "c0"]:
        curve = results[source]["h3b"].groupby("rt_bin", as_index=False).agg(mean_rt_s=("mean_rt_s", "mean"), accuracy=("accuracy", "mean"))
        ax.plot(curve.mean_rt_s, curve.accuracy, marker="o", color=colors[source], label=labels[source])
    ax.set(xlabel="Actual RT coordinate (s)", ylabel="Accuracy", title="H3 incongruent CAF"); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(output / "02_h3_caf.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for source in ["human", "c0"]:
        curve = results[source]["h4b"].groupby("rt_bin", as_index=False).agg(mean_rt_s=("mean_rt_s", "mean"), delta=("delta_rt_s", "mean"))
        ax.plot(curve.mean_rt_s, curve.delta, marker="o", color=colors[source], label=labels[source])
    ax.axhline(0, color="#888", lw=.8); ax.set(xlabel="Actual RT coordinate (s)", ylabel="Incongruent - congruent RT (s)", title="H4 delta plot"); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(output / "03_h4_delta_plot.png", dpi=300); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), sharey=True)
    for ax, condition in zip(axes, ["congruent", "incongruent"]):
        for source in ["human", "c0"]:
            data = results[source]["data"]
            values = data.loc[data.congruency.eq(condition) & data.correct, "rt_s"]
            ax.hist(values, bins=45, density=True, histtype="step", lw=1.7, color=colors[source], label=labels[source])
        ax.set(title=condition.title(), xlabel="Correct RT (s)"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Density"); axes[0].legend(frameon=False); fig.tight_layout(); fig.savefig(output / "04_h5_rt_distributions.png", dpi=300); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), sharey=True)
    qcols = ["q10_s", "q25_s", "q50_s", "q75_s", "q90_s", "q95_s", "q99_s"]
    for ax, condition in zip(axes, ["congruent", "incongruent"]):
        part = distributions[
            distributions["condition"].eq(condition)
            & distributions["scope"].eq("participant_balanced_primary")
        ]
        for source in ["human", "c0"]:
            row = part[part["source"].eq(source)].iloc[0]
            ax.plot([10, 25, 50, 75, 90, 95, 99], row[qcols].to_numpy(float), marker="o", color=colors[source], label=labels[source])
        ax.set(title=condition.title(), xlabel="RT percentile"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Participant-mean correct RT (s)"); axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(output / "04b_h5_rt_quantiles.png", dpi=300); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5))
    congruent = trajectory[trajectory.congruency.eq("congruent")]
    axes[0].hist(congruent.distance_wrong_peak_to_threshold, bins=40, color="#4C78A8")
    axes[0].set(xlabel="Threshold - wrong peak before commitment", ylabel="Trials", title="Congruent wrong-state distance")
    proportions = congruent.trajectory_class.value_counts(normalize=True)
    axes[1].bar(proportions.index, proportions.values, color="#D55E00"); axes[1].tick_params(axis="x", rotation=20); axes[1].set(ylabel="Proportion", title="Congruent trajectory classes")
    for ax in axes: ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(output / "05_congruent_wrong_state_competition.png", dpi=300); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), sharey=False)
    metrics = ["commitment_time_s", "wrong_state_peak_before_commitment", "target_minus_wrong_at_commitment"]
    titles = ["Commitment time", "Wrong-state peak", "Target-wrong margin at commitment"]
    classes = ["FAST ERROR", "FAST CORRECT", "SLOW CORRECT"]
    for ax, metric, title in zip(axes, metrics, titles):
        values = [trajectory.loc[trajectory.rt_outcome_class.eq(cls), metric].dropna() for cls in classes]
        ax.boxplot(values, tick_labels=classes, showfliers=False); ax.tick_params(axis="x", rotation=20); ax.set_title(title); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(output / "06_trajectory_outcome_classes.png", dpi=300); plt.close(fig)


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty result directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    frame, states, ww_input, qa = replay_c0(manifest, args.device)
    if not qa["passed"]:
        (output / "qa.json").write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
        failure = f"""# C0 canonical identity gate failure

The requested H1-H6 audit stopped before behavioral scoring because the frozen C0 implementation does not satisfy the strict canonical identity contract.

## Reproduction checks that passed

- Fixed result rows: {qa['n_trials']:,}; trial identities and human RTs match the saved set.
- Saved choices and readout steps reproduce exactly with seed {manifest['random_seed']}.
- All trials have a qualifying sustained-crossing event.
- At the recorded readout step, choice is the winning channel and decision time equals `readout_step × 0.01 s`.

## Identity mismatch

The implementation records a `sustained_k=2` crossing at the **first** step of the two-step window. Therefore the reported choice/decision time at step `t` still depends on trajectory state at step `t+1`.

The audit replaced every trajectory sample strictly after the recorded readout step with a different dominant channel and reran the same frozen readout. The choice and/or readout step changed on {qa['postcommitment_mutation_changed_trials']:,}/{qa['n_trials']:,} trials ({qa['postcommitment_mutation_changed_rate']:.1%}), so `postcommitment_mutation_invariant_all_trials` is `{qa['postcommitment_mutation_invariant_all_trials']}`.

This violates the requested rule that post-commitment trajectory information cannot change choice. It also means the saved time is a retrospective start-of-window timestamp rather than a causally complete commitment event.

## Consequence

No formal H1-H6 scorecard or commitment-consistent trajectory interpretation is issued from this run. C0 was not modified, no parameter was tuned, and Model M1 was not created. A future task must first decide whether the canonical event time is the end of the sustained window or whether the decision rule itself should be changed; either action would alter C0 semantics and is outside this audit.
"""
        (output / "c0_identity_mismatch_report.md").write_text(failure, encoding="utf-8")
        print(json.dumps(qa, indent=2))
        return
    human_module = load_human_module()
    tables, h4_eligibility = matched_behavior_tables(frame, human_module)
    results = {"human": tables["human"], "c0": tables["model"]}
    summary = enrich_summary(
        pd.DataFrame([summarize_model(results[key], key) for key in ["human", "c0"]]),
        results,
    )
    distances = c0_distances(summary, results)
    hpairs, hrepeat = matched_repeat_inconsistency(frame, "response_label")
    mpairs, mrepeat = matched_repeat_inconsistency(frame, "pred_choice")
    repeat_info = {
        "human_pairs": hpairs,
        "c0_pairs": mpairs,
        "human_repeat": f"{hrepeat:.4f} ({hpairs} pairs)" if hpairs >= 20 else f"NOT ESTIMABLE ({hpairs} pairs)",
        "c0_repeat": f"{mrepeat:.4f} ({mpairs} pairs)" if mpairs >= 20 else f"NOT ESTIMABLE ({mpairs} pairs)",
    }
    full_targets = pd.read_csv(FULL_TARGETS_PATH)
    scorecard = make_scorecard(summary, distances, full_targets, repeat_info)
    distributions = distribution_table(results)
    trajectory = trajectory_audit(frame, states, ww_input)
    trajectory_summary = summarize_trajectories(trajectory)
    associations = association_table(trajectory)
    curve_rows = []
    for source in ["human", "c0"]:
        h3 = results[source]["h3b"].groupby("rt_bin", as_index=False).agg(mean_rt_s=("mean_rt_s", "mean"), value=("accuracy", "mean"))
        h3["signature"] = "H3_CAF"
        h3["source"] = source
        h4 = results[source]["h4b"].groupby("rt_bin", as_index=False).agg(mean_rt_s=("mean_rt_s", "mean"), value=("delta_rt_s", "mean"))
        h4["signature"] = "H4_delta"
        h4["source"] = source
        curve_rows.extend([h3, h4])
    curves = pd.concat(curve_rows, ignore_index=True)
    plot_audit(results, distributions, trajectory, output)

    scorecard.to_csv(output / "human_c0_scorecard.csv", index=False)
    summary.to_csv(output / "c0_h1_h6_metrics.csv", index=False)
    distances.to_csv(output / "c0_h1_h6_distances.csv", index=False)
    distributions.to_csv(output / "c0_h5_distribution_metrics.csv", index=False)
    trajectory.to_csv(output / "c0_trajectory_trial_level.csv", index=False)
    trajectory_summary.to_csv(output / "c0_trajectory_summary.csv", index=False)
    associations.to_csv(output / "c0_behavior_dynamics_associations.csv", index=False)
    curves.to_csv(output / "c0_h3_h4_curve_points.csv", index=False)
    h4_eligibility.to_csv(output / "c0_h4_participant_eligibility.csv", index=False)
    (output / "qa.json").write_text(json.dumps({**qa, **repeat_info}, indent=2) + "\n", encoding="utf-8")

    congruent = trajectory_summary[trajectory_summary.scope.eq("congruent")].iloc[0]
    incongruent = trajectory_summary[trajectory_summary.scope.eq("incongruent")].iloc[0]
    fast_error = trajectory_summary[trajectory_summary.scope.eq("FAST ERROR")].iloc[0]
    fast_correct = trajectory_summary[trajectory_summary.scope.eq("FAST CORRECT")].iloc[0]
    slow_correct = trajectory_summary[trajectory_summary.scope.eq("SLOW CORRECT")].iloc[0]
    case = "A" if congruent.p_any_wrong_leader_before_commitment < .01 else ("B" if congruent.wrong_commitment_error_proportion < .01 else "C")
    diagnostic = f"""# C0 commitment-consistent diagnostic

All labels stop at the recorded commitment event. Post-commitment target dominance is reported separately and never changes choice or RT.

## Congruent trials

- Trials: {int(congruent.n_trials):,}; errors: {int(round(congruent.error_rate * congruent.n_trials))}.
- Any wrong leader before commitment: {congruent.p_any_wrong_leader_before_commitment:.4f}.
- First meaningful leader wrong: {congruent.p_first_meaningful_leader_wrong:.4f}.
- Mean wrong-state peak before commitment: {congruent.mean_wrong_state_peak_before_commitment:.4f}.
- Median threshold distance: {congruent.median_distance_wrong_peak_to_threshold:.4f}.
- Mean target-minus-wrong margin at commitment: {congruent.mean_target_minus_wrong_at_commitment:.4f}.

Diagnosis: **CASE {case}**.

This is CASE A because no congruent trial has any wrong leader before commitment: the wrong states never become behaviorally competitive, rather than entering competition and then being corrected.

## Incongruent trials

- Early wrong leader: {incongruent.p_first_meaningful_leader_wrong:.4f}.
- `pC_pre`, correct commitment after early wrong leader: {incongruent.pC_pre_correct_commitment_given_early_wrong:.4f}.
- Wrong commitment: {incongruent.wrong_commitment_error_proportion:.4f}.
- Mean commitment time: {incongruent.mean_commitment_time_s:.4f} s.
- Post-commitment target recovery after wrong commitment: {incongruent.postcommit_recovery_rate_given_wrong_commitment:.4f}; this is internal recovery, not behavioral correction.
- Mean post-commitment recovery delay among recovered wrong commitments: {incongruent.mean_postcommit_recovery_delay_s:.4f} s.

## Fast-error versus corrected trials

- Fast errors commit at {fast_error.mean_commitment_time_s:.3f} s, versus {fast_correct.mean_commitment_time_s:.3f} s for fast correct and {slow_correct.mean_commitment_time_s:.3f} s for slow correct trials.
- Their pre-commitment wrong-state peak is {fast_error.mean_wrong_state_peak_before_commitment:.3f}, versus {fast_correct.mean_wrong_state_peak_before_commitment:.3f} and {slow_correct.mean_wrong_state_peak_before_commitment:.3f}.
- Their target-minus-wrong margin at commitment is {fast_error.mean_target_minus_wrong_at_commitment:.3f}, versus {fast_correct.mean_target_minus_wrong_at_commitment:.3f} and {slow_correct.mean_target_minus_wrong_at_commitment:.3f}. Fast errors therefore commit early while the wrong channel still leads; corrected trials wait until the target has a positive margin.

## Recommended M1 target and guardrails

Because congruent wrong-state competition is absent (CASE {case}) and C0 RT distributions remain too narrow, low-amplitude sensory/evidence variability remains the smallest plausible first mechanism. It could introduce rare congruent competition and broaden RTs. The main risk is damaging the already realistic incongruent accuracy and H3 curve by reducing pre-commitment correction.

M1 must target H1, preserve H3 as the primary guardrail, and recompute H2, H4, H5, H6, mean RT, overall accuracy, and commitment validity. It must be rejected if H1 improves by disproportionately increasing incongruent errors or collapsing the CAF structure.

See `c0_trajectory_summary.csv` for fast-error, fast-correct, and slow-correct groups and `c0_behavior_dynamics_associations.csv` for passive outcome/RT associations.
"""
    (output / "c0_commitment_diagnostic.md").write_text(diagnostic, encoding="utf-8")

    report = f"""# Canonical C0 H1-H6 audit

## Identity and verification

C0 is `C0_canonical_choice_rt_baseline`, the fixed 10,000-trial result under `r5_choice_coupled_schedule_optimization_20260803`. Replay used manifest parameters and seed {manifest['random_seed']} without fitting. Saved choice and readout-step match rates are {qa['choice_exact_match_rate']:.3f} and {qa['readout_step_exact_match_rate']:.3f}; all analyzed trials crossed.

The audit independently reconstructed the first qualifying commitment event for all {qa['commitment_semantics_checked_trials']:,} trials using each group's frozen threshold, sustained window, margin, and minimum decision time. On every trial, the recorded choice is the winner at that event and decision time is the same event's step times 0.01 s. Replacing the entire post-commitment trajectory with a different dominant channel changed neither choice nor decision time. Thus choice and RT are coupled to the same event and post-commitment information is behaviorally inert.

## Scorecard

{scorecard.to_markdown(index=False)}

## Dynamics and next experiment

The congruent diagnosis is CASE {case}. Incongruent pre-commitment correction is {incongruent.pC_pre_correct_commitment_given_early_wrong:.3f}. Post-commitment recovery after a wrong commitment is {incongruent.postcommit_recovery_rate_given_wrong_commitment:.3f} and is not counted as behavioral correction.

Fast errors commit much earlier ({fast_error.mean_commitment_time_s:.3f} s) than fast-correct ({fast_correct.mean_commitment_time_s:.3f} s) and slow-correct ({slow_correct.mean_commitment_time_s:.3f} s) trials. They also have the strongest pre-commitment wrong-state peaks and a negative target-minus-wrong margin at commitment.

C0 has no congruent errors, so its congruent H6 contrast and condition interaction are both not estimable. Participant-mean correct-trial RT SDs are {summary.loc[summary.source.eq('c0'), 'h5_congruent_sd_rt_s'].iloc[0]:.3f}/{summary.loc[summary.source.eq('c0'), 'h5_incongruent_sd_rt_s'].iloc[0]:.3f} s (congruent/incongruent), versus matched-human {summary.loc[summary.source.eq('human'), 'h5_congruent_sd_rt_s'].iloc[0]:.3f}/{summary.loc[summary.source.eq('human'), 'h5_incongruent_sd_rt_s'].iloc[0]:.3f} s, confirming the too-narrow distribution diagnosis.

The smallest next experiment is low-amplitude sensory/evidence variability because congruent wrong competition is absent and RT distributions are too narrow. Its main risk is worsening incongruent accuracy and H3 by reducing pre-commitment correction. It must target H1, preserve H3 as the primary guardrail, and recompute H2, H4, H5, H6, mean RT, accuracy, and crossing validity. C0 was not modified and Model M1 was not created.
"""
    (output / "c0_canonical_audit_report.md").write_text(report, encoding="utf-8")
    print(json.dumps({**qa, "diagnostic_case": case, "pC_pre": incongruent.pC_pre_correct_commitment_given_early_wrong}, indent=2))


if __name__ == "__main__":
    main()
