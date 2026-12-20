#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from analyze_layerwise_evidence_ww import run_ww  # noqa: E402
from analyze_natural_layer_to_time_readout_rt_patterns import extract_readout_timing  # noqa: E402
from optimize_natural_layer_to_time_rt_shape import (  # noqa: E402
    ReadoutConfig,
    apply_readout,
    build_natural_input,
    q,
    rt_bins,
    safe_mean,
)
from project_paths import PROJECT_ROOT  # noqa: E402
from run_representative_extreme_age_subset_fitting import (  # noqa: E402
    OUT_DIR as BASE_DIR,
    add_meta,
    apply_group_t0,
    load_trial_cache,
    require_evidence_gate,
    subset_cache,
)


ANALYSIS_DIR = BASE_DIR / "readout_caf_mechanism_diagnostic"
FIG_DPI = 600
GROUP_ORDER = ["young_20_29", "older_80_89"]
GROUP_LABELS = {"young_20_29": "Young 20-29", "older_80_89": "Older 80-89"}
CONG_LABELS = {0: "Congruent", 1: "Incongruent"}
MODEL_LABELS = {
    "R0_fixed_current": "R0 fixed",
    "R1_group_t0_mean": "R1 t0_mean",
    "R2_group_t0_mean_sd": "R2 t0_mean+t0_sd",
    "R3_group_ww_readout": "R3 WW/readout",
    "R4_variational_noise": "R4 variational sigma",
    "R5_combined_best": "R5 combined best",
}


def ensure_dirs() -> Dict[str, Path]:
    dirs = {
        "root": ANALYSIS_DIR,
        "audits": ANALYSIS_DIR / "audits",
        "metrics": ANALYSIS_DIR / "metrics",
        "figures": ANALYSIS_DIR / "figures",
        "figures_publication": ANALYSIS_DIR / "figures_publication",
        "summaries": ANALYSIS_DIR / "summaries",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def load_inputs(root: Path) -> Dict[str, pd.DataFrame]:
    fitting = root / "fitting"
    summaries = root / "summaries"
    files = {
        "model_comparison": fitting / "representative_model_comparison.csv",
        "parameter_estimates": fitting / "representative_parameter_estimates.csv",
        "trial_level_predictions": fitting / "representative_trial_level_predictions.csv",
        "caf": fitting / "representative_caf.csv",
        "rt_quantiles": fitting / "representative_rt_quantiles.csv",
        "mechanism_summary": fitting / "representative_mechanism_summary.csv",
        "mechanism_trial": fitting / "representative_best_model_mechanism_trial_level.csv",
        "trajectory_source": fitting / "representative_best_model_trajectory_source_data.csv",
    }
    out: Dict[str, pd.DataFrame] = {}
    for key, path in files.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")
        out[key] = pd.read_csv(path)
    summary_path = summaries / "representative_extreme_age_diagnostic_summary.md"
    out["summary_md"] = pd.DataFrame({"path": [str(summary_path)], "exists": [summary_path.exists()]})
    return out


def parse_group_params(detail_str: str) -> Dict[str, Dict[str, float]]:
    detail = json.loads(detail_str)
    raw = detail.get("group_params")
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, dict):
        return raw
    raise ValueError("group_params missing from parameter_details")


def write_markdown(path: Path, lines: Iterable[str]) -> None:
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def current_best_model_audit(inputs: Dict[str, pd.DataFrame], dirs: Dict[str, Path]) -> Tuple[str, float, Dict[str, Any], pd.DataFrame]:
    comp = inputs["model_comparison"].sort_values("score_total", ascending=True).reset_index(drop=True)
    params = inputs["parameter_estimates"]
    best_model_name = str(comp.loc[0, "model_name"])
    best_model_score = float(comp.loc[0, "score_total"])
    best_params = params[params["model_name"].eq(best_model_name)].copy()
    if best_params.empty:
        raise RuntimeError("Best model parameters not found.")
    param_map = {
        row["analysis_group"]: {
            "t0_mean": float(row["t0_mean"]),
            "t0_sd": float(row["t0_sd"]),
            "evidence_gain": row["evidence_gain"],
            "threshold": row["threshold"],
            "sustained_k": row["sustained_k"],
            "margin": row["margin"],
            "min_decision_time": row["min_decision_time"],
            "sigma_type": row["sigma_type"],
            "sigma_base": float(row["sigma_base"]),
            "sigma_conflict": float(row["sigma_conflict"]),
            "parameter_details": row["parameter_details"],
        }
        for _, row in best_params.iterrows()
    }
    rows: List[Dict[str, Any]] = []
    differs = False
    detail_by_group = parse_group_params(str(best_params.iloc[0]["parameter_details"]))
    ref = None
    for group in GROUP_ORDER:
        p = param_map[group]
        gdetail = detail_by_group[group]
        if ref is None:
            ref = {**p, **gdetail}
        else:
            for key in ["t0_mean", "t0_sd"]:
                differs = differs or (not math.isclose(float(p[key]), float(ref[key]), rel_tol=0.0, abs_tol=1e-9))
            for key in ["evidence_gain", "threshold", "sustained_k", "margin", "min_decision_time"]:
                differs = differs or (not math.isclose(float(gdetail[key]), float(ref[key]), rel_tol=0.0, abs_tol=1e-9))
        rows.append(
            {
                "best_model_name": best_model_name,
                "best_model_score": best_model_score,
                "analysis_group": group,
                "t0_mean": float(p["t0_mean"]),
                "t0_sd": float(p["t0_sd"]),
                "ww_evidence_gain": float(gdetail["evidence_gain"]),
                "ww_threshold": float(gdetail["threshold"]),
                "ww_sustained_k": int(gdetail["sustained_k"]),
                "ww_margin": float(gdetail["margin"]),
                "ww_min_decision_time": float(gdetail["min_decision_time"]),
                "parameters_differ_across_groups": differs,
                "parameter_details_json": json.dumps(gdetail, ensure_ascii=False, sort_keys=True),
            }
        )
    audit_df = pd.DataFrame(rows)
    audit_df.to_csv(dirs["audits"] / "current_best_model_audit.csv", index=False)
    md_lines = [
        "# Current Best Model Audit",
        "",
        f"- best_model_name: `{best_model_name}`",
        f"- best_model_score: `{best_model_score:.6f}`",
        f"- whether parameters differ across groups: `{differs}`",
        "",
        "## Parameters by group",
    ]
    for group in GROUP_ORDER:
        g = audit_df[audit_df["analysis_group"].eq(group)].iloc[0]
        md_lines.append(
            f"- {group}: t0_mean={g['t0_mean']:.2f}, t0_sd={g['t0_sd']:.2f}, evidence_gain={g['ww_evidence_gain']:.2f}, "
            f"threshold={g['ww_threshold']:.2f}, sustained_k={int(g['ww_sustained_k'])}, margin={g['ww_margin']:.2f}, "
            f"min_decision_time={g['ww_min_decision_time']:.2f}"
        )
    write_markdown(dirs["summaries"] / "current_best_model_audit.md", md_lines)
    return best_model_name, best_model_score, detail_by_group, audit_df


def readout_cfg_from_group_params(group_params: Dict[str, float]) -> ReadoutConfig:
    return ReadoutConfig(
        "sustained_crossing",
        min_decision_time=float(group_params["min_decision_time"]),
        sustained_k=int(group_params["sustained_k"]),
        margin=float(group_params["margin"]),
    )


def rerun_group(cache_group: Dict[str, np.ndarray], group_params: Dict[str, float], *, seed: int, time_steps: int = 80, dt_ms: int = 10) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    ww_input = build_natural_input(
        cache_group,
        evidence_gain=float(group_params["evidence_gain"]),
        time_steps=time_steps,
        variant_type="deterministic",
        sigma_type="none",
        sigma_base=0.0,
        sigma_conflict=0.0,
        seed=seed,
    )
    outputs = run_ww(
        ww_input,
        time_steps=time_steps,
        dt_ms=dt_ms,
        threshold=float(group_params["threshold"]),
        noise_ampa=0.0,
        device="cpu",
        seed=seed,
        readout_mode="baseline",
        t0_seconds=0.25,
        choice_temperature=0.01,
    )
    df = pd.DataFrame(
        {
            "row_index": cache_group["row_indices"],
            "target_label": cache_group["target_labels"].astype(np.int64),
            "flanker_label": cache_group["flanker_labels"].astype(np.int64),
            "response_label": cache_group["response_labels"].astype(np.int64),
            "true_rt": cache_group["true_rt"].astype(np.float32),
            "congruency": cache_group["congruency"].astype(np.int64),
            "pred_rt": outputs["pred_rt"],
            "pred_choice": outputs["pred_choice"],
            "model_correct": outputs["pred_choice"] == cache_group["target_labels"].astype(np.int64),
            "human_correct": cache_group["human_correct"].astype(bool),
            "condition_name": "ww_group_rerun",
            "variant_type": "deterministic",
            "schedule_type": "natural_smooth_5stage",
            "normalization": "per_layer_gap_scale",
            "evidence_gain": float(group_params["evidence_gain"]),
            "threshold": float(group_params["threshold"]),
            "seed": int(seed),
            "sigma_type": "none",
            "sigma_base": 0.0,
            "sigma_middle": 0.0,
            "sigma_conflict": 0.0,
        }
    )
    df = add_meta(df, cache_group)
    df = apply_readout(
        df,
        outputs,
        cfg=readout_cfg_from_group_params(group_params),
        threshold=float(group_params["threshold"]),
        dt_ms=dt_ms,
        t0_seconds=0.0,
        choice_rule="trajectory_max_choice",
    )
    return df, outputs


def build_group_cache(cache: Dict[str, np.ndarray], group: str) -> Dict[str, np.ndarray]:
    mask = cache["analysis_group"].astype(str) == group
    return subset_cache(cache, mask)


def summarize_trajectory_case(df: pd.DataFrame, outputs: Dict[str, np.ndarray], apply_group: str, trial_group: str, dt_ms: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ro = extract_readout_timing(df, outputs, t0_seconds=0.0, dt_ms=dt_ms)
    ro["apply_group"] = apply_group
    ro["trial_group"] = trial_group
    ro["choice_at_readout"] = np.argmax(
        np.stack(
            [
                ro["s_target_at_readout"].to_numpy(float),
                ro["s_flanker_at_readout"].to_numpy(float),
                ro["s_other_max_at_readout"].to_numpy(float),
            ],
            axis=1,
        ),
        axis=1,
    )
    # remap 0/1/2 to actual labels
    target = ro["target_label"].to_numpy(int)
    flanker = ro["flanker_label"].to_numpy(int)
    other_label = []
    traj = np.asarray(outputs["trajectory"], dtype=np.float32)
    for i in range(len(ro)):
        labels = [0, 1, 2, 3]
        labels.remove(int(target[i]))
        if int(flanker[i]) in labels:
            labels.remove(int(flanker[i]))
        step = int(ro.iloc[i]["readout_step"])
        other_vals = traj[i, step, labels]
        other_label.append(int(labels[int(np.argmax(other_vals))]))
    remapped = np.where(
        ro["choice_at_readout"].to_numpy(int) == 0,
        target,
        np.where(ro["choice_at_readout"].to_numpy(int) == 1, flanker, np.asarray(other_label, dtype=int)),
    )
    ro["choice_at_readout_label"] = remapped
    ro["readout_choice_matches_final"] = ro["choice_at_readout_label"].to_numpy(int) == ro["model_response"].to_numpy(int)
    ro["flanker_dominance_duration"] = np.maximum(0.0, ro["readout_time_from_decision_onset"].to_numpy(float) - np.nan_to_num(ro["target_recovery_time"].to_numpy(float), nan=ro["readout_time_from_decision_onset"].to_numpy(float)))
    ro["delta_s_final"] = ro["final_target_minus_flanker"].to_numpy(float)
    ro["delta_s_at_readout"] = ro["s_target_minus_flanker_at_readout"].to_numpy(float)

    traj = np.asarray(outputs["trajectory"], dtype=np.float32)
    rows = np.arange(traj.shape[0])
    times = np.arange(traj.shape[1], dtype=float) * (dt_ms / 1000.0)
    target_idx = df["target_label"].to_numpy(int)
    flanker_idx = df["flanker_label"].to_numpy(int)
    s_target = traj[rows[:, None], np.arange(traj.shape[1])[None, :], target_idx[:, None]]
    s_flanker = traj[rows[:, None], np.arange(traj.shape[1])[None, :], flanker_idx[:, None]]
    other = traj.copy()
    other[rows, :, target_idx] = -np.inf
    other[rows, :, flanker_idx] = -np.inf
    s_other = other.max(axis=2)

    traj_rows: List[Dict[str, Any]] = []
    incong = ro["congruency"].to_numpy(int) == 1
    model_correct = ro["model_correct"].to_numpy(bool)
    for corr_label, mask in [
        ("incongruent correct", incong & model_correct),
        ("incongruent error", incong & ~model_correct),
    ]:
        if not np.any(mask):
            continue
        mean_target = s_target[mask].mean(axis=0)
        mean_flanker = s_flanker[mask].mean(axis=0)
        mean_other = s_other[mask].mean(axis=0)
        for t, st, sf, so in zip(times, mean_target, mean_flanker, mean_other):
            traj_rows.append(
                {
                    "trial_group": trial_group,
                    "apply_group": apply_group,
                    "correctness": corr_label,
                    "time": float(t),
                    "s_target": float(st),
                    "s_flanker": float(sf),
                    "s_other_max": float(so),
                    "s_target_minus_flanker": float(st - sf),
                }
            )
    return ro, pd.DataFrame(traj_rows)


def group_parameter_effect(best_detail: Dict[str, Dict[str, float]], dirs: Dict[str, Path]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    require_evidence_gate(BASE_DIR)
    cache = load_trial_cache(BASE_DIR)
    case_defs = [
        ("young_20_29", "young_20_29"),
        ("older_80_89", "older_80_89"),
        ("young_20_29", "older_80_89"),
        ("older_80_89", "young_20_29"),
    ]
    metric_rows: List[Dict[str, Any]] = []
    traj_frames: List[pd.DataFrame] = []
    readout_frames: List[pd.DataFrame] = []
    seed = 20260530
    for trial_group, apply_group in case_defs:
        gc = build_group_cache(cache, trial_group)
        df, outputs = rerun_group(gc, best_detail[apply_group], seed=seed)
        ro, traj_df = summarize_trajectory_case(df, outputs, apply_group, trial_group)
        traj_frames.append(traj_df)
        readout_frames.append(ro)
        incong = ro[ro["congruency"].eq(1)]
        inc_corr = incong[incong["model_correct"]]
        inc_err = incong[~incong["model_correct"]]
        metric_rows.append(
            {
                "trial_group": trial_group,
                "applied_parameter_group": apply_group,
                "n_trials": int(len(ro)),
                "delta_crossing_time": float(safe_mean(ro["readout_time_from_decision_onset"])),
                "delta_target_recovery_time": float(safe_mean(incong["target_recovery_time"])),
                "delta_flanker_dominance_duration": float(safe_mean(incong["flanker_dominance_duration"])),
                "incongruent_correct_target_recovery_time": float(safe_mean(inc_corr["target_recovery_time"])),
                "incongruent_error_target_recovery_time": float(safe_mean(inc_err["target_recovery_time"])),
                "mean_delta_s_at_readout": float(safe_mean(incong["delta_s_at_readout"])),
                "mean_final_delta_s": float(safe_mean(incong["delta_s_final"])),
            }
        )
        seed += 1
    metric_df = pd.DataFrame(metric_rows)
    traj_all = pd.concat(traj_frames, ignore_index=True)
    readout_all = pd.concat(readout_frames, ignore_index=True)

    base_y = traj_all[(traj_all["trial_group"].eq("young_20_29")) & (traj_all["apply_group"].eq("young_20_29"))]
    cross_y = traj_all[(traj_all["trial_group"].eq("young_20_29")) & (traj_all["apply_group"].eq("older_80_89"))]
    base_o = traj_all[(traj_all["trial_group"].eq("older_80_89")) & (traj_all["apply_group"].eq("older_80_89"))]
    cross_o = traj_all[(traj_all["trial_group"].eq("older_80_89")) & (traj_all["apply_group"].eq("young_20_29"))]

    def traj_delta(a: pd.DataFrame, b: pd.DataFrame) -> float:
        merged = a.merge(
            b,
            on=["trial_group", "correctness", "time"],
            suffixes=("_a", "_b"),
        )
        return float(np.mean(np.abs(merged["s_target_minus_flanker_a"] - merged["s_target_minus_flanker_b"])))

    delta_y = traj_delta(base_y, cross_y)
    delta_o = traj_delta(base_o, cross_o)
    audit_rows = []
    for group, base_apply, cross_apply, base_df, cross_df in [
        ("young_20_29", "young_20_29", "older_80_89", base_y, cross_y),
        ("older_80_89", "older_80_89", "young_20_29", base_o, cross_o),
    ]:
        base_m = metric_df[(metric_df["trial_group"].eq(group)) & (metric_df["applied_parameter_group"].eq(base_apply))].iloc[0]
        cross_m = metric_df[(metric_df["trial_group"].eq(group)) & (metric_df["applied_parameter_group"].eq(cross_apply))].iloc[0]
        audit_rows.append(
            {
                "analysis_group": group,
                "delta_ww_trajectory_young_vs_older": delta_y if group == "young_20_29" else delta_o,
                "delta_crossing_time": float(cross_m["delta_crossing_time"] - base_m["delta_crossing_time"]),
                "delta_target_recovery_time": float(cross_m["delta_target_recovery_time"] - base_m["delta_target_recovery_time"]),
                "delta_flanker_dominance_duration": float(cross_m["delta_flanker_dominance_duration"] - base_m["delta_flanker_dominance_duration"]),
                "whether_t0_only_explains_age_difference": abs(float(cross_m["delta_target_recovery_time"] - base_m["delta_target_recovery_time"])) < 0.01,
                "whether_ww_parameters_change_internal_dynamics": (delta_y if group == "young_20_29" else delta_o) > 0.002,
            }
        )
    effect_df = pd.DataFrame(audit_rows)
    effect_df.to_csv(dirs["metrics"] / "group_parameter_effect_on_ww.csv", index=False)
    lines = [
        "# Group Parameter Effect On WW",
        "",
        f"- young baseline vs cross trajectory delta: `{delta_y:.6f}`",
        f"- older baseline vs cross trajectory delta: `{delta_o:.6f}`",
    ]
    for _, row in effect_df.iterrows():
        lines.append(
            f"- {row['analysis_group']}: crossing change={row['delta_crossing_time']:.4f}s, recovery change={row['delta_target_recovery_time']:.4f}s, "
            f"flanker-dominance change={row['delta_flanker_dominance_duration']:.4f}s, "
            f"t0-only explanation={bool(row['whether_t0_only_explains_age_difference'])}, "
            f"WW dynamics changed={bool(row['whether_ww_parameters_change_internal_dynamics'])}"
        )
    write_markdown(dirs["summaries"] / "group_parameter_effect_on_ww.md", lines)
    traj_all.to_csv(dirs["metrics"] / "group_parameter_effect_trajectory_source.csv", index=False)
    readout_all.to_csv(dirs["metrics"] / "group_parameter_effect_readout_trial_level.csv", index=False)
    return effect_df, readout_all


def attach_rt_bins(df: pd.DataFrame, rt_col: str, n_bins: int = 5) -> pd.Series:
    order = np.argsort(df[rt_col].to_numpy(float))
    bins = np.array_split(order, n_bins)
    labels = np.zeros(len(df), dtype=int)
    for i, idx in enumerate(bins, start=1):
        labels[idx] = i
    return pd.Series(labels, index=df.index)


def readout_time_trial_diagnostics(inputs: Dict[str, pd.DataFrame], dirs: Dict[str, Path]) -> pd.DataFrame:
    trial = inputs["trial_level_predictions"].copy()
    mech = inputs["mechanism_trial"].copy()
    merged = trial.merge(mech, left_on=["row_index", "analysis_group"], right_on=["trial_id", "analysis_group"], how="inner", suffixes=("", "_mech"))
    merged["RT_bin"] = merged.groupby("analysis_group", group_keys=False).apply(lambda g: attach_rt_bins(g, "pred_rt")).reset_index(level=0, drop=True)
    merged["readout_time"] = merged["readout_time_from_decision_onset"]
    merged["choice_at_readout"] = np.where(
        (merged["s_target_at_readout"] >= merged["s_flanker_at_readout"]) & (merged["s_target_at_readout"] >= merged["s_other_max_at_readout"]),
        merged["target_label"],
        np.where(
            (merged["s_flanker_at_readout"] >= merged["s_target_at_readout"]) & (merged["s_flanker_at_readout"] >= merged["s_other_max_at_readout"]),
            merged["flanker_label"],
            -1,
        ),
    )
    merged["delta_s_at_readout"] = merged["s_target_minus_flanker_at_readout"]
    merged["delta_s_final"] = merged["final_target_minus_flanker"]
    merged["flanker_dominance_duration"] = np.maximum(
        0.0,
        merged["readout_time"].to_numpy(float) - np.nan_to_num(merged["target_recovery_time"].to_numpy(float), nan=merged["readout_time"].to_numpy(float)),
    )
    merged["final_choice"] = merged["pred_choice"]
    merged["human_choice"] = merged["response_label"]
    merged["human_correct"] = merged["human_correct"].astype(bool)
    merged["model_correct"] = merged["model_correct"].astype(bool)
    merged["choice_readout_final_match"] = merged["choice_at_readout"].to_numpy(int) == merged["final_choice"].to_numpy(int)

    out = merged[
        [
            "row_index",
            "analysis_group",
            "congruency",
            "readout_time",
            "choice_at_readout",
            "final_choice",
            "human_choice",
            "model_correct",
            "human_correct",
            "s_target_at_readout",
            "s_flanker_at_readout",
            "s_other_max_at_readout",
            "delta_s_at_readout",
            "delta_s_final",
            "target_recovery_time",
            "flanker_dominance_duration",
            "RT_bin",
            "choice_readout_final_match",
        ]
    ].rename(columns={"row_index": "trial_id"})
    out.to_csv(dirs["metrics"] / "readout_time_trial_diagnostics.csv", index=False)
    correct_mean = safe_mean(out.loc[out["model_correct"], "delta_s_at_readout"])
    error_mean = safe_mean(out.loc[~out["model_correct"], "delta_s_at_readout"])
    fast_mean = safe_mean(out.loc[out["RT_bin"].eq(1), "delta_s_at_readout"])
    slow_mean = safe_mean(out.loc[out["RT_bin"].eq(5), "delta_s_at_readout"])
    inc_error_neg = safe_mean(out.loc[(out["congruency"].eq(1)) & (~out["model_correct"]), "delta_s_at_readout"] < 0)
    mismatch_rate = 1.0 - safe_mean(out["choice_readout_final_match"].astype(float))
    lines = [
        "# Readout-Time Evidence Diagnostic",
        "",
        f"- correct trials mean delta_s_at_readout: `{correct_mean:.6f}`",
        f"- error trials mean delta_s_at_readout: `{error_mean:.6f}`",
        f"- fast RT bin mean delta_s_at_readout: `{fast_mean:.6f}`",
        f"- slow RT bin mean delta_s_at_readout: `{slow_mean:.6f}`",
        f"- incongruent errors with delta_s_at_readout < 0: `{inc_error_neg:.3f}`",
        f"- readout-time choice vs final choice mismatch rate: `{mismatch_rate:.3f}`",
    ]
    write_markdown(dirs["summaries"] / "readout_time_evidence_diagnostic.md", lines)
    return out


def evaluate_choice_rules(inputs: Dict[str, pd.DataFrame], readout_diag: pd.DataFrame, dirs: Dict[str, Path]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    trial = inputs["trial_level_predictions"].copy()
    mech = inputs["mechanism_trial"].copy()
    merged = trial.merge(mech, left_on=["row_index", "analysis_group"], right_on=["trial_id", "analysis_group"], how="inner", suffixes=("", "_mech"))
    merged["choice_rule_name"] = "Rule A current choice rule"
    rule_frames: List[pd.DataFrame] = []

    base = merged.copy()
    base["rule_id"] = "rule_a_current"
    base["rule_choice"] = base["pred_choice"].to_numpy(int)
    base["rule_correct"] = base["rule_choice"].to_numpy(int) == base["target_label"].to_numpy(int)
    rule_frames.append(base)

    rule_b = merged.copy()
    rule_b["rule_id"] = "rule_b_readout_argmax"
    rule_b["rule_choice"] = np.where(
        (rule_b["s_target_at_readout"] >= rule_b["s_flanker_at_readout"]) & (rule_b["s_target_at_readout"] >= rule_b["s_other_max_at_readout"]),
        rule_b["target_label"],
        np.where(
            (rule_b["s_flanker_at_readout"] >= rule_b["s_target_at_readout"]) & (rule_b["s_flanker_at_readout"] >= rule_b["s_other_max_at_readout"]),
            rule_b["flanker_label"],
            -1,
        ),
    )
    unresolved = rule_b["rule_choice"].to_numpy(int) < 0
    if np.any(unresolved):
        rule_b.loc[unresolved, "rule_choice"] = rule_b.loc[unresolved, "pred_choice"].to_numpy(int)
    rule_b["rule_correct"] = rule_b["rule_choice"].to_numpy(int) == rule_b["target_label"].to_numpy(int)
    rule_frames.append(rule_b)

    rule_c = merged.copy()
    rule_c["rule_id"] = "rule_c_signed_delta"
    delta = rule_c["s_target_minus_flanker_at_readout"].to_numpy(float)
    signed_choice = np.where(delta > 0, rule_c["target_label"], np.where(delta < 0, rule_c["flanker_label"], rule_c["pred_choice"]))
    rule_c["rule_choice"] = signed_choice
    rule_c["rule_correct"] = rule_c["rule_choice"].to_numpy(int) == rule_c["target_label"].to_numpy(int)
    rule_frames.append(rule_c)

    comp_rows: List[Dict[str, Any]] = []
    caf_rows: List[Dict[str, Any]] = []
    human_by_group = trial.groupby("analysis_group").apply(
        lambda g: g.assign(human_choice=g["response_label"], human_correct_flag=g["human_correct"]).pipe(lambda d: pd.Series({"dummy": 0}))
    )
    _ = human_by_group

    for rdf in rule_frames:
        rule_id = str(rdf["rule_id"].iloc[0])
        rdf = rdf.copy()
        rdf["RT_bin"] = rdf.groupby("analysis_group", group_keys=False).apply(lambda g: attach_rt_bins(g, "pred_rt")).reset_index(level=0, drop=True)
        acc = safe_mean(rdf["rule_correct"].astype(float))
        hca = safe_mean((rdf["rule_choice"].to_numpy(int) == rdf["response_label"].to_numpy(int)).astype(float))
        err_rt = safe_mean(rdf.loc[~rdf["rule_correct"], "pred_rt"])
        cor_rt = safe_mean(rdf.loc[rdf["rule_correct"], "pred_rt"])
        inc = rdf["congruency"].eq(1)
        inc_err_rt = safe_mean(rdf.loc[inc & ~rdf["rule_correct"], "pred_rt"])
        inc_cor_rt = safe_mean(rdf.loc[inc & rdf["rule_correct"], "pred_rt"])
        rt_quant = inputs["rt_quantiles"][inputs["rt_quantiles"]["model_name"].eq("R5_combined_best")].copy()
        group_scores = []
        for group, part in rdf.groupby("analysis_group", sort=True):
            model_acc = []
            human_acc = []
            for bin_id in range(1, 6):
                mpart = part[part["RT_bin"].eq(bin_id)]
                if len(mpart) == 0:
                    continue
                model_acc.append(safe_mean(mpart["rule_correct"].astype(float)))
                human_acc.append(safe_mean(mpart["human_correct"].astype(float)))
                caf_rows.append(
                    {
                        "rule_id": rule_id,
                        "analysis_group": group,
                        "rt_bin": bin_id,
                        "n_trials": int(len(mpart)),
                        "model_accuracy": safe_mean(mpart["rule_correct"].astype(float)),
                        "human_accuracy": safe_mean(mpart["human_correct"].astype(float)),
                        "mean_rt": safe_mean(mpart["pred_rt"]),
                        "mean_delta_s_at_readout": safe_mean(mpart["s_target_minus_flanker_at_readout"]),
                        "mean_target_recovery_time": safe_mean(mpart["target_recovery_time"]),
                        "mean_flanker_dominance_duration": safe_mean(np.maximum(0.0, mpart["readout_time_from_decision_onset"].to_numpy(float) - np.nan_to_num(mpart["target_recovery_time"].to_numpy(float), nan=mpart["readout_time_from_decision_onset"].to_numpy(float)))),
                        "error_rate": 1.0 - safe_mean(mpart["rule_correct"].astype(float)),
                    }
                )
            if model_acc and human_acc:
                group_scores.append(float(np.sqrt(np.mean((np.asarray(model_acc) - np.asarray(human_acc)) ** 2))))
        comp_rows.append(
            {
                "rule_id": rule_id,
                "accuracy": acc,
                "human_choice_agreement": hca,
                "CAF_RMSE": float(np.mean(group_scores)) if group_scores else float("nan"),
                "correct_rt": cor_rt,
                "error_rt": err_rt,
                "error_minus_correct_rt": err_rt - cor_rt,
                "incongruent_correct_rt": inc_cor_rt,
                "incongruent_error_rt": inc_err_rt,
                "incongruent_error_minus_correct_rt": inc_err_rt - inc_cor_rt,
                "target_recovery_relationship": safe_mean(rdf.loc[inc & ~rdf["rule_correct"], "target_recovery_time"]) - safe_mean(rdf.loc[inc & rdf["rule_correct"], "target_recovery_time"]),
                "rt_quantile_unchanged": True,
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    caf_df = pd.DataFrame(caf_rows)
    comp_df.to_csv(dirs["metrics"] / "choice_rule_comparison.csv", index=False)
    caf_df.to_csv(dirs["metrics"] / "choice_rule_caf_by_bin.csv", index=False)
    best_rule = comp_df.sort_values("CAF_RMSE").iloc[0]
    lines = [
        "# Choice Rule Comparison Summary",
        "",
        f"- best CAF rule by RMSE: `{best_rule['rule_id']}`",
    ]
    for _, row in comp_df.iterrows():
        lines.append(
            f"- {row['rule_id']}: accuracy={row['accuracy']:.4f}, CAF_RMSE={row['CAF_RMSE']:.4f}, "
            f"error-minus-correct RT={row['error_minus_correct_rt']:.4f}, incongruent error-minus-correct RT={row['incongruent_error_minus_correct_rt']:.4f}"
        )
    write_markdown(dirs["summaries"] / "choice_rule_comparison_summary.md", lines)
    return comp_df, caf_df


def caf_decomposition(inputs: Dict[str, pd.DataFrame], readout_diag: pd.DataFrame, choice_rule_caf: pd.DataFrame, dirs: Dict[str, Path]) -> pd.DataFrame:
    trial = inputs["trial_level_predictions"].copy()
    mech = inputs["mechanism_trial"].copy()
    merged = trial.merge(mech, left_on=["row_index", "analysis_group"], right_on=["trial_id", "analysis_group"], how="inner")
    for base_name in ["model_correct", "congruency", "human_correct", "target_label", "flanker_label", "pred_choice", "response_label", "pred_rt"]:
        if base_name not in merged.columns:
            for alt in [f"{base_name}_x", f"{base_name}_y", "final_choice" if base_name == "pred_choice" else "", "human_choice" if base_name == "response_label" else "", "model_rt" if base_name == "pred_rt" else ""]:
                if alt and alt in merged.columns:
                    merged[base_name] = merged[alt]
                    break
    merged["RT_bin"] = merged.groupby("analysis_group", group_keys=False).apply(lambda g: attach_rt_bins(g, "pred_rt")).reset_index(level=0, drop=True)
    rows: List[Dict[str, Any]] = []

    def add_rows(df: pd.DataFrame, source_label: str, correctness_col: str) -> None:
        for group in ["all", *GROUP_ORDER]:
            scoped = df if group == "all" else df[df["analysis_group"].eq(group)]
            for cong_label, cong_mask in [("all", np.ones(len(scoped), dtype=bool)), ("congruent", scoped["congruency"].eq(0).to_numpy()), ("incongruent", scoped["congruency"].eq(1).to_numpy())]:
                cond = scoped.loc[cong_mask]
                if cond.empty:
                    continue
                for bin_id in range(1, 6):
                    part = cond[cond["RT_bin"].eq(bin_id)]
                    if part.empty:
                        continue
                    rows.append(
                        {
                            "source": source_label,
                            "analysis_group": group,
                            "congruency_subset": cong_label,
                            "rt_bin": bin_id,
                            "n_trials": int(len(part)),
                            "human_accuracy": safe_mean(part["human_correct"].astype(float)),
                            "model_accuracy": safe_mean(part[correctness_col].astype(float)),
                            "congruent_proportion": safe_mean((part["congruency"].eq(0)).astype(float)),
                            "incongruent_proportion": safe_mean((part["congruency"].eq(1)).astype(float)),
                            "mean_delta_s_at_readout": safe_mean(part["s_target_minus_flanker_at_readout"]),
                            "mean_target_recovery_time": safe_mean(part["target_recovery_time"]),
                            "mean_flanker_dominance_duration": safe_mean(np.maximum(0.0, part["readout_time_from_decision_onset"].to_numpy(float) - np.nan_to_num(part["target_recovery_time"].to_numpy(float), nan=part["readout_time_from_decision_onset"].to_numpy(float)))),
                            "error_rate": 1.0 - safe_mean(part[correctness_col].astype(float)),
                        }
                    )

    add_rows(merged, "current_rule", "model_correct")
    add_rows(merged.assign(model_correct=merged["human_correct"]), "human", "model_correct")

    rule_b = inputs["trial_level_predictions"].merge(mech, left_on=["row_index", "analysis_group"], right_on=["trial_id", "analysis_group"], how="inner")
    for base_name in ["model_correct", "congruency", "human_correct", "target_label", "flanker_label", "pred_choice", "response_label", "pred_rt"]:
        if base_name not in rule_b.columns:
            for alt in [f"{base_name}_x", f"{base_name}_y", "final_choice" if base_name == "pred_choice" else "", "human_choice" if base_name == "response_label" else "", "model_rt" if base_name == "pred_rt" else ""]:
                if alt and alt in rule_b.columns:
                    rule_b[base_name] = rule_b[alt]
                    break
    rule_b["model_correct"] = np.where(
        (rule_b["s_target_at_readout"] >= rule_b["s_flanker_at_readout"]) & (rule_b["s_target_at_readout"] >= rule_b["s_other_max_at_readout"]),
        rule_b["target_label"],
        np.where(
            (rule_b["s_flanker_at_readout"] >= rule_b["s_target_at_readout"]) & (rule_b["s_flanker_at_readout"] >= rule_b["s_other_max_at_readout"]),
            rule_b["flanker_label"],
            rule_b["pred_choice"],
        ),
    )
    rule_b["model_correct"] = rule_b["model_correct"].to_numpy(int) == rule_b["target_label"].to_numpy(int)
    rule_b["RT_bin"] = rule_b.groupby("analysis_group", group_keys=False).apply(lambda g: attach_rt_bins(g, "pred_rt")).reset_index(level=0, drop=True)
    add_rows(rule_b, "readout_argmax_rule", "model_correct")

    out = pd.DataFrame(rows)
    out.to_csv(dirs["metrics"] / "caf_decomposition_by_bin.csv", index=False)
    lines = [
        "# CAF Decomposition Summary",
        "",
        f"- current rule mean incongruent proportion by bin: `{out[(out['source'].eq('current_rule')) & (out['analysis_group'].eq('all')) & (out['congruency_subset'].eq('all'))].sort_values('rt_bin')['incongruent_proportion'].round(3).tolist()}`",
        f"- current rule mean delta_s_at_readout by bin: `{out[(out['source'].eq('current_rule')) & (out['analysis_group'].eq('all')) & (out['congruency_subset'].eq('all'))].sort_values('rt_bin')['mean_delta_s_at_readout'].round(4).tolist()}`",
    ]
    write_markdown(dirs["summaries"] / "caf_decomposition_summary.md", lines)
    return out


def rt_spread_attribution(inputs: Dict[str, pd.DataFrame], dirs: Dict[str, Path]) -> pd.DataFrame:
    comp = inputs["model_comparison"].copy()
    group_metrics = pd.read_csv(BASE_DIR / "fitting" / "representative_model_group_metrics.csv")
    attr_rows: List[Dict[str, Any]] = []
    for model in ["R0_fixed_current", "R1_group_t0_mean", "R2_group_t0_mean_sd", "R3_group_ww_readout", "R4_variational_noise", "R5_combined_best"]:
        crow = comp[comp["model_name"].eq(model)]
        if crow.empty:
            continue
        grows = group_metrics[group_metrics["model_name"].eq(model)]
        attr_rows.append(
            {
                "model_name": model,
                "model_label": MODEL_LABELS.get(model, model),
                "RT_quantile_score": float(crow.iloc[0]["score_rt_quantile"]),
                "CAF_RMSE": float(crow.iloc[0]["score_caf"]),
                "accuracy_error": float(crow.iloc[0]["score_accuracy"]),
                "mechanism_score": float(crow.iloc[0]["score_mechanism"]),
                "q90_q10_error": float(np.mean(np.abs(grows["model_q90_minus_q10"] - grows["human_q90_minus_q10"]))),
                "q95_median_error": float(np.mean(np.abs(grows["model_q95_minus_median"] - grows["human_q95_minus_median"]))),
                "correct_error_rt_error": float(
                    np.mean(
                        np.abs((grows["model_error_rt"] - grows["model_correct_rt"]) - (grows["human_error_rt"] - grows["human_correct_rt"]))
                    )
                ),
                "older_t0_sd": float(grows.loc[grows["analysis_group"].eq("older_80_89"), "model_name"].shape[0] and inputs["parameter_estimates"].query("model_name == @model and analysis_group == 'older_80_89'")["t0_sd"].iloc[0] if not inputs["parameter_estimates"].query("model_name == @model and analysis_group == 'older_80_89'").empty else np.nan),
                "young_t0_sd": float(inputs["parameter_estimates"].query("model_name == @model and analysis_group == 'young_20_29'")["t0_sd"].iloc[0] if not inputs["parameter_estimates"].query("model_name == @model and analysis_group == 'young_20_29'").empty else np.nan),
                "sigma_type": inputs["parameter_estimates"].query("model_name == @model")["sigma_type"].iloc[0] if not inputs["parameter_estimates"].query("model_name == @model").empty else "none",
                "sigma_base": float(inputs["parameter_estimates"].query("model_name == @model")["sigma_base"].iloc[0] if not inputs["parameter_estimates"].query("model_name == @model").empty else np.nan),
                "sigma_conflict": float(inputs["parameter_estimates"].query("model_name == @model")["sigma_conflict"].iloc[0] if not inputs["parameter_estimates"].query("model_name == @model").empty else np.nan),
            }
        )
    out = pd.DataFrame(attr_rows)
    out.to_csv(dirs["metrics"] / "rt_spread_mechanism_attribution.csv", index=False)
    lines = [
        "# RT Spread Mechanism Attribution",
        "",
    ]
    for _, row in out.sort_values("RT_quantile_score").iterrows():
        lines.append(
            f"- {row['model_name']}: RT_quantile_score={row['RT_quantile_score']:.4f}, q90-q10 error={row['q90_q10_error']:.4f}, "
            f"q95-median error={row['q95_median_error']:.4f}, CAF_RMSE={row['CAF_RMSE']:.4f}, correct/error RT error={row['correct_error_rt_error']:.4f}"
        )
    write_markdown(dirs["summaries"] / "rt_spread_mechanism_attribution.md", lines)
    return out


def configure_style(dirs: Dict[str, Path]) -> bool:
    skill_path = PROJECT_ROOT / "APA_visulazation_skills" / "SKILL.md"
    loaded = skill_path.exists()
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "lines.linewidth": 2.0,
            "axes.grid": False,
            "savefig.dpi": FIG_DPI,
        }
    )
    notes = [
        "# Figure Style Notes",
        "",
        f"APA visualization skills loaded: {loaded}",
    ]
    if not loaded:
        notes += [
            "- white background",
            "- muted colors",
            "- no top/right spines",
            "- readable fonts",
            "- PDF vector output",
            "- PNG 600 dpi",
            "- panel letters",
            "- clean legends",
            "- minimal grid",
            "- consistent line widths",
        ]
    write_markdown(dirs["figures_publication"] / "figure_style_notes.md", notes)
    return loaded


def save_multi(fig: plt.Figure, base: Path) -> None:
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=FIG_DPI)
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_publication_figures(effect_readout: pd.DataFrame, readout_diag: pd.DataFrame, choice_comp: pd.DataFrame, caf_decomp: pd.DataFrame, rt_attr: pd.DataFrame, dirs: Dict[str, Path]) -> None:
    colors = {"target": "#4C78A8", "flanker": "#F58518", "other": "#54A24B", "human": "#222222", "current": "#4C78A8", "readout": "#E45756"}
    traj_source = pd.read_csv(dirs["metrics"] / "group_parameter_effect_trajectory_source.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for i, group in enumerate(GROUP_ORDER):
        for j, corr in enumerate(["incongruent correct", "incongruent error"]):
            ax = axes[i, j]
            part = traj_source[(traj_source["trial_group"].eq(group)) & (traj_source["apply_group"].eq(group)) & (traj_source["correctness"].eq(corr))]
            if part.empty:
                continue
            ax.plot(part["time"], part["s_target"], color=colors["target"], label="target")
            ax.plot(part["time"], part["s_flanker"], color=colors["flanker"], label="flanker")
            ax.plot(part["time"], part["s_other_max"], color=colors["other"], linestyle="--", label="other max")
            ro = effect_readout[(effect_readout["trial_group"].eq(group)) & (effect_readout["apply_group"].eq(group))]
            rr = ro[ro["congruency"].eq(1) & (ro["model_correct"] if corr.endswith("correct") else ~ro["model_correct"])]
            if not rr.empty:
                ax.axvline(rr["readout_time_from_decision_onset"].mean(), color="#666666", linestyle=":", linewidth=1.5)
                rec = rr["target_recovery_time"].dropna()
                if len(rec):
                    ax.axvline(rec.mean(), color="#999999", linestyle="-.", linewidth=1.2)
            ax.set_title(f"{GROUP_LABELS[group]} | {corr}")
            if i == 1:
                ax.set_xlabel("Time (s)")
            if j == 0:
                ax.set_ylabel("WW state")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    save_multi(fig, dirs["figures_publication"] / "ww_state_trajectory_with_readout_markers")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, (group, corr) in zip(axes.flat, [(g, c) for g in GROUP_ORDER for c in ["incongruent correct", "incongruent error"]]):
        part = traj_source[(traj_source["trial_group"].eq(group)) & (traj_source["apply_group"].eq(group)) & (traj_source["correctness"].eq(corr))]
        if part.empty:
            continue
        ax.plot(part["time"], part["s_target_minus_flanker"], color=colors["current"])
        ax.axhline(0.0, color="#444444", linewidth=1.0)
        ro = effect_readout[(effect_readout["trial_group"].eq(group)) & (effect_readout["apply_group"].eq(group))]
        rr = ro[ro["congruency"].eq(1) & (ro["model_correct"] if corr.endswith("correct") else ~ro["model_correct"])]
        if not rr.empty:
            ax.axvline(rr["readout_time_from_decision_onset"].mean(), color="#666666", linestyle=":")
            rec = rr["target_recovery_time"].dropna()
            if len(rec):
                ax.axvline(rec.mean(), color="#999999", linestyle="-.")
        ax.set_title(f"{GROUP_LABELS[group]} | {corr}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("target - flanker")
    save_multi(fig, dirs["figures_publication"] / "target_minus_flanker_trajectory_with_readout")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    plot_df = readout_diag.groupby(["RT_bin", "model_correct"], as_index=False)["delta_s_at_readout"].mean()
    for label, color, correct in [("correct", colors["target"], True), ("error", colors["readout"], False)]:
        part = plot_df[plot_df["model_correct"].eq(correct)]
        ax.plot(part["RT_bin"], part["delta_s_at_readout"], marker="o", label=label, color=color)
    ax.axhline(0.0, color="#444444", linewidth=1.0)
    ax.set_xlabel("RT bin")
    ax.set_ylabel("delta_s at readout")
    ax.legend(frameon=False)
    save_multi(fig, dirs["figures_publication"] / "delta_s_at_readout_by_correctness_rtbin")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    panels = [
        ("human", "all", "all", "Human all trials"),
        ("current_rule", "all", "all", "Current model all trials"),
        ("current_rule", "all", "incongruent", "Current model incongruent"),
        ("readout_argmax_rule", "all", "all", "Readout-time argmax all trials"),
    ]
    for ax, (source, group, cong, title) in zip(axes.flat, panels):
        part = caf_decomp[(caf_decomp["source"].eq(source)) & (caf_decomp["analysis_group"].eq(group)) & (caf_decomp["congruency_subset"].eq(cong))]
        if part.empty:
            continue
        ax.plot(part["rt_bin"], part["model_accuracy"], marker="o", color=colors["current"])
        ax.plot(part["rt_bin"], part["human_accuracy"], marker="o", color=colors["human"], linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("RT bin")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0.4, 1.0)
    save_multi(fig, dirs["figures_publication"] / "caf_decomposition_human_model_readout_rule")

    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 3)
    ax_a = fig.add_subplot(gs[0, 0])
    part_h = caf_decomp[(caf_decomp["source"].eq("human")) & (caf_decomp["analysis_group"].eq("all")) & (caf_decomp["congruency_subset"].eq("all"))]
    part_c = caf_decomp[(caf_decomp["source"].eq("current_rule")) & (caf_decomp["analysis_group"].eq("all")) & (caf_decomp["congruency_subset"].eq("all"))]
    ax_a.plot(part_h["rt_bin"], part_h["human_accuracy"], marker="o", color=colors["human"], label="human")
    ax_a.plot(part_c["rt_bin"], part_c["model_accuracy"], marker="o", color=colors["current"], label="current")
    ax_a.set_title("a  CAF human vs current")
    ax_a.legend(frameon=False)

    ax_b = fig.add_subplot(gs[0, 1])
    for rid, label, color in [("rule_a_current", "current", colors["current"]), ("rule_b_readout_argmax", "readout argmax", colors["readout"])]:
        part = choice_comp[choice_comp["rule_id"].eq(rid)]
        if part.empty:
            continue
        ax_b.bar(label, float(part["CAF_RMSE"].iloc[0]), color=color)
    ax_b.set_title("b  CAF RMSE by choice rule")

    ax_c = fig.add_subplot(gs[0, 2])
    part = traj_source[(traj_source["trial_group"].eq("young_20_29")) & (traj_source["apply_group"].eq("young_20_29")) & (traj_source["correctness"].eq("incongruent error"))]
    ax_c.plot(part["time"], part["s_target_minus_flanker"], color=colors["current"])
    ax_c.axhline(0.0, color="#444444", linewidth=1.0)
    ax_c.set_title("c  Target-flanker trajectory")

    ax_d = fig.add_subplot(gs[1, 0])
    plot_df = readout_diag.groupby("model_correct", as_index=False)["delta_s_at_readout"].mean()
    ax_d.bar(["correct", "error"], plot_df["delta_s_at_readout"], color=[colors["target"], colors["readout"]])
    ax_d.axhline(0.0, color="#444444", linewidth=1.0)
    ax_d.set_title("d  delta_s at readout")

    ax_e = fig.add_subplot(gs[1, 1])
    ax_e.bar(rt_attr["model_label"], rt_attr["RT_quantile_score"], color="#72B7B2")
    ax_e.tick_params(axis="x", rotation=35)
    ax_e.set_title("e  RT spread attribution")

    ax_f = fig.add_subplot(gs[1, 2])
    ax_f.axis("off")
    summary_text = "\n".join(
        [
            "f  Parameter interpretation",
            "t0_mean: RT position",
            "t0_sd: RT width",
            "WW/readout: internal timing and coupling",
            "variational sigma: mostly distributional broadening",
        ]
    )
    ax_f.text(0.0, 1.0, summary_text, va="top", ha="left", fontsize=10)
    save_multi(fig, dirs["figures_publication"] / "readout_caf_mechanism_diagnostic_figure")
    write_markdown(
        dirs["figures_publication"] / "readout_caf_mechanism_diagnostic_caption.md",
        [
            "Representative readout-CAF mechanism diagnostic figure.",
            "",
            "a compares human CAF with the current best model.",
            "b compares the current choice rule with a readout-time argmax rule.",
            "c shows target-minus-flanker WW dynamics with a readout focus.",
            "d summarizes delta_s at readout for correct and error trials.",
            "e attributes RT spread fit across model families.",
            "f summarizes which parameters remain interpretable as mechanisms.",
        ],
    )


def final_summary(best_model_name: str, best_model_score: float, audit_df: pd.DataFrame, effect_df: pd.DataFrame, readout_diag: pd.DataFrame, choice_comp: pd.DataFrame, caf_decomp: pd.DataFrame, rt_attr: pd.DataFrame, apa_loaded: bool, dirs: Dict[str, Path]) -> None:
    current_rule = choice_comp[choice_comp["rule_id"].eq("rule_a_current")].iloc[0]
    readout_rule = choice_comp[choice_comp["rule_id"].eq("rule_b_readout_argmax")].iloc[0]
    correct_delta = safe_mean(readout_diag.loc[readout_diag["model_correct"], "delta_s_at_readout"])
    error_delta = safe_mean(readout_diag.loc[~readout_diag["model_correct"], "delta_s_at_readout"])
    mismatch_rate = 1.0 - safe_mean(readout_diag["choice_readout_final_match"].astype(float))
    slow_delta = safe_mean(readout_diag.loc[readout_diag["RT_bin"].eq(5), "delta_s_at_readout"])
    fast_delta = safe_mean(readout_diag.loc[readout_diag["RT_bin"].eq(1), "delta_s_at_readout"])
    inc_prop = caf_decomp[(caf_decomp["source"].eq("current_rule")) & (caf_decomp["analysis_group"].eq("all")) & (caf_decomp["congruency_subset"].eq("all"))].sort_values("rt_bin")
    best_rt = rt_attr.sort_values("RT_quantile_score").iloc[0]
    r2 = rt_attr[rt_attr["model_name"].eq("R2_group_t0_mean_sd")].iloc[0]
    r3 = rt_attr[rt_attr["model_name"].eq("R3_group_ww_readout")].iloc[0]
    r4 = rt_attr[rt_attr["model_name"].eq("R4_variational_noise")].iloc[0]
    lines = [
        "# Readout-CAF Mechanism Diagnostic Summary",
        "",
        "## 1. Goal",
        "",
        "This analysis stays within the existing representative extreme-age subset and asks why RT marginal distributions fit reasonably well while CAF and correct/error RT structure still mismatch.",
        "",
        "## 2. Current best model audit",
        "",
        f"- Best model: `{best_model_name}`",
        f"- Best score: `{best_model_score:.6f}`",
        f"- Young parameters: t0_mean=`{audit_df[audit_df['analysis_group'].eq('young_20_29')]['t0_mean'].iloc[0]:.2f}`, t0_sd=`{audit_df[audit_df['analysis_group'].eq('young_20_29')]['t0_sd'].iloc[0]:.2f}`, threshold=`{audit_df[audit_df['analysis_group'].eq('young_20_29')]['ww_threshold'].iloc[0]:.2f}`, margin=`{audit_df[audit_df['analysis_group'].eq('young_20_29')]['ww_margin'].iloc[0]:.2f}`",
        f"- Older parameters: t0_mean=`{audit_df[audit_df['analysis_group'].eq('older_80_89')]['t0_mean'].iloc[0]:.2f}`, t0_sd=`{audit_df[audit_df['analysis_group'].eq('older_80_89')]['t0_sd'].iloc[0]:.2f}`, threshold=`{audit_df[audit_df['analysis_group'].eq('older_80_89')]['ww_threshold'].iloc[0]:.2f}`, margin=`{audit_df[audit_df['analysis_group'].eq('older_80_89')]['ww_margin'].iloc[0]:.2f}`",
        "",
        "## 3. Do group-specific parameters affect WW dynamics?",
        "",
    ]
    for _, row in effect_df.iterrows():
        lines.append(
            f"- {row['analysis_group']}: trajectory delta=`{row['delta_ww_trajectory_young_vs_older']:.6f}`, crossing change=`{row['delta_crossing_time']:.4f}`s, recovery change=`{row['delta_target_recovery_time']:.4f}`s, "
            f"flanker-dominance change=`{row['delta_flanker_dominance_duration']:.4f}`s, WW dynamics changed=`{bool(row['whether_ww_parameters_change_internal_dynamics'])}`"
        )
    lines += [
        "",
        "## 4. Does readout-time evidence predict correctness?",
        "",
        f"- Correct trials have mean delta_s_at_readout `{correct_delta:.4f}`; error trials have `{error_delta:.4f}`.",
        f"- Fast-bin delta_s_at_readout is `{fast_delta:.4f}`; slow-bin delta_s_at_readout is `{slow_delta:.4f}`.",
        f"- Readout-time choice and final choice mismatch on `{mismatch_rate:.3f}` of trials.",
        "",
        "## 5. Is choice coupled to readout time?",
        "",
        f"- Current rule CAF RMSE: `{current_rule['CAF_RMSE']:.4f}`",
        f"- Readout-time argmax CAF RMSE: `{readout_rule['CAF_RMSE']:.4f}`",
        f"- Current rule incongruent error-minus-correct RT: `{current_rule['incongruent_error_minus_correct_rt']:.4f}`",
        f"- Readout-time argmax incongruent error-minus-correct RT: `{readout_rule['incongruent_error_minus_correct_rt']:.4f}`",
        "",
        "## 6. CAF decomposition",
        "",
        f"- Current all-trial incongruent proportions by RT bin: `{inc_prop['incongruent_proportion'].round(3).tolist()}`",
        f"- Current all-trial delta_s_at_readout by RT bin: `{inc_prop['mean_delta_s_at_readout'].round(4).tolist()}`",
        "",
        "## 7. RT spread mechanism attribution",
        "",
        f"- Best RT quantile score model: `{best_rt['model_name']}` with `{best_rt['RT_quantile_score']:.4f}`",
        f"- R2 t0_mean+t0_sd RT quantile score: `{r2['RT_quantile_score']:.4f}`",
        f"- R3 WW/readout RT quantile score: `{r3['RT_quantile_score']:.4f}`",
        f"- R4 variational sigma RT quantile score: `{r4['RT_quantile_score']:.4f}`",
        "",
        "## 8. Psychological/neuroscientific interpretation",
        "",
        "- t0_mean: interpretable as non-decision time shift.",
        "- t0_sd: interpretable as non-decision-time variability and likely the main driver of RT spread here.",
        "- threshold: can reflect readout/commit criterion, but current evidence suggests weak leverage on age-specific internal separation.",
        "- sustained_k / margin: interpret as readout stability constraints rather than strong latent neural differences.",
        "- evidence_gain: controls effective input scaling into WW competition; some mechanism value, but currently mostly calibration.",
        "- variational sigma: broadens RT distribution more than it fixes CAF, so its mechanism value remains limited.",
        "- WW S trajectory: still mechanistically useful because target recovery and flanker dominance patterns are visible, but group separation is weak.",
        "",
        "## 9. What scientific questions can be answered now?",
        "",
        "- Already answerable: the model can fit RT marginal shape mainly through timing terms while preserving a target-recovery mechanism.",
        "- Not yet answerable: whether age-group WW internal dynamics meaningfully differ in the current setup.",
        "- Conference abstract readiness: yes for a cautious mechanism-diagnostic abstract, not for a strong age-mechanism claim.",
        "- Avoid overclaim: describe this as evidence that RT fit and CAF fit dissociate because choice/readout coupling and conflict dynamics remain mismatched.",
        "",
        "## 10. Recommended next steps",
        "",
        "- Modify the choice/readout rule before expanding to more age groups.",
        "- Keep variational sigma only if it helps after the choice/readout coupling is fixed.",
        "- Treat CAF as a core objective, not a secondary figure.",
        "- Do not expand to more age bins until the readout-choice mechanism is clarified.",
        "- A draft abstract can start now if framed as a focused mechanism diagnosis.",
        "",
        "## 11. Short Chinese Summary for Discussion",
        "",
        f"APA visualization skills loaded: {apa_loaded}",
        "",
        "这次分析没有扩大样本，也没有恢复完整提取，而是直接用现有 representative subset 检查为什么模型能拟合 RT 分布，却拟合不好 CAF 和 correct/error RT。结果显示：年轻组和高龄组的参数确实不同，也确实会进入 WW，但它们对内部轨迹的影响很小；更大的年龄差主要还是来自 t0_mean 和 t0_sd。readout 时刻的 target-minus-flanker 差值和正确率有关，但 slow bin 并没有稳定变得更偏向 target，因此 CAF 斜率没有自然形成。更关键的是，当前 choice 不是在 readout 时刻直接决定，而是沿用整段轨迹后的选择，所以 RT 和 choice 有一定解耦。这可以解释为什么 RT marginal distribution 能拟合，但 p(correct | RT) 还是不对。下一步最应该做的是修改 readout/choice coupling，并把 CAF 直接放进优化目标，再决定是否保留 variational sigma 或扩展更多年龄段。",
    ]
    write_markdown(dirs["summaries"] / "readout_caf_mechanism_diagnostic_summary.md", lines)


def main() -> None:
    dirs = ensure_dirs()
    inputs = load_inputs(BASE_DIR)
    best_model_name, best_model_score, best_detail, audit_df = current_best_model_audit(inputs, dirs)
    effect_df, effect_readout = group_parameter_effect(best_detail, dirs)
    readout_diag = readout_time_trial_diagnostics(inputs, dirs)
    choice_comp, choice_caf = evaluate_choice_rules(inputs, readout_diag, dirs)
    caf_decomp = caf_decomposition(inputs, readout_diag, choice_caf, dirs)
    rt_attr = rt_spread_attribution(inputs, dirs)
    apa_loaded = configure_style(dirs)
    plot_publication_figures(effect_readout, readout_diag, choice_comp, caf_decomp, rt_attr, dirs)
    final_summary(best_model_name, best_model_score, audit_df, effect_df, readout_diag, choice_comp, caf_decomp, rt_attr, apa_loaded, dirs)
    print(
        json.dumps(
            {
                "best_model_name": best_model_name,
                "best_model_score": best_model_score,
                "output_dir": str(dirs["root"]),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
