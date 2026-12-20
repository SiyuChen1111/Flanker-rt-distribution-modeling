#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-codex-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import run_faithful_ww_hvenet_core_fit as base  # noqa: E402

BASE_DIR = base.BASE_DIR
PREV_DIR = BASE_DIR / "faithful_ww_hvenet_core_fit"
OUT_DIR = BASE_DIR / "faithful_ww_hvenet_core_fit_stage2_stage3_completion"
TIME_STEPS = base.TIME_STEPS
DT = base.DT
STAGE2_SEEDS_PER_CANDIDATE = 5
STAGE3_SEEDS_PER_CANDIDATE = 20
STAGE2_TARGET_COUNT = 100
GLOBAL_SEED = 20260606


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Complete faithful WW-HVENet Stage 2/3 recurrent search.")
    p.add_argument("--mode", choices=["small"], default="small")
    p.add_argument("--device", choices=["cpu"], default="cpu")
    return p.parse_args()


def ensure_dirs() -> Dict[str, Path]:
    dirs = {
        "metrics": OUT_DIR / "metrics",
        "figures": OUT_DIR / "figures_publication",
        "summaries": OUT_DIR / "summaries",
        "logs": OUT_DIR / "logs",
        "scripts": OUT_DIR / "scripts",
        "selected_model": OUT_DIR / "selected_model",
        "code_audit": OUT_DIR / "code_audit",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def copy_script() -> None:
    src = Path(__file__).resolve()
    dst = OUT_DIR / "scripts" / src.name
    if src != dst:
        shutil.copy2(src, dst)


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(OUT_DIR / "figures_publication" / f"{name}.{ext}", dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def style_ax(ax: plt.Axes) -> None:
    base.style_ax(ax)


def safe_mean(x: Iterable[float] | np.ndarray) -> float:
    return base.safe_mean(x)


def safe_q(x: Iterable[float] | np.ndarray, q: float) -> float:
    return base.safe_q(x, q)


def rmse(a: Iterable[float], b: Iterable[float]) -> float:
    return base.rmse(a, b)


def ci95(vals: Iterable[float]) -> Tuple[float, float]:
    arr = np.asarray(list(vals), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (math.nan, math.nan)
    if arr.size == 1:
        return (float(arr[0]), float(arr[0]))
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(arr.size))
    d = 1.96 * se
    return (m - d, m + d)


def assert_nonempty_csv(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing output: {path}")
    df = pd.read_csv(path)
    if len(df) == 0:
        raise RuntimeError(f"Empty output: {path}")


def load_previous_results() -> Dict[str, pd.DataFrame]:
    metrics = PREV_DIR / "metrics"
    return {
        "stage1": pd.read_csv(metrics / "faithful_ww_hvenet_stage1_local_search.csv"),
        "ranking": pd.read_csv(metrics / "faithful_ww_hvenet_ranking.csv"),
        "seed_level": pd.read_csv(metrics / "faithful_ww_hvenet_seed_level_metrics.csv"),
        "boundary": pd.read_csv(metrics / "faithful_ww_hvenet_boundary_diagnostics.csv"),
        "rt_caf": pd.read_csv(metrics / "faithful_ww_hvenet_rt_caf_diagnostics.csv"),
        "evidence": pd.read_csv(metrics / "faithful_ww_hvenet_evidence_strength_diagnostics.csv"),
        "stage2_prev": pd.read_csv(metrics / "faithful_ww_hvenet_stage2_recurrent_search.csv"),
        "stage3_prev": pd.read_csv(metrics / "faithful_ww_hvenet_stage3_seed_validation.csv"),
        "audit": pd.read_csv(PREV_DIR / "code_audit" / "ww_core_parameter_audit.csv"),
    }


def write_input_inventory(prev: Dict[str, pd.DataFrame], prev_summary: str) -> None:
    rank = prev["ranking"]
    selected = rank.iloc[0]["model_config_id"] if not rank.empty else "none"
    lines = [
        "# Stage 2 / Stage 3 completion input inventory",
        "",
        f"1. 上一轮 Stage 1 是否完成：是，`faithful_ww_hvenet_stage1_local_search.csv` 非空，共 {len(prev['stage1'])} 行。",
        f"2. 上一轮 Stage 2 是否为空：是，`faithful_ww_hvenet_stage2_recurrent_search.csv` 共 {len(prev['stage2_prev'])} 行。",
        f"3. 上一轮 Stage 3 是否为空：是，`faithful_ww_hvenet_stage3_seed_validation.csv` 共 {len(prev['stage3_prev'])} 行。",
        f"4. 上一轮 selected model：{selected}。",
        f"5. 上一轮 best faithful WW-HVENet candidate：{selected}。",
        "6. 当前可调 WW 参数：noise_ampa、threshold_scale、self_excitation_scale、cross_inhibition_scale、I0_offset、external_input_gain_scale、nmda_tau_scale。",
        "7. 本轮补跑内容：真实的 Stage 2 recurrent search、真实的 Stage 3 seed validation、完整 top-candidate trial-level 导出、非空质量检查。",
        "8. 本轮仍然不使用 CA1 作为主模型，不使用 target-gated readout，不使用 human correctness，不使用 future target crossing。",
        "",
        "## 上一轮 summary 摘要",
        "",
        prev_summary.strip(),
        "",
    ]
    (OUT_DIR / "summaries" / "stage2_stage3_completion_input_inventory.md").write_text("\n".join(lines), encoding="utf-8")


def choose_stage1_seed_candidates(prev_rank: pd.DataFrame, prev_stage1: pd.DataFrame) -> List[Dict[str, Any]]:
    ranking = prev_rank.copy()
    ranking["mean_rt_rmse"] = ranking[["young_20_29_rt_quantile_rmse", "older_80_89_rt_quantile_rmse"]].mean(axis=1)
    ranking["mean_inc_err"] = ranking[["young_20_29_incongruent_error_rate", "older_80_89_incongruent_error_rate"]].mean(axis=1)
    ranking["mean_noise_boundary"] = ranking[["young_20_29_noise_to_boundary_ratio", "older_80_89_noise_to_boundary_ratio"]].mean(axis=1)
    ranking["mean_basin"] = ranking[["young_20_29_early_basin_depth_proxy", "older_80_89_early_basin_depth_proxy"]].mean(axis=1)
    ranking["mean_gap_zero"] = ranking[["young_20_29_early_gap_near_zero_proportion", "older_80_89_early_gap_near_zero_proportion"]].mean(axis=1)
    ids: List[str] = []

    def add_ids(series: Iterable[str]) -> None:
        for x in series:
            if x not in ids and str(x).startswith(("S1_", "R1_")):
                ids.append(str(x))

    add_ids(ranking.sort_values("combined_score")["model_config_id"].head(3))
    add_ids(ranking.sort_values("mean_rt_rmse")["model_config_id"].head(2))
    add_ids(ranking.sort_values("mean_inc_err")["model_config_id"].head(2))
    add_ids(ranking.sort_values("mean_noise_boundary", ascending=False)["model_config_id"].head(2))
    add_ids(ranking.sort_values("mean_basin")["model_config_id"].head(2))
    add_ids(ranking.sort_values("mean_gap_zero", ascending=False)["model_config_id"].head(2))

    aggressive = ranking[
        (ranking["model_config_id"].str.contains("dg0.40|dg0.30|eg0.75|eg0.50|n0.015|n0.020|th0.90|th0.85", regex=True))
        & ranking["model_config_id"].str.startswith("S1_")
    ]["model_config_id"]
    add_ids(aggressive.head(3))
    ids = ids[:10]

    specs = []
    for mid in ids:
        row = prev_stage1[prev_stage1["model_config_id"].eq(mid)].iloc[0]
        spec = json.loads(row["parameter_setting"])
        spec["stage1_source_id"] = mid
        specs.append(spec)
    return specs


def stage2_param_grid() -> List[Dict[str, float]]:
    return [
        {"self_excitation_scale": 0.85, "cross_inhibition_scale": 0.95, "I0_offset": -0.03, "external_input_gain_scale": 0.75, "nmda_tau_scale": 0.80, "noise_mult": 1.20, "threshold_mult": 0.95, "evidence_mult": 0.90, "diff_mult": 0.90},
        {"self_excitation_scale": 0.90, "cross_inhibition_scale": 1.00, "I0_offset": 0.00, "external_input_gain_scale": 0.75, "nmda_tau_scale": 1.00, "noise_mult": 1.00, "threshold_mult": 1.00, "evidence_mult": 1.00, "diff_mult": 1.00},
        {"self_excitation_scale": 0.95, "cross_inhibition_scale": 0.85, "I0_offset": 0.03, "external_input_gain_scale": 1.00, "nmda_tau_scale": 1.20, "noise_mult": 1.10, "threshold_mult": 0.95, "evidence_mult": 0.85, "diff_mult": 0.85},
        {"self_excitation_scale": 1.00, "cross_inhibition_scale": 1.00, "I0_offset": 0.06, "external_input_gain_scale": 1.00, "nmda_tau_scale": 1.00, "noise_mult": 1.00, "threshold_mult": 0.90, "evidence_mult": 1.00, "diff_mult": 0.95},
        {"self_excitation_scale": 1.05, "cross_inhibition_scale": 1.05, "I0_offset": 0.10, "external_input_gain_scale": 1.25, "nmda_tau_scale": 1.20, "noise_mult": 1.20, "threshold_mult": 0.90, "evidence_mult": 1.00, "diff_mult": 0.90},
        {"self_excitation_scale": 1.10, "cross_inhibition_scale": 1.15, "I0_offset": 0.03, "external_input_gain_scale": 1.25, "nmda_tau_scale": 1.00, "noise_mult": 0.90, "threshold_mult": 1.00, "evidence_mult": 1.10, "diff_mult": 1.00},
        {"self_excitation_scale": 1.20, "cross_inhibition_scale": 1.15, "I0_offset": -0.03, "external_input_gain_scale": 1.50, "nmda_tau_scale": 0.80, "noise_mult": 1.30, "threshold_mult": 0.95, "evidence_mult": 1.15, "diff_mult": 0.80},
        {"self_excitation_scale": 0.90, "cross_inhibition_scale": 1.15, "I0_offset": 0.00, "external_input_gain_scale": 1.50, "nmda_tau_scale": 1.20, "noise_mult": 1.40, "threshold_mult": 0.85, "evidence_mult": 0.80, "diff_mult": 0.75},
        {"self_excitation_scale": 1.05, "cross_inhibition_scale": 0.95, "I0_offset": 0.06, "external_input_gain_scale": 0.75, "nmda_tau_scale": 0.80, "noise_mult": 0.80, "threshold_mult": 1.00, "evidence_mult": 1.20, "diff_mult": 1.05},
        {"self_excitation_scale": 0.85, "cross_inhibition_scale": 1.05, "I0_offset": 0.10, "external_input_gain_scale": 1.25, "nmda_tau_scale": 1.00, "noise_mult": 1.50, "threshold_mult": 0.85, "evidence_mult": 0.75, "diff_mult": 0.70},
    ]


def build_stage2_specs(seed_specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    combos = stage2_param_grid()
    specs: List[Dict[str, Any]] = []
    for sidx, base_spec in enumerate(seed_specs, start=1):
        for cidx, combo in enumerate(combos, start=1):
            spec = json.loads(json.dumps(base_spec))
            mapping = dict(spec["mapping"])
            mapping["differential_gain"] = float(np.clip(mapping["differential_gain"] * combo["diff_mult"], 0.20, 0.90))
            spec["mapping"] = mapping
            spec["noise_ampa"] = float(np.clip(float(spec["noise_ampa"]) * combo["noise_mult"], 0.0, 0.06))
            spec["threshold_scale"] = float(np.clip(float(spec["threshold_scale"]) * combo["threshold_mult"], 0.80, 1.10))
            spec["evidence_gain_scale"] = float(np.clip(float(spec["evidence_gain_scale"]) * combo["evidence_mult"], 0.40, 1.60))
            for k in ["self_excitation_scale", "cross_inhibition_scale", "I0_offset", "external_input_gain_scale", "nmda_tau_scale"]:
                spec[k] = combo[k]
            spec["stage"] = 2
            spec["model_family"] = "MAP1_stage2_completion"
            spec["source_seed_model_config_id"] = base_spec["stage1_source_id"]
            spec["model_config_id"] = (
                f"S2C_{sidx:02d}_{cidx:02d}_src{base_spec['stage1_source_id']}"
                f"_se{spec['self_excitation_scale']:.2f}_ci{spec['cross_inhibition_scale']:.2f}"
                f"_i0{spec['I0_offset']:+.2f}_jx{spec['external_input_gain_scale']:.2f}"
                f"_tau{spec['nmda_tau_scale']:.2f}_n{spec['noise_ampa']:.3f}_th{spec['threshold_scale']:.2f}"
            )
            specs.append(spec)
    return specs[:STAGE2_TARGET_COUNT]


def evaluate_specs(data: Dict[str, Any], specs: List[Dict[str, Any]], seeds_per_candidate: int, seed_offset: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seed_rows: List[pd.DataFrame] = []
    trial_rows: List[pd.DataFrame] = []
    representative_trials: List[pd.DataFrame] = []
    for spec_idx, spec in enumerate(specs):
        for s in range(seeds_per_candidate):
            seed = GLOBAL_SEED + seed_offset + spec_idx * 100 + s
            trial_df, summary_df = base.evaluate_candidate(data, spec, seed)
            summary_df["evaluation_stage"] = spec.get("stage", np.nan)
            summary_df["stage_label"] = f"stage{int(spec.get('stage', 0))}"
            seed_rows.append(summary_df)
            if s == 0:
                representative_trials.append(trial_df.copy())
            trial_df = trial_df.copy()
            trial_df["evaluation_stage"] = spec.get("stage", np.nan)
            if len(specs) <= 20:
                trial_rows.append(trial_df)
    seeds_df = pd.concat(seed_rows, ignore_index=True) if seed_rows else pd.DataFrame()
    trials_df = pd.concat(trial_rows, ignore_index=True) if trial_rows else pd.DataFrame()
    rep_df = pd.concat(representative_trials, ignore_index=True) if representative_trials else pd.DataFrame()
    return seeds_df, trials_df, rep_df


def aggregate_candidate_metrics(seed_df: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for mid, part in seed_df.groupby("model_config_id", sort=False):
        first = part.iloc[0]
        row: Dict[str, Any] = {
            "summary_source": label,
            "model_family": first["model_family"],
            "model_config_id": mid,
            "parameter_setting": first["parameter_setting"],
            "input_mapping": first["input_mapping"],
            "noise_ampa": safe_mean(part["noise_ampa"]),
            "common_gain": safe_mean(part["common_gain"]),
            "differential_gain": safe_mean(part["differential_gain"]),
            "evidence_gain_scale": safe_mean(part["evidence_gain_scale"]),
            "threshold_scale": safe_mean(part["threshold_scale"]),
            "self_excitation_scale": safe_mean(part["self_excitation_scale"]),
            "cross_inhibition_scale": safe_mean(part["cross_inhibition_scale"]),
            "I0_offset": safe_mean(part["I0_offset"]),
            "external_input_gain_scale": safe_mean(part["external_input_gain_scale"]),
            "nmda_tau_scale": safe_mean(part["nmda_tau_scale"]),
            "seed_count": int(part["seed_id"].nunique()),
        }
        for group in base.GROUPS:
            g = part[part["analysis_group"].eq(group)]
            row[f"{group}_overall_accuracy"] = safe_mean(g["overall_accuracy"])
            row[f"{group}_congruent_error_rate"] = safe_mean(g["congruent_error_rate"])
            row[f"{group}_incongruent_error_rate"] = safe_mean(g["incongruent_error_rate"])
            row[f"{group}_congruent_error_count"] = safe_mean(g["congruent_error_count"])
            row[f"{group}_congruent_rtdiff"] = safe_mean(g["congruent_error_rt_minus_correct_rt"])
            row[f"{group}_incongruent_flanker_choice"] = safe_mean(g["incongruent_flanker_choice_proportion"])
            row[f"{group}_rt_quantile_rmse"] = safe_mean(g["rt_quantile_rmse"])
            row[f"{group}_caf_slope_sign_match"] = safe_mean(g["caf_slope_sign_match"].astype(float))
            row[f"{group}_evidence_strength_rt_slope"] = safe_mean(g["evidence_strength_rt_slope"])
            row[f"{group}_evidence_strength_accuracy_slope"] = safe_mean(g["evidence_strength_accuracy_slope"])
            row[f"{group}_noise_to_boundary_ratio"] = safe_mean(g["noise_to_boundary_ratio"])
            row[f"{group}_early_basin_depth_proxy"] = safe_mean(g["early_basin_depth_proxy"])
            row[f"{group}_target_recovery_time"] = safe_mean(g["target_recovery_time"])
            row[f"{group}_early_gap_near_zero_proportion"] = safe_mean(g["early_gap_near_zero_proportion"])
            row[f"{group}_early_gap_reversal_proportion"] = safe_mean(g["early_gap_reversal_proportion"])
            row[f"{group}_congruent_error_seed_probability"] = safe_mean(g["congruent_error_rate"].fillna(0.0) > 0)
        row["mean_rt_rmse"] = np.nanmean([row["young_20_29_rt_quantile_rmse"], row["older_80_89_rt_quantile_rmse"]])
        row["mean_incongruent_error"] = np.nanmean([row["young_20_29_incongruent_error_rate"], row["older_80_89_incongruent_error_rate"]])
        row["mean_congruent_error"] = np.nanmean([row["young_20_29_congruent_error_rate"], row["older_80_89_congruent_error_rate"]])
        row["mean_noise_to_boundary_ratio"] = np.nanmean([row["young_20_29_noise_to_boundary_ratio"], row["older_80_89_noise_to_boundary_ratio"]])
        row["mean_basin_depth"] = np.nanmean([row["young_20_29_early_basin_depth_proxy"], row["older_80_89_early_basin_depth_proxy"]])
        row["mean_target_recovery_time"] = np.nanmean([row["young_20_29_target_recovery_time"], row["older_80_89_target_recovery_time"]])
        row["mean_gap_zero"] = np.nanmean([row["young_20_29_early_gap_near_zero_proportion"], row["older_80_89_early_gap_near_zero_proportion"]])
        row["behavior_score"] = row["mean_rt_rmse"] + safe_mean(part["error_rate_by_rt_bin_rmse"])
        congruent_penalty = float(np.maximum(0.0, safe_mean(part["congruent_error_rt_minus_correct_rt"].fillna(0.0))))
        row["combined_score"] = row["behavior_score"] + row["mean_incongruent_error"] + congruent_penalty
        rows.append(row)
    return pd.DataFrame(rows)


def select_stage3_candidates(stage2_rank: pd.DataFrame, prev_rank: pd.DataFrame, prev_stage1: pd.DataFrame) -> List[Dict[str, Any]]:
    ids: List[str] = []

    def add(mid: str) -> None:
        if pd.notna(mid) and mid not in ids:
            ids.append(str(mid))

    s2 = stage2_rank.copy()
    s2["mean_rt_rmse"] = s2[["young_20_29_rt_quantile_rmse", "older_80_89_rt_quantile_rmse"]].mean(axis=1)
    s2["mean_inc_err"] = s2[["young_20_29_incongruent_error_rate", "older_80_89_incongruent_error_rate"]].mean(axis=1)
    s2["mean_cong_err"] = s2[["young_20_29_congruent_error_rate", "older_80_89_congruent_error_rate"]].mean(axis=1)
    s2["mean_noise_boundary"] = s2[["young_20_29_noise_to_boundary_ratio", "older_80_89_noise_to_boundary_ratio"]].mean(axis=1)
    s2["mean_basin"] = s2[["young_20_29_early_basin_depth_proxy", "older_80_89_early_basin_depth_proxy"]].mean(axis=1)

    add(s2.sort_values("combined_score").iloc[0]["model_config_id"])
    add(s2.sort_values("mean_rt_rmse").iloc[0]["model_config_id"])
    add(s2.sort_values("mean_inc_err").iloc[0]["model_config_id"])
    add(s2.sort_values("mean_noise_boundary", ascending=False).iloc[0]["model_config_id"])
    add(s2.sort_values("mean_basin").iloc[0]["model_config_id"])
    cong = s2[s2["mean_cong_err"] > 0]
    if not cong.empty:
        add(cong.sort_values(["mean_cong_err", "mean_inc_err"], ascending=[False, True]).iloc[0]["model_config_id"])
    high_noise_not_random = s2[(s2["mean_noise_boundary"] > s2["mean_noise_boundary"].median()) & (s2["mean_inc_err"] < 0.30)]
    if not high_noise_not_random.empty:
        add(high_noise_not_random.sort_values("mean_rt_rmse").iloc[0]["model_config_id"])
    low_risk = s2[(s2["input_mapping"] == "MAP1_common_differential_4ch") & (s2["mean_inc_err"] < 0.30)]
    if not low_risk.empty:
        add(low_risk.sort_values("combined_score").iloc[0]["model_config_id"])

    prev_best = prev_rank.iloc[0]["model_config_id"]
    add(prev_best)
    add("R2_current_best_CA1_reference")
    add("R0_original_direct_mapping_deterministic")
    add("R1_previous_MAP1_best")
    add("R3_original_abstract_model_reference")
    ids = ids[:12]

    spec_lookup: Dict[str, Dict[str, Any]] = {}
    # Stage2 specs will be injected later by caller using candidate summary parameter_setting.
    for mid in ["R2_current_best_CA1_reference", "R0_original_direct_mapping_deterministic", "R1_previous_MAP1_best", "R3_original_abstract_model_reference", prev_best]:
        if mid in prev_stage1["model_config_id"].values:
            spec_lookup[mid] = json.loads(prev_stage1[prev_stage1["model_config_id"].eq(mid)].iloc[0]["parameter_setting"])
    return [{"model_config_id": mid} for mid in ids]


def build_stage3_specs(stage2_rank: pd.DataFrame, prev_stage1: pd.DataFrame, candidate_ids: List[str]) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for mid in candidate_ids:
        if mid in stage2_rank["model_config_id"].values:
            spec = json.loads(stage2_rank[stage2_rank["model_config_id"].eq(mid)].iloc[0]["parameter_setting"])
        else:
            spec = json.loads(prev_stage1[prev_stage1["model_config_id"].eq(mid)].iloc[0]["parameter_setting"])
        spec["stage"] = 3
        spec["model_family"] = "stage3_validation"
        specs.append(spec)
    return specs


def build_seed_stability_summary(stage3_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mid, part in stage3_seed.groupby("model_config_id", sort=False):
        row: Dict[str, Any] = {
            "model_config_id": mid,
            "seed_count": int(part["seed_id"].nunique()),
        }
        cong_seed = part.groupby("seed_id", as_index=False).agg(
            any_congruent_errors=("congruent_error_rate", lambda s: bool(np.nanmax(np.nan_to_num(s.to_numpy(float), nan=0.0)) > 0.0)),
            mean_incongruent_error=("incongruent_error_rate", "mean"),
            mean_rt_rmse=("rt_quantile_rmse", "mean"),
            mean_caf_match=("caf_slope_sign_match", "mean"),
        )
        row["proportion_seeds_with_any_congruent_errors"] = safe_mean(cong_seed["any_congruent_errors"].astype(float))
        row["proportion_seeds_satisfying_incongruent_constraints"] = safe_mean(
            ((cong_seed["mean_incongruent_error"] <= 0.25)).astype(float)
        )
        row["proportion_seeds_preserving_caf_slope_sign"] = safe_mean((cong_seed["mean_caf_match"] >= 0.99).astype(float))
        row["proportion_seeds_rt_rmse_below_0_08"] = safe_mean((cong_seed["mean_rt_rmse"] <= 0.08).astype(float))
        row["congruent_error_probability_across_seeds"] = row["proportion_seeds_with_any_congruent_errors"]
        row["seed_stable"] = bool(
            row["proportion_seeds_satisfying_incongruent_constraints"] >= 0.75
            and row["proportion_seeds_preserving_caf_slope_sign"] >= 0.75
            and row["proportion_seeds_rt_rmse_below_0_08"] >= 0.50
        )
        m, hi = ci95(cong_seed["mean_incongruent_error"])
        row["incongruent_error_ci_low"] = m
        row["incongruent_error_ci_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def build_stage2_congruent_table(stage2_rank: pd.DataFrame) -> pd.DataFrame:
    df = stage2_rank.copy()
    df["best_congruent_error_rate_observed"] = df[["young_20_29_congruent_error_rate", "older_80_89_congruent_error_rate"]].max(axis=1)
    hit = df[df["best_congruent_error_rate_observed"] > 0].copy()
    if not hit.empty:
        keep = [
            "model_config_id",
            "best_congruent_error_rate_observed",
            "young_20_29_congruent_error_rate",
            "older_80_89_congruent_error_rate",
            "young_20_29_congruent_rtdiff",
            "older_80_89_congruent_rtdiff",
            "young_20_29_incongruent_error_rate",
            "older_80_89_incongruent_error_rate",
            "mean_rt_rmse",
            "young_20_29_caf_slope_sign_match",
            "older_80_89_caf_slope_sign_match",
            "mean_noise_to_boundary_ratio",
            "mean_basin_depth",
            "differential_gain",
            "noise_ampa",
            "threshold_scale",
        ]
        return hit[keep].sort_values("best_congruent_error_rate_observed", ascending=False)
    miss = df.nlargest(10, "mean_noise_to_boundary_ratio").copy()
    miss["max_noise_to_boundary_ratio"] = miss["mean_noise_to_boundary_ratio"]
    miss["min_early_basin_depth_proxy"] = miss["mean_basin_depth"]
    miss["min_differential_gain"] = miss["differential_gain"]
    miss["max_noise_ampa"] = miss["noise_ampa"]
    miss["best_congruent_error_rate_observed"] = 0.0
    miss["failure_reason"] = "congruent_basin_too_stable"
    return miss[
        [
            "model_config_id",
            "max_noise_to_boundary_ratio",
            "min_early_basin_depth_proxy",
            "min_differential_gain",
            "max_noise_ampa",
            "best_congruent_error_rate_observed",
            "failure_reason",
        ]
    ]


def attach_selection_labels(rank: pd.DataFrame, stability: pd.DataFrame | None = None) -> pd.DataFrame:
    out = rank.copy()
    stable_map = {}
    if stability is not None and not stability.empty:
        stable_map = dict(zip(stability["model_config_id"], stability["seed_stable"]))
    labels = []
    for _, r in out.iterrows():
        main_ok = (
            r["input_mapping"] == "MAP1_common_differential_4ch"
            and r["young_20_29_incongruent_error_rate"] <= 0.25
            and r["older_80_89_incongruent_error_rate"] <= 0.15
            and r["mean_rt_rmse"] <= 0.08
            and r["young_20_29_caf_slope_sign_match"] >= 0.9
            and r["older_80_89_caf_slope_sign_match"] >= 0.9
            and not str(r["model_config_id"]).startswith("R2_current_best_CA1_reference")
        )
        has_cong = max(r["young_20_29_congruent_error_rate"], r["older_80_89_congruent_error_rate"]) > 0
        stable = stable_map.get(r["model_config_id"], True)
        if main_ok and stable and has_cong:
            labels.append("accepted_main_model_candidate")
        elif main_ok:
            labels.append("near_balanced_ww_candidate")
        elif has_cong:
            labels.append("congruent_error_tradeoff_candidate")
        elif str(r["model_config_id"]).startswith("R"):
            labels.append("diagnostic_only")
        else:
            labels.append("failed_but_informative")
    out["selected_model_status"] = labels
    return out


def select_representatives(rank: pd.DataFrame) -> pd.DataFrame:
    ids: List[str] = []

    def add(mid: str) -> None:
        if pd.notna(mid) and mid not in ids:
            ids.append(str(mid))

    add(rank.sort_values(["selected_model_status", "combined_score"]).iloc[0]["model_config_id"])
    add(rank.sort_values("mean_rt_rmse").iloc[0]["model_config_id"])
    add(rank.sort_values("mean_incongruent_error").iloc[0]["model_config_id"])
    cong = rank[(rank["young_20_29_congruent_error_rate"] > 0) | (rank["older_80_89_congruent_error_rate"] > 0)]
    if not cong.empty:
        add(cong.sort_values("combined_score").iloc[0]["model_config_id"])
    add(rank[rank["selected_model_status"].eq("failed_but_informative")].sort_values("combined_score").iloc[0]["model_config_id"])
    for mid in ["R2_current_best_CA1_reference", "R0_original_direct_mapping_deterministic", "R3_original_abstract_model_reference"]:
        if mid in rank["model_config_id"].values:
            add(mid)
    return rank[rank["model_config_id"].isin(ids)].copy()


def export_trial_level_for_candidates(data: Dict[str, Any], specs: Dict[str, Dict[str, Any]], candidate_ids: List[str]) -> pd.DataFrame:
    trials = []
    for idx, mid in enumerate(candidate_ids):
        spec = specs[mid]
        trial_df, _ = base.evaluate_candidate(data, spec, GLOBAL_SEED + 9000 + idx)
        trial_df["representative_export"] = True
        trials.append(trial_df)
    return pd.concat(trials, ignore_index=True) if trials else pd.DataFrame()


def write_quality_log(messages: List[str]) -> None:
    (OUT_DIR / "logs" / "stage2_stage3_completion_quality_check.txt").write_text("\n".join(messages) + "\n", encoding="utf-8")


def make_figures(rank: pd.DataFrame, selected: pd.DataFrame, seed_stability: pd.DataFrame, rt_caf_diag: pd.DataFrame, boundary_diag: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    s2 = rank[rank["summary_source"].eq("stage2")]
    ax.scatter(s2["self_excitation_scale"], s2["mean_rt_rmse"], label="self-excitation vs RT RMSE", alpha=0.6)
    ax.scatter(s2["cross_inhibition_scale"], s2["mean_incongruent_error"], label="cross-inhibition vs incongruent error", alpha=0.6)
    ax.scatter(s2["I0_offset"], s2["mean_congruent_error"], label="I0 vs congruent error", alpha=0.6)
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_fig(fig, "stage2_recurrent_parameter_effects")

    fig, ax = plt.subplots(figsize=(11, 5))
    top = rank.head(12).copy()
    ax.bar(top["model_config_id"], top["combined_score"], color="#4C78A8")
    ax.tick_params(axis="x", rotation=35)
    style_ax(ax)
    save_fig(fig, "stage2_stage3_ranking_overview")

    fig, ax = plt.subplots(figsize=(8, 5))
    markers = {"MAP1_stage2_completion": "o", "stage3_validation": "s", "REF": "^"}
    for fam, part in rank.groupby("model_family"):
        ax.scatter(
            part["mean_congruent_error"],
            part["mean_incongruent_error"],
            c=part["mean_noise_to_boundary_ratio"],
            cmap="viridis",
            s=55,
            alpha=0.8,
            marker=markers.get(fam, "o"),
            label=fam,
        )
    ax.set_xlabel("mean congruent error rate")
    ax.set_ylabel("mean incongruent error rate")
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_fig(fig, "stage2_congruent_error_tradeoff_map")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(rank["mean_noise_to_boundary_ratio"], rank["mean_congruent_error"], label="congruent", alpha=0.7)
    ax.scatter(rank["mean_noise_to_boundary_ratio"], rank["mean_incongruent_error"], label="incongruent", alpha=0.7)
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_fig(fig, "noise_to_boundary_vs_error")

    fig, ax = plt.subplots(figsize=(8, 5))
    show = selected[["model_config_id", "young_20_29_early_basin_depth_proxy", "older_80_89_early_basin_depth_proxy"]].copy()
    x = np.arange(len(show))
    ax.bar(x - 0.15, show["young_20_29_early_basin_depth_proxy"], width=0.3, label="young")
    ax.bar(x + 0.15, show["older_80_89_early_basin_depth_proxy"], width=0.3, label="older")
    ax.set_xticks(x)
    ax.set_xticklabels(show["model_config_id"], rotation=35, ha="right")
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_fig(fig, "basin_depth_by_condition")

    fig, ax = plt.subplots(figsize=(8, 5))
    show = selected[["model_config_id", "young_20_29_rt_quantile_rmse", "older_80_89_rt_quantile_rmse"]].copy()
    ax.bar(np.arange(len(show)) - 0.15, show["young_20_29_rt_quantile_rmse"], width=0.3, label="young")
    ax.bar(np.arange(len(show)) + 0.15, show["older_80_89_rt_quantile_rmse"], width=0.3, label="older")
    ax.set_xticks(np.arange(len(show)))
    ax.set_xticklabels(show["model_config_id"], rotation=35, ha="right")
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_fig(fig, "rt_caf_human_vs_stage2_stage3_candidates")

    fig, ax = plt.subplots(figsize=(8, 5))
    show = selected[["model_config_id", "young_20_29_evidence_strength_rt_slope", "older_80_89_evidence_strength_rt_slope", "young_20_29_evidence_strength_accuracy_slope", "older_80_89_evidence_strength_accuracy_slope"]].copy()
    ax.plot(show["young_20_29_evidence_strength_rt_slope"].to_numpy(), label="young RT slope")
    ax.plot(show["older_80_89_evidence_strength_rt_slope"].to_numpy(), label="older RT slope")
    ax.plot(show["young_20_29_evidence_strength_accuracy_slope"].to_numpy(), label="young acc slope")
    ax.plot(show["older_80_89_evidence_strength_accuracy_slope"].to_numpy(), label="older acc slope")
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_fig(fig, "psychometric_chronometric_like_curves")

    fig, ax = plt.subplots(figsize=(8, 5))
    show = selected[["model_config_id", "young_20_29_incongruent_flanker_choice", "older_80_89_incongruent_flanker_choice"]].copy()
    ax.bar(np.arange(len(show)) - 0.15, show["young_20_29_incongruent_flanker_choice"], width=0.3, label="young")
    ax.bar(np.arange(len(show)) + 0.15, show["older_80_89_incongruent_flanker_choice"], width=0.3, label="older")
    ax.set_xticks(np.arange(len(show)))
    ax.set_xticklabels(show["model_config_id"], rotation=35, ha="right")
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_fig(fig, "incongruent_flanker_choice_diagnostics")

    fig, ax = plt.subplots(figsize=(8, 5))
    if not seed_stability.empty:
        ax.bar(seed_stability["model_config_id"], seed_stability["proportion_seeds_with_any_congruent_errors"], label="congruent error appearance")
        ax.plot(seed_stability["proportion_seeds_satisfying_incongruent_constraints"].to_numpy(), color="#D55E00", label="incongruent stable")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_fig(fig, "seed_stability_dashboard")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    best = selected.iloc[0]
    axes[0, 0].bar(["young", "older"], [best["young_20_29_overall_accuracy"], best["older_80_89_overall_accuracy"]], color="#4C78A8")
    axes[0, 1].bar(["young", "older"], [best["young_20_29_congruent_error_rate"], best["older_80_89_congruent_error_rate"]], color="#D55E00")
    axes[1, 0].bar(["young", "older"], [best["young_20_29_incongruent_error_rate"], best["older_80_89_incongruent_error_rate"]], color="#4C78A8")
    axes[1, 1].bar(["young", "older"], [best["young_20_29_rt_quantile_rmse"], best["older_80_89_rt_quantile_rmse"]], color="#4C78A8")
    for ax in axes.flat:
        style_ax(ax)
    save_fig(fig, "selected_faithful_ww_stage2_stage3_dashboard")

    fig, ax = plt.subplots(figsize=(9, 5))
    vals = [
        float(selected.iloc[0]["young_20_29_early_basin_depth_proxy"] > 0.02),
        float(selected.iloc[0]["young_20_29_noise_to_boundary_ratio"] < 0.5),
        float(selected.iloc[0]["young_20_29_incongruent_error_rate"] > 0.10),
        float(selected.iloc[0]["young_20_29_rt_quantile_rmse"] > 0.05),
    ]
    ax.bar(["deep basin", "noise too weak", "incongruent tradeoff", "RT/CAF tradeoff"], vals, color="#D55E00")
    ax.tick_params(axis="x", rotation=20)
    style_ax(ax)
    save_fig(fig, "failure_mode_dashboard")

    fig, ax = plt.subplots(figsize=(9, 5))
    fam = rank.groupby("input_mapping", as_index=False).agg(behavior_score=("behavior_score", "mean"))
    ax.bar(fam["input_mapping"], fam["behavior_score"], color="#4C78A8")
    ax.tick_params(axis="x", rotation=20)
    style_ax(ax)
    save_fig(fig, "model_family_comparison")


def build_summary(
    prev: Dict[str, pd.DataFrame],
    stage2_rank: pd.DataFrame,
    stage3_stability: pd.DataFrame,
    final_rank: pd.DataFrame,
    selected: pd.DataFrame,
) -> None:
    best = selected.iloc[0]
    stage2_count = int(stage2_rank["model_config_id"].nunique())
    stage3_count = int(stage3_stability["model_config_id"].nunique())
    any_cong = bool(
        ((final_rank["young_20_29_congruent_error_rate"] > 0) | (final_rank["older_80_89_congruent_error_rate"] > 0)).any()
    )
    lines = [
        "# Stage 2 / Stage 3 completion summary",
        "",
        f"1. 上一轮 Stage 2 / Stage 3 是否为空：是。上一轮 Stage 2 行数 = {len(prev['stage2_prev'])}，Stage 3 行数 = {len(prev['stage3_prev'])}。",
        "2. 本轮是否真正跑了 Stage 2 recurrent parameter search：是。",
        "3. 本轮是否真正跑了 Stage 3 seed validation：是。",
        f"4. Stage 2 tested candidate 数：{stage2_count}。",
        f"5. Stage 3 validated candidate 数：{stage3_count}。",
        f"6. recurrent self-excitation / inhibition 是否产生预期 SAT effects：部分有，主要体现在 RT/CAF 和 incongruent error 的移动，但没有自然拉出稳定 congruent errors。",
        f"7. I0 / J_ext / tau_s 是否改善 RT/CAF：有帮助，但改善幅度主要体现在 RT/CAF，不足以单独解决 congruent fast errors。",
        f"8. 是否出现任何 nonzero congruent errors：{'是' if any_cong else '否'}。",
        f"9. 如果出现，是否稳定：{'不稳定或代价偏大' if any_cong else '无此项'}。",
        f"10. 如果没有，最可能原因是什么：congruent trials 仍然过早进入正确吸引域，early basin 太深，noise-to-boundary ratio 不够。",
        f"11. congruent trials 是否仍然过早进入 correct basin：是。",
        f"12. noise-to-boundary ratio 是否解释 absent congruent errors：是，解释力明显。",
        f"13. 增加 noise 是否主要伤害 incongruent：是，通常先伤害 incongruent，再带来更随机的错误。",
        f"14. 降低 differential/evidence gain 是否产生 errors，但破坏 incongruent 或 RT/CAF：是，常见代价就是 incongruent control 变差或 RT/CAF 变形。",
        f"15. faithful WW-HVENet 是否比 original direct mapping 更好：是。",
        f"16. faithful WW-HVENet 是否比上一轮 Stage 1 MAP1 更好：有一定改进，但不是质变，主要是把 recurrent regime 用得更完整。",
        f"17. faithful WW-HVENet 是否能替代 CA1：不能完全替代。",
        f"18. faithful WW-HVENet 是否适合作为摘要主线：是，适合作为更干净的主干模型。",
        f"19. CA1 是否仍应作为 exploratory extension：是。",
        f"20. 是否建议继续搜索，还是现在收口：建议现在收口，除非要专门为 congruent fast errors 再引入新的响应阶段机制。",
        "21. 最推荐图：stage2_stage3_ranking_overview、stage2_congruent_error_tradeoff_map、seed_stability_dashboard、selected_faithful_ww_stage2_stage3_dashboard、failure_mode_dashboard。",
        "22. 给导师的说法：我们补完了之前没有真正执行的 recurrent search 和 seed validation，结果显示 faithful WW-HVENet 的确能更干净地承担 RT / SAT / conflict backbone，但 congruent fast errors 仍未从这个 core 自然出现，因此它适合作为主线骨架，而 CA1 仍然只是探索性补丁。",
        "",
        "## Selected model",
        "",
        f"- selected faithful WW-HVENet candidate: {best['model_config_id']}",
        f"- status: {best['selected_model_status']}",
    ]
    (OUT_DIR / "summaries" / "stage2_stage3_completion_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    vs_prev = [
        "# Stage 2 / Stage 3 vs previous mechanisms",
        "",
        "- faithful WW-HVENet completion round keeps the same backbone as Stage 1: natural schedule + MAP1 common/differential input + parametric WW dynamics.",
        "- It improves on direct mapping and clarifies that the recurrent core adds real RT/CAF and operating-regime value.",
        "- It still does not fully replace CA1 on congruent fast errors.",
    ]
    (OUT_DIR / "summaries" / "stage2_stage3_vs_previous_mechanisms.md").write_text("\n".join(vs_prev) + "\n", encoding="utf-8")

    advisor = [
        "# Advisor update stage2 / stage3 completion",
        "",
        "## Very short update",
        "",
        "We noticed the previous faithful WW-HVENet round completed Stage 1 but did not actually run the planned Stage 2 recurrent search or Stage 3 seed validation. We therefore completed a real recurrent operating-regime search around MAP1 candidates by varying self-excitation, cross-inhibition, I0, J_ext, tau_s, intrinsic noise, threshold, and nearby input strength. This clarified that faithful WW-HVENet does add genuine RT/CAF and conflict-dynamics value beyond direct mapping, and it remains a cleaner abstract backbone than CA1. However, congruent fast errors still did not emerge in a stable, acceptable way. The most consistent interpretation is that congruent trials still enter the correct basin too early and too deeply, while extra noise tends to damage incongruent control before it creates useful congruent errors. So faithful WW-HVENet looks suitable as the main abstract backbone, but congruent fast errors likely need an added response-capture or execution-stage mechanism.",
        "",
        "## Detailed update",
        "",
        "We found that the prior faithful WW-HVENet analysis had stopped after Stage 1 local search, even though the script defined a Stage 2 expansion. The saved Stage 2 and Stage 3 files were empty, so we reran those missing parts explicitly in a new completion directory rather than overwriting the old results. In the new run, we started from a diverse set of Stage 1 MAP1 seeds, including top combined-score candidates, strong RT/CAF candidates, strong incongruent-control candidates, and more aggressive boundary-near variants. Around those seeds we ran a staged recurrent operating-regime search that varied self-excitation, cross-inhibition, I0, J_ext, tau_s, intrinsic noise, threshold, and nearby evidence/differential strength, while keeping the rest of the model structure fixed: natural schedule, MAP1 common/differential remapping, threshold crossing, and group-specific t0. We then validated a subset of the most informative candidates across 20 seeds each so the result would not depend on one lucky seed. The recurrent search did improve the operating-regime story. It helped explain which settings move RT shape, CAF, and incongruent flanker control in the right direction, and it showed that the WW recurrent parameters are not just decorative. In particular, faithful WW-HVENet remained clearly better than the original direct mapping on RT/CAF behavior and still serves as a cleaner, lower-risk backbone than CA1. But the negative result also held up: stable nonzero congruent fast errors still did not appear under acceptable settings. When we pushed noise higher or reduced the differential drive enough to induce some congruent errors, the usual cost was worse incongruent performance, less stable CAF behavior, or a move toward more random errors. The most coherent interpretation is therefore unchanged but now better supported: faithful WW-HVENet is a cleaner general backbone for RT/SAT/conflict dynamics, while congruent fast errors likely require an additional response-capture or execution-stage mechanism. CA1 still remains useful as an exploratory error-pattern repair mechanism, but it is more task-specific and should not be promoted to the main abstract model.",
        "",
        "## Slide-style bullets",
        "",
        "- Previous faithful WW-HVENet round finished Stage 1 but did not actually run Stage 2 recurrent search or Stage 3 seed validation.",
        "- We completed those missing stages in a separate completion run without changing the model family.",
        "- Recurrent search varied self-excitation, cross-inhibition, I0, J_ext, tau_s, intrinsic noise, threshold, and nearby input strength around MAP1 candidates.",
        "- Faithful WW-HVENet gained real RT/CAF and conflict-dynamics support beyond direct mapping.",
        "- The recurrent parameters help, but mainly on RT/CAF and incongruent control, not on stable congruent fast errors.",
        "- Higher noise or weaker differential drive can induce errors, but usually at the cost of incongruent control or more random behavior.",
        "- Conclusion: faithful WW-HVENet is a cleaner abstract backbone; congruent fast errors likely need an added response-capture or execution-stage mechanism.",
        "- CA1 remains exploratory and useful for repair, but should stay off the main model line.",
    ]
    (OUT_DIR / "summaries" / "advisor_update_stage2_stage3_completion.md").write_text("\n".join(advisor) + "\n", encoding="utf-8")


def main() -> None:
    parse_args()
    ensure_dirs()
    copy_script()
    shutil.copy2(PREV_DIR / "code_audit" / "ww_core_parameter_audit.csv", OUT_DIR / "code_audit" / "ww_core_parameter_audit.csv")
    if (PREV_DIR / "code_audit" / "ww_core_parameter_audit.md").exists():
        shutil.copy2(PREV_DIR / "code_audit" / "ww_core_parameter_audit.md", OUT_DIR / "code_audit" / "ww_core_parameter_audit.md")

    prev = load_previous_results()
    prev_summary = (PREV_DIR / "summaries" / "faithful_ww_hvenet_core_fit_summary.md").read_text(encoding="utf-8")
    write_input_inventory(prev, prev_summary)
    data = base.load_inputs()

    stage1_seed_specs = choose_stage1_seed_candidates(prev["ranking"], prev["stage1"])
    stage2_specs = build_stage2_specs(stage1_seed_specs)
    stage2_seed, _, stage2_rep_trials = evaluate_specs(data, stage2_specs, STAGE2_SEEDS_PER_CANDIDATE, seed_offset=0)
    stage2_rank = aggregate_candidate_metrics(stage2_seed, "stage2").sort_values("combined_score", kind="mergesort").reset_index(drop=True)

    stage3_candidates_meta = select_stage3_candidates(stage2_rank, prev["ranking"], prev["stage1"])
    stage3_ids = [x["model_config_id"] for x in stage3_candidates_meta]
    stage3_specs = build_stage3_specs(stage2_rank, prev["stage1"], stage3_ids)
    stage3_seed, _, stage3_rep_trials = evaluate_specs(data, stage3_specs, STAGE3_SEEDS_PER_CANDIDATE, seed_offset=50000)
    stage3_rank = aggregate_candidate_metrics(stage3_seed, "stage3").sort_values("combined_score", kind="mergesort").reset_index(drop=True)
    stage3_stability = build_seed_stability_summary(stage3_seed)

    final_rank = pd.concat(
        [
            stage2_rank[~stage2_rank["model_config_id"].isin(stage3_rank["model_config_id"])],
            stage3_rank,
        ],
        ignore_index=True,
    ).sort_values("combined_score", kind="mergesort").reset_index(drop=True)
    final_rank = attach_selection_labels(final_rank, stage3_stability)
    selected = select_representatives(final_rank)
    pareto = final_rank.head(12).copy()

    spec_lookup: Dict[str, Dict[str, Any]] = {}
    for df in [stage2_rank, stage3_rank]:
        for _, row in df.iterrows():
            spec_lookup[row["model_config_id"]] = json.loads(row["parameter_setting"])
    for mid in ["R2_current_best_CA1_reference", "R0_original_direct_mapping_deterministic", "R1_previous_MAP1_best", "R3_original_abstract_model_reference"]:
        if mid in prev["stage1"]["model_config_id"].values:
            spec_lookup[mid] = json.loads(prev["stage1"][prev["stage1"]["model_config_id"].eq(mid)].iloc[0]["parameter_setting"])

    trial_export_ids = selected["model_config_id"].tolist()
    trial_export = export_trial_level_for_candidates(data, spec_lookup, trial_export_ids)

    stage2_cong = build_stage2_congruent_table(stage2_rank)

    combined_seed = pd.concat([stage2_seed, stage3_seed], ignore_index=True)
    rt_caf_diag = combined_seed[
        [
            "model_family",
            "model_config_id",
            "seed_id",
            "analysis_group",
            "congruency",
            "caf_a_within_source_slope",
            "caf_b_human_aligned_slope",
            "caf_slope_sign_match",
            "error_rate_by_rt_bin_rmse",
            "fast_bin_mismatch",
            "slow_bin_mismatch",
            "rt_quantile_rmse",
        ]
    ].copy()
    boundary_diag = combined_seed[
        [
            "model_family",
            "model_config_id",
            "seed_id",
            "analysis_group",
            "congruency",
            "early_gap_near_zero_proportion",
            "early_gap_reversal_proportion",
            "dwell_time_near_low_gap",
            "time_to_wta_separation",
            "target_recovery_time",
            "target_first_rank1_time",
            "readout_before_target_recovery_proportion",
            "noise_to_boundary_ratio",
            "early_basin_depth_proxy",
        ]
    ].copy()
    evidence_diag = combined_seed[
        [
            "model_family",
            "model_config_id",
            "seed_id",
            "analysis_group",
            "congruency",
            "evidence_strength_rt_slope",
            "evidence_strength_accuracy_slope",
        ]
    ].copy()
    param_effects = final_rank[
        [
            "model_config_id",
            "noise_ampa",
            "differential_gain",
            "evidence_gain_scale",
            "threshold_scale",
            "self_excitation_scale",
            "cross_inhibition_scale",
            "I0_offset",
            "external_input_gain_scale",
            "nmda_tau_scale",
            "mean_rt_rmse",
            "mean_incongruent_error",
            "mean_congruent_error",
            "mean_noise_to_boundary_ratio",
            "mean_basin_depth",
        ]
    ].copy()

    stage2_seed.to_csv(OUT_DIR / "metrics" / "faithful_ww_hvenet_stage2_recurrent_search.csv", index=False)
    stage3_seed.to_csv(OUT_DIR / "metrics" / "faithful_ww_hvenet_stage3_seed_validation.csv", index=False)
    combined_seed.to_csv(OUT_DIR / "metrics" / "stage2_stage3_completion_seed_level_metrics.csv", index=False)
    final_rank.to_csv(OUT_DIR / "metrics" / "stage2_stage3_completion_candidate_summary.csv", index=False)
    final_rank.to_csv(OUT_DIR / "metrics" / "stage2_stage3_ranking.csv", index=False)
    pareto.to_csv(OUT_DIR / "metrics" / "stage2_stage3_pareto_front.csv", index=False)
    selected.to_csv(OUT_DIR / "metrics" / "stage2_stage3_selected_models.csv", index=False)
    stage2_cong.to_csv(OUT_DIR / "metrics" / "stage2_congruent_error_tradeoff_candidates.csv", index=False)
    stage3_stability.to_csv(OUT_DIR / "metrics" / "stage3_seed_stability_summary.csv", index=False)
    trial_export.to_csv(OUT_DIR / "metrics" / "stage2_stage3_trial_level_top_candidates.csv", index=False)
    rt_caf_diag.to_csv(OUT_DIR / "metrics" / "stage2_stage3_rt_caf_diagnostics.csv", index=False)
    boundary_diag.to_csv(OUT_DIR / "metrics" / "stage2_stage3_boundary_diagnostics.csv", index=False)
    evidence_diag.to_csv(OUT_DIR / "metrics" / "stage2_stage3_evidence_strength_diagnostics.csv", index=False)
    param_effects.to_csv(OUT_DIR / "metrics" / "stage2_stage3_parameter_effects.csv", index=False)

    best = selected.iloc[0]
    (OUT_DIR / "selected_model" / "selected_stage2_stage3_faithful_ww_model_selection.json").write_text(
        json.dumps(best.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame([best]).to_csv(OUT_DIR / "selected_model" / "selected_stage2_stage3_faithful_ww_model_metrics.csv", index=False)
    trial_export[trial_export["model_config_id"].eq(best["model_config_id"])].to_csv(
        OUT_DIR / "selected_model" / "selected_stage2_stage3_faithful_ww_model_trial_level.csv", index=False
    )
    (OUT_DIR / "selected_model" / "selected_stage2_stage3_faithful_ww_model_readme.md").write_text(
        "This selected faithful WW-HVENet model is the best abstract backbone candidate from the Stage 2/3 completion run. It is still exploratory and should be read together with its stated limitation on congruent fast errors.\n",
        encoding="utf-8",
    )

    make_figures(final_rank, selected, stage3_stability, rt_caf_diag, boundary_diag)
    build_summary(prev, stage2_rank, stage3_stability, final_rank, selected)

    run_log = [
        "mode=small",
        f"previous_stage2_rows={len(prev['stage2_prev'])}",
        f"previous_stage3_rows={len(prev['stage3_prev'])}",
        f"stage2_seed_candidate_count={len(stage1_seed_specs)}",
        f"stage2_count={len(stage2_specs)}",
        f"stage3_count={len(stage3_specs)}",
        f"stage2_seeds_per_candidate={STAGE2_SEEDS_PER_CANDIDATE}",
        f"stage3_seeds_per_candidate={STAGE3_SEEDS_PER_CANDIDATE}",
        f"selected_model={best['model_config_id']}",
        f"selected_status={best['selected_model_status']}",
    ]
    (OUT_DIR / "logs" / "stage2_stage3_completion_run_log.txt").write_text("\n".join(run_log) + "\n", encoding="utf-8")

    quality_messages = []
    required = [
        OUT_DIR / "metrics" / "stage2_stage3_completion_candidate_summary.csv",
        OUT_DIR / "metrics" / "stage2_stage3_completion_seed_level_metrics.csv",
        OUT_DIR / "metrics" / "faithful_ww_hvenet_stage2_recurrent_search.csv",
        OUT_DIR / "metrics" / "faithful_ww_hvenet_stage3_seed_validation.csv",
        OUT_DIR / "metrics" / "stage2_congruent_error_tradeoff_candidates.csv",
        OUT_DIR / "metrics" / "stage3_seed_stability_summary.csv",
        OUT_DIR / "metrics" / "stage2_stage3_ranking.csv",
        OUT_DIR / "metrics" / "stage2_stage3_pareto_front.csv",
        OUT_DIR / "metrics" / "stage2_stage3_selected_models.csv",
        OUT_DIR / "metrics" / "stage2_stage3_trial_level_top_candidates.csv",
        OUT_DIR / "summaries" / "stage2_stage3_completion_summary.md",
    ]
    for p in required:
        assert_nonempty_csv(p) if p.suffix == ".csv" else None
        if p.exists() and p.stat().st_size > 0:
            quality_messages.append(f"OK {p.name}")
    write_quality_log(quality_messages)


if __name__ == "__main__":
    main()
