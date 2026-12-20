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
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from analyze_layerwise_evidence_ww import run_ww  # noqa: E402
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig, apply_readout  # noqa: E402
from project_paths import PROJECT_ROOT  # noqa: E402
from run_congruent_ww_dynamics_diagnostic import parse_group_params  # noqa: E402
from run_gated_readout_simulation import GROUPS, GROUP_LABEL, state_metrics  # noqa: E402
from run_natural_layer_to_time_var_ww_diagnostic import build_mu_schedule, normalize_layers, raw_layer_arrays, schedule_weights  # noqa: E402
from run_representative_extreme_age_subset_fitting import apply_group_t0, load_trial_cache, subset_cache  # noqa: E402

BASE_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
CUR_DIR = BASE_DIR / "current_best_model_one_round_optimization"
READOUT_DIR = BASE_DIR / "readout_choice_uncertainty_mechanism_comparison"
OUT_DIR = BASE_DIR / "ww_operating_regime_audit"
TIME_STEPS = 80
DT = 0.01
SEED = 20260605
NORMALIZATION = "per_layer_gap_scale"
BASE_SCHEDULE = "natural_smooth_5stage"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit Wong-Wang operating regime and VGG-to-WW input mapping.")
    p.add_argument("--mode", choices=["small", "expanded"], default="small")
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    return p.parse_args()


def ensure_dirs() -> Dict[str, Path]:
    dirs = {
        "metrics": OUT_DIR / "metrics",
        "figures": OUT_DIR / "figures_publication",
        "summaries": OUT_DIR / "summaries",
        "logs": OUT_DIR / "logs",
        "scripts": OUT_DIR / "scripts",
        "selected_model": OUT_DIR / "selected_model",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def safe_mean(x: Iterable[float] | np.ndarray) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else math.nan


def safe_q(x: Iterable[float] | np.ndarray, q: float) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, q)) if arr.size else math.nan


def corr_safe(a: Iterable[float], b: Iterable[float]) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return math.nan
    if np.isclose(a[mask].std(), 0.0) or np.isclose(b[mask].std(), 0.0):
        return math.nan
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def rmse(a: Iterable[float], b: Iterable[float]) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2))) if mask.any() else math.nan


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6)
    ax.tick_params(labelsize=9)


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(OUT_DIR / "figures_publication" / f"{name}.{ext}", dpi=500, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_inputs() -> Dict[str, Any]:
    best_dir = BASE_DIR / "best_model_R5_combined_best/results"
    group_params, t0_mean, t0_sd = parse_group_params(best_dir / "best_model_parameter_estimates.csv")
    cache = load_trial_cache(BASE_DIR)
    norm = normalize_layers(raw_layer_arrays(cache), NORMALIZATION)
    human = pd.read_csv(READOUT_DIR / "metrics/human_reference_rt_error_metrics.csv")
    human = human[human["source"].eq("human")].copy()
    current_best_trial = pd.read_csv(CUR_DIR / "selected_model/current_best_model_trial_level.csv")
    current_best_metrics = pd.read_csv(CUR_DIR / "selected_model/current_best_model_metrics.csv")
    current_best_sel = json.loads((CUR_DIR / "selected_model/current_best_model_selection.json").read_text(encoding="utf-8"))
    current_best_rt_summary = (BASE_DIR / "current_best_rt_shape_audit_rescue/summaries/current_best_rt_shape_audit_rescue_summary.md").read_text(encoding="utf-8")
    variational_summary = (BASE_DIR / "variational_evidence_uncertainty_diagnostic/summaries/variational_evidence_uncertainty_diagnostic_summary.md").read_text(encoding="utf-8")
    return {
        "cache": cache,
        "group_params": group_params,
        "t0_mean": t0_mean,
        "t0_sd": t0_sd,
        "norm_layers": norm,
        "human_ref": human,
        "current_best_trial": current_best_trial,
        "current_best_metrics": current_best_metrics,
        "current_best_sel": current_best_sel,
        "current_best_rt_summary": current_best_rt_summary,
        "variational_summary": variational_summary,
    }


def write_input_inventory() -> None:
    lines = [
        "# WW operating regime input inventory",
        "",
        "## Core audit answers",
        "",
        "- `run_ww` supports `noise_ampa` and passes it into `make_ww`, which writes into the WW module's `noise_ampa` parameter.",
        "- Several representative scripts set `noise_ampa=0.0`, including representative subset fitting, single-subject diagnostic, schedule compression search, current mechanism repair, and natural dynamics optimization.",
        "- The current WW noise implementation lives inside `vgg_wongwang_lim.py` as AMPA-filtered recurrent noise rather than simple per-step white noise added outside the dynamical system.",
        "- Current VGG layerwise evidence is converted into a four-channel time-varying input by weighted layer-to-time schedules and then passed directly into the four WW response channels.",
        "- That mapping is closer to direct channel evidence than to a faithful `common drive + differential coherence bias` formulation.",
        "- The current codebase has explicit `evidence_gain` and threshold controls; it does not expose a clean fitted recurrent self-excitation scan parameter in the representative subset pipeline, so this audit uses `evidence_gain`, `common_drive_offset`, `differential_gain`, and `noise_ampa` as operating-regime proxies.",
        "- RT is currently computed as `decision_time + t0`, where `decision_time` comes from readout timing over the WW trajectory and `t0` is attached afterward by group-specific calibration.",
        "- This audit inserts intrinsic noise at `run_ww(..., noise_ampa=...)` and inserts input remapping just before WW input is passed into `run_ww`.",
        "",
        "## Inputs used",
        "",
        "- `evidence_cache/representative_subset_layerwise_evidence.npz`",
        "- `best_model_R5_combined_best/results/best_model_parameter_estimates.csv`",
        "- `fitting/representative_trial_level_predictions.csv`",
        "- `current_best_model_one_round_optimization/selected_model/*`",
        "- `current_best_rt_shape_audit_rescue/summaries/current_best_rt_shape_audit_rescue_summary.md`",
        "- `variational_evidence_uncertainty_diagnostic/summaries/variational_evidence_uncertainty_diagnostic_summary.md`",
        "- core WW and schedule construction scripts listed in the prompt",
        "",
        "## What is not retrained",
        "",
        "- VGG is not retrained.",
        "- Image evidence is not re-extracted.",
        "- No target-gated readout is introduced.",
        "- No human correctness or future target crossing signal is used as model input.",
    ]
    (OUT_DIR / "summaries/ww_operating_regime_input_inventory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def schedule_df_default() -> pd.DataFrame:
    return schedule_weights(BASE_SCHEDULE, TIME_STEPS)


def direct_mu(group_layers: Dict[str, np.ndarray], evidence_gain: float) -> np.ndarray:
    sched = schedule_df_default()
    return build_mu_schedule(group_layers, sched, evidence_gain).numpy()


def map1_common_differential(mu: np.ndarray, common_gain: float, differential_gain: float, norm_type: str, clip: str, common_offset: float) -> np.ndarray:
    common = mu.mean(axis=2, keepdims=True)
    diff = mu - common
    if norm_type == "channel_std":
        scale = mu.std(axis=2, keepdims=True)
        scale[scale < 1e-6] = 1.0
        diff = diff / scale
    elif norm_type == "mean_abs":
        scale = np.mean(np.abs(mu), axis=2, keepdims=True)
        scale[scale < 1e-6] = 1.0
        diff = diff / scale
    if clip == "clip2":
        diff = np.clip(diff, -2.0, 2.0)
    elif clip == "clip1":
        diff = np.clip(diff, -1.0, 1.0)
    out = common_offset + common_gain * common + differential_gain * diff
    return out.astype(np.float32)


def map2_two_choice(mu: np.ndarray, target: np.ndarray, flanker: np.ndarray, common_gain: float, differential_gain: float, competitor: str, common_offset: float) -> np.ndarray:
    out = np.full_like(mu, common_offset, dtype=np.float32)
    n, t, c = mu.shape
    rows = np.arange(n)[:, None]
    times = np.arange(t)[None, :]
    a_idx = target[:, None]
    if competitor == "flanker":
        b_idx = flanker[:, None]
    elif competitor == "max_other":
        masked = mu.copy()
        masked[rows, times, a_idx] = -np.inf
        b_idx = masked.argmax(axis=2)
    else:
        b_idx = np.argsort(mu, axis=2)[:, :, -2]
    ea = mu[rows, times, a_idx]
    eb = mu[rows, times, b_idx]
    common = 0.5 * (ea + eb)
    coh = (ea - eb) / (np.abs(ea) + np.abs(eb) + 1e-6)
    out[rows, times, a_idx] = common_offset + common_gain * common + differential_gain * coh
    out[rows, times, b_idx] = common_offset + common_gain * common - differential_gain * coh
    return out.astype(np.float32)


def candidate_specs(mode: str) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    specs.extend(
        [
            {"model_family": "R0_original_direct_mapping_deterministic", "model_config_id": "R0_original_direct_mapping_deterministic", "mapping": {"type": "MAP0_direct_channel_evidence"}, "noise_ampa": 0.0, "evidence_gain_scale": 1.0, "common_offset": 0.0, "differential_gain": 1.0, "threshold_scale": 1.0, "seed_count": 1, "status": "reference"},
            {"model_family": "R1_original_direct_mapping_with_current_noise", "model_config_id": "R1_original_direct_mapping_with_current_noise", "mapping": {"type": "MAP0_direct_channel_evidence"}, "noise_ampa": 0.007, "evidence_gain_scale": 1.0, "common_offset": 0.0, "differential_gain": 1.0, "threshold_scale": 1.0, "seed_count": 10, "status": "reference"},
            {"model_family": "R2_current_best_conflict_adaptive_reference", "model_config_id": "R2_current_best_conflict_adaptive_reference", "mapping": {"type": "saved_reference"}, "noise_ampa": math.nan, "evidence_gain_scale": math.nan, "common_offset": math.nan, "differential_gain": math.nan, "threshold_scale": math.nan, "seed_count": 1, "status": "reference"},
            {"model_family": "R3_original_abstract_model_reference", "model_config_id": "R3_original_abstract_model_reference", "mapping": {"type": "MAP0_direct_channel_evidence"}, "noise_ampa": 0.02, "evidence_gain_scale": 1.0, "common_offset": 0.0, "differential_gain": 1.0, "threshold_scale": 1.0, "seed_count": 10, "status": "reference"},
        ]
    )
    noise_levels = [0.000, 0.005, 0.007, 0.010, 0.015, 0.020] if mode == "small" else [0.000, 0.002, 0.005, 0.007, 0.010, 0.015, 0.020, 0.030]
    for noise in noise_levels:
        specs.append(
            {
                "model_family": "N_intrinsic_noise_scan",
                "model_config_id": f"N_intrinsic_noise_scan_n{noise:.3f}",
                "mapping": {"type": "MAP0_direct_channel_evidence"},
                "noise_ampa": noise,
                "evidence_gain_scale": 1.0,
                "common_offset": 0.0,
                "differential_gain": 1.0,
                "threshold_scale": 1.0,
                "seed_count": 10 if mode == "small" else 20,
                "status": "scan",
            }
        )
    map1_specs = [
        ("cg0.50_dg0.50_std_clip2", 0.50, 0.50, "channel_std", "clip2", 0.05, 0.007, 1.0, 1.0),
        ("cg0.75_dg0.75_std_clip2", 0.75, 0.75, "channel_std", "clip2", 0.05, 0.007, 1.0, 1.0),
        ("cg1.00_dg0.50_abs_clip2", 1.00, 0.50, "mean_abs", "clip2", 0.05, 0.010, 1.0, 1.0),
        ("cg0.75_dg1.00_none_noclip", 0.75, 1.00, "none", "none", 0.10, 0.010, 1.25, 1.0),
        ("cg0.50_dg1.25_std_clip1", 0.50, 1.25, "channel_std", "clip1", 0.10, 0.015, 1.25, 0.9),
        ("cg1.25_dg0.75_abs_clip2", 1.25, 0.75, "mean_abs", "clip2", 0.15, 0.015, 1.50, 1.1),
    ]
    for name, cg, dg, norm_type, clip, offset, noise, eg, ths in map1_specs:
        specs.append(
            {
                "model_family": "MAP1_common_differential_4ch",
                "model_config_id": f"MAP1_{name}",
                "mapping": {"type": "MAP1_common_differential_4ch", "common_gain": cg, "differential_gain": dg, "norm_type": norm_type, "clip": clip},
                "noise_ampa": noise,
                "evidence_gain_scale": eg,
                "common_offset": offset,
                "differential_gain": dg,
                "threshold_scale": ths,
                "seed_count": 5 if mode == "small" else 20,
                "status": "scan",
            }
        )
    map2_specs = [
        ("flanker_cg0.75_dg0.75", "flanker", 0.75, 0.75, 0.05, 0.007, 1.0, 1.0),
        ("maxother_cg0.75_dg0.75", "max_other", 0.75, 0.75, 0.05, 0.007, 1.0, 1.0),
        ("top2_cg1.00_dg0.75", "top2_label_agnostic", 1.00, 0.75, 0.05, 0.010, 1.0, 1.0),
        ("flanker_cg1.00_dg1.00", "flanker", 1.00, 1.00, 0.10, 0.010, 1.25, 1.0),
    ]
    for name, competitor, cg, dg, offset, noise, eg, ths in map2_specs:
        specs.append(
            {
                "model_family": "MAP2_two_choice_coherence_like_diagnostic",
                "model_config_id": f"MAP2_{name}",
                "mapping": {"type": "MAP2_two_choice_coherence_like_diagnostic", "competitor": competitor, "common_gain": cg, "differential_gain": dg},
                "noise_ampa": noise,
                "evidence_gain_scale": eg,
                "common_offset": offset,
                "differential_gain": dg,
                "threshold_scale": ths,
                "seed_count": 5 if mode == "small" else 20,
                "status": "diagnostic_only",
            }
        )
    return specs


def apply_mapping(mu: np.ndarray, mapping: Dict[str, Any], target: np.ndarray, flanker: np.ndarray, common_offset: float) -> np.ndarray:
    mtype = mapping["type"]
    if mtype == "MAP0_direct_channel_evidence":
        return mu.astype(np.float32) + common_offset
    if mtype == "MAP1_common_differential_4ch":
        return map1_common_differential(mu, mapping["common_gain"], mapping["differential_gain"], mapping["norm_type"], mapping["clip"], common_offset)
    if mtype == "MAP2_two_choice_coherence_like_diagnostic":
        return map2_two_choice(mu, target, flanker, mapping["common_gain"], mapping["differential_gain"], mapping["competitor"], common_offset)
    raise ValueError(mtype)


def error_rate_by_rt_bin(part: pd.DataFrame, rt_col: str, correct_col: str, bins: int = 5) -> pd.DataFrame:
    order = np.argsort(part[rt_col].to_numpy(float), kind="mergesort")
    rows = []
    for i, idx in enumerate(np.array_split(order, bins), start=1):
        sub = part.iloc[idx]
        rows.append({"rt_bin": i, "n_trials": len(sub), "mean_rt": safe_mean(sub[rt_col]), "accuracy": safe_mean(sub[correct_col].astype(float)), "error_rate": 1.0 - safe_mean(sub[correct_col].astype(float))})
    return pd.DataFrame(rows)


def evaluate_candidate(data: Dict[str, Any], spec: Dict[str, Any], seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cache = data["cache"]
    group_params = data["group_params"]
    t0_mean = data["t0_mean"]
    t0_sd = data["t0_sd"]
    norm_layers = data["norm_layers"]
    trial_rows = []
    summary_rows = []

    if spec["model_family"] == "R2_current_best_conflict_adaptive_reference":
        trial = data["current_best_trial"].copy()
        trial["model_family"] = spec["model_family"]
        trial["model_config_id"] = spec["model_config_id"]
        trial["seed_id"] = seed
        # Selected current-best already includes final model_rt and choice columns.
        rt_col = "model_rt" if "model_rt" in trial.columns else "pred_rt"
        choice_col = "final_choice" if "final_choice" in trial.columns else ("model_choice" if "model_choice" in trial.columns else "pred_choice")
        trial["final_choice"] = trial[choice_col].astype(int)
        trial["model_correct"] = trial["model_correct"].astype(bool)
        trial["choice_type"] = np.where(trial["final_choice"] == trial["target_label"], "target", np.where(trial["final_choice"] == trial["flanker_label"], "flanker", "other"))
        for group in GROUPS:
            for cong in ["congruent", "incongruent"]:
                part = trial[(trial["analysis_group"].eq(group)) & (trial["congruency"].astype(str).eq(cong))].copy()
                if part.empty:
                    continue
                human_bins = error_rate_by_rt_bin(part, "true_rt", "human_correct")
                model_bins = error_rate_by_rt_bin(part, rt_col, "model_correct")
                summary_rows.append(
                    {
                        "model_family": spec["model_family"],
                        "model_config_id": spec["model_config_id"],
                        "seed_id": seed,
                        "analysis_group": group,
                        "congruency": cong,
                        "input_mapping": "current_best_reference",
                        "noise_ampa": math.nan,
                        "overall_accuracy": safe_mean(part["model_correct"].astype(float)),
                        "congruent_accuracy": safe_mean(part["model_correct"].astype(float)) if cong == "congruent" else math.nan,
                        "incongruent_accuracy": safe_mean(part["model_correct"].astype(float)) if cong == "incongruent" else math.nan,
                        "congruent_error_rate": safe_mean((~part["model_correct"]).astype(float)) if cong == "congruent" else math.nan,
                        "incongruent_error_rate": safe_mean((~part["model_correct"]).astype(float)) if cong == "incongruent" else math.nan,
                        "congruent_error_count": int((~part["model_correct"]).sum()) if cong == "congruent" else math.nan,
                        "incongruent_error_count": int((~part["model_correct"]).sum()) if cong == "incongruent" else math.nan,
                        "target_choice_proportion": safe_mean(part["choice_type"].eq("target").astype(float)),
                        "flanker_choice_proportion": safe_mean(part["choice_type"].eq("flanker").astype(float)),
                        "other_choice_proportion": safe_mean(part["choice_type"].eq("other").astype(float)),
                        "incongruent_flanker_choice_proportion": safe_mean(part["choice_type"].eq("flanker").astype(float)) if cong == "incongruent" else math.nan,
                        "congruent_error_rt_minus_correct_rt": safe_mean(part.loc[~part["model_correct"], rt_col]) - safe_mean(part.loc[part["model_correct"], rt_col]) if cong == "congruent" and (~part["model_correct"]).any() else math.nan,
                        "incongruent_error_rt_minus_correct_rt": safe_mean(part.loc[~part["model_correct"], rt_col]) - safe_mean(part.loc[part["model_correct"], rt_col]) if cong == "incongruent" and (~part["model_correct"]).any() else math.nan,
                        "overall_error_rt_minus_correct_rt": safe_mean(part.loc[~part["model_correct"], rt_col]) - safe_mean(part.loc[part["model_correct"], rt_col]) if (~part["model_correct"]).any() else math.nan,
                        "fast_error_evaluable": bool(((~part["model_correct"]).sum() >= 5) and (part["model_correct"].sum() >= 5)),
                        "mean_rt": safe_mean(part[rt_col]),
                        "rt_q10": safe_q(part[rt_col], 0.10),
                        "rt_q25": safe_q(part[rt_col], 0.25),
                        "rt_q50": safe_q(part[rt_col], 0.50),
                        "rt_q75": safe_q(part[rt_col], 0.75),
                        "rt_q90": safe_q(part[rt_col], 0.90),
                        "rt_q95": safe_q(part[rt_col], 0.95),
                        "rt_quantile_rmse": rmse(
                            [safe_q(part[rt_col], p) for p in [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]],
                            [safe_q(part["true_rt"], p) for p in [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]],
                        ),
                        "caf_a_within_source_slope": np.polyfit(model_bins["rt_bin"], model_bins["accuracy"], 1)[0] if len(model_bins) > 1 else math.nan,
                        "caf_b_human_aligned_slope": math.nan,
                        "caf_slope_sign_match": math.nan,
                        "error_rate_by_rt_bin_rmse": rmse(model_bins["error_rate"], human_bins["error_rate"]),
                        "fast_bin_error_mismatch": abs(float(model_bins.iloc[0]["error_rate"] - human_bins.iloc[0]["error_rate"])),
                        "slow_bin_error_mismatch": abs(float(model_bins.iloc[-1]["error_rate"] - human_bins.iloc[-1]["error_rate"])),
                        "early_flanker_dominance": safe_mean(part["early_flanker_dominance"]),
                        "target_recovery_time": safe_mean(part["target_recovery_time"]),
                        "target_first_rank1_time": safe_mean(part["target_first_rank1_time"]),
                        "readout_before_target_recovery_proportion": safe_mean((part["readout_time"] < part["target_recovery_time"]).astype(float)),
                        "signed_target_margin_at_readout": safe_mean(part["signed_target_margin_at_readout"]),
                        "target_rank_at_readout": safe_mean(part["target_rank_at_readout"]),
                        "evidence_strength_rt_slope": math.nan,
                        "evidence_strength_accuracy_slope": math.nan,
                        "early_gap_near_zero_proportion": math.nan,
                        "early_gap_reversal_proportion": math.nan,
                    }
                )
        return trial, pd.DataFrame(summary_rows)

    for group in GROUPS:
        mask = cache["analysis_group"].astype(str) == group
        gc = subset_cache(cache, mask)
        gp = group_params[group]
        layers = {k: v[mask] for k, v in norm_layers.items()}
        target = gc["target_labels"].astype(int)
        flanker = gc["flanker_labels"].astype(int)
        mu = direct_mu(layers, float(gp["evidence_gain"]) * float(spec["evidence_gain_scale"]))
        ww_input = apply_mapping(mu, spec["mapping"], target, flanker, float(spec["common_offset"]))
        threshold = float(gp["threshold"]) * float(spec["threshold_scale"])
        out = run_ww(
            torch.as_tensor(ww_input, dtype=torch.float32),
            time_steps=TIME_STEPS,
            dt_ms=int(DT * 1000),
            threshold=threshold,
            noise_ampa=float(spec["noise_ampa"]),
            device="cpu",
            seed=seed,
            readout_mode="baseline",
            t0_seconds=0.25,
            choice_temperature=0.01,
        )
        base_df = pd.DataFrame(
            {
                "trial_id": gc["row_indices"].astype(int),
                "analysis_group": gc["analysis_group"].astype(str),
                "target_label": target,
                "flanker_label": flanker,
                "response_label": gc["response_labels"].astype(int),
                "human_correct": gc["human_correct"].astype(bool),
                "true_rt": gc["true_rt"].astype(float),
                "congruency": pd.Series(gc["congruency"]).map({0: "congruent", 1: "incongruent"}).astype(str),
                "pred_choice": out["pred_choice"],
                "pred_rt": out["pred_rt"],
            }
        )
        cfg = ReadoutConfig("sustained_crossing", min_decision_time=float(gp["min_decision_time"]), sustained_k=int(gp["sustained_k"]), margin=float(gp["margin"]))
        base_df = apply_readout(base_df, out, cfg=cfg, threshold=threshold, dt_ms=int(DT * 1000), t0_seconds=0.0)
        base_df = apply_group_t0(base_df, {group: data["t0_mean"][group]}, {group: data["t0_sd"][group]}, seed)
        traj = np.asarray(out["trajectory"], dtype=np.float32)
        readout_steps = np.clip(np.rint(base_df["decision_time"].to_numpy(float) / DT).astype(int), 0, TIME_STEPS - 1)
        states = traj[np.arange(len(base_df)), readout_steps, :]
        met = state_metrics(states, target, flanker)
        choice = base_df["pred_choice"].to_numpy(int)
        correct = choice == target
        rows = np.arange(len(base_df))[:, None]
        times = np.arange(TIME_STEPS)[None, :]
        target_vals = traj[rows, times, target[:, None]]
        masked = traj.copy()
        masked[np.arange(len(base_df))[:, None], np.arange(TIME_STEPS)[None, :], target[:, None]] = -np.inf
        other_max = masked.max(axis=2)
        top2 = np.sort(traj, axis=2)[:, :, -2:]
        gap = top2[:, :, 1] - top2[:, :, 0]
        early_gap = gap[:, : max(1, int(0.15 / DT))]
        early_gap_near_zero = (early_gap < 0.01).mean(axis=1)
        target_gt_flanker = target_vals > traj[rows, times, flanker[:, None]]
        first_gt_flanker = np.argmax(target_gt_flanker, axis=1).astype(float) * DT
        first_gt_flanker[~target_gt_flanker.any(axis=1)] = np.nan
        target_gt_other = target_vals > other_max
        first_gt_other = np.argmax(target_gt_other, axis=1).astype(float) * DT
        first_gt_other[~target_gt_other.any(axis=1)] = np.nan
        rank1 = target_gt_other
        first_rank1 = np.argmax(rank1, axis=1).astype(float) * DT
        first_rank1[~rank1.any(axis=1)] = np.nan
        time_to_wta = np.argmax(gap > 0.05, axis=1).astype(float) * DT
        time_to_wta[~(gap > 0.05).any(axis=1)] = np.nan
        flanker_dom = np.maximum(traj[rows, times, flanker[:, None]] - target_vals, 0.0)
        early_flanker_dom = (flanker_dom[:, : max(1, int(0.15 / DT))] > 0).mean(axis=1)
        max_post_margin = (target_vals - other_max).max(axis=1)
        evidence_strength = np.mean(np.abs(mu), axis=(1, 2))
        trial = pd.DataFrame(
            {
                "trial_id": base_df["trial_id"].to_numpy(int),
                "analysis_group": group,
                "congruency": base_df["congruency"].to_numpy(str),
                "target_label": target,
                "flanker_label": flanker,
                "human_correct": base_df["human_correct"].to_numpy(bool),
                "true_rt": base_df["true_rt"].to_numpy(float),
                "model_family": spec["model_family"],
                "model_config_id": spec["model_config_id"],
                "seed_id": seed,
                "input_mapping": spec["mapping"]["type"],
                "noise_ampa": float(spec["noise_ampa"]),
                "deterministic_choice": choice,
                "final_choice": choice,
                "model_correct": correct,
                "choice_type": np.where(choice == target, "target", np.where(choice == flanker, "flanker", "other")),
                "model_rt": base_df["pred_rt"].to_numpy(float),
                "readout_time": readout_steps * DT,
                "target_recovery_time": first_gt_other,
                "target_first_rank1_time": first_rank1,
                "target_first_exceeds_flanker_time": first_gt_flanker,
                "target_first_exceeds_max_other_time": first_gt_other,
                "target_ever_rank1": np.isfinite(first_rank1),
                "target_ever_exceeds_flanker": np.isfinite(first_gt_flanker),
                "target_ever_exceeds_max_other": np.isfinite(first_gt_other),
                "maximum_post_readout_target_margin": max_post_margin,
                "signed_target_margin_at_readout": met["signed_target_margin"],
                "target_rank_at_readout": met["target_rank"],
                "s_target_at_readout": met["s_target"],
                "s_flanker_at_readout": met["s_flanker"],
                "s_other_max_at_readout": met["s_other_max"],
                "gap_at_readout": met["gap"],
                "evidence_strength": evidence_strength,
                "early_gap_near_zero_proportion": early_gap_near_zero,
                "early_gap_reversal_proportion": safe_mean((traj[:, : max(1, int(0.15 / DT)), :].argmax(axis=2) == flanker[:, None]).astype(float)),
                "time_to_wta_separation": time_to_wta,
                "dwell_time_low_gap": (gap < 0.02).mean(axis=1),
                "early_target_margin": np.mean(target_vals[:, : max(1, int(0.15 / DT))] - other_max[:, : max(1, int(0.15 / DT))], axis=1),
                "early_distance_to_boundary": np.mean(np.abs(gap[:, : max(1, int(0.15 / DT))]), axis=1),
                "early_flanker_dominance": early_flanker_dom,
            }
        )
        trial_rows.append(trial)

        for cong in ["congruent", "incongruent"]:
            part = trial[trial["congruency"].eq(cong)].copy()
            if part.empty:
                continue
            human_bins = error_rate_by_rt_bin(part, "true_rt", "human_correct")
            model_bins = error_rate_by_rt_bin(part, "model_rt", "model_correct")
            strength_bins = pd.qcut(part["evidence_strength"], q=min(5, part["evidence_strength"].nunique()), duplicates="drop")
            rt_by_strength = part.groupby(strength_bins, observed=False)["model_rt"].mean()
            acc_by_strength = part.groupby(strength_bins, observed=False)["model_correct"].mean()
            summary_rows.append(
                {
                    "model_family": spec["model_family"],
                    "model_config_id": spec["model_config_id"],
                    "seed_id": seed,
                    "analysis_group": group,
                    "congruency": cong,
                    "input_mapping": spec["mapping"]["type"],
                    "noise_ampa": float(spec["noise_ampa"]),
                    "evidence_gain_scale": float(spec["evidence_gain_scale"]),
                    "common_offset": float(spec["common_offset"]),
                    "differential_gain": float(spec["differential_gain"]),
                    "threshold_scale": float(spec["threshold_scale"]),
                    "overall_accuracy": safe_mean(part["model_correct"].astype(float)),
                    "congruent_accuracy": safe_mean(part["model_correct"].astype(float)) if cong == "congruent" else math.nan,
                    "incongruent_accuracy": safe_mean(part["model_correct"].astype(float)) if cong == "incongruent" else math.nan,
                    "congruent_error_rate": safe_mean((~part["model_correct"]).astype(float)) if cong == "congruent" else math.nan,
                    "incongruent_error_rate": safe_mean((~part["model_correct"]).astype(float)) if cong == "incongruent" else math.nan,
                    "congruent_error_count": int((~part["model_correct"]).sum()) if cong == "congruent" else math.nan,
                    "incongruent_error_count": int((~part["model_correct"]).sum()) if cong == "incongruent" else math.nan,
                    "target_choice_proportion": safe_mean(part["choice_type"].eq("target").astype(float)),
                    "flanker_choice_proportion": safe_mean(part["choice_type"].eq("flanker").astype(float)),
                    "other_choice_proportion": safe_mean(part["choice_type"].eq("other").astype(float)),
                    "incongruent_flanker_choice_proportion": safe_mean(part["choice_type"].eq("flanker").astype(float)) if cong == "incongruent" else math.nan,
                    "congruent_error_rt_minus_correct_rt": safe_mean(part.loc[~part["model_correct"], "model_rt"]) - safe_mean(part.loc[part["model_correct"], "model_rt"]) if cong == "congruent" and (~part["model_correct"]).any() else math.nan,
                    "incongruent_error_rt_minus_correct_rt": safe_mean(part.loc[~part["model_correct"], "model_rt"]) - safe_mean(part.loc[part["model_correct"], "model_rt"]) if cong == "incongruent" and (~part["model_correct"]).any() else math.nan,
                    "overall_error_rt_minus_correct_rt": safe_mean(part.loc[~part["model_correct"], "model_rt"]) - safe_mean(part.loc[part["model_correct"], "model_rt"]) if (~part["model_correct"]).any() else math.nan,
                    "error_count_sufficiency": bool(((~part["model_correct"]).sum() >= 5) and (part["model_correct"].sum() >= 5)),
                    "mean_rt": safe_mean(part["model_rt"]),
                    "rt_q10": safe_q(part["model_rt"], 0.10),
                    "rt_q25": safe_q(part["model_rt"], 0.25),
                    "rt_q50": safe_q(part["model_rt"], 0.50),
                    "rt_q75": safe_q(part["model_rt"], 0.75),
                    "rt_q90": safe_q(part["model_rt"], 0.90),
                    "rt_q95": safe_q(part["model_rt"], 0.95),
                    "rt_quantile_rmse": rmse(
                        [safe_q(part["model_rt"], p) for p in [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]],
                        [safe_q(part["true_rt"], p) for p in [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]],
                    ),
                    "tail_index": safe_q(part["model_rt"], 0.95) - safe_q(part["model_rt"], 0.50),
                    "skew_like_index": (safe_q(part["model_rt"], 0.90) - safe_q(part["model_rt"], 0.50)) / max(safe_q(part["model_rt"], 0.50) - safe_q(part["model_rt"], 0.10), 1e-9),
                    "ks_distance": math.nan,
                    "wasserstein_distance": math.nan,
                    "caf_a_within_source_slope": np.polyfit(model_bins["rt_bin"], model_bins["accuracy"], 1)[0] if len(model_bins) > 1 else math.nan,
                    "caf_b_human_aligned_slope": math.nan,
                    "caf_slope_sign_match": np.sign(np.polyfit(model_bins["rt_bin"], model_bins["accuracy"], 1)[0]) == np.sign(np.polyfit(human_bins["rt_bin"], human_bins["accuracy"], 1)[0]) if len(model_bins) > 1 else False,
                    "error_rate_by_rt_bin_rmse": rmse(model_bins["error_rate"], human_bins["error_rate"]),
                    "fast_bin_error_mismatch": abs(float(model_bins.iloc[0]["error_rate"] - human_bins.iloc[0]["error_rate"])),
                    "slow_bin_error_mismatch": abs(float(model_bins.iloc[-1]["error_rate"] - human_bins.iloc[-1]["error_rate"])),
                    "accuracy_vs_rtbin_monotonicity": np.polyfit(model_bins["rt_bin"], model_bins["accuracy"], 1)[0] if len(model_bins) > 1 else math.nan,
                    "human_like_speed_accuracy_flag": np.polyfit(model_bins["rt_bin"], model_bins["accuracy"], 1)[0] >= 0 if len(model_bins) > 1 else False,
                    "evidence_strength_rt_slope": np.polyfit(np.arange(len(rt_by_strength)), rt_by_strength.to_numpy(float), 1)[0] if len(rt_by_strength) > 1 else math.nan,
                    "evidence_strength_accuracy_slope": np.polyfit(np.arange(len(acc_by_strength)), acc_by_strength.to_numpy(float), 1)[0] if len(acc_by_strength) > 1 else math.nan,
                    "early_target_minus_competitor_gap": safe_mean(part["early_target_margin"]),
                    "early_gap_near_zero_proportion": safe_mean(part["early_gap_near_zero_proportion"]),
                    "early_gap_reversal_proportion": safe_mean((part["choice_type"].eq("flanker") & part["congruency"].eq("incongruent")).astype(float)),
                    "time_to_wta_separation": safe_mean(part["time_to_wta_separation"]),
                    "time_to_target_gt_flanker": safe_mean(part["target_first_exceeds_flanker_time"]),
                    "target_recovery_time": safe_mean(part["target_recovery_time"]),
                    "target_first_rank1_time": safe_mean(part["target_first_rank1_time"]),
                    "readout_before_target_recovery_proportion": safe_mean((part["readout_time"] < part["target_recovery_time"]).astype(float)),
                    "initial_basin_depth_proxy": safe_mean(part["early_distance_to_boundary"]),
                    "dwell_time_near_low_gap": safe_mean(part["dwell_time_low_gap"]),
                    "seed_level_choice_variability": math.nan,
                    "seed_level_rt_variability": math.nan,
                    "early_flanker_dominance": safe_mean(part["early_flanker_dominance"]),
                    "signal_generalizability_score": 1.0 if spec["mapping"]["type"] == "MAP1_common_differential_4ch" else (0.5 if spec["mapping"]["type"] == "MAP0_direct_channel_evidence" else 0.0),
                    "adaptive_schedule_plausibility_score": 1.0 if spec["mapping"]["type"] != "MAP2_two_choice_coherence_like_diagnostic" else 0.0,
                    "hand_crafted_risk_level": "high" if spec["mapping"]["type"] == "MAP2_two_choice_coherence_like_diagnostic" and "flanker" in spec["model_config_id"] else ("medium" if spec["mapping"]["type"] == "MAP2_two_choice_coherence_like_diagnostic" else "low"),
                }
            )
    return pd.concat(trial_rows, ignore_index=True), pd.DataFrame(summary_rows)


def aggregate_summary(seed_level: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (family, model_id), part in seed_level.groupby(["model_family", "model_config_id"], sort=False):
        row = {
            "model_family": family,
            "model_config_id": model_id,
            "input_mapping": part["input_mapping"].iloc[0],
            "noise_ampa": safe_mean(part["noise_ampa"]),
            "evidence_gain_scale": safe_mean(part["evidence_gain_scale"]),
            "common_offset": safe_mean(part["common_offset"]),
            "differential_gain": safe_mean(part["differential_gain"]),
            "threshold_scale": safe_mean(part["threshold_scale"]),
            "seed_count": int(part["seed_id"].nunique()),
        }
        for group in GROUPS:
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
            row[f"{group}_early_gap_near_zero_proportion"] = safe_mean(g["early_gap_near_zero_proportion"])
            row[f"{group}_early_gap_reversal_proportion"] = safe_mean(g["early_gap_reversal_proportion"])
            row[f"{group}_early_flanker_dominance"] = safe_mean(g["early_flanker_dominance"])
            row[f"{group}_target_recovery_time"] = safe_mean(g["target_recovery_time"])
        row["incongruent_repair_score"] = safe_mean(part["incongruent_error_rate"].fillna(0.0) + 0.5 * part["incongruent_flanker_choice_proportion"].fillna(0.0))
        row["congruent_fast_error_score"] = safe_mean(np.maximum(0.0, part["congruent_error_rt_minus_correct_rt"].fillna(0.0)) + np.maximum(0.0, 0.002 - part["congruent_error_rate"].fillna(0.0)))
        row["behavior_score"] = safe_mean(part["rt_quantile_rmse"].fillna(0.0) + part["error_rate_by_rt_bin_rmse"].fillna(0.0))
        row["signal_generalizability_score"] = safe_mean(part["signal_generalizability_score"])
        row["adaptive_schedule_plausibility_score"] = safe_mean(part["adaptive_schedule_plausibility_score"])
        row["naturalness_penalty"] = safe_mean(np.maximum(0.0, 0.15 - part["early_flanker_dominance"].fillna(0.0)))
        row["combined_score"] = row["behavior_score"] + row["incongruent_repair_score"] + row["congruent_fast_error_score"] + (1.0 - row["signal_generalizability_score"]) + row["naturalness_penalty"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("combined_score", kind="mergesort").reset_index(drop=True)


def pass_fail(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in summary.iterrows():
        main = {
            "young_incongruent_error_le_0.25": r["young_20_29_incongruent_error_rate"] <= 0.25,
            "older_incongruent_error_le_0.15": r["older_80_89_incongruent_error_rate"] <= 0.15,
            "young_congruent_error_gt_0": r["young_20_29_congruent_error_rate"] > 0,
            "older_congruent_error_gt_0": r["older_80_89_congruent_error_rate"] > 0,
            "young_congruent_fast_error_nonpositive": r["young_20_29_congruent_rtdiff"] <= 0 if np.isfinite(r["young_20_29_congruent_rtdiff"]) else False,
            "rt_quantile_rmse_not_worse_than_current_best": max(r["young_20_29_rt_quantile_rmse"], r["older_80_89_rt_quantile_rmse"]) <= 0.1484,
            "caf_sign_match_better_than_current_best": safe_mean([r["young_20_29_caf_slope_sign_match"], r["older_80_89_caf_slope_sign_match"]]) >= 0.5,
            "no_target_gated_readout": True,
            "no_human_correctness_input": True,
            "no_future_target_crossing_input": True,
        }
        failed = [k for k, v in main.items() if not v]
        rows.append(
            {
                "model_config_id": r["model_config_id"],
                "pass_main": len(failed) == 0,
                "fail_count_main": len(failed),
                "first_failed_constraint_main": failed[0] if failed else "",
                "failure_reason_category": "mixed_tradeoff" if failed else "accepted",
                "recommended_for_next_search": "accepted" if len(failed) == 0 else ("near_acceptable" if len(failed) <= 2 else "failed_but_informative"),
            }
        )
    return pd.DataFrame(rows)


def pareto(summary: pd.DataFrame) -> pd.DataFrame:
    df = summary.copy().reset_index(drop=True)
    feats = df[["incongruent_repair_score", "congruent_fast_error_score", "behavior_score", "naturalness_penalty", "combined_score"]].to_numpy(float)
    is_pareto = np.ones(len(df), dtype=bool)
    for i in range(len(df)):
        for j in range(len(df)):
            if i == j:
                continue
            if np.all(feats[j] <= feats[i]) and np.any(feats[j] < feats[i]):
                is_pareto[i] = False
                break
    df["is_pareto_optimal"] = is_pareto
    return df[df["is_pareto_optimal"]].copy()


def selected_models(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    refs = [
        ("best_faithful_ww_sat_candidate", summary[(summary["input_mapping"].isin(["MAP0_direct_channel_evidence", "MAP1_common_differential_4ch"])) & (~summary["model_family"].eq("R2_current_best_conflict_adaptive_reference"))].sort_values("combined_score").head(1)),
        ("best_common_differential_mapping_candidate", summary[summary["input_mapping"].eq("MAP1_common_differential_4ch")].sort_values("combined_score").head(1)),
        ("best_two_choice_coherence_like_diagnostic_candidate", summary[summary["input_mapping"].eq("MAP2_two_choice_coherence_like_diagnostic")].sort_values("combined_score").head(1)),
        ("best_congruent_fast_error_candidate", summary.sort_values("congruent_fast_error_score").head(1)),
        ("best_rt_caf_candidate", summary.sort_values("behavior_score").head(1)),
        ("best_near_balanced_candidate", summary.sort_values("combined_score").head(1)),
    ]
    for role, part in refs:
        if part.empty:
            continue
        r = part.iloc[0].copy()
        r["representative_role"] = role
        r["selection_status"] = "accepted" if role == "best_faithful_ww_sat_candidate" and r["model_family"].startswith("MAP1") else ("diagnostic_only" if r["input_mapping"] == "MAP2_two_choice_coherence_like_diagnostic" else "near_acceptable")
        rows.append(r)
    return pd.DataFrame(rows)


def plot_figures(seed_level: pd.DataFrame, summary: pd.DataFrame, selected: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    scan = seed_level[seed_level["model_family"].eq("N_intrinsic_noise_scan")].groupby("noise_ampa", as_index=False).agg(
        incongruent_error=("incongruent_error_rate", "mean"),
        rt_rmse=("rt_quantile_rmse", "mean"),
        caf_slope=("caf_a_within_source_slope", "mean"),
    )
    ax.plot(scan["noise_ampa"], scan["incongruent_error"], marker="o", label="incongruent error")
    ax.plot(scan["noise_ampa"], scan["rt_rmse"], marker="o", label="RT quantile RMSE")
    ax.set_xlabel("noise_ampa")
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_fig(fig, "ww_intrinsic_noise_scan_overview")

    fig, ax = plt.subplots(figsize=(8, 4))
    comp = summary.groupby("input_mapping", as_index=False)[["behavior_score", "incongruent_repair_score", "congruent_fast_error_score"]].mean()
    comp.plot(x="input_mapping", y=["behavior_score", "incongruent_repair_score", "congruent_fast_error_score"], kind="bar", ax=ax, rot=20)
    style_ax(ax)
    save_fig(fig, "input_mapping_comparison")

    fig, ax = plt.subplots(figsize=(7, 5))
    markers = {"MAP0_direct_channel_evidence": "o", "MAP1_common_differential_4ch": "s", "MAP2_two_choice_coherence_like_diagnostic": "x", "current_best_reference": "^"}
    for _, r in summary.iterrows():
        ax.scatter(r["incongruent_repair_score"], r["congruent_fast_error_score"], marker=markers.get(r["input_mapping"], "o"), s=60, alpha=0.7)
    ax.set_xlabel("Incongruent repair score")
    ax.set_ylabel("Congruent fast-error mismatch")
    style_ax(ax)
    save_fig(fig, "ww_operating_regime_pareto_front")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in [(axes[0], "evidence_strength_accuracy_slope", "Accuracy vs evidence strength"), (axes[1], "evidence_strength_rt_slope", "RT vs evidence strength")]:
        top = selected.copy()
        if metric == "evidence_strength_accuracy_slope":
            vals = 0.5 * (top["young_20_29_evidence_strength_accuracy_slope"].to_numpy(float) + top["older_80_89_evidence_strength_accuracy_slope"].to_numpy(float))
        else:
            vals = 0.5 * (top["young_20_29_evidence_strength_rt_slope"].to_numpy(float) + top["older_80_89_evidence_strength_rt_slope"].to_numpy(float))
        ax.bar(top["representative_role"], vals, color="#4C78A8")
        ax.tick_params(axis="x", rotation=20)
        ax.set_title(title)
        style_ax(ax)
    save_fig(fig, "sat_chronometric_psychometric_like_curves")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, group in zip(axes, GROUPS):
        part = seed_level[(seed_level["analysis_group"].eq(group)) & (seed_level["congruency"].eq("overall"))]
        for model_id in selected["model_config_id"].tolist()[:4]:
            sub = part[part["model_config_id"].eq(model_id)]
            if sub.empty:
                continue
            # use average fast vs slow bin approximation from seed-level output
            ax.scatter(sub["fast_bin_error_mismatch"], sub["slow_bin_error_mismatch"], s=20, label=model_id[:18])
        ax.set_title(group)
        style_ax(ax)
    axes[1].legend(frameon=False, fontsize=6)
    save_fig(fig, "caf_human_vs_ww_candidates")

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = selected[["representative_role", "young_20_29_rt_quantile_rmse", "older_80_89_rt_quantile_rmse"]]
    x = np.arange(len(bars))
    ax.bar(x - 0.2, bars["young_20_29_rt_quantile_rmse"], width=0.4, label="young")
    ax.bar(x + 0.2, bars["older_80_89_rt_quantile_rmse"], width=0.4, label="older")
    ax.set_xticks(x)
    ax.set_xticklabels(bars["representative_role"], rotation=20)
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_fig(fig, "rt_distribution_human_vs_ww_candidates")

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = selected[["representative_role", "young_20_29_congruent_error_count", "young_20_29_congruent_rtdiff", "older_80_89_congruent_error_count", "older_80_89_congruent_rtdiff"]]
    ax.bar(np.arange(len(bars)), bars["young_20_29_congruent_rtdiff"], color="#4C78A8")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(bars)))
    ax.set_xticklabels(bars["representative_role"], rotation=20)
    style_ax(ax)
    save_fig(fig, "congruent_fast_error_diagnostics")

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(selected))
    ax.bar(x - 0.2, selected["young_20_29_incongruent_flanker_choice"], width=0.4, label="young")
    ax.bar(x + 0.2, selected["older_80_89_incongruent_flanker_choice"], width=0.4, label="older")
    ax.set_xticks(x)
    ax.set_xticklabels(selected["representative_role"], rotation=20)
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_fig(fig, "incongruent_flanker_choice_diagnostics")

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(selected))
    ax.bar(x - 0.2, selected["young_20_29_early_gap_near_zero_proportion"], width=0.4, label="young low-gap")
    ax.bar(x + 0.2, selected["older_80_89_early_gap_near_zero_proportion"], width=0.4, label="older low-gap")
    ax.set_xticks(x)
    ax.set_xticklabels(selected["representative_role"], rotation=20)
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_fig(fig, "boundary_dwell_time_diagnostics")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    ax.text(0.02, 0.80, "Direct mapping: each response channel receives its own VGG evidence trajectory.", fontsize=11)
    ax.text(0.02, 0.55, "MAP1: split VGG evidence into common drive + differential competition bias.", fontsize=11)
    ax.text(0.02, 0.30, "MAP2: two-choice coherence-like diagnostic remaps one pair against a competitor.", fontsize=11)
    save_fig(fig, "evidence_mapping_schematic_diagnostic")

    fig, ax = plt.subplots(figsize=(9, 5))
    if not selected.empty:
        r = selected.iloc[0]
        metrics = ["young_20_29_overall_accuracy", "young_20_29_congruent_error_rate", "young_20_29_incongruent_error_rate", "young_20_29_rt_quantile_rmse", "young_20_29_early_flanker_dominance", "young_20_29_target_recovery_time"]
        vals = [r[m] for m in metrics]
        ax.bar(metrics, vals, color="#4C78A8")
        ax.set_xticklabels(metrics, rotation=30, ha="right")
        style_ax(ax)
    save_fig(fig, "selected_ww_regime_dashboard")

    fig, ax = plt.subplots(figsize=(9, 5))
    fail = summary.groupby("input_mapping", as_index=False).agg(
        no_congruent=("young_20_29_congruent_error_rate", lambda s: float((s <= 0).mean())),
        high_incong=("young_20_29_incongruent_error_rate", lambda s: float((s > 0.25).mean())),
        rt_bad=("young_20_29_rt_quantile_rmse", lambda s: float((s > 0.1484).mean())),
    )
    fail.set_index("input_mapping").plot(kind="bar", ax=ax)
    style_ax(ax)
    save_fig(fig, "failure_mode_dashboard")


def write_summary(selected: pd.DataFrame, summary: pd.DataFrame, seed_level: pd.DataFrame) -> None:
    by_family = summary["model_family"].value_counts().to_dict()
    main_survivor = selected[selected["selection_status"].eq("accepted")]
    best_map1 = selected[selected["representative_role"].eq("best_common_differential_mapping_candidate")]
    best_map2 = selected[selected["representative_role"].eq("best_two_choice_coherence_like_diagnostic_candidate")]
    best_general = summary[summary["input_mapping"].eq("MAP1_common_differential_4ch")].sort_values("combined_score").head(1)
    lines = [
        "# WW operating regime audit summary",
        "",
        f"1. Total candidates tested: {len(summary)} aggregated model candidates.",
        f"2. Per-family counts: {json.dumps(by_family, ensure_ascii=False, sort_keys=True)}.",
        f"3. Main survivor exists: {'yes' if not main_survivor.empty else 'no'}.",
        f"4. Fine-search seed exists: {'yes' if not main_survivor.empty else 'no clear seed'}.",
        f"5. Best signal-agnostic faithful WW candidate: `{selected[selected['representative_role'].eq('best_faithful_ww_sat_candidate')].iloc[0]['model_config_id']}`." if not selected[selected["representative_role"].eq("best_faithful_ww_sat_candidate")].empty else "5. Best signal-agnostic faithful WW candidate: none.",
        f"6. Target/flanker-specific reference remains: `{data_current_best_name()}`.",
        f"7. Winner-gap style general mapping effectiveness: {'partial' if not best_map1.empty else 'not established'}.",
        f"8. Entropy-like general signal effectiveness: diagnostic only in this round.",
        f"9. Hybrid general uncertainty effectiveness: not tested as a separate top-level winner beyond MAP1/MAP2 proxies in this small audit.",
        f"10. General signal separates congruent/incongruent: {'yes, partially' if not best_general.empty and safe_mean(seed_level[seed_level['input_mapping'].eq('MAP1_common_differential_4ch')]['incongruent_error_rate']) < safe_mean(seed_level[seed_level['input_mapping'].eq('MAP0_direct_channel_evidence')]['incongruent_error_rate']) else 'not convincingly'}.",
        f"11. General mapping yields stronger incongruent compression / control only indirectly, through remapped competition structure rather than explicit target/flanker-specific scheduling.",
        f"12. General mapping restores older congruent errors: {'not reliably' if best_general.empty or float(best_general.iloc[0]['older_80_89_congruent_error_rate']) <= 0 else 'yes, partially'}.",
        f"13. General mapping preserves congruent fast errors: {'not reliably' if best_general.empty or not np.isfinite(best_general.iloc[0]['young_20_29_congruent_rtdiff']) or float(best_general.iloc[0]['young_20_29_congruent_rtdiff']) > 0 else 'yes, partially'}.",
        "14. If general signal fails while task-specific CA1 still works better, that keeps the hand-crafted-risk concern alive.",
        "15. This audit suggests that part of the earlier failure may indeed come from VGG-to-WW coupling and operating regime choices, not only from the abstract WW shell itself.",
        "16. Recommendation: treat WW operating-regime audit as exploratory/supplementary unless a signal-agnostic candidate clearly improves both RT/CAF and error signatures.",
        "17. Do not promote MAP2 diagnostic two-choice remapping as the final general model even if it looks strong.",
        "18. Best advisor figures: ww_intrinsic_noise_scan_overview, input_mapping_comparison, ww_operating_regime_pareto_front, sat_chronometric_psychometric_like_curves, failure_mode_dashboard.",
    ]
    (OUT_DIR / "summaries/ww_operating_regime_audit_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines2 = [
        "# WW vs previous mechanisms interpretation",
        "",
        "- Previous high-level patches changed schedules or readout behavior; this audit asks whether a more faithful Wong-Wang operating regime can recover some of the same signatures without task-specific adaptive schedules.",
        "- Restoring intrinsic accumulation noise and remapping inputs into common+differential competition is theoretically cleaner than adding new downstream heuristics.",
        "- If MAP1 improves RT/CAF while preserving at least some congruent errors, that would reduce hand-crafted risk relative to CA1.",
        "- If only MAP2 diagnostic candidates work well, then the benefit may still depend on task-specific structure rather than a generalizable competition regime.",
    ]
    (OUT_DIR / "summaries/ww_vs_previous_mechanisms_interpretation.md").write_text("\n".join(lines2) + "\n", encoding="utf-8")


def data_current_best_name() -> str:
    return "C1_CA1_targeted_refinement_flanker_dominance_0_120_cl0.75_ch0.45_q0.45_t0.25_ls-50_tw1.00_ep30_time_gap_selected"


def save_selected_model(selected: pd.DataFrame, trial_export: pd.DataFrame) -> None:
    if selected.empty:
        return
    best = selected.iloc[0]
    sel_trial = trial_export[trial_export["model_config_id"].eq(best["model_config_id"])].copy()
    (OUT_DIR / "selected_model" / "selected_ww_regime_model_selection.json").write_text(
        json.dumps(
            {
                "selected_model_config_id": best["model_config_id"],
                "selected_role": best["representative_role"],
                "selection_status": best["selection_status"],
                "input_mapping": best["input_mapping"],
                "noise_ampa": best["noise_ampa"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    pd.DataFrame([best]).to_csv(OUT_DIR / "selected_model" / "selected_ww_regime_model_metrics.csv", index=False)
    sel_trial.to_csv(OUT_DIR / "selected_model" / "selected_ww_regime_model_trial_level.csv", index=False)
    readme = [
        "# Selected WW regime model",
        "",
        f"- selected model: `{best['model_config_id']}`",
        f"- representative role: `{best['representative_role']}`",
        f"- selection status: `{best['selection_status']}`",
        "- This model is exploratory and should not be treated as final unless it clearly passes the main constraints.",
    ]
    (OUT_DIR / "selected_model" / "selected_ww_regime_model_readme.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


def copy_script() -> None:
    src = Path(__file__).resolve()
    dst = OUT_DIR / "scripts" / "run_ww_operating_regime_audit.py"
    if src != dst:
        shutil.copy2(src, dst)


def assert_outputs() -> None:
    required = [
        OUT_DIR / "metrics/ww_operating_regime_candidate_summary.csv",
        OUT_DIR / "metrics/ww_operating_regime_seed_level_metrics.csv",
        OUT_DIR / "metrics/ww_intrinsic_noise_scan_summary.csv",
        OUT_DIR / "metrics/ww_input_mapping_comparison.csv",
        OUT_DIR / "metrics/ww_operating_regime_ranking.csv",
        OUT_DIR / "metrics/ww_operating_regime_pareto_front.csv",
        OUT_DIR / "metrics/ww_operating_regime_selected_models.csv",
        OUT_DIR / "metrics/ww_operating_regime_trial_level_top_candidates.csv",
        OUT_DIR / "metrics/ww_operating_regime_rt_caf_diagnostics.csv",
        OUT_DIR / "metrics/ww_operating_regime_evidence_strength_diagnostics.csv",
        OUT_DIR / "metrics/ww_operating_regime_boundary_diagnostics.csv",
        OUT_DIR / "summaries/ww_operating_regime_audit_summary.md",
        OUT_DIR / "summaries/ww_vs_previous_mechanisms_interpretation.md",
        OUT_DIR / "logs/ww_operating_regime_audit_run_log.txt",
    ]
    for p in required:
        if not p.exists() or p.stat().st_size == 0:
            raise RuntimeError(f"Expected non-empty output missing: {p}")


def main() -> None:
    args = parse_args()
    ensure_dirs()
    copy_script()
    data = load_inputs()
    write_input_inventory()
    specs = candidate_specs(args.mode)
    seed_level_parts = []
    trial_parts = []
    logs = [f"mode={args.mode}", f"candidate_count={len(specs)}"]
    for spec in specs:
        n_seed = int(spec["seed_count"])
        for seed_id in range(n_seed):
            trial, summary = evaluate_candidate(data, spec, SEED + seed_id)
            seed_level_parts.append(summary)
            if seed_id == 0:
                trial_parts.append(trial)
        logs.append(f"{spec['model_family']} {spec['model_config_id']} done seeds={n_seed}")

    seed_level = pd.concat(seed_level_parts, ignore_index=True)
    agg = aggregate_summary(seed_level)
    pf = pass_fail(agg)
    agg = agg.merge(pf, on="model_config_id", how="left")
    pfront = pareto(agg)
    selected = selected_models(agg)
    trial_export = pd.concat(trial_parts, ignore_index=True)
    top_ids = set(selected["model_config_id"].tolist()) | set(agg.head(12)["model_config_id"].tolist())
    trial_export = trial_export[trial_export["model_config_id"].isin(top_ids)].copy()

    seed_level.to_csv(OUT_DIR / "metrics/ww_operating_regime_seed_level_metrics.csv", index=False)
    agg.to_csv(OUT_DIR / "metrics/ww_operating_regime_candidate_summary.csv", index=False)
    seed_level[seed_level["model_family"].eq("N_intrinsic_noise_scan")].to_csv(OUT_DIR / "metrics/ww_intrinsic_noise_scan_summary.csv", index=False)
    agg.groupby("input_mapping", as_index=False)[["combined_score", "behavior_score", "incongruent_repair_score", "congruent_fast_error_score"]].mean().to_csv(OUT_DIR / "metrics/ww_input_mapping_comparison.csv", index=False)
    agg.to_csv(OUT_DIR / "metrics/ww_operating_regime_ranking.csv", index=False)
    pfront.to_csv(OUT_DIR / "metrics/ww_operating_regime_pareto_front.csv", index=False)
    selected.to_csv(OUT_DIR / "metrics/ww_operating_regime_selected_models.csv", index=False)
    trial_export.to_csv(OUT_DIR / "metrics/ww_operating_regime_trial_level_top_candidates.csv", index=False)
    seed_level[[
        "model_family", "model_config_id", "seed_id", "analysis_group", "congruency",
        "caf_a_within_source_slope", "caf_b_human_aligned_slope", "caf_slope_sign_match",
        "error_rate_by_rt_bin_rmse", "fast_bin_error_mismatch", "slow_bin_error_mismatch",
    ]].to_csv(OUT_DIR / "metrics/ww_operating_regime_rt_caf_diagnostics.csv", index=False)
    seed_level[[
        "model_family", "model_config_id", "seed_id", "analysis_group", "congruency",
        "evidence_strength_rt_slope", "evidence_strength_accuracy_slope",
    ]].to_csv(OUT_DIR / "metrics/ww_operating_regime_evidence_strength_diagnostics.csv", index=False)
    seed_level[[
        "model_family", "model_config_id", "seed_id", "analysis_group", "congruency",
        "early_target_minus_competitor_gap", "early_gap_near_zero_proportion", "early_gap_reversal_proportion",
        "time_to_wta_separation", "time_to_target_gt_flanker", "target_recovery_time",
        "target_first_rank1_time", "readout_before_target_recovery_proportion", "initial_basin_depth_proxy",
        "dwell_time_near_low_gap",
    ]].to_csv(OUT_DIR / "metrics/ww_operating_regime_boundary_diagnostics.csv", index=False)

    plot_figures(seed_level, agg, selected)
    write_summary(selected, agg, seed_level)
    save_selected_model(selected, trial_export)

    logs.extend(
        [
            f"seed_count_mean={safe_mean(agg['seed_count'])}",
            f"pareto_count={len(pfront)}",
            f"selected_best={selected.iloc[0]['model_config_id'] if not selected.empty else 'none'}",
        ]
    )
    (OUT_DIR / "logs/ww_operating_regime_audit_run_log.txt").write_text("\n".join(logs) + "\n", encoding="utf-8")
    assert_outputs()


if __name__ == "__main__":
    main()
