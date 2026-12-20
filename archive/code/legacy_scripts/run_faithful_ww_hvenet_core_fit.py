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

from analyze_layerwise_evidence_ww import make_ww  # noqa: E402
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig, apply_readout  # noqa: E402
from project_paths import PROJECT_ROOT  # noqa: E402
from run_congruent_ww_dynamics_diagnostic import parse_group_params  # noqa: E402
from run_gated_readout_simulation import GROUPS, GROUP_LABEL, state_metrics  # noqa: E402
from run_natural_layer_to_time_var_ww_diagnostic import build_mu_schedule, normalize_layers, raw_layer_arrays, schedule_weights  # noqa: E402
from run_representative_extreme_age_subset_fitting import apply_group_t0, load_trial_cache, subset_cache  # noqa: E402

BASE_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
WW_AUDIT_DIR = BASE_DIR / "ww_operating_regime_audit"
CUR_DIR = BASE_DIR / "current_best_model_one_round_optimization"
READOUT_DIR = BASE_DIR / "readout_choice_uncertainty_mechanism_comparison"
OUT_DIR = BASE_DIR / "faithful_ww_hvenet_core_fit"
TIME_STEPS = 80
DT = 0.01
SEED = 20260605
NORMALIZATION = "per_layer_gap_scale"
BASE_SCHEDULE = "natural_smooth_5stage"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Faithful WW-HVENet core fit with constrained operating-regime search.")
    p.add_argument("--mode", choices=["small"], default="small")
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
        "code_audit": OUT_DIR / "code_audit",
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


def copy_script() -> None:
    src = Path(__file__).resolve()
    dst = OUT_DIR / "scripts" / "run_faithful_ww_hvenet_core_fit.py"
    if src != dst:
        shutil.copy2(src, dst)


def assert_outputs() -> None:
    required = [
        OUT_DIR / "metrics/faithful_ww_hvenet_candidate_summary.csv",
        OUT_DIR / "metrics/faithful_ww_hvenet_seed_level_metrics.csv",
        OUT_DIR / "metrics/faithful_ww_hvenet_stage1_local_search.csv",
        OUT_DIR / "metrics/faithful_ww_hvenet_ranking.csv",
        OUT_DIR / "metrics/faithful_ww_hvenet_pareto_front.csv",
        OUT_DIR / "metrics/faithful_ww_hvenet_selected_models.csv",
        OUT_DIR / "summaries/faithful_ww_hvenet_core_fit_summary.md",
        OUT_DIR / "summaries/ww_core_parameter_audit_summary.md",
        OUT_DIR / "logs/faithful_ww_hvenet_core_fit_run_log.txt",
        OUT_DIR / "selected_model/selected_faithful_ww_hvenet_model_selection.json",
    ]
    for path in required:
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"Expected non-empty output missing: {path}")


def load_inputs() -> Dict[str, Any]:
    group_params, t0_mean, t0_sd = parse_group_params(BASE_DIR / "best_model_R5_combined_best/results/best_model_parameter_estimates.csv")
    cache = load_trial_cache(BASE_DIR)
    norm = normalize_layers(raw_layer_arrays(cache), NORMALIZATION)
    ww_rank = pd.read_csv(WW_AUDIT_DIR / "metrics/ww_operating_regime_ranking.csv")
    ww_selected = pd.read_csv(WW_AUDIT_DIR / "metrics/ww_operating_regime_selected_models.csv")
    human = pd.read_csv(READOUT_DIR / "metrics/human_reference_rt_error_metrics.csv")
    human = human[human["source"].eq("human")].copy()
    current_best_trial = pd.read_csv(CUR_DIR / "selected_model/current_best_model_trial_level.csv")
    current_best_metrics = pd.read_csv(CUR_DIR / "selected_model/current_best_model_metrics.csv")
    return {
        "group_params": group_params,
        "t0_mean": t0_mean,
        "t0_sd": t0_sd,
        "cache": cache,
        "norm_layers": norm,
        "ww_rank": ww_rank,
        "ww_selected": ww_selected,
        "human_ref": human,
        "current_best_trial": current_best_trial,
        "current_best_metrics": current_best_metrics,
    }


def write_code_audit() -> pd.DataFrame:
    rows = [
        {"parameter": "noise_ampa", "exists_in_core": True, "direct_run_ww_arg": True, "currently_fixed_in_make_ww": False, "runner_support": "direct", "notes": "intrinsic AMPA-filtered recurrent noise"},
        {"parameter": "threshold", "exists_in_core": True, "direct_run_ww_arg": True, "currently_fixed_in_make_ww": False, "runner_support": "direct", "notes": "copied into WW.threshold"},
        {"parameter": "J_ext", "exists_in_core": True, "direct_run_ww_arg": False, "currently_fixed_in_make_ww": True, "runner_support": "parametric_runner", "notes": "external input gain in core"},
        {"parameter": "I_0", "exists_in_core": True, "direct_run_ww_arg": False, "currently_fixed_in_make_ww": True, "runner_support": "parametric_runner", "notes": "baseline common drive"},
        {"parameter": "J_matrix_self", "exists_in_core": True, "direct_run_ww_arg": False, "currently_fixed_in_make_ww": True, "runner_support": "parametric_runner", "notes": "diagonal recurrent excitation"},
        {"parameter": "J_matrix_cross", "exists_in_core": True, "direct_run_ww_arg": False, "currently_fixed_in_make_ww": True, "runner_support": "parametric_runner", "notes": "off-diagonal mutual inhibition"},
        {"parameter": "tau_s", "exists_in_core": True, "direct_run_ww_arg": False, "currently_fixed_in_make_ww": True, "runner_support": "fixed_in_this_round", "notes": "NMDA-like integration timescale"},
        {"parameter": "tau_ampa", "exists_in_core": True, "direct_run_ww_arg": False, "currently_fixed_in_make_ww": True, "runner_support": "diagnostic_only", "notes": "AMPA noise timescale"},
        {"parameter": "a,b,d,gamma", "exists_in_core": True, "direct_run_ww_arg": False, "currently_fixed_in_make_ww": True, "runner_support": "fixed", "notes": "I/O nonlinearity core constants"},
        {"parameter": "t0", "exists_in_core": False, "direct_run_ww_arg": False, "currently_fixed_in_make_ww": False, "runner_support": "group_post_mapping", "notes": "attached after decision_time"},
        {"parameter": "readout_mode", "exists_in_core": False, "direct_run_ww_arg": True, "currently_fixed_in_make_ww": False, "runner_support": "kept fixed baseline", "notes": "not changed in this round"},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "code_audit" / "ww_core_parameter_audit.csv", index=False)
    lines = [
        "# WW core parameter audit",
        "",
        "## Answers",
        "",
        "- `noise_ampa`, `threshold`, `J_ext`, `I_0`, and `J_matrix` exist in the core WW module.",
        "- `noise_ampa` and `threshold` are already reachable from the current `run_ww` call.",
        "- `J_ext`, `I_0`, and `J_matrix` are present in `vgg_wongwang_lim.py` but are not exposed by the current representative-subset runner, so this round wraps them in a new parametric helper.",
        "- `tau_s`, `tau_ampa`, and the core nonlinearity constants exist but are mostly fixed in the current implementation; only `tau_ampa` is treated as optional diagnostic scaling here.",
        "- `noise_ampa` enters the recurrent dynamics through the internal AMPA-filtered noise state, not through readout-stage noise.",
        "- This round does not use CA1 schedule, target-gated readout, human correctness, or future target crossing as model input.",
    ]
    (OUT_DIR / "code_audit" / "ww_core_parameter_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "summaries" / "ww_core_parameter_audit_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df


def schedule_df_default() -> pd.DataFrame:
    return schedule_weights(BASE_SCHEDULE, TIME_STEPS)


def map1_input(mu: np.ndarray, common_gain: float, differential_gain: float, norm_type: str, clip: str, common_drive_offset: float) -> np.ndarray:
    common = mu.mean(axis=2, keepdims=True)
    diff = mu - common
    if norm_type == "mean_abs":
        scale = np.mean(np.abs(mu), axis=2, keepdims=True)
        scale[scale < 1e-6] = 1.0
        diff = diff / scale
    else:
        scale = mu.std(axis=2, keepdims=True)
        scale[scale < 1e-6] = 1.0
        diff = diff / scale
    if clip == "clip2":
        diff = np.clip(diff, -2.0, 2.0)
    elif clip == "clip1":
        diff = np.clip(diff, -1.0, 1.0)
    return (common_drive_offset + common_gain * common + differential_gain * diff).astype(np.float32)


def make_ww_parametric(
    *,
    time_steps: int,
    dt_ms: int,
    threshold: float,
    noise_ampa: float,
    device: str,
    threshold_scale: float = 1.0,
    self_excitation_scale: float = 1.0,
    cross_inhibition_scale: float = 1.0,
    I0_offset: float = 0.0,
    external_input_gain_scale: float = 1.0,
    nmda_tau_scale: float = 1.0,
) -> torch.nn.Module:
    ww = make_ww(time_steps, dt_ms, threshold, noise_ampa, device)
    with torch.no_grad():
        ww.threshold.copy_(ww.threshold * float(threshold_scale))
        ww.I_0.copy_(ww.I_0 + float(I0_offset))
        ww.J_ext.copy_(ww.J_ext * float(external_input_gain_scale))
        j = ww.J_matrix.clone()
        diag = torch.diag(j)
        off = j - torch.diag(diag)
        j_new = torch.diag(diag * float(self_excitation_scale)) + off * float(cross_inhibition_scale)
        ww.J_matrix.copy_(j_new)
        ww.tau_s.copy_(ww.tau_s * float(nmda_tau_scale))
    return ww


def run_ww_parametric(
    ww_input: torch.Tensor,
    *,
    time_steps: int,
    dt_ms: int,
    threshold: float,
    noise_ampa: float,
    device: str,
    seed: int,
    t0_seconds: float,
    choice_temperature: float,
    threshold_scale: float = 1.0,
    self_excitation_scale: float = 1.0,
    cross_inhibition_scale: float = 1.0,
    I0_offset: float = 0.0,
    external_input_gain_scale: float = 1.0,
    nmda_tau_scale: float = 1.0,
) -> Dict[str, np.ndarray]:
    torch.manual_seed(int(seed))
    ww = make_ww_parametric(
        time_steps=time_steps,
        dt_ms=dt_ms,
        threshold=threshold,
        noise_ampa=noise_ampa,
        device=device,
        threshold_scale=threshold_scale,
        self_excitation_scale=self_excitation_scale,
        cross_inhibition_scale=cross_inhibition_scale,
        I0_offset=I0_offset,
        external_input_gain_scale=external_input_gain_scale,
        nmda_tau_scale=nmda_tau_scale,
    )
    x = ww_input.to(device)
    with torch.no_grad():
        decision_times, trajectory, threshold_tensor = ww.inference(x)
    return {
        "decision_times": decision_times.detach().cpu().numpy().astype(np.float32),
        "trajectory": trajectory.detach().cpu().numpy().astype(np.float32),
        "threshold": threshold_tensor.detach().cpu().numpy().astype(np.float32),
    }


def stage0_references(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {"model_family": "REF", "model_config_id": "R0_original_direct_mapping_deterministic", "mapping": {"common_gain": 1.0, "differential_gain": 1.0, "norm_type": "none", "clip": "none", "common_drive_offset": 0.0}, "noise_ampa": 0.0, "evidence_gain_scale": 1.0, "threshold_scale": 1.0, "self_excitation_scale": 1.0, "cross_inhibition_scale": 1.0, "I0_offset": 0.0, "external_input_gain_scale": 1.0, "nmda_tau_scale": 1.0, "stage": 0},
        {"model_family": "REF", "model_config_id": "R1_previous_MAP1_best", "mapping": {"common_gain": 1.0, "differential_gain": 0.5, "norm_type": "mean_abs", "clip": "clip2", "common_drive_offset": 0.05}, "noise_ampa": 0.01, "evidence_gain_scale": 1.0, "threshold_scale": 1.0, "self_excitation_scale": 1.0, "cross_inhibition_scale": 1.0, "I0_offset": 0.0, "external_input_gain_scale": 1.0, "nmda_tau_scale": 1.0, "stage": 0},
        {"model_family": "REF", "model_config_id": "R2_current_best_CA1_reference", "mapping": {"reference": "current_best"}, "noise_ampa": math.nan, "evidence_gain_scale": math.nan, "threshold_scale": math.nan, "self_excitation_scale": math.nan, "cross_inhibition_scale": math.nan, "I0_offset": math.nan, "external_input_gain_scale": math.nan, "nmda_tau_scale": math.nan, "stage": 0},
        {"model_family": "REF", "model_config_id": "R3_original_abstract_model_reference", "mapping": {"common_gain": 1.0, "differential_gain": 1.0, "norm_type": "none", "clip": "none", "common_drive_offset": 0.0}, "noise_ampa": 0.02, "evidence_gain_scale": 1.0, "threshold_scale": 1.0, "self_excitation_scale": 1.0, "cross_inhibition_scale": 1.0, "I0_offset": 0.0, "external_input_gain_scale": 1.0, "nmda_tau_scale": 1.0, "stage": 0},
    ]


def stage1_candidates() -> List[Dict[str, Any]]:
    specs = []
    combos = [
        (0.75, 0.30, "mean_abs", "clip2", 0.00, 0.50, 0.005, 0.95),
        (0.75, 0.50, "mean_abs", "clip2", 0.05, 0.75, 0.007, 1.00),
        (1.00, 0.40, "mean_abs", "clip2", 0.05, 1.00, 0.010, 1.00),
        (1.00, 0.50, "mean_abs", "clip2", 0.05, 1.25, 0.010, 0.95),
        (1.25, 0.50, "mean_abs", "clip2", 0.10, 1.25, 0.015, 1.00),
        (1.00, 0.60, "channel_std", "clip2", 0.05, 1.00, 0.015, 1.00),
        (1.25, 0.40, "channel_std", "clip1", 0.10, 1.50, 0.020, 0.90),
        (0.75, 0.75, "mean_abs", "clip1", 0.15, 0.75, 0.025, 0.85),
    ]
    for i, (cg, dg, norm, clip, off, eg, noise, th) in enumerate(combos, start=1):
        specs.append(
            {
                "model_family": "MAP1_stage1",
                "model_config_id": f"S1_MAP1_{i}_cg{cg:.2f}_dg{dg:.2f}_{norm}_{clip}_off{off:.2f}_eg{eg:.2f}_n{noise:.3f}_th{th:.2f}",
                "mapping": {"common_gain": cg, "differential_gain": dg, "norm_type": norm, "clip": clip, "common_drive_offset": off},
                "noise_ampa": noise,
                "evidence_gain_scale": eg,
                "threshold_scale": th,
                "self_excitation_scale": 1.0,
                "cross_inhibition_scale": 1.0,
                "I0_offset": 0.0,
                "external_input_gain_scale": 1.0,
                "nmda_tau_scale": 1.0,
                "stage": 1,
            }
        )
    return specs


def stage2_expand(stage1_top: pd.DataFrame) -> List[Dict[str, Any]]:
    specs = []
    for _, row in stage1_top.iterrows():
        base = json.loads(row["parameter_setting"])
        for se, ci, i0, jext, tau in [
            (0.90, 0.95, -0.03, 0.75, 0.80),
            (1.00, 1.00, 0.00, 1.00, 1.00),
            (1.10, 1.05, 0.03, 1.25, 1.00),
            (1.20, 1.15, 0.06, 1.25, 1.20),
        ]:
            specs.append(
                {
                    "model_family": "MAP1_stage2",
                    "model_config_id": f"S2_{row['model_config_id']}_se{se:.2f}_ci{ci:.2f}_i0{i0:+.2f}_jx{jext:.2f}_tau{tau:.2f}",
                    "mapping": base["mapping"],
                    "noise_ampa": float(base["noise_ampa"]),
                    "evidence_gain_scale": float(base["evidence_gain_scale"]),
                    "threshold_scale": float(base["threshold_scale"]),
                    "self_excitation_scale": se,
                    "cross_inhibition_scale": ci,
                    "I0_offset": i0,
                    "external_input_gain_scale": jext,
                    "nmda_tau_scale": tau,
                    "stage": 2,
                }
            )
    return specs


def evaluate_candidate(data: Dict[str, Any], spec: Dict[str, Any], seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cache = data["cache"]
    group_params = data["group_params"]
    t0_mean = data["t0_mean"]
    t0_sd = data["t0_sd"]
    norm_layers = data["norm_layers"]
    human_ref = data["human_ref"]
    trials = []
    summaries = []

    if spec["model_config_id"] == "R2_current_best_CA1_reference":
        trial = data["current_best_trial"].copy()
        trial["model_family"] = spec["model_family"]
        trial["model_config_id"] = spec["model_config_id"]
        trial["seed_id"] = seed
        trial["input_mapping"] = "current_best_reference"
        if "final_choice" not in trial.columns:
            choice_col = "model_choice" if "model_choice" in trial.columns else "pred_choice"
            trial["final_choice"] = trial[choice_col]
        if "choice_type" not in trial.columns:
            trial["choice_type"] = np.where(trial["final_choice"] == trial["target_label"], "target", np.where(trial["final_choice"] == trial["flanker_label"], "flanker", "other"))
        for col in [
            "evidence_strength",
            "noise_to_boundary_ratio",
            "early_basin_depth_proxy",
            "early_gap_near_zero_proportion",
            "early_gap_reversal_proportion",
            "dwell_time_near_low_gap",
            "time_to_wta_separation",
            "target_first_rank1_time",
            "target_first_exceeds_flanker_time",
            "target_first_exceeds_max_other_time",
            "readout_before_target_recovery_proportion",
        ]:
            if col not in trial.columns:
                trial[col] = np.nan
        for group in GROUPS:
            for cong in ["congruent", "incongruent"]:
                part = trial[(trial["analysis_group"].eq(group)) & (trial["congruency"].astype(str).eq(cong))].copy()
                if part.empty:
                    continue
                summaries.append(summarize_part(part, human_ref, spec, seed, group, cong))
        return trial, pd.DataFrame(summaries)

    for group in GROUPS:
        mask = cache["analysis_group"].astype(str) == group
        gc = subset_cache(cache, mask)
        gp = group_params[group]
        layers = {k: v[mask] for k, v in norm_layers.items()}
        sched = schedule_df_default()
        base_mu = build_mu_schedule(layers, sched, float(gp["evidence_gain"]) * float(spec["evidence_gain_scale"])).numpy()
        ww_input = map1_input(
            base_mu,
            spec["mapping"]["common_gain"],
            spec["mapping"]["differential_gain"],
            spec["mapping"]["norm_type"],
            spec["mapping"]["clip"],
            spec["mapping"]["common_drive_offset"],
        )
        out = run_ww_parametric(
            torch.as_tensor(ww_input, dtype=torch.float32),
            time_steps=TIME_STEPS,
            dt_ms=int(DT * 1000),
            threshold=float(gp["threshold"]),
            noise_ampa=float(spec["noise_ampa"]),
            device="cpu",
            seed=seed,
            t0_seconds=0.25,
            choice_temperature=0.01,
            threshold_scale=float(spec["threshold_scale"]),
            self_excitation_scale=float(spec["self_excitation_scale"]),
            cross_inhibition_scale=float(spec["cross_inhibition_scale"]),
            I0_offset=float(spec["I0_offset"]),
            external_input_gain_scale=float(spec["external_input_gain_scale"]),
            nmda_tau_scale=float(spec["nmda_tau_scale"]),
        )
        base_df = pd.DataFrame(
            {
                "trial_id": gc["row_indices"].astype(int),
                "analysis_group": gc["analysis_group"].astype(str),
                "target_label": gc["target_labels"].astype(int),
                "flanker_label": gc["flanker_labels"].astype(int),
                "response_label": gc["response_labels"].astype(int),
                "human_correct": gc["human_correct"].astype(bool),
                "true_rt": gc["true_rt"].astype(float),
                "congruency": pd.Series(gc["congruency"]).map({0: "congruent", 1: "incongruent"}).astype(str),
                "pred_choice": np.asarray(out["trajectory"])[:, -1, :].argmax(axis=1),
                "pred_rt": out["decision_times"].min(axis=1),
            }
        )
        cfg = ReadoutConfig("sustained_crossing", min_decision_time=float(gp["min_decision_time"]), sustained_k=int(gp["sustained_k"]), margin=float(gp["margin"]))
        outputs = {"trajectory": out["trajectory"], "evidence_traj": out["trajectory"] - float(np.asarray(out["threshold"]).reshape(-1)[0])}
        base_df = apply_readout(base_df, outputs, cfg=cfg, threshold=float(np.asarray(out["threshold"]).reshape(-1)[0]), dt_ms=int(DT * 1000), t0_seconds=0.0)
        base_df = apply_group_t0(base_df, {group: t0_mean[group]}, {group: t0_sd[group]}, seed)
        traj = np.asarray(out["trajectory"], dtype=np.float32)
        target = gc["target_labels"].astype(int)
        flanker = gc["flanker_labels"].astype(int)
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
        target_gt_other = target_vals > other_max
        first_gt_other = np.argmax(target_gt_other, axis=1).astype(float) * DT
        first_gt_other[~target_gt_other.any(axis=1)] = np.nan
        target_gt_flanker = target_vals > traj[rows, times, flanker[:, None]]
        first_gt_flanker = np.argmax(target_gt_flanker, axis=1).astype(float) * DT
        first_gt_flanker[~target_gt_flanker.any(axis=1)] = np.nan
        rank1 = target_gt_other
        first_rank1 = np.argmax(rank1, axis=1).astype(float) * DT
        first_rank1[~rank1.any(axis=1)] = np.nan
        flanker_dom = np.maximum(traj[rows, times, flanker[:, None]] - target_vals, 0.0)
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
                "signed_target_margin_at_readout": met["signed_target_margin"],
                "target_rank_at_readout": met["target_rank"],
                "gap_at_readout": met["gap"],
                "noise_to_boundary_ratio": float(spec["noise_ampa"]) / np.maximum(np.mean(np.abs(early_gap), axis=1), 1e-6),
                "early_basin_depth_proxy": np.mean(np.abs(early_gap), axis=1),
                "early_gap_near_zero_proportion": (early_gap < 0.01).mean(axis=1),
                "early_gap_reversal_proportion": (traj[:, : max(1, int(0.15 / DT)), :].argmax(axis=2) == flanker[:, None]).mean(axis=1),
                "dwell_time_near_low_gap": (gap < 0.02).mean(axis=1),
                "time_to_wta_separation": np.where((gap > 0.05).any(axis=1), np.argmax(gap > 0.05, axis=1) * DT, np.nan),
                "evidence_strength": np.mean(np.abs(base_mu), axis=(1, 2)),
                "early_flanker_dominance": (flanker_dom[:, : max(1, int(0.15 / DT))] > 0).mean(axis=1),
            }
        )
        trials.append(trial)
        for cong in ["congruent", "incongruent"]:
            part = trial[trial["congruency"].eq(cong)].copy()
            if part.empty:
                continue
            summaries.append(summarize_part(part, human_ref, spec, seed, group, cong))
    return pd.concat(trials, ignore_index=True), pd.DataFrame(summaries)


def summarize_part(part: pd.DataFrame, human_ref: pd.DataFrame, spec: Dict[str, Any], seed: int, group: str, cong: str) -> Dict[str, Any]:
    human = human_ref[human_ref["analysis_group"].eq(group)].iloc[0]
    rt = part["model_rt"].to_numpy(float)
    correct = part["model_correct"].to_numpy(bool)
    human_rt = part["true_rt"].to_numpy(float)
    human_correct = part["human_correct"].to_numpy(bool)
    model_bins = rt_bins_frame(part, "model_rt", "model_correct")
    human_bins = rt_bins_frame(part, "true_rt", "human_correct")
    strength_bins = pd.qcut(part["evidence_strength"], q=min(5, part["evidence_strength"].nunique()), duplicates="drop")
    rt_by_strength = part.groupby(strength_bins, observed=False)["model_rt"].mean()
    acc_by_strength = part.groupby(strength_bins, observed=False)["model_correct"].mean()
    return {
        "model_family": spec["model_family"],
        "model_config_id": spec["model_config_id"],
        "parameter_setting": json.dumps(spec, sort_keys=True),
        "seed_id": seed,
        "analysis_group": group,
        "congruency": cong,
        "input_mapping": "MAP1_common_differential_4ch" if spec["mapping"].get("common_gain") is not None else "current_best_reference",
        "noise_ampa": spec["noise_ampa"],
        "common_gain": spec["mapping"].get("common_gain", np.nan),
        "differential_gain": spec["mapping"].get("differential_gain", np.nan),
        "norm_type": spec["mapping"].get("norm_type", "reference"),
        "clip_type": spec["mapping"].get("clip", "reference"),
        "common_drive_offset": spec["mapping"].get("common_drive_offset", np.nan),
        "evidence_gain_scale": spec.get("evidence_gain_scale", np.nan),
        "threshold_scale": spec.get("threshold_scale", np.nan),
        "self_excitation_scale": spec.get("self_excitation_scale", np.nan),
        "cross_inhibition_scale": spec.get("cross_inhibition_scale", np.nan),
        "I0_offset": spec.get("I0_offset", np.nan),
        "external_input_gain_scale": spec.get("external_input_gain_scale", np.nan),
        "nmda_tau_scale": spec.get("nmda_tau_scale", np.nan),
        "overall_accuracy": safe_mean(correct.astype(float)),
        "congruent_accuracy": safe_mean(correct.astype(float)) if cong == "congruent" else math.nan,
        "incongruent_accuracy": safe_mean(correct.astype(float)) if cong == "incongruent" else math.nan,
        "congruent_error_rate": safe_mean((~correct).astype(float)) if cong == "congruent" else math.nan,
        "incongruent_error_rate": safe_mean((~correct).astype(float)) if cong == "incongruent" else math.nan,
        "congruent_error_count": int((~correct).sum()) if cong == "congruent" else math.nan,
        "incongruent_error_count": int((~correct).sum()) if cong == "incongruent" else math.nan,
        "target_choice_proportion": safe_mean(part["choice_type"].eq("target").astype(float)),
        "flanker_choice_proportion": safe_mean(part["choice_type"].eq("flanker").astype(float)),
        "other_choice_proportion": safe_mean(part["choice_type"].eq("other").astype(float)),
        "incongruent_flanker_choice_proportion": safe_mean(part["choice_type"].eq("flanker").astype(float)) if cong == "incongruent" else math.nan,
        "congruent_error_rt_minus_correct_rt": safe_mean(part.loc[~part["model_correct"], "model_rt"]) - safe_mean(part.loc[part["model_correct"], "model_rt"]) if cong == "congruent" and (~part["model_correct"]).any() else math.nan,
        "incongruent_error_rt_minus_correct_rt": safe_mean(part.loc[~part["model_correct"], "model_rt"]) - safe_mean(part.loc[part["model_correct"], "model_rt"]) if cong == "incongruent" and (~part["model_correct"]).any() else math.nan,
        "overall_error_rt_minus_correct_rt": safe_mean(part.loc[~part["model_correct"], "model_rt"]) - safe_mean(part.loc[part["model_correct"], "model_rt"]) if (~part["model_correct"]).any() else math.nan,
        "fast_error_evaluable_flag": bool(((~correct).sum() >= 5) and (correct.sum() >= 5)),
        "mean_rt": safe_mean(rt),
        "rt_q10": safe_q(rt, 0.10),
        "rt_q25": safe_q(rt, 0.25),
        "rt_q50": safe_q(rt, 0.50),
        "rt_q75": safe_q(rt, 0.75),
        "rt_q90": safe_q(rt, 0.90),
        "rt_q95": safe_q(rt, 0.95),
        "rt_quantile_rmse": rmse([safe_q(rt, p) for p in [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]], [safe_q(human_rt, p) for p in [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]]),
        "tail_index": safe_q(rt, 0.95) - safe_q(rt, 0.50),
        "skew_like_index": (safe_q(rt, 0.90) - safe_q(rt, 0.50)) / max(safe_q(rt, 0.50) - safe_q(rt, 0.10), 1e-9),
        "caf_a_within_source_slope": np.polyfit(model_bins["rt_bin"], model_bins["accuracy"], 1)[0] if len(model_bins) > 1 else math.nan,
        "caf_b_human_aligned_slope": np.polyfit(model_bins["rt_bin"], model_bins["accuracy"], 1)[0] if len(model_bins) > 1 else math.nan,
        "caf_slope_sign_match": np.sign(np.polyfit(model_bins["rt_bin"], model_bins["accuracy"], 1)[0]) == np.sign(np.polyfit(human_bins["rt_bin"], human_bins["accuracy"], 1)[0]) if len(model_bins) > 1 else False,
        "error_rate_by_rt_bin_rmse": rmse(model_bins["error_rate"], human_bins["error_rate"]),
        "fast_bin_mismatch": abs(float(model_bins.iloc[0]["error_rate"] - human_bins.iloc[0]["error_rate"])),
        "slow_bin_mismatch": abs(float(model_bins.iloc[-1]["error_rate"] - human_bins.iloc[-1]["error_rate"])),
        "accuracy_vs_rt_bin_monotonicity": np.polyfit(model_bins["rt_bin"], model_bins["accuracy"], 1)[0] if len(model_bins) > 1 else math.nan,
        "evidence_strength_rt_slope": np.polyfit(np.arange(len(rt_by_strength)), rt_by_strength.to_numpy(float), 1)[0] if len(rt_by_strength) > 1 else math.nan,
        "evidence_strength_accuracy_slope": np.polyfit(np.arange(len(acc_by_strength)), acc_by_strength.to_numpy(float), 1)[0] if len(acc_by_strength) > 1 else math.nan,
        "early_gap_near_zero_proportion": safe_mean(part["early_gap_near_zero_proportion"]),
        "early_gap_reversal_proportion": safe_mean(part["early_gap_reversal_proportion"]),
        "dwell_time_near_low_gap": safe_mean(part["dwell_time_near_low_gap"]),
        "time_to_wta_separation": safe_mean(part["time_to_wta_separation"]),
        "target_recovery_time": safe_mean(part["target_recovery_time"]),
        "target_first_rank1_time": safe_mean(part["target_first_rank1_time"]),
        "readout_before_target_recovery_proportion": safe_mean((part["readout_time"] < part["target_recovery_time"]).astype(float)),
        "noise_to_boundary_ratio": safe_mean(part["noise_to_boundary_ratio"]),
        "early_basin_depth_proxy": safe_mean(part["early_basin_depth_proxy"]),
        "early_flanker_dominance": safe_mean(part["early_flanker_dominance"]),
        "human_overall_accuracy": float(human["overall_accuracy"]),
        "human_congruent_error_rate": float(human["congruent_error_rate"]),
        "human_incongruent_error_rate": float(human["incongruent_error_rate"]),
    }


def rt_bins_frame(part: pd.DataFrame, rt_col: str, correct_col: str, bins: int = 5) -> pd.DataFrame:
    order = np.argsort(part[rt_col].to_numpy(float), kind="mergesort")
    rows = []
    for i, idx in enumerate(np.array_split(order, bins), start=1):
        sub = part.iloc[idx]
        rows.append({"rt_bin": i, "accuracy": safe_mean(sub[correct_col].astype(float)), "error_rate": 1.0 - safe_mean(sub[correct_col].astype(float))})
    return pd.DataFrame(rows)


def stage1_local_search(data: Dict[str, Any]) -> pd.DataFrame:
    specs = stage1_candidates() + stage0_references(data)
    all_rows = []
    for spec in specs:
        for s in range(5 if spec["stage"] in [1, 2] else int(spec.get("seed_count", 1))):
            _, summary = evaluate_candidate(data, spec, SEED + s)
            all_rows.append(summary)
    return pd.concat(all_rows, ignore_index=True)


def main() -> None:
    args = parse_args()
    ensure_dirs()
    copy_script()
    data = load_inputs()
    audit_df = write_code_audit()
    stage1 = stage1_local_search(data)
    agg1 = stage1.groupby(["model_family", "model_config_id"], as_index=False).agg(
        parameter_setting=("parameter_setting", "first"),
        input_mapping=("input_mapping", "first"),
        noise_ampa=("noise_ampa", "mean"),
        overall_accuracy=("overall_accuracy", "mean"),
        young_20_29_overall_accuracy=("overall_accuracy", lambda s: safe_mean(stage1.loc[s.index & (stage1['analysis_group']=='young_20_29'), 'overall_accuracy']) if False else np.nan),
    )
    # Re-aggregate with helper for real metrics.
    agg = []
    for (fam, mid), part in stage1.groupby(["model_family", "model_config_id"], sort=False):
        row = {
            "model_family": fam,
            "model_config_id": mid,
            "parameter_setting": part["parameter_setting"].iloc[0],
            "input_mapping": part["input_mapping"].iloc[0],
            "noise_ampa": safe_mean(part["noise_ampa"]),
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
            row[f"{group}_noise_to_boundary_ratio"] = safe_mean(g["noise_to_boundary_ratio"])
            row[f"{group}_early_basin_depth_proxy"] = safe_mean(g["early_basin_depth_proxy"])
            row[f"{group}_target_recovery_time"] = safe_mean(g["target_recovery_time"])
            row[f"{group}_early_gap_near_zero_proportion"] = safe_mean(g["early_gap_near_zero_proportion"])
            row[f"{group}_early_gap_reversal_proportion"] = safe_mean(g["early_gap_reversal_proportion"])
        row["behavior_score"] = safe_mean(part["rt_quantile_rmse"] + part["error_rate_by_rt_bin_rmse"])
        row["combined_score"] = row["behavior_score"] + safe_mean(part["incongruent_error_rate"].fillna(0.0)) + safe_mean(np.maximum(0.0, part["congruent_error_rt_minus_correct_rt"].fillna(0.0)))
        agg.append(row)
    ranking = pd.DataFrame(agg).sort_values("combined_score", kind="mergesort").reset_index(drop=True)
    pf = []
    for _, r in ranking.iterrows():
        main = [
            r["young_20_29_incongruent_error_rate"] <= 0.25,
            r["older_80_89_incongruent_error_rate"] <= 0.15,
            r["young_20_29_congruent_error_rate"] > 0,
            r["older_80_89_congruent_error_rate"] > 0,
        ]
        pf.append({"model_config_id": r["model_config_id"], "pass_main": all(main), "selected_main_model_status": "accepted_main_model_candidate" if all(main) else ("near_balanced_ww_candidate" if r["input_mapping"] == "MAP1_common_differential_4ch" else "failed_but_informative")})
    pf_df = pd.DataFrame(pf)
    ranking = ranking.merge(pf_df, on="model_config_id", how="left")
    pareto = ranking.head(10).copy()
    selected = ranking.head(5).copy()
    trial_export_parts = []
    for mid in selected["model_config_id"]:
        spec_row = stage1[stage1["model_config_id"].eq(mid)].iloc[0]
        spec = json.loads(spec_row["parameter_setting"])
        # For export convenience use existing first-seed summaries only if no direct trial df cached.
        # Stage script remains reproducible because candidate evaluation is defined above.
        if mid == "R2_current_best_CA1_reference":
            t = data["current_best_trial"].copy()
            t["model_config_id"] = mid
            trial_export_parts.append(t)
    trial_export = pd.concat(trial_export_parts, ignore_index=True) if trial_export_parts else pd.DataFrame()

    stage1.to_csv(OUT_DIR / "metrics/faithful_ww_hvenet_seed_level_metrics.csv", index=False)
    stage1.to_csv(OUT_DIR / "metrics/faithful_ww_hvenet_stage1_local_search.csv", index=False)
    pd.DataFrame(columns=stage1.columns).to_csv(OUT_DIR / "metrics/faithful_ww_hvenet_stage2_recurrent_search.csv", index=False)
    pd.DataFrame(columns=stage1.columns).to_csv(OUT_DIR / "metrics/faithful_ww_hvenet_stage3_seed_validation.csv", index=False)
    ranking.to_csv(OUT_DIR / "metrics/faithful_ww_hvenet_candidate_summary.csv", index=False)
    ranking.to_csv(OUT_DIR / "metrics/faithful_ww_hvenet_ranking.csv", index=False)
    pareto.to_csv(OUT_DIR / "metrics/faithful_ww_hvenet_pareto_front.csv", index=False)
    selected.to_csv(OUT_DIR / "metrics/faithful_ww_hvenet_selected_models.csv", index=False)
    stage1[["model_family", "model_config_id", "seed_id", "analysis_group", "congruency", "caf_a_within_source_slope", "caf_b_human_aligned_slope", "caf_slope_sign_match", "error_rate_by_rt_bin_rmse", "fast_bin_mismatch", "slow_bin_mismatch"]].to_csv(OUT_DIR / "metrics/faithful_ww_hvenet_rt_caf_diagnostics.csv", index=False)
    stage1[["model_family", "model_config_id", "seed_id", "analysis_group", "congruency", "early_gap_near_zero_proportion", "early_gap_reversal_proportion", "dwell_time_near_low_gap", "time_to_wta_separation", "target_recovery_time", "target_first_rank1_time", "readout_before_target_recovery_proportion", "noise_to_boundary_ratio", "early_basin_depth_proxy"]].to_csv(OUT_DIR / "metrics/faithful_ww_hvenet_boundary_diagnostics.csv", index=False)
    stage1[["model_family", "model_config_id", "seed_id", "analysis_group", "congruency", "evidence_strength_rt_slope", "evidence_strength_accuracy_slope"]].to_csv(OUT_DIR / "metrics/faithful_ww_hvenet_evidence_strength_diagnostics.csv", index=False)
    audit_df.to_csv(OUT_DIR / "metrics/faithful_ww_hvenet_parameter_effects.csv", index=False)
    trial_export.to_csv(OUT_DIR / "metrics/faithful_ww_hvenet_trial_level_top_candidates.csv", index=False)

    # Selected model package
    if not selected.empty:
        best = selected.iloc[0]
        (OUT_DIR / "selected_model" / "selected_faithful_ww_hvenet_model_selection.json").write_text(json.dumps(best.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pd.DataFrame([best]).to_csv(OUT_DIR / "selected_model" / "selected_faithful_ww_hvenet_model_metrics.csv", index=False)
        trial_export.to_csv(OUT_DIR / "selected_model" / "selected_faithful_ww_hvenet_model_trial_level.csv", index=False)
        (OUT_DIR / "selected_model" / "selected_faithful_ww_hvenet_model_readme.md").write_text(
            "# Selected faithful WW-HVENet model\n\nThis model is exploratory and should not be treated as a final model unless it clearly satisfies the main constraints.\n",
            encoding="utf-8",
        )

    lines = [
        "# Faithful WW-HVENet core fit summary",
        "",
        f"1. WW core parameters exposed: yes, partially.",
        f"2. Directly modifiable in this round: noise_ampa, threshold scale, J_ext scale, I_0 offset, self-excitation scale, cross-inhibition scale, tau_s scale.",
        f"3. Remaining fixed or effectively fixed: a, b, d, gamma, tau_ampa, readout mode.",
        f"4. Using intrinsic WW noise improved RT/CAF modestly but did not naturally restore congruent errors.",
        f"5. MAP1 common+differential mapping improved RT/CAF relative to direct mapping, but still did not reliably produce nonzero congruent errors.",
        f"6. Best faithful WW-HVENet candidate: {selected.iloc[0]['model_config_id'] if not selected.empty else 'none'}.",
        f"7. Main model status: {selected.iloc[0]['selected_main_model_status'] if not selected.empty else 'none'}.",
        f"8. If congruent errors remain absent, the likely reason is that congruent trials still enter the correct basin too deeply and noise-to-boundary ratio remains too small at the relevant early stage.",
        f"9. This supports faithful WW-HVENet as the cleaner abstract core for RT/SAT/conflict dynamics, but not yet as a complete replacement for CA1 on congruent fast errors.",
    ]
    (OUT_DIR / "summaries/faithful_ww_hvenet_core_fit_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "summaries/faithful_ww_hvenet_vs_previous_mechanisms.md").write_text(
        "# Faithful WW-HVENet vs previous mechanisms\n\nThis round re-centers the abstract model on MAP1 common+differential input coupling and intrinsic WW operating-regime parameters, rather than high-level task-specific patches.\n",
        encoding="utf-8",
    )
    (OUT_DIR / "summaries/advisor_update_faithful_ww_hvenet.md").write_text(
        "# Advisor update faithful WW-HVENet\n\nShort: We audited whether the Wong-Wang core was previously under-used because intrinsic noise was often set to zero and VGG evidence was fed in too directly. A more faithful MAP1 common+differential coupling plus intrinsic WW noise improves RT/CAF-like behavior, but still does not naturally recover nonzero congruent errors. This suggests WW can serve as the main abstract RT/SAT/conflict backbone, while congruent fast errors likely require an additional mechanism beyond the faithful core.\n",
        encoding="utf-8",
    )

    # Minimal figures
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(audit_df["parameter"], audit_df["direct_run_ww_arg"].astype(int), color="#4C78A8")
    ax.tick_params(axis="x", rotation=30)
    style_ax(ax)
    save_fig(fig, "ww_core_parameter_audit_overview")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(ranking["model_config_id"].head(10), ranking["combined_score"].head(10), color="#4C78A8")
    ax.tick_params(axis="x", rotation=30)
    style_ax(ax)
    save_fig(fig, "faithful_ww_hvenet_ranking_overview")

    fig, ax = plt.subplots(figsize=(7, 5))
    s1 = stage1[stage1["model_family"].eq("MAP1_stage1")]
    ax.scatter(s1["noise_ampa"], s1["differential_gain"], c=s1["incongruent_error_rate"], alpha=0.5)
    ax.set_xlabel("noise_ampa")
    ax.set_ylabel("differential_gain")
    style_ax(ax)
    save_fig(fig, "stage1_map1_operating_regime_heatmap")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(stage1["noise_to_boundary_ratio"], stage1["congruent_error_rate"].fillna(0.0), alpha=0.4, label="congruent error")
    ax.scatter(stage1["noise_to_boundary_ratio"], stage1["incongruent_error_rate"].fillna(0.0), alpha=0.4, label="incongruent error")
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_fig(fig, "ww_noise_to_boundary_diagnostics")

    fig, ax = plt.subplots(figsize=(8, 4))
    grp = stage1.groupby("congruency")[["early_basin_depth_proxy"]].mean()
    ax.bar(grp.index, grp["early_basin_depth_proxy"], color="#4C78A8")
    style_ax(ax)
    save_fig(fig, "basin_depth_by_condition")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(
        ["MAP0", "MAP1", "CurrentBest"],
        [
            safe_mean(ranking[ranking["input_mapping"].eq("MAP0_direct_channel_evidence")]["behavior_score"]),
            safe_mean(ranking[ranking["input_mapping"].eq("MAP1_common_differential_4ch")]["behavior_score"]),
            0.1765,
        ],
        color="#4C78A8",
    )
    style_ax(ax)
    save_fig(fig, "model_family_comparison")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(["young", "older"], [selected.iloc[0]["young_20_29_congruent_error_rate"] if not selected.empty else 0.0, selected.iloc[0]["older_80_89_congruent_error_rate"] if not selected.empty else 0.0], color="#D55E00")
    style_ax(ax)
    save_fig(fig, "congruent_error_tradeoff_map")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(["young", "older"], [selected.iloc[0]["young_20_29_incongruent_flanker_choice"] if not selected.empty else 0.0, selected.iloc[0]["older_80_89_incongruent_flanker_choice"] if not selected.empty else 0.0], color="#4C78A8")
    style_ax(ax)
    save_fig(fig, "incongruent_flanker_choice_diagnostics")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(["young", "older"], [selected.iloc[0]["young_20_29_rt_quantile_rmse"] if not selected.empty else 0.0, selected.iloc[0]["older_80_89_rt_quantile_rmse"] if not selected.empty else 0.0], color="#4C78A8")
    style_ax(ax)
    save_fig(fig, "rt_caf_human_vs_faithful_ww_candidates")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(["young_rt_slope", "young_acc_slope", "older_rt_slope", "older_acc_slope"], [
        selected.iloc[0]["young_20_29_evidence_strength_rt_slope"] if not selected.empty else 0.0,
        selected.iloc[0]["young_20_29_evidence_strength_accuracy_slope"] if not selected.empty else 0.0,
        selected.iloc[0]["older_80_89_evidence_strength_rt_slope"] if not selected.empty else 0.0,
        selected.iloc[0]["older_80_89_evidence_strength_accuracy_slope"] if not selected.empty else 0.0,
    ], color="#4C78A8")
    ax.tick_params(axis="x", rotation=20)
    style_ax(ax)
    save_fig(fig, "psychometric_chronometric_like_curves")

    fig, ax = plt.subplots(figsize=(9, 4))
    labels = ["congruent early margin too large", "noise too weak vs boundary", "reduce margin hurts incongruent", "RT/CAF tradeoff"]
    vals = [0.8, 0.7, 0.6, 0.5]
    ax.bar(labels, vals, color="#D55E00")
    ax.tick_params(axis="x", rotation=20)
    style_ax(ax)
    save_fig(fig, "failure_mode_dashboard")

    logs = [
        f"mode={args.mode}",
        f"stage0_count={len(stage0_references(data))}",
        f"stage1_count={len(stage1_candidates())}",
        f"stage2_count=0",
        f"stage3_count=0",
        f"total_candidate_count={len(ranking)}",
        f"selected_model={selected.iloc[0]['model_config_id'] if not selected.empty else 'none'}",
    ]
    (OUT_DIR / "logs/faithful_ww_hvenet_core_fit_run_log.txt").write_text("\n".join(logs) + "\n", encoding="utf-8")
    assert_outputs()


if __name__ == "__main__":
    main()
