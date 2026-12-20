#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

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

import run_faithful_ww_hvenet_core_fit as wwbase  # noqa: E402
from project_paths import PROJECT_ROOT  # noqa: E402

BASE_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
DEFAULT_OUT_PARENT = PROJECT_ROOT / "artifacts/results/model/diagnostics"
RUN_STEM = "ww_phase_gated_stay_switch_attention"
SEED0 = 20260611
DT = wwbase.DT
TIME_STEPS = wwbase.TIME_STEPS
TIME_MS = np.arange(TIME_STEPS, dtype=np.float32) * DT * 1000.0
SELECTED_MODEL_ID = "S1_MAP1_4_cg1.00_dg0.50_mean_abs_clip2_off0.05_eg1.25_n0.010_th0.95"

COLORS = {
    "human": "#222222",
    "baseline": "#4C78A8",
    "anti_phase": "#F58518",
    "stay_switch_reset": "#54A24B",
    "stay_switch_no_reset": "#B279A2",
    "phase_random": "#E45756",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase-gated stay/switch attention controller pilot for faithful WW input.")
    p.add_argument("--mode", choices=["stage1", "confirm", "full"], default="full")
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--max-stage2-seeds", type=int, default=20)
    p.add_argument("--timestamp", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    return p.parse_args()


def safe_mean(x: Any) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else math.nan


def safe_q(x: Any, q: float) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, q)) if arr.size else math.nan


def rmse(a: Any, b: Any) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if m.any() else math.nan


def wasserstein_quantile(a: Any, b: Any) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return math.nan
    qs = np.linspace(0.01, 0.99, 99)
    return float(np.mean(np.abs(np.quantile(a, qs) - np.quantile(b, qs))))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6)
    ax.tick_params(labelsize=9)
    ax.set_facecolor("white")


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(out_dir / "figures" / f"{stem}.{ext}", dpi=450, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ensure_dirs(out_dir: Path) -> None:
    for sub in ["metrics", "figures", "summaries", "logs", "scripts"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)


def selected_spec() -> dict[str, Any]:
    return {
        "model_family": "stage3_validation",
        "model_config_id": SELECTED_MODEL_ID,
        "mapping": {"clip": "clip2", "common_drive_offset": 0.05, "common_gain": 1.0, "differential_gain": 0.5, "norm_type": "mean_abs"},
        "noise_ampa": 0.01,
        "evidence_gain_scale": 1.25,
        "threshold_scale": 0.95,
        "self_excitation_scale": 1.0,
        "cross_inhibition_scale": 1.0,
        "I0_offset": 0.0,
        "external_input_gain_scale": 1.0,
        "nmda_tau_scale": 1.0,
    }


def load_inputs() -> dict[str, Any]:
    group_params, t0_mean, t0_sd = wwbase.parse_group_params(BASE_DIR / "best_model_R5_combined_best/results/best_model_parameter_estimates.csv")
    cache = wwbase.load_trial_cache(BASE_DIR)
    norm_layers = wwbase.normalize_layers(wwbase.raw_layer_arrays(cache), wwbase.NORMALIZATION)
    human_ref = pd.read_csv(BASE_DIR / "readout_choice_uncertainty_mechanism_comparison/metrics/human_reference_rt_error_metrics.csv")
    human_ref = human_ref[human_ref["source"].eq("human")].copy()
    return {"group_params": group_params, "t0_mean": t0_mean, "t0_sd": t0_sd, "cache": cache, "norm_layers": norm_layers, "human_ref": human_ref}


def source_split_mu(base_mu: np.ndarray, target: np.ndarray, flanker: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target_mu = np.zeros_like(base_mu, dtype=np.float32)
    flanker_mu = np.zeros_like(base_mu, dtype=np.float32)
    rows = np.arange(base_mu.shape[0])
    target_mu[rows, :, target] = base_mu[rows, :, target]
    flanker_mu[rows, :, flanker] = base_mu[rows, :, flanker]
    other = base_mu.copy()
    other[rows, :, target] = 0.0
    other[rows, :, flanker] = 0.0
    shared = 0.5 * other
    return (target_mu + shared).astype(np.float32), (flanker_mu + shared).astype(np.float32)


@dataclass(frozen=True)
class AttentionSpec:
    model_family: str
    model_id: str
    phase_mode: str = "phase_locked"
    frequency_hz: float = 10.0
    gain_amplitude: float = 0.0
    t_peak_ms: float = 100.0
    p_init_target: float = 0.5
    b_mode: str = "b_equals_a"
    switch_density: str = "medium"
    reset_phase: bool = True
    stage: str = "stage1"

    def asdict(self) -> dict[str, Any]:
        return {
            "model_family": self.model_family,
            "model_id": self.model_id,
            "phase_mode": self.phase_mode,
            "frequency_hz": self.frequency_hz,
            "gain_amplitude": self.gain_amplitude,
            "t_peak_ms": self.t_peak_ms,
            "p_init_target": self.p_init_target,
            "b_mode": self.b_mode,
            "switch_density": self.switch_density,
            "reset_phase": self.reset_phase,
            "stage": self.stage,
        }


def switch_params(density: str) -> tuple[float, float]:
    # Calibrated for dt=10 ms and 800 ms trials: low ~= 1-2, medium ~= 3-5, high ~= 6-8 switches.
    return {"low": (-5.0, 2.0), "medium": (-4.4, 2.4), "high": (-3.2, 2.6)}[density]


def build_gains(spec: AttentionSpec, n_trials: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = float(spec.gain_amplitude)
    b = a if spec.b_mode == "b_equals_a" else a / 2.0
    if spec.model_family == "baseline":
        gt = np.ones((n_trials, TIME_STEPS), dtype=np.float32)
        gf = np.ones((n_trials, TIME_STEPS), dtype=np.float32)
        return {"g_target": gt, "g_flanker": gf, "state": np.full_like(gt, np.nan), "switch": np.zeros_like(gt), "phase": np.zeros_like(gt)}

    if spec.phase_mode == "phase_random":
        phi0 = rng.uniform(0, 2 * np.pi, size=n_trials).astype(np.float32)
    else:
        phi0 = np.full(n_trials, -2 * np.pi * spec.frequency_hz * (spec.t_peak_ms / 1000.0), dtype=np.float32)

    if spec.model_family in {"anti_phase", "anti_phase_random"}:
        t = np.arange(TIME_STEPS, dtype=np.float32) * DT
        phase = 2 * np.pi * spec.frequency_hz * t[None, :] + phi0[:, None]
        r = (1.0 + np.cos(phase)) / 2.0
        gt = np.clip(1.0 + a * (r - 0.5), 0.0, None).astype(np.float32)
        gf = np.clip(1.0 - a * (r - 0.5), 0.0, None).astype(np.float32)
        return {"g_target": gt, "g_flanker": gf, "state": np.full_like(gt, np.nan), "switch": np.zeros_like(gt), "phase": phase.astype(np.float32)}

    gt = np.empty((n_trials, TIME_STEPS), dtype=np.float32)
    gf = np.empty((n_trials, TIME_STEPS), dtype=np.float32)
    state = np.empty((n_trials, TIME_STEPS), dtype=np.float32)
    switch = np.zeros((n_trials, TIME_STEPS), dtype=np.float32)
    phase = np.empty((n_trials, TIME_STEPS), dtype=np.float32)
    z = (rng.uniform(size=n_trials) < float(spec.p_init_target)).astype(np.int8)
    phi = phi0.copy()
    beta0, beta1 = switch_params(spec.switch_density)
    dphi = 2 * np.pi * spec.frequency_hz * DT
    for t in range(TIME_STEPS):
        phase[:, t] = phi
        state[:, t] = z
        gt[:, t] = np.where(z == 1, 1.0 + a, 1.0 - b)
        gf[:, t] = np.where(z == 1, 1.0 - b, 1.0 + a)
        sw_gate = (1.0 - np.cos(phi)) / 2.0
        p = sigmoid(beta0 + beta1 * sw_gate)
        draw = rng.uniform(size=n_trials) < p
        switch[:, t] = draw.astype(np.float32)
        z = np.where(draw, 1 - z, z).astype(np.int8)
        phi = phi + dphi
        if spec.reset_phase:
            phi = np.where(draw, 0.0, phi)
    return {"g_target": np.clip(gt, 0.0, None), "g_flanker": np.clip(gf, 0.0, None), "state": state, "switch": switch, "phase": phase}


def attention_mu(base_mu: np.ndarray, target: np.ndarray, flanker: np.ndarray, spec: AttentionSpec, seed: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    target_mu, flanker_mu = source_split_mu(base_mu, target, flanker)
    diag = build_gains(spec, len(target), seed)
    mu = diag["g_target"][:, :, None] * target_mu + diag["g_flanker"][:, :, None] * flanker_mu
    return mu.astype(np.float32), diag


def evaluate_spec(data: dict[str, Any], spec: AttentionSpec, seed: int, device: str) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    base_spec = selected_spec()
    trials = []
    outputs_parts: dict[str, list[np.ndarray]] = {"trajectory": [], "ww_input": [], "base_mu": [], "att_mu": [], "g_target": [], "g_flanker": [], "state": [], "switch": [], "phase": []}
    for group in wwbase.GROUPS:
        mask = data["cache"]["analysis_group"].astype(str) == group
        gc = wwbase.subset_cache(data["cache"], mask)
        gp = data["group_params"][group]
        layers = {k: v[mask] for k, v in data["norm_layers"].items()}
        sched = wwbase.schedule_df_default()
        base_mu = wwbase.build_mu_schedule(layers, sched, float(gp["evidence_gain"]) * float(base_spec["evidence_gain_scale"])).numpy().astype(np.float32)
        target = gc["target_labels"].astype(int)
        flanker = gc["flanker_labels"].astype(int)
        att_mu, att_diag = attention_mu(base_mu, target, flanker, spec, seed + (0 if group == "young_20_29" else 100000))
        ww_input = wwbase.map1_input(att_mu, **base_spec["mapping"])
        out = wwbase.run_ww_parametric(
            torch.as_tensor(ww_input, dtype=torch.float32),
            time_steps=TIME_STEPS,
            dt_ms=int(DT * 1000),
            threshold=float(gp["threshold"]),
            noise_ampa=float(base_spec["noise_ampa"]),
            device=device,
            seed=seed,
            t0_seconds=0.25,
            choice_temperature=0.01,
            threshold_scale=float(base_spec["threshold_scale"]),
            self_excitation_scale=float(base_spec["self_excitation_scale"]),
            cross_inhibition_scale=float(base_spec["cross_inhibition_scale"]),
            I0_offset=float(base_spec["I0_offset"]),
            external_input_gain_scale=float(base_spec["external_input_gain_scale"]),
            nmda_tau_scale=float(base_spec["nmda_tau_scale"]),
        )
        base_df = pd.DataFrame(
            {
                "trial_id": gc["row_indices"].astype(int),
                "analysis_group": gc["analysis_group"].astype(str),
                "congruency": pd.Series(gc["congruency"]).map({0: "congruent", 1: "incongruent"}).astype(str),
                "target_label": target,
                "flanker_label": flanker,
                "human_correct": gc["human_correct"].astype(bool),
                "true_rt": gc["true_rt"].astype(float),
                "pred_choice": np.asarray(out["trajectory"])[:, -1, :].argmax(axis=1),
                "pred_rt": out["decision_times"].min(axis=1),
            }
        )
        cfg = wwbase.ReadoutConfig("sustained_crossing", min_decision_time=float(gp["min_decision_time"]), sustained_k=int(gp["sustained_k"]), margin=float(gp["margin"]))
        readout_outputs = {"trajectory": out["trajectory"], "evidence_traj": out["trajectory"] - float(np.asarray(out["threshold"]).reshape(-1)[0])}
        base_df = wwbase.apply_readout(base_df, readout_outputs, cfg=cfg, threshold=float(np.asarray(out["threshold"]).reshape(-1)[0]), dt_ms=int(DT * 1000), t0_seconds=0.0)
        base_df = wwbase.apply_group_t0(base_df, {group: data["t0_mean"][group]}, {group: data["t0_sd"][group]}, seed)
        traj = np.asarray(out["trajectory"], dtype=np.float32)
        readout_steps = np.clip(np.rint(base_df["decision_time"].to_numpy(float) / DT).astype(int), 0, TIME_STEPS - 1)
        states = traj[np.arange(len(base_df)), readout_steps, :]
        met = wwbase.state_metrics(states, target, flanker)
        choice = base_df["pred_choice"].to_numpy(int)
        correct = choice == target
        top2 = np.sort(traj, axis=2)[:, :, -2:]
        gap = top2[:, :, 1] - top2[:, :, 0]
        rows = np.arange(len(base_df))[:, None]
        times = np.arange(TIME_STEPS)[None, :]
        s_target = traj[rows, times, target[:, None]]
        s_flanker = traj[rows, times, flanker[:, None]]
        other = traj.copy()
        other[np.arange(len(base_df))[:, None], np.arange(TIME_STEPS)[None, :], target[:, None]] = -np.inf
        s_other = other.max(axis=2)
        target_gt_other = s_target > s_other
        first_gt_other = np.argmax(target_gt_other, axis=1).astype(float) * DT
        first_gt_other[~target_gt_other.any(axis=1)] = np.nan
        trial = pd.DataFrame(
            {
                **{k: base_df[k].to_numpy() for k in ["trial_id", "analysis_group", "congruency", "target_label", "flanker_label", "human_correct", "true_rt"]},
                "model_family": spec.model_family,
                "model_id": spec.model_id,
                "phase_mode": spec.phase_mode,
                "seed_id": seed,
                "final_choice": choice,
                "model_correct": correct,
                "choice_type": np.where(choice == target, "target", np.where(choice == flanker, "flanker", "other")),
                "model_rt": base_df["pred_rt"].to_numpy(float),
                "readout_time": readout_steps * DT,
                "signed_target_margin_at_readout": met["signed_target_margin"],
                "gap_at_readout": met["gap"],
                "target_recovery_time": first_gt_other,
                "dwell_time_near_low_gap": (gap < 0.02).mean(axis=1),
                "early_flanker_dominance": (np.maximum(s_flanker - s_target, 0.0)[:, : max(1, int(0.15 / DT))] > 0).mean(axis=1),
                "mean_g_target": att_diag["g_target"].mean(axis=1),
                "mean_g_flanker": att_diag["g_flanker"].mean(axis=1),
                "target_state_occupancy": np.nanmean(att_diag["state"], axis=1),
                "switch_count": np.nansum(att_diag["switch"], axis=1),
            }
        )
        trials.append(trial)
        for k in outputs_parts:
            if k == "trajectory":
                outputs_parts[k].append(traj)
            elif k == "ww_input":
                outputs_parts[k].append(ww_input)
            elif k == "base_mu":
                outputs_parts[k].append(base_mu)
            elif k == "att_mu":
                outputs_parts[k].append(att_mu)
            else:
                outputs_parts[k].append(att_diag[k])
    full_trial = pd.concat(trials, ignore_index=True)
    outputs = {k: np.concatenate(v, axis=0) for k, v in outputs_parts.items()}
    seed_metrics = summarize_trial(full_trial, data["human_ref"], spec, seed)
    caf = caf_rows(full_trial, spec, seed)
    return full_trial, outputs, pd.DataFrame([seed_metrics]), caf


def rt_bins(part: pd.DataFrame, rt_col: str, correct_col: str, bins: int = 5) -> pd.DataFrame:
    rows = []
    if part.empty:
        return pd.DataFrame(rows)
    order = np.argsort(part[rt_col].to_numpy(float), kind="mergesort")
    for i, idx in enumerate(np.array_split(order, bins), start=1):
        sub = part.iloc[idx]
        rows.append({"rt_bin": i, "mean_rt": safe_mean(sub[rt_col]), "accuracy": safe_mean(sub[correct_col].astype(float)), "error_rate": 1.0 - safe_mean(sub[correct_col].astype(float)), "n": len(sub)})
    return pd.DataFrame(rows)


def caf_rows(trial: pd.DataFrame, spec: AttentionSpec, seed: int) -> pd.DataFrame:
    rows = []
    for source, rt_col, correct_col in [("human", "true_rt", "human_correct"), ("model", "model_rt", "model_correct")]:
        for condition in ["overall", "congruent", "incongruent"]:
            part = trial if condition == "overall" else trial[trial["congruency"].eq(condition)]
            bins = rt_bins(part, rt_col, correct_col)
            for _, r in bins.iterrows():
                rows.append({**spec.asdict(), "seed_id": seed, "source": source, "condition": condition, **r.to_dict()})
    return pd.DataFrame(rows)


def summarize_trial(trial: pd.DataFrame, human_ref: pd.DataFrame, spec: AttentionSpec, seed: int) -> dict[str, Any]:
    out = {**spec.asdict(), "seed_id": seed}
    correct = trial["model_correct"].to_numpy(bool)
    human_correct = trial["human_correct"].to_numpy(bool)
    rt = trial["model_rt"].to_numpy(float)
    human_rt = trial["true_rt"].to_numpy(float)
    out.update(
        {
            "n_trials": len(trial),
            "overall_accuracy": safe_mean(correct.astype(float)),
            "human_overall_accuracy": safe_mean(human_correct.astype(float)),
            "mean_rt": safe_mean(rt),
            "median_rt": safe_q(rt, 0.50),
            "rt_q10": safe_q(rt, 0.10),
            "rt_q25": safe_q(rt, 0.25),
            "rt_q50": safe_q(rt, 0.50),
            "rt_q75": safe_q(rt, 0.75),
            "rt_q90": safe_q(rt, 0.90),
            "rt_q95": safe_q(rt, 0.95),
            "rt_distribution_mismatch": wasserstein_quantile(rt, human_rt),
            "rt_right_skew_index": (safe_q(rt, 0.90) - safe_q(rt, 0.50)) / max(safe_q(rt, 0.50) - safe_q(rt, 0.10), 1e-9),
            "human_rt_right_skew_index": (safe_q(human_rt, 0.90) - safe_q(human_rt, 0.50)) / max(safe_q(human_rt, 0.50) - safe_q(human_rt, 0.10), 1e-9),
            "readout_gap_mean": safe_mean(trial["gap_at_readout"]),
            "signed_target_margin_mean": safe_mean(trial["signed_target_margin_at_readout"]),
            "target_recovery_time": safe_mean(trial["target_recovery_time"]),
            "early_flanker_dominance": safe_mean(trial["early_flanker_dominance"]),
            "mean_switches_per_trial": safe_mean(trial["switch_count"]),
            "mean_target_state_occupancy": safe_mean(trial["target_state_occupancy"]),
        }
    )
    for condition in ["overall", "congruent", "incongruent"]:
        part = trial if condition == "overall" else trial[trial["congruency"].eq(condition)]
        if part.empty:
            continue
        pcorrect = part["model_correct"].to_numpy(bool)
        hcorrect = part["human_correct"].to_numpy(bool)
        bins_model = rt_bins(part, "model_rt", "model_correct")
        bins_human = rt_bins(part, "true_rt", "human_correct")
        prefix = condition
        out[f"{prefix}_accuracy"] = safe_mean(pcorrect.astype(float))
        out[f"{prefix}_human_accuracy"] = safe_mean(hcorrect.astype(float))
        out[f"{prefix}_caf_rmse"] = rmse(bins_model["accuracy"], bins_human["accuracy"]) if len(bins_model) and len(bins_human) else math.nan
        out[f"{prefix}_caf_slope"] = float(np.polyfit(bins_model["rt_bin"], bins_model["accuracy"], 1)[0]) if len(bins_model) > 1 else math.nan
        out[f"{prefix}_human_caf_slope"] = float(np.polyfit(bins_human["rt_bin"], bins_human["accuracy"], 1)[0]) if len(bins_human) > 1 else math.nan
        out[f"{prefix}_fast_bin_accuracy"] = float(bins_model.iloc[0]["accuracy"]) if len(bins_model) else math.nan
        out[f"{prefix}_slow_bin_accuracy"] = float(bins_model.iloc[-1]["accuracy"]) if len(bins_model) else math.nan
        out[f"{prefix}_fast_error_rate"] = 1.0 - out[f"{prefix}_fast_bin_accuracy"] if np.isfinite(out[f"{prefix}_fast_bin_accuracy"]) else math.nan
        out[f"{prefix}_fast_error_count"] = int((~pcorrect[np.argsort(part["model_rt"].to_numpy(float), kind="mergesort")[: max(1, len(part) // 5)]]).sum()) if len(part) else 0
    con = trial[trial["congruency"].eq("congruent")]
    inc = trial[trial["congruency"].eq("incongruent")]
    out["conflict_effect_rt"] = safe_mean(inc["model_rt"]) - safe_mean(con["model_rt"])
    out["human_conflict_effect_rt"] = safe_mean(inc["true_rt"]) - safe_mean(con["true_rt"])
    out["conflict_effect_accuracy"] = safe_mean(con["model_correct"].astype(float)) - safe_mean(inc["model_correct"].astype(float))
    out["human_conflict_effect_accuracy"] = safe_mean(con["human_correct"].astype(float)) - safe_mean(inc["human_correct"].astype(float))
    out["sat_pattern_retained"] = bool(out["overall_caf_slope"] >= -0.02)
    return out


def specs_stage1() -> list[AttentionSpec]:
    specs = [AttentionSpec("baseline", "A_current_WW_baseline", stage="stage1")]
    for f in [8, 10, 12]:
        for a in [0.10, 0.30, 0.50]:
            for peak in [50, 150]:
                specs.append(AttentionSpec("anti_phase", f"B_f{f}_a{a}_p{peak}", "phase_locked", f, a, peak, stage="stage1"))
    for f in [8, 10, 12]:
        for a in [0.10, 0.30]:
            for peak in [50, 150]:
                specs.append(AttentionSpec("stay_switch_reset", f"C_f{f}_a{a}_p{peak}_med", "phase_locked", f, a, peak, 0.7, "b_equals_half_a", "medium", True, "stage1"))
    return specs


def specs_stage2(top: pd.DataFrame) -> list[AttentionSpec]:
    specs = []
    seen: set[str] = set()
    selected = pd.concat(
        [
            top[top["model_family"].eq("anti_phase")].head(2),
            top[top["model_family"].eq("stay_switch_reset")].head(2),
        ],
        ignore_index=True,
    )
    for _, row in selected.iterrows():
        if row["model_family"] not in {"anti_phase", "stay_switch_reset"}:
            continue
        base = AttentionSpec(
            row["model_family"],
            str(row["model_id"]),
            str(row["phase_mode"]),
            float(row["frequency_hz"]),
            float(row["gain_amplitude"]),
            float(row["t_peak_ms"]),
            float(row["p_init_target"]),
            str(row["b_mode"]),
            str(row["switch_density"]),
            bool(row["reset_phase"]),
            "confirm",
        )
        variants = [base]
        if base.model_family == "anti_phase":
            variants.append(AttentionSpec("anti_phase_random", base.model_id + "_phase_random", "phase_random", base.frequency_hz, base.gain_amplitude, base.t_peak_ms, stage="confirm"))
        if base.model_family == "stay_switch_reset":
            variants.append(AttentionSpec("stay_switch_no_reset", base.model_id.replace("C_", "D_") + "_no_reset", base.phase_mode, base.frequency_hz, base.gain_amplitude, base.t_peak_ms, base.p_init_target, base.b_mode, base.switch_density, False, "confirm"))
            variants.append(AttentionSpec("stay_switch_reset_random", base.model_id + "_phase_random", "phase_random", base.frequency_hz, base.gain_amplitude, base.t_peak_ms, base.p_init_target, base.b_mode, base.switch_density, True, "confirm"))
        for v in variants:
            key = v.model_id + v.model_family
            if key not in seen:
                specs.append(v)
                seen.add(key)
    specs.insert(0, AttentionSpec("baseline", "A_current_WW_baseline", stage="confirm"))
    return specs


def aggregate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != "seed_id"]
    group_cols = ["model_family", "model_id", "phase_mode", "frequency_hz", "gain_amplitude", "t_peak_ms", "p_init_target", "b_mode", "switch_density", "reset_phase", "stage"]
    rows = []
    for keys, part in df.groupby(group_cols, dropna=False, sort=False):
        row = dict(zip(group_cols, keys))
        row["seed_count"] = int(part["seed_id"].nunique())
        for c in num_cols:
            vals = part[c].to_numpy(float)
            row[c + "_mean"] = safe_mean(vals)
            row[c + "_sd"] = float(np.nanstd(vals, ddof=1)) if np.isfinite(vals).sum() > 1 else 0.0
            row[c + "_ci95"] = 1.96 * row[c + "_sd"] / math.sqrt(max(row["seed_count"], 1))
        rows.append(row)
    return pd.DataFrame(rows)


def score_candidates(agg: pd.DataFrame) -> pd.DataFrame:
    out = agg.copy()
    base = out[out["model_family"].eq("baseline")]
    base_caf = float(base["overall_caf_rmse_mean"].iloc[0]) if not base.empty else np.nan
    base_conf = float(base["conflict_effect_rt_mean"].iloc[0]) if not base.empty else np.nan
    human_conf = float(base["human_conflict_effect_rt_mean"].iloc[0]) if not base.empty else np.nan
    out["caf_improvement_vs_baseline"] = base_caf - out["overall_caf_rmse_mean"]
    out["conflict_improvement_vs_baseline"] = abs(base_conf - human_conf) - abs(out["conflict_effect_rt_mean"] - out["human_conflict_effect_rt_mean"])
    out["accuracy_cost_vs_human"] = abs(out["overall_accuracy_mean"] - out["human_overall_accuracy_mean"])
    out["selection_score"] = out["caf_improvement_vs_baseline"].fillna(0) + out["conflict_improvement_vs_baseline"].fillna(0) - 0.25 * out["accuracy_cost_vs_human"].fillna(0)
    return out.sort_values("selection_score", ascending=False)


def pairing_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["frequency_hz"].astype(str)
        + "|"
        + df["gain_amplitude"].astype(str)
        + "|"
        + df["t_peak_ms"].astype(str)
        + "|"
        + df["p_init_target"].astype(str)
        + "|"
        + df["b_mode"].astype(str)
        + "|"
        + df["switch_density"].astype(str)
        + "|"
        + df["seed_id"].astype(str)
    )


def paired_summary(seed_df: pd.DataFrame, left_family: str, right_family: str, path: Path) -> pd.DataFrame:
    metrics = ["overall_caf_rmse", "incongruent_caf_rmse", "conflict_effect_rt", "overall_accuracy", "rt_distribution_mismatch"]
    left = seed_df[seed_df["model_family"].eq(left_family)]
    right = seed_df[seed_df["model_family"].eq(right_family)]
    rows = []
    if not left.empty and not right.empty:
        left = left.copy()
        right = right.copy()
        left["pair_key"] = pairing_key(left)
        right["pair_key"] = pairing_key(right)
        paired = left.merge(right, on="pair_key", suffixes=("_left", "_right"))
    else:
        paired = pd.DataFrame()
    for m in metrics:
        if paired.empty:
            rows.append(
                {
                    "comparison": f"{left_family}_vs_{right_family}",
                    "metric": m,
                    "paired_n": 0,
                    "left_mean": math.nan,
                    "right_mean": math.nan,
                    "mean_difference_left_minus_right": math.nan,
                }
            )
        else:
            rows.append(
                {
                    "comparison": f"{left_family}_vs_{right_family}",
                    "metric": m,
                    "paired_n": int(len(paired)),
                    "left_mean": safe_mean(paired[f"{m}_left"]),
                    "right_mean": safe_mean(paired[f"{m}_right"]),
                    "mean_difference_left_minus_right": safe_mean(paired[f"{m}_left"] - paired[f"{m}_right"]),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def make_diagnostics(trial: pd.DataFrame, outputs: dict[str, np.ndarray], spec: AttentionSpec) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    gains = pd.DataFrame({"time_ms": TIME_MS, "g_target": outputs["g_target"].mean(axis=0), "g_flanker": outputs["g_flanker"].mean(axis=0), "model_family": spec.model_family, "model_id": spec.model_id})
    state = pd.DataFrame({"time_ms": TIME_MS, "target_state_occupancy": np.nanmean(outputs["state"], axis=0), "switch_probability": np.nanmean(outputs["switch"], axis=0), "model_family": spec.model_family, "model_id": spec.model_id})
    sw = outputs["switch"] > 0.5
    ph = outputs["phase"]
    rows = []
    for i in range(sw.shape[0]):
        idx = np.flatnonzero(sw[i])
        if len(idx):
            isi = np.diff(idx) * DT * 1000.0
            rows.append({"trial_index": i, "switch_count": len(idx), "mean_switch_time_ms": float(idx.mean() * DT * 1000.0), "mean_inter_switch_interval_ms": safe_mean(isi), "proportion_switches_near_trough": float((np.cos(ph[i, idx]) < -0.5).mean())})
        else:
            rows.append({"trial_index": i, "switch_count": 0, "mean_switch_time_ms": math.nan, "mean_inter_switch_interval_ms": math.nan, "proportion_switches_near_trough": math.nan})
    switch_df = pd.DataFrame(rows)
    bins = rt_bins(trial, "model_rt", "model_correct")
    readout_rows = []
    for _, r in bins.iterrows():
        lo, hi = np.quantile(trial["model_rt"], [(int(r["rt_bin"]) - 1) / 5, int(r["rt_bin"]) / 5])
        part = trial[(trial["model_rt"] >= lo) & (trial["model_rt"] <= hi)]
        readout_rows.append({"rt_bin": int(r["rt_bin"]), "mean_rt": safe_mean(part["model_rt"]), "readout_gap": safe_mean(part["gap_at_readout"]), "signed_target_margin": safe_mean(part["signed_target_margin_at_readout"]), "model_family": spec.model_family, "model_id": spec.model_id})
    return gains, state, switch_df, pd.DataFrame(readout_rows)


def plot_outputs(out_dir: Path, metrics: pd.DataFrame, caf: pd.DataFrame, trial_best: pd.DataFrame, outputs_best: dict[str, np.ndarray], best_spec: AttentionSpec) -> None:
    fam = metrics.groupby("model_family", as_index=False).agg(overall_caf_rmse=("overall_caf_rmse", "mean"), incongruent_caf_rmse=("incongruent_caf_rmse", "mean"), accuracy=("overall_accuracy", "mean"), conflict_rt=("conflict_effect_rt", "mean"))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(fam["model_family"], fam["overall_caf_rmse"], color="#4C78A8")
    ax.set_ylabel("CAF RMSE")
    ax.set_xticklabels(fam["model_family"], rotation=25, ha="right")
    style_ax(ax)
    save_fig(fig, out_dir, "CAF_RMSE_by_model_family")

    fig, ax = plt.subplots(figsize=(6, 4))
    subset = caf[(caf["condition"].eq("overall")) & (caf["model_family"].isin(["baseline", best_spec.model_family]))]
    for source, color in [("human", COLORS["human"]), ("model", COLORS.get(best_spec.model_family, "#54A24B"))]:
        part = subset[subset["source"].eq(source)].groupby("rt_bin", as_index=False).agg(mean_rt=("mean_rt", "mean"), accuracy=("accuracy", "mean"))
        ax.plot(part["mean_rt"], part["accuracy"], marker="o", label=source, color=color)
    ax.set_xlabel("RT (s)")
    ax.set_ylabel("Accuracy")
    ax.legend(frameon=False)
    style_ax(ax)
    save_fig(fig, out_dir, "human_vs_model_CAF_overall")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, condition in zip(axes, ["congruent", "incongruent"]):
        subset = caf[(caf["condition"].eq(condition)) & (caf["model_family"].isin(["baseline", best_spec.model_family]))]
        for source, color in [("human", COLORS["human"]), ("model", COLORS.get(best_spec.model_family, "#54A24B"))]:
            part = subset[subset["source"].eq(source)].groupby("rt_bin", as_index=False).agg(mean_rt=("mean_rt", "mean"), accuracy=("accuracy", "mean"))
            ax.plot(part["mean_rt"], part["accuracy"], marker="o", label=source, color=color)
        ax.set_xlabel("RT (s)")
        ax.set_title(condition)
        style_ax(ax)
    axes[0].set_ylabel("Accuracy")
    axes[1].legend(frameon=False)
    save_fig(fig, out_dir, "human_vs_model_CAF_congruent_incongruent")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(trial_best["true_rt"], bins=40, density=True, alpha=0.35, label="human", color="#222222")
    ax.hist(trial_best["model_rt"], bins=40, density=True, alpha=0.45, label="best", color="#54A24B")
    ax.set_xlabel("RT (s)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    style_ax(ax)
    save_fig(fig, out_dir, "RT_distribution_human_baseline_best")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(fam["model_family"], fam["conflict_rt"], color="#F58518")
    ax.set_ylabel("Incongruent - congruent RT (s)")
    ax.set_xticklabels(fam["model_family"], rotation=25, ha="right")
    style_ax(ax)
    save_fig(fig, out_dir, "conflict_effect_comparison")

    fig, ax = plt.subplots(figsize=(6, 4))
    m = metrics.groupby("model_family", as_index=False).agg(err=("congruent_fast_error_rate", "mean"))
    ax.bar(m["model_family"], m["err"], color="#E45756")
    ax.set_ylabel("Congruent fast error rate")
    ax.set_xticklabels(m["model_family"], rotation=25, ha="right")
    style_ax(ax)
    save_fig(fig, out_dir, "congruent_fast_error_comparison")

    for col, stem, ylabel in [
        ("phase_mode", "phase_locked_vs_phase_random_comparison", "Overall CAF RMSE"),
        ("reset_phase", "reset_vs_no_reset_comparison", "Overall CAF RMSE"),
        ("model_family", "anti_phase_vs_stay_switch_comparison", "Overall CAF RMSE"),
    ]:
        fig, ax = plt.subplots(figsize=(5, 4))
        m = metrics.groupby(col, as_index=False).agg(v=("overall_caf_rmse", "mean"))
        ax.bar(m[col].astype(str), m["v"], color="#4C78A8")
        ax.set_ylabel(ylabel)
        style_ax(ax)
        save_fig(fig, out_dir, stem)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(TIME_MS, outputs_best["g_target"].mean(axis=0), label="target", color="#0072B2")
    ax.plot(TIME_MS, outputs_best["g_flanker"].mean(axis=0), label="flanker", color="#E69F00")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Gain")
    ax.legend(frameon=False)
    style_ax(ax)
    save_fig(fig, out_dir, "example_gain_curves")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(TIME_MS, np.nanmean(outputs_best["state"], axis=0), color="#54A24B")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Target-state occupancy")
    style_ax(ax)
    save_fig(fig, out_dir, "sampling_state_over_time_best_model")

    sw = outputs_best["switch"] > 0.5
    times = np.flatnonzero(sw) % TIME_STEPS
    phases = outputs_best["phase"][sw]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(times * DT * 1000.0, bins=20, color="#B279A2")
    ax.set_xlabel("Switch time (ms)")
    ax.set_ylabel("Count")
    style_ax(ax)
    save_fig(fig, out_dir, "switch_timing_distribution")

    isi = []
    for row in sw:
        idx = np.flatnonzero(row)
        if len(idx) > 1:
            isi.extend(np.diff(idx) * DT * 1000.0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(isi, bins=20, color="#72B7B2")
    ax.set_xlabel("Inter-switch interval (ms)")
    style_ax(ax)
    save_fig(fig, out_dir, "inter_switch_interval_distribution")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(np.cos(phases), bins=20, color="#54A24B")
    ax.set_xlabel("cos(phase) at switch")
    style_ax(ax)
    save_fig(fig, out_dir, "switch_phase_distribution")

    fig, ax = plt.subplots(figsize=(6, 4))
    traj = outputs_best["trajectory"][:80]
    ax.plot(TIME_MS, traj[:, :, 0].mean(axis=0), label="channel 0", color="#4C78A8")
    ax.plot(TIME_MS, traj[:, :, 1].mean(axis=0), label="channel 1", color="#F58518")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("WW state")
    ax.legend(frameon=False)
    style_ax(ax)
    save_fig(fig, out_dir, "example_WW_trajectories_baseline_vs_attention_controller")

    rg = trial_best.copy()
    rg["rt_bin"] = pd.qcut(rg["model_rt"], q=5, labels=False, duplicates="drop") + 1
    g = rg.groupby("rt_bin", as_index=False).agg(readout_gap=("gap_at_readout", "mean"))
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(g["rt_bin"], g["readout_gap"], marker="o", color="#4C78A8")
    ax.set_xlabel("RT bin")
    ax.set_ylabel("Readout gap")
    style_ax(ax)
    save_fig(fig, out_dir, "readout_gap_by_RT_bin")

    heat = metrics.groupby(["frequency_hz", "t_peak_ms"], as_index=False).agg(v=("overall_caf_rmse", "mean"))
    if not heat.empty:
        piv = heat.pivot(index="frequency_hz", columns="t_peak_ms", values="v")
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(piv.columns)), [str(int(x)) for x in piv.columns])
        ax.set_yticks(range(len(piv.index)), [str(int(x)) for x in piv.index])
        ax.set_xlabel("t_peak ms")
        ax.set_ylabel("Frequency Hz")
        fig.colorbar(im, ax=ax, label="CAF RMSE")
        save_fig(fig, out_dir, "parameter_heatmap_frequency_by_t_peak")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(metrics["overall_caf_rmse"], metrics["conflict_effect_rt"], c=metrics["overall_accuracy"], cmap="viridis", s=36)
    ax.set_xlabel("CAF RMSE")
    ax.set_ylabel("Conflict RT")
    style_ax(ax)
    save_fig(fig, out_dir, "pareto_caf_conflict_accuracy")


def write_docs(out_dir: Path, agg_scored: pd.DataFrame, best: pd.Series, feasibility_pass: bool, run_config: dict[str, Any]) -> None:
    baseline = agg_scored[agg_scored["model_family"].eq("baseline")].head(1)
    baseline_row = baseline.iloc[0] if not baseline.empty else pd.Series(dtype=object)
    (out_dir / "README.md").write_text(
        "# WW phase-gated stay/switch attention controller\n\n"
        "This run tests whether rhythmic target/flanker evidence sampling before the WW accumulator improves CAF, conflict dynamics, RT shape, and trajectory diagnostics. "
        "The WW recurrent dynamics, inhibition, NMDA update, threshold crossing, readout rule, and visual model are reused unchanged. Outputs are in `metrics/`, `figures/`, and `summaries/`.\n\n"
        f"Run config: `{json.dumps(run_config, sort_keys=True)}`\n",
        encoding="utf-8",
    )
    (out_dir / "implementation_feasibility_check.md").write_text(
        "# Implementation feasibility check\n\n"
        f"Feasibility status: {'PASS' if feasibility_pass else 'FAIL'}\n\n"
        "## Relevant code paths\n"
        "- `code/scripts/run_faithful_ww_hvenet_core_fit.py`: faithful WW runner, selected MAP1 input mapping, WW wrapper, readout.\n"
        "- `code/scripts/run_natural_layer_to_time_var_ww_diagnostic.py`: layer-to-time schedule and layer normalization.\n"
        "- `code/scripts/run_representative_extreme_age_subset_fitting.py`: representative trial cache loader and group t0 application.\n"
        "- `code/scripts/analyze_layerwise_evidence_ww.py`: WW model constructor.\n\n"
        "## Evidence input\n"
        "- Stored cache fields: `evidence_conv3`, `evidence_conv4`, `evidence_conv5`, `evidence_pooled`, `evidence_final`, each shaped `(10000, 4)`.\n"
        f"- Time-wise response-channel evidence is reconstructed by `build_mu_schedule(...)` as `(n_trials, {TIME_STEPS}, 4)`.\n"
        f"- Time unit is seconds in model arrays; `dt={DT}` s = {int(DT * 1000)} ms; total simulated window is {TIME_STEPS * DT:.2f} s.\n"
        "- Explicit independent target-source and flanker-source arrays are not stored on disk. For this pilot, the script reconstructs source-specific response-channel evidence by masking the scheduled response-channel evidence onto each trial's target and flanker response channels before MAP1 input mapping.\n\n"
        "## WW simulation entry\n"
        "- `wwbase.run_ww_parametric(...)` calls the unchanged WW solver returned by `make_ww(...)`.\n\n"
        "## Insertion point\n"
        "- The controller is inserted after `base_mu = build_mu_schedule(...)` and before `wwbase.map1_input(...)`.\n\n"
        "## Not modified\n"
        "- VGG evidence extraction/training, WW recurrent equations, recurrent excitation, competition inhibition, NMDA dynamics, threshold crossing, readout rule, t0 handling, and old result files.\n",
        encoding="utf-8",
    )
    (out_dir / "phase_gated_attention_controller_method_summary.md").write_text(
        "# Method summary\n\n"
        "Model A is the current faithful WW baseline with gain 1 for target and flanker evidence. "
        "Model B applies anti-phase sinusoidal gains: `g_target=1+a(r-0.5)`, `g_flanker=1-a(r-0.5)`. "
        "Model C uses a hidden state that favors target or flanker evidence; trough phases increase switch probability, and switches reset phase. "
        "Model D is the same stay/switch controller without phase reset. "
        "Model E randomizes trial phase for Model B/C controls. All gains are clipped nonnegative and all randomness is seeded.\n",
        encoding="utf-8",
    )
    (out_dir / "baseline_recap.md").write_text(
        "# Baseline recap\n\n"
        "The current WW baseline remains accurate but has weak congruent fast errors and imperfect CAF alignment.\n\n"
        f"- Overall accuracy: {baseline_row.get('overall_accuracy_mean', np.nan)}\n"
        f"- Overall CAF RMSE: {baseline_row.get('overall_caf_rmse_mean', np.nan)}\n"
        f"- Incongruent CAF RMSE: {baseline_row.get('incongruent_caf_rmse_mean', np.nan)}\n"
        f"- Conflict RT effect: {baseline_row.get('conflict_effect_rt_mean', np.nan)}\n"
        f"- RT distribution mismatch: {baseline_row.get('rt_distribution_mismatch_mean', np.nan)}\n"
        f"- Congruent fast error rate: {baseline_row.get('congruent_fast_error_rate_mean', np.nan)}\n",
        encoding="utf-8",
    )
    recommendation = "enter 20-seed confirm" if best.get("model_family", "") == "stay_switch_reset" and float(best.get("selection_score", -9)) > 0 else "do not expand yet"
    (out_dir / "summaries/final_summary.md").write_text(
        "# Final summary\n\n"
        f"Best model: `{best.get('model_family')}` / `{best.get('model_id')}`.\n\n"
        f"- Frequency: {best.get('frequency_hz')} Hz\n"
        f"- Gain amplitude: {best.get('gain_amplitude')}\n"
        f"- t_peak: {best.get('t_peak_ms')} ms\n"
        f"- Switch density target: {best.get('switch_density')}\n"
        f"- Mean switches/trial: {best.get('mean_switches_per_trial_mean', np.nan)}\n"
        f"- Overall CAF RMSE: {best.get('overall_caf_rmse_mean', np.nan)}\n"
        f"- Incongruent CAF RMSE: {best.get('incongruent_caf_rmse_mean', np.nan)}\n"
        f"- Accuracy: {best.get('overall_accuracy_mean', np.nan)}\n\n"
        "Interpretation: this pilot treats attention rhythm as evidence composition control before WW, not as random response lapse. "
        "The comparison tables determine whether anti-phase gain, hidden stay/switch state, reset, and phase locking each add value.\n\n"
        f"Recommendation: {recommendation}.\n",
        encoding="utf-8",
    )
    chinese_summary = (
        "# 中文总结\n\n"
        f"这轮可行性检查{'通过' if feasibility_pass else '未通过'}：现有流程可以在不重训视觉模型、也不改 WW 主体的前提下，只调整进入 WW 前的 target/flanker 权重。\n\n"
        f"这一轮里表现最好的模型是 {best.get('model_family')} / {best.get('model_id')}，关键参数是频率 {best.get('frequency_hz')} Hz、强度 {best.get('gain_amplitude')}、峰值时间 {best.get('t_peak_ms')} ms。"
        f"它的 overall CAF RMSE 为 {best.get('overall_caf_rmse_mean', np.nan)}，incongruent CAF RMSE 为 {best.get('incongruent_caf_rmse_mean', np.nan)}，准确率为 {best.get('overall_accuracy_mean', np.nan)}。\n\n"
        "比较重点已经写入各个表格：是否优于 baseline、是否优于简单反相控制、reset 是否真的有额外作用、以及固定相位是否优于随机相位。"
        "如果这些比较没有给出稳定优势，就不建议把这套机制继续扩大搜索。\n"
    )
    (out_dir / "summaries/final_chinese_summary.md").write_text(chinese_summary, encoding="utf-8")


def assert_outputs(out_dir: Path) -> None:
    required = [
        "README.md",
        "implementation_feasibility_check.md",
        "phase_gated_attention_controller_method_summary.md",
        "baseline_recap.md",
        "metrics/pilot_metrics.csv",
        "metrics/pilot_metrics_aggregated.csv",
        "metrics/best_model_metrics.csv",
        "metrics/model_family_comparison_summary.csv",
        "metrics/phase_locked_vs_random_summary.csv",
        "metrics/reset_vs_no_reset_summary.csv",
        "metrics/anti_phase_vs_stay_switch_summary.csv",
        "metrics/caf_by_condition.csv",
        "metrics/rt_distribution_summary.csv",
        "metrics/conflict_effect_summary.csv",
        "metrics/readout_gap_by_rt_bin.csv",
        "metrics/gain_curves.csv",
        "metrics/sampling_state_diagnostics.csv",
        "metrics/switch_timing_diagnostics.csv",
        "metrics/best_params.json",
        "figures/human_vs_model_CAF_overall.png",
        "figures/RT_distribution_human_baseline_best.png",
        "figures/CAF_RMSE_by_model_family.png",
        "summaries/final_summary.md",
    ]
    missing = [p for p in required if not (out_dir / p).exists() or (out_dir / p).stat().st_size == 0]
    if missing:
        raise RuntimeError("Missing expected outputs:\n" + "\n".join(missing))


def main() -> None:
    args = parse_args()
    out_dir = DEFAULT_OUT_PARENT / f"{RUN_STEM}_{args.timestamp}"
    ensure_dirs(out_dir)
    shutil.copy2(Path(__file__), out_dir / "scripts" / Path(__file__).name)
    run_config = vars(args) | {"seed0": SEED0, "dt_seconds": DT, "time_steps": TIME_STEPS, "time_unit": "seconds"}
    data = load_inputs()
    feasibility_pass = all(k in data["cache"] for k in ["evidence_conv3", "evidence_conv4", "evidence_conv5", "evidence_pooled", "evidence_final", "target_labels", "flanker_labels"])

    all_metrics: list[pd.DataFrame] = []
    all_caf: list[pd.DataFrame] = []
    best_trial: pd.DataFrame | None = None
    best_outputs: dict[str, np.ndarray] | None = None
    best_spec = AttentionSpec("baseline", "A_current_WW_baseline")
    stage1_specs = specs_stage1()
    for spec in stage1_specs:
        for s in range(3):
            trial, outputs, metrics, caf = evaluate_spec(data, spec, SEED0 + s, args.device)
            all_metrics.append(metrics)
            all_caf.append(caf)
    seed_df = pd.concat(all_metrics, ignore_index=True)
    agg1 = score_candidates(aggregate_metrics(seed_df))
    stage2 = specs_stage2(agg1)
    if args.mode in {"confirm", "full"}:
        for spec in stage2:
            for s in range(int(args.max_stage2_seeds)):
                trial, outputs, metrics, caf = evaluate_spec(data, spec, SEED0 + 1000 + s, args.device)
                all_metrics.append(metrics)
                all_caf.append(caf)
        seed_df = pd.concat(all_metrics, ignore_index=True)

    caf_df = pd.concat(all_caf, ignore_index=True)
    agg = score_candidates(aggregate_metrics(seed_df))
    best_row = agg.iloc[0]
    best_spec = AttentionSpec(
        str(best_row["model_family"]),
        str(best_row["model_id"]),
        str(best_row["phase_mode"]),
        float(best_row["frequency_hz"]),
        float(best_row["gain_amplitude"]),
        float(best_row["t_peak_ms"]),
        float(best_row["p_init_target"]),
        str(best_row["b_mode"]),
        str(best_row["switch_density"]),
        bool(best_row["reset_phase"]),
        "best_export",
    )
    best_trial, best_outputs, best_metrics_df, best_caf = evaluate_spec(data, best_spec, SEED0 + 9999, args.device)
    seed_df = pd.concat([seed_df, best_metrics_df], ignore_index=True)
    caf_df = pd.concat([caf_df, best_caf], ignore_index=True)

    gain_df, state_df, switch_df, readout_gap_df = make_diagnostics(best_trial, best_outputs, best_spec)
    seed_df.to_csv(out_dir / "metrics/pilot_metrics.csv", index=False)
    agg.to_csv(out_dir / "metrics/pilot_metrics_aggregated.csv", index=False)
    best_metrics_df.to_csv(out_dir / "metrics/best_model_metrics.csv", index=False)
    fam = seed_df.groupby("model_family", as_index=False).agg(
        overall_accuracy=("overall_accuracy", "mean"),
        overall_caf_rmse=("overall_caf_rmse", "mean"),
        incongruent_caf_rmse=("incongruent_caf_rmse", "mean"),
        conflict_effect_rt=("conflict_effect_rt", "mean"),
        rt_distribution_mismatch=("rt_distribution_mismatch", "mean"),
        mean_switches_per_trial=("mean_switches_per_trial", "mean"),
    )
    fam.to_csv(out_dir / "metrics/model_family_comparison_summary.csv", index=False)
    paired_summary(seed_df, "stay_switch_reset", "stay_switch_reset_random", out_dir / "metrics/phase_locked_vs_random_summary.csv")
    paired_summary(seed_df, "stay_switch_reset", "stay_switch_no_reset", out_dir / "metrics/reset_vs_no_reset_summary.csv")
    paired_summary(seed_df, "stay_switch_reset", "anti_phase", out_dir / "metrics/anti_phase_vs_stay_switch_summary.csv")
    caf_df.to_csv(out_dir / "metrics/caf_by_condition.csv", index=False)
    seed_df[["model_family", "model_id", "phase_mode", "seed_id", "mean_rt", "median_rt", "rt_q10", "rt_q25", "rt_q50", "rt_q75", "rt_q90", "rt_q95", "rt_distribution_mismatch", "rt_right_skew_index"]].to_csv(out_dir / "metrics/rt_distribution_summary.csv", index=False)
    seed_df[["model_family", "model_id", "phase_mode", "seed_id", "conflict_effect_rt", "human_conflict_effect_rt", "conflict_effect_accuracy", "human_conflict_effect_accuracy"]].to_csv(out_dir / "metrics/conflict_effect_summary.csv", index=False)
    readout_gap_df.to_csv(out_dir / "metrics/readout_gap_by_rt_bin.csv", index=False)
    gain_df.to_csv(out_dir / "metrics/gain_curves.csv", index=False)
    state_df.to_csv(out_dir / "metrics/sampling_state_diagnostics.csv", index=False)
    switch_df.to_csv(out_dir / "metrics/switch_timing_diagnostics.csv", index=False)
    best_params = best_spec.asdict() | {"seed": SEED0 + 9999, "dt_seconds": DT, "time_steps": TIME_STEPS, "time_unit": "seconds", "input_dir": str(BASE_DIR), "selected_ww_model_id": SELECTED_MODEL_ID, "best_row": best_row.to_dict()}
    (out_dir / "metrics/best_params.json").write_text(json.dumps(best_params, indent=2, sort_keys=True, default=str), encoding="utf-8")
    write_docs(out_dir, agg, best_row, feasibility_pass, run_config)
    plot_outputs(out_dir, seed_df, caf_df, best_trial, best_outputs, best_spec)
    assert_outputs(out_dir)
    print(f"DONE {out_dir}")


if __name__ == "__main__":
    main()
