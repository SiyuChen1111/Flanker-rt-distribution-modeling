#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from project_paths import PROJECT_ROOT


BASE_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
PREV_SCRIPT = BASE_DIR / "mechanism_redesign_conflict_adaptive_schedule/scripts/run_mechanism_redesign_conflict_adaptive_schedule.py"
OUT_DIR = BASE_DIR / "word_compatible_recovery_response_capture"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Word-compatible recovery dynamics plus bounded response-capture diagnostic.")
    p.add_argument("--mode", choices=["small", "expanded"], default="small")
    p.add_argument("--device", choices=["cpu"], default="cpu")
    return p.parse_args()


def load_base_module():
    spec = importlib.util.spec_from_file_location("mechanism_redesign_base_for_word_recovery", PREV_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load previous mechanism script: {PREV_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mechanism_redesign_base_for_word_recovery"] = mod
    spec.loader.exec_module(mod)
    mod.OUT_DIR = OUT_DIR
    mod.SEED = 20260607
    mod.NOISE_SEED = 20260608
    mod.LAPSE_SEED = 20260609
    return mod


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sd = np.nanstd(x)
    if not np.isfinite(sd) or sd <= 1e-12:
        return np.zeros_like(x, dtype=float)
    return (x - np.nanmean(x)) / sd


def entropy_and_gap(mu: np.ndarray, hi: int) -> tuple[np.ndarray, np.ndarray]:
    logits = mu[:, :hi, :] - mu[:, :hi, :].max(axis=2, keepdims=True)
    prob = np.exp(logits)
    prob = prob / np.maximum(prob.sum(axis=2, keepdims=True), 1e-9)
    entropy = -(prob * np.log(np.maximum(prob, 1e-9))).sum(axis=2).mean(axis=1)
    sorted_mu = np.sort(mu[:, :hi, :], axis=2)
    gap = (sorted_mu[:, :, -1] - sorted_mu[:, :, -2]).mean(axis=1)
    return entropy.astype(np.float32), gap.astype(np.float32)


def general_uncertainty_score(mu: np.ndarray, hi: int) -> np.ndarray:
    entropy, gap = entropy_and_gap(mu, hi)
    return ((zscore(entropy) + zscore(-gap)) / 2.0).astype(np.float32)


def install_word_recovery_overrides(m) -> None:
    original_build_candidate_mu = m.build_candidate_mu

    def final_layer_template(group_layers: dict[str, np.ndarray], evidence_gain: float) -> np.ndarray:
        if "final" not in group_layers:
            raise KeyError("Expected normalized layer cache to include a 'final' layer.")
        final = np.asarray(group_layers["final"], dtype=np.float32) * float(evidence_gain)
        return np.repeat(final[:, None, :], m.TIME_STEPS, axis=1)

    def build_general_recovery_mu(
        group_layers: dict[str, np.ndarray],
        base_schedule: dict[str, float],
        adaptive: dict[str, Any],
        evidence_gain: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sched_df = m.schedule_df_from_params(
            base_schedule["compression"],
            int(base_schedule["late_shift_ms"]),
            float(base_schedule["transition_width"]),
            int(base_schedule["early_phase_shortening_ms"]),
        )
        mu = m.deterministic_schedule_mu(group_layers, sched_df, evidence_gain)
        hi = max(1, int(float(adaptive["score_window_s"]) / m.DT))
        score = general_uncertainty_score(mu, hi)
        theta = np.quantile(score, float(adaptive["theta_quantile"]))
        strength = m.sigmoid((score - theta) / max(float(adaptive["temp"]), 1e-6)).astype(np.float32)
        final_mu = final_layer_template(group_layers, evidence_gain)
        t = np.arange(m.TIME_STEPS, dtype=np.float32) * m.DT
        gate = m.sigmoid((t - float(adaptive["onset_s"])) / max(float(adaptive["rise_s"]), 1e-6)).astype(np.float32)
        blend = np.clip(float(adaptive["alpha"]) * strength[:, None, None] * gate[None, :, None], 0.0, float(adaptive["max_blend"]))
        recovered = mu * (1.0 - blend) + final_mu * blend
        return recovered.astype(np.float32), score, blend[:, :, 0]

    def build_uncertainty_schedule_mu(
        group_layers: dict[str, np.ndarray],
        base_schedule: dict[str, float],
        adaptive: dict[str, Any],
        evidence_gain: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        low = float(adaptive["compression_low"])
        high = float(adaptive["compression_high"])
        low_df = m.schedule_df_from_params(low, int(base_schedule["late_shift_ms"]), float(base_schedule["transition_width"]), int(base_schedule["early_phase_shortening_ms"]))
        high_df = m.schedule_df_from_params(high, int(base_schedule["late_shift_ms"]), float(base_schedule["transition_width"]), int(base_schedule["early_phase_shortening_ms"]))
        mu_low = m.deterministic_schedule_mu(group_layers, low_df, evidence_gain)
        mu_high = m.deterministic_schedule_mu(group_layers, high_df, evidence_gain)
        hi = max(1, int(float(adaptive["score_window_s"]) / m.DT))
        score = general_uncertainty_score(mu_low, hi)
        theta = np.quantile(score, float(adaptive["theta_quantile"]))
        strength = m.sigmoid((score - theta) / max(float(adaptive["temp"]), 1e-6)).astype(np.float32)
        mu = mu_low + strength[:, None, None] * (mu_high - mu_low)
        return mu.astype(np.float32), score, np.repeat(strength[:, None], m.TIME_STEPS, axis=1)

    def build_candidate_mu(group_layers, target, flanker, evidence_gain, spec):
        adaptive = spec["adaptive"]
        if adaptive["type"] == "WR1_general_final_recovery":
            mu, score, control = build_general_recovery_mu(group_layers, spec["schedule"], adaptive, evidence_gain)
            compression_proxy = np.full(mu.shape[0], spec["schedule"]["compression"], dtype=np.float32) - 0.20 * control.mean(axis=1)
            return mu, score, compression_proxy, control
        if adaptive["type"] == "WR2_uncertainty_schedule":
            mu, score, control = build_uncertainty_schedule_mu(group_layers, spec["schedule"], adaptive, evidence_gain)
            low = float(adaptive["compression_low"])
            high = float(adaptive["compression_high"])
            compression_proxy = low - (low - high) * control.mean(axis=1)
            return mu, score, compression_proxy.astype(np.float32), control
        return original_build_candidate_mu(group_layers, target, flanker, evidence_gain, spec)

    m.build_candidate_mu = build_candidate_mu


def noise_id(noise: dict[str, float] | None) -> str:
    if noise is None:
        return "time_gap_selected"
    return f"sb{noise['sigma_base']:.4f}_st{noise['sigma_time']:.4f}_sg{noise['sigma_gap']:.4f}_gs{noise['gap_scale']:.2f}"


def make_spec(
    family: str,
    adaptive: dict[str, Any],
    schedule: dict[str, float],
    noise_mode: str = "time_gap_selected",
    custom_noise: dict[str, float] | None = None,
    lapse: dict[str, Any] | None = None,
) -> dict[str, Any]:
    lapse = {"type": "none"} if lapse is None else lapse
    custom_bits = json.dumps({"schedule": schedule, "adaptive": adaptive, "noise": custom_noise, "lapse": lapse}, sort_keys=True)
    mid = f"{family}_{abs(hash(custom_bits)) % 1000000:06d}"
    return {
        "model_family": family,
        "model_config_id": mid,
        "schedule_config_id": f"c{schedule['compression']:.2f}_ls{schedule['late_shift_ms']}_tw{schedule['transition_width']:.2f}_ep{schedule['early_phase_shortening_ms']}",
        "adaptive_schedule_config_id": adaptive["type"],
        "lapse_config_id": lapse["type"],
        "noise_config_id": noise_id(custom_noise),
        "schedule": schedule,
        "adaptive": adaptive,
        "noise_mode": noise_mode,
        "custom_noise": custom_noise,
        "lapse": lapse,
        "display_name": mid,
    }


def word_candidate_grid(mode: str) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    specs += [
        {
            "model_family": "R0_original_time_gap",
            "model_config_id": "R0_original_time_gap",
            "schedule_config_id": "c1.00_ls0_tw1.00_ep0",
            "adaptive_schedule_config_id": "none",
            "lapse_config_id": "none",
            "noise_config_id": "time_gap_selected",
            "schedule": {"compression": 1.00, "late_shift_ms": 0, "transition_width": 1.00, "early_phase_shortening_ms": 0},
            "adaptive": {"type": "none"},
            "noise_mode": "time_gap_selected",
            "lapse": {"type": "none"},
            "display_name": "R0_original_time_gap",
        },
        {
            "model_family": "R1_global_repair_reference",
            "model_config_id": "R1_global_repair_reference",
            "schedule_config_id": "c0.40_ls-50_tw1.10_ep30",
            "adaptive_schedule_config_id": "none",
            "lapse_config_id": "none",
            "noise_config_id": "deterministic",
            "schedule": {"compression": 0.40, "late_shift_ms": -50, "transition_width": 1.10, "early_phase_shortening_ms": 30},
            "adaptive": {"type": "none"},
            "noise_mode": "deterministic",
            "lapse": {"type": "none"},
            "display_name": "R1_global_repair_reference",
        },
    ]

    base_schedules = [
        {"compression": 0.70, "late_shift_ms": -30, "transition_width": 1.00, "early_phase_shortening_ms": 20},
        {"compression": 0.60, "late_shift_ms": -40, "transition_width": 0.90, "early_phase_shortening_ms": 30},
    ]
    recovery_settings = [
        {"alpha": 0.35, "max_blend": 0.55, "onset_s": 0.18, "rise_s": 0.05, "theta_quantile": 0.55, "temp": 0.35, "score_window_s": 0.15},
        {"alpha": 0.50, "max_blend": 0.70, "onset_s": 0.15, "rise_s": 0.04, "theta_quantile": 0.45, "temp": 0.30, "score_window_s": 0.15},
        {"alpha": 0.65, "max_blend": 0.80, "onset_s": 0.12, "rise_s": 0.04, "theta_quantile": 0.40, "temp": 0.25, "score_window_s": 0.20},
    ]
    if mode == "expanded":
        recovery_settings += [
            {"alpha": 0.80, "max_blend": 0.90, "onset_s": 0.10, "rise_s": 0.03, "theta_quantile": 0.35, "temp": 0.25, "score_window_s": 0.20},
            {"alpha": 0.45, "max_blend": 0.65, "onset_s": 0.22, "rise_s": 0.06, "theta_quantile": 0.60, "temp": 0.40, "score_window_s": 0.15},
        ]
    noises = [
        None,
        {"sigma_base": 0.0005, "sigma_time": 0.0100, "sigma_gap": 0.0010, "gap_scale": 0.05},
        {"sigma_base": 0.0010, "sigma_time": 0.0140, "sigma_gap": 0.0020, "gap_scale": 0.06},
    ]
    for schedule in base_schedules:
        for setting in recovery_settings:
            for noise in noises:
                adaptive = {"type": "WR1_general_final_recovery", **setting}
                specs.append(make_spec("WR1_general_final_recovery", adaptive, schedule, "time_gap_selected" if noise is None else "custom_shared", noise))

    schedule_settings = [
        {"compression_low": 0.72, "compression_high": 0.45, "theta_quantile": 0.50, "temp": 0.30, "score_window_s": 0.15},
        {"compression_low": 0.65, "compression_high": 0.40, "theta_quantile": 0.45, "temp": 0.25, "score_window_s": 0.20},
    ]
    for setting in schedule_settings:
        adaptive = {"type": "WR2_uncertainty_schedule", **setting}
        schedule = {"compression": setting["compression_low"], "late_shift_ms": -40, "transition_width": 1.00, "early_phase_shortening_ms": 30}
        specs.append(make_spec("WR2_uncertainty_schedule", adaptive, schedule, "time_gap_selected", None))

    capture_lapses = [
        {"type": "L2", "p_base": 0.0005, "p_gap": 0.0060, "gap_scale": 0.05, "p_max": 0.012, "temp_lapse": 0.010, "sampling_rule": "runner_up"},
        {"type": "L3", "p_base": 0.0005, "p_time": 0.0040, "p_gap": 0.0060, "gap_scale": 0.05, "p_max": 0.015, "temp_lapse": 0.012, "sampling_rule": "softmax"},
    ]
    recovery_seed = {"type": "WR1_general_final_recovery", **recovery_settings[min(1, len(recovery_settings) - 1)]}
    for lapse in capture_lapses:
        specs.append(
            make_spec(
                "RC1_recovery_plus_bounded_response_capture",
                recovery_seed,
                base_schedules[1],
                "custom_shared",
                {"sigma_base": 0.0010, "sigma_time": 0.0140, "sigma_gap": 0.0020, "gap_scale": 0.06},
                lapse,
            )
        )
    return specs


def write_word_summary(m, mode: str) -> None:
    rank_path = OUT_DIR / "metrics/mechanism_redesign_model_ranking.csv"
    pass_path = OUT_DIR / "metrics/mechanism_redesign_pass_fail_table.csv"
    if not rank_path.exists() or not pass_path.exists():
        return
    rank = pd.read_csv(rank_path)
    passed = pd.read_csv(pass_path)
    best = rank.iloc[0]
    best_primary = rank[rank["model_family"].str.startswith("WR")].iloc[0]
    best_backup = rank[rank["model_family"].str.startswith("RC1")].iloc[0] if rank["model_family"].str.startswith("RC1").any() else None
    main_survivors = int(passed["pass_main"].sum())
    lenient_survivors = int(passed["pass_lenient"].sum())
    lines = [
        "# Word-compatible recovery / response-capture summary",
        "",
        f"- Run mode: {mode}.",
        f"- Candidates tested: {len(rank)}.",
        f"- Lenient survivors: {lenient_survivors}.",
        f"- Main survivors: {main_survivors}.",
        f"- Best overall candidate: `{best['model_config_id']}` ({best['model_family']}).",
        f"- Best primary Word-compatible recovery candidate: `{best_primary['model_config_id']}`.",
        "",
        "## Interpretation",
        "",
        "- WR1 blends uncertain trajectories toward the final high-level evidence stream after an onset delay. It does not use target/flanker labels, human correctness, or future target crossing.",
        "- WR2 tests a fully general uncertainty-triggered schedule shift using entropy/winner-gap signals only.",
        "- RC1 is the bounded backup: it keeps WR1 recovery but adds a rare downstream response-capture/lapse process.",
        f"- Primary Word-compatible direction status: {'promising enough for fine search' if main_survivors > 0 else 'still exploratory / no main survivor in this grid'}.",
    ]
    if best_backup is not None:
        lines.append(f"- Best bounded response-capture backup: `{best_backup['model_config_id']}`.")
    lines += [
        "",
        "## Key Metrics For The Best Primary Candidate",
        "",
        f"- Young overall accuracy: {best_primary['young_20_29_overall_accuracy']:.4f}.",
        f"- Young congruent error rate: {best_primary['young_20_29_congruent_error_rate']:.4f}.",
        f"- Young incongruent error rate: {best_primary['young_20_29_incongruent_error_rate']:.4f}.",
        f"- Older overall accuracy: {best_primary['older_80_89_overall_accuracy']:.4f}.",
        f"- Older congruent error rate: {best_primary['older_80_89_congruent_error_rate']:.4f}.",
        f"- Older incongruent error rate: {best_primary['older_80_89_incongruent_error_rate']:.4f}.",
    ]
    (OUT_DIR / "summaries/word_compatible_recovery_response_capture_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    m = load_base_module()
    install_word_recovery_overrides(m)
    m.candidate_grid = word_candidate_grid
    m.parse_args = lambda: argparse.Namespace(mode=args.mode, device=args.device)
    m.main()
    (OUT_DIR / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__).resolve(), OUT_DIR / "scripts" / Path(__file__).name)
    write_word_summary(m, args.mode)


if __name__ == "__main__":
    main()
