#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from project_paths import PROJECT_ROOT


BASE_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
BASE_SCRIPT = BASE_DIR / "wr2_uncertainty_schedule_fine_search/scripts/run_mechanism_redesign_conflict_adaptive_schedule.py"
OUT_DIR = BASE_DIR / "wr2_age_specific_ww_noise"
WR2_PARAMS = {
    "compression_low": 0.72,
    "compression_high": 0.42,
    "theta_quantile": 0.50,
    "temp": 0.22,
    "score_window_s": 0.15,
    "late_shift_ms": -40,
    "early_phase_shortening_ms": 30,
    "transition_width": 1.00,
}
YOUNG_NOISE = [0.0, 0.003, 0.006, 0.010, 0.015]
OLDER_NOISE = [0.0, 0.006, 0.010, 0.015, 0.020, 0.030]
BASELINE_MODEL_ID = "N0_WR2_current_y0.000_o0.000_s00"
GROUPS = ["young_20_29", "older_80_89"]
GROUP_LABEL = {"young_20_29": "Young", "older_80_89": "Older"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WR2 age-specific intrinsic Wong-Wang noise validation.")
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--device", choices=["cpu"], default="cpu")
    p.add_argument("--seeds", type=int, default=None)
    p.add_argument("--max-candidates", type=int, default=None)
    return p.parse_args()


def ensure_dirs() -> None:
    for name in ["metrics", "figures_publication", "summaries", "logs", "scripts"]:
        (OUT_DIR / name).mkdir(parents=True, exist_ok=True)


def stable_id(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:8]


def load_base_module():
    spec = importlib.util.spec_from_file_location("wr2_age_specific_ww_noise_base", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load base script: {BASE_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wr2_age_specific_ww_noise_base"] = mod
    spec.loader.exec_module(mod)
    mod.OUT_DIR = OUT_DIR
    mod.SEED = 20260617
    mod.NOISE_SEED = 20260618
    mod.LAPSE_SEED = 20260619
    return mod


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sd = np.nanstd(x)
    if not np.isfinite(sd) or sd <= 1e-12:
        return np.zeros_like(x, dtype=float)
    return (x - np.nanmean(x)) / sd


def general_uncertainty_score(mu: np.ndarray, hi: int) -> np.ndarray:
    logits = mu[:, :hi, :] - mu[:, :hi, :].max(axis=2, keepdims=True)
    prob = np.exp(logits)
    prob = prob / np.maximum(prob.sum(axis=2, keepdims=True), 1e-9)
    entropy = -(prob * np.log(np.maximum(prob, 1e-9))).sum(axis=2).mean(axis=1)
    sorted_mu = np.sort(mu[:, :hi, :], axis=2)
    gap = (sorted_mu[:, :, -1] - sorted_mu[:, :, -2]).mean(axis=1)
    return ((zscore(entropy) + zscore(-gap)) / 2.0).astype(np.float32)


def install_wr2_override(m) -> None:
    original_build_candidate_mu = m.build_candidate_mu

    def build_uncertainty_schedule_mu(
        group_layers: dict[str, np.ndarray],
        base_schedule: dict[str, float],
        adaptive: dict[str, Any],
        evidence_gain: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        low = float(adaptive["compression_low"])
        high = float(adaptive["compression_high"])
        low_df = m.schedule_df_from_params(
            low,
            int(base_schedule["late_shift_ms"]),
            float(base_schedule["transition_width"]),
            int(base_schedule["early_phase_shortening_ms"]),
        )
        high_df = m.schedule_df_from_params(
            high,
            int(base_schedule["late_shift_ms"]),
            float(base_schedule["transition_width"]),
            int(base_schedule["early_phase_shortening_ms"]),
        )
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
        if adaptive["type"] == "WR2_uncertainty_schedule":
            mu, score, control = build_uncertainty_schedule_mu(group_layers, spec["schedule"], adaptive, evidence_gain)
            low = float(adaptive["compression_low"])
            high = float(adaptive["compression_high"])
            compression_proxy = low - (low - high) * control.mean(axis=1)
            return mu, score, compression_proxy.astype(np.float32), control
        return original_build_candidate_mu(group_layers, target, flanker, evidence_gain, spec)

    m.build_candidate_mu = build_candidate_mu


def make_spec(family: str, young_noise: float, older_noise: float, seed_index: int) -> dict[str, Any]:
    if family == "N0_WR2_current":
        noise_mode = "time_gap_selected"
        young_noise = 0.0
        older_noise = 0.0
    elif family == "N1_WW_noise_only":
        noise_mode = "deterministic"
    elif family == "N2_WW_noise_plus_WR2_readout":
        noise_mode = "time_gap_selected"
    else:
        raise ValueError(f"Unknown family: {family}")

    payload = {
        "family": family,
        "young_noise": round(float(young_noise), 6),
        "older_noise": round(float(older_noise), 6),
        "seed_index": int(seed_index),
        "wr2": WR2_PARAMS,
        "noise_mode": noise_mode,
    }
    if family == "N0_WR2_current":
        model_id = f"{family}_y0.000_o0.000_s{seed_index:02d}"
    else:
        model_id = f"{family.split('_')[0]}_y{young_noise:.3f}_o{older_noise:.3f}_s{seed_index:02d}_{stable_id(payload)}"

    schedule = {
        "compression": WR2_PARAMS["compression_low"],
        "late_shift_ms": WR2_PARAMS["late_shift_ms"],
        "transition_width": WR2_PARAMS["transition_width"],
        "early_phase_shortening_ms": WR2_PARAMS["early_phase_shortening_ms"],
    }
    adaptive = {
        "type": "WR2_uncertainty_schedule",
        "compression_low": WR2_PARAMS["compression_low"],
        "compression_high": WR2_PARAMS["compression_high"],
        "theta_quantile": WR2_PARAMS["theta_quantile"],
        "temp": WR2_PARAMS["temp"],
        "score_window_s": WR2_PARAMS["score_window_s"],
    }
    return {
        "model_family": family,
        "candidate_base_id": f"{family}_young{young_noise:.3f}_older{older_noise:.3f}",
        "model_config_id": model_id,
        "schedule_config_id": "WR2_fine_3744359a_schedule",
        "adaptive_schedule_config_id": "WR2_uncertainty_schedule",
        "lapse_config_id": "none",
        "noise_config_id": noise_mode,
        "schedule": schedule,
        "adaptive": adaptive,
        "noise_mode": noise_mode,
        "custom_noise": None,
        "lapse": {"type": "none"},
        "display_name": model_id,
        "ww_noise_young": float(young_noise),
        "ww_noise_older": float(older_noise),
        "ww_seed_index": int(seed_index),
        "ww_seed": 20260710 + 1009 * int(seed_index),
        "older_noise_ge_young": float(older_noise) >= float(young_noise),
    }


def candidate_specs(mode: str, seeds: int | None, max_candidates: int | None) -> list[dict[str, Any]]:
    n_seeds = seeds if seeds is not None else (1 if mode == "smoke" else 3)
    if mode == "smoke":
        pairs = [(0.0, 0.0), (0.003, 0.006), (0.006, 0.015), (0.010, 0.020)]
        fams = ["N0_WR2_current", "N1_WW_noise_only", "N2_WW_noise_plus_WR2_readout"]
    else:
        pairs = list(product(YOUNG_NOISE, OLDER_NOISE))
        fams = ["N0_WR2_current", "N1_WW_noise_only", "N2_WW_noise_plus_WR2_readout"]

    specs: list[dict[str, Any]] = []
    seen = set()
    for seed_index in range(n_seeds):
        for fam in fams:
            fam_pairs = [(0.0, 0.0)] if fam == "N0_WR2_current" else pairs
            for young_noise, older_noise in fam_pairs:
                spec = make_spec(fam, float(young_noise), float(older_noise), seed_index)
                if spec["model_config_id"] in seen:
                    continue
                seen.add(spec["model_config_id"])
                specs.append(spec)

    if max_candidates is not None:
        specs = specs[: int(max_candidates)]
    return specs


def install_age_noise_run_ww_override(m):
    original_run_ww = m.run_ww
    original_run_candidate = m.run_candidate
    state: dict[str, Any] = {"spec": None, "group_i": 0, "capture": False, "captured": []}

    def run_ww_with_age_noise(ww_input, time_steps, dt_ms, threshold, noise_ampa, device, seed, readout_mode, t0_seconds, choice_temperature):
        spec = state["spec"]
        group = GROUPS[state["group_i"] % len(GROUPS)]
        state["group_i"] += 1
        age_noise = float(spec["ww_noise_young"] if group == "young_20_29" else spec["ww_noise_older"])
        out = original_run_ww(
            ww_input,
            time_steps=time_steps,
            dt_ms=dt_ms,
            threshold=threshold,
            noise_ampa=age_noise,
            device=device,
            seed=int(spec["ww_seed"]),
            readout_mode=readout_mode,
            t0_seconds=t0_seconds,
            choice_temperature=choice_temperature,
        )
        if state["capture"]:
            state["captured"].append(
                {
                    "model_config_id": spec["model_config_id"],
                    "analysis_group": group,
                    "trajectory": np.asarray(out["trajectory"], dtype=np.float32),
                }
            )
        return out

    def run_candidate_with_age_noise(data, spec, selected_noise):
        state["spec"] = spec
        state["group_i"] = 0
        return original_run_candidate(data, spec, selected_noise)

    m.run_ww = run_ww_with_age_noise
    m.run_candidate = run_candidate_with_age_noise
    return state


def safe_mean(x: Any) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else math.nan


def safe_q(x: Any, q: float) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, q)) if arr.size else math.nan


def caf_table(trials: pd.DataFrame, model_id: str, source: str) -> pd.DataFrame:
    rows = []
    for group in GROUPS:
        for cong in ["congruent", "incongruent"]:
            part = trials[(trials["model_config_id"].eq(model_id)) & (trials["analysis_group"].eq(group)) & (trials["congruency"].eq(cong))].copy()
            if part.empty:
                continue
            rt_col = "true_rt" if source == "human" else "model_rt"
            correct_col = "human_correct" if source == "human" else "model_correct"
            try:
                part["rt_bin"] = pd.qcut(part[rt_col], q=5, labels=False, duplicates="drop")
            except ValueError:
                continue
            for b, sub in part.groupby("rt_bin"):
                rows.append(
                    {
                        "model_config_id": model_id,
                        "source": source,
                        "analysis_group": group,
                        "congruency": cong,
                        "rt_bin": int(b),
                        "mean_rt": safe_mean(sub[rt_col]),
                        "accuracy": safe_mean(sub[correct_col].astype(float)),
                        "error_rate": 1.0 - safe_mean(sub[correct_col].astype(float)),
                        "n": len(sub),
                    }
                )
    return pd.DataFrame(rows)


def rt_quantile_table(trials: pd.DataFrame, model_ids: list[str]) -> pd.DataFrame:
    rows = []
    for model_id in model_ids:
        model_trials = trials[trials["model_config_id"].eq(model_id)].copy()
        for group in GROUPS:
            for cong in ["congruent", "incongruent"]:
                part = model_trials[(model_trials["analysis_group"].eq(group)) & (model_trials["congruency"].eq(cong))]
                if part.empty:
                    continue
                for source, rt_col in [("human", "true_rt"), ("model", "model_rt")]:
                    q10, q50, q90, q95 = [safe_q(part[rt_col], q) for q in [0.10, 0.50, 0.90, 0.95]]
                    rows.append(
                        {
                            "model_config_id": model_id,
                            "source": source,
                            "analysis_group": group,
                            "congruency": cong,
                            "q10": q10,
                            "q50": q50,
                            "q90": q90,
                            "q95": q95,
                            "q90_minus_q50": q90 - q50,
                            "q95_minus_q50": q95 - q50,
                        }
                    )
    return pd.DataFrame(rows)


def add_tail_metrics(seed_level: pd.DataFrame, trials: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    quant = rt_quantile_table(trials, seed_level["model_config_id"].tolist())
    rows = []
    for model_id, part in quant.groupby("model_config_id"):
        score = 0.0
        older_score = 0.0
        count = 0
        older_count = 0
        for group in GROUPS:
            for cong in ["congruent", "incongruent"]:
                hp = part[(part["source"].eq("human")) & (part["analysis_group"].eq(group)) & (part["congruency"].eq(cong))]
                mp = part[(part["source"].eq("model")) & (part["analysis_group"].eq(group)) & (part["congruency"].eq(cong))]
                if hp.empty or mp.empty:
                    continue
                h = hp.iloc[0]
                m = mp.iloc[0]
                err = abs(float(m["q90_minus_q50"]) - float(h["q90_minus_q50"])) + abs(float(m["q95_minus_q50"]) - float(h["q95_minus_q50"]))
                score += err
                count += 1
                if group == "older_80_89":
                    older_score += err
                    older_count += 1
        rows.append(
            {
                "model_config_id": model_id,
                "rt_tail_score": score / max(count, 1),
                "older_rt_tail_score": older_score / max(older_count, 1),
            }
        )
    tail = pd.DataFrame(rows)
    out = seed_level.merge(tail, on="model_config_id", how="left")
    return out, quant


def most_common(values: pd.Series) -> Any:
    vals = [v for v in values.dropna().tolist() if str(v) != ""]
    if not vals:
        return ""
    return Counter(vals).most_common(1)[0][0]


def aggregate_candidates(seed_level: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [c for c in seed_level.columns if c not in {"model_config_id", "parameter_setting"} and pd.api.types.is_numeric_dtype(seed_level[c])]
    rows = []
    for base_id, part in seed_level.groupby("candidate_base_id", sort=False):
        row: dict[str, Any] = {
            "candidate_base_id": base_id,
            "model_family": part["model_family"].iloc[0],
            "noise_config_id": part["noise_config_id"].iloc[0],
            "ww_noise_young": float(part["ww_noise_young"].iloc[0]),
            "ww_noise_older": float(part["ww_noise_older"].iloc[0]),
            "older_noise_ge_young": bool(part["older_noise_ge_young"].iloc[0]),
            "n_seeds": int(len(part)),
            "pass_lenient_rate": safe_mean(part["pass_lenient"].astype(float)),
            "pass_main_rate": safe_mean(part["pass_main"].astype(float)),
            "pass_strict_rate": safe_mean(part["pass_strict"].astype(float)),
            "failure_reason_category": most_common(part["failure_reason_category"]),
        }
        for c in metric_cols:
            row[f"{c}_mean"] = safe_mean(part[c])
            row[f"{c}_sd"] = float(np.nanstd(part[c].to_numpy(float))) if len(part) > 1 else 0.0
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["selection_score"] = (
            df["combined_score_mean"].fillna(9.0)
            + 2.0 * df["older_rt_tail_score_mean"].fillna(9.0)
            + np.maximum(0.0, df["young_20_29_incongruent_error_rate_mean"].fillna(1.0) - 0.20) * 4.0
            + np.maximum(0.0, 0.003 - df["young_20_29_congruent_error_rate_mean"].fillna(0.0)) * 10.0
            - 0.10 * df["pass_main_rate"].fillna(0.0)
        )
        df = df.sort_values(["pass_main_rate", "older_noise_ge_young", "selection_score"], ascending=[False, False, True]).reset_index(drop=True)
    return df


def error_preservation_table(seed_level: pd.DataFrame, per_condition: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in seed_level.iterrows():
        model_id = r["model_config_id"]
        part = per_condition[per_condition["model_config_id"].eq(model_id)]
        caf_ok = True
        for _, pc in part.iterrows():
            fast = pc.get("fast_bin_error_rate", np.nan)
            slow = pc.get("slow_bin_error_rate", np.nan)
            if np.isfinite(fast) and np.isfinite(slow) and fast + 0.02 < slow:
                caf_ok = False
        rows.append(
            {
                "model_config_id": model_id,
                "candidate_base_id": r["candidate_base_id"],
                "model_family": r["model_family"],
                "ww_noise_young": r["ww_noise_young"],
                "ww_noise_older": r["ww_noise_older"],
                "caf_direction_preserved": caf_ok,
                "young_incongruent_error_rate": r["young_20_29_incongruent_error_rate"],
                "older_incongruent_error_rate": r["older_80_89_incongruent_error_rate"],
                "young_congruent_error_rate": r["young_20_29_congruent_error_rate"],
                "older_congruent_error_rate": r["older_80_89_congruent_error_rate"],
                "young_congruent_fast_error": r["young_20_29_congruent_error_rt_minus_correct_rt"] < 0,
                "older_congruent_fast_error": r["older_80_89_congruent_error_rt_minus_correct_rt"] < 0,
                "pass_main": bool(r["pass_main"]),
                "pass_strict": bool(r["pass_strict"]),
                "failure_reason_category": r["failure_reason_category"],
            }
        )
    return pd.DataFrame(rows)


def flatten_spec_columns(df: pd.DataFrame, specs: list[dict[str, Any]]) -> pd.DataFrame:
    spec_df = pd.DataFrame(
        [
            {
                "model_config_id": s["model_config_id"],
                "candidate_base_id": s["candidate_base_id"],
                "ww_noise_young": s["ww_noise_young"],
                "ww_noise_older": s["ww_noise_older"],
                "ww_seed_index": s["ww_seed_index"],
                "ww_seed": s["ww_seed"],
                "older_noise_ge_young": s["older_noise_ge_young"],
            }
            for s in specs
        ]
    )
    return df.merge(spec_df, on="model_config_id", how="left")


def select_model_ids(candidate_summary: pd.DataFrame, seed_level: pd.DataFrame) -> list[str]:
    ids = []
    baseline = seed_level[seed_level["model_config_id"].eq(BASELINE_MODEL_ID)]
    if not baseline.empty:
        ids.append(BASELINE_MODEL_ID)
    top_bases = candidate_summary.head(2)["candidate_base_id"].tolist()
    for base_id in top_bases:
        part = seed_level[seed_level["candidate_base_id"].eq(base_id)].sort_values(["pass_main", "combined_score"], ascending=[False, True])
        if not part.empty:
            ids.append(part.iloc[0]["model_config_id"])
    return list(dict.fromkeys(ids))


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6)
    ax.tick_params(labelsize=9)


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figures_publication" / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / "figures_publication" / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figures(trials: pd.DataFrame, seed_level: pd.DataFrame, candidate_summary: pd.DataFrame, quant: pd.DataFrame, caf: pd.DataFrame, traj_source: pd.DataFrame, single_source: pd.DataFrame) -> None:
    model_ids = select_model_ids(candidate_summary, seed_level)
    labels = {mid: ("WR2 current" if mid == BASELINE_MODEL_ID else seed_level.loc[seed_level["model_config_id"].eq(mid), "candidate_base_id"].iloc[0].replace("_", " ")) for mid in model_ids}

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=False, sharey=False)
    for ax, (group, cong) in zip(axes.ravel(), product(GROUPS, ["congruent", "incongruent"])):
        for source, col, ls in [("human", "true_rt", "-"), ("model", "model_rt", "--")]:
            if source == "human":
                part = trials[(trials["model_config_id"].eq(model_ids[0])) & (trials["analysis_group"].eq(group)) & (trials["congruency"].eq(cong))]
                ax.hist(part[col], bins=28, density=True, histtype="step", lw=1.8, label="human", color="black")
            else:
                for mid in model_ids:
                    part = trials[(trials["model_config_id"].eq(mid)) & (trials["analysis_group"].eq(group)) & (trials["congruency"].eq(cong))]
                    if part.empty:
                        continue
                    ax.hist(part[col], bins=28, density=True, histtype="step", lw=1.2, ls=ls, label=labels[mid])
        ax.set_title(f"{GROUP_LABEL[group]} {cong}")
        ax.set_xlabel("RT (s)")
        ax.set_ylabel("density")
        style_ax(ax)
    axes[0, 0].legend(frameon=False, fontsize=7)
    save_fig(fig, "rt_distribution_human_vs_ww_noise_candidates")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    qs = ["q10", "q50", "q90", "q95"]
    for ax, group in zip(axes, GROUPS):
        sub = quant[(quant["analysis_group"].eq(group)) & (quant["congruency"].eq("incongruent")) & (quant["model_config_id"].isin(model_ids))]
        human = sub[sub["source"].eq("human")].head(1)
        if not human.empty:
            ax.plot(qs, human[qs].iloc[0].to_numpy(float), marker="o", color="black", label="human")
        for mid in model_ids:
            mp = sub[(sub["source"].eq("model")) & (sub["model_config_id"].eq(mid))]
            if not mp.empty:
                ax.plot(qs, mp[qs].iloc[0].to_numpy(float), marker="o", label=labels[mid])
        ax.set_title(f"{GROUP_LABEL[group]} incongruent RT quantiles")
        ax.set_ylabel("RT (s)")
        style_ax(ax)
    axes[0].legend(frameon=False, fontsize=7)
    save_fig(fig, "rt_quantile_profile_human_vs_ww_noise_candidates")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    for ax, (group, cong) in zip(axes.ravel(), product(GROUPS, ["congruent", "incongruent"])):
        sub = caf[(caf["analysis_group"].eq(group)) & (caf["congruency"].eq(cong)) & (caf["model_config_id"].isin(model_ids))]
        hp = sub[sub["source"].eq("human")]
        if not hp.empty:
            hp = hp.groupby("rt_bin", as_index=False).agg(mean_rt=("mean_rt", "mean"), accuracy=("accuracy", "mean"))
            ax.plot(hp["mean_rt"], hp["accuracy"], marker="o", color="black", label="human")
        for mid in model_ids:
            mp = sub[(sub["source"].eq("model")) & (sub["model_config_id"].eq(mid))]
            if not mp.empty:
                ax.plot(mp["mean_rt"], mp["accuracy"], marker="o", label=labels[mid])
        ax.set_title(f"{GROUP_LABEL[group]} {cong}")
        ax.set_xlabel("RT bin mean (s)")
        ax.set_ylabel("accuracy")
        style_ax(ax)
    axes[0, 0].legend(frameon=False, fontsize=7)
    save_fig(fig, "caf_human_vs_ww_noise_candidates")

    fig, ax = plt.subplots(figsize=(9, 4))
    plot = seed_level[seed_level["model_config_id"].isin(model_ids)].copy()
    x = np.arange(len(plot))
    width = 0.22
    ax.bar(x - width, plot["young_20_29_incongruent_error_rate"], width, label="young incongruent")
    ax.bar(x, plot["older_80_89_incongruent_error_rate"], width, label="older incongruent")
    ax.bar(x + width, plot["young_20_29_congruent_error_rate"], width, label="young congruent")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[mid] for mid in plot["model_config_id"]], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("error rate")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Error structure preservation")
    style_ax(ax)
    save_fig(fig, "error_rate_by_condition_ww_noise_candidates")

    if not traj_source.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        best_mid = model_ids[-1]
        for ax, group in zip(axes, GROUPS):
            sub = traj_source[(traj_source["model_config_id"].eq(best_mid)) & (traj_source["analysis_group"].eq(group)) & (traj_source["congruency"].eq("incongruent"))]
            for signal, color, label in [("target", "#1f77b4", "target"), ("flanker", "#d62728", "flanker")]:
                ss = sub[sub["signal"].eq(signal)]
                if ss.empty:
                    continue
                ax.plot(ss["time"], ss["mean"], color=color, label=label)
                ax.fill_between(ss["time"].to_numpy(float), ss["q25"].to_numpy(float), ss["q75"].to_numpy(float), color=color, alpha=0.18)
            ax.set_title(f"{GROUP_LABEL[group]} incongruent WW trajectory")
            ax.set_xlabel("time (s)")
            ax.set_ylabel("WW state")
            style_ax(ax)
        axes[0].legend(frameon=False, fontsize=8)
        save_fig(fig, "ww_target_flanker_mean_variability_band")

    if not single_source.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, group in zip(axes, GROUPS):
            sub = single_source[(single_source["analysis_group"].eq(group)) & (single_source["congruency"].eq("incongruent"))]
            for _, row in sub.head(6).iterrows():
                ax.plot(row["time"], row["target"], color="#1f77b4", alpha=0.35)
                ax.plot(row["time"], row["flanker"], color="#d62728", alpha=0.35)
            ax.set_title(f"{GROUP_LABEL[group]} single-trial trajectories")
            ax.set_xlabel("time (s)")
            ax.set_ylabel("WW state")
            style_ax(ax)
        save_fig(fig, "ww_single_trial_noise_examples")


def build_trajectory_sources(captured: list[dict[str, Any]], trial: pd.DataFrame, model_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    singles = []
    for cap in captured:
        if cap["model_config_id"] != model_id:
            continue
        group = cap["analysis_group"]
        traj = cap["trajectory"]
        part = trial[(trial["model_config_id"].eq(model_id)) & (trial["analysis_group"].eq(group))].reset_index(drop=True)
        if part.empty or len(part) != traj.shape[0]:
            continue
        target = part["target_label"].to_numpy(int)
        flanker = part["flanker_label"].to_numpy(int)
        idx = np.arange(len(part))[:, None]
        times = np.arange(traj.shape[1])[None, :]
        target_vals = traj[idx, times, target[:, None]]
        flanker_vals = traj[idx, times, flanker[:, None]]
        time = np.arange(traj.shape[1]) * 0.01
        for cong in ["congruent", "incongruent"]:
            mask = part["congruency"].eq(cong).to_numpy(bool)
            if not mask.any():
                continue
            for signal, vals in [("target", target_vals), ("flanker", flanker_vals)]:
                sel = vals[mask]
                for t, sec in enumerate(time):
                    rows.append(
                        {
                            "model_config_id": model_id,
                            "analysis_group": group,
                            "congruency": cong,
                            "signal": signal,
                            "time": sec,
                            "mean": safe_mean(sel[:, t]),
                            "q25": safe_q(sel[:, t], 0.25),
                            "q75": safe_q(sel[:, t], 0.75),
                        }
                    )
            sample_idx = np.where(mask)[0][:3]
            for j in sample_idx:
                singles.append(
                    {
                        "model_config_id": model_id,
                        "analysis_group": group,
                        "congruency": cong,
                        "trial_id": int(part.loc[j, "trial_id"]),
                        "time": time,
                        "target": target_vals[j, :],
                        "flanker": flanker_vals[j, :],
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(singles)


def write_summary(candidate_summary: pd.DataFrame, seed_level: pd.DataFrame, baseline_id: str, selected_ids: list[str], mode: str) -> None:
    best = candidate_summary.iloc[0] if not candidate_summary.empty else None
    baseline_agg = candidate_summary[candidate_summary["model_family"].eq("N0_WR2_current")]
    baseline_seed = seed_level[seed_level["model_config_id"].eq(baseline_id)]
    lines = [
        "# WR2 age-specific intrinsic Wong-Wang noise summary",
        "",
        f"- Run mode: {mode}.",
        f"- Candidate noise settings: {len(candidate_summary)}.",
        f"- Seed-level runs: {len(seed_level)}.",
        "- Current WR2 baseline keeps WW internal noise at 0.0; this run tests intrinsic WW noise directly.",
        "",
        "## Main result",
        "",
    ]
    if best is not None:
        lines += [
            f"- Best aggregate candidate: `{best['candidate_base_id']}`.",
            f"- Young / older WW noise: {best['ww_noise_young']:.3f} / {best['ww_noise_older']:.3f}.",
            f"- Main pass rate across seeds: {best['pass_main_rate']:.2f}.",
            f"- Strict pass rate across seeds: {best['pass_strict_rate']:.2f}.",
            f"- Older RT-tail score: {best.get('older_rt_tail_score_mean', math.nan):.4f}.",
            f"- Young incongruent error: {best.get('young_20_29_incongruent_error_rate_mean', math.nan):.4f}.",
            f"- Older incongruent error: {best.get('older_80_89_incongruent_error_rate_mean', math.nan):.4f}.",
            "",
        ]
    if not baseline_agg.empty and best is not None:
        b = baseline_agg.iloc[0]
        lines += [
            "## Baseline comparison",
            "",
            f"- WR2 baseline main pass rate across seeds: {b.get('pass_main_rate', math.nan):.2f}.",
            f"- WR2 baseline older RT-tail score: {b.get('older_rt_tail_score_mean', math.nan):.4f}.",
            f"- WR2 baseline young incongruent error: {b.get('young_20_29_incongruent_error_rate_mean', math.nan):.4f}.",
            f"- WR2 baseline older incongruent error: {b.get('older_80_89_incongruent_error_rate_mean', math.nan):.4f}.",
            f"- WR2 baseline young congruent error: {b.get('young_20_29_congruent_error_rate_mean', math.nan):.4f}.",
            f"- WR2 baseline older congruent error: {b.get('older_80_89_congruent_error_rate_mean', math.nan):.4f}.",
            "",
        ]
    elif not baseline_seed.empty and best is not None:
        b = baseline_seed.iloc[0]
        lines += [
            "## Baseline comparison",
            "",
            f"- WR2 baseline older RT-tail score: {b.get('older_rt_tail_score', math.nan):.4f}.",
            f"- WR2 baseline young incongruent error: {b.get('young_20_29_incongruent_error_rate', math.nan):.4f}.",
            f"- WR2 baseline older incongruent error: {b.get('older_80_89_incongruent_error_rate', math.nan):.4f}.",
            "",
        ]
    if best is not None:
        if best["model_family"] == "N0_WR2_current":
            conclusion = "本轮没有找到比原始 WR2 更稳的 WW-noise 扩展；内部噪声是理论上必要的补测，但当前范围内没有单独补上 RT 长尾。"
        elif best["ww_noise_older"] >= best["ww_noise_young"] and best["pass_main_rate"] > 0:
            conclusion = "本轮支持把 WW 内部噪声作为年龄差异候选机制继续保留，但仍需看图确认 RT 长尾改善是否不是单纯牺牲错误结构换来的。"
        else:
            conclusion = "本轮找到的是诊断性候选，而不是清楚的年龄噪声解释；需要谨慎汇报。"
        lines += [
            "## Interpretation",
            "",
            f"- {conclusion}",
            "- 若新增噪声改善 RT 长尾但明显提高不一致错误率，则它只能作为补充机制，不能替代 WR2。",
            "- 若新增噪声无法改善老年右尾，则剩余瓶颈更可能在视觉证据形成或非决策/执行阶段。",
            "",
            "## Selected models for figures",
            "",
            *[f"- `{mid}`" for mid in selected_ids],
        ]
    (OUT_DIR / "summaries/age_specific_ww_noise_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_outputs() -> None:
    required = [
        OUT_DIR / "metrics/age_specific_ww_noise_all_candidates.csv",
        OUT_DIR / "metrics/age_specific_ww_noise_best_models.csv",
        OUT_DIR / "metrics/age_specific_ww_noise_seed_level.csv",
        OUT_DIR / "metrics/rt_tail_quantile_comparison.csv",
        OUT_DIR / "metrics/error_caf_preservation_check.csv",
        OUT_DIR / "figures_publication/rt_distribution_human_vs_ww_noise_candidates.png",
        OUT_DIR / "figures_publication/rt_quantile_profile_human_vs_ww_noise_candidates.png",
        OUT_DIR / "figures_publication/caf_human_vs_ww_noise_candidates.png",
        OUT_DIR / "summaries/age_specific_ww_noise_summary.md",
        OUT_DIR / "logs/run_log.txt",
    ]
    missing = [str(p) for p in required if not p.exists() or p.stat().st_size == 0]
    if missing:
        raise AssertionError("Missing required outputs:\n" + "\n".join(missing))
    seed = pd.read_csv(OUT_DIR / "metrics/age_specific_ww_noise_seed_level.csv")
    cand = pd.read_csv(OUT_DIR / "metrics/age_specific_ww_noise_all_candidates.csv")
    if seed.empty or cand.empty:
        raise AssertionError("Age-specific WW noise outputs are empty.")
    for col in ["failure_reason_category", "ww_noise_young", "ww_noise_older", "pass_main", "older_rt_tail_score"]:
        if col not in seed.columns:
            raise AssertionError(f"Missing seed-level column: {col}")
    if seed["failure_reason_category"].isna().any():
        raise AssertionError("Some seed-level rows are missing failure_reason_category.")


def main() -> None:
    args = parse_args()
    ensure_dirs()
    shutil.copy2(Path(__file__).resolve(), OUT_DIR / "scripts" / Path(__file__).name)

    m = load_base_module()
    install_wr2_override(m)
    state = install_age_noise_run_ww_override(m)
    m.check_inputs()
    data = m.load_inputs()
    m.write_input_inventory(data)
    selected_noise = m.selected_time_gap_params(data["readout_rank"])
    specs = candidate_specs(args.mode, args.seeds, args.max_candidates)

    trial_frames = []
    summary_frames = []
    traj_frames = []
    logs = [f"mode={args.mode}", f"seed_level_candidate_count={len(specs)}"]
    for i, spec in enumerate(specs, start=1):
        trials, summary, traj, _adaptive, _lapse = m.run_candidate(data, spec, selected_noise)
        trial_frames.append(trials)
        summary_frames.append(summary)
        traj_frames.append(traj)
        logs.append(
            f"{i}/{len(specs)} {spec['model_config_id']} family={spec['model_family']} "
            f"young_noise={spec['ww_noise_young']:.3f} older_noise={spec['ww_noise_older']:.3f}"
        )

    trials = pd.concat(trial_frames, ignore_index=True)
    per_condition = pd.concat(summary_frames, ignore_index=True)
    baseline_rt_rmse: dict[str, float] = {}
    baseline_rows = per_condition[per_condition["model_config_id"].eq(BASELINE_MODEL_ID)]
    if baseline_rows.empty:
        baseline_rows = per_condition[per_condition["model_family"].eq("N0_WR2_current")]
    for _, row in baseline_rows.iterrows():
        baseline_rt_rmse[f"{row['analysis_group']}::{row['congruency']}"] = float(row["error_rate_by_rt_bin_rmse"])

    per_condition = m.add_scores(per_condition, baseline_rt_rmse)
    seed_level = m.aggregate_model_summary(per_condition)
    pass_fail = m.add_constraints(seed_level, per_condition)
    seed_level = seed_level.merge(
        pass_fail[
            [
                "model_config_id",
                "pass_lenient",
                "pass_main",
                "pass_strict",
                "fail_count_main",
                "first_failed_constraint_main",
                "failure_reason_category",
                "recommended_for_next_search",
            ]
        ],
        on="model_config_id",
        how="left",
    )
    seed_level = flatten_spec_columns(seed_level, specs)
    trials = flatten_spec_columns(trials, specs)
    per_condition = flatten_spec_columns(per_condition, specs)
    seed_level, quant = add_tail_metrics(seed_level, trials)
    candidate_summary = aggregate_candidates(seed_level)
    best_models = candidate_summary.head(20).copy()
    preservation = error_preservation_table(seed_level, per_condition)

    top_seed_ids = select_model_ids(candidate_summary, seed_level)
    caf = pd.concat([caf_table(trials, mid, "human") for mid in top_seed_ids] + [caf_table(trials, mid, "model") for mid in top_seed_ids], ignore_index=True)

    state["captured"] = []
    state["capture"] = True
    capture_ids = top_seed_ids[-1:]
    for spec in specs:
        if spec["model_config_id"] in capture_ids:
            captured_trial, _summary, _traj, _adaptive, _lapse = m.run_candidate(data, spec, selected_noise)
            captured_trial = flatten_spec_columns(captured_trial, specs)
            traj_source, single_source = build_trajectory_sources(state["captured"], captured_trial, spec["model_config_id"])
            break
    else:
        traj_source, single_source = pd.DataFrame(), pd.DataFrame()
    state["capture"] = False

    metrics = OUT_DIR / "metrics"
    candidate_summary.to_csv(metrics / "age_specific_ww_noise_all_candidates.csv", index=False)
    best_models.to_csv(metrics / "age_specific_ww_noise_best_models.csv", index=False)
    seed_level.to_csv(metrics / "age_specific_ww_noise_seed_level.csv", index=False)
    quant.to_csv(metrics / "rt_tail_quantile_comparison.csv", index=False)
    preservation.to_csv(metrics / "error_caf_preservation_check.csv", index=False)
    per_condition.to_csv(metrics / "age_specific_ww_noise_condition_summary.csv", index=False)
    trials[trials["model_config_id"].isin(top_seed_ids)].to_csv(metrics / "age_specific_ww_noise_top_models_trial_level.csv", index=False)
    pd.concat(traj_frames, ignore_index=True).to_csv(metrics / "age_specific_ww_noise_trajectory_mean_summary.csv", index=False)
    caf.to_csv(metrics / "age_specific_ww_noise_caf_source_data.csv", index=False)
    traj_source.to_csv(metrics / "ww_noise_trajectory_variability_source.csv", index=False)
    single_source.to_pickle(metrics / "ww_noise_single_trial_trajectory_source.pkl")

    make_figures(trials, seed_level, candidate_summary, quant, caf, traj_source, single_source)
    write_summary(candidate_summary, seed_level, BASELINE_MODEL_ID, top_seed_ids, args.mode)

    logs.extend(
        [
            f"candidate_setting_count={len(candidate_summary)}",
            f"best_candidate={candidate_summary.iloc[0]['candidate_base_id'] if not candidate_summary.empty else 'none'}",
            f"main_survivor_settings={int((candidate_summary['pass_main_rate'] > 0).sum()) if not candidate_summary.empty else 0}",
            f"strict_survivor_settings={int((candidate_summary['pass_strict_rate'] > 0).sum()) if not candidate_summary.empty else 0}",
        ]
    )
    (OUT_DIR / "logs/run_log.txt").write_text("\n".join(logs) + "\n", encoding="utf-8")
    validate_outputs()


if __name__ == "__main__":
    main()
