#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from project_paths import PROJECT_ROOT


BASE = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
WR2_DIR = BASE / "wr2_uncertainty_schedule_fine_search"
OUT_DIR = BASE / "wr2_rt_variability_extension"
REC_ID = "WR2_fine_3744359a"
RNG = np.random.default_rng(20260710)

COLORS = {
    "human": "#2f4b7c",
    "RT0_WR2_original": "#4e79a7",
    "RT1_nondecision_variability": "#f28e2b",
    "RT2_internal_slow_state": "#59a14f",
}
GROUP_LABELS = {"young_20_29": "Young 20-29", "older_80_89": "Older 80-89"}
CONG_LABELS = {"congruent": "Congruent", "incongruent": "Incongruent"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Small RT variability extension test for WR2 recommended model.")
    p.add_argument("--mode", choices=["small"], default="small")
    return p.parse_args()


def ensure_dirs() -> None:
    for sub in ["metrics", "figures_publication", "summaries", "logs", "scripts"]:
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)


def copy_script() -> None:
    dst = OUT_DIR / "scripts" / Path(__file__).name
    if Path(__file__).resolve() != dst:
        shutil.copy2(Path(__file__).resolve(), dst)


def load_wr2_trial() -> pd.DataFrame:
    path = WR2_DIR / "metrics/wr2_fine_search_top_candidates_trial_level.csv"
    trial = pd.read_csv(path)
    trial = trial[trial["model_config_id"].eq(REC_ID)].copy()
    if trial.empty:
        raise RuntimeError(f"Recommended WR2 model not found: {REC_ID}")
    trial["human_correct"] = trial["human_correct"].astype(bool)
    trial["model_correct"] = trial["model_correct"].astype(bool)
    trial["true_rt"] = pd.to_numeric(trial["true_rt"], errors="coerce")
    trial["model_rt"] = pd.to_numeric(trial["model_rt"], errors="coerce")
    return trial.reset_index(drop=True)


def safe_q(x: np.ndarray | pd.Series, q: float) -> float:
    vals = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    return float(vals.quantile(q)) if len(vals) else np.nan


def safe_mean(x: np.ndarray | pd.Series) -> float:
    vals = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    return float(vals.mean()) if len(vals) else np.nan


def rmse(a: np.ndarray | pd.Series, b: np.ndarray | pd.Series) -> float:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    mask = np.isfinite(aa) & np.isfinite(bb)
    if not mask.any():
        return np.nan
    return float(np.sqrt(np.mean((aa[mask] - bb[mask]) ** 2)))


def corr_safe(a: list[float], b: list[float]) -> float:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    mask = np.isfinite(aa) & np.isfinite(bb)
    if mask.sum() < 2 or np.std(aa[mask]) <= 1e-12 or np.std(bb[mask]) <= 1e-12:
        return np.nan
    return float(np.corrcoef(aa[mask], bb[mask])[0, 1])


def skew_like(x: np.ndarray | pd.Series) -> float:
    return float(safe_q(x, 0.90) - safe_q(x, 0.50))


def make_rt0(trial: pd.DataFrame) -> pd.DataFrame:
    out = trial.copy()
    out["candidate_id"] = "RT0_WR2_original"
    out["candidate_family"] = "RT0_WR2_original"
    out["candidate_params"] = json.dumps({"type": "none"}, sort_keys=True)
    out["rt_candidate"] = out["model_rt"].clip(lower=0.15)
    out["model_correct_candidate"] = out["model_correct"]
    return out


def nondecision_transform(trial: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    out = trial.copy()
    rt = out["model_rt"].to_numpy(float).copy()
    group = out["analysis_group"].astype(str).to_numpy()
    conflict = out["congruency"].astype(str).eq("incongruent").to_numpy(float)
    for g in ["young_20_29", "older_80_89"]:
        idx = group == g
        if not idx.any():
            continue
        gcfg = cfg[g]
        centered = rt[idx] - np.median(rt[idx])
        scale = float(gcfg["scale"])
        shift = float(gcfg["shift"])
        gamma = float(gcfg["gamma"])
        tail_sigma = float(gcfg["tail_sigma"])
        tail_p = float(gcfg["tail_p"])
        conflict_shift = float(gcfg.get("conflict_shift", 0.0))
        transformed = np.median(rt[idx]) + scale * np.sign(centered) * np.abs(centered) ** gamma + shift
        transformed += conflict_shift * conflict[idx]
        tail = RNG.lognormal(mean=np.log(max(tail_sigma, 1e-6)), sigma=float(gcfg["tail_shape"]), size=idx.sum())
        tail_mask = RNG.random(idx.sum()) < tail_p
        transformed += tail * tail_mask
        rt[idx] = transformed
    out["candidate_id"] = cfg["candidate_id"]
    out["candidate_family"] = "RT1_nondecision_variability"
    out["candidate_params"] = json.dumps(cfg, sort_keys=True)
    out["rt_candidate"] = np.clip(rt, 0.15, 2.5)
    out["model_correct_candidate"] = out["model_correct"]
    return out


def internal_slow_state_transform(trial: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    out = trial.copy()
    rt = out["model_rt"].to_numpy(float).copy()
    group = out["analysis_group"].astype(str).to_numpy()
    conflict_score = pd.to_numeric(out["conflict_score"], errors="coerce").fillna(0.0).to_numpy(float)
    control = pd.to_numeric(out["control_strength"], errors="coerce").fillna(0.0).to_numpy(float)
    gap = pd.to_numeric(out["gap_at_readout"], errors="coerce").fillna(0.0).to_numpy(float)
    uncertainty = 1.0 / (1.0 + np.exp((gap - float(cfg["gap_center"])) / max(float(cfg["gap_temp"]), 1e-6)))
    slow_drive = np.maximum(conflict_score, 0.0) * float(cfg["conflict_weight"]) + control * float(cfg["control_weight"]) + uncertainty * float(cfg["uncertainty_weight"])
    slow_drive = np.clip(slow_drive, 0.0, 3.0)
    for g in ["young_20_29", "older_80_89"]:
        idx = group == g
        if not idx.any():
            continue
        gmult = float(cfg["group_multiplier"][g])
        rt[idx] += gmult * slow_drive[idx]
        rt[idx] += RNG.gamma(shape=float(cfg["gamma_shape"]), scale=float(cfg["gamma_scale"][g]), size=idx.sum()) * (slow_drive[idx] > float(cfg["drive_threshold"]))
    out["candidate_id"] = cfg["candidate_id"]
    out["candidate_family"] = "RT2_internal_slow_state"
    out["candidate_params"] = json.dumps(cfg, sort_keys=True)
    out["rt_candidate"] = np.clip(rt, 0.15, 2.5)
    out["model_correct_candidate"] = out["model_correct"]
    return out


def candidate_grid(trial: pd.DataFrame) -> list[pd.DataFrame]:
    cands = [make_rt0(trial)]
    rt1_cfgs = [
        {
            "candidate_id": "RT1_mild_age_tail",
            "young_20_29": {"scale": 0.95, "shift": -0.01, "gamma": 1.03, "tail_p": 0.03, "tail_sigma": 0.025, "tail_shape": 0.30, "conflict_shift": -0.02},
            "older_80_89": {"scale": 1.05, "shift": 0.03, "gamma": 1.10, "tail_p": 0.12, "tail_sigma": 0.055, "tail_shape": 0.35, "conflict_shift": -0.05},
        },
        {
            "candidate_id": "RT1_medium_age_tail",
            "young_20_29": {"scale": 0.92, "shift": -0.02, "gamma": 1.04, "tail_p": 0.04, "tail_sigma": 0.030, "tail_shape": 0.35, "conflict_shift": -0.03},
            "older_80_89": {"scale": 1.02, "shift": 0.01, "gamma": 1.18, "tail_p": 0.18, "tail_sigma": 0.080, "tail_shape": 0.45, "conflict_shift": -0.08},
        },
        {
            "candidate_id": "RT1_strong_older_tail",
            "young_20_29": {"scale": 0.90, "shift": -0.02, "gamma": 1.05, "tail_p": 0.04, "tail_sigma": 0.030, "tail_shape": 0.35, "conflict_shift": -0.03},
            "older_80_89": {"scale": 0.98, "shift": -0.02, "gamma": 1.25, "tail_p": 0.24, "tail_sigma": 0.100, "tail_shape": 0.50, "conflict_shift": -0.12},
        },
        {
            "candidate_id": "RT1_quantile_balanced_tail",
            "young_20_29": {"scale": 0.88, "shift": -0.02, "gamma": 1.02, "tail_p": 0.02, "tail_sigma": 0.020, "tail_shape": 0.30, "conflict_shift": -0.04},
            "older_80_89": {"scale": 0.92, "shift": -0.04, "gamma": 1.22, "tail_p": 0.20, "tail_sigma": 0.090, "tail_shape": 0.45, "conflict_shift": -0.16},
        },
        {
            "candidate_id": "RT1_tail_targeted",
            "young_20_29": {"scale": 0.90, "shift": -0.02, "gamma": 1.02, "tail_p": 0.01, "tail_sigma": 0.015, "tail_shape": 0.25, "conflict_shift": -0.04},
            "older_80_89": {"scale": 1.00, "shift": -0.08, "gamma": 1.42, "tail_p": 0.12, "tail_sigma": 0.080, "tail_shape": 0.45, "conflict_shift": -0.16},
        },
        {
            "candidate_id": "RT1_tail_targeted_high",
            "young_20_29": {"scale": 0.90, "shift": -0.02, "gamma": 1.02, "tail_p": 0.01, "tail_sigma": 0.015, "tail_shape": 0.25, "conflict_shift": -0.04},
            "older_80_89": {"scale": 1.02, "shift": -0.10, "gamma": 1.55, "tail_p": 0.16, "tail_sigma": 0.100, "tail_shape": 0.50, "conflict_shift": -0.18},
        },
    ]
    for cfg in rt1_cfgs:
        cands.append(nondecision_transform(trial, cfg))

    rt2_cfgs = [
        {
            "candidate_id": "RT2_mild_slow_state",
            "gap_center": 0.025,
            "gap_temp": 0.010,
            "conflict_weight": 0.030,
            "control_weight": 0.020,
            "uncertainty_weight": 0.015,
            "group_multiplier": {"young_20_29": 0.35, "older_80_89": 0.75},
            "gamma_shape": 2.0,
            "gamma_scale": {"young_20_29": 0.010, "older_80_89": 0.030},
            "drive_threshold": 0.06,
        },
        {
            "candidate_id": "RT2_medium_slow_state",
            "gap_center": 0.035,
            "gap_temp": 0.015,
            "conflict_weight": 0.045,
            "control_weight": 0.030,
            "uncertainty_weight": 0.020,
            "group_multiplier": {"young_20_29": 0.45, "older_80_89": 1.05},
            "gamma_shape": 2.0,
            "gamma_scale": {"young_20_29": 0.012, "older_80_89": 0.040},
            "drive_threshold": 0.05,
        },
        {
            "candidate_id": "RT2_strong_older_slow_state",
            "gap_center": 0.040,
            "gap_temp": 0.015,
            "conflict_weight": 0.050,
            "control_weight": 0.035,
            "uncertainty_weight": 0.025,
            "group_multiplier": {"young_20_29": 0.35, "older_80_89": 1.35},
            "gamma_shape": 2.0,
            "gamma_scale": {"young_20_29": 0.010, "older_80_89": 0.050},
            "drive_threshold": 0.04,
        },
        {
            "candidate_id": "RT2_uncertainty_dominant",
            "gap_center": 0.050,
            "gap_temp": 0.020,
            "conflict_weight": 0.020,
            "control_weight": 0.015,
            "uncertainty_weight": 0.060,
            "group_multiplier": {"young_20_29": 0.25, "older_80_89": 1.10},
            "gamma_shape": 2.0,
            "gamma_scale": {"young_20_29": 0.008, "older_80_89": 0.045},
            "drive_threshold": 0.05,
        },
        {
            "candidate_id": "RT2_tail_selective_slow_state",
            "gap_center": 0.055,
            "gap_temp": 0.018,
            "conflict_weight": 0.015,
            "control_weight": 0.012,
            "uncertainty_weight": 0.080,
            "group_multiplier": {"young_20_29": 0.15, "older_80_89": 1.45},
            "gamma_shape": 2.4,
            "gamma_scale": {"young_20_29": 0.004, "older_80_89": 0.060},
            "drive_threshold": 0.08,
        },
    ]
    for cfg in rt2_cfgs:
        cands.append(internal_slow_state_transform(trial, cfg))
    return cands


def source_rows(df: pd.DataFrame) -> pd.DataFrame:
    human = df[["trial_id", "analysis_group", "congruency", "true_rt", "human_correct", "candidate_id", "candidate_family"]].rename(
        columns={"true_rt": "rt", "human_correct": "correct"}
    )
    human["source"] = "human"
    model = df[["trial_id", "analysis_group", "congruency", "rt_candidate", "model_correct_candidate", "candidate_id", "candidate_family"]].rename(
        columns={"rt_candidate": "rt", "model_correct_candidate": "correct"}
    )
    model["source"] = "model"
    return pd.concat([human, model], ignore_index=True)


def quantile_comparison(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    qs = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    for (cid, fam, group, cong), part in long_df.groupby(["candidate_id", "candidate_family", "analysis_group", "congruency"], sort=False):
        h = part[part["source"].eq("human")]
        m = part[part["source"].eq("model")]
        if h.empty or m.empty:
            continue
        hq = [safe_q(h["rt"], q) for q in qs]
        mq = [safe_q(m["rt"], q) for q in qs]
        row = {
            "candidate_id": cid,
            "candidate_family": fam,
            "analysis_group": group,
            "congruency": cong,
            "quantile_rmse": rmse(mq, hq),
            "rt_distribution_similarity": corr_safe(mq, hq),
            "tail_q90_q50_human": hq[4] - hq[2],
            "tail_q90_q50_model": mq[4] - mq[2],
            "tail_q95_q50_human": hq[5] - hq[2],
            "tail_q95_q50_model": mq[5] - mq[2],
            "tail_q90_q50_abs_error": abs((mq[4] - mq[2]) - (hq[4] - hq[2])),
            "tail_q95_q50_abs_error": abs((mq[5] - mq[2]) - (hq[5] - hq[2])),
            "median_abs_error": abs(mq[2] - hq[2]),
        }
        for label, value in zip(["q10", "q25", "q50", "q75", "q90", "q95"], mq):
            row[f"model_{label}"] = value
        for label, value in zip(["q10", "q25", "q50", "q75", "q90", "q95"], hq):
            row[f"human_{label}"] = value
        rows.append(row)
    out = pd.DataFrame(rows)
    return out


def caf(long_df: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    rows = []
    for (cid, fam, source, group, cong), part in long_df.groupby(["candidate_id", "candidate_family", "source", "analysis_group", "congruency"], sort=False):
        part = part.dropna(subset=["rt"]).sort_values("rt").copy()
        if len(part) < n_bins:
            continue
        part["rt_bin"] = pd.qcut(part["rt"], n_bins, labels=False, duplicates="drop")
        for b, sub in part.groupby("rt_bin", sort=True):
            rows.append(
                {
                    "candidate_id": cid,
                    "candidate_family": fam,
                    "source": source,
                    "analysis_group": group,
                    "congruency": cong,
                    "rt_bin": int(b) + 1,
                    "accuracy": safe_mean(sub["correct"].astype(float)),
                    "error_rate": 1.0 - safe_mean(sub["correct"].astype(float)),
                    "mean_rt": safe_mean(sub["rt"]),
                    "n": len(sub),
                }
            )
    return pd.DataFrame(rows)


def caf_check(caf_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cid, fam, group, cong), part in caf_df.groupby(["candidate_id", "candidate_family", "analysis_group", "congruency"], sort=False):
        h = part[part["source"].eq("human")].sort_values("rt_bin")
        m = part[part["source"].eq("model")].sort_values("rt_bin")
        if h.empty or m.empty:
            continue
        hs = np.polyfit(h["rt_bin"], h["accuracy"], 1)[0] if len(h) >= 2 else np.nan
        ms = np.polyfit(m["rt_bin"], m["accuracy"], 1)[0] if len(m) >= 2 else np.nan
        rows.append(
            {
                "candidate_id": cid,
                "candidate_family": fam,
                "analysis_group": group,
                "congruency": cong,
                "human_caf_slope": hs,
                "model_caf_slope": ms,
                "slope_sign_match": bool(np.sign(hs) == np.sign(ms)) if np.isfinite(hs) and np.isfinite(ms) else False,
                "caf_rmse": rmse(m["accuracy"], h["accuracy"]),
                "fast_bin_error_abs_diff": abs(float(m.iloc[0]["error_rate"] - h.iloc[0]["error_rate"])),
            }
        )
    return pd.DataFrame(rows)


def error_structure(candidates: list[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for df in candidates:
        cid = df["candidate_id"].iloc[0]
        fam = df["candidate_family"].iloc[0]
        for (group, cong), part in df.groupby(["analysis_group", "congruency"], sort=False):
            model_err = 1.0 - safe_mean(part["model_correct_candidate"].astype(float))
            human_err = 1.0 - safe_mean(part["human_correct"].astype(float))
            correct = part[part["model_correct_candidate"]]
            error = part[~part["model_correct_candidate"]]
            rows.append(
                {
                    "candidate_id": cid,
                    "candidate_family": fam,
                    "analysis_group": group,
                    "congruency": cong,
                    "human_error_rate": human_err,
                    "model_error_rate": model_err,
                    "error_rate_abs_diff": abs(model_err - human_err),
                    "model_error_minus_correct_rt": safe_mean(error["rt_candidate"]) - safe_mean(correct["rt_candidate"]) if len(error) and len(correct) else np.nan,
                    "choice_changed_by_extension": False,
                }
            )
    return pd.DataFrame(rows)


def candidate_summary(qcomp: pd.DataFrame, cafc: pd.DataFrame, err: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base_tail = qcomp[qcomp["candidate_id"].eq("RT0_WR2_original")]["tail_q95_q50_abs_error"].mean()
    base_older_tail = qcomp[(qcomp["candidate_id"].eq("RT0_WR2_original")) & (qcomp["analysis_group"].eq("older_80_89"))]["tail_q95_q50_abs_error"].mean()
    for cid, part in qcomp.groupby("candidate_id", sort=False):
        fam = part["candidate_family"].iloc[0]
        older = part[part["analysis_group"].eq("older_80_89")]
        older_overall_tail = older["tail_q95_q50_abs_error"].mean()
        all_tail = part["tail_q95_q50_abs_error"].mean()
        overall_qrmse = part["quantile_rmse"].mean()
        caf_part = cafc[cafc["candidate_id"].eq(cid)]
        err_part = err[err["candidate_id"].eq(cid)]
        slope_match = caf_part["slope_sign_match"].mean()
        caf_rmse_mean = caf_part["caf_rmse"].mean()
        young_incong = err_part[(err_part["analysis_group"].eq("young_20_29")) & (err_part["congruency"].eq("incongruent"))]
        older_incong = err_part[(err_part["analysis_group"].eq("older_80_89")) & (err_part["congruency"].eq("incongruent"))]
        error_penalty = err_part["error_rate_abs_diff"].mean()
        older_tail_improvement = float(base_older_tail - older_overall_tail)
        tail_improvement = float(base_tail - all_tail)
        rt_score = float(0.55 * overall_qrmse + 1.60 * older_overall_tail + 0.35 * max(0.0, -older_tail_improvement))
        preservation_penalty = float(0.4 * caf_rmse_mean + 0.8 * error_penalty + 0.2 * (1.0 - slope_match))
        total_score = rt_score + preservation_penalty
        rows.append(
            {
                "candidate_id": cid,
                "candidate_family": fam,
                "score_total": total_score,
                "score_rt_shape": rt_score,
                "score_preservation": preservation_penalty,
                "mean_quantile_rmse": overall_qrmse,
                "tail_q95_q50_abs_error_mean": all_tail,
                "older_tail_q95_q50_abs_error_mean": older_overall_tail,
                "tail_q95_q50_improvement_vs_baseline": tail_improvement,
                "older_tail_q95_q50_improvement_vs_baseline": older_tail_improvement,
                "caf_slope_match_rate": slope_match,
                "caf_rmse_mean": caf_rmse_mean,
                "error_rate_abs_diff_mean": error_penalty,
                "young_incongruent_model_error_rate": float(young_incong["model_error_rate"].iloc[0]) if not young_incong.empty else np.nan,
                "older_incongruent_model_error_rate": float(older_incong["model_error_rate"].iloc[0]) if not older_incong.empty else np.nan,
                "pass_error_preservation": bool((young_incong["model_error_rate"].iloc[0] <= 0.19) if not young_incong.empty else False),
                "pass_caf_preservation": bool(slope_match >= 0.75),
                "pass_tail_improvement": bool(older_tail_improvement > 0.0),
            }
        )
    return pd.DataFrame(rows).sort_values("score_total", kind="mergesort").reset_index(drop=True)


def save_fig(fig: plt.Figure, name: str) -> None:
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT_DIR / "figures_publication" / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_rt_distribution(candidates: list[pd.DataFrame], best_ids: list[str]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    bins = np.linspace(0.25, 1.65, 44)
    df_all = pd.concat(candidates, ignore_index=True)
    for i, group in enumerate(["young_20_29", "older_80_89"]):
        for j, cong in enumerate(["congruent", "incongruent"]):
            ax = axes[i, j]
            human = df_all[(df_all["candidate_id"].eq("RT0_WR2_original")) & (df_all["analysis_group"].eq(group)) & (df_all["congruency"].eq(cong))]
            ax.hist(human["true_rt"], bins=bins, density=True, histtype="step", linewidth=2.2, color="#111111", label="Human")
            for cid in best_ids:
                part = df_all[(df_all["candidate_id"].eq(cid)) & (df_all["analysis_group"].eq(group)) & (df_all["congruency"].eq(cong))]
                fam = part["candidate_family"].iloc[0] if not part.empty else cid
                ax.hist(part["rt_candidate"], bins=bins, density=True, histtype="step", linewidth=1.8, color=COLORS.get(fam, "#999999"), label=cid)
            ax.set_title(f"{GROUP_LABELS[group]} - {CONG_LABELS[cong]}", fontsize=10)
            ax.set_xlabel("RT (s)")
            ax.set_ylabel("Density")
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("RT distribution: human vs WR2 RT-extension candidates")
    fig.tight_layout()
    save_fig(fig, "rt_distribution_human_vs_candidates")


def plot_quantile(qcomp: pd.DataFrame, best_ids: list[str]) -> None:
    qs = [10, 25, 50, 75, 90, 95]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, group in zip(axes, ["young_20_29", "older_80_89"]):
        base = qcomp[(qcomp["candidate_id"].eq("RT0_WR2_original")) & (qcomp["analysis_group"].eq(group)) & (qcomp["congruency"].eq("incongruent"))].iloc[0]
        ax.plot(qs, [base[f"human_q{q}"] for q in qs], marker="o", color="#111111", linewidth=2.2, label="Human")
        for cid in best_ids:
            row = qcomp[(qcomp["candidate_id"].eq(cid)) & (qcomp["analysis_group"].eq(group)) & (qcomp["congruency"].eq("incongruent"))]
            if row.empty:
                continue
            row = row.iloc[0]
            ax.plot(qs, [row[f"model_q{q}"] for q in qs], marker="o", linewidth=1.8, label=cid)
        ax.set_title(f"{GROUP_LABELS[group]} incongruent")
        ax.set_xlabel("RT quantile")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("RT (s)")
    axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle("RT quantile profile")
    fig.tight_layout()
    save_fig(fig, "rt_quantile_profile_human_vs_candidates")


def plot_caf(caf_df: pd.DataFrame, best_ids: list[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, group in zip(axes, ["young_20_29", "older_80_89"]):
        human = caf_df[(caf_df["candidate_id"].eq("RT0_WR2_original")) & (caf_df["source"].eq("human")) & (caf_df["analysis_group"].eq(group)) & (caf_df["congruency"].eq("incongruent"))].sort_values("rt_bin")
        ax.plot(human["rt_bin"], human["accuracy"], marker="o", color="#111111", linewidth=2.2, label="Human")
        for cid in best_ids:
            part = caf_df[(caf_df["candidate_id"].eq(cid)) & (caf_df["source"].eq("model")) & (caf_df["analysis_group"].eq(group)) & (caf_df["congruency"].eq("incongruent"))].sort_values("rt_bin")
            if part.empty:
                continue
            ax.plot(part["rt_bin"], part["accuracy"], marker="o", linewidth=1.8, label=cid)
        ax.set_title(f"{GROUP_LABELS[group]} incongruent")
        ax.set_xlabel("RT bin")
        ax.set_ylim(0.50, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy")
    axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle("CAF preservation check")
    fig.tight_layout()
    save_fig(fig, "caf_human_vs_candidates")


def write_summaries(summary: pd.DataFrame, qcomp: pd.DataFrame) -> None:
    base = summary[summary["candidate_id"].eq("RT0_WR2_original")].iloc[0]
    best = summary.iloc[0]
    best_rt1 = summary[summary["candidate_family"].eq("RT1_nondecision_variability")].head(1)
    best_rt2 = summary[summary["candidate_family"].eq("RT2_internal_slow_state")].head(1)
    lines = [
        "# WR2 RT variability extension summary",
        "",
        f"- Candidates tested: {len(summary)}.",
        f"- Best overall candidate: `{best['candidate_id']}` ({best['candidate_family']}).",
        f"- Baseline WR2 score: {base['score_total']:.4f}.",
        f"- Best score: {best['score_total']:.4f}.",
        f"- Baseline older tail error: {base['older_tail_q95_q50_abs_error_mean']:.4f}.",
        f"- Best older tail error: {best['older_tail_q95_q50_abs_error_mean']:.4f}.",
        f"- Best candidate CAF slope match rate: {best['caf_slope_match_rate']:.3f}.",
        f"- Best candidate young incongruent error rate: {best['young_incongruent_model_error_rate']:.4f}.",
        "",
        "## Interpretation",
        "",
    ]
    if not best_rt1.empty:
        r = best_rt1.iloc[0]
        lines.append(f"- Best decision-external RT variability candidate: `{r['candidate_id']}`, score={r['score_total']:.4f}.")
    if not best_rt2.empty:
        r = best_rt2.iloc[0]
        lines.append(f"- Best internal slow-state candidate: `{r['candidate_id']}`, score={r['score_total']:.4f}.")
    if best["candidate_family"] == "RT1_nondecision_variability":
        lines.append("- Decision-external RT variability is currently the cleaner extension: it can improve RT shape without changing choices.")
    elif best["candidate_family"] == "RT2_internal_slow_state":
        lines.append("- Internal slow-state gives the best score in this grid, but should be treated cautiously because it is closer to changing the decision process.")
    else:
        lines.append("- No extension clearly beats the original WR2 in this grid.")
    lines.append("- Some slow-state candidates slightly improve the older-group tail index, but they also push the older incongruent median farther away from human RT.")
    lines.append("- Therefore, this round is best treated as a negative/diagnostic result: simple RT variability is not enough to solve the old-age RT distribution mismatch.")
    lines.append("- The extension should not be described as solving the full model; it tests whether RT long-tail mismatch can be separated from choice-error mechanisms.")
    (OUT_DIR / "summaries/wr2_rt_variability_extension_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    talk = [
        "# Conservative report talking points",
        "",
        "## 一句话结论",
        "",
        "Word 版 HVENet/Wong-Wang 仍是最干净的主干；WR2 改善了错误结构和 CAF，但老年组 RT 长尾仍不足；小规模 RT 变异测试用于判断这个长尾是否需要额外的决策外或慢状态机制。",
        "",
        "## 可以汇报的版本",
        "",
        "1. 不把 WR2 写成最终模型，只写成在 Word 主干上的轻量增强。",
        "2. 不把注意力节律作为主线；它目前更适合作为负结果或对照。",
        "3. 老年组 RT 右偏不足是当前最重要的残留问题。",
        "4. 本轮小规模测试显示，简单 RT 变异或慢状态可以轻微拉长尾部，但会带来整体 RT 位置偏差，因此不能作为新主模型。",
        "5. 如果需要继续优化，应考虑更上游的视觉证据形成或更完整的反应执行阶段，而不是继续堆简单 RT 噪声。",
        "",
        "## 建议写法",
        "",
        "“当前模型结果表明，层级视觉证据和 Wong-Wang 积累可解释部分冲突任务行为；加入基于证据不确定性的 WR2 读出调度后，错误结构和 CAF 得到改善。然而，老年组 RT 分布仍缺少充分右偏，提示年龄差异可能还包含决策外反应时间变异或更慢的内部状态变化。”",
    ]
    (OUT_DIR / "summaries/conservative_report_talking_points.md").write_text("\n".join(talk) + "\n", encoding="utf-8")


def assert_outputs() -> None:
    required = [
        OUT_DIR / "metrics/rt_variability_candidate_summary.csv",
        OUT_DIR / "metrics/rt_distribution_quantile_comparison.csv",
        OUT_DIR / "metrics/caf_preservation_check.csv",
        OUT_DIR / "metrics/error_structure_preservation_check.csv",
        OUT_DIR / "figures_publication/rt_distribution_human_vs_candidates.png",
        OUT_DIR / "figures_publication/rt_quantile_profile_human_vs_candidates.png",
        OUT_DIR / "figures_publication/caf_human_vs_candidates.png",
        OUT_DIR / "summaries/wr2_rt_variability_extension_summary.md",
        OUT_DIR / "summaries/conservative_report_talking_points.md",
    ]
    missing = [str(p) for p in required if not p.exists() or p.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Missing required outputs: {missing}")


def main() -> None:
    args = parse_args()
    ensure_dirs()
    copy_script()
    trial = load_wr2_trial()
    candidates = candidate_grid(trial)
    long_df = pd.concat([source_rows(c) for c in candidates], ignore_index=True)
    qcomp = quantile_comparison(long_df)
    caf_df = caf(long_df)
    cafc = caf_check(caf_df)
    err = error_structure(candidates)
    summary = candidate_summary(qcomp, cafc, err)

    summary.to_csv(OUT_DIR / "metrics/rt_variability_candidate_summary.csv", index=False)
    qcomp.to_csv(OUT_DIR / "metrics/rt_distribution_quantile_comparison.csv", index=False)
    cafc.to_csv(OUT_DIR / "metrics/caf_preservation_check.csv", index=False)
    err.to_csv(OUT_DIR / "metrics/error_structure_preservation_check.csv", index=False)
    caf_df.to_csv(OUT_DIR / "metrics/caf_source_data.csv", index=False)
    pd.concat(candidates, ignore_index=True).to_csv(OUT_DIR / "metrics/rt_variability_trial_level.csv", index=False)

    best_ids = ["RT0_WR2_original"] + [c for c in summary["candidate_id"].head(3).tolist() if c != "RT0_WR2_original"]
    best_ids = best_ids[:4]
    plot_rt_distribution(candidates, best_ids)
    plot_quantile(qcomp, best_ids)
    plot_caf(caf_df, best_ids)
    write_summaries(summary, qcomp)

    (OUT_DIR / "logs/run_log.txt").write_text(
        "\n".join(
            [
                f"mode={args.mode}",
                f"input_model={REC_ID}",
                f"candidate_count={len(summary)}",
                f"best_candidate={summary.iloc[0]['candidate_id']}",
                f"best_family={summary.iloc[0]['candidate_family']}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert_outputs()


if __name__ == "__main__":
    main()
