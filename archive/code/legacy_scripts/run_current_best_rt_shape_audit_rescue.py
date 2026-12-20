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

from project_paths import PROJECT_ROOT  # noqa: E402

BASE_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
CUR_DIR = BASE_DIR / "current_best_model_one_round_optimization"
READOUT_DIR = BASE_DIR / "readout_choice_uncertainty_mechanism_comparison"
OUT_DIR = BASE_DIR / "current_best_rt_shape_audit_rescue"
SEED = 20260605


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RT-shape audit and RT-only rescue for current-best exploratory model.")
    p.add_argument("--mode", choices=["small"], default="small")
    return p.parse_args()


def ensure_dirs() -> Dict[str, Path]:
    dirs = {
        "root": OUT_DIR,
        "metrics": OUT_DIR / "metrics",
        "figures_publication": OUT_DIR / "figures_publication",
        "summaries": OUT_DIR / "summaries",
        "logs": OUT_DIR / "logs",
        "scripts": OUT_DIR / "scripts",
        "selected_rt_rescue_model": OUT_DIR / "selected_rt_rescue_model",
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


def wasserstein_1d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return math.nan
    q = np.linspace(0, 1, max(len(a), len(b)))
    aq = np.quantile(a, q)
    bq = np.quantile(b, q)
    return float(np.mean(np.abs(aq - bq)))


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return math.nan
    grid = np.sort(np.unique(np.concatenate([a, b])))
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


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
    selected_dir = CUR_DIR / "selected_model"
    data: Dict[str, Any] = {}
    data["selection"] = json.loads((selected_dir / "current_best_model_selection.json").read_text(encoding="utf-8"))
    data["metrics"] = pd.read_csv(selected_dir / "current_best_model_metrics.csv")
    data["trial"] = pd.read_csv(selected_dir / "current_best_model_trial_level.csv")
    data["traj"] = pd.read_csv(selected_dir / "current_best_model_trajectory_diagnostics.csv")
    data["readme"] = (selected_dir / "current_best_model_readme.md").read_text(encoding="utf-8")
    data["human_ref"] = pd.read_csv(READOUT_DIR / "metrics/human_reference_rt_error_metrics.csv")
    data["human_ref"] = data["human_ref"][data["human_ref"]["source"].eq("human")].copy()
    data["old_best"] = pd.read_csv(BASE_DIR / "fitting/representative_trial_level_predictions.csv")
    return data


def write_inventory(data: Dict[str, Any]) -> None:
    trial = data["trial"]
    lines = [
        "# RT shape audit input inventory",
        "",
        "## Inputs used",
        "",
        "- `selected_model/current_best_model_selection.json`",
        "- `selected_model/current_best_model_metrics.csv`",
        "- `selected_model/current_best_model_trial_level.csv`",
        "- `selected_model/current_best_model_trajectory_diagnostics.csv`",
        "- `selected_model/current_best_model_readme.md`",
        "- `readout_choice_uncertainty_mechanism_comparison/metrics/human_reference_rt_error_metrics.csv`",
        "- previous representative trial-level predictions for older reference RT shape context",
        "",
        "## Data completeness",
        "",
        f"- current-best trial-level rows: {len(trial)}",
        f"- columns include human/model separation: {'human_correct' in trial.columns and 'model_correct' in trial.columns}",
        f"- columns include age group split: {'analysis_group' in trial.columns}",
        f"- columns include congruency split: {'congruency' in trial.columns}",
        f"- columns include RT values: {'true_rt' in trial.columns and 'model_rt' in trial.columns}",
        "",
        "## Audit viability",
        "",
        "- The selected current-best files are complete enough to compute RT quantiles, CAF, correct/error RT comparisons, and RT-bin error profiles without reconstructing the model choice stage.",
        "- RT rescue candidates in this round only remap `model_rt`; they do not change final choice, accuracy, or condition membership.",
        "",
        "## Limits",
        "",
        "- If CAF-A is already wrong in within-model rank order, monotonic RT transforms can improve scale or spread but cannot fix the underlying speed-accuracy relation.",
        "- If older congruent error counts are too small, fast-error conclusions for older adults remain weak-evidence rather than decisive.",
    ]
    (OUT_DIR / "summaries/rt_shape_audit_input_inventory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_human_model_source(trial: pd.DataFrame) -> pd.DataFrame:
    out = trial.copy()
    if "pred_rt" in out.columns and "model_rt" not in out.columns:
        out = out.rename(columns={"pred_rt": "model_rt"})
    if "pred_choice" in out.columns and "model_choice" not in out.columns:
        out = out.rename(columns={"pred_choice": "model_choice"})
    return out


def quantile_rows(trial: pd.DataFrame, rescue_name: str, rt_col: str) -> pd.DataFrame:
    rows = []
    probs = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    for source, corr_col in [("human", "human_correct"), ("model", "model_correct")]:
        use_rt_col = "true_rt" if source == "human" else rt_col
        for group in sorted(trial["analysis_group"].astype(str).unique()):
            g = trial[trial["analysis_group"].eq(group)].copy()
            for cong in ["congruent", "incongruent"]:
                gc = g[g["congruency"].astype(str).eq(cong)].copy()
                if gc.empty:
                    continue
                rows.append(_quantile_record(gc, rescue_name, source, group, cong, "all", use_rt_col, corr_col, probs))
                for label, mask in [("correct", gc[corr_col].astype(bool)), ("error", ~gc[corr_col].astype(bool))]:
                    part = gc[mask].copy()
                    if part.empty:
                        continue
                    rows.append(_quantile_record(part, rescue_name, source, group, cong, label, use_rt_col, corr_col, probs))
    return pd.DataFrame(rows)


def _quantile_record(df: pd.DataFrame, rescue_name: str, source: str, group: str, cong: str, correctness: str, rt_col: str, corr_col: str, probs: List[float]) -> Dict[str, Any]:
    rt = df[rt_col].to_numpy(float)
    q = {f"q{int(p * 100):02d}": safe_q(rt, p) for p in probs}
    q10, q25, q50, q75, q90, q95 = [q["q10"], q["q25"], q["q50"], q["q75"], q["q90"], q["q95"]]
    return {
        "rescue_model": rescue_name,
        "source": source,
        "analysis_group": group,
        "congruency": cong,
        "correctness": correctness,
        "n_trials": len(df),
        "rt_mean": safe_mean(rt),
        "rt_median": safe_q(rt, 0.50),
        **q,
        "rt_q90_minus_q10": q90 - q10,
        "rt_q75_minus_q25": q75 - q25,
        "rt_q95_minus_q50": q95 - q50,
        "rt_q90_minus_q50": q90 - q50,
        "skew_like_index": (q90 - q50) / max(q50 - q10, 1e-9),
    }


def compare_quantiles(qdf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    probs = ["q10", "q25", "q50", "q75", "q90", "q95"]
    for (rescue, group, cong, correctness), part in qdf.groupby(["rescue_model", "analysis_group", "congruency", "correctness"], sort=False):
        human = part[part["source"].eq("human")]
        model = part[part["source"].eq("model")]
        if human.empty or model.empty:
            continue
        human = human.iloc[0]
        model = model.iloc[0]
        diffs = [float(model[p] - human[p]) for p in probs]
        rows.append(
            {
                "rescue_model": rescue,
                "analysis_group": group,
                "congruency": cong,
                "correctness": correctness,
                "mean_rt_difference": float(model["rt_mean"] - human["rt_mean"]),
                "quantile_rmse": rmse(diffs, np.zeros(len(diffs))),
                "q10_diff": diffs[0],
                "q25_diff": diffs[1],
                "q50_diff": diffs[2],
                "q75_diff": diffs[3],
                "q90_diff": diffs[4],
                "q95_diff": diffs[5],
                "tail_index_diff_q95_q50": float(model["rt_q95_minus_q50"] - human["rt_q95_minus_q50"]),
                "tail_index_diff_q90_q50": float(model["rt_q90_minus_q50"] - human["rt_q90_minus_q50"]),
                "skew_like_diff": float(model["skew_like_index"] - human["skew_like_index"]),
            }
        )
    return pd.DataFrame(rows)


def overall_distribution_metrics(trial: pd.DataFrame, rescue_name: str, rt_col: str) -> pd.DataFrame:
    rows = []
    for group in sorted(trial["analysis_group"].astype(str).unique()):
        for cong in ["congruent", "incongruent", "overall"]:
            if cong == "overall":
                part = trial[trial["analysis_group"].eq(group)].copy()
            else:
                part = trial[(trial["analysis_group"].eq(group)) & (trial["congruency"].astype(str).eq(cong))].copy()
            if part.empty:
                continue
            human_rt = part["true_rt"].to_numpy(float)
            model_rt = part[rt_col].to_numpy(float)
            rows.append(
                {
                    "rescue_model": rescue_name,
                    "analysis_group": group,
                    "congruency": cong,
                    "rt_distribution_similarity": corr_safe(
                        [safe_q(model_rt, p) for p in [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]],
                        [safe_q(human_rt, p) for p in [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]],
                    ),
                    "ks_distance": ks_distance(model_rt, human_rt),
                    "wasserstein_distance": wasserstein_1d(model_rt, human_rt),
                }
            )
    return pd.DataFrame(rows)


def caf_within_source(trial: pd.DataFrame, rescue_name: str, rt_col: str, bins: int = 5) -> pd.DataFrame:
    rows = []
    for source, rt_use, corr_col in [("human", "true_rt", "human_correct"), ("model", rt_col, "model_correct")]:
        for group in sorted(trial["analysis_group"].astype(str).unique()):
            for cong in ["overall", "congruent", "incongruent"]:
                if cong == "overall":
                    part = trial[trial["analysis_group"].eq(group)].copy()
                else:
                    part = trial[(trial["analysis_group"].eq(group)) & (trial["congruency"].astype(str).eq(cong))].copy()
                if part.empty:
                    continue
                order = np.argsort(part[rt_use].to_numpy(float), kind="mergesort")
                for i, idx in enumerate(np.array_split(order, bins), start=1):
                    sub = part.iloc[idx]
                    rows.append(
                        {
                            "rescue_model": rescue_name,
                            "caf_type": "CAF_A_within_source",
                            "source": source,
                            "analysis_group": group,
                            "congruency": cong,
                            "rt_bin": i,
                            "n_trials": len(sub),
                            "mean_rt": safe_mean(sub[rt_use]),
                            "accuracy": safe_mean(sub[corr_col].astype(float)),
                            "error_rate": 1.0 - safe_mean(sub[corr_col].astype(float)),
                        }
                    )
    return pd.DataFrame(rows)


def caf_human_aligned(trial: pd.DataFrame, rescue_name: str, rt_col: str, bins: int = 5) -> pd.DataFrame:
    rows = []
    for group in sorted(trial["analysis_group"].astype(str).unique()):
        for cong in ["overall", "congruent", "incongruent"]:
            if cong == "overall":
                part = trial[trial["analysis_group"].eq(group)].copy()
            else:
                part = trial[(trial["analysis_group"].eq(group)) & (trial["congruency"].astype(str).eq(cong))].copy()
            if part.empty:
                continue
            human_rt = part["true_rt"].to_numpy(float)
            boundaries = np.quantile(human_rt, np.linspace(0, 1, bins + 1))
            boundaries[0] -= 1e-9
            boundaries[-1] += 1e-9
            for source, rt_use, corr_col in [("human", "true_rt", "human_correct"), ("model", rt_col, "model_correct")]:
                vals = part[rt_use].to_numpy(float)
                bin_id = np.digitize(vals, boundaries[1:-1], right=True) + 1
                for i in range(1, bins + 1):
                    sub = part[bin_id == i]
                    rows.append(
                        {
                            "rescue_model": rescue_name,
                            "caf_type": "CAF_B_human_aligned",
                            "source": source,
                            "analysis_group": group,
                            "congruency": cong,
                            "rt_bin": i,
                            "n_trials": len(sub),
                            "mean_rt": safe_mean(sub[rt_use]),
                            "accuracy": safe_mean(sub[corr_col].astype(float)),
                            "error_rate": 1.0 - safe_mean(sub[corr_col].astype(float)),
                        }
                    )
    return pd.DataFrame(rows)


def caf_summary(caf_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (rescue, caf_type, group, cong), part in caf_df.groupby(["rescue_model", "caf_type", "analysis_group", "congruency"], sort=False):
        human = part[part["source"].eq("human")].sort_values("rt_bin")
        model = part[part["source"].eq("model")].sort_values("rt_bin")
        if human.empty or model.empty:
            continue
        hs = np.polyfit(human["rt_bin"], human["accuracy"], 1)[0] if len(human) >= 2 else math.nan
        ms = np.polyfit(model["rt_bin"], model["accuracy"], 1)[0] if len(model) >= 2 else math.nan
        rows.append(
            {
                "rescue_model": rescue,
                "caf_type": caf_type,
                "analysis_group": group,
                "congruency": cong,
                "human_caf_slope": hs,
                "model_caf_slope": ms,
                "slope_sign_match": np.sign(hs) == np.sign(ms) if np.isfinite(hs) and np.isfinite(ms) else False,
                "human_model_rmse": rmse(model["accuracy"], human["accuracy"]),
                "fast_bin_mismatch": abs(float(model.iloc[0]["error_rate"] - human.iloc[0]["error_rate"])),
                "slow_bin_mismatch": abs(float(model.iloc[-1]["error_rate"] - human.iloc[-1]["error_rate"])),
            }
        )
    return pd.DataFrame(rows)


def fit_affine(group_df: pd.DataFrame) -> Tuple[float, float]:
    xq = np.array([safe_q(group_df["model_rt"], p) for p in [0.10, 0.50, 0.90]])
    yq = np.array([safe_q(group_df["true_rt"], p) for p in [0.10, 0.50, 0.90]])
    b = (yq[2] - yq[0]) / max(xq[2] - xq[0], 1e-9)
    a = yq[1] - b * xq[1]
    return float(a), float(max(b, 1e-6))


def fit_power(group_df: pd.DataFrame, gamma: float) -> Tuple[float, float]:
    x = group_df["model_rt"].to_numpy(float)
    min_rt = float(np.min(x))
    xp = np.power(np.maximum(x - min_rt, 1e-9), gamma)
    xq = np.array([np.quantile(xp, p) for p in [0.10, 0.50, 0.90]])
    yq = np.array([safe_q(group_df["true_rt"], p) for p in [0.10, 0.50, 0.90]])
    b = (yq[2] - yq[0]) / max(xq[2] - xq[0], 1e-9)
    a = yq[1] - b * xq[1]
    return float(a), float(max(b, 1e-6))


def decision_time_col(trial: pd.DataFrame) -> np.ndarray:
    if "readout_time" in trial.columns:
        return trial["readout_time"].to_numpy(float)
    return np.maximum(trial["model_rt"].to_numpy(float) - 0.25, 0.0)


def apply_rt_transform(trial: pd.DataFrame, rescue_name: str, params: Dict[str, Any]) -> pd.DataFrame:
    out = trial.copy()
    if rescue_name == "RT0_original_current_best":
        out["rt_rescued"] = out["model_rt"].to_numpy(float)
    elif rescue_name == "RT1_group_affine":
        out["rt_rescued"] = np.nan
        for group, part in out.groupby("analysis_group"):
            a, b = fit_affine(part)
            idx = part.index
            out.loc[idx, "rt_rescued"] = a + b * part["model_rt"].to_numpy(float)
            params[group] = {"a": a, "b": b}
    elif rescue_name == "RT2_group_power_tail_compression":
        gamma = params["gamma"]
        out["rt_rescued"] = np.nan
        for group, part in out.groupby("analysis_group"):
            a, b = fit_power(part, gamma)
            x = part["model_rt"].to_numpy(float)
            min_rt = float(np.min(x))
            out.loc[part.index, "rt_rescued"] = a + b * np.power(np.maximum(x - min_rt, 1e-9), gamma)
            params[group] = {"a": a, "b": b, "gamma": gamma, "min_rt": min_rt}
    elif rescue_name == "RT3_group_congruency_affine":
        out["rt_rescued"] = np.nan
        for (group, cong), part in out.groupby(["analysis_group", "congruency"]):
            a, b = fit_affine(part)
            out.loc[part.index, "rt_rescued"] = a + b * part["model_rt"].to_numpy(float)
            params[f"{group}::{cong}"] = {"a": a, "b": b}
    elif rescue_name == "RT4_decision_time_compression_t0_recalibration":
        gamma = params["gamma"]
        out["rt_rescued"] = np.nan
        dec = decision_time_col(out)
        for group, part in out.groupby("analysis_group"):
            idx = part.index.to_numpy(int)
            d = dec[idx]
            d_gamma = np.power(np.maximum(d, 1e-9), gamma)
            xq = np.array([np.quantile(d_gamma, p) for p in [0.10, 0.50, 0.90]])
            yq = np.array([safe_q(part["true_rt"], p) for p in [0.10, 0.50, 0.90]])
            scale = (yq[2] - yq[0]) / max(xq[2] - xq[0], 1e-9)
            t0_new = yq[1] - scale * xq[1]
            out.loc[idx, "rt_rescued"] = t0_new + scale * d_gamma
            params[group] = {"gamma": gamma, "scale": float(scale), "t0_new": float(t0_new)}
    elif rescue_name == "RT5_quantile_mapping_upper_bound":
        out["rt_rescued"] = np.nan
        for group, part in out.groupby("analysis_group"):
            x = np.sort(part["model_rt"].to_numpy(float))
            y = np.sort(part["true_rt"].to_numpy(float))
            ranks = part["model_rt"].rank(method="average", pct=True).to_numpy(float)
            out.loc[part.index, "rt_rescued"] = np.quantile(y, np.clip(ranks, 0, 1))
            params[group] = {"mapping": "quantile"}
    else:
        raise ValueError(rescue_name)
    out["rt_rescued"] = np.maximum(out["rt_rescued"].to_numpy(float), 0.05)
    out["rescue_model"] = rescue_name
    return out


def rescue_candidates(trial: pd.DataFrame) -> Tuple[List[pd.DataFrame], pd.DataFrame]:
    outputs: List[pd.DataFrame] = []
    rows = []
    base = apply_rt_transform(trial, "RT0_original_current_best", {})
    outputs.append(base)
    rows.append({"rescue_model": "RT0_original_current_best", "rescue_params": json.dumps({}, sort_keys=True)})

    params1: Dict[str, Any] = {}
    outputs.append(apply_rt_transform(trial, "RT1_group_affine", params1))
    rows.append({"rescue_model": "RT1_group_affine", "rescue_params": json.dumps(params1, sort_keys=True)})

    for gamma in [0.60, 0.70, 0.80, 0.90, 1.00]:
        params = {"gamma": gamma}
        outputs.append(apply_rt_transform(trial, "RT2_group_power_tail_compression", params))
        rows.append({"rescue_model": f"RT2_group_power_tail_compression_g{gamma:.2f}", "rescue_params": json.dumps(params, sort_keys=True)})
        outputs[-1]["rescue_model"] = f"RT2_group_power_tail_compression_g{gamma:.2f}"

    params3: Dict[str, Any] = {}
    outputs.append(apply_rt_transform(trial, "RT3_group_congruency_affine", params3))
    rows.append({"rescue_model": "RT3_group_congruency_affine", "rescue_params": json.dumps(params3, sort_keys=True)})

    for gamma in [0.60, 0.70, 0.80, 0.90, 1.00]:
        params = {"gamma": gamma}
        outputs.append(apply_rt_transform(trial, "RT4_decision_time_compression_t0_recalibration", params))
        rows.append({"rescue_model": f"RT4_decision_time_compression_t0_recalibration_g{gamma:.2f}", "rescue_params": json.dumps(params, sort_keys=True)})
        outputs[-1]["rescue_model"] = f"RT4_decision_time_compression_t0_recalibration_g{gamma:.2f}"

    params5: Dict[str, Any] = {}
    outputs.append(apply_rt_transform(trial, "RT5_quantile_mapping_upper_bound", params5))
    rows.append({"rescue_model": "RT5_quantile_mapping_upper_bound", "rescue_params": json.dumps(params5, sort_keys=True)})

    return outputs, pd.DataFrame(rows)


def summary_score(cmp_df: pd.DataFrame, caf_sum: pd.DataFrame, rescue_name: str) -> float:
    part = cmp_df[cmp_df["rescue_model"].eq(rescue_name)]
    caf = caf_sum[caf_sum["rescue_model"].eq(rescue_name)]
    return (
        safe_mean(part["quantile_rmse"])
        + 0.5 * safe_mean(part["mean_rt_difference"].abs())
        + 0.5 * safe_mean(caf["human_model_rmse"])
        + 0.25 * safe_mean(caf["fast_bin_mismatch"])
    )


def write_rt_rescue_selected(best_name: str, rescue_df: pd.DataFrame, params_df: pd.DataFrame) -> None:
    out = rescue_df[rescue_df["rescue_model"].eq(best_name)].copy()
    out.to_csv(OUT_DIR / "selected_rt_rescue_model" / "selected_rt_rescue_trial_level.csv", index=False)
    params_df[params_df["rescue_model"].eq(best_name)].to_csv(OUT_DIR / "selected_rt_rescue_model" / "selected_rt_rescue_params.csv", index=False)
    readme = [
        "# Selected RT rescue model",
        "",
        f"- selected rescue model: `{best_name}`",
        "- this rescue only remaps RT and does not change choice, accuracy, congruency, or evidence dynamics.",
    ]
    (OUT_DIR / "selected_rt_rescue_model" / "selected_rt_rescue_readme.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


def make_figures(quantiles: pd.DataFrame, cmp_df: pd.DataFrame, caf_a: pd.DataFrame, caf_b: pd.DataFrame, best_name: str) -> None:
    current = quantiles[quantiles["rescue_model"].eq("RT0_original_current_best")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, group in zip(axes, sorted(current["analysis_group"].unique())):
        for source, color in [("human", "black"), ("model", "#4C78A8")]:
            part = current[(current["analysis_group"].eq(group)) & (current["source"].eq(source)) & (current["correctness"].eq("all")) & (current["congruency"].eq("overall"))]
            if part.empty:
                continue
            row = part.iloc[0]
            xs = [10, 25, 50, 75, 90, 95]
            ys = [row["q10"], row["q25"], row["q50"], row["q75"], row["q90"], row["q95"]]
            ax.plot(xs, ys, marker="o", label=source, color=color)
        ax.set_title(group)
        ax.set_xlabel("Quantile")
        style_ax(ax)
    axes[0].set_ylabel("RT (s)")
    axes[1].legend(frameon=False, fontsize=8)
    save_fig(fig, "rt_quantile_human_vs_current_best")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, group in zip(axes, sorted(current["analysis_group"].unique())):
        sub_h = current[(current["analysis_group"].eq(group)) & (current["source"].eq("human")) & (current["correctness"].eq("all")) & (current["congruency"].eq("overall"))]
        sub_m = current[(current["analysis_group"].eq(group)) & (current["source"].eq("model")) & (current["correctness"].eq("all")) & (current["congruency"].eq("overall"))]
        if sub_h.empty or sub_m.empty:
            continue
        h = sub_h.iloc[0]
        m = sub_m.iloc[0]
        ax.plot([10, 25, 50, 75, 90, 95], [h["q10"], h["q25"], h["q50"], h["q75"], h["q90"], h["q95"]], marker="o", color="black", label="human")
        ax.plot([10, 25, 50, 75, 90, 95], [m["q10"], m["q25"], m["q50"], m["q75"], m["q90"], m["q95"]], marker="o", color="#D55E00", label="current-best")
        ax.set_title(group)
        style_ax(ax)
    axes[1].legend(frameon=False, fontsize=8)
    save_fig(fig, "rt_tail_index_human_vs_current_best")

    best_cmp = cmp_df[cmp_df["rescue_model"].eq(best_name)]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(best_cmp["analysis_group"] + "::" + best_cmp["congruency"], best_cmp["quantile_rmse"], color="#4C78A8")
    ax.set_ylabel("Quantile RMSE")
    ax.tick_params(axis="x", rotation=30)
    style_ax(ax)
    save_fig(fig, "rt_distribution_human_vs_current_best")

    for name, caf_df, out_name in [
        ("CAF-A", caf_a, "caf_within_source_bins_human_vs_model"),
        ("CAF-B", caf_b, "caf_human_aligned_bins_human_vs_model"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        part = caf_df[caf_df["rescue_model"].eq(best_name)]
        for ax, group in zip(axes, sorted(part["analysis_group"].unique())):
            sub = part[(part["analysis_group"].eq(group)) & (part["congruency"].eq("overall"))]
            for source, color in [("human", "black"), ("model", "#4C78A8")]:
                p = sub[sub["source"].eq(source)].sort_values("rt_bin")
                ax.plot(p["rt_bin"], p["accuracy"], marker="o", color=color, label=source)
            ax.set_title(f"{name} {group}")
            ax.set_xlabel("RT bin")
            style_ax(ax)
        axes[0].set_ylabel("Accuracy")
        axes[1].legend(frameon=False, fontsize=8)
        save_fig(fig, out_name)


def write_summary(current_cmp: pd.DataFrame, current_caf_summary: pd.DataFrame, rescue_cmp: pd.DataFrame, rescue_caf_summary: pd.DataFrame, best_name: str) -> None:
    current_overall = current_cmp[current_cmp["rescue_model"].eq("RT0_original_current_best")]
    best_overall = rescue_cmp[rescue_cmp["rescue_model"].eq(best_name)]
    current_a = current_caf_summary[(current_caf_summary["rescue_model"].eq("RT0_original_current_best")) & (current_caf_summary["caf_type"].eq("CAF_A_within_source")) & (current_caf_summary["congruency"].eq("overall"))]
    current_b = current_caf_summary[(current_caf_summary["rescue_model"].eq("RT0_original_current_best")) & (current_caf_summary["caf_type"].eq("CAF_B_human_aligned")) & (current_caf_summary["congruency"].eq("overall"))]
    lines = [
        "# Current-best RT shape audit and rescue summary",
        "",
        f"- Best RT rescue candidate by RT-shape score: `{best_name}`.",
        f"- Current-best mean quantile RMSE: {safe_mean(current_overall['quantile_rmse']):.4f}.",
        f"- Best rescue mean quantile RMSE: {safe_mean(best_overall['quantile_rmse']):.4f}.",
        f"- Current CAF-A slope-sign match proportion: {safe_mean(current_a['slope_sign_match'].astype(float)):.4f}.",
        f"- Current CAF-B slope-sign match proportion: {safe_mean(current_b['slope_sign_match'].astype(float)):.4f}.",
        "",
        "## Interpretation",
        "",
        "- If CAF-A already disagrees with human, the internal speed-accuracy rank order is wrong and monotonic RT transforms cannot fully repair it.",
        "- If CAF-A is acceptable but CAF-B is worse, then the main issue is RT scale / t0 / decision-time mapping rather than evidence ordering.",
        "- Quantile mapping is included only as an upper-bound diagnostic and should not be treated as the main model.",
    ]
    (OUT_DIR / "summaries/current_best_rt_shape_audit_rescue_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def copy_script() -> None:
    src = Path(__file__).resolve()
    dst = OUT_DIR / "scripts" / "run_current_best_rt_shape_audit_rescue.py"
    if src != dst:
        shutil.copy2(src, dst)


def assert_outputs() -> None:
    required = [
        OUT_DIR / "metrics/current_best_rt_shape_audit_quantiles.csv",
        OUT_DIR / "metrics/current_best_caf_a_within_source_bins.csv",
        OUT_DIR / "metrics/current_best_caf_b_human_aligned_bins.csv",
        OUT_DIR / "metrics/current_best_rt_rescue_model_comparison.csv",
        OUT_DIR / "summaries/current_best_rt_shape_audit_rescue_summary.md",
        OUT_DIR / "logs/current_best_rt_shape_audit_rescue_run_log.txt",
    ]
    for p in required:
        if not p.exists() or p.stat().st_size == 0:
            raise RuntimeError(f"Expected non-empty output missing: {p}")


def main() -> None:
    args = parse_args()
    ensure_dirs()
    copy_script()
    data = load_inputs()
    write_inventory(data)
    trial = add_human_model_source(data["trial"])

    rescue_dfs, rescue_params = rescue_candidates(trial)
    rescue_params.to_csv(OUT_DIR / "metrics/current_best_rt_rescue_params.csv", index=False)

    quantile_frames = []
    cmp_frames = []
    dist_frames = []
    caf_a_frames = []
    caf_b_frames = []
    caf_sum_frames = []
    score_rows = []
    for rdf in rescue_dfs:
        name = rdf["rescue_model"].iloc[0]
        qdf = quantile_rows(rdf, name, "rt_rescued")
        quantile_frames.append(qdf)
        cmp_df = compare_quantiles(qdf)
        cmp_frames.append(cmp_df)
        dist_frames.append(overall_distribution_metrics(rdf, name, "rt_rescued"))
        ca = caf_within_source(rdf, name, "rt_rescued")
        cb = caf_human_aligned(rdf, name, "rt_rescued")
        caf_a_frames.append(ca)
        caf_b_frames.append(cb)
        caf_sum_frames.append(caf_summary(ca))
        caf_sum_frames.append(caf_summary(cb))

    quantiles = pd.concat(quantile_frames, ignore_index=True)
    cmp_df = pd.concat(cmp_frames, ignore_index=True)
    dist_df = pd.concat(dist_frames, ignore_index=True)
    caf_a = pd.concat(caf_a_frames, ignore_index=True)
    caf_b = pd.concat(caf_b_frames, ignore_index=True)
    caf_sum = pd.concat(caf_sum_frames, ignore_index=True)

    for rescue_name in sorted(cmp_df["rescue_model"].unique()):
        score_rows.append({"rescue_model": rescue_name, "rt_shape_score": summary_score(cmp_df, caf_sum, rescue_name)})
    score_df = pd.DataFrame(score_rows).sort_values("rt_shape_score", kind="mergesort")
    best_name = score_df.iloc[0]["rescue_model"]

    quantiles.to_csv(OUT_DIR / "metrics/current_best_rt_shape_audit_quantiles.csv", index=False)
    cmp_df.to_csv(OUT_DIR / "metrics/current_best_rt_shape_quantile_comparison.csv", index=False)
    dist_df.to_csv(OUT_DIR / "metrics/current_best_rt_distribution_metrics.csv", index=False)
    caf_a.to_csv(OUT_DIR / "metrics/current_best_caf_a_within_source_bins.csv", index=False)
    caf_b.to_csv(OUT_DIR / "metrics/current_best_caf_b_human_aligned_bins.csv", index=False)
    caf_sum.to_csv(OUT_DIR / "metrics/current_best_caf_summary.csv", index=False)
    score_df.to_csv(OUT_DIR / "metrics/current_best_rt_rescue_model_comparison.csv", index=False)

    write_rt_rescue_selected(best_name, pd.concat(rescue_dfs, ignore_index=True), rescue_params)
    make_figures(quantiles, cmp_df, caf_a, caf_b, best_name)
    write_summary(cmp_df, caf_sum, cmp_df, caf_sum, best_name)

    log_lines = [
        f"mode={args.mode}",
        f"selected_model={data['selection'].get('model_config_id', 'unknown')}",
        f"rt_rescue_candidates={len(rescue_dfs)}",
        f"best_rt_rescue={best_name}",
    ]
    (OUT_DIR / "logs/current_best_rt_shape_audit_rescue_run_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    assert_outputs()


if __name__ == "__main__":
    main()
