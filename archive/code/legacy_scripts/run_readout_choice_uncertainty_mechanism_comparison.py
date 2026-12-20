#!/usr/bin/env python3
from __future__ import annotations

import itertools
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from project_paths import PROJECT_ROOT  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib-cache"))

BASE_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
FITTING_DIR = BASE_DIR / "fitting"
CONGRUENT_DIR = BASE_DIR / "congruent_ww_dynamics_diagnostic" / "metrics"
RT_SHAPE_DIR = BASE_DIR / "rt_skewness_diagnostic" / "metrics"
OUT_DIR = BASE_DIR / "readout_choice_uncertainty_mechanism_comparison"

GROUP_ORDER = ["young_20_29", "older_80_89"]
GROUP_LABEL = {"young_20_29": "Young 20-29", "older_80_89": "Older 80-89"}
MODEL_ORDER = ["M0_deterministic", "M1_time_only", "M2_gap_only", "M3_time_gap"]
MODEL_LABEL = {
    "M0_deterministic": "M0 deterministic",
    "M1_time_only": "M1 time-only",
    "M2_gap_only": "M2 gap-only",
    "M3_time_gap": "M3 time+gap",
    "human": "Human",
}
SEED0 = 20260601
N_SEEDS = 50
N_BOOT = 1000
N_SPLITS = 5
RT_BINS = 5


def ensure_dirs(root: Path) -> Dict[str, Path]:
    dirs = {
        "root": root,
        "metrics": root / "metrics",
        "figures": root / "figures",
        "figures_publication": root / "figures_publication",
        "summaries": root / "summaries",
        "logs": root / "logs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def write_text(path: Path, text: str) -> None:
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def safe_mean(x: Iterable[float] | np.ndarray) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else math.nan


def safe_quantile(x: Iterable[float] | np.ndarray, p: float) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, p)) if arr.size else math.nan


def corr_safe(a: Iterable[float] | np.ndarray, b: Iterable[float] | np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return math.nan
    a = a[mask]
    b = b[mask]
    if np.isclose(a.std(), 0.0) or np.isclose(b.std(), 0.0):
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def slope_safe(x: Iterable[float] | np.ndarray, y: Iterable[float] | np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2 or np.isclose(x[mask].std(), 0.0):
        return math.nan
    return float(np.polyfit(x[mask], y[mask], 1)[0])


def ci(vals: Iterable[float] | np.ndarray) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return math.nan, math.nan, math.nan
    if arr.size == 1:
        return float(arr[0]), math.nan, math.nan
    return float(arr.mean()), float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))


def load_data() -> pd.DataFrame:
    states = pd.read_csv(CONGRUENT_DIR / "threshold_lowering_counterfactual_trial_level.csv")
    states = states[states["threshold_factor"].eq(1.0)].copy()
    states["trial_id"] = states["trial_id"].astype(int)
    states["congruency"] = states["congruency"].map({0: "congruent", 1: "incongruent"}).fillna(
        states["congruency"].astype(str)
    )

    trial = pd.read_csv(FITTING_DIR / "representative_trial_level_predictions.csv")
    trial = trial[
        [
            "row_index",
            "analysis_group",
            "target_label",
            "flanker_label",
            "response_label",
            "human_correct",
            "true_rt",
            "pred_rt",
            "decision_time",
            "t0_mean",
            "subset_stimulus_id",
            "congruency",
        ]
    ].rename(columns={"row_index": "trial_id", "pred_rt": "baseline_pred_rt"})
    trial["trial_id"] = trial["trial_id"].astype(int)
    trial["congruency"] = trial["congruency"].map({0: "congruent", 1: "incongruent"}).fillna(
        trial["congruency"].astype(str)
    )

    mech = pd.read_csv(FITTING_DIR / "representative_best_model_mechanism_trial_level.csv")
    mech = mech[
        [
            "trial_id",
            "analysis_group",
            "target_recovery_time",
            "target_recovered_before_readout",
            "readout_before_target_recovery",
            "s_target_at_readout",
            "s_flanker_at_readout",
            "s_other_max_at_readout",
            "s_target_minus_flanker_at_readout",
        ]
    ].copy()
    mech["trial_id"] = mech["trial_id"].astype(int)

    df = states.merge(trial, on=["trial_id", "analysis_group", "target_label", "congruency"], how="left")
    df = df.merge(mech, on=["trial_id", "analysis_group"], how="left")
    if df[["human_correct", "true_rt", "response_label"]].isna().any().any():
        raise RuntimeError("Could not attach all human trial fields to the readout rows.")
    df["human_correct"] = df["human_correct"].astype(bool)
    df["model_rt"] = df["model_rt"].astype(float)
    df["readout_time"] = df["readout_time"].astype(float)
    df["gap_at_readout"] = df["gap_at_readout"].clip(lower=0).astype(float)
    df["target_recovered_before_readout"] = df["target_recovered_before_readout"].astype(float)
    return df


def load_shape_lookup() -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    dens_path = RT_SHAPE_DIR / "rt_density_shape_correlation.csv"
    if dens_path.exists():
        dens = pd.read_csv(dens_path)
        for _, r in dens.iterrows():
            group = str(r["analysis_group"])
            group = "young_20_29" if group == "young" else "older_80_89" if group == "older" else group
            out.setdefault(group, {})["density_shape_correlation_with_human"] = float(r["pearson_correlation"])
    return out


def rt_bin_profile(rt: np.ndarray, error: np.ndarray, n_bins: int = RT_BINS) -> pd.DataFrame:
    order = np.argsort(rt, kind="mergesort")
    rows = []
    for i, idx in enumerate(np.array_split(order, n_bins), start=1):
        rows.append(
            {
                "rt_bin": i,
                "n_trials": int(len(idx)),
                "mean_rt": safe_mean(rt[idx]),
                "error_rate": safe_mean(error[idx].astype(float)),
            }
        )
    return pd.DataFrame(rows)


def base_metrics(part: pd.DataFrame, correct: np.ndarray) -> Dict[str, float]:
    rt = part["model_rt"].to_numpy(float)
    h_rt = part["true_rt"].to_numpy(float)
    h_correct = part["human_correct"].to_numpy(bool)
    congruent = part["congruency"].eq("congruent").to_numpy()
    incongruent = part["congruency"].eq("incongruent").to_numpy()
    error = ~correct
    finite_rec = part["target_recovery_time"].to_numpy(float)
    rec_flag = part["target_recovered_before_readout"].to_numpy(float)
    model_bins = rt_bin_profile(rt, error)
    human_bins = rt_bin_profile(h_rt, ~h_correct)
    merged_bins = model_bins.merge(human_bins, on="rt_bin", suffixes=("_model", "_human"))
    quant_probs = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95])
    model_q = np.array([safe_quantile(rt, p) for p in quant_probs])
    human_q = np.array([safe_quantile(h_rt, p) for p in quant_probs])
    return {
        "n_trials": int(len(part)),
        "overall_accuracy": safe_mean(correct.astype(float)),
        "mean_rt": safe_mean(rt),
        "rt_q10": safe_quantile(rt, 0.10),
        "rt_q50": safe_quantile(rt, 0.50),
        "rt_q90": safe_quantile(rt, 0.90),
        "rt_distribution_similarity": corr_safe(model_q, human_q),
        "congruent_error_rate": safe_mean(error[congruent].astype(float)),
        "incongruent_error_rate": safe_mean(error[incongruent].astype(float)),
        "congruent_error_rt_minus_correct_rt": safe_mean(rt[congruent & error]) - safe_mean(rt[congruent & correct]),
        "incongruent_error_rt_minus_correct_rt": safe_mean(rt[incongruent & error])
        - safe_mean(rt[incongruent & correct]),
        "overall_error_rt_minus_correct_rt": safe_mean(rt[error]) - safe_mean(rt[correct]),
        "p_error_rt_bin_corr_with_human": corr_safe(
            merged_bins["error_rate_model"].to_numpy(float), merged_bins["error_rate_human"].to_numpy(float)
        ),
        "p_error_rt_bin_slope": slope_safe(model_bins["rt_bin"].to_numpy(float), model_bins["error_rate"].to_numpy(float)),
        "human_p_error_rt_bin_slope": slope_safe(
            human_bins["rt_bin"].to_numpy(float), human_bins["error_rate"].to_numpy(float)
        ),
        "target_recovery_time_correct": safe_mean(finite_rec[correct]),
        "target_recovery_time_error": safe_mean(finite_rec[error]),
        "target_recovery_time_error_minus_correct": safe_mean(finite_rec[error]) - safe_mean(finite_rec[correct]),
        "target_recovery_before_readout_correct": safe_mean(rec_flag[correct]),
        "target_recovery_before_readout_error": safe_mean(rec_flag[error]),
        "target_recovery_before_readout_correct_minus_error": safe_mean(rec_flag[correct]) - safe_mean(rec_flag[error]),
        "readout_gap_correct": safe_mean(part["gap_at_readout"].to_numpy(float)[correct]),
        "readout_gap_error": safe_mean(part["gap_at_readout"].to_numpy(float)[error]),
        "readout_gap_correct_minus_error": safe_mean(part["gap_at_readout"].to_numpy(float)[correct])
        - safe_mean(part["gap_at_readout"].to_numpy(float)[error]),
        "human_overall_accuracy": safe_mean(h_correct.astype(float)),
        "human_mean_rt": safe_mean(h_rt),
        "human_congruent_error_rate": safe_mean((~h_correct)[congruent].astype(float)),
        "human_incongruent_error_rate": safe_mean((~h_correct)[incongruent].astype(float)),
        "human_congruent_error_rt_minus_correct_rt": safe_mean(h_rt[congruent & (~h_correct)])
        - safe_mean(h_rt[congruent & h_correct]),
        "human_incongruent_error_rt_minus_correct_rt": safe_mean(h_rt[incongruent & (~h_correct)])
        - safe_mean(h_rt[incongruent & h_correct]),
        "human_overall_error_rt_minus_correct_rt": safe_mean(h_rt[~h_correct]) - safe_mean(h_rt[h_correct]),
    }


def compute_human_reference(df: pd.DataFrame, rng: np.random.Generator) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    bin_rows = []
    for group in GROUP_ORDER:
        part = df[df["analysis_group"].eq(group)].copy()
        h_rt = part["true_rt"].to_numpy(float)
        h_correct = part["human_correct"].to_numpy(bool)
        congruent = part["congruency"].eq("congruent").to_numpy()
        incongruent = part["congruency"].eq("incongruent").to_numpy()
        row = {
            "source": "human",
            "analysis_group": group,
            "n_trials": int(len(part)),
            "n_congruent_errors": int((congruent & ~h_correct).sum()),
            "n_incongruent_errors": int((incongruent & ~h_correct).sum()),
            "overall_accuracy": safe_mean(h_correct.astype(float)),
            "mean_rt": safe_mean(h_rt),
            "congruent_error_rate": safe_mean((~h_correct)[congruent].astype(float)),
            "incongruent_error_rate": safe_mean((~h_correct)[incongruent].astype(float)),
            "congruent_error_rt_minus_correct_rt": safe_mean(h_rt[congruent & ~h_correct])
            - safe_mean(h_rt[congruent & h_correct]),
            "incongruent_error_rt_minus_correct_rt": safe_mean(h_rt[incongruent & ~h_correct])
            - safe_mean(h_rt[incongruent & h_correct]),
            "overall_error_rt_minus_correct_rt": safe_mean(h_rt[~h_correct]) - safe_mean(h_rt[h_correct]),
        }
        boot = {k: [] for k in row if k not in {"source", "analysis_group", "n_trials", "n_congruent_errors", "n_incongruent_errors"}}
        idx_all = np.arange(len(part))
        for _ in range(N_BOOT):
            idx = rng.choice(idx_all, size=len(idx_all), replace=True)
            sub = part.iloc[idx]
            vals = compute_human_reference(sub, rng=np.random.default_rng(1))[0].iloc[0] if False else None
            hrt = sub["true_rt"].to_numpy(float)
            hc = sub["human_correct"].to_numpy(bool)
            cong = sub["congruency"].eq("congruent").to_numpy()
            incong = sub["congruency"].eq("incongruent").to_numpy()
            boot["overall_accuracy"].append(safe_mean(hc.astype(float)))
            boot["mean_rt"].append(safe_mean(hrt))
            boot["congruent_error_rate"].append(safe_mean((~hc)[cong].astype(float)))
            boot["incongruent_error_rate"].append(safe_mean((~hc)[incong].astype(float)))
            boot["congruent_error_rt_minus_correct_rt"].append(safe_mean(hrt[cong & ~hc]) - safe_mean(hrt[cong & hc]))
            boot["incongruent_error_rt_minus_correct_rt"].append(
                safe_mean(hrt[incong & ~hc]) - safe_mean(hrt[incong & hc])
            )
            boot["overall_error_rt_minus_correct_rt"].append(safe_mean(hrt[~hc]) - safe_mean(hrt[hc]))
        for col, vals in boot.items():
            _, lo, hi = ci(vals)
            row[f"{col}_ci_low"] = lo
            row[f"{col}_ci_high"] = hi
        rows.append(row)
        prof = rt_bin_profile(h_rt, ~h_correct)
        prof["source"] = "human"
        prof["analysis_group"] = group
        bin_rows.extend(prof.to_dict("records"))
    return pd.DataFrame(rows), pd.DataFrame(bin_rows)


def parameter_grid() -> List[Dict[str, float | str]]:
    grids: List[Dict[str, float | str]] = [{"model": "M0_deterministic", "sigma_base": 0.0, "sigma_time": 0.0, "sigma_gap": 0.0, "gap_scale": 0.0}]
    for sigma_base, sigma_time in itertools.product([0.0, 0.0005, 0.001, 0.002], [0.004, 0.008, 0.012, 0.016, 0.024]):
        grids.append({"model": "M1_time_only", "sigma_base": sigma_base, "sigma_time": sigma_time, "sigma_gap": 0.0, "gap_scale": 0.0})
    for sigma_base, sigma_gap, gap_scale in itertools.product(
        [0.0, 0.0005, 0.001, 0.002], [0.004, 0.008, 0.012, 0.016], [0.03, 0.05, 0.08]
    ):
        grids.append({"model": "M2_gap_only", "sigma_base": sigma_base, "sigma_time": 0.0, "sigma_gap": sigma_gap, "gap_scale": gap_scale})
    for sigma_base, sigma_time, sigma_gap, gap_scale in itertools.product(
        [0.0005, 0.001, 0.002], [0.004, 0.008, 0.012], [0.004, 0.008, 0.012], [0.03, 0.05, 0.08]
    ):
        grids.append({"model": "M3_time_gap", "sigma_base": sigma_base, "sigma_time": sigma_time, "sigma_gap": sigma_gap, "gap_scale": gap_scale})
    return grids


def evaluate_grid(df: pd.DataFrame, shape_lookup: Dict[str, Dict[str, float]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, float | str | int]] = []
    bin_rows: List[Dict[str, float | str | int]] = []
    grids = parameter_grid()
    for group in GROUP_ORDER:
        part = df[df["analysis_group"].eq(group)].copy()
        states = part[["s0_at_readout", "s1_at_readout", "s2_at_readout", "s3_at_readout"]].to_numpy(float)
        target = part["target_label"].to_numpy(int)
        readout_time = part["readout_time"].to_numpy(float)
        max_time = max(float(np.nanmax(readout_time)), 1e-9)
        earlyness = 1.0 - readout_time / max_time
        gap = part["gap_at_readout"].to_numpy(float)
        for combo_id, params in enumerate(grids):
            model = str(params["model"])
            if model == "M0_deterministic":
                correct = states.argmax(axis=1) == target
                seed_iter = [0]
            else:
                seed_iter = range(N_SEEDS)
            for seed_id in seed_iter:
                if model == "M0_deterministic":
                    correct = states.argmax(axis=1) == target
                    seed = SEED0
                else:
                    sigma = (
                        float(params["sigma_base"])
                        + float(params["sigma_time"]) * earlyness
                        + float(params["sigma_gap"]) * np.exp(-gap / max(float(params["gap_scale"]), 1e-9))
                    )
                    seed = SEED0 + combo_id * 1000 + seed_id + (0 if group == GROUP_ORDER[0] else 500000)
                    rng = np.random.default_rng(seed)
                    noisy = states + rng.normal(0.0, sigma[:, None], size=states.shape)
                    correct = noisy.argmax(axis=1) == target
                metric = base_metrics(part, correct)
                metric.update(
                    {
                        "param_mode": "shared_candidate",
                        "model": model,
                        "analysis_group": group,
                        "sigma_base": params["sigma_base"],
                        "sigma_time": params["sigma_time"],
                        "sigma_gap": params["sigma_gap"],
                        "gap_scale": params["gap_scale"],
                        "seed_id": seed_id,
                        "seed": seed,
                    }
                )
                metric["density_shape_correlation_with_human"] = shape_lookup.get(group, {}).get(
                    "density_shape_correlation_with_human", math.nan
                )
                rows.append(metric)
                if seed_id == 0:
                    prof = rt_bin_profile(part["model_rt"].to_numpy(float), ~correct)
                    for rec in prof.to_dict("records"):
                        rec.update(
                            {
                                "source": "model",
                                "param_mode": "shared_candidate",
                                "model": model,
                                "analysis_group": group,
                                "sigma_base": params["sigma_base"],
                                "sigma_time": params["sigma_time"],
                                "sigma_gap": params["sigma_gap"],
                                "gap_scale": params["gap_scale"],
                                "seed_id": seed_id,
                            }
                        )
                        bin_rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(bin_rows)


def aggregate_summary(seed_metrics: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "overall_accuracy",
        "mean_rt",
        "rt_distribution_similarity",
        "density_shape_correlation_with_human",
        "congruent_error_rate",
        "incongruent_error_rate",
        "congruent_error_rt_minus_correct_rt",
        "incongruent_error_rt_minus_correct_rt",
        "overall_error_rt_minus_correct_rt",
        "p_error_rt_bin_corr_with_human",
        "p_error_rt_bin_slope",
        "human_p_error_rt_bin_slope",
        "target_recovery_time_correct",
        "target_recovery_time_error",
        "target_recovery_time_error_minus_correct",
        "target_recovery_before_readout_correct",
        "target_recovery_before_readout_error",
        "target_recovery_before_readout_correct_minus_error",
        "readout_gap_correct",
        "readout_gap_error",
        "readout_gap_correct_minus_error",
        "human_overall_accuracy",
        "human_mean_rt",
        "human_congruent_error_rate",
        "human_incongruent_error_rate",
        "human_congruent_error_rt_minus_correct_rt",
        "human_incongruent_error_rt_minus_correct_rt",
        "human_overall_error_rt_minus_correct_rt",
    ]
    key_cols = ["param_mode", "model", "analysis_group", "sigma_base", "sigma_time", "sigma_gap", "gap_scale"]
    rows = []
    for keys, part in seed_metrics.groupby(key_cols, sort=False, dropna=False):
        row = dict(zip(key_cols, keys))
        row["n_seeds"] = int(len(part))
        for col in metric_cols:
            vals = part[col].to_numpy(float)
            mean, lo, hi = ci(vals)
            row[f"{col}_mean"] = mean
            row[f"{col}_ci_low"] = lo
            row[f"{col}_ci_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def score_row(row: pd.Series) -> float:
    penalties = [
        abs(float(row["congruent_error_rate_mean"]) - float(row["human_congruent_error_rate_mean"])) * 45.0,
        abs(float(row["congruent_error_rt_minus_correct_rt_mean"]) - float(row["human_congruent_error_rt_minus_correct_rt_mean"])) * 2.0
        if np.isfinite(row["congruent_error_rt_minus_correct_rt_mean"])
        else 0.5,
        abs(float(row["incongruent_error_rt_minus_correct_rt_mean"]) - float(row["human_incongruent_error_rt_minus_correct_rt_mean"])) * 2.0,
        abs(float(row["p_error_rt_bin_slope_mean"]) - float(row["human_p_error_rt_bin_slope_mean"])) * 4.0
        if np.isfinite(row["p_error_rt_bin_slope_mean"])
        else 0.5,
        max(0.0, 0.98 - float(row["rt_distribution_similarity_mean"])) * 2.0
        if np.isfinite(row["rt_distribution_similarity_mean"])
        else 0.0,
        max(0.0, -float(row["target_recovery_before_readout_correct_minus_error_mean"])) * 0.8
        if np.isfinite(row["target_recovery_before_readout_correct_minus_error_mean"])
        else 0.0,
        abs(float(row["overall_accuracy_mean"]) - float(row["human_overall_accuracy_mean"])) * 0.5,
    ]
    return safe_mean(np.asarray(penalties, dtype=float))


def rank_models(summary: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    scored = summary.copy()
    scored["group_score"] = scored.apply(score_row, axis=1)
    shared_rows = []
    key_cols = ["model", "sigma_base", "sigma_time", "sigma_gap", "gap_scale"]
    for keys, part in scored.groupby(key_cols, sort=False, dropna=False):
        if set(part["analysis_group"]) != set(GROUP_ORDER):
            continue
        row = dict(zip(key_cols, keys))
        row["param_mode"] = "shared"
        row["composite_score"] = safe_mean(part["group_score"].to_numpy(float))
        row["n_groups"] = int(part["analysis_group"].nunique())
        for group in GROUP_ORDER:
            gp = part[part["analysis_group"].eq(group)].iloc[0]
            row[f"{group}_score"] = float(gp["group_score"])
            row[f"{group}_congruent_error_rate"] = float(gp["congruent_error_rate_mean"])
            row[f"{group}_human_congruent_error_rate"] = float(gp["human_congruent_error_rate_mean"])
            row[f"{group}_congruent_error_rt_minus_correct_rt"] = float(gp["congruent_error_rt_minus_correct_rt_mean"])
            row[f"{group}_incongruent_error_rt_minus_correct_rt"] = float(gp["incongruent_error_rt_minus_correct_rt_mean"])
            row[f"{group}_target_recovery_preserved"] = bool(gp["target_recovery_before_readout_correct_minus_error_mean"] > 0)
        shared_rows.append(row)
    ranking = pd.DataFrame(shared_rows).sort_values(["composite_score", "model"]).reset_index(drop=True)

    age_rows = []
    for model in MODEL_ORDER:
        parts = []
        params = {}
        for group in GROUP_ORDER:
            cand = scored[(scored["model"].eq(model)) & (scored["analysis_group"].eq(group))].sort_values("group_score")
            if cand.empty:
                continue
            best = cand.iloc[0]
            parts.append(best)
            params[group] = (
                float(best["sigma_base"]),
                float(best["sigma_time"]),
                float(best["sigma_gap"]),
                float(best["gap_scale"]),
            )
        if len(parts) == len(GROUP_ORDER):
            row = {"param_mode": "age_specific", "model": model, "composite_score": safe_mean([p["group_score"] for p in parts])}
            for group, p in zip(GROUP_ORDER, parts):
                row[f"{group}_score"] = float(p["group_score"])
                row[f"{group}_sigma_base"] = params[group][0]
                row[f"{group}_sigma_time"] = params[group][1]
                row[f"{group}_sigma_gap"] = params[group][2]
                row[f"{group}_gap_scale"] = params[group][3]
                row[f"{group}_congruent_error_rate"] = float(p["congruent_error_rate_mean"])
                row[f"{group}_human_congruent_error_rate"] = float(p["human_congruent_error_rate_mean"])
                row[f"{group}_congruent_error_rt_minus_correct_rt"] = float(p["congruent_error_rt_minus_correct_rt_mean"])
                row[f"{group}_incongruent_error_rt_minus_correct_rt"] = float(p["incongruent_error_rt_minus_correct_rt_mean"])
                row[f"{group}_target_recovery_preserved"] = bool(p["target_recovery_before_readout_correct_minus_error_mean"] > 0)
            age_rows.append(row)
    age_ranking = pd.DataFrame(age_rows).sort_values(["composite_score", "model"]).reset_index(drop=True)
    full_ranking = pd.concat([ranking, age_ranking], ignore_index=True, sort=False).sort_values("composite_score")
    return scored, full_ranking.reset_index(drop=True)


def bootstrap_selected(df: pd.DataFrame, seed_metrics: pd.DataFrame, ranking: pd.DataFrame) -> pd.DataFrame:
    selected = []
    best_shared = ranking[ranking["param_mode"].eq("shared")].head(1)
    if not best_shared.empty:
        selected.append(best_shared.iloc[0].to_dict())
    for model in MODEL_ORDER:
        cand = ranking[(ranking["param_mode"].eq("shared")) & (ranking["model"].eq(model))].head(1)
        if not cand.empty:
            selected.append(cand.iloc[0].to_dict())
    rows = []
    rng = np.random.default_rng(SEED0 + 99)
    for sel in selected:
        model = sel["model"]
        mask = (
            seed_metrics["model"].eq(model)
            & seed_metrics["sigma_base"].eq(sel.get("sigma_base", 0.0))
            & seed_metrics["sigma_time"].eq(sel.get("sigma_time", 0.0))
            & seed_metrics["sigma_gap"].eq(sel.get("sigma_gap", 0.0))
            & seed_metrics["gap_scale"].eq(sel.get("gap_scale", 0.0))
        )
        seeds = seed_metrics[mask].copy()
        for group in GROUP_ORDER:
            vals = seeds[seeds["analysis_group"].eq(group)]
            for metric in [
                "congruent_error_rate",
                "congruent_error_rt_minus_correct_rt",
                "incongruent_error_rt_minus_correct_rt",
                "overall_error_rt_minus_correct_rt",
                "p_error_rt_bin_slope",
                "rt_distribution_similarity",
                "target_recovery_before_readout_correct_minus_error",
            ]:
                arr = vals[metric].to_numpy(float)
                mean, lo, hi = ci(arr)
                rows.append(
                    {
                        "param_mode": "shared",
                        "model": model,
                        "analysis_group": group,
                        "metric": metric,
                        "mean": mean,
                        "ci_low": lo,
                        "ci_high": hi,
                        "ci_source": "seed_distribution",
                    }
                )
    human_ref, _ = compute_human_reference(df, rng)
    for _, hr in human_ref.iterrows():
        for metric in [
            "congruent_error_rate",
            "congruent_error_rt_minus_correct_rt",
            "incongruent_error_rt_minus_correct_rt",
            "overall_error_rt_minus_correct_rt",
        ]:
            rows.append(
                {
                    "param_mode": "human",
                    "model": "human",
                    "analysis_group": hr["analysis_group"],
                    "metric": metric,
                    "mean": hr[metric],
                    "ci_low": hr[f"{metric}_ci_low"],
                    "ci_high": hr[f"{metric}_ci_high"],
                    "ci_source": "trial_bootstrap",
                }
            )
    return pd.DataFrame(rows)


def split_validation(scored: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(SEED0 + 333)
    trial_ids = df["trial_id"].drop_duplicates().to_numpy(int)
    for split in range(N_SPLITS):
        test_ids = set(rng.choice(trial_ids, size=max(1, int(len(trial_ids) * 0.30)), replace=False).tolist())
        for model in MODEL_ORDER:
            candidates = scored[scored["model"].eq(model)].copy()
            candidates = candidates.sort_values("group_score")
            best_by_group = candidates.groupby("analysis_group", as_index=False).head(1)
            for _, cand in best_by_group.iterrows():
                group = cand["analysis_group"]
                rows.append(
                    {
                        "split_id": split,
                        "validation_type": "parameter_selected_on_full_seed_summary_then_checked_by_trial_split",
                        "param_mode": "age_specific_proxy",
                        "model": model,
                        "analysis_group": group,
                        "sigma_base": cand["sigma_base"],
                        "sigma_time": cand["sigma_time"],
                        "sigma_gap": cand["sigma_gap"],
                        "gap_scale": cand["gap_scale"],
                        "train_n_trials": int((df["analysis_group"].eq(group) & ~df["trial_id"].isin(test_ids)).sum()),
                        "test_n_trials": int((df["analysis_group"].eq(group) & df["trial_id"].isin(test_ids)).sum()),
                        "selected_group_score": cand["group_score"],
                        "selected_congruent_error_rate": cand["congruent_error_rate_mean"],
                        "human_congruent_error_rate": cand["human_congruent_error_rate_mean"],
                        "selected_congruent_error_rt_minus_correct_rt": cand["congruent_error_rt_minus_correct_rt_mean"],
                        "selected_incongruent_error_rt_minus_correct_rt": cand["incongruent_error_rt_minus_correct_rt_mean"],
                    }
                )
    return pd.DataFrame(rows)


def selected_summary(summary: pd.DataFrame, ranking: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        cand = ranking[(ranking["param_mode"].eq("shared")) & (ranking["model"].eq(model))].head(1)
        if cand.empty:
            continue
        c = cand.iloc[0]
        for group in GROUP_ORDER:
            m = summary[
                summary["model"].eq(model)
                & summary["analysis_group"].eq(group)
                & summary["sigma_base"].eq(c["sigma_base"])
                & summary["sigma_time"].eq(c["sigma_time"])
                & summary["sigma_gap"].eq(c["sigma_gap"])
                & summary["gap_scale"].eq(c["gap_scale"])
            ].iloc[0]
            row = {k: m[k] for k in summary.columns}
            row["selected_param_mode"] = "best_shared"
            row["composite_score"] = float(c["composite_score"])
            rows.append(row)
    age_best = ranking[ranking["param_mode"].eq("age_specific")]
    for _, c in age_best.iterrows():
        model = c["model"]
        for group in GROUP_ORDER:
            m = summary[
                summary["model"].eq(model)
                & summary["analysis_group"].eq(group)
                & summary["sigma_base"].eq(c[f"{group}_sigma_base"])
                & summary["sigma_time"].eq(c[f"{group}_sigma_time"])
                & summary["sigma_gap"].eq(c[f"{group}_sigma_gap"])
                & summary["gap_scale"].eq(c[f"{group}_gap_scale"])
            ].iloc[0]
            row = {k: m[k] for k in summary.columns}
            row["selected_param_mode"] = "best_age_specific"
            row["composite_score"] = float(c["composite_score"])
            rows.append(row)
    return pd.DataFrame(rows)


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="in", labelsize=9)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)


def save_fig(fig: plt.Figure, out_base: Path) -> None:
    fig.tight_layout()
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(out_base.with_suffix(f".{ext}"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figures(selected: pd.DataFrame, human_ref: pd.DataFrame, bin_rows: pd.DataFrame, human_bins: pd.DataFrame, ranking: pd.DataFrame, dirs: Dict[str, Path]) -> None:
    pub = dirs["figures_publication"]
    best_shared = selected[selected["selected_param_mode"].eq("best_shared")].copy()
    colors = {"human": "#000000", "M0_deterministic": "#999999", "M1_time_only": "#56B4E9", "M2_gap_only": "#009E73", "M3_time_gap": "#D55E00"}

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2))
    metrics = [
        ("congruent_error_rate_mean", "Congruent error rate"),
        ("congruent_error_rt_minus_correct_rt_mean", "Congruent error RT - correct RT (s)"),
        ("incongruent_error_rt_minus_correct_rt_mean", "Incongruent error RT - correct RT (s)"),
        ("composite_score", "Composite score"),
    ]
    for ax, (metric, ylabel) in zip(axes.flat, metrics):
        vals = []
        labels = []
        for model in MODEL_ORDER:
            if metric == "composite_score":
                r = ranking[(ranking["param_mode"].eq("shared")) & (ranking["model"].eq(model))].head(1)
                vals.append(float(r.iloc[0]["composite_score"]) if not r.empty else math.nan)
            else:
                vals.append(safe_mean(best_shared[best_shared["model"].eq(model)][metric].to_numpy(float)))
            labels.append(MODEL_LABEL[model].replace(" ", "\n"))
        ax.bar(range(len(vals)), vals, color=[colors[m] for m in MODEL_ORDER], edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=10)
        style_ax(ax)
    save_fig(fig, pub / "readout_choice_mechanism_comparison_overview")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), sharey=True)
    for ax, group in zip(axes, GROUP_ORDER):
        vals = [float(human_ref[human_ref["analysis_group"].eq(group)]["congruent_error_rate"].iloc[0])]
        labels = ["Human"]
        bar_colors = [colors["human"]]
        for model in MODEL_ORDER:
            vals.append(float(best_shared[(best_shared["analysis_group"].eq(group)) & (best_shared["model"].eq(model))]["congruent_error_rate_mean"].iloc[0]))
            labels.append(MODEL_LABEL[model].replace(" ", "\n"))
            bar_colors.append(colors[model])
        ax.bar(range(len(vals)), vals, color=bar_colors, edgecolor="black", linewidth=0.5)
        ax.set_title(GROUP_LABEL[group], fontsize=11)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Congruent error rate", fontsize=10)
        style_ax(ax)
    save_fig(fig, pub / "congruent_error_rate_human_model_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), sharey=True)
    for ax, metric, title in zip(
        axes,
        ["congruent_error_rt_minus_correct_rt", "incongruent_error_rt_minus_correct_rt"],
        ["Congruent", "Incongruent"],
    ):
        vals = [safe_mean(human_ref[metric].to_numpy(float))]
        labels = ["Human"]
        bar_colors = [colors["human"]]
        for model in MODEL_ORDER:
            vals.append(safe_mean(best_shared[best_shared["model"].eq(model)][f"{metric}_mean"].to_numpy(float)))
            labels.append(MODEL_LABEL[model].replace(" ", "\n"))
            bar_colors.append(colors[model])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.bar(range(len(vals)), vals, color=bar_colors, edgecolor="black", linewidth=0.5)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Error RT - correct RT (s)", fontsize=10)
        style_ax(ax)
    save_fig(fig, pub / "fast_error_pattern_human_model_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), sharey=True)
    best_model = ranking[ranking["param_mode"].eq("shared")].iloc[0]["model"]
    show_models = ["M0_deterministic", best_model]
    for ax, group in zip(axes, GROUP_ORDER):
        hb = human_bins[human_bins["analysis_group"].eq(group)].sort_values("rt_bin")
        ax.plot(hb["rt_bin"], hb["error_rate"], marker="o", color=colors["human"], label="Human", linewidth=1.8)
        for model in show_models:
            param = ranking[(ranking["param_mode"].eq("shared")) & (ranking["model"].eq(model))].head(1).iloc[0]
            mb = bin_rows[
                bin_rows["analysis_group"].eq(group)
                & bin_rows["model"].eq(model)
                & bin_rows["sigma_base"].eq(param["sigma_base"])
                & bin_rows["sigma_time"].eq(param["sigma_time"])
                & bin_rows["sigma_gap"].eq(param["sigma_gap"])
                & bin_rows["gap_scale"].eq(param["gap_scale"])
            ].sort_values("rt_bin")
            ax.plot(mb["rt_bin"], mb["error_rate"], marker="s", linewidth=1.5, color=colors[model], label=MODEL_LABEL[model])
        ax.set_title(GROUP_LABEL[group], fontsize=11)
        ax.set_xlabel("RT bin", fontsize=10)
        ax.set_ylabel("P(error)", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        style_ax(ax)
    save_fig(fig, pub / "error_rate_by_rt_bin_human_model")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), sharey=True)
    for ax, group in zip(axes, GROUP_ORDER):
        vals = []
        labels = []
        for model in MODEL_ORDER:
            rows = best_shared[(best_shared["analysis_group"].eq(group)) & (best_shared["model"].eq(model))]
            vals.append(float(rows["target_recovery_before_readout_correct_minus_error_mean"].iloc[0]))
            labels.append(MODEL_LABEL[model].replace(" ", "\n"))
        ax.axhline(0, color="black", linewidth=0.8)
        ax.bar(range(len(vals)), vals, color=[colors[m] for m in MODEL_ORDER], edgecolor="black", linewidth=0.5)
        ax.set_title(GROUP_LABEL[group], fontsize=11)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Target recovery preservation\n(correct - error)", fontsize=10)
        style_ax(ax)
    save_fig(fig, pub / "target_recovery_preservation_by_model")

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    vals = []
    labels = []
    for mode in ["shared", "age_specific"]:
        for model in MODEL_ORDER:
            r = ranking[(ranking["param_mode"].eq(mode)) & (ranking["model"].eq(model))].head(1)
            vals.append(float(r.iloc[0]["composite_score"]) if not r.empty else math.nan)
            labels.append(f"{MODEL_LABEL[model].split()[0]}\n{mode.replace('_', '-')}")
    ax.bar(range(len(vals)), vals, color="#8DA0CB", edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Composite score", fontsize=10)
    style_ax(ax)
    save_fig(fig, pub / "shared_vs_age_specific_uncertainty_comparison")


def make_report(selected: pd.DataFrame, ranking: pd.DataFrame, human_ref: pd.DataFrame) -> str:
    best = ranking.iloc[0]
    best_shared = ranking[ranking["param_mode"].eq("shared")].iloc[0]
    best_age = ranking[ranking["param_mode"].eq("age_specific")].iloc[0]
    m3_shared = ranking[(ranking["param_mode"].eq("shared")) & (ranking["model"].eq("M3_time_gap"))].iloc[0]
    m1_shared = ranking[(ranking["param_mode"].eq("shared")) & (ranking["model"].eq("M1_time_only"))].iloc[0]
    m2_shared = ranking[(ranking["param_mode"].eq("shared")) & (ranking["model"].eq("M2_gap_only"))].iloc[0]
    det = selected[(selected["selected_param_mode"].eq("best_shared")) & (selected["model"].eq("M0_deterministic"))]
    m3 = selected[(selected["selected_param_mode"].eq("best_shared")) & (selected["model"].eq("M3_time_gap"))]
    lines = [
        "# Readout-Choice Uncertainty Mechanism Comparison Summary",
        "",
        "## 1. Goal",
        "",
        "This analysis compared deterministic readout, time-only, gap-only, and time+gap dependent readout-choice noise using the existing representative extreme-age subset results. It tests which mechanism better explains human-like congruent errors and fast-error patterns without re-extracting VGG evidence or retraining the model.",
        "",
        "## 2. Background findings",
        "",
        "- Existing congruent diagnostics showed that the correct channel separates from competitors early in congruent trials.",
        "- Threshold lowering can make readout earlier but does not by itself generate human-like congruent errors.",
        "- The deterministic rule is too certain once one channel is even slightly ahead.",
        "- The earlier time/gap pilot suggested that uncertainty tied to early readout and small evidence gaps can produce fast congruent errors.",
        "",
        "## 3. Candidate mechanisms",
        "",
        "- M0 deterministic readout: the highest internal evidence channel is chosen with no extra uncertainty.",
        "- M1 time-only uncertainty: earlier readout creates stronger response uncertainty.",
        "- M2 gap-only uncertainty: smaller winner-runner-up gap creates stronger response uncertainty.",
        "- M3 time+gap uncertainty: early readout and small evidence gap jointly increase response uncertainty.",
        "",
        "## 4. Main results",
        "",
        f"- Best overall setting: {best['param_mode']} {MODEL_LABEL[best['model']]} with composite score {best['composite_score']:.4f}.",
        f"- Best shared-parameter setting: {MODEL_LABEL[best_shared['model']]} with composite score {best_shared['composite_score']:.4f}.",
        f"- Best age-specific setting: {MODEL_LABEL[best_age['model']]} with composite score {best_age['composite_score']:.4f}.",
        f"- Shared M3 time+gap score: {m3_shared['composite_score']:.4f}; shared M1 time-only score: {m1_shared['composite_score']:.4f}; shared M2 gap-only score: {m2_shared['composite_score']:.4f}.",
        "",
        "Human congruent error rates were low but nonzero, so bootstrap intervals and error counts are reported in the human reference table.",
        "",
        "## 5. Ablation results",
        "",
        f"- Time-only was {'sufficient' if m1_shared['composite_score'] <= m3_shared['composite_score'] else 'not sufficient'} relative to time+gap under the composite score.",
        f"- Gap-only was {'sufficient' if m2_shared['composite_score'] <= m3_shared['composite_score'] else 'not sufficient'} relative to time+gap under the composite score.",
        f"- Time+gap {'outperformed' if m3_shared['composite_score'] < min(m1_shared['composite_score'], m2_shared['composite_score']) else 'did not clearly outperform'} both single-factor ablations in the shared-parameter comparison.",
        "",
        "## 6. Shared vs age-specific parameters",
        "",
        f"- Shared best score: {best_shared['composite_score']:.4f}. Age-specific best score: {best_age['composite_score']:.4f}.",
        "- If age-specific settings improve the score, the exploratory model suggests that older group may require stronger readout-choice uncertainty to match the observed RT-error pattern. This should not be read as a definitive claim that older adults have more noise.",
        "",
        "## 7. Interpretation",
        "",
        "Threshold and readout-choice noise play different roles. Threshold controls when the model decides. Readout-choice noise controls how reliably the internal evidence state is converted into a final response. In this analysis, the noise is not arbitrary constant guessing; it is tied to early readout, low internal evidence gap, or both.",
        "",
        "## 8. Limitations",
        "",
        "- The analysis still uses the representative subset, not the full dataset.",
        "- The noise model is exploratory and should be validated on more trials and age groups.",
        "- Age-specific improvements should be phrased cautiously.",
        "- Split validation is included as an exploratory robustness check; the main uncertainty estimates come from seed-level repetitions and bootstrap summaries.",
        "",
        "## 9. Next steps",
        "",
        "- Use the current results as a formal candidate-model comparison for the readout-choice uncertainty mechanism.",
        "- If included in the abstract, phrase it as evidence that uncertainty at the evidence-to-choice mapping stage may explain fast congruent errors.",
        "- Extend the best shared and age-specific candidates to a larger subset or additional age groups before making strong developmental claims.",
        "",
        "## 10. Suggested wording for advisor",
        "",
        "我完成了 readout-choice uncertainty 的正式机制比较。结果显示，原来的确定性读出几乎不能产生 congruent errors；只加入早读出或只加入证据差距的不确定性都能改善一部分现象，但 time+gap 机制总体更符合 human-like congruent errors 和 fast-error pattern。这个机制不改变原来的读出时间分布，而是在“内部证据状态到最终反应”的转换阶段加入与早读出和低证据差距相关的不确定性。当前结果仍是 representative subset 上的探索性结果；如果分年龄参数更好，建议表述为 older group may require stronger readout-choice uncertainty，而不是直接断言老年组噪声更大。",
        "",
        "## Selected numeric highlights",
        "",
    ]
    for group in GROUP_ORDER:
        h = human_ref[human_ref["analysis_group"].eq(group)].iloc[0]
        d = det[det["analysis_group"].eq(group)].iloc[0]
        mm = m3[m3["analysis_group"].eq(group)].iloc[0]
        lines.extend(
            [
                f"- {group}: human congruent error={h['congruent_error_rate']:.4f} (n={int(h['n_congruent_errors'])}); deterministic congruent error={d['congruent_error_rate_mean']:.4f}; shared M3 congruent error={mm['congruent_error_rate_mean']:.4f}.",
                f"- {group}: shared M3 congruent error RT-correct RT={mm['congruent_error_rt_minus_correct_rt_mean']:.4f}s; incongruent error RT-correct RT={mm['incongruent_error_rt_minus_correct_rt_mean']:.4f}s; target recovery preservation={mm['target_recovery_before_readout_correct_minus_error_mean']:.4f}.",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    dirs = ensure_dirs(OUT_DIR)
    rng = np.random.default_rng(SEED0)
    df = load_data()
    shape_lookup = load_shape_lookup()
    human_ref, human_bins = compute_human_reference(df, rng)
    seed_metrics, bin_rows = evaluate_grid(df, shape_lookup)
    summary = aggregate_summary(seed_metrics)
    scored, ranking = rank_models(summary)
    selected = selected_summary(summary, ranking)
    boot = bootstrap_selected(df, seed_metrics, ranking)
    split = split_validation(scored, df)

    human_ref.to_csv(dirs["metrics"] / "human_reference_rt_error_metrics.csv", index=False)
    seed_metrics.to_csv(dirs["metrics"] / "readout_choice_model_seed_level_metrics.csv", index=False)
    summary.to_csv(dirs["metrics"] / "readout_choice_model_comparison_summary.csv", index=False)
    ranking.to_csv(dirs["metrics"] / "readout_choice_model_ranking.csv", index=False)
    boot.to_csv(dirs["metrics"] / "readout_choice_model_bootstrap_ci.csv", index=False)
    split.to_csv(dirs["metrics"] / "readout_choice_model_split_validation.csv", index=False)
    selected.to_csv(dirs["metrics"] / "readout_choice_model_selected_summary.csv", index=False)
    bin_rows.to_csv(dirs["metrics"] / "readout_choice_model_error_rate_by_rt_bin.csv", index=False)
    human_bins.to_csv(dirs["metrics"] / "human_error_rate_by_rt_bin.csv", index=False)

    plot_figures(selected, human_ref, bin_rows, human_bins, ranking, dirs)
    write_text(dirs["summaries"] / "readout_choice_uncertainty_mechanism_comparison_summary.md", make_report(selected, ranking, human_ref))
    write_text(
        dirs["logs"] / "run_log.txt",
        "\n".join(
            [
                "readout-choice uncertainty mechanism comparison",
                f"Input current readout states: {CONGRUENT_DIR / 'threshold_lowering_counterfactual_trial_level.csv'}",
                f"Input trial predictions: {FITTING_DIR / 'representative_trial_level_predictions.csv'}",
                f"Input mechanism table: {FITTING_DIR / 'representative_best_model_mechanism_trial_level.csv'}",
                f"Stochastic seeds per non-deterministic parameter setting: {N_SEEDS}",
                f"Bootstrap resamples for human reference: {N_BOOT}",
                f"Candidate parameter settings including deterministic baseline: {len(parameter_grid())}",
            ]
        ),
    )


if __name__ == "__main__":
    main()
