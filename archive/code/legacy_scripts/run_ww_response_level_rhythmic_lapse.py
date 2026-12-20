#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".matplotlib-cache"))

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
BEST_DIR = BASE_DIR / "best_model_R5_combined_best/results"
CONGRUENT_DIAG_DIR = BASE_DIR / "congruent_ww_dynamics_diagnostic/metrics"
FIXED_DIR = PROJECT_ROOT / "artifacts/results/model/diagnostics/ww_response_level_bernoulli_lapse_20260609_193738"
OUT_PARENT = PROJECT_ROOT / "artifacts/results/model/diagnostics"

DT_S = 0.010
N_CHANNELS = 4
RT_BINS = 5

PILOT_SEEDS = [2026061001, 2026061002]
CONFIRM_SEEDS = list(range(2026061101, 2026061121))
TARGET_LAPSE_PROPORTIONS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
T_MIN_GRID_S = [0.02, 0.05, 0.10, 0.15]
T_PEAK_GRID_S = [0.05, 0.10, 0.15, 0.20, 0.25]
FREQ_GRID_HZ = [4, 6, 8, 10, 12]
MOD_DEPTH_GRID = [0.50, 0.75, 1.00]
EARLY_T_MAX_GRID_S = [0.15, 0.25, 0.35]

GROUP_ORDER = ["young_20_29", "older_80_89"]
GROUP_LABEL = {"young_20_29": "Young 20-29", "older_80_89": "Older 80-89"}
COND_LABEL = {0: "congruent", 1: "incongruent"}
COLOR = {
    "human": "#1f77b4",
    "no_lapse": "#4d4d4d",
    "fixed_hazard": "#ff7f0e",
    "phase_locked": "#d62728",
    "phase_random": "#9467bd",
    "early_window": "#2ca02c",
    "normal": "#4d4d4d",
    "lapse": "#d62728",
}


def ensure_dirs(root: Path) -> Dict[str, Path]:
    dirs = {"root": root, "figures": root / "figures", "tables": root / "tables"}
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=False if path == root else True)
    return dirs


def write_text(path: Path, lines: Iterable[str]) -> None:
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def safe_mean(x: Iterable[float]) -> float:
    arr = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else math.nan


def safe_sd(x: Iterable[float]) -> float:
    arr = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.std(ddof=1)) if arr.size > 1 else math.nan


def q(x: Iterable[float], p: float) -> float:
    arr = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, p)) if arr.size else math.nan


def rmse(a: Iterable[float], b: Iterable[float]) -> float:
    aa = np.asarray(list(a), dtype=float)
    bb = np.asarray(list(b), dtype=float)
    mask = np.isfinite(aa) & np.isfinite(bb)
    return float(np.sqrt(np.mean((aa[mask] - bb[mask]) ** 2))) if mask.any() else math.nan


def setup_plot() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#dddddd",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.7,
            "legend.frameon": False,
        }
    )


def savefig(fig: plt.Figure, fig_dir: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_inputs() -> Tuple[pd.DataFrame, pd.DataFrame]:
    trial_path = BEST_DIR / "best_model_trial_level_predictions.csv"
    mechanism_path = BEST_DIR / "best_model_mechanism_trial_level.csv"
    gap_path = CONGRUENT_DIAG_DIR / "readout_gap_trial_level.csv"
    for path in [trial_path, mechanism_path, gap_path]:
        if not path.exists():
            raise FileNotFoundError(path)
    trials = pd.read_csv(trial_path)
    mechanism = pd.read_csv(mechanism_path)
    gaps = pd.read_csv(gap_path)
    trials = trials.copy()
    trials["trial_id"] = trials["row_index"].astype(int)
    mechanism = mechanism[["trial_id", "readout_time_from_decision_onset"]].drop_duplicates("trial_id")
    trials = trials.merge(mechanism, on="trial_id", how="left")
    if trials["readout_time_from_decision_onset"].isna().any():
        raise RuntimeError("Missing mechanism readout time for one or more trials.")
    trials["congruency_name"] = trials["congruency"].map(COND_LABEL)
    trials["ww_time_s"] = np.maximum(0.0, trials["readout_time_from_decision_onset"].astype(float))
    trials["nondecision_time_s"] = np.maximum(0.0, trials["pred_rt"].astype(float) - trials["ww_time_s"])
    trials["normal_choice"] = trials["pred_choice"].astype(int)
    trials["correct_label"] = trials["target_label"].astype(int)
    trials["human_choice"] = trials["response_label"].astype(int)
    trials["analysis_group"] = trials["analysis_group"].astype(str)
    return trials, gaps


def quantile_bins(values: np.ndarray, n_bins: int = RT_BINS) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    labels = np.empty(len(values), dtype=int)
    for i, idx in enumerate(np.array_split(order, n_bins), start=1):
        labels[idx] = i
    return labels


def attach_rt_bins(df: pd.DataFrame, source_col: str = "rt") -> pd.DataFrame:
    out = df.copy()
    out["rt_bin"] = 0
    for _, idx in out.groupby("analysis_group").groups.items():
        out.loc[idx, "rt_bin"] = quantile_bins(out.loc[idx, source_col].to_numpy(float))
    return out


def caf_table(df: pd.DataFrame, source: str, condition_scope: str = "overall") -> pd.DataFrame:
    rows = []
    if condition_scope == "overall":
        parts = [("overall", df)]
    elif condition_scope == "congruency":
        parts = [(name, part) for name, part in df.groupby("congruency_name", sort=False)]
    elif condition_scope == "age_group":
        parts = [(group, part) for group, part in df.groupby("analysis_group", sort=False)]
    else:
        raise ValueError(condition_scope)
    for condition, part0 in parts:
        for (group, rt_bin), part in part0.groupby(["analysis_group", "rt_bin"], sort=True):
            acc = safe_mean(part["correct"].astype(float).to_numpy())
            rows.append(
                {
                    "source": source,
                    "condition_scope": condition_scope,
                    "condition": condition,
                    "analysis_group": group,
                    "rt_bin": int(rt_bin),
                    "n_trials": int(len(part)),
                    "mean_rt": safe_mean(part["rt"]),
                    "accuracy": acc,
                    "error_rate": 1.0 - acc,
                }
            )
    return pd.DataFrame(rows)


def make_source_df(trials: pd.DataFrame, source: str, rt_col: str, choice_col: str, correct_col: str) -> pd.DataFrame:
    cols = [
        "trial_id",
        "analysis_group",
        "congruency",
        "congruency_name",
        "target_label",
        "flanker_label",
        "ww_time_s",
        "nondecision_time_s",
        "pred_rt",
        "true_rt",
        "normal_choice",
        "model_correct",
        "human_correct",
    ]
    out = trials[cols].copy()
    out["source"] = source
    out["model_family"] = source
    out["rt"] = trials[rt_col].astype(float).to_numpy()
    out["choice"] = trials[choice_col].astype(int).to_numpy()
    out["correct"] = trials[correct_col].astype(bool).to_numpy()
    out["trial_type"] = "human" if source == "human" else "normal"
    out["lapse_time_s"] = np.nan
    out["lapse_step"] = -1
    return attach_rt_bins(out, "rt")


def hazard_vector(
    times: np.ndarray,
    model_family: str,
    h_mean: float,
    m: float,
    f_hz: float,
    t_peak_s: float,
    t_min_s: float,
    t_max_s: float | None,
    phi: float = 0.0,
) -> np.ndarray:
    if model_family == "fixed_hazard":
        h = np.full_like(times, h_mean, dtype=float)
    elif model_family in {"phase_locked", "early_window"}:
        h = h_mean * (1.0 + m * np.cos(2.0 * np.pi * f_hz * (times - t_peak_s)))
    elif model_family == "phase_random":
        h = h_mean * (1.0 + m * np.cos(2.0 * np.pi * f_hz * times + phi))
    else:
        raise ValueError(model_family)
    mask = times >= t_min_s
    if t_max_s is not None:
        mask &= times <= t_max_s
    return np.clip(np.where(mask, h, 0.0), 0.0, None)


def expected_lapse_prop(
    trials: pd.DataFrame,
    model_family: str,
    h_mean: float,
    m: float,
    f_hz: float,
    t_peak_s: float,
    t_min_s: float,
    t_max_s: float | None,
) -> float:
    ww = trials["ww_time_s"].to_numpy(float)
    if ww.size == 0 or h_mean <= 0:
        return 0.0
    max_t = float(np.nanmax(ww))
    if max_t < t_min_s:
        return 0.0
    times = np.arange(0.0, max_t + 0.5 * DT_S, DT_S)
    h = hazard_vector(times, model_family, h_mean, m, f_hz, t_peak_s, t_min_s, t_max_s)
    cumulative_hazard = np.cumsum(h * DT_S)
    steps = np.clip(np.floor((ww + 0.5 * DT_S) / DT_S).astype(int), 0, len(cumulative_hazard) - 1)
    probs = 1.0 - np.exp(-cumulative_hazard[steps])
    probs = np.where(ww >= t_min_s, probs, 0.0)
    return float(np.mean(probs))


def h_mean_from_target(
    trials: pd.DataFrame,
    model_family: str,
    target_prop: float,
    m: float,
    f_hz: float,
    t_peak_s: float,
    t_min_s: float,
    t_max_s: float | None,
) -> float:
    if target_prop <= 0:
        return 0.0
    lo, hi = 0.0, 0.1
    while expected_lapse_prop(trials, model_family, hi, m, f_hz, t_peak_s, t_min_s, t_max_s) < target_prop and hi < 5000:
        hi *= 2
    for _ in range(55):
        mid = (lo + hi) / 2.0
        if expected_lapse_prop(trials, model_family, mid, m, f_hz, t_peak_s, t_min_s, t_max_s) < target_prop:
            lo = mid
        else:
            hi = mid
    return float(hi)


def simulate_lapse(trials: pd.DataFrame, params: Dict[str, float | int | str | None], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = trials.copy()
    n = len(out)
    model_family = str(params["model_family"])
    h_mean = float(params["h_mean_per_s"])
    m = float(params.get("modulation_depth", 0.0) or 0.0)
    f_hz = float(params.get("frequency_hz", 0.0) or 0.0)
    t_peak_s = float(params.get("t_peak_s", 0.0) or 0.0)
    t_min_s = float(params.get("t_min_s", 0.0) or 0.0)
    raw_tmax = params.get("t_max_s")
    t_max_s = None if pd.isna(raw_tmax) or raw_tmax is None else float(raw_tmax)
    ww_time = out["ww_time_s"].to_numpy(float)
    has_lapse = np.zeros(n, dtype=bool)
    lapse_step = np.full(n, -1, dtype=int)
    lapse_time = np.full(n, np.nan, dtype=float)
    phase = np.full(n, np.nan, dtype=float)

    if h_mean > 0 and n:
        max_t = float(np.nanmax(ww_time))
        times = np.arange(0.0, max_t + 0.5 * DT_S, DT_S)
        ww_steps = np.clip(np.floor((ww_time + 0.5 * DT_S) / DT_S).astype(int), 0, len(times) - 1)
        eligible = ww_time >= t_min_s
        u = rng.random(n)
        if model_family == "phase_random":
            phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
            phase[:] = phi
            h = h_mean * (1.0 + m * np.cos(2.0 * np.pi * f_hz * times[None, :] + phi[:, None]))
            mask = times[None, :] >= t_min_s
            if t_max_s is not None:
                mask &= times[None, :] <= t_max_s
            h = np.clip(np.where(mask, h, 0.0), 0.0, None)
            cumulative = np.cumsum(h * DT_S, axis=1)
            fmat = 1.0 - np.exp(-cumulative)
            end_prob = fmat[np.arange(n), ww_steps]
            has_lapse = eligible & (u < end_prob)
            if has_lapse.any():
                first_hit = np.argmax(fmat[has_lapse] >= u[has_lapse, None], axis=1)
                lapse_step[has_lapse] = first_hit.astype(int)
                lapse_time[has_lapse] = times[first_hit]
        else:
            h = hazard_vector(times, model_family, h_mean, m, f_hz, t_peak_s, t_min_s, t_max_s)
            cumulative = np.cumsum(h * DT_S)
            f = 1.0 - np.exp(-cumulative)
            end_prob = f[ww_steps]
            has_lapse = eligible & (u < end_prob)
            if has_lapse.any():
                first_hit = np.searchsorted(f, u[has_lapse], side="left")
                first_hit = np.minimum(first_hit, ww_steps[has_lapse])
                lapse_step[has_lapse] = first_hit.astype(int)
                lapse_time[has_lapse] = times[first_hit]

    lapse_choice = rng.integers(0, N_CHANNELS, size=n)
    choice = np.where(has_lapse, lapse_choice, out["normal_choice"].to_numpy(int))
    rt = np.where(has_lapse, lapse_time + out["nondecision_time_s"].to_numpy(float), out["pred_rt"].to_numpy(float))
    out["source"] = model_family
    out["model_family"] = model_family
    out["trial_type"] = np.where(has_lapse, "lapse", "normal")
    out["rt"] = rt
    out["choice"] = choice
    out["correct"] = choice == out["target_label"].to_numpy(int)
    out["lapse_time_s"] = lapse_time
    out["lapse_step"] = lapse_step
    out["seed_lapse"] = seed
    out["phase_random_phi"] = phase
    for key, val in params.items():
        out[key] = val
    return attach_rt_bins(out, "rt")


def rt_distribution_mismatch(model: pd.DataFrame, human: pd.DataFrame) -> float:
    diffs = []
    for group in GROUP_ORDER:
        m = model[model["analysis_group"].eq(group)]["rt"].to_numpy(float)
        h = human[human["analysis_group"].eq(group)]["rt"].to_numpy(float)
        diffs.extend([q(m, p) - q(h, p) for p in [0.1, 0.25, 0.5, 0.75, 0.9]])
    return float(np.sqrt(np.mean(np.square(diffs))))


def caf_rmse(model_caf: pd.DataFrame, human_caf: pd.DataFrame, condition: str = "overall") -> float:
    if condition == "overall":
        m = model_caf[model_caf["condition_scope"].eq("overall")]
        h = human_caf[human_caf["condition_scope"].eq("overall")]
    else:
        m = model_caf[model_caf["condition_scope"].eq("congruency") & model_caf["condition"].eq(condition)]
        h = human_caf[human_caf["condition_scope"].eq("congruency") & human_caf["condition"].eq(condition)]
    merged = m.merge(h, on=["condition_scope", "condition", "analysis_group", "rt_bin"], suffixes=("_model", "_human"))
    return rmse(merged["accuracy_model"], merged["accuracy_human"])


def fast_congruent_error_summary(df: pd.DataFrame, source: str) -> Dict[str, float | int | str]:
    part = df[df["congruency_name"].eq("congruent") & df["rt_bin"].eq(1)]
    err = part[~part["correct"].astype(bool)]
    lapse_err = err[err["trial_type"].eq("lapse")] if "trial_type" in err else err.iloc[0:0]
    return {
        "source": source,
        "n_congruent_fast_trials": int(len(part)),
        "n_congruent_fast_errors": int(len(err)),
        "congruent_fast_error_rate": float(len(err) / len(part)) if len(part) else math.nan,
        "n_congruent_fast_errors_from_lapse": int(len(lapse_err)),
        "prop_congruent_fast_errors_from_lapse": float(len(lapse_err) / len(err)) if len(err) else math.nan,
    }


def lapse_props_by_bin(model_df: pd.DataFrame) -> Tuple[float, float]:
    by = model_df.groupby("rt_bin")["trial_type"].apply(lambda s: safe_mean(s.eq("lapse").astype(float).to_numpy()))
    return float(by.get(1, math.nan)), float(by.get(RT_BINS, math.nan))


def metric_row(
    model_df: pd.DataFrame,
    human_df: pd.DataFrame,
    model_caf: pd.DataFrame,
    human_caf: pd.DataFrame,
    params: Dict[str, float | int | str | None],
    seed: int,
    stage: str,
) -> Dict[str, float | int | str | None]:
    fast = model_caf[model_caf["condition_scope"].eq("overall") & model_caf["rt_bin"].eq(1)]
    slow = model_caf[model_caf["condition_scope"].eq("overall") & model_caf["rt_bin"].eq(RT_BINS)]
    h_fast = human_caf[human_caf["condition_scope"].eq("overall") & human_caf["rt_bin"].eq(1)]
    h_slow = human_caf[human_caf["condition_scope"].eq("overall") & human_caf["rt_bin"].eq(RT_BINS)]
    congr_fast = fast_congruent_error_summary(model_df, str(params["model_family"]))
    fast_lapse, slow_lapse = lapse_props_by_bin(model_df)
    lapse_df = model_df[model_df["trial_type"].eq("lapse")]
    t_min = float(params.get("t_min_s", math.nan) or math.nan)
    t_max_raw = params.get("t_max_s")
    t_max = math.nan if t_max_raw is None or pd.isna(t_max_raw) else float(t_max_raw)
    inside_early = (
        safe_mean(((lapse_df["lapse_time_s"] >= t_min) & (lapse_df["lapse_time_s"] <= t_max)).astype(float).to_numpy())
        if len(lapse_df) and np.isfinite(t_max)
        else math.nan
    )
    row = dict(params)
    row.update(
        {
            "seed": seed,
            "stage": stage,
            "overall_accuracy": safe_mean(model_df["correct"].astype(float).to_numpy()),
            "mean_rt": safe_mean(model_df["rt"]),
            "median_rt": q(model_df["rt"], 0.5),
            "rt_q10": q(model_df["rt"], 0.1),
            "rt_q25": q(model_df["rt"], 0.25),
            "rt_q75": q(model_df["rt"], 0.75),
            "rt_q90": q(model_df["rt"], 0.9),
            "rt_q95": q(model_df["rt"], 0.95),
            "rt_distribution_mismatch": rt_distribution_mismatch(model_df, human_df),
            "caf_rmse": caf_rmse(model_caf, human_caf, "overall"),
            "congruent_caf_rmse": caf_rmse(model_caf, human_caf, "congruent"),
            "incongruent_caf_rmse": caf_rmse(model_caf, human_caf, "incongruent"),
            "congruent_fast_error_rate": congr_fast["congruent_fast_error_rate"],
            "congruent_fast_error_count": congr_fast["n_congruent_fast_errors"],
            "fast_rt_bin_accuracy": safe_mean(fast["accuracy"].to_numpy()),
            "slow_rt_bin_accuracy": safe_mean(slow["accuracy"].to_numpy()),
            "human_fast_rt_bin_accuracy": safe_mean(h_fast["accuracy"].to_numpy()),
            "human_slow_rt_bin_accuracy": safe_mean(h_slow["accuracy"].to_numpy()),
            "lapse_trial_proportion_overall": safe_mean(model_df["trial_type"].eq("lapse").astype(float).to_numpy()),
            "fast_bin_lapse_proportion": fast_lapse,
            "slow_bin_lapse_proportion": slow_lapse,
            "normal_trial_accuracy": safe_mean(model_df[model_df["trial_type"].eq("normal")]["correct"].astype(float).to_numpy()),
            "lapse_trial_accuracy": safe_mean(model_df[model_df["trial_type"].eq("lapse")]["correct"].astype(float).to_numpy()),
            "congruent_fast_errors_from_lapse": congr_fast["n_congruent_fast_errors_from_lapse"],
            "prop_congruent_fast_errors_from_lapse": congr_fast["prop_congruent_fast_errors_from_lapse"],
            "early_window_lapse_inside_proportion": inside_early,
        }
    )
    return row


def model_caf(df: pd.DataFrame, source: str) -> pd.DataFrame:
    return pd.concat(
        [caf_table(df, source, "overall"), caf_table(df, source, "congruency"), caf_table(df, source, "age_group")],
        ignore_index=True,
    )


def param_key_cols() -> List[str]:
    return [
        "model_family",
        "target_lapse_proportion",
        "h_mean_per_s",
        "modulation_depth",
        "frequency_hz",
        "t_peak_s",
        "t_min_s",
        "t_max_s",
    ]


def aggregate_metrics(grid: pd.DataFrame) -> pd.DataFrame:
    keys = param_key_cols()
    metric_cols = [c for c in grid.columns if c not in set(keys + ["seed", "stage"]) and pd.api.types.is_numeric_dtype(grid[c])]
    rows = []
    for vals, part in grid.groupby(keys, dropna=False, sort=True):
        row = dict(zip(keys, vals if isinstance(vals, tuple) else (vals,)))
        row["n_seeds"] = int(part["seed"].nunique())
        for col in metric_cols:
            arr = part[col].to_numpy(float)
            row[f"{col}_mean"] = safe_mean(arr)
            row[f"{col}_sd"] = safe_sd(arr)
            sd = row[f"{col}_sd"]
            row[f"{col}_ci95"] = 1.96 * sd / math.sqrt(len(part)) if np.isfinite(sd) and len(part) > 1 else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def lapse_composition(model_df: pd.DataFrame, params: Dict[str, float | int | str | None], seed: int) -> pd.DataFrame:
    rows = []
    for (group, rt_bin), part in model_df.groupby(["analysis_group", "rt_bin"], sort=True):
        row = {**params, "seed": seed, "analysis_group": group, "rt_bin": int(rt_bin), "n_trials": int(len(part))}
        for typ in ["normal", "lapse"]:
            sub = part[part["trial_type"].eq(typ)]
            row[f"{typ}_n"] = int(len(sub))
            row[f"{typ}_proportion"] = float(len(sub) / len(part)) if len(part) else math.nan
            row[f"{typ}_accuracy"] = safe_mean(sub["correct"].astype(float).to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


def readout_gap_by_rt_bin(no_lapse: pd.DataFrame, best_lapse: pd.DataFrame, gaps: pd.DataFrame) -> pd.DataFrame:
    gap = gaps[["trial_id", "gap_at_readout", "correct_competitor_gap_at_readout"]].drop_duplicates("trial_id")
    rows = []
    for label, df in [("no_lapse", no_lapse), ("best_rhythmic_lapse", best_lapse)]:
        merged = df[["trial_id", "analysis_group", "rt_bin", "trial_type"]].merge(gap, on="trial_id", how="left")
        for (group, rt_bin), part in merged.groupby(["analysis_group", "rt_bin"], sort=True):
            rows.append(
                {
                    "source": label,
                    "analysis_group": group,
                    "rt_bin": int(rt_bin),
                    "n_trials": int(len(part)),
                    "lapse_proportion": safe_mean(part["trial_type"].eq("lapse").astype(float).to_numpy()),
                    "mean_gap_at_WW_readout": safe_mean(part["gap_at_readout"]),
                    "mean_correct_competitor_gap_at_WW_readout": safe_mean(part["correct_competitor_gap_at_readout"]),
                }
            )
    return pd.DataFrame(rows)


def build_params(trials: pd.DataFrame) -> List[Dict[str, float | int | str | None]]:
    params: List[Dict[str, float | int | str | None]] = []
    for target in TARGET_LAPSE_PROPORTIONS:
        for t_min_s in T_MIN_GRID_S:
            h_fixed = h_mean_from_target(trials, "fixed_hazard", target, 0.0, 0.0, 0.0, t_min_s, None)
            params.append(
                {
                    "model_family": "fixed_hazard",
                    "target_lapse_proportion": target,
                    "h_mean_per_s": h_fixed,
                    "modulation_depth": 0.0,
                    "frequency_hz": 0.0,
                    "t_peak_s": 0.0,
                    "t_min_s": t_min_s,
                    "t_max_s": np.nan,
                }
            )
    focused_targets = [0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
    for target in focused_targets:
        for t_min_s in T_MIN_GRID_S:
            for t_peak_s in [0.05, 0.10, 0.15, 0.20]:
                for freq in [6, 8, 10, 12]:
                    for m in MOD_DEPTH_GRID:
                        h = h_mean_from_target(trials, "phase_locked", target, m, freq, t_peak_s, t_min_s, None)
                        common = {
                            "target_lapse_proportion": target,
                            "h_mean_per_s": h,
                            "modulation_depth": m,
                            "frequency_hz": freq,
                            "t_peak_s": t_peak_s,
                            "t_min_s": t_min_s,
                            "t_max_s": np.nan,
                        }
                        params.append({"model_family": "phase_locked", **common})
                        params.append({"model_family": "phase_random", **common})
    # A focused early-window extension. It tests the explicit early vulnerability idea
    # without exploding the full grid.
    for target in focused_targets:
        for t_min_s in [0.02, 0.05, 0.10]:
            for t_max_s in EARLY_T_MAX_GRID_S:
                if t_max_s <= t_min_s:
                    continue
                for t_peak_s in [0.05, 0.10, 0.15]:
                    for freq in [8, 10, 12]:
                        for m in [0.75, 1.00]:
                            h = h_mean_from_target(trials, "early_window", target, m, freq, t_peak_s, t_min_s, t_max_s)
                            params.append(
                                {
                                    "model_family": "early_window",
                                    "target_lapse_proportion": target,
                                    "h_mean_per_s": h,
                                    "modulation_depth": m,
                                    "frequency_hz": freq,
                                    "t_peak_s": t_peak_s,
                                    "t_min_s": t_min_s,
                                    "t_max_s": t_max_s,
                                }
                            )
    return params


def select_confirm_params(pilot_agg: pd.DataFrame, baseline: Dict[str, float], n_each: int = 8) -> pd.DataFrame:
    a = pilot_agg.copy()
    a["fast_error_gain"] = a["congruent_fast_error_rate_mean"] - baseline["congruent_fast_error_rate"]
    a["caf_cost_vs_fixed"] = a["caf_rmse_mean"] - baseline["fixed_caf_rmse"]
    a["accuracy_cost"] = baseline["overall_accuracy"] - a["overall_accuracy_mean"]
    a["fast_selectivity"] = a["fast_bin_lapse_proportion_mean"] - a["slow_bin_lapse_proportion_mean"]
    a["rt_cost"] = a["rt_distribution_mismatch_mean"] - baseline["rt_distribution_mismatch"]
    a["screen_score"] = (
        -4.0 * a["fast_error_gain"]
        + 1.0 * np.maximum(0, a["caf_cost_vs_fixed"])
        + 1.0 * np.maximum(0, a["accuracy_cost"] - 0.08)
        - 1.5 * a["fast_selectivity"]
        + 0.15 * a["target_lapse_proportion"]
        + 0.25 * np.maximum(0, a["rt_cost"])
    )
    keep_parts = []
    for family in ["fixed_hazard", "phase_locked", "phase_random", "early_window"]:
        fam = a[a["model_family"].eq(family)].copy()
        if fam.empty:
            continue
        fam = fam.sort_values(["screen_score", "target_lapse_proportion", "caf_rmse_mean"]).head(n_each)
        keep_parts.append(fam)
    selected = pd.concat(keep_parts, ignore_index=True).drop_duplicates(param_key_cols())

    # Keep matched phase controls in Stage 2 whenever possible, otherwise the
    # locked-vs-random comparison can disappear after screening.
    control_rows = []
    pair_cols = ["target_lapse_proportion", "h_mean_per_s", "modulation_depth", "frequency_hz", "t_peak_s", "t_min_s", "t_max_s"]
    for _, row in selected[selected["model_family"].isin(["phase_locked", "phase_random"])].iterrows():
        counterpart = "phase_random" if row["model_family"] == "phase_locked" else "phase_locked"
        mask = a["model_family"].eq(counterpart)
        for col in pair_cols:
            if pd.isna(row[col]):
                mask &= a[col].isna()
            else:
                mask &= np.isclose(a[col], row[col])
        match = a[mask]
        if not match.empty:
            control_rows.append(match.iloc[0])
    if control_rows:
        selected = pd.concat([selected, pd.DataFrame(control_rows)], ignore_index=True)
    return selected.drop_duplicates(param_key_cols())


def select_best(confirm_agg: pd.DataFrame, baseline: Dict[str, float]) -> pd.Series:
    a = confirm_agg.copy()
    a["fast_error_gain"] = a["congruent_fast_error_rate_mean"] - baseline["congruent_fast_error_rate"]
    a["caf_cost_vs_fixed"] = a["caf_rmse_mean"] - baseline["fixed_caf_rmse"]
    a["accuracy_cost"] = baseline["overall_accuracy"] - a["overall_accuracy_mean"]
    a["fast_selectivity"] = a["fast_bin_lapse_proportion_mean"] - a["slow_bin_lapse_proportion_mean"]
    a["human_gap"] = (baseline["human_congruent_fast_error_rate"] - a["congruent_fast_error_rate_mean"]).abs()
    candidates = a[
        a["model_family"].isin(["phase_locked", "early_window"])
        & (a["target_lapse_proportion"] <= 0.15)
        & (a["fast_error_gain"] > 0)
        & (a["fast_selectivity"] > 0)
        & (a["accuracy_cost"] < 0.12)
    ].copy()
    if candidates.empty:
        candidates = a[a["model_family"].isin(["phase_locked", "early_window"])].copy()
    candidates["selection_score"] = (
        candidates["human_gap"]
        + 0.8 * np.maximum(0, candidates["caf_cost_vs_fixed"])
        + 0.7 * np.maximum(0, candidates["accuracy_cost"] - 0.06)
        - 1.5 * candidates["fast_selectivity"]
        + 0.30 * candidates["target_lapse_proportion"]
    )
    return candidates.sort_values(["selection_score", "target_lapse_proportion"]).iloc[0]


def make_summary_tables(
    human_df: pd.DataFrame,
    no_lapse_df: pd.DataFrame,
    fixed_df: pd.DataFrame,
    best_df: pd.DataFrame,
    human_caf: pd.DataFrame,
    no_lapse_caf: pd.DataFrame,
    fixed_caf: pd.DataFrame,
    best_caf: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fast_summary = pd.DataFrame(
        [
            fast_congruent_error_summary(human_df, "human"),
            fast_congruent_error_summary(no_lapse_df, "no_lapse"),
            fast_congruent_error_summary(fixed_df, "fixed_hazard"),
            fast_congruent_error_summary(best_df, "rhythmic_lapse"),
        ]
    )
    rt_rows = []
    for label, df in [("human", human_df), ("no_lapse", no_lapse_df), ("fixed_hazard", fixed_df), ("rhythmic_lapse", best_df)]:
        rt_rows.append(
            {
                "source": label,
                "mean_rt": safe_mean(df["rt"]),
                "median_rt": q(df["rt"], 0.5),
                "rt_q10": q(df["rt"], 0.1),
                "rt_q25": q(df["rt"], 0.25),
                "rt_q75": q(df["rt"], 0.75),
                "rt_q90": q(df["rt"], 0.9),
                "rt_q95": q(df["rt"], 0.95),
            }
        )
    caf = pd.concat(
        [
            human_caf,
            no_lapse_caf,
            fixed_caf.assign(source="fixed_hazard"),
            best_caf.assign(source="rhythmic_lapse"),
        ],
        ignore_index=True,
    )
    return fast_summary, pd.DataFrame(rt_rows), caf


def make_hazard_curves(confirm_agg: pd.DataFrame, best_params: Dict[str, float | int | str | None]) -> pd.DataFrame:
    rows = []
    curve_params = [best_params]
    for _, row in confirm_agg.sort_values(["congruent_fast_error_rate_mean", "caf_rmse_mean"], ascending=[False, True]).head(8).iterrows():
        curve_params.append(row_params(row))
    seen = set()
    times = np.arange(0.0, 0.601, DT_S)
    for params in curve_params:
        key = tuple(params.get(k) for k in param_key_cols())
        if key in seen:
            continue
        seen.add(key)
        for t in times:
            h = hazard_vector(
                np.asarray([t]),
                str(params["model_family"]),
                float(params["h_mean_per_s"]),
                float(params.get("modulation_depth", 0.0) or 0.0),
                float(params.get("frequency_hz", 0.0) or 0.0),
                float(params.get("t_peak_s", 0.0) or 0.0),
                float(params.get("t_min_s", 0.0) or 0.0),
                None if params.get("t_max_s") is None or pd.isna(params.get("t_max_s")) else float(params.get("t_max_s")),
            )[0]
            rows.append({**params, "time_s": float(t), "hazard_per_s": float(h), "p_lapse_step": float(1.0 - np.exp(-h * DT_S))})
    return pd.DataFrame(rows)


def accuracy_by_type_bin(model_df: pd.DataFrame, params: Dict[str, float | int | str | None], seed: int) -> pd.DataFrame:
    rows = []
    for (group, rt_bin, trial_type), part in model_df.groupby(["analysis_group", "rt_bin", "trial_type"], sort=True):
        rows.append(
            {
                **params,
                "seed": seed,
                "analysis_group": group,
                "rt_bin": int(rt_bin),
                "trial_type": trial_type,
                "n_trials": int(len(part)),
                "accuracy": safe_mean(part["correct"].astype(float).to_numpy()),
                "mean_rt": safe_mean(part["rt"]),
            }
        )
    return pd.DataFrame(rows)


def plot_caf(
    caf_all: pd.DataFrame,
    fig_dir: Path,
    name: str,
    condition_scope: str,
    title: str,
) -> None:
    if condition_scope == "overall":
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
        for ax, group in zip(axes, GROUP_ORDER):
            sub = caf_all[caf_all["analysis_group"].eq(group) & caf_all["condition_scope"].eq("overall")]
            for source, label in [("human", "Human"), ("no_lapse", "No lapse"), ("fixed_hazard", "Fixed"), ("rhythmic_lapse", "Rhythmic")]:
                p = sub[sub["source"].eq(source)].sort_values("rt_bin")
                ax.plot(p["rt_bin"], p["accuracy"], marker="o", label=label, color=COLOR.get(source, COLOR.get("phase_locked")))
            ax.set_title(GROUP_LABEL[group])
            ax.set_xlabel("RT bin")
            ax.set_ylim(0.35, 1.03)
        axes[0].set_ylabel("Accuracy")
        axes[1].legend(loc="lower right")
    else:
        fig, axes = plt.subplots(2, 2, figsize=(9, 6.7), sharex=True, sharey=True)
        for r, group in enumerate(GROUP_ORDER):
            for c, cond in enumerate(["congruent", "incongruent"]):
                ax = axes[r, c]
                sub = caf_all[
                    caf_all["analysis_group"].eq(group)
                    & caf_all["condition_scope"].eq("congruency")
                    & caf_all["condition"].eq(cond)
                ]
                for source, label in [("human", "Human"), ("no_lapse", "No lapse"), ("fixed_hazard", "Fixed"), ("rhythmic_lapse", "Rhythmic")]:
                    p = sub[sub["source"].eq(source)].sort_values("rt_bin")
                    ax.plot(p["rt_bin"], p["accuracy"], marker="o", label=label, color=COLOR.get(source, COLOR.get("phase_locked")))
                ax.set_title(f"{GROUP_LABEL[group]} | {cond}")
                if r == 1:
                    ax.set_xlabel("RT bin")
                if c == 0:
                    ax.set_ylabel("Accuracy")
        axes[0, 1].legend(loc="lower right")
    fig.suptitle(title)
    savefig(fig, fig_dir, name)


def make_figures(
    dirs: Dict[str, Path],
    human_df: pd.DataFrame,
    no_lapse_df: pd.DataFrame,
    fixed_df: pd.DataFrame,
    best_df: pd.DataFrame,
    caf_all: pd.DataFrame,
    comp: pd.DataFrame,
    confirm_agg: pd.DataFrame,
    fast_summary: pd.DataFrame,
    phase_summary_df: pd.DataFrame,
    hazard_curves: pd.DataFrame,
    acc_type_bin: pd.DataFrame,
) -> None:
    fig_dir = dirs["figures"]
    plot_caf(caf_all, fig_dir, "human_vs_model_CAF_overall", "overall", "Overall CAF")
    plot_caf(caf_all, fig_dir, "human_vs_model_CAF_congruent_incongruent", "congruency", "CAF by congruency")
    plot_caf(caf_all, fig_dir, "human_no_lapse_fixed_rhythmic_CAF_overall", "overall", "Overall CAF")
    plot_caf(caf_all, fig_dir, "human_no_lapse_fixed_rhythmic_CAF_by_condition", "congruency", "CAF by congruency")

    fig, ax = plt.subplots(figsize=(7.2, 4))
    bins = np.linspace(0.2, 2.1, 50)
    for df, label, color in [
        (human_df, "Human", COLOR["human"]),
        (no_lapse_df, "No lapse", COLOR["no_lapse"]),
        (fixed_df, "Fixed hazard", COLOR["fixed_hazard"]),
        (best_df, "Best rhythmic", COLOR["phase_locked"] if best_df["model_family"].iloc[0] == "phase_locked" else COLOR["early_window"]),
    ]:
        ax.hist(df["rt"], bins=bins, density=True, histtype="step", linewidth=2, label=label, color=color)
    ax.set_xlabel("RT (s)")
    ax.set_ylabel("Density")
    ax.set_title("RT distribution")
    ax.legend()
    savefig(fig, fig_dir, "RT_distribution_human_no_lapse_fixed_rhythmic")

    fig, ax = plt.subplots(figsize=(6.2, 4))
    s = fast_summary.set_index("source").loc[["human", "no_lapse", "fixed_hazard", "rhythmic_lapse"]]
    ax.bar(["Human", "No lapse", "Fixed", "Rhythmic"], s["congruent_fast_error_rate"], color=[COLOR["human"], COLOR["no_lapse"], COLOR["fixed_hazard"], COLOR["phase_locked"]])
    ax.set_ylabel("Congruent fast error rate")
    ax.set_title("Congruent fast errors")
    savefig(fig, fig_dir, "congruent_fast_error_comparison")

    fig, ax = plt.subplots(figsize=(6.4, 4))
    p = comp.groupby("rt_bin", as_index=False)["lapse_proportion"].mean()
    ax.bar(p["rt_bin"], p["lapse_proportion"], color=COLOR["phase_locked"])
    ax.set_xlabel("RT bin")
    ax.set_ylabel("Lapse proportion")
    ax.set_title("Best rhythmic lapse by RT bin")
    savefig(fig, fig_dir, "lapse_proportion_by_RT_bin")

    fig, ax = plt.subplots(figsize=(6.4, 4))
    comp_mean = comp.groupby("rt_bin", as_index=False)[["normal_proportion", "lapse_proportion"]].mean()
    ax.plot(comp_mean["rt_bin"], comp_mean["lapse_proportion"], marker="o", label="Rhythmic", color=COLOR["phase_locked"])
    fixed_prop = fixed_df.groupby("rt_bin")["trial_type"].apply(lambda s: safe_mean(s.eq("lapse").astype(float).to_numpy())).reset_index(name="lapse_proportion")
    ax.plot(fixed_prop["rt_bin"], fixed_prop["lapse_proportion"], marker="o", label="Fixed", color=COLOR["fixed_hazard"])
    ax.set_xlabel("RT bin")
    ax.set_ylabel("Lapse proportion")
    ax.set_title("Fixed vs rhythmic lapse timing")
    ax.legend()
    savefig(fig, fig_dir, "lapse_proportion_by_RT_bin_fixed_vs_rhythmic")

    fig, ax = plt.subplots(figsize=(6.4, 4))
    for trial_type, label, color in [("normal", "Normal", COLOR["normal"]), ("lapse", "Lapse", COLOR["lapse"])]:
        p = acc_type_bin[acc_type_bin["trial_type"].eq(trial_type)].groupby("rt_bin", as_index=False)["accuracy"].mean()
        if not p.empty:
            ax.plot(p["rt_bin"], p["accuracy"], marker="o", label=label, color=color)
    ax.set_xlabel("RT bin")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.03)
    ax.set_title("Accuracy by RT bin and trial type")
    ax.legend()
    savefig(fig, fig_dir, "accuracy_by_RT_bin_normal_vs_lapse")

    fig, ax = plt.subplots(figsize=(6.8, 4))
    best_family = str(best_df["model_family"].iloc[0])
    curve = hazard_curves[hazard_curves["model_family"].eq(best_family)].copy()
    if not curve.empty:
        curve = curve.sort_values("time_s").drop_duplicates("time_s")
        ax.plot(curve["time_s"], curve["hazard_per_s"], color=COLOR.get(best_family, COLOR["phase_locked"]), linewidth=2)
    ax.set_xlabel("Decision time (s)")
    ax.set_ylabel("Hazard per second")
    ax.set_title("Best rhythmic hazard curve")
    savefig(fig, fig_dir, "rhythmic_hazard_curve_best_model")

    fig, ax = plt.subplots(figsize=(6.6, 4))
    for family, label in [("fixed_hazard", "Fixed"), ("phase_locked", "Phase-locked"), ("phase_random", "Phase-random"), ("early_window", "Early-window")]:
        sub = confirm_agg[confirm_agg["model_family"].eq(family)]
        if not sub.empty:
            ax.scatter(sub["lapse_trial_proportion_overall_mean"], sub["caf_rmse_mean"], alpha=0.8, label=label, color=COLOR.get(family))
    ax.set_xlabel("Overall lapse proportion")
    ax.set_ylabel("CAF RMSE")
    ax.set_title("CAF RMSE vs lapse proportion")
    ax.legend()
    savefig(fig, fig_dir, "CAF_RMSE_vs_lapse_proportion")

    fig, ax = plt.subplots(figsize=(6.6, 4))
    for family, label in [("fixed_hazard", "Fixed"), ("phase_locked", "Phase-locked"), ("phase_random", "Phase-random"), ("early_window", "Early-window")]:
        sub = confirm_agg[confirm_agg["model_family"].eq(family)]
        if not sub.empty:
            ax.scatter(sub["lapse_trial_proportion_overall_mean"], sub["congruent_fast_error_rate_mean"], alpha=0.8, label=label, color=COLOR.get(family))
    ax.set_xlabel("Overall lapse proportion")
    ax.set_ylabel("Congruent fast error rate")
    ax.set_title("Congruent fast errors vs lapse proportion")
    ax.legend()
    savefig(fig, fig_dir, "congruent_fast_error_vs_lapse_proportion")

    if not phase_summary_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        axes[0].scatter(phase_summary_df["congruent_fast_error_random"], phase_summary_df["congruent_fast_error_locked"], color=COLOR["phase_locked"], alpha=0.8)
        lo = min(phase_summary_df["congruent_fast_error_random"].min(), phase_summary_df["congruent_fast_error_locked"].min())
        hi = max(phase_summary_df["congruent_fast_error_random"].max(), phase_summary_df["congruent_fast_error_locked"].max())
        axes[0].plot([lo, hi], [lo, hi], color="#777777", linewidth=1)
        axes[0].set_xlabel("Phase-random")
        axes[0].set_ylabel("Phase-locked")
        axes[0].set_title("Fast error rate")
        axes[1].scatter(phase_summary_df["caf_rmse_random"], phase_summary_df["caf_rmse_locked"], color=COLOR["phase_random"], alpha=0.8)
        lo = min(phase_summary_df["caf_rmse_random"].min(), phase_summary_df["caf_rmse_locked"].min())
        hi = max(phase_summary_df["caf_rmse_random"].max(), phase_summary_df["caf_rmse_locked"].max())
        axes[1].plot([lo, hi], [lo, hi], color="#777777", linewidth=1)
        axes[1].set_xlabel("Phase-random")
        axes[1].set_ylabel("Phase-locked")
        axes[1].set_title("CAF RMSE")
        fig.suptitle("Phase-locked vs phase-random")
        savefig(fig, fig_dir, "phase_locked_vs_phase_random_comparison")

    heat = confirm_agg[confirm_agg["model_family"].isin(["phase_locked", "early_window"])].copy()
    if not heat.empty:
        base_fast = float(fast_summary[fast_summary["source"].eq("no_lapse")]["congruent_fast_error_rate"].iloc[0])
        heat["fast_error_improvement"] = heat["congruent_fast_error_rate_mean"] - base_fast
        pivot = heat.pivot_table(index="frequency_hz", columns="t_peak_s", values="fast_error_improvement", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        im = ax.imshow(pivot.to_numpy(), aspect="auto", origin="lower", cmap="viridis")
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels([f"{x:.2f}" for x in pivot.columns])
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels([f"{x:g}" for x in pivot.index])
        ax.set_xlabel("t_peak (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title("Frequency x t_peak fast-error improvement")
        fig.colorbar(im, ax=ax, label="Improvement")
        savefig(fig, fig_dir, "frequency_grid_heatmap")

    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    base_fast = float(fast_summary[fast_summary["source"].eq("no_lapse")]["congruent_fast_error_rate"].iloc[0])
    no_acc = safe_mean(no_lapse_df["correct"].astype(float).to_numpy())
    fixed_caf_ref = confirm_agg[confirm_agg["model_family"].eq("fixed_hazard")]["caf_rmse_mean"].min()
    plot_df = confirm_agg.copy()
    plot_df["fast_error_gain"] = plot_df["congruent_fast_error_rate_mean"] - base_fast
    plot_df["caf_cost"] = plot_df["caf_rmse_mean"] - fixed_caf_ref
    plot_df["accuracy_cost"] = no_acc - plot_df["overall_accuracy_mean"]
    for family, label in [("fixed_hazard", "Fixed"), ("phase_locked", "Phase-locked"), ("phase_random", "Phase-random"), ("early_window", "Early-window")]:
        sub = plot_df[plot_df["model_family"].eq(family)]
        if not sub.empty:
            sizes = 40 + 800 * np.maximum(0, sub["accuracy_cost"].to_numpy(float))
            ax.scatter(sub["fast_error_gain"], sub["caf_cost"], s=sizes, alpha=0.75, label=label, color=COLOR.get(family))
    ax.axhline(0, color="#777777", linewidth=1)
    ax.axvline(0, color="#777777", linewidth=1)
    ax.set_xlabel("Congruent fast error gain")
    ax.set_ylabel("CAF cost vs fixed")
    ax.set_title("Pareto plot")
    ax.legend()
    savefig(fig, fig_dir, "Pareto_plot_congruent_fast_error_improvement_vs_CAF_cost_vs_overall_accuracy_cost")

    if best_df["model_family"].iloc[0] == "early_window":
        fig, ax = plt.subplots(figsize=(6.4, 4))
        lapses = best_df[best_df["trial_type"].eq("lapse")]
        ax.hist(lapses["lapse_time_s"], bins=np.arange(0, 0.61, DT_S), color=COLOR["early_window"], alpha=0.85)
        ax.set_xlabel("Lapse decision time (s)")
        ax.set_ylabel("Count")
        ax.set_title("Early-window lapse timing")
        savefig(fig, fig_dir, "early_window_lapse_timing_distribution")

    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    for family, label in [
        ("fixed_hazard", "Fixed"),
        ("phase_locked", "Phase-locked"),
        ("phase_random", "Phase-random"),
        ("early_window", "Early-window"),
    ]:
        sub = confirm_agg[confirm_agg["model_family"].eq(family)]
        if sub.empty:
            continue
        ax.scatter(sub["fast_bin_lapse_proportion_mean"] - sub["slow_bin_lapse_proportion_mean"], sub["congruent_fast_error_rate_mean"], label=label, alpha=0.85, color=COLOR.get(family))
    ax.set_xlabel("Fast-bin minus slow-bin lapse proportion")
    ax.set_ylabel("Congruent fast error rate")
    ax.set_title("Fast selectivity vs congruent fast errors")
    ax.legend()
    savefig(fig, fig_dir, "fast_selectivity_vs_congruent_fast_errors")


def row_params(row: pd.Series) -> Dict[str, float | int | str | None]:
    return {k: (None if pd.isna(row[k]) else row[k]) for k in param_key_cols()}


def main() -> None:
    setup_plot()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = OUT_PARENT / f"ww_response_level_rhythmic_lapse_{timestamp}"
    dirs = ensure_dirs(out_root)
    trials, gaps = load_inputs()

    human_df = make_source_df(trials, "human", "true_rt", "human_choice", "human_correct")
    no_lapse_df = make_source_df(trials, "no_lapse", "pred_rt", "normal_choice", "model_correct")
    human_caf = model_caf(human_df, "human")
    no_lapse_caf = model_caf(no_lapse_df, "no_lapse")
    no_lapse_params = {
        "model_family": "no_lapse",
        "target_lapse_proportion": 0.0,
        "h_mean_per_s": 0.0,
        "modulation_depth": 0.0,
        "frequency_hz": 0.0,
        "t_peak_s": 0.0,
        "t_min_s": 0.0,
        "t_max_s": np.nan,
    }
    no_lapse_metrics = metric_row(no_lapse_df, human_df, no_lapse_caf, human_caf, no_lapse_params, 0, "baseline")

    param_grid = build_params(trials)
    (dirs["root"] / "run_config.json").write_text(
        json.dumps(
            {
                "analysis": "WW response-level rhythmic Bernoulli premature-lapse",
                "created_at": timestamp,
                "dt_s": DT_S,
                "time_unit": "seconds",
                "pilot_seeds": PILOT_SEEDS,
                "confirm_seeds": CONFIRM_SEEDS,
                "target_lapse_proportions": TARGET_LAPSE_PROPORTIONS,
                "t_min_grid_s": T_MIN_GRID_S,
                "t_peak_grid_s": T_PEAK_GRID_S,
                "frequency_grid_hz": FREQ_GRID_HZ,
                "modulation_depth_grid": MOD_DEPTH_GRID,
                "early_t_max_grid_s": EARLY_T_MAX_GRID_S,
                "n_parameter_sets_before_stage2_screen": len(param_grid),
                "input_best_model_dir": str(BEST_DIR.relative_to(PROJECT_ROOT)),
                "fixed_hazard_reference_dir": str(FIXED_DIR.relative_to(PROJECT_ROOT)),
                "constraints": [
                    "WW accumulation dynamics are reused from saved threshold-crossing outputs.",
                    "No input-level evidence mask.",
                    "No softmax choice noise.",
                    "No evidence-dependent readout noise.",
                    "Lapse choice is uniform random across four response channels.",
                    "Hazard is global, not conditioned on congruency or correctness.",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    pilot_rows = []
    for params in param_grid:
        for seed in PILOT_SEEDS:
            df = simulate_lapse(trials, params, seed)
            caf = model_caf(df, str(params["model_family"]))
            pilot_rows.append(metric_row(df, human_df, caf, human_caf, params, seed, "pilot"))
    pilot_grid = pd.DataFrame(pilot_rows)
    pilot_agg = aggregate_metrics(pilot_grid)

    fixed_candidates = pilot_agg[pilot_agg["model_family"].eq("fixed_hazard")].copy()
    fixed_candidates["fixed_score"] = (
        (fixed_candidates["caf_rmse_mean"] - no_lapse_metrics["caf_rmse"]).abs()
        - 2.0 * (fixed_candidates["congruent_fast_error_rate_mean"] - no_lapse_metrics["congruent_fast_error_rate"])
        + 0.2 * fixed_candidates["target_lapse_proportion"]
    )
    fixed_ref = fixed_candidates.sort_values(["fixed_score", "target_lapse_proportion"]).iloc[0]

    baseline = {
        "overall_accuracy": float(no_lapse_metrics["overall_accuracy"]),
        "caf_rmse": float(no_lapse_metrics["caf_rmse"]),
        "fixed_caf_rmse": float(fixed_ref["caf_rmse_mean"]),
        "congruent_fast_error_rate": float(no_lapse_metrics["congruent_fast_error_rate"]),
        "human_congruent_fast_error_rate": float(fast_congruent_error_summary(human_df, "human")["congruent_fast_error_rate"]),
        "rt_distribution_mismatch": float(no_lapse_metrics["rt_distribution_mismatch"]),
    }
    confirm_params = select_confirm_params(pilot_agg, baseline, n_each=3)
    confirm_rows = []
    confirm_frames: Dict[Tuple, pd.DataFrame] = {}
    confirm_cafs: Dict[Tuple, pd.DataFrame] = {}
    for _, row in confirm_params.iterrows():
        params = row_params(row)
        key_base = tuple(params[k] for k in param_key_cols())
        for seed in CONFIRM_SEEDS:
            df = simulate_lapse(trials, params, seed)
            caf = model_caf(df, str(params["model_family"]))
            confirm_rows.append(metric_row(df, human_df, caf, human_caf, params, seed, "confirm"))
            confirm_frames[key_base + (seed,)] = df
            confirm_cafs[key_base + (seed,)] = caf
    confirm_grid = pd.DataFrame(confirm_rows)
    confirm_agg = aggregate_metrics(confirm_grid)
    best = select_best(confirm_agg, baseline)
    best_params = row_params(best)
    best_key = tuple(best_params[k] for k in param_key_cols())
    best_seed = int(
        confirm_grid[
            (confirm_grid["model_family"].eq(best_params["model_family"]))
            & np.isclose(confirm_grid["h_mean_per_s"], float(best_params["h_mean_per_s"]))
            & np.isclose(confirm_grid["target_lapse_proportion"], float(best_params["target_lapse_proportion"]))
            & np.isclose(confirm_grid["modulation_depth"], float(best_params["modulation_depth"]))
            & np.isclose(confirm_grid["frequency_hz"], float(best_params["frequency_hz"]))
            & np.isclose(confirm_grid["t_peak_s"], float(best_params["t_peak_s"]))
            & np.isclose(confirm_grid["t_min_s"], float(best_params["t_min_s"]))
        ]
        .sort_values(["caf_rmse", "rt_distribution_mismatch"])
        .iloc[0]["seed"]
    )
    best_df = confirm_frames[best_key + (best_seed,)]
    best_caf = confirm_cafs[best_key + (best_seed,)]

    fixed_params = row_params(fixed_ref)
    fixed_key = tuple(fixed_params[k] for k in param_key_cols())
    if fixed_key not in {tuple(row_params(r)[k] for k in param_key_cols()) for _, r in confirm_params.iterrows()}:
        fixed_df = simulate_lapse(trials, fixed_params, CONFIRM_SEEDS[0])
        fixed_caf = model_caf(fixed_df, "fixed_hazard")
    else:
        fixed_seed = int(
            confirm_grid[confirm_grid["model_family"].eq("fixed_hazard")]
            .sort_values(["caf_rmse", "rt_distribution_mismatch"])
            .iloc[0]["seed"]
        )
        fixed_match = confirm_grid[
            confirm_grid["model_family"].eq("fixed_hazard")
            & confirm_grid["seed"].eq(fixed_seed)
        ].sort_values("caf_rmse").iloc[0]
        fixed_params = row_params(fixed_match)
        fixed_key = tuple(fixed_params[k] for k in param_key_cols())
        fixed_df = confirm_frames[fixed_key + (fixed_seed,)]
        fixed_caf = confirm_cafs[fixed_key + (fixed_seed,)]

    phase_summary = []
    pair_cols = ["target_lapse_proportion", "h_mean_per_s", "modulation_depth", "frequency_hz", "t_peak_s", "t_min_s"]
    locked = confirm_agg[confirm_agg["model_family"].eq("phase_locked")]
    random = confirm_agg[confirm_agg["model_family"].eq("phase_random")]
    pairs = locked.merge(random, on=pair_cols, suffixes=("_locked", "_random"))
    for _, r in pairs.iterrows():
        phase_summary.append(
            {
                **{c: r[c] for c in pair_cols},
                "caf_rmse_locked": r["caf_rmse_mean_locked"],
                "caf_rmse_random": r["caf_rmse_mean_random"],
                "caf_rmse_locked_minus_random": r["caf_rmse_mean_locked"] - r["caf_rmse_mean_random"],
                "congruent_fast_error_locked": r["congruent_fast_error_rate_mean_locked"],
                "congruent_fast_error_random": r["congruent_fast_error_rate_mean_random"],
                "fast_error_locked_minus_random": r["congruent_fast_error_rate_mean_locked"] - r["congruent_fast_error_rate_mean_random"],
                "fast_selectivity_locked": r["fast_bin_lapse_proportion_mean_locked"] - r["slow_bin_lapse_proportion_mean_locked"],
                "fast_selectivity_random": r["fast_bin_lapse_proportion_mean_random"] - r["slow_bin_lapse_proportion_mean_random"],
            }
        )
    phase_summary_df = pd.DataFrame(phase_summary)

    best_comp = lapse_composition(best_df, best_params, best_seed)
    acc_type_bin = accuracy_by_type_bin(best_df, best_params, best_seed)
    gap_summary = readout_gap_by_rt_bin(no_lapse_df.assign(trial_type="normal"), best_df, gaps)
    fast_summary, rt_summary, caf_all = make_summary_tables(
        human_df, no_lapse_df, fixed_df, best_df, human_caf, no_lapse_caf, fixed_caf, best_caf
    )
    best_metric_df = pd.DataFrame([metric_row(best_df, human_df, best_caf, human_caf, best_params, best_seed, "best_detail")])
    hazard_curves = make_hazard_curves(confirm_agg, best_params)

    table_dir = dirs["tables"]
    pilot_grid.to_csv(table_dir / "grid_metrics_pilot.csv", index=False)
    pilot_agg.to_csv(table_dir / "grid_metrics_pilot_aggregated.csv", index=False)
    confirm_grid.to_csv(table_dir / "grid_metrics.csv", index=False)
    confirm_agg.to_csv(table_dir / "grid_metrics_aggregated.csv", index=False)
    best_metric_df.to_csv(table_dir / "best_model_metrics.csv", index=False)
    phase_summary_df.to_csv(table_dir / "phase_locked_vs_random_summary.csv", index=False)
    caf_all.to_csv(table_dir / "caf_by_condition.csv", index=False)
    best_comp.to_csv(table_dir / "lapse_composition_by_rt_bin.csv", index=False)
    fast_summary.to_csv(table_dir / "congruent_fast_error_summary.csv", index=False)
    rt_summary.to_csv(table_dir / "rt_distribution_summary.csv", index=False)
    gap_summary.to_csv(table_dir / "readout_gap_by_rt_bin.csv", index=False)
    acc_type_bin.to_csv(table_dir / "accuracy_by_RT_bin_normal_vs_lapse.csv", index=False)
    hazard_curves.to_csv(table_dir / "rhythmic_hazard_curves.csv", index=False)
    hazard_curves.to_csv(dirs["root"] / "rhythmic_hazard_curves.csv", index=False)
    best_df.to_csv(table_dir / "best_rhythmic_lapse_trial_level.csv", index=False)
    confirm_params.to_csv(table_dir / "stage2_confirm_parameter_sets.csv", index=False)

    make_figures(
        dirs,
        human_df,
        no_lapse_df,
        fixed_df,
        best_df,
        caf_all,
        best_comp,
        confirm_agg,
        fast_summary,
        phase_summary_df,
        hazard_curves,
        acc_type_bin,
    )

    best_json = {
        **best_params,
        "best_seed_for_detailed_outputs": best_seed,
        "pilot_seeds": PILOT_SEEDS,
        "confirm_seeds": CONFIRM_SEEDS,
        "actual_lapse_proportion_mean_across_confirm_seeds": float(best["lapse_trial_proportion_overall_mean"]),
        "actual_lapse_proportion_sd_across_confirm_seeds": float(best["lapse_trial_proportion_overall_sd"]),
        "dt_s": DT_S,
        "time_unit": "seconds",
        "random_response": "uniform over four response channels",
        "input_files": {
            "trial_level": str((BEST_DIR / "best_model_trial_level_predictions.csv").relative_to(PROJECT_ROOT)),
            "mechanism_trial_level": str((BEST_DIR / "best_model_mechanism_trial_level.csv").relative_to(PROJECT_ROOT)),
            "readout_gap": str((CONGRUENT_DIAG_DIR / "readout_gap_trial_level.csv").relative_to(PROJECT_ROOT)),
            "fixed_hazard_reference": str(FIXED_DIR.relative_to(PROJECT_ROOT)),
        },
    }
    (dirs["root"] / "best_params.json").write_text(json.dumps(best_json, indent=2), encoding="utf-8")

    human_fast = float(fast_summary[fast_summary["source"].eq("human")]["congruent_fast_error_rate"].iloc[0])
    no_fast = float(fast_summary[fast_summary["source"].eq("no_lapse")]["congruent_fast_error_rate"].iloc[0])
    fixed_fast = float(fast_summary[fast_summary["source"].eq("fixed_hazard")]["congruent_fast_error_rate"].iloc[0])
    rhythm_fast = float(fast_summary[fast_summary["source"].eq("rhythmic_lapse")]["congruent_fast_error_rate"].iloc[0])
    fixed_caf_rmse = caf_rmse(fixed_caf, human_caf, "overall")
    best_caf_rmse = caf_rmse(best_caf, human_caf, "overall")
    no_caf_rmse = float(no_lapse_metrics["caf_rmse"])
    fixed_lapse_fast, fixed_lapse_slow = lapse_props_by_bin(fixed_df)
    rhythm_lapse_fast, rhythm_lapse_slow = lapse_props_by_bin(best_df)
    phase_note = "not available"
    if not phase_summary_df.empty:
        phase_note = (
            f"mean locked-minus-random CAF RMSE = {phase_summary_df['caf_rmse_locked_minus_random'].mean():.4f}; "
            f"mean locked-minus-random fast-error rate = {phase_summary_df['fast_error_locked_minus_random'].mean():.4f}"
        )

    write_text(
        dirs["root"] / "README.md",
        [
            "# WW response-level rhythmic Bernoulli lapse analysis",
            "",
            "This independent diagnostic keeps the saved WW threshold-crossing output fixed and adds only a response-level lapse process.",
            "",
            "## Run",
            "`python code/scripts/run_ww_response_level_rhythmic_lapse.py`",
            "",
            "## Main Outputs",
            "- `tables/grid_metrics.csv`: confirmed seed-level metrics.",
            "- `tables/grid_metrics_aggregated.csv`: confirmed parameter-level mean, SD, and CI.",
            "- `tables/best_model_metrics.csv`: selected rhythmic model metrics.",
            "- `tables/phase_locked_vs_random_summary.csv`: phase-locked versus phase-random comparison.",
            "- `tables/caf_by_condition.csv`: human, no-lapse, fixed-hazard, and best rhythmic CAF.",
            "- `tables/lapse_composition_by_rt_bin.csv`: normal/lapse composition for the selected model.",
            "- `tables/congruent_fast_error_summary.csv`: congruent fast error comparison.",
            "- `tables/rt_distribution_summary.csv`: RT summary.",
            "- `best_params.json`: selected parameters, seeds, units, and input files.",
            "",
            "Figures are stored in `figures/` as white-background PNG and PDF files.",
        ],
    )
    write_text(
        dirs["root"] / "rhythmic_lapse_method_summary.md",
        [
            "# Rhythmic response-level lapse method",
            "",
            "The WW accumulation path is not changed. Each trial has the saved WW crossing time `T_WW` and a sampled response-level lapse time `T_lapse`.",
            "",
            "`RT = min(T_WW, T_lapse) + nondecision time`",
            "",
            "If WW wins, the original WW winner is used. If lapse wins, the choice is sampled uniformly from the four response channels.",
            "",
            "Phase-locked rhythmic hazard:",
            "",
            "`h(t) = h_mean * [1 + m * cos(2*pi*f*(t - t_peak))]`",
            "",
            "Phase-random control:",
            "",
            "`h_i(t) = h_mean * [1 + m * cos(2*pi*f*t + phi_i)]`, with `phi_i ~ Uniform(0, 2*pi)`.",
            "",
            "Early-window rhythmic hazard:",
            "",
            "`h(t)` follows the phase-locked equation only when `t_min <= t <= t_max`; otherwise it is zero.",
            "",
            f"All step probabilities use `p_lapse_step(t) = 1 - exp(-h(t) * dt)`, with `dt = {DT_S:.3f} s`. Negative numerical values are clipped to zero.",
        ],
    )
    write_text(
        dirs["root"] / "baseline_and_fixed_hazard_recap.md",
        [
            "# Baseline and fixed-hazard recap",
            "",
            f"No-lapse CAF RMSE: {no_caf_rmse:.4f}.",
            f"Matched fixed-hazard CAF RMSE: {fixed_caf_rmse:.4f}.",
            f"Best rhythmic CAF RMSE: {best_caf_rmse:.4f}.",
            "",
            f"Congruent fast error rate: human {human_fast:.3f}, no-lapse {no_fast:.3f}, fixed {fixed_fast:.3f}, rhythmic {rhythm_fast:.3f}.",
            "",
            f"Fixed-hazard lapse concentration: fast bin {fixed_lapse_fast:.3%}, slow bin {fixed_lapse_slow:.3%}.",
            f"Selected rhythmic lapse concentration: fast bin {rhythm_lapse_fast:.3%}, slow bin {rhythm_lapse_slow:.3%}.",
            "",
            "The previous fixed-hazard analysis failed mainly because lapse events were not concentrated in the fast RT bin. This run asks whether global stimulus-locked timing structure can create a more selective fast-bin mechanism without changing WW accumulation.",
        ],
    )
    write_text(
        dirs["root"] / "model_comparison_summary.md",
        [
            "# Model comparison summary",
            "",
            f"Selected model family: `{best_params['model_family']}`.",
            f"Selected parameters: target lapse {best_params['target_lapse_proportion']}, h_mean {float(best_params['h_mean_per_s']):.6f}/s, m {best_params['modulation_depth']}, f {best_params['frequency_hz']} Hz, t_peak {best_params['t_peak_s']} s, t_min {best_params['t_min_s']} s, t_max {best_params['t_max_s']}.",
            "",
            f"- CAF RMSE: no-lapse {no_caf_rmse:.4f}, fixed {fixed_caf_rmse:.4f}, selected rhythmic {best_caf_rmse:.4f}.",
            f"- Congruent fast error rate: human {human_fast:.3f}, no-lapse {no_fast:.3f}, fixed {fixed_fast:.3f}, rhythmic {rhythm_fast:.3f}.",
            f"- Fast-bin lapse proportion: fixed {fixed_lapse_fast:.3%}, rhythmic {rhythm_lapse_fast:.3%}.",
            f"- Slow-bin lapse proportion: fixed {fixed_lapse_slow:.3%}, rhythmic {rhythm_lapse_slow:.3%}.",
            f"- Phase-locked vs phase-random: {phase_note}.",
            "",
            "Interpretation should depend on the phase-control table. If phase-locked is not better than phase-random, the gain is better described as early/global lapse timing rather than a stimulus-locked rhythm.",
        ],
    )
    print(out_root)


if __name__ == "__main__":
    main()
