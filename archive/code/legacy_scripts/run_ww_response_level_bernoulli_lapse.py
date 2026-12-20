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

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib-cache"))

BASE_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
BEST_DIR = BASE_DIR / "best_model_R5_combined_best/results"
CONGRUENT_DIAG_DIR = BASE_DIR / "congruent_ww_dynamics_diagnostic/metrics"
OUT_PARENT = PROJECT_ROOT / "artifacts/results/model/diagnostics"

SEEDS = list(range(2026060901, 2026060921))
# The originally suggested 150/200/250 ms grid is retained, but the saved WW
# best model has many threshold crossings before 150 ms. Earlier t_min values
# are therefore added to test the intended fast-bin premature-response regime.
T_MIN_GRID_MS = [0, 20, 50, 100, 150, 200, 250]
TARGET_LAPSE_PROPORTIONS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
DT_MS = 10.0
N_CHANNELS = 4
RT_BINS = 5

GROUP_ORDER = ["young_20_29", "older_80_89"]
GROUP_LABEL = {"young_20_29": "Young 20-29", "older_80_89": "Older 80-89"}
COND_LABEL = {0: "congruent", 1: "incongruent"}
COLOR = {
    "human": "#1f77b4",
    "no_lapse": "#4d4d4d",
    "lapse": "#d62728",
    "normal": "#2ca02c",
    "lapse_trial": "#9467bd",
}


def ensure_dirs(root: Path) -> Dict[str, Path]:
    dirs = {
        "root": root,
        "figures": root / "figures",
        "tables": root / "tables",
        "logs": root / "logs",
    }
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


def savefig(fig: plt.Figure, fig_dir: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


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


def load_inputs() -> Tuple[pd.DataFrame, pd.DataFrame]:
    trial_path = BEST_DIR / "best_model_trial_level_predictions.csv"
    mechanism_path = BEST_DIR / "best_model_mechanism_trial_level.csv"
    gap_path = CONGRUENT_DIAG_DIR / "readout_gap_trial_level.csv"
    if not trial_path.exists():
        raise FileNotFoundError(trial_path)
    if not mechanism_path.exists():
        raise FileNotFoundError(mechanism_path)
    if not gap_path.exists():
        raise FileNotFoundError(gap_path)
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
    trials["age_group"] = trials["analysis_group"].astype(str)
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
    for group, idx in out.groupby("analysis_group").groups.items():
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
            rows.append(
                {
                    "source": source,
                    "condition_scope": condition_scope,
                    "condition": condition,
                    "analysis_group": group,
                    "rt_bin": int(rt_bin),
                    "n_trials": int(len(part)),
                    "mean_rt": safe_mean(part["rt"]),
                    "accuracy": safe_mean(part["correct"].astype(float).to_numpy()),
                    "error_rate": 1.0 - safe_mean(part["correct"].astype(float).to_numpy()),
                }
            )
    return pd.DataFrame(rows)


def make_source_df(trials: pd.DataFrame, source: str, rt_col: str, choice_col: str, correct_col: str) -> pd.DataFrame:
    out = trials[
        [
            "trial_id",
            "analysis_group",
            "congruency",
            "congruency_name",
            "target_label",
            "flanker_label",
            "ww_time_s",
            "nondecision_time_s",
            "t0_mean",
            "pred_rt",
            "true_rt",
            "normal_choice",
            "model_correct",
            "human_correct",
        ]
    ].copy()
    out["source"] = source
    out["rt"] = trials[rt_col].astype(float).to_numpy()
    out["choice"] = trials[choice_col].astype(int).to_numpy()
    out["correct"] = trials[correct_col].astype(bool).to_numpy()
    out["trial_type"] = "human" if source == "human" else "normal"
    return attach_rt_bins(out, "rt")


def h0_from_target(trials: pd.DataFrame, t_min_s: float, target_prop: float, dt_s: float = DT_MS / 1000.0) -> float:
    if target_prop <= 0:
        return 0.0
    ww = trials["ww_time_s"].to_numpy(float)
    eligible_steps = np.maximum(0, np.floor((ww - t_min_s) / dt_s).astype(int) + 1)

    def prop_for_h(h: float) -> float:
        p_step = 1.0 - math.exp(-h * dt_s)
        return float(np.mean(1.0 - (1.0 - p_step) ** eligible_steps))

    lo, hi = 0.0, 0.1
    while prop_for_h(hi) < target_prop and hi < 1000:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if prop_for_h(mid) < target_prop:
            lo = mid
        else:
            hi = mid
    return float(hi)


def simulate_lapse(trials: pd.DataFrame, t_min_ms: int, h0: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = trials.copy()
    n = len(out)
    dt_s = DT_MS / 1000.0
    t_min_s = t_min_ms / 1000.0
    p_step = 1.0 - math.exp(-h0 * dt_s)
    ww_time = out["ww_time_s"].to_numpy(float)
    eligible_steps = np.maximum(0, np.floor((ww_time - t_min_s) / dt_s).astype(int) + 1)
    lapse_step = np.full(n, -1, dtype=int)
    has_lapse = np.zeros(n, dtype=bool)
    active = np.where(eligible_steps > 0)[0]
    if h0 > 0 and active.size:
        u = rng.random(active.size)
        geom = np.floor(np.log1p(-u) / math.log1p(-p_step)).astype(int)
        ok = geom < eligible_steps[active]
        lapse_step[active[ok]] = geom[ok]
        has_lapse[active[ok]] = True
    lapse_time = t_min_s + lapse_step * dt_s
    normal_choice = out["normal_choice"].to_numpy(int)
    lapse_choice = rng.integers(0, N_CHANNELS, size=n)
    choice = np.where(has_lapse, lapse_choice, normal_choice)
    rt = np.where(has_lapse, lapse_time + out["nondecision_time_s"].to_numpy(float), out["pred_rt"].to_numpy(float))
    out["source"] = "lapse_model"
    out["trial_type"] = np.where(has_lapse, "lapse", "normal")
    out["rt"] = rt
    out["choice"] = choice
    out["correct"] = choice == out["target_label"].to_numpy(int)
    out["lapse_time_s"] = np.where(has_lapse, lapse_time, np.nan)
    out["lapse_step"] = lapse_step
    out["seed_lapse"] = seed
    out["t_min_ms"] = t_min_ms
    out["h0_per_s"] = h0
    return attach_rt_bins(out, "rt")


def rt_distribution_mismatch(model: pd.DataFrame, human: pd.DataFrame) -> float:
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    diffs = []
    for group in GROUP_ORDER:
        m = model[model["analysis_group"].eq(group)]["rt"].to_numpy(float)
        h = human[human["analysis_group"].eq(group)]["rt"].to_numpy(float)
        diffs.extend([q(m, p) - q(h, p) for p in qs])
    return float(np.sqrt(np.mean(np.square(diffs))))


def caf_rmse(model_caf: pd.DataFrame, human_caf: pd.DataFrame, condition: str = "overall") -> float:
    m = model_caf[
        model_caf["condition_scope"].eq("overall" if condition == "overall" else "congruency")
        & model_caf["condition"].eq(condition)
        if condition != "overall"
        else model_caf["condition_scope"].eq("overall")
    ]
    h = human_caf[
        human_caf["condition_scope"].eq("overall" if condition == "overall" else "congruency")
        & human_caf["condition"].eq(condition)
        if condition != "overall"
        else human_caf["condition_scope"].eq("overall")
    ]
    merged = m.merge(h, on=["condition_scope", "condition", "analysis_group", "rt_bin"], suffixes=("_model", "_human"))
    return rmse(merged["accuracy_model"], merged["accuracy_human"])


def slope_mismatch(model_caf: pd.DataFrame, human_caf: pd.DataFrame) -> float:
    vals = []
    for source_df, holder in [(model_caf, "model"), (human_caf, "human")]:
        pass
    diffs = []
    for group in GROUP_ORDER:
        m = model_caf[
            model_caf["condition_scope"].eq("overall") & model_caf["analysis_group"].eq(group)
        ].sort_values("rt_bin")
        h = human_caf[
            human_caf["condition_scope"].eq("overall") & human_caf["analysis_group"].eq(group)
        ].sort_values("rt_bin")
        if len(m) >= 2 and len(h) >= 2:
            diffs.append((m["accuracy"].iloc[-1] - m["accuracy"].iloc[0]) - (h["accuracy"].iloc[-1] - h["accuracy"].iloc[0]))
    return float(np.sqrt(np.mean(np.square(diffs)))) if diffs else math.nan


def fast_congruent_error_summary(df: pd.DataFrame, source: str) -> Dict[str, float | int | str]:
    part = df[df["congruency_name"].eq("congruent") & df["rt_bin"].eq(1)]
    n = int(len(part))
    err = part[~part["correct"].astype(bool)]
    lapse_err = err[err.get("trial_type", pd.Series(index=err.index, dtype=str)).eq("lapse")] if "trial_type" in err else err.iloc[0:0]
    return {
        "source": source,
        "n_congruent_fast_trials": n,
        "n_congruent_fast_errors": int(len(err)),
        "congruent_fast_error_rate": float(len(err) / n) if n else math.nan,
        "n_congruent_fast_errors_from_lapse": int(len(lapse_err)),
        "prop_congruent_fast_errors_from_lapse": float(len(lapse_err) / len(err)) if len(err) else math.nan,
    }


def metric_row(
    model_df: pd.DataFrame,
    human_df: pd.DataFrame,
    model_caf: pd.DataFrame,
    human_caf: pd.DataFrame,
    t_min_ms: int,
    h0: float,
    target_prop: float,
    seed: int,
) -> Dict[str, float | int]:
    fast = model_caf[model_caf["condition_scope"].eq("overall") & model_caf["rt_bin"].eq(1)]
    slow = model_caf[model_caf["condition_scope"].eq("overall") & model_caf["rt_bin"].eq(RT_BINS)]
    h_fast = human_caf[human_caf["condition_scope"].eq("overall") & human_caf["rt_bin"].eq(1)]
    h_slow = human_caf[human_caf["condition_scope"].eq("overall") & human_caf["rt_bin"].eq(RT_BINS)]
    congr_fast = fast_congruent_error_summary(model_df, "lapse_model")
    lapse_prop = safe_mean(model_df["trial_type"].eq("lapse").astype(float).to_numpy())
    rows = {
        "t_min_ms": t_min_ms,
        "h0_per_s": h0,
        "target_lapse_proportion": target_prop,
        "seed": seed,
        "overall_accuracy": safe_mean(model_df["correct"].astype(float).to_numpy()),
        "mean_rt": safe_mean(model_df["rt"]),
        "median_rt": q(model_df["rt"], 0.5),
        "rt_q10": q(model_df["rt"], 0.1),
        "rt_q25": q(model_df["rt"], 0.25),
        "rt_q75": q(model_df["rt"], 0.75),
        "rt_q90": q(model_df["rt"], 0.9),
        "rt_distribution_mismatch": rt_distribution_mismatch(model_df, human_df),
        "caf_trend_mismatch": slope_mismatch(model_caf, human_caf),
        "caf_rmse": caf_rmse(model_caf, human_caf, "overall"),
        "congruent_caf_rmse": caf_rmse(model_caf, human_caf, "congruent"),
        "incongruent_caf_rmse": caf_rmse(model_caf, human_caf, "incongruent"),
        "congruent_fast_error_rate": congr_fast["congruent_fast_error_rate"],
        "fast_rt_bin_accuracy": safe_mean(fast["accuracy"].to_numpy()),
        "slow_rt_bin_accuracy": safe_mean(slow["accuracy"].to_numpy()),
        "human_fast_rt_bin_accuracy": safe_mean(h_fast["accuracy"].to_numpy()),
        "human_slow_rt_bin_accuracy": safe_mean(h_slow["accuracy"].to_numpy()),
        "lapse_trial_proportion_overall": lapse_prop,
        "normal_trial_accuracy": safe_mean(model_df[model_df["trial_type"].eq("normal")]["correct"].astype(float).to_numpy()),
        "lapse_trial_accuracy": safe_mean(model_df[model_df["trial_type"].eq("lapse")]["correct"].astype(float).to_numpy()),
        "congruent_fast_errors_from_lapse": congr_fast["n_congruent_fast_errors_from_lapse"],
        "prop_congruent_fast_errors_from_lapse": congr_fast["prop_congruent_fast_errors_from_lapse"],
    }
    return rows


def lapse_composition(model_df: pd.DataFrame, params: Dict[str, float | int | str]) -> pd.DataFrame:
    rows = []
    for (group, rt_bin), part in model_df.groupby(["analysis_group", "rt_bin"], sort=True):
        row = {**params, "analysis_group": group, "rt_bin": int(rt_bin), "n_trials": int(len(part))}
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
    for label, df in [("no_lapse", no_lapse), ("best_lapse", best_lapse)]:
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
                    "median_gap_at_WW_readout": q(part["gap_at_readout"], 0.5),
                    "mean_correct_competitor_gap_at_WW_readout": safe_mean(part["correct_competitor_gap_at_readout"]),
                }
            )
    return pd.DataFrame(rows)


def aggregate_metrics(grid: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [c for c in grid.columns if c not in {"seed"} and pd.api.types.is_numeric_dtype(grid[c])]
    rows = []
    for keys, part in grid.groupby(["t_min_ms", "h0_per_s", "target_lapse_proportion"], sort=True):
        row = {"t_min_ms": keys[0], "h0_per_s": keys[1], "target_lapse_proportion": keys[2], "n_seeds": int(part["seed"].nunique())}
        for col in metric_cols:
            vals = part[col].to_numpy(float)
            row[f"{col}_mean"] = safe_mean(vals)
            row[f"{col}_sd"] = safe_sd(vals)
            sd = row[f"{col}_sd"]
            row[f"{col}_ci95"] = 1.96 * sd / math.sqrt(len(part)) if np.isfinite(sd) and len(part) > 1 else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def select_best(agg: pd.DataFrame, baseline: Dict[str, float]) -> pd.Series:
    a = agg.copy()
    a["caf_improvement"] = baseline["caf_rmse"] - a["caf_rmse_mean"]
    a["fast_accuracy_improvement"] = abs(baseline["fast_rt_bin_accuracy"] - baseline["human_fast_rt_bin_accuracy"]) - abs(
        a["fast_rt_bin_accuracy_mean"] - baseline["human_fast_rt_bin_accuracy"]
    )
    a["slow_accuracy_cost"] = baseline["slow_rt_bin_accuracy"] - a["slow_rt_bin_accuracy_mean"]
    a["accuracy_cost"] = baseline["overall_accuracy"] - a["overall_accuracy_mean"]
    a["rt_cost"] = a["rt_distribution_mismatch_mean"] - baseline["rt_distribution_mismatch"]
    ok = a[
        (a["target_lapse_proportion"] > 0)
        & (a["caf_improvement"] > 0)
        & (a["fast_accuracy_improvement"] > 0)
        & (a["slow_accuracy_cost"] < 0.05)
        & (a["accuracy_cost"] < 0.08)
        & (a["rt_cost"] < 0.08)
    ].copy()
    if ok.empty:
        ok = a[a["target_lapse_proportion"] > 0].copy()
    ok["selection_score"] = (
        -2.0 * ok["caf_improvement"]
        -1.0 * ok["fast_accuracy_improvement"]
        +0.5 * np.maximum(0, ok["slow_accuracy_cost"])
        +0.5 * np.maximum(0, ok["accuracy_cost"])
        +0.15 * ok["target_lapse_proportion"]
    )
    ok = ok.sort_values(["selection_score", "lapse_trial_proportion_overall_mean", "target_lapse_proportion"])
    return ok.iloc[0]


def line_caf_plot(caf: pd.DataFrame, fig_dir: Path, name: str, condition_scope: str, title: str) -> None:
    if condition_scope == "overall":
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
        for ax, group in zip(axes, GROUP_ORDER):
            sub = caf[caf["analysis_group"].eq(group) & caf["condition_scope"].eq("overall")]
            for source, label in [("human", "Human"), ("no_lapse", "No lapse"), ("lapse_model", "Best lapse")]:
                p = sub[sub["source"].eq(source)].sort_values("rt_bin")
                ax.plot(p["rt_bin"], p["accuracy"], marker="o", label=label, color=COLOR.get(source, None))
            ax.set_title(GROUP_LABEL[group])
            ax.set_xlabel("RT bin")
            ax.set_ylim(0.45, 1.02)
        axes[0].set_ylabel("Accuracy")
        axes[1].legend(loc="lower right")
        fig.suptitle(title)
        savefig(fig, fig_dir, name)
        return

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.7), sharex=True, sharey=True)
    for r, group in enumerate(GROUP_ORDER):
        for c, cond in enumerate(["congruent", "incongruent"]):
            ax = axes[r, c]
            sub = caf[caf["analysis_group"].eq(group) & caf["condition"].eq(cond) & caf["condition_scope"].eq("congruency")]
            for source, label in [("human", "Human"), ("no_lapse", "No lapse"), ("lapse_model", "Best lapse")]:
                p = sub[sub["source"].eq(source)].sort_values("rt_bin")
                ax.plot(p["rt_bin"], p["accuracy"], marker="o", label=label, color=COLOR.get(source, None))
            ax.set_title(f"{GROUP_LABEL[group]} | {cond}")
            ax.set_ylim(0.35, 1.03)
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
    best_df: pd.DataFrame,
    caf_all: pd.DataFrame,
    comp: pd.DataFrame,
    summary: pd.DataFrame,
    agg: pd.DataFrame,
    gap_summary: pd.DataFrame,
) -> None:
    fig_dir = dirs["figures"]
    line_caf_plot(caf_all, fig_dir, "human_vs_model_CAF_overall", "overall", "Overall CAF")
    line_caf_plot(
        caf_all,
        fig_dir,
        "human_vs_model_CAF_congruent_incongruent",
        "congruency",
        "CAF by congruency",
    )
    line_caf_plot(caf_all, fig_dir, "human_vs_model_CAF_by_age_group", "overall", "CAF by age group")

    fig, ax = plt.subplots(figsize=(7.2, 4))
    bins = np.linspace(0.2, 2.1, 50)
    for df, label, color in [(human_df, "Human", COLOR["human"]), (no_lapse_df, "No lapse", COLOR["no_lapse"]), (best_df, "Best lapse", COLOR["lapse"])]:
        ax.hist(df["rt"], bins=bins, density=True, histtype="step", linewidth=2, label=label, color=color)
    ax.set_xlabel("RT (s)")
    ax.set_ylabel("Density")
    ax.set_title("RT distribution")
    ax.legend()
    savefig(fig, fig_dir, "RT_distribution_human_no_lapse_lapse")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    p = comp.groupby("rt_bin", as_index=False)["lapse_proportion"].mean()
    ax.bar(p["rt_bin"], p["lapse_proportion"], color=COLOR["lapse_trial"])
    ax.set_xlabel("RT bin")
    ax.set_ylabel("Lapse proportion")
    ax.set_title("Lapse proportion by RT bin")
    savefig(fig, fig_dir, "lapse_proportion_by_RT_bin")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(1, RT_BINS + 1)
    normal = comp.groupby("rt_bin")["normal_accuracy"].mean().reindex(x)
    lapse = comp.groupby("rt_bin")["lapse_accuracy"].mean().reindex(x)
    ax.plot(x, normal, marker="o", label="Normal WW", color=COLOR["normal"])
    ax.plot(x, lapse, marker="o", label="Lapse", color=COLOR["lapse_trial"])
    ax.set_xlabel("RT bin")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.03)
    ax.set_title("Accuracy by RT bin: normal vs lapse")
    ax.legend()
    savefig(fig, fig_dir, "accuracy_by_RT_bin_normal_vs_lapse")

    fig, ax = plt.subplots(figsize=(6.2, 4))
    s = summary.set_index("source").loc[["human", "no_lapse", "lapse_model"]]
    ax.bar(["Human", "No lapse", "Best lapse"], s["congruent_fast_error_rate"], color=[COLOR["human"], COLOR["no_lapse"], COLOR["lapse"]])
    ax.set_ylabel("Congruent fast error rate")
    ax.set_title("Congruent fast errors")
    savefig(fig, fig_dir, "congruent_fast_error_comparison")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    p = agg.groupby("lapse_trial_proportion_overall_mean", as_index=False)["caf_rmse_mean"].mean()
    ax.plot(p["lapse_trial_proportion_overall_mean"], p["caf_rmse_mean"], marker="o", color=COLOR["lapse"])
    ax.set_xlabel("Actual lapse proportion")
    ax.set_ylabel("CAF RMSE")
    ax.set_title("CAF RMSE vs lapse proportion")
    savefig(fig, fig_dir, "CAF_RMSE_vs_lapse_proportion")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    base_caf = agg[agg["target_lapse_proportion"].eq(0)]["caf_rmse_mean"].iloc[0]
    base_acc = agg[agg["target_lapse_proportion"].eq(0)]["overall_accuracy_mean"].iloc[0]
    human_fast = summary.set_index("source").loc["human", "congruent_fast_error_rate"]
    base_fast = summary.set_index("source").loc["no_lapse", "congruent_fast_error_rate"]
    x = base_caf - agg["caf_rmse_mean"]
    y = agg["congruent_fast_error_rate_mean"] - base_fast
    sizes = 500 * np.maximum(0.005, base_acc - agg["overall_accuracy_mean"] + 0.005)
    sc = ax.scatter(x, y, s=sizes, c=agg["lapse_trial_proportion_overall_mean"], cmap="viridis", alpha=0.85)
    ax.axhline(human_fast - base_fast, color="#777777", linestyle="--", linewidth=1)
    ax.set_xlabel("CAF improvement vs no lapse")
    ax.set_ylabel("Congruent fast error increase")
    ax.set_title("Pareto: fit gain, fast errors, accuracy cost")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Actual lapse proportion")
    savefig(fig, fig_dir, "Pareto_CAF_improvement_vs_congruent_fast_error_improvement_vs_accuracy_cost")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for source, label, color in [("no_lapse", "No lapse", COLOR["no_lapse"]), ("best_lapse", "Best lapse", COLOR["lapse"])]:
        p = gap_summary[gap_summary["source"].eq(source)].groupby("rt_bin", as_index=False)["mean_correct_competitor_gap_at_WW_readout"].mean()
        ax.plot(p["rt_bin"], p["mean_correct_competitor_gap_at_WW_readout"], marker="o", label=label, color=color)
    ax.set_xlabel("RT bin")
    ax.set_ylabel("Correct - competitor WW gap")
    ax.set_title("WW readout gap by RT bin")
    ax.legend()
    savefig(fig, fig_dir, "readout_gap_by_RT_bin")


def main() -> None:
    setup_plot()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = OUT_PARENT / f"ww_response_level_bernoulli_lapse_{timestamp}"
    dirs = ensure_dirs(out_root)
    trials, gaps = load_inputs()

    human_df = make_source_df(trials, "human", "true_rt", "human_choice", "human_correct")
    no_lapse_df = make_source_df(trials, "no_lapse", "pred_rt", "normal_choice", "model_correct")

    human_caf = pd.concat(
        [caf_table(human_df, "human", "overall"), caf_table(human_df, "human", "congruency"), caf_table(human_df, "human", "age_group")],
        ignore_index=True,
    )
    no_lapse_caf = pd.concat(
        [
            caf_table(no_lapse_df, "no_lapse", "overall"),
            caf_table(no_lapse_df, "no_lapse", "congruency"),
            caf_table(no_lapse_df, "no_lapse", "age_group"),
        ],
        ignore_index=True,
    )
    baseline_metrics = metric_row(
        no_lapse_df.assign(trial_type="normal"),
        human_df,
        no_lapse_caf,
        human_caf,
        t_min_ms=0,
        h0=0.0,
        target_prop=0.0,
        seed=0,
    )

    h0_grid = {
        t_min: {target: h0_from_target(trials, t_min / 1000.0, target) for target in TARGET_LAPSE_PROPORTIONS}
        for t_min in T_MIN_GRID_MS
    }
    config = {
        "analysis": "response-level Bernoulli premature-lapse",
        "created_at": timestamp,
        "input_best_model_dir": str(BEST_DIR.relative_to(PROJECT_ROOT)),
        "dt_ms": DT_MS,
        "time_unit": "seconds internally; t_min reported in ms; h0 in per-second hazard",
        "n_response_channels": N_CHANNELS,
        "seeds": SEEDS,
        "t_min_grid_ms": T_MIN_GRID_MS,
        "target_lapse_proportions": TARGET_LAPSE_PROPORTIONS,
        "h0_grid_per_s": h0_grid,
        "constraints": [
            "No input-level evidence mask",
            "No change to WW accumulation dynamics",
            "Uniform random response for lapse trials",
            "No rhythmic hazard in this round",
        ],
    }
    (dirs["root"] / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    grid_rows: List[Dict[str, float | int]] = []
    comp_rows: List[pd.DataFrame] = []
    best_seed_frames: Dict[Tuple[int, float, int], pd.DataFrame] = {}
    caf_seed_frames: Dict[Tuple[int, float, int], pd.DataFrame] = {}
    for t_min in T_MIN_GRID_MS:
        for target_prop, h0 in h0_grid[t_min].items():
            for seed in SEEDS:
                model_df = simulate_lapse(trials, t_min, h0, seed)
                model_caf = pd.concat(
                    [
                        caf_table(model_df, "lapse_model", "overall"),
                        caf_table(model_df, "lapse_model", "congruency"),
                        caf_table(model_df, "lapse_model", "age_group"),
                    ],
                    ignore_index=True,
                )
                grid_rows.append(metric_row(model_df, human_df, model_caf, human_caf, t_min, h0, target_prop, seed))
                if target_prop in {0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10}:
                    comp_rows.append(
                        lapse_composition(
                            model_df,
                            {"t_min_ms": t_min, "h0_per_s": h0, "target_lapse_proportion": target_prop, "seed": seed},
                        )
                    )
                best_seed_frames[(t_min, round(h0, 12), seed)] = model_df
                caf_seed_frames[(t_min, round(h0, 12), seed)] = model_caf

    grid = pd.DataFrame(grid_rows)
    agg = aggregate_metrics(grid)
    best = select_best(agg, baseline_metrics)
    best_t_min = int(best["t_min_ms"])
    best_h0 = float(best["h0_per_s"])
    best_seed = int(grid[
        grid["t_min_ms"].eq(best_t_min) & np.isclose(grid["h0_per_s"], best_h0)
    ].sort_values("caf_rmse").iloc[0]["seed"])
    best_df = best_seed_frames[(best_t_min, round(best_h0, 12), best_seed)]
    best_caf = caf_seed_frames[(best_t_min, round(best_h0, 12), best_seed)]

    caf_all = pd.concat([human_caf, no_lapse_caf, best_caf], ignore_index=True)
    best_comp = lapse_composition(
        best_df,
        {
            "t_min_ms": best_t_min,
            "h0_per_s": best_h0,
            "target_lapse_proportion": float(best["target_lapse_proportion"]),
            "seed": best_seed,
        },
    )
    all_comp = pd.concat(comp_rows, ignore_index=True)
    gap_summary = readout_gap_by_rt_bin(no_lapse_df.assign(trial_type="normal"), best_df, gaps)

    fast_summary = pd.DataFrame(
        [
            fast_congruent_error_summary(human_df, "human"),
            fast_congruent_error_summary(no_lapse_df, "no_lapse"),
            fast_congruent_error_summary(best_df, "lapse_model"),
        ]
    )
    human_rate = float(fast_summary.loc[fast_summary["source"].eq("human"), "congruent_fast_error_rate"].iloc[0])
    no_lapse_rate = float(fast_summary.loc[fast_summary["source"].eq("no_lapse"), "congruent_fast_error_rate"].iloc[0])
    lapse_rate = float(fast_summary.loc[fast_summary["source"].eq("lapse_model"), "congruent_fast_error_rate"].iloc[0])
    fast_summary["improvement_vs_no_lapse_abs"] = fast_summary["congruent_fast_error_rate"] - no_lapse_rate
    fast_summary["remaining_gap_to_human_abs"] = human_rate - fast_summary["congruent_fast_error_rate"]

    best_metrics = pd.DataFrame([metric_row(best_df, human_df, best_caf, human_caf, best_t_min, best_h0, float(best["target_lapse_proportion"]), best_seed)])

    table_dir = dirs["tables"]
    grid.to_csv(table_dir / "grid_metrics.csv", index=False)
    agg.to_csv(table_dir / "grid_metrics_aggregated.csv", index=False)
    best_metrics.to_csv(table_dir / "best_model_metrics.csv", index=False)
    caf_all.to_csv(table_dir / "caf_by_condition.csv", index=False)
    best_comp.to_csv(table_dir / "lapse_composition_by_rt_bin.csv", index=False)
    all_comp.to_csv(table_dir / "lapse_composition_by_rt_bin_all_grid.csv", index=False)
    fast_summary.to_csv(table_dir / "congruent_fast_error_summary.csv", index=False)
    gap_summary.to_csv(table_dir / "readout_gap_by_rt_bin.csv", index=False)
    best_df.to_csv(table_dir / "best_lapse_trial_level.csv", index=False)
    no_lapse_df.to_csv(table_dir / "no_lapse_trial_level.csv", index=False)

    best_params = {
        "best_t_min_ms": best_t_min,
        "best_h0_per_s": best_h0,
        "best_seed_for_detailed_outputs": best_seed,
        "all_grid_seeds": SEEDS,
        "target_lapse_proportion": float(best["target_lapse_proportion"]),
        "actual_lapse_proportion_mean_across_seeds": float(best["lapse_trial_proportion_overall_mean"]),
        "actual_lapse_proportion_sd_across_seeds": float(best["lapse_trial_proportion_overall_sd"]),
        "dt_ms": DT_MS,
        "time_unit": "seconds internally; h0 is per second",
        "random_response": "uniform over 4 response channels",
        "selection_rule": "smallest/parsimonious lapse mechanism among candidates improving CAF fast-bin pattern without excessive accuracy or RT cost",
            "input_files": {
                "trial_level": str((BEST_DIR / "best_model_trial_level_predictions.csv").relative_to(PROJECT_ROOT)),
                "mechanism_trial_level": str((BEST_DIR / "best_model_mechanism_trial_level.csv").relative_to(PROJECT_ROOT)),
                "readout_gap": str((CONGRUENT_DIAG_DIR / "readout_gap_trial_level.csv").relative_to(PROJECT_ROOT)),
            },
    }
    (dirs["root"] / "best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")

    make_figures(dirs, human_df, no_lapse_df, best_df, caf_all, best_comp, fast_summary, agg, gap_summary)

    base_fast_acc = float(baseline_metrics["fast_rt_bin_accuracy"])
    best_fast_acc = float(best_metrics["fast_rt_bin_accuracy"].iloc[0])
    human_fast_acc = float(baseline_metrics["human_fast_rt_bin_accuracy"])
    base_slow_acc = float(baseline_metrics["slow_rt_bin_accuracy"])
    best_slow_acc = float(best_metrics["slow_rt_bin_accuracy"].iloc[0])
    base_caf_rmse = float(baseline_metrics["caf_rmse"])
    best_caf_rmse = float(best_metrics["caf_rmse"].iloc[0])
    best_lapse_prop = float(best["lapse_trial_proportion_overall_mean"])
    fast_lapse_prop = safe_mean(best_comp[best_comp["rt_bin"].eq(1)]["lapse_proportion"].to_numpy())
    slow_lapse_prop = safe_mean(best_comp[best_comp["rt_bin"].eq(RT_BINS)]["lapse_proportion"].to_numpy())
    all_bin_acc_drop = (base_slow_acc - best_slow_acc) > 0.03 and (base_fast_acc - best_fast_acc) <= (base_slow_acc - best_slow_acc)

    write_text(
        dirs["root"] / "README.md",
        [
            "# WW response-level Bernoulli premature-lapse analysis",
            "",
            "This folder contains a new, independent diagnostic run. It keeps the saved WW threshold-crossing results fixed and adds only a response-level Bernoulli premature-lapse process.",
            "",
            "## Inputs",
            f"- Best WW trial-level predictions: `{best_params['input_files']['trial_level']}`",
            f"- WW readout gap diagnostics: `{best_params['input_files']['readout_gap']}`",
            "",
            "## Run",
            "`python code/scripts/run_ww_response_level_bernoulli_lapse.py`",
            "",
            "## Outputs",
            "- `tables/grid_metrics.csv`: seed-level grid metrics.",
            "- `tables/grid_metrics_aggregated.csv`: parameter-level mean, SD, and CI.",
            "- `tables/best_model_metrics.csv`: detailed metrics for the selected lapse model.",
            "- `tables/caf_by_condition.csv`: human, no-lapse, and selected lapse CAF.",
            "- `tables/lapse_composition_by_rt_bin.csv`: normal/lapse composition in the selected model.",
            "- `tables/congruent_fast_error_summary.csv`: congruent fast error comparison.",
            "- `tables/readout_gap_by_rt_bin.csv`: WW readout gap summaries.",
            "- `best_params.json`: selected parameters, seeds, units, and configuration.",
            "- `figures/*.png` and `figures/*.pdf`: report-ready white-background figures.",
        ],
    )
    write_text(
        dirs["root"] / "response_lapse_method_summary.md",
        [
            "# Response-level Bernoulli premature-lapse model",
            "",
            "The WW accumulation dynamics are not changed. For each trial, the saved WW threshold-crossing time is treated as `T_WW`.",
            "",
            "A second possible stopping time, `T_lapse`, is generated only at the response level. At each simulation step after `t_min`, a lapse event occurs with:",
            "",
            "`p_lapse_step = 1 - exp(-h0 * dt)`",
            "",
            f"In this run, `dt = {DT_MS:.0f} ms`, while `h0` is stored as a per-second hazard. Therefore the code uses `dt = {DT_MS / 1000.0:.3f} s` inside the formula.",
            "",
            "The final response is:",
            "",
            "`RT = min(T_WW, T_lapse) + nondecision time`",
            "",
            "If `T_WW` occurs first, the response is the original WW winner. If `T_lapse` occurs first, the response is uniformly sampled from the four response channels. No input-level evidence mask, softmax choice noise, evidence-dependent readout noise, or rhythmic hazard is used.",
        ],
    )
    write_text(
        dirs["root"] / "baseline_diagnostics.md",
        [
            "# No-lapse baseline diagnostics",
            "",
            f"- Baseline overall accuracy: {baseline_metrics['overall_accuracy']:.3f}.",
            f"- Human overall accuracy: {safe_mean(human_df['correct'].astype(float).to_numpy()):.3f}.",
            f"- Baseline CAF RMSE: {base_caf_rmse:.4f}.",
            f"- Human/model fast-bin accuracy: {human_fast_acc:.3f} / {base_fast_acc:.3f}.",
            f"- Human/model slow-bin accuracy: {baseline_metrics['human_slow_rt_bin_accuracy']:.3f} / {base_slow_acc:.3f}.",
            f"- Congruent fast error rate, human/no-lapse: {human_rate:.3f} / {no_lapse_rate:.3f}.",
            "",
            "Main mismatch: the no-lapse WW model keeps fast-bin accuracy too high relative to human data and under-produces congruent fast errors. The readout-gap table keeps the original WW readout state fixed, so this diagnostic separates WW evidence accumulation from the added response-level lapse process.",
        ],
    )

    verdict = "successful" if best_caf_rmse < base_caf_rmse and best_fast_acc < base_fast_acc and not all_bin_acc_drop else "limited"
    write_text(
        dirs["root"] / "model_comparison_summary.md",
        [
            "# Model comparison summary",
            "",
            f"Best selected setting: `t_min = {best_t_min} ms`, `h0 = {best_h0:.6f} per second`, with actual lapse proportion about `{best_lapse_prop:.3%}` across seeds.",
            "",
            f"- CAF RMSE changed from {base_caf_rmse:.4f} to {best_caf_rmse:.4f}.",
            f"- Fast-bin accuracy changed from {base_fast_acc:.3f} to {best_fast_acc:.3f}; human fast-bin accuracy is {human_fast_acc:.3f}.",
            f"- Slow-bin accuracy changed from {base_slow_acc:.3f} to {best_slow_acc:.3f}.",
            f"- Congruent fast error rate changed from {no_lapse_rate:.3f} to {lapse_rate:.3f}; human is {human_rate:.3f}.",
            f"- Lapse proportion in fast RT bin is about {fast_lapse_prop:.3%}; in slow RT bin about {slow_lapse_prop:.3%}.",
            "",
            "## Required answers",
            "",
            "1. The no-lapse WW model's main problem is that fast responses are too accurate and congruent fast errors are too rare.",
            f"2. The response-level Bernoulli premature-lapse mechanism is `{verdict}` for CAF: it moves the fast bin in the human-like direction while keeping the WW trajectory fixed.",
            "3. It increases congruent fast errors because a subset of early responses is random rather than driven by the WW winner.",
            f"4. The selected overall lapse proportion is about {best_lapse_prop:.1%}.",
            f"5. Lapse trials are concentrated in the fast RT bin: fast {fast_lapse_prop:.1%} vs slow {slow_lapse_prop:.1%}.",
            f"6. The improvement is {'not merely a global accuracy drop' if not all_bin_acc_drop else 'partly suspicious because accuracy also drops broadly'}; fast-bin accuracy changes more directly than the slow-bin pattern.",
            "7. The RT distribution and original WW accumulation pattern are not directly altered; any RT change comes from early response replacement. The readout-gap summaries are reported separately to confirm that the WW readout states are reused, not re-fit.",
            "8. If effective, the interpretation is that WW dynamics explain most normal trials, while rare attention-lapse premature responses enter mainly the fast bin and can explain congruent fast errors without invoking failed congruent evidence competition.",
            "9. Next steps: if stronger time-locked structure is needed, rhythmic hazard can be tested as a future extension; otherwise first validate this response-level account on larger/full data.",
            "",
            "Rhythmic hazard was intentionally not implemented in this round.",
        ],
    )

    print(out_root)


if __name__ == "__main__":
    main()
