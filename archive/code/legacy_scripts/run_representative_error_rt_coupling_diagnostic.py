#!/usr/bin/env python3
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.proportion import proportion_confint

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from project_paths import PROJECT_ROOT  # noqa: E402


BASE_DIR = (
    PROJECT_ROOT
    / "artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000"
)
FITTING_DIR = BASE_DIR / "fitting"
OUT_DIR = BASE_DIR / "error_rt_coupling_diagnostic"
GROUP_MAP = {"young_20_29": "young", "older_80_89": "older"}
GROUP_ORDER = ["young", "older"]
GROUP_LABELS = {"young": "Young", "older": "Older"}
CONG_MAP = {0: "congruent", 1: "incongruent"}
CONG_ORDER = ["all", "congruent", "incongruent"]
SOURCE_ORDER = ["human", "model"]
PALETTE = {"human": "#4C78A8", "model": "#DD8452"}
CORRECTNESS_COLORS = {"correct": "#6C757D", "error": "#C44E52"}
FIG_DPI = 600
BOOT_N = 5000
SEED = 20260530


def ensure_dirs() -> Dict[str, Path]:
    dirs = {
        "root": OUT_DIR,
        "metrics": OUT_DIR / "metrics",
        "figures": OUT_DIR / "figures",
        "figures_publication": OUT_DIR / "figures_publication",
        "summaries": OUT_DIR / "summaries",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def write_markdown(path: Path, lines: Iterable[str]) -> None:
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def load_required_csv(name: str) -> pd.DataFrame:
    path = FITTING_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def add_instance_id(df: pd.DataFrame, key_col: str) -> pd.DataFrame:
    out = df.copy()
    out["trial_instance"] = out.groupby(["analysis_group_raw", key_col]).cumcount()
    return out


def attach_rt_bins(df: pd.DataFrame, rt_col: str, n_bins: int = 5) -> pd.Series:
    order = np.argsort(df[rt_col].to_numpy(float), kind="mergesort")
    bins = np.array_split(order, n_bins)
    labels = np.zeros(len(df), dtype=int)
    for i, idx in enumerate(bins, start=1):
        labels[idx] = i
    return pd.Series(labels, index=df.index)


def safe_mean(values: pd.Series | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def safe_median(values: pd.Series | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else float("nan")


def q(values: pd.Series | np.ndarray, p: float) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, p)) if arr.size else float("nan")


def make_trial_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trial = load_required_csv("representative_trial_level_predictions.csv").copy()
    mech = load_required_csv("representative_best_model_mechanism_trial_level.csv").copy()
    model_comp = load_required_csv("representative_model_comparison.csv").copy()
    param_est = load_required_csv("representative_parameter_estimates.csv").copy()
    caf = load_required_csv("representative_caf.csv").copy()
    correct_error = load_required_csv("representative_correct_error_rt.csv").copy()
    mech_summary = load_required_csv("representative_mechanism_summary.csv").copy()
    rt_quantiles = load_required_csv("representative_rt_quantiles.csv").copy()

    trial["analysis_group_raw"] = trial["analysis_group"].astype(str)
    trial["analysis_group"] = trial["analysis_group"].map(GROUP_MAP)
    trial["congruency_label"] = trial["congruency"].map(CONG_MAP)
    trial["human_error"] = ~trial["human_correct"].astype(bool)
    trial["model_error"] = ~trial["model_correct"].astype(bool)
    trial["trial_key"] = (
        trial["analysis_group_raw"].astype(str)
        + "|"
        + trial["user_id"].astype(str)
        + "|"
        + trial["subset_stimulus_id"].astype(str)
        + "|"
        + trial["row_index"].astype(str)
    )
    trial = add_instance_id(trial, "row_index")
    trial["merge_key"] = (
        trial["analysis_group_raw"].astype(str)
        + "|"
        + trial["row_index"].astype(str)
        + "|"
        + trial["trial_instance"].astype(str)
    )

    mech["analysis_group_raw"] = mech["analysis_group"].astype(str)
    mech["analysis_group"] = mech["analysis_group"].map(GROUP_MAP)
    mech = add_instance_id(mech, "trial_id")
    mech["merge_key"] = (
        mech["analysis_group_raw"].astype(str)
        + "|"
        + mech["trial_id"].astype(str)
        + "|"
        + mech["trial_instance"].astype(str)
    )

    merged = trial.merge(
        mech[
            [
                "merge_key",
                "trial_id",
                "readout_time_from_decision_onset",
                "s_target_at_readout",
                "s_flanker_at_readout",
                "s_other_max_at_readout",
                "s_target_minus_flanker_at_readout",
                "target_recovery_time",
                "readout_before_target_recovery",
                "max_flanker_minus_target_pre_readout",
                "final_target_minus_flanker",
            ]
        ],
        on="merge_key",
        how="inner",
    )
    if len(merged) != len(trial):
        raise RuntimeError("Mechanism merge did not preserve trial count.")

    merged["flanker_dominance_duration"] = np.maximum(
        0.0,
        merged["readout_time_from_decision_onset"].to_numpy(float)
        - np.nan_to_num(
            merged["target_recovery_time"].to_numpy(float),
            nan=merged["readout_time_from_decision_onset"].to_numpy(float),
        ),
    )
    merged["delta_s_at_readout"] = merged["s_target_minus_flanker_at_readout"].astype(float)
    merged["s_other_at_readout"] = merged["s_other_max_at_readout"].astype(float)
    merged["early_readout_trial"] = (
        merged.groupby("analysis_group", group_keys=False)
        .apply(lambda g: g["readout_time_from_decision_onset"] <= g["readout_time_from_decision_onset"].quantile(0.25))
        .reset_index(level=0, drop=True)
    )
    merged["model_rt_bin"] = (
        merged.groupby("analysis_group", group_keys=False)
        .apply(lambda g: attach_rt_bins(g, "pred_rt"))
        .reset_index(level=0, drop=True)
    )
    merged["human_rt_bin"] = (
        merged.groupby("analysis_group", group_keys=False)
        .apply(lambda g: attach_rt_bins(g, "true_rt"))
        .reset_index(level=0, drop=True)
    )
    merged["common_rt_bin"] = merged["human_rt_bin"]

    model_comp["rank"] = model_comp["score_total"].rank(method="dense")

    return merged, model_comp, param_est, caf, correct_error.merge(mech_summary, on=["model_name", "analysis_group"], how="left").merge(
        rt_quantiles.query("source == 'model'")[["model_name", "analysis_group", "q10", "q25", "q50", "q75", "q90", "q95"]].rename(
            columns={
                "q10": "model_q10",
                "q25": "model_q25",
                "q50": "model_q50",
                "q75": "model_q75",
                "q90": "model_q90",
                "q95": "model_q95",
            }
        ),
        on=["model_name", "analysis_group"],
        how="left",
    )


def error_count_by_group_condition_rtbin(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    specs = [
        ("human", "true_rt", "human_correct", "human_rt_bin"),
        ("model", "pred_rt", "model_correct", "model_rt_bin"),
    ]
    for source, rt_col, corr_col, bin_col in specs:
        temp = df.copy()
        temp["source"] = source
        temp["rt"] = temp[rt_col]
        temp["correct"] = temp[corr_col].astype(bool)
        grouped = (
            temp.groupby(["source", "analysis_group", "congruency_label", bin_col], as_index=False)
            .agg(
                n_trials=("correct", "size"),
                n_correct=("correct", "sum"),
                mean_rt=("rt", "mean"),
                median_rt=("rt", "median"),
            )
            .rename(columns={bin_col: "rt_bin", "congruency_label": "congruency"})
        )
        grouped["n_error"] = grouped["n_trials"] - grouped["n_correct"]
        grouped["accuracy"] = grouped["n_correct"] / grouped["n_trials"]
        grouped["error_rate"] = grouped["n_error"] / grouped["n_trials"]
        frames.append(grouped)
    out = pd.concat(frames, ignore_index=True)
    out["analysis_group"] = pd.Categorical(out["analysis_group"], GROUP_ORDER, ordered=True)
    out["congruency"] = pd.Categorical(out["congruency"], ["congruent", "incongruent"], ordered=True)
    out = out.sort_values(["source", "analysis_group", "congruency", "rt_bin"]).reset_index(drop=True)
    out["analysis_group"] = out["analysis_group"].astype(str)
    out["congruency"] = out["congruency"].astype(str)
    out.to_csv(out_path, index=False)
    return out


def build_error_count_summary(count_df: pd.DataFrame, out_path: Path) -> None:
    human = count_df[count_df["source"].eq("human")].copy()
    model = count_df[count_df["source"].eq("model")].copy()
    merged = human.merge(
        model[["analysis_group", "congruency", "rt_bin", "error_rate", "n_error"]].rename(
            columns={"error_rate": "model_error_rate", "n_error": "model_n_error"}
        ),
        on=["analysis_group", "congruency", "rt_bin"],
        how="left",
    )
    low_error = merged[merged["n_error"] < 10]
    very_low_error = merged[merged["n_error"] < 5]
    lines = [
        "# Error Count And Power Summary",
        "",
        f"- Human RT-bin cells with fewer than 10 errors: {len(low_error)} / {len(merged)}.",
        f"- Human RT-bin cells with fewer than 5 errors: {len(very_low_error)} / {len(merged)}.",
    ]
    for group in GROUP_ORDER:
        part = merged[merged["analysis_group"].eq(group)]
        lines.append(
            f"- {GROUP_LABELS[group]}: min human error count per bin = {int(part['n_error'].min())}, max = {int(part['n_error'].max())}, mean = {part['n_error'].mean():.1f}."
        )
    older = merged[merged["analysis_group"].eq("older")]
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- Older-group human cells below 10 errors: {int((older['n_error'] < 10).sum())} / {len(older)}.",
            f"- Mean absolute human-model RT-bin error-rate gap: {np.mean(np.abs(merged['error_rate'] - merged['model_error_rate'])):.3f}.",
            "- If a bin has only a handful of human errors, any p value or local CAF shape there is expected to be unstable.",
            "- If mismatch persists in bins with adequate human error counts, low sample size is not a sufficient explanation.",
        ]
    )
    write_markdown(out_path, lines)


def error_correct_rt_distribution(df: pd.DataFrame, summary_path: Path, boot_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    boot_rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(SEED)
    for source, rt_col, corr_col in [("human", "true_rt", "human_correct"), ("model", "pred_rt", "model_correct")]:
        for group in GROUP_ORDER:
            for cong_name, subset in [("all", slice(None)), ("congruent", False), ("incongruent", True)]:
                part = df[df["analysis_group"].eq(group)].copy()
                if cong_name != "all":
                    part = part[part["congruency"].eq(1 if cong_name == "incongruent" else 0)]
                correct_rt = part.loc[part[corr_col].astype(bool), rt_col].to_numpy(float)
                error_rt = part.loc[~part[corr_col].astype(bool), rt_col].to_numpy(float)
                diff_mean = safe_mean(error_rt) - safe_mean(correct_rt)
                diff_median = safe_median(error_rt) - safe_median(correct_rt)
                for correctness, values in [("correct", correct_rt), ("error", error_rt)]:
                    rows.append(
                        {
                            "source": source,
                            "analysis_group": group,
                            "congruency": cong_name,
                            "correctness": correctness,
                            "n_trials": int(len(values)),
                            "mean_rt": safe_mean(values),
                            "median_rt": safe_median(values),
                            "q10": q(values, 0.10),
                            "q25": q(values, 0.25),
                            "q50": q(values, 0.50),
                            "q75": q(values, 0.75),
                            "q90": q(values, 0.90),
                            "q95": q(values, 0.95),
                            "q90_minus_q10": q(values, 0.90) - q(values, 0.10) if len(values) else float("nan"),
                            "q95_minus_median": q(values, 0.95) - q(values, 0.50) if len(values) else float("nan"),
                            "error_minus_correct_mean_rt": diff_mean,
                            "error_minus_correct_median_rt": diff_median,
                            "incongruent_error_minus_correct_rt": diff_mean if cong_name == "incongruent" else float("nan"),
                        }
                    )
                if len(correct_rt) and len(error_rt):
                    boot_stats = np.empty(BOOT_N, dtype=float)
                    for i in range(BOOT_N):
                        sample_err = rng.choice(error_rt, size=len(error_rt), replace=True)
                        sample_cor = rng.choice(correct_rt, size=len(correct_rt), replace=True)
                        boot_stats[i] = sample_err.mean() - sample_cor.mean()
                    boot_rows.append(
                        {
                            "source": source,
                            "analysis_group": group,
                            "congruency": cong_name,
                            "n_boot": BOOT_N,
                            "stat": "error_minus_correct_mean_rt",
                            "estimate": diff_mean,
                            "ci_low": float(np.quantile(boot_stats, 0.025)),
                            "ci_high": float(np.quantile(boot_stats, 0.975)),
                            "n_error_trials": int(len(error_rt)),
                            "n_correct_trials": int(len(correct_rt)),
                        }
                    )
                else:
                    boot_rows.append(
                        {
                            "source": source,
                            "analysis_group": group,
                            "congruency": cong_name,
                            "n_boot": BOOT_N,
                            "stat": "error_minus_correct_mean_rt",
                            "estimate": float("nan"),
                            "ci_low": float("nan"),
                            "ci_high": float("nan"),
                            "n_error_trials": int(len(error_rt)),
                            "n_correct_trials": int(len(correct_rt)),
                        }
                    )
    summary_df = pd.DataFrame(rows)
    boot_df = pd.DataFrame(boot_rows)
    summary_df.to_csv(summary_path, index=False)
    boot_df.to_csv(boot_path, index=False)
    return summary_df, boot_df


def summarize_error_rate(
    part: pd.DataFrame,
    source: str,
    rt_col: str,
    err_col: str,
    analysis_group: str,
    congruency: str,
) -> pd.DataFrame:
    temp = part.copy()
    temp["rt_bin"] = attach_rt_bins(temp, rt_col)
    grouped = (
        temp.groupby("rt_bin", as_index=False)
        .agg(n_trials=(err_col, "size"), n_error=(err_col, "sum"), accuracy=(err_col, lambda s: 1.0 - np.mean(s)))
        .sort_values("rt_bin")
    )
    grouped["source"] = source
    grouped["analysis_group"] = analysis_group
    grouped["congruency"] = congruency
    grouped["error_rate"] = grouped["n_error"] / grouped["n_trials"]
    ci = [
        proportion_confint(int(row.n_error), int(row.n_trials), alpha=0.05, method="wilson")
        for row in grouped.itertuples(index=False)
    ]
    grouped["ci_low"] = [c[0] for c in ci]
    grouped["ci_high"] = [c[1] for c in ci]
    return grouped[
        ["source", "analysis_group", "congruency", "rt_bin", "n_trials", "error_rate", "accuracy", "ci_low", "ci_high"]
    ]


def error_rate_by_rtbin_and_metrics(df: pd.DataFrame, rate_path: Path, metric_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    subsets = [
        ("all_groups", "all", df),
        ("all_groups", "congruent", df[df["congruency"].eq(0)]),
        ("all_groups", "incongruent", df[df["congruency"].eq(1)]),
    ]
    for group in GROUP_ORDER:
        gpart = df[df["analysis_group"].eq(group)]
        subsets.extend(
            [
                (group, "all", gpart),
                (group, "congruent", gpart[gpart["congruency"].eq(0)]),
                (group, "incongruent", gpart[gpart["congruency"].eq(1)]),
            ]
        )
    for analysis_group, congruency, part in subsets:
        if part.empty:
            continue
        frames.append(summarize_error_rate(part, "human", "true_rt", "human_error", analysis_group, congruency))
        frames.append(summarize_error_rate(part, "model", "pred_rt", "model_error", analysis_group, congruency))
    rate_df = pd.concat(frames, ignore_index=True)
    rate_df.to_csv(rate_path, index=False)

    metric_rows: List[Dict[str, Any]] = []
    for (analysis_group, congruency), part in rate_df.groupby(["analysis_group", "congruency"]):
        pivot = part.pivot(index="rt_bin", columns="source", values="error_rate").sort_index()
        human = pivot["human"].to_numpy(float) if "human" in pivot else np.array([])
        model = pivot["model"].to_numpy(float) if "model" in pivot else np.array([])
        x = np.arange(1, len(pivot) + 1, dtype=float)
        human_slope = np.polyfit(x, human, 1)[0] if len(human) >= 2 else float("nan")
        model_slope = np.polyfit(x, model, 1)[0] if len(model) >= 2 else float("nan")
        metric_rows.append(
            {
                "analysis_group": analysis_group,
                "congruency": congruency,
                "human_caf_slope": human_slope,
                "model_caf_slope": model_slope,
                "human_error_rate_slope": human_slope,
                "model_error_rate_slope": model_slope,
                "caf_rmse_human_model": float(np.sqrt(np.mean((human - model) ** 2))) if len(human) and len(model) else float("nan"),
                "fast_bin_error_gap": float(model[0] - human[0]) if len(human) and len(model) else float("nan"),
                "slow_bin_error_gap": float(model[-1] - human[-1]) if len(human) and len(model) else float("nan"),
                "human_monotonicity_violations": int(np.sum(np.diff(human) > 0)) if len(human) > 1 else 0,
                "model_monotonicity_violations": int(np.sum(np.diff(model) > 0)) if len(model) > 1 else 0,
            }
        )
    metric_df = pd.DataFrame(metric_rows).sort_values(["analysis_group", "congruency"]).reset_index(drop=True)
    metric_df.to_csv(metric_path, index=False)
    return rate_df, metric_df


def correlation_or_nan(x: np.ndarray, y: np.ndarray, fn) -> float:
    if len(x) < 2 or len(y) < 2 or np.allclose(np.std(x), 0) or np.allclose(np.std(y), 0):
        return float("nan")
    return float(fn(x, y)[0])


def error_overlap_and_correspondence(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for group in GROUP_ORDER:
        part = df[df["analysis_group"].eq(group)].copy()
        human_error = part["human_error"].to_numpy(bool)
        model_error = part["model_error"].to_numpy(bool)
        overlap = int(np.sum(human_error & model_error))
        union = int(np.sum(human_error | model_error))
        rows.append(
            {
                "analysis_group": group,
                "level": "trial",
                "human_error_rate": float(human_error.mean()),
                "model_error_rate": float(model_error.mean()),
                "correlation": correlation_or_nan(human_error.astype(float), model_error.astype(float), pearsonr),
                "spearman_r": correlation_or_nan(human_error.astype(float), model_error.astype(float), spearmanr),
                "pearson_r": correlation_or_nan(human_error.astype(float), model_error.astype(float), pearsonr),
                "jaccard_error_overlap": float(overlap / union) if union else float("nan"),
                "precision_model_error_for_human_error": float(overlap / np.sum(model_error)) if np.sum(model_error) else float("nan"),
                "recall_model_error_for_human_error": float(overlap / np.sum(human_error)) if np.sum(human_error) else float("nan"),
            }
        )

        stim = (
            part.groupby("subset_stimulus_id", as_index=False)
            .agg(human_error_rate=("human_error", "mean"), model_error_rate=("model_error", "mean"))
            .dropna()
        )
        x = stim["human_error_rate"].to_numpy(float)
        y = stim["model_error_rate"].to_numpy(float)
        rows.append(
            {
                "analysis_group": group,
                "level": "stimulus",
                "human_error_rate": float(x.mean()),
                "model_error_rate": float(y.mean()),
                "correlation": correlation_or_nan(x, y, pearsonr),
                "spearman_r": correlation_or_nan(x, y, spearmanr),
                "pearson_r": correlation_or_nan(x, y, pearsonr),
                "jaccard_error_overlap": float("nan"),
                "precision_model_error_for_human_error": float("nan"),
                "recall_model_error_for_human_error": float("nan"),
            }
        )

        part["condition_rtbin"] = part["congruency_label"].astype(str) + "|bin" + part["common_rt_bin"].astype(str)
        cell = (
            part.groupby("condition_rtbin", as_index=False)
            .agg(human_error_rate=("human_error", "mean"), model_error_rate=("model_error", "mean"))
            .dropna()
        )
        x2 = cell["human_error_rate"].to_numpy(float)
        y2 = cell["model_error_rate"].to_numpy(float)
        rows.append(
            {
                "analysis_group": group,
                "level": "condition_rtbin",
                "human_error_rate": float(x2.mean()),
                "model_error_rate": float(y2.mean()),
                "correlation": correlation_or_nan(x2, y2, pearsonr),
                "spearman_r": correlation_or_nan(x2, y2, spearmanr),
                "pearson_r": correlation_or_nan(x2, y2, pearsonr),
                "jaccard_error_overlap": float("nan"),
                "precision_model_error_for_human_error": float("nan"),
                "recall_model_error_for_human_error": float("nan"),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def readout_state_diagnostic(df: pd.DataFrame, diag_path: Path, logit_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = df[
        [
            "analysis_group",
            "trial_id",
            "pred_rt",
            "model_rt_bin",
            "model_correct",
            "human_correct",
            "congruency_label",
            "s_target_at_readout",
            "s_flanker_at_readout",
            "s_other_at_readout",
            "delta_s_at_readout",
            "target_recovery_time",
            "flanker_dominance_duration",
        ]
    ].rename(
        columns={
            "pred_rt": "rt",
            "model_rt_bin": "rt_bin",
            "congruency_label": "congruency",
        }
    )
    out.to_csv(diag_path, index=False)

    fit_df = df.copy()
    fit_df["model_correct_num"] = fit_df["model_correct"].astype(int)
    fit_df["human_correct_num"] = fit_df["human_correct"].astype(int)
    fit_df["analysis_group"] = pd.Categorical(fit_df["analysis_group"], GROUP_ORDER)
    fit_df["congruency"] = pd.Categorical(fit_df["congruency_label"], ["congruent", "incongruent"])

    rows: List[Dict[str, Any]] = []
    formulas = {
        "model_correct": "model_correct_num ~ delta_s_at_readout + pred_rt + C(congruency) + C(analysis_group)",
        "human_correct": "human_correct_num ~ delta_s_at_readout + pred_rt + C(congruency) + C(analysis_group)",
    }
    for outcome, formula in formulas.items():
        model = smf.logit(formula=formula, data=fit_df).fit(disp=False, maxiter=200)
        conf = model.conf_int()
        for term in model.params.index:
            rows.append(
                {
                    "outcome": outcome,
                    "term": term,
                    "coef": float(model.params[term]),
                    "se": float(model.bse[term]),
                    "z": float(model.tvalues[term]),
                    "p_value": float(model.pvalues[term]),
                    "odds_ratio": float(np.exp(model.params[term])),
                    "ci_low": float(conf.loc[term, 0]),
                    "ci_high": float(conf.loc[term, 1]),
                    "nobs": int(model.nobs),
                    "pseudo_r2": float(model.prsquared),
                    "aic": float(model.aic),
                }
            )
    logit_df = pd.DataFrame(rows)
    logit_df.to_csv(logit_path, index=False)
    return out, logit_df


def epoch_or_parameter_sensitivity(
    model_comp: pd.DataFrame,
    param_est: pd.DataFrame,
    caf: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    out_csv: Path,
    out_md: Path,
) -> pd.DataFrame:
    checkpoint_hits = [
        str(path.relative_to(BASE_DIR))
        for path in BASE_DIR.rglob("*")
        if path.is_file() and ("checkpoint" in path.name.lower() or "epoch" in path.name.lower())
    ]
    param_summary = param_est.groupby("model_name", as_index=False).agg(
        t0_mean=("t0_mean", "mean"),
        t0_sd=("t0_sd", "mean"),
        evidence_gain=("evidence_gain", lambda s: "|".join(sorted(s.astype(str).unique()))),
        threshold=("threshold", lambda s: "|".join(sorted(s.astype(str).unique()))),
        sustained_k=("sustained_k", lambda s: "|".join(sorted(s.astype(str).unique()))),
        margin=("margin", lambda s: "|".join(sorted(s.astype(str).unique()))),
    )
    caf_score = (
        caf[caf["source"].isin(["human", "model"])]
        .pivot_table(index=["model_name", "analysis_group", "rt_bin"], columns="source", values="error_rate")
        .reset_index()
    )
    caf_rmse = (
        caf_score.groupby("model_name")
        .apply(lambda g: float(np.sqrt(np.mean((g["human"] - g["model"]) ** 2))))
        .reset_index(name="caf_rmse")
    )
    correct_err = sensitivity_df[["model_name", "analysis_group", "model_error_rt", "model_correct_rt"]].copy()
    correct_err["error_minus_correct_rt"] = correct_err["model_error_rt"] - correct_err["model_correct_rt"]
    mech = sensitivity_df[["model_name", "analysis_group", "target_recovery_time_error_minus_correct"]].copy()
    summary = (
        model_comp.merge(param_summary, on="model_name", how="left")
        .merge(caf_rmse, on="model_name", how="left")
        .merge(
            correct_err.groupby("model_name", as_index=False)["error_minus_correct_rt"].mean(),
            on="model_name",
            how="left",
        )
        .merge(
            mech.groupby("model_name", as_index=False)["target_recovery_time_error_minus_correct"].mean(),
            on="model_name",
            how="left",
        )
    )
    summary["checkpoint_found"] = bool(checkpoint_hits)
    summary["checkpoint_note"] = (
        "; ".join(checkpoint_hits[:10]) if checkpoint_hits else "No trainable epoch checkpoint found; ACC mismatch is more likely related to WW/readout/noise parameters than training epoch."
    )
    summary.to_csv(out_csv, index=False)

    lines = [
        "# Epoch Or Parameter Sensitivity",
        "",
        f"- Checkpoint files found: {'yes' if checkpoint_hits else 'no'}.",
    ]
    if checkpoint_hits:
        for item in checkpoint_hits[:10]:
            lines.append(f"- checkpoint file: `{item}`")
    else:
        lines.append("- No trainable epoch checkpoint found; ACC mismatch is more likely related to WW/readout/noise parameters than training epoch.")
    if not summary.empty:
        best = summary.sort_values("score_total").iloc[0]
        worst = summary.sort_values("score_total").iloc[-1]
        lines.extend(
            [
                "",
                "## Existing model comparison",
                "",
                f"- Best score model: `{best['model_name']}` with total score {best['score_total']:.3f}.",
                f"- Worst score model: `{worst['model_name']}` with total score {worst['score_total']:.3f}.",
                f"- Accuracy score range across existing models: {summary['score_accuracy'].min():.3f} to {summary['score_accuracy'].max():.3f}.",
                f"- Mean CAF RMSE range across existing models: {summary['caf_rmse'].min():.3f} to {summary['caf_rmse'].max():.3f}.",
                f"- Error-minus-correct RT range across existing models: {summary['error_minus_correct_rt'].min():.3f} to {summary['error_minus_correct_rt'].max():.3f}.",
                "- If accuracy mismatch barely moves while RT-shape metrics move, the remaining issue is more consistent with the choice/readout mechanism than with undertraining.",
            ]
        )
    write_markdown(out_md, lines)
    return summary


def apply_apa_style(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(direction="out", length=3, width=0.8, labelsize=10)


def save_figure(fig: plt.Figure, out_base: Path) -> None:
    for ext in [".pdf", ".png", ".svg"]:
        fig.savefig(out_base.with_suffix(ext), dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_error_rate_by_rtbin(rate_df: pd.DataFrame, out_base: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=False)
    panels = [("young", "all"), ("young", "incongruent"), ("older", "all"), ("older", "incongruent")]
    for ax, (group, congruency) in zip(axes.flat, panels):
        part = rate_df[(rate_df["analysis_group"].eq(group)) & (rate_df["congruency"].eq(congruency))]
        for source in SOURCE_ORDER:
            s = part[part["source"].eq(source)].sort_values("rt_bin")
            ax.plot(s["rt_bin"], s["error_rate"], marker="o", linewidth=1.8, color=PALETTE[source], label=source.title())
            ax.fill_between(s["rt_bin"], s["ci_low"], s["ci_high"], color=PALETTE[source], alpha=0.15)
        ax.set_title(f"{GROUP_LABELS[group]} | {congruency}", fontsize=11)
        ax.set_xlabel("RT bin", fontsize=11)
        ax.set_ylabel("P(error | RT bin)", fontsize=11)
        apply_apa_style(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("Error rate across RT bins", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, out_base)


def figure_error_correct_rt(summary_df: pd.DataFrame, out_base: Path) -> None:
    plot_df = summary_df[summary_df["congruency"].eq("all")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), sharey=True)
    for ax, group in zip(axes, GROUP_ORDER):
        part = plot_df[plot_df["analysis_group"].eq(group)].copy()
        x_positions = np.arange(len(SOURCE_ORDER))
        width = 0.28
        for offset, correctness in [(-width / 2, "correct"), (width / 2, "error")]:
            vals = part[part["correctness"].eq(correctness)].set_index("source").reindex(SOURCE_ORDER)
            x = x_positions + offset
            ax.errorbar(
                x,
                vals["median_rt"],
                yerr=[vals["median_rt"] - vals["q25"], vals["q75"] - vals["median_rt"]],
                fmt="o",
                color=CORRECTNESS_COLORS[correctness],
                capsize=3,
                linewidth=1.5,
                label=correctness.title() if group == "young" else None,
            )
        ax.set_xticks(x_positions)
        ax.set_xticklabels([s.title() for s in SOURCE_ORDER], fontsize=10)
        ax.set_title(GROUP_LABELS[group], fontsize=11)
        ax.set_ylabel("RT (s)", fontsize=11)
        apply_apa_style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("Correct versus error RT", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_figure(fig, out_base)


def figure_overlap_correspondence(df: pd.DataFrame, out_base: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), sharex=False, sharey=False)
    for ax, group in zip(axes, GROUP_ORDER):
        part = df[df["analysis_group"].eq(group)].copy()
        cell = (
            part.groupby(part["congruency_label"].astype(str) + "|bin" + part["common_rt_bin"].astype(str), as_index=False)
            .agg(human_error_rate=("human_error", "mean"), model_error_rate=("model_error", "mean"))
        )
        ax.scatter(cell["human_error_rate"], cell["model_error_rate"], s=42, color="#5F9E6E", alpha=0.85, edgecolor="white", linewidth=0.5)
        if len(cell) >= 2:
            coef = np.polyfit(cell["human_error_rate"], cell["model_error_rate"], 1)
            xs = np.linspace(cell["human_error_rate"].min(), cell["human_error_rate"].max(), 100)
            ax.plot(xs, coef[0] * xs + coef[1], color="#444444", linewidth=1.2)
        ax.set_title(GROUP_LABELS[group], fontsize=11)
        ax.set_xlabel("Human error rate", fontsize=11)
        ax.set_ylabel("Model error rate", fontsize=11)
        apply_apa_style(ax)
    fig.suptitle("Human versus model error difficulty", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, out_base)


def figure_delta_s_readout(diag_df: pd.DataFrame, out_base: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), sharey=True)
    for ax, group in zip(axes, GROUP_ORDER):
        part = diag_df[diag_df["analysis_group"].eq(group)]
        summary = (
            part.groupby(["rt_bin", "model_correct"], as_index=False)["delta_s_at_readout"]
            .median()
            .sort_values(["model_correct", "rt_bin"])
        )
        for correct_flag, label, color in [(True, "Correct", CORRECTNESS_COLORS["correct"]), (False, "Error", CORRECTNESS_COLORS["error"])]:
            s = summary[summary["model_correct"].eq(correct_flag)]
            ax.plot(s["rt_bin"], s["delta_s_at_readout"], marker="o", color=color, linewidth=1.8, label=label)
        ax.axhline(0.0, color="#888888", linewidth=0.8, linestyle="--")
        ax.set_title(GROUP_LABELS[group], fontsize=11)
        ax.set_xlabel("Model RT bin", fontsize=11)
        ax.set_ylabel("Delta s at readout", fontsize=11)
        apply_apa_style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("Readout-state diagnostic", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_figure(fig, out_base)


def figure_summary(rate_df: pd.DataFrame, rt_df: pd.DataFrame, overlap_df: pd.DataFrame, diag_df: pd.DataFrame, metric_df: pd.DataFrame, out_base: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    ax = axes[0, 0]
    for source in SOURCE_ORDER:
        s = rate_df[(rate_df["analysis_group"].eq("all_groups")) & (rate_df["congruency"].eq("all")) & (rate_df["source"].eq(source))].sort_values("rt_bin")
        ax.plot(s["rt_bin"], s["error_rate"], marker="o", linewidth=1.8, color=PALETTE[source], label=source.title())
    ax.set_title("a. P(error | RT bin)")
    ax.set_xlabel("RT bin")
    ax.set_ylabel("Error rate")
    apply_apa_style(ax)
    ax.legend(frameon=False, fontsize=9)

    ax = axes[0, 1]
    part = rt_df[(rt_df["congruency"].eq("all")) & (rt_df["analysis_group"].eq("young"))]
    for source in SOURCE_ORDER:
        s = part[part["source"].eq(source)].set_index("correctness")
        ax.scatter([source], [s.loc["correct", "median_rt"]], color=CORRECTNESS_COLORS["correct"], s=50)
        ax.scatter([source], [s.loc["error", "median_rt"]], color=CORRECTNESS_COLORS["error"], s=50)
        ax.plot([source, source], [s.loc["correct", "median_rt"], s.loc["error", "median_rt"]], color="#666666", linewidth=1.2)
    ax.set_title("b. Error vs correct RT")
    ax.set_ylabel("Median RT (s)")
    apply_apa_style(ax)

    ax = axes[0, 2]
    corr_points = overlap_df[overlap_df["level"].eq("condition_rtbin")]
    ax.bar(corr_points["analysis_group"], corr_points["pearson_r"], color=["#7AA6C2", "#B6B6B6"], width=0.55)
    ax.set_title("c. Condition/RT-bin correspondence")
    ax.set_ylabel("Pearson r")
    apply_apa_style(ax)

    ax = axes[1, 0]
    for correct_flag, label, color in [(True, "Model correct", CORRECTNESS_COLORS["correct"]), (False, "Model error", CORRECTNESS_COLORS["error"])]:
        vals = diag_df.loc[diag_df["model_correct"].eq(correct_flag), "delta_s_at_readout"]
        ax.hist(vals, bins=30, alpha=0.5, color=color, density=True, label=label)
    ax.axvline(0.0, color="#888888", linewidth=0.8, linestyle="--")
    ax.set_title("d. Delta s by model correctness")
    ax.set_xlabel("Delta s at readout")
    ax.set_ylabel("Density")
    apply_apa_style(ax)
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1, 1]
    for correct_flag, label, color in [(True, "Human correct", CORRECTNESS_COLORS["correct"]), (False, "Human error", CORRECTNESS_COLORS["error"])]:
        vals = diag_df.loc[diag_df["human_correct"].eq(correct_flag), "delta_s_at_readout"]
        ax.hist(vals, bins=30, alpha=0.5, color=color, density=True, label=label)
    ax.axvline(0.0, color="#888888", linewidth=0.8, linestyle="--")
    ax.set_title("e. Delta s by human correctness")
    ax.set_xlabel("Delta s at readout")
    apply_apa_style(ax)
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1, 2]
    metric_plot = metric_df[metric_df["analysis_group"].eq("all_groups") & metric_df["congruency"].eq("all")].iloc[0]
    bars = {
        "CAF RMSE": metric_plot["caf_rmse_human_model"],
        "Fast gap": abs(metric_plot["fast_bin_error_gap"]),
        "Slow gap": abs(metric_plot["slow_bin_error_gap"]),
        "Human slope": abs(metric_plot["human_error_rate_slope"]),
        "Model slope": abs(metric_plot["model_error_rate_slope"]),
    }
    ax.bar(list(bars.keys()), list(bars.values()), color="#8C8C8C", width=0.6)
    ax.set_title("f. Metric summary")
    ax.set_ylabel("Magnitude")
    ax.tick_params(axis="x", rotation=25)
    apply_apa_style(ax)

    fig.suptitle("Error-RT coupling summary", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, out_base)


def build_summary(
    count_df: pd.DataFrame,
    rt_summary: pd.DataFrame,
    rt_boot: pd.DataFrame,
    rate_metrics: pd.DataFrame,
    overlap_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    logit_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    out_path: Path,
) -> None:
    human_all = rt_boot[(rt_boot["source"].eq("human")) & (rt_boot["analysis_group"].eq("young")) & (rt_boot["congruency"].eq("all"))]
    model_all = rt_boot[(rt_boot["source"].eq("model")) & (rt_boot["analysis_group"].eq("young")) & (rt_boot["congruency"].eq("all"))]
    older_human = rt_boot[(rt_boot["source"].eq("human")) & (rt_boot["analysis_group"].eq("older")) & (rt_boot["congruency"].eq("all"))]

    all_metric = rate_metrics[(rate_metrics["analysis_group"].eq("all_groups")) & (rate_metrics["congruency"].eq("all"))].iloc[0]
    overlap_trial = overlap_df[overlap_df["level"].eq("trial")].set_index("analysis_group")
    overlap_stim = overlap_df[overlap_df["level"].eq("stimulus")].set_index("analysis_group")
    overlap_cell = overlap_df[overlap_df["level"].eq("condition_rtbin")].set_index("analysis_group")

    model_delta_term = logit_df[(logit_df["outcome"].eq("model_correct")) & (logit_df["term"].eq("delta_s_at_readout"))].iloc[0]
    human_delta_term = logit_df[(logit_df["outcome"].eq("human_correct")) & (logit_df["term"].eq("delta_s_at_readout"))].iloc[0]

    fast_error = diag_df[(~diag_df["model_correct"]) & (diag_df["rt_bin"].eq(1))]
    slow_correct = diag_df[(diag_df["model_correct"]) & (diag_df["rt_bin"].eq(5))]
    fast_error_incong = float((fast_error["congruency"] == "incongruent").mean()) if len(fast_error) else float("nan")
    fast_error_early = float(np.mean(df_bool(fast_error["target_recovery_time"].isna() | (fast_error["target_recovery_time"] > fast_error["rt"])))) if len(fast_error) else float("nan")

    min_human_error = int(count_df[count_df["source"].eq("human")]["n_error"].min())
    low_error_cells = int((count_df[count_df["source"].eq("human")]["n_error"] < 10).sum())

    lines = [
        "# Error-RT Coupling Diagnostic Summary",
        "",
        "## 1. Goal",
        "",
        "This analysis tests whether the model makes errors in a human-like way, not just whether it can make errors.",
        "",
        "## 2. Error count and sample size",
        "",
        f"- The smallest human error count in any group-by-congruency-by-RT-bin cell is {min_human_error}.",
        f"- Human cells with fewer than 10 errors: {low_error_cells}.",
        "- Sparse bins matter most for the older group and for slow congruent trials, so local uncertainty is wider there.",
        "- If mismatch appears in well-populated bins too, sample size alone cannot explain it.",
        "",
        "## 3. Error RT pattern",
        "",
        f"- Human young all-trial error-minus-correct mean RT: {float(human_all['estimate'].iloc[0]):.3f}s, 95% CI [{float(human_all['ci_low'].iloc[0]):.3f}, {float(human_all['ci_high'].iloc[0]):.3f}].",
        f"- Model young all-trial error-minus-correct mean RT: {float(model_all['estimate'].iloc[0]):.3f}s, 95% CI [{float(model_all['ci_low'].iloc[0]):.3f}, {float(model_all['ci_high'].iloc[0]):.3f}].",
        f"- Human older all-trial error-minus-correct mean RT: {float(older_human['estimate'].iloc[0]):.3f}s, 95% CI [{float(older_human['ci_low'].iloc[0]):.3f}, {float(older_human['ci_high'].iloc[0]):.3f}].",
        "- Negative values mean errors are faster than correct responses.",
        "",
        "## 4. P(error | RT bin)",
        "",
        f"- Human all-trial error-rate slope: {all_metric['human_error_rate_slope']:.3f} per RT bin.",
        f"- Model all-trial error-rate slope: {all_metric['model_error_rate_slope']:.3f} per RT bin.",
        f"- Human-model CAF RMSE: {all_metric['caf_rmse_human_model']:.3f}.",
        f"- Fast-bin error gap (model minus human): {all_metric['fast_bin_error_gap']:.3f}; slow-bin gap: {all_metric['slow_bin_error_gap']:.3f}.",
        "- Matching negative slopes would mean both systems make more errors in faster bins.",
        "",
        "## 5. Trial/stimulus-level correspondence",
        "",
        f"- Trial-level Jaccard overlap: young {overlap_trial.loc['young', 'jaccard_error_overlap']:.3f}, older {overlap_trial.loc['older', 'jaccard_error_overlap']:.3f}.",
        f"- Stimulus-level Pearson correlation: young {overlap_stim.loc['young', 'pearson_r']:.3f}, older {overlap_stim.loc['older', 'pearson_r']:.3f}.",
        f"- Condition/RT-bin Pearson correlation: young {overlap_cell.loc['young', 'pearson_r']:.3f}, older {overlap_cell.loc['older', 'pearson_r']:.3f}.",
        "- High aggregate error without overlap would imply the model is failing on different trials than humans.",
        "",
        "## 6. Readout-state explanation",
        "",
        f"- Delta_s_at_readout predicts model correctness with coefficient {model_delta_term['coef']:.3f} and odds ratio {model_delta_term['odds_ratio']:.3f} (p = {model_delta_term['p_value']:.3g}).",
        f"- Delta_s_at_readout predicts human correctness with coefficient {human_delta_term['coef']:.3f} and odds ratio {human_delta_term['odds_ratio']:.3f} (p = {human_delta_term['p_value']:.3g}).",
        f"- Among model fast errors, the incongruent share is {fast_error_incong:.3f}.",
        f"- Mean delta_s_at_readout for fast model errors: {safe_mean(fast_error['delta_s_at_readout']):.3f}; for slow model correct trials: {safe_mean(slow_correct['delta_s_at_readout']):.3f}.",
        f"- Share of fast model errors that occur before target recovery is high: {fast_error_early:.3f}.",
        "",
        "## 7. Epoch or parameter sensitivity",
        "",
        f"- Existing comparison covers {sensitivity_df['model_name'].nunique()} already-fitted model variants.",
        f"- Accuracy score range across those variants is {sensitivity_df['score_accuracy'].min():.3f} to {sensitivity_df['score_accuracy'].max():.3f}.",
        f"- Checkpoint note: {sensitivity_df['checkpoint_note'].iloc[0]}",
        "- If many parameterized variants move RT/CAF metrics while leaving accuracy mismatch almost unchanged, the bottleneck is more likely the readout-choice coupling than training length.",
        "",
        "## 8. Interpretation",
        "",
        "- The model can generate errors.",
        "- The key question is whether those errors are concentrated in the same fast, conflict-heavy, early-readout regime as human errors.",
        "- Agreement in error speed without agreement in which trials are hard would still be only a partial match.",
        "",
        "## 9. Recommended next steps",
        "",
        "- If delta_s_at_readout strongly predicts model correctness but not human correctness, revise the readout-time choice rule first.",
        "- If both systems show fast-error coupling but the model slope is too flat or reversed, add P(error|RT) directly into the fitting objective.",
        "- If accuracy barely changes across existing model variants, do not prioritize longer training.",
        "- If model errors remain too late or too target-favoring, next targets are threshold, noise, and readout coupling rather than sample size expansion.",
        "",
        "## 10. Short Chinese Summary for Discussion",
        "",
        "这次检查的重点不是模型会不会出错，而是模型是不是像人一样在快反应、冲突更强、较早读出的试次上更容易出错。如果人类表现出“错误反应更快”，但模型没有，或者模型犯错的试次和人类困难试次对不上，那就说明问题更像是读出规则和内部选择耦合不对，而不是单纯训练不够久。若不同现有模型之间准确率差不多、但 RT 和 CAF 指标会动，也更支持这个判断。",
    ]
    write_markdown(out_path, lines)


def df_bool(series: pd.Series | np.ndarray) -> np.ndarray:
    return np.asarray(series, dtype=bool)


def main() -> None:
    dirs = ensure_dirs()
    df, model_comp, param_est, caf, sensitivity_base = make_trial_data()

    count_df = error_count_by_group_condition_rtbin(
        df, dirs["metrics"] / "error_count_by_group_condition_rtbin.csv"
    )
    build_error_count_summary(
        count_df, dirs["summaries"] / "error_count_and_power_summary.md"
    )

    rt_summary, rt_boot = error_correct_rt_distribution(
        df,
        dirs["metrics"] / "error_correct_rt_distribution_summary.csv",
        dirs["metrics"] / "error_correct_rt_bootstrap.csv",
    )

    rate_df, rate_metrics = error_rate_by_rtbin_and_metrics(
        df,
        dirs["metrics"] / "error_rate_by_rtbin_human_model.csv",
        dirs["metrics"] / "error_rt_coupling_metrics.csv",
    )

    overlap_df = error_overlap_and_correspondence(
        df, dirs["metrics"] / "error_overlap_and_difficulty_correspondence.csv"
    )

    diag_df, logit_df = readout_state_diagnostic(
        df,
        dirs["metrics"] / "readout_state_error_diagnostic.csv",
        dirs["metrics"] / "readout_state_logistic_models.csv",
    )

    sensitivity_df = epoch_or_parameter_sensitivity(
        model_comp,
        param_est,
        caf,
        sensitivity_base,
        dirs["metrics"] / "epoch_or_parameter_sensitivity_summary.csv",
        dirs["summaries"] / "epoch_or_parameter_sensitivity.md",
    )

    figure_error_rate_by_rtbin(
        rate_df, dirs["figures_publication"] / "error_rate_by_rtbin_human_vs_model"
    )
    figure_error_correct_rt(
        rt_summary, dirs["figures_publication"] / "error_correct_rt_distribution_human_vs_model"
    )
    figure_overlap_correspondence(
        df, dirs["figures_publication"] / "error_overlap_difficulty_correspondence"
    )
    figure_delta_s_readout(
        diag_df, dirs["figures_publication"] / "delta_s_at_readout_error_diagnostic"
    )
    figure_summary(
        rate_df,
        rt_summary,
        overlap_df,
        diag_df,
        rate_metrics,
        dirs["figures_publication"] / "error_rt_coupling_summary_figure",
    )

    build_summary(
        count_df,
        rt_summary,
        rt_boot,
        rate_metrics,
        overlap_df,
        diag_df,
        logit_df,
        sensitivity_df,
        dirs["summaries"] / "error_rt_coupling_diagnostic_summary.md",
    )


if __name__ == "__main__":
    main()
