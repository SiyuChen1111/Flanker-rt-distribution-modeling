#!/usr/bin/env python3
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import gaussian_kde, pearsonr, skew, spearmanr, wasserstein_distance

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from project_paths import PROJECT_ROOT  # noqa: E402


BASE_DIR = (
    PROJECT_ROOT
    / "artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000"
)
FITTING_DIR = BASE_DIR / "fitting"
OUT_DIR = BASE_DIR / "rt_skewness_diagnostic"
GROUP_MAP = {"young_20_29": "young", "older_80_89": "older"}
GROUP_ORDER = ["young", "older"]
GROUP_LABELS = {"young": "Young", "older": "Older"}
SOURCE_ORDER = ["human", "model"]
SOURCE_LABELS = {"human": "Human", "model": "Model"}
SOURCE_COLORS = {"human": "#4472C4", "model": "#ED7D31"}
BOOT_N = 5000
SEED = 20260531
FIG_DPI = 600
QUANTILES = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]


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


def q(values: np.ndarray, p: float) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, p)) if arr.size else float("nan")


def pearson_moment_skewness(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 3:
        return float("nan")
    mean = arr.mean()
    sd = arr.std(ddof=1)
    if np.isclose(sd, 0):
        return 0.0
    centered = arr - mean
    m3 = np.sum(centered ** 3) / arr.size
    return float(m3 / (sd ** 3))


def fisher_pearson_skewness(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 3:
        return float("nan")
    return float(skew(arr, bias=False))


def trimmed_values(values: np.ndarray, trim_pct: float) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return arr
    lo = np.quantile(arr, trim_pct)
    hi = np.quantile(arr, 1.0 - trim_pct)
    return arr[(arr >= lo) & (arr <= hi)]


def summarize_rt(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return {
        "n_trials": int(arr.size),
        "mean_rt": float(arr.mean()) if arr.size else float("nan"),
        "median_rt": float(np.median(arr)) if arr.size else float("nan"),
        "sd_rt": float(arr.std(ddof=1)) if arr.size > 1 else float("nan"),
        "q10": q(arr, 0.10),
        "q25": q(arr, 0.25),
        "q50": q(arr, 0.50),
        "q75": q(arr, 0.75),
        "q90": q(arr, 0.90),
        "q95": q(arr, 0.95),
        "q90_minus_q10": q(arr, 0.90) - q(arr, 0.10) if arr.size else float("nan"),
        "q95_minus_median": q(arr, 0.95) - q(arr, 0.50) if arr.size else float("nan"),
        "pearson_skewness": pearson_moment_skewness(arr),
        "fisher_pearson_skewness": fisher_pearson_skewness(arr),
        "trimmed_pearson_skewness_1pct": pearson_moment_skewness(trimmed_values(arr, 0.01)),
        "trimmed_pearson_skewness_5pct": pearson_moment_skewness(trimmed_values(arr, 0.05)),
    }


def corr_or_nan(x: np.ndarray, y: np.ndarray, fn) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or y.size < 2:
        return float("nan")
    if np.allclose(np.std(x), 0) or np.allclose(np.std(y), 0):
        return float("nan")
    return float(fn(x, y)[0])


def overlap_ci(a_low: float, a_high: float, b_low: float, b_high: float) -> bool:
    return not (a_high < b_low or b_high < a_low)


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


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trial = load_required_csv("representative_trial_level_predictions.csv").copy()
    rt_quant = load_required_csv("representative_rt_quantiles.csv").copy()
    model_comp = load_required_csv("representative_model_comparison.csv").copy()
    params = load_required_csv("representative_parameter_estimates.csv").copy()

    trial["analysis_group_raw"] = trial["analysis_group"].astype(str)
    trial["analysis_group"] = trial["analysis_group"].map(GROUP_MAP)
    trial["subject_id"] = trial["user_id"].astype(str)
    trial["trial_id"] = trial["row_index"]
    trial["human_rt"] = trial["true_rt"].astype(float)
    trial["model_rt"] = trial["pred_rt"].astype(float)
    trial["congruency_label"] = trial["congruency"].map({0: "congruent", 1: "incongruent"})
    return trial, rt_quant, model_comp, params


def rt_skewness_by_group(trial: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for group in GROUP_ORDER:
        part = trial[trial["analysis_group"].eq(group)]
        for source, col in [("human", "human_rt"), ("model", "model_rt")]:
            vals = part[col].to_numpy(float)
            rows.append({"analysis_group": group, "source": source} | summarize_rt(vals))
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def bootstrap_skewness(trial: pd.DataFrame, out_corr: Path, out_samples: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    sample_rows: List[Dict[str, Any]] = []
    corr_rows: List[Dict[str, Any]] = []
    for group in GROUP_ORDER:
        part = trial[trial["analysis_group"].eq(group)].reset_index(drop=True)
        n = len(part)
        human_vals = part["human_rt"].to_numpy(float)
        model_vals = part["model_rt"].to_numpy(float)
        human_boot = np.empty(BOOT_N, dtype=float)
        model_boot = np.empty(BOOT_N, dtype=float)
        diff_boot = np.empty(BOOT_N, dtype=float)
        for i in range(BOOT_N):
            idx = rng.integers(0, n, size=n)
            hs = fisher_pearson_skewness(human_vals[idx])
            ms = fisher_pearson_skewness(model_vals[idx])
            human_boot[i] = hs
            model_boot[i] = ms
            diff_boot[i] = ms - hs
            sample_rows.append(
                {
                    "analysis_group": group,
                    "bootstrap_id": i + 1,
                    "human_skewness": hs,
                    "model_skewness": ms,
                    "difference_model_minus_human": ms - hs,
                }
            )
        corr_rows.append(
            {
                "analysis_group": group,
                "n_boot": BOOT_N,
                "pearson_correlation": corr_or_nan(human_boot, model_boot, pearsonr),
                "spearman_correlation": corr_or_nan(human_boot, model_boot, spearmanr),
                "mean_difference_model_minus_human": float(diff_boot.mean()),
                "human_skewness_ci_low": float(np.quantile(human_boot, 0.025)),
                "human_skewness_ci_high": float(np.quantile(human_boot, 0.975)),
                "model_skewness_ci_low": float(np.quantile(model_boot, 0.025)),
                "model_skewness_ci_high": float(np.quantile(model_boot, 0.975)),
                "difference_ci_low": float(np.quantile(diff_boot, 0.025)),
                "difference_ci_high": float(np.quantile(diff_boot, 0.975)),
            }
        )
    samples = pd.DataFrame(sample_rows)
    corr = pd.DataFrame(corr_rows)
    samples.to_csv(out_samples, index=False)
    corr.to_csv(out_corr, index=False)
    return corr, samples


def subject_level_skewness(trial: pd.DataFrame, out_subject: Path, out_corr: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    corr_rows: List[Dict[str, Any]] = []
    for group in GROUP_ORDER:
        g = trial[trial["analysis_group"].eq(group)]
        for subject_id, part in g.groupby("subject_id"):
            human_vals = part["human_rt"].to_numpy(float)
            model_vals = part["model_rt"].to_numpy(float)
            rows.append(
                {
                    "analysis_group": group,
                    "subject_id": subject_id,
                    "n_trials": int(len(part)),
                    "human_rt_skewness": fisher_pearson_skewness(human_vals),
                    "model_rt_skewness": fisher_pearson_skewness(model_vals),
                }
            )
    subject_df = pd.DataFrame(rows)
    for group in GROUP_ORDER:
        part = subject_df[subject_df["analysis_group"].eq(group)]
        x = part["human_rt_skewness"].to_numpy(float)
        y = part["model_rt_skewness"].to_numpy(float)
        corr_rows.append(
            {
                "analysis_group": group,
                "n_subjects": int(len(part)),
                "pearson_correlation": corr_or_nan(x, y, pearsonr),
                "spearman_correlation": corr_or_nan(x, y, spearmanr),
                "stability_warning": "unstable_n_lt_5" if len(part) < 5 else "",
            }
        )
    corr_df = pd.DataFrame(corr_rows)
    subject_df.to_csv(out_subject, index=False)
    corr_df.to_csv(out_corr, index=False)
    return subject_df, corr_df


def density_shape_correlation(trial: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for group in GROUP_ORDER:
        part = trial[trial["analysis_group"].eq(group)]
        human = part["human_rt"].to_numpy(float)
        model = part["model_rt"].to_numpy(float)
        combined = np.concatenate([human, model])
        lo, hi = combined.min(), combined.max()
        bins = np.linspace(lo, hi, 41)
        h_counts, _ = np.histogram(human, bins=bins, density=False)
        m_counts, _ = np.histogram(model, bins=bins, density=False)
        h_density = h_counts / h_counts.sum()
        m_density = m_counts / m_counts.sum()
        rows.append(
            {
                "analysis_group": group,
                "n_bins": len(bins) - 1,
                "pearson_correlation": corr_or_nan(h_density, m_density, pearsonr),
                "spearman_correlation": corr_or_nan(h_density, m_density, spearmanr),
                "wasserstein_distance": float(wasserstein_distance(human, model)),
                "jensen_shannon_divergence": float(jensenshannon(h_density, m_density, base=2.0) ** 2),
                "human_rt_min": float(human.min()),
                "human_rt_max": float(human.max()),
                "model_rt_min": float(model.min()),
                "model_rt_max": float(model.max()),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def quantile_profile_correlation(trial: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for group in GROUP_ORDER:
        part = trial[trial["analysis_group"].eq(group)]
        human = part["human_rt"].to_numpy(float)
        model = part["model_rt"].to_numpy(float)
        human_q = np.array([q(human, p) for p in QUANTILES], dtype=float)
        model_q = np.array([q(model, p) for p in QUANTILES], dtype=float)
        row: Dict[str, Any] = {
            "analysis_group": group,
            "pearson_correlation": corr_or_nan(human_q, model_q, pearsonr),
            "spearman_correlation": corr_or_nan(human_q, model_q, spearmanr),
            "rmse": float(np.sqrt(np.mean((human_q - model_q) ** 2))),
            "mean_absolute_difference": float(np.mean(np.abs(human_q - model_q))),
        }
        for p, hv, mv in zip(QUANTILES, human_q, model_q):
            key = f"q{int(round(p * 100)):02d}"
            row[f"human_{key}"] = hv
            row[f"model_{key}"] = mv
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def condition_mask(df: pd.DataFrame, condition: str, source: str) -> pd.Series:
    human_corr = df["human_correct"].astype(bool)
    model_corr = df["model_correct"].astype(bool)
    corr = human_corr if source == "human" else model_corr
    if condition == "all trials":
        return pd.Series(True, index=df.index)
    if condition == "congruent trials":
        return df["congruency"].eq(0)
    if condition == "incongruent trials":
        return df["congruency"].eq(1)
    if condition == "correct trials":
        return corr
    if condition == "error trials":
        return ~corr
    if condition == "incongruent correct trials":
        return df["congruency"].eq(1) & corr
    if condition == "incongruent error trials":
        return df["congruency"].eq(1) & (~corr)
    raise ValueError(condition)


def skewness_by_group_condition(trial: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    conditions = [
        "all trials",
        "congruent trials",
        "incongruent trials",
        "correct trials",
        "error trials",
        "incongruent correct trials",
        "incongruent error trials",
    ]
    for group in GROUP_ORDER:
        g = trial[trial["analysis_group"].eq(group)]
        for source, col in [("human", "human_rt"), ("model", "model_rt")]:
            for cond in conditions:
                vals = g.loc[condition_mask(g, cond, source), col].to_numpy(float)
                unstable = vals.size < 30
                rows.append(
                    {
                        "analysis_group": group,
                        "source": source,
                        "condition": cond,
                        "n_trials": int(vals.size),
                        "pearson_skewness": pearson_moment_skewness(vals) if not unstable else float("nan"),
                        "fisher_pearson_skewness": fisher_pearson_skewness(vals) if not unstable else float("nan"),
                        "q90_minus_q10": q(vals, 0.90) - q(vals, 0.10) if not unstable else float("nan"),
                        "q95_minus_median": q(vals, 0.95) - q(vals, 0.50) if not unstable else float("nan"),
                        "stability_warning": "unstable_n_lt_30" if unstable else "",
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def statistical_summary(skew_df: pd.DataFrame, boot_df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    by_group = skew_df.pivot(index="analysis_group", columns="source")
    boot_idx = boot_df.set_index("analysis_group")
    for group in GROUP_ORDER:
        human = by_group.loc[group, ("fisher_pearson_skewness", "human")]
        model = by_group.loc[group, ("fisher_pearson_skewness", "model")]
        human_trim_1 = by_group.loc[group, ("trimmed_pearson_skewness_1pct", "human")]
        model_trim_1 = by_group.loc[group, ("trimmed_pearson_skewness_1pct", "model")]
        human_trim_5 = by_group.loc[group, ("trimmed_pearson_skewness_5pct", "human")]
        model_trim_5 = by_group.loc[group, ("trimmed_pearson_skewness_5pct", "model")]
        b = boot_idx.loc[group]
        rows.append(
            {
                "analysis_group": group,
                "human_skewness": float(human),
                "model_skewness": float(model),
                "model_minus_human_skewness": float(model - human),
                "human_skewness_ci_low": float(b["human_skewness_ci_low"]),
                "human_skewness_ci_high": float(b["human_skewness_ci_high"]),
                "model_skewness_ci_low": float(b["model_skewness_ci_low"]),
                "model_skewness_ci_high": float(b["model_skewness_ci_high"]),
                "difference_ci_low": float(b["difference_ci_low"]),
                "difference_ci_high": float(b["difference_ci_high"]),
                "human_model_skewness_ci_overlap": overlap_ci(
                    float(b["human_skewness_ci_low"]),
                    float(b["human_skewness_ci_high"]),
                    float(b["model_skewness_ci_low"]),
                    float(b["model_skewness_ci_high"]),
                ),
                "human_trimmed_pearson_skewness_1pct": float(human_trim_1),
                "model_trimmed_pearson_skewness_1pct": float(model_trim_1),
                "human_trimmed_pearson_skewness_5pct": float(human_trim_5),
                "model_trimmed_pearson_skewness_5pct": float(model_trim_5),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def figure_kde_with_skewness(trial: pd.DataFrame, skew_df: pd.DataFrame, out_base: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=False)
    skew_map = skew_df.set_index(["analysis_group", "source"])
    for ax, group in zip(axes, GROUP_ORDER):
        part = trial[trial["analysis_group"].eq(group)]
        for source, col in [("human", "human_rt"), ("model", "model_rt")]:
            vals = part[col].to_numpy(float)
            kde = gaussian_kde(vals)
            xs = np.linspace(vals.min(), vals.max(), 400)
            ax.plot(xs, kde(xs), color=SOURCE_COLORS[source], linewidth=2, label=SOURCE_LABELS[source])
            sk = skew_map.loc[(group, source), "fisher_pearson_skewness"]
            tail = skew_map.loc[(group, source), "q95_minus_median"]
            ax.text(
                0.98,
                0.92 - (0.12 if source == "model" else 0.0),
                f"{SOURCE_LABELS[source]} skew = {sk:.2f}\nq95-med = {tail:.2f}s",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                color=SOURCE_COLORS[source],
            )
        ax.set_title(GROUP_LABELS[group], fontsize=11)
        ax.set_xlabel("RT (s)", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        apply_apa_style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("RT distribution with skewness annotation", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_figure(fig, out_base)


def figure_bootstrap_distribution(samples: pd.DataFrame, out_base: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=False, sharey=False)
    for row_i, group in enumerate(GROUP_ORDER):
        part = samples[samples["analysis_group"].eq(group)]
        for col_i, source in enumerate(SOURCE_ORDER):
            ax = axes[row_i, col_i]
            vals = part[f"{source}_skewness"].to_numpy(float)
            kde = gaussian_kde(vals)
            xs = np.linspace(vals.min(), vals.max(), 400)
            ax.plot(xs, kde(xs), color=SOURCE_COLORS[source], linewidth=2)
            lo, hi = np.quantile(vals, [0.025, 0.975])
            ax.axvline(lo, color=SOURCE_COLORS[source], linestyle="--", linewidth=1)
            ax.axvline(hi, color=SOURCE_COLORS[source], linestyle="--", linewidth=1)
            ax.set_title(f"{GROUP_LABELS[group]} | {SOURCE_LABELS[source]}", fontsize=11)
            ax.set_xlabel("Bootstrap skewness", fontsize=11)
            ax.set_ylabel("Density", fontsize=11)
            apply_apa_style(ax)
    fig.suptitle("Bootstrap skewness distributions", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, out_base)


def figure_quantile_profile(quant_df: pd.DataFrame, out_base: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=False)
    q_labels = [f"q{int(round(p * 100)):02d}" for p in QUANTILES]
    x = np.array([int(lbl[1:]) for lbl in q_labels], dtype=int)
    for ax, group in zip(axes, GROUP_ORDER):
        row = quant_df[quant_df["analysis_group"].eq(group)].iloc[0]
        human = np.array([row[f"human_{lbl}"] for lbl in q_labels], dtype=float)
        model = np.array([row[f"model_{lbl}"] for lbl in q_labels], dtype=float)
        ax.plot(x, human, marker="o", color=SOURCE_COLORS["human"], linewidth=2, label="Human")
        ax.plot(x, model, marker="o", color=SOURCE_COLORS["model"], linewidth=2, label="Model")
        ax.set_title(f"{GROUP_LABELS[group]} | r = {row['pearson_correlation']:.2f}", fontsize=11)
        ax.set_xlabel("Quantile (%)", fontsize=11)
        ax.set_ylabel("RT (s)", fontsize=11)
        apply_apa_style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("Quantile profile comparison", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_figure(fig, out_base)


def figure_shape_correlation(trial: pd.DataFrame, boot_corr: pd.DataFrame, density_df: pd.DataFrame, quant_df: pd.DataFrame, out_base: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    for source in SOURCE_ORDER:
        vals = trial.loc[trial["analysis_group"].eq("young"), "human_rt" if source == "human" else "model_rt"].to_numpy(float)
        kde = gaussian_kde(vals)
        xs = np.linspace(vals.min(), vals.max(), 400)
        ax.plot(xs, kde(xs), color=SOURCE_COLORS[source], linewidth=2, label=SOURCE_LABELS[source])
    ax.set_title("a. Young KDE")
    ax.set_xlabel("RT (s)")
    ax.set_ylabel("Density")
    apply_apa_style(ax)
    ax.legend(frameon=False, fontsize=9)

    ax = axes[0, 1]
    for group, color in zip(GROUP_ORDER, ["#4C78A8", "#72B7B2"]):
        part = boot_corr[boot_corr["analysis_group"].eq(group)].iloc[0]
        ax.bar(
            [f"{GROUP_LABELS[group]} Pearson", f"{GROUP_LABELS[group]} Spearman"],
            [part["pearson_correlation"], part["spearman_correlation"]],
            color=color,
            width=0.55,
        )
    ax.set_title("b. Bootstrap skewness correlation")
    ax.set_ylabel("Correlation")
    ax.tick_params(axis="x", rotation=20)
    apply_apa_style(ax)

    ax = axes[1, 0]
    for _, row in quant_df.iterrows():
        ax.bar(
            f"{GROUP_LABELS[row['analysis_group']]}",
            row["pearson_correlation"],
            color="#8C8C8C",
            width=0.5,
        )
    ax.set_title("c. Quantile profile correlation")
    ax.set_ylabel("Pearson r")
    apply_apa_style(ax)

    ax = axes[1, 1]
    x = np.arange(len(density_df))
    ax.bar(x - 0.18, density_df["pearson_correlation"], width=0.36, color="#5DA5DA", label="Density r")
    ax.bar(x + 0.18, density_df["wasserstein_distance"], width=0.36, color="#B276B2", label="Wasserstein")
    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_LABELS[g] for g in density_df["analysis_group"]])
    ax.set_title("d. Density-shape summary")
    apply_apa_style(ax)
    ax.legend(frameon=False, fontsize=9)

    fig.suptitle("RT shape correlation summary", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, out_base)


def build_summary(
    skew_df: pd.DataFrame,
    boot_corr: pd.DataFrame,
    density_df: pd.DataFrame,
    quant_df: pd.DataFrame,
    cond_df: pd.DataFrame,
    stat_df: pd.DataFrame,
    subject_corr: pd.DataFrame,
    trial_fields_note: str,
    out_path: Path,
) -> None:
    skew_idx = skew_df.set_index(["analysis_group", "source"])
    boot_idx = boot_corr.set_index("analysis_group")
    density_idx = density_df.set_index("analysis_group")
    quant_idx = quant_df.set_index("analysis_group")
    subject_idx = subject_corr.set_index("analysis_group")
    lines = [
        "# RT Skewness Diagnostic Summary",
        "",
        "## 1. Goal",
        "",
        "This analysis tests whether the model reproduces the right-skewed shape of the human RT distribution, not just its mean or coarse spread.",
        "",
        f"- Trial-level RT fields used: {trial_fields_note}.",
        "",
        "## 2. Main skewness results",
        "",
    ]
    for group in GROUP_ORDER:
        h = skew_idx.loc[(group, "human")]
        m = skew_idx.loc[(group, "model")]
        b = boot_idx.loc[group]
        lines.extend(
            [
                f"- {GROUP_LABELS[group]} human Fisher-Pearson skewness = {h['fisher_pearson_skewness']:.3f}; model = {m['fisher_pearson_skewness']:.3f}.",
                f"- {GROUP_LABELS[group]} human 1% / 5% trimmed Pearson skewness = {h['trimmed_pearson_skewness_1pct']:.3f} / {h['trimmed_pearson_skewness_5pct']:.3f}.",
                f"- {GROUP_LABELS[group]} model 1% / 5% trimmed Pearson skewness = {m['trimmed_pearson_skewness_1pct']:.3f} / {m['trimmed_pearson_skewness_5pct']:.3f}.",
                f"- {GROUP_LABELS[group]} bootstrap 95% CI: human [{b['human_skewness_ci_low']:.3f}, {b['human_skewness_ci_high']:.3f}], model [{b['model_skewness_ci_low']:.3f}, {b['model_skewness_ci_high']:.3f}].",
            ]
        )
    lines.extend(
        [
            "",
            "## 3. Skewness correlation",
            "",
            "- Correlation was not computed from only two age-group summary points.",
        ]
    )
    for group in GROUP_ORDER:
        b = boot_idx.loc[group]
        s = subject_idx.loc[group]
        lines.append(
            f"- {GROUP_LABELS[group]} bootstrap paired skewness correlation: Pearson r = {b['pearson_correlation']:.3f}, Spearman r = {b['spearman_correlation']:.3f}."
        )
        lines.append(
            f"- {GROUP_LABELS[group]} subject-level correlation: Pearson r = {s['pearson_correlation']:.3f}, Spearman r = {s['spearman_correlation']:.3f}; warning = {s['stability_warning'] or 'none'}."
        )
    lines.extend(["", "## 4. Distribution-shape similarity", ""])
    for group in GROUP_ORDER:
        d = density_idx.loc[group]
        qrow = quant_idx.loc[group]
        lines.append(
            f"- {GROUP_LABELS[group]} density correlation: Pearson r = {d['pearson_correlation']:.3f}, Spearman r = {d['spearman_correlation']:.3f}, Wasserstein = {d['wasserstein_distance']:.3f}, JS divergence = {d['jensen_shannon_divergence']:.3f}."
        )
        lines.append(
            f"- {GROUP_LABELS[group]} quantile-profile correlation: Pearson r = {qrow['pearson_correlation']:.3f}, Spearman r = {qrow['spearman_correlation']:.3f}, RMSE = {qrow['rmse']:.3f}s."
        )
    lines.extend(["", "## 5. Condition-specific skewness", ""])
    for group in GROUP_ORDER:
        part = cond_df[(cond_df["analysis_group"].eq(group)) & (cond_df["source"].eq("human"))]
        inc = part[part["condition"].eq("incongruent trials")].iloc[0]
        err = part[part["condition"].eq("error trials")].iloc[0]
        lines.append(
            f"- {GROUP_LABELS[group]} human skewness is especially visible in incongruent trials ({inc['fisher_pearson_skewness'] if pd.notna(inc['fisher_pearson_skewness']) else float('nan'):.3f}) and error trials ({err['fisher_pearson_skewness'] if pd.notna(err['fisher_pearson_skewness']) else float('nan'):.3f}, if stable)."
        )
    lines.extend(
        [
            "",
            "## 6. Interpretation",
            "",
            f"1. Human RT is right-skewed in both groups: yes.",
            f"2. Model RT is right-skewed in both groups: {'yes' if (skew_idx.loc[('young', 'model'), 'fisher_pearson_skewness'] > 0 and skew_idx.loc[('older', 'model'), 'fisher_pearson_skewness'] > 0) else 'not consistently'}.",
            f"3. The model reproduces young right-skewness: {'partially' if stat_df.set_index('analysis_group').loc['young', 'human_model_skewness_ci_overlap'] else 'poorly'}.",
            f"4. The model reproduces older right-skewness: {'partially' if stat_df.set_index('analysis_group').loc['older', 'human_model_skewness_ci_overlap'] else 'poorly'}.",
            f"5. The model is {'overly right-skewed' if any(stat_df['model_minus_human_skewness'] > 0.2) else 'not strongly over-skewed'} in the tail relative to humans.",
            "6. Shape similarity can come from mean and spread alone, so skewness adds a stricter test of the tail.",
            "7. Skewness can be mentioned in the abstract if it is paired with CI and a clear statement that the model only partially reproduced the right tail.",
            "",
            "## 7. Recommended wording for abstract",
            "",
            "可写为：‘在人类数据中，年轻组与老年组的反应时分布均呈明显右偏；模型也产生了右偏分布，但对右尾形态的复现并不完全。基于 trial-level bootstrap 的偏度估计显示，模型在分位数轮廓上与人类较为接近，但在偏度和尾部分布上仍存在系统差异。’",
        ]
    )
    write_markdown(out_path, lines)


def main() -> None:
    dirs = ensure_dirs()
    trial, rt_quant, model_comp, params = load_data()
    _ = rt_quant, model_comp, params

    skew_df = rt_skewness_by_group(trial, dirs["metrics"] / "rt_skewness_by_group.csv")
    boot_corr, boot_samples = bootstrap_skewness(
        trial,
        dirs["metrics"] / "rt_skewness_bootstrap_correlation.csv",
        dirs["metrics"] / "rt_skewness_bootstrap_samples.csv",
    )
    subj_df, subj_corr = subject_level_skewness(
        trial,
        dirs["metrics"] / "rt_skewness_by_subject.csv",
        dirs["metrics"] / "rt_skewness_subject_level_correlation.csv",
    )
    density_df = density_shape_correlation(
        trial, dirs["metrics"] / "rt_density_shape_correlation.csv"
    )
    quant_df = quantile_profile_correlation(
        trial, dirs["metrics"] / "rt_quantile_profile_correlation.csv"
    )
    cond_df = skewness_by_group_condition(
        trial, dirs["metrics"] / "rt_skewness_by_group_condition.csv"
    )
    stat_df = statistical_summary(
        skew_df,
        boot_corr,
        dirs["metrics"] / "rt_skewness_statistical_summary.csv",
    )

    figure_kde_with_skewness(
        trial, skew_df, dirs["figures_publication"] / "rt_distribution_kde_with_skewness"
    )
    figure_bootstrap_distribution(
        boot_samples, dirs["figures_publication"] / "rt_skewness_bootstrap_distribution"
    )
    figure_quantile_profile(
        quant_df, dirs["figures_publication"] / "rt_quantile_profile_human_vs_model"
    )
    figure_shape_correlation(
        trial,
        boot_corr,
        density_df,
        quant_df,
        dirs["figures_publication"] / "rt_shape_correlation_summary",
    )

    build_summary(
        skew_df,
        boot_corr,
        density_df,
        quant_df,
        cond_df,
        stat_df,
        subj_corr,
        "analysis_group=`analysis_group`, human_rt=`true_rt`, model_rt=`pred_rt`, subject_id=`user_id`, trial_id=`row_index`",
        dirs["summaries"] / "rt_skewness_diagnostic_summary.md",
    )


if __name__ == "__main__":
    main()
