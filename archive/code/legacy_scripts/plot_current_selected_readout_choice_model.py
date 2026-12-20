#!/usr/bin/env python3
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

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
RESULT_DIR = BASE_DIR / "readout_choice_uncertainty_mechanism_comparison"
OUT_DIR = RESULT_DIR / "visualization_current_selected_model"

GROUPS = ["young_20_29", "older_80_89"]
GROUP_LABEL = {"young_20_29": "Young 20-29", "older_80_89": "Older 80-89"}
CONDITIONS = ["congruent", "incongruent"]
COND_LABEL = {"congruent": "Congruent", "incongruent": "Incongruent"}
MODEL_LABEL = {
    "M0_deterministic": "Deterministic",
    "M1_time_only": "Time-only",
    "M2_gap_only": "Gap-only",
    "M3_time_gap": "Time+gap",
}
COLORS = {
    "human": "#000000",
    "model": "#0072B2",
    "M0_deterministic": "#999999",
    "M1_time_only": "#56B4E9",
    "M2_gap_only": "#009E73",
    "M3_time_gap": "#D55E00",
    "shared": "#8DA0CB",
    "age_specific": "#D55E00",
}
SEED0 = 20260601
N_SEEDS = 50
RT_BINS = 5


def ensure_dirs() -> Dict[str, Path]:
    dirs = {
        "root": OUT_DIR,
        "pdf": OUT_DIR / "pdf",
        "png": OUT_DIR / "png",
        "svg": OUT_DIR / "svg",
        "tables": OUT_DIR / "tables",
        "logs": OUT_DIR / "logs",
        "summary": OUT_DIR / "summary",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def read_csv(path: Path, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame()
    return pd.read_csv(path)


def write_text(path: Path, text: str) -> None:
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def safe_mean(x: Iterable[float] | np.ndarray) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else math.nan


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="in", labelsize=9)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6)


def save_all(fig: plt.Figure, name: str, dirs: Dict[str, Path], made: List[str]) -> None:
    fig.tight_layout()
    for ext in ["pdf", "png", "svg"]:
        path = dirs[ext] / f"{name}.{ext}"
        fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
        made.append(str(path))
    plt.close(fig)


def selected_age_specific_params(ranking: pd.DataFrame) -> Tuple[str, Dict[str, Dict[str, float]], float]:
    best = ranking.iloc[0]
    if best["param_mode"] != "age_specific":
        raise RuntimeError("Top ranking row is not age-specific; script expects current best model to be age-specific.")
    model = str(best["model"])
    params: Dict[str, Dict[str, float]] = {}
    for group in GROUPS:
        params[group] = {
            "sigma_base": float(best[f"{group}_sigma_base"]),
            "sigma_time": float(best[f"{group}_sigma_time"]),
            "sigma_gap": float(best[f"{group}_sigma_gap"]),
            "gap_scale": float(best[f"{group}_gap_scale"]),
        }
    return model, params, float(best["composite_score"])


def load_trial_data() -> pd.DataFrame:
    states = read_csv(BASE_DIR / "congruent_ww_dynamics_diagnostic/metrics/threshold_lowering_counterfactual_trial_level.csv")
    states = states[states["threshold_factor"].eq(1.0)].copy()
    states["trial_id"] = states["trial_id"].astype(int)
    states["congruency"] = states["congruency"].map({0: "congruent", 1: "incongruent"}).fillna(states["congruency"].astype(str))

    trial = read_csv(BASE_DIR / "fitting/representative_trial_level_predictions.csv")
    trial = trial[
        [
            "row_index",
            "analysis_group",
            "target_label",
            "flanker_label",
            "response_label",
            "human_correct",
            "true_rt",
            "congruency",
        ]
    ].rename(columns={"row_index": "trial_id"})
    trial["trial_id"] = trial["trial_id"].astype(int)
    trial["congruency"] = trial["congruency"].map({0: "congruent", 1: "incongruent"}).fillna(trial["congruency"].astype(str))

    df = states.merge(trial, on=["trial_id", "analysis_group", "target_label", "congruency"], how="left")
    if df[["human_correct", "true_rt"]].isna().any().any():
        raise RuntimeError("Could not attach human RT/correctness to all readout rows.")
    df["human_correct"] = df["human_correct"].astype(bool)
    df["gap_at_readout"] = df["gap_at_readout"].clip(lower=0)
    return df


def simulate_current_model(df: pd.DataFrame, params: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    rows = []
    for group in GROUPS:
        part = df[df["analysis_group"].eq(group)].copy()
        states = part[["s0_at_readout", "s1_at_readout", "s2_at_readout", "s3_at_readout"]].to_numpy(float)
        target = part["target_label"].to_numpy(int)
        readout_time = part["readout_time"].to_numpy(float)
        max_time = max(float(np.nanmax(readout_time)), 1e-9)
        earlyness = 1.0 - readout_time / max_time
        p = params[group]
        sigma = (
            p["sigma_base"]
            + p["sigma_time"] * earlyness
            + p["sigma_gap"] * np.exp(-part["gap_at_readout"].to_numpy(float) / max(p["gap_scale"], 1e-9))
        )
        for seed_id in range(N_SEEDS):
            seed = SEED0 + seed_id + (0 if group == GROUPS[0] else 500000)
            rng = np.random.default_rng(seed)
            noisy = states + rng.normal(0.0, sigma[:, None], size=states.shape)
            choice = noisy.argmax(axis=1)
            out = part[
                [
                    "trial_id",
                    "analysis_group",
                    "congruency",
                    "model_rt",
                    "true_rt",
                    "human_correct",
                    "target_label",
                    "gap_at_readout",
                ]
            ].copy()
            out["seed_id"] = seed_id
            out["model_choice"] = choice
            out["model_correct"] = choice == target
            rows.append(out)
    return pd.concat(rows, ignore_index=True)


def condition_rt_bins(trial_current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group in GROUPS:
        group_df = trial_current[trial_current["analysis_group"].eq(group)]
        human_once = group_df[group_df["seed_id"].eq(0)].copy()
        for cond in CONDITIONS:
            h = human_once[human_once["congruency"].eq(cond)].copy()
            order = np.argsort(h["true_rt"].to_numpy(float), kind="mergesort")
            for bin_id, idx in enumerate(np.array_split(order, RT_BINS), start=1):
                sub = h.iloc[idx]
                rows.append(
                    {
                        "source": "human",
                        "analysis_group": group,
                        "congruency": cond,
                        "rt_bin": bin_id,
                        "mean_rt": safe_mean(sub["true_rt"].to_numpy(float)),
                        "error_rate": safe_mean((~sub["human_correct"].to_numpy(bool)).astype(float)),
                        "n_trials": int(len(sub)),
                    }
                )
            for seed_id, seed_df in group_df[group_df["congruency"].eq(cond)].groupby("seed_id"):
                order = np.argsort(seed_df["model_rt"].to_numpy(float), kind="mergesort")
                for bin_id, idx in enumerate(np.array_split(order, RT_BINS), start=1):
                    sub = seed_df.iloc[idx]
                    rows.append(
                        {
                            "source": "current_model",
                            "analysis_group": group,
                            "congruency": cond,
                            "rt_bin": bin_id,
                            "mean_rt": safe_mean(sub["model_rt"].to_numpy(float)),
                            "error_rate": safe_mean((~sub["model_correct"].to_numpy(bool)).astype(float)),
                            "n_trials": int(len(sub)),
                            "seed_id": int(seed_id),
                        }
                    )
    table = pd.DataFrame(rows)
    model = table[table["source"].eq("current_model")]
    agg = (
        model.groupby(["source", "analysis_group", "congruency", "rt_bin"], as_index=False)
        .agg(mean_rt=("mean_rt", "mean"), error_rate=("error_rate", "mean"), error_rate_ci_low=("error_rate", lambda x: np.quantile(x, 0.025)), error_rate_ci_high=("error_rate", lambda x: np.quantile(x, 0.975)), n_trials=("n_trials", "mean"))
    )
    human = table[table["source"].eq("human")].copy()
    human["error_rate_ci_low"] = np.nan
    human["error_rate_ci_high"] = np.nan
    return pd.concat([human[agg.columns], agg], ignore_index=True)


def select_summary_rows(selected: pd.DataFrame) -> pd.DataFrame:
    return selected[(selected["selected_param_mode"].eq("best_age_specific")) & (selected["model"].eq("M3_time_gap"))].copy()


def plot_overview(current: pd.DataFrame, ranking: pd.DataFrame, dirs: Dict[str, Path], made: List[str]) -> None:
    metrics = [
        ("overall_accuracy", "Overall accuracy"),
        ("congruent_error_rate", "Congruent error rate"),
        ("incongruent_error_rate", "Incongruent error rate"),
        ("congruent_error_rt_minus_correct_rt", "Congruent error RT - correct RT (s)"),
        ("incongruent_error_rt_minus_correct_rt", "Incongruent error RT - correct RT (s)"),
        ("composite_score", "Composite score"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    score = float(ranking.iloc[0]["composite_score"])
    for ax, (metric, label) in zip(axes.flat, metrics):
        vals = []
        labs = []
        colors = []
        for group in GROUPS:
            r = current[current["analysis_group"].eq(group)].iloc[0]
            if metric == "composite_score":
                vals.extend([np.nan, score])
            else:
                vals.extend([r[f"human_{metric}_mean"], r[f"{metric}_mean"]])
            labs.extend([f"{GROUP_LABEL[group]}\nHuman", f"{GROUP_LABEL[group]}\nModel"])
            colors.extend([COLORS["human"], COLORS["model"]])
        ax.axhline(0, color="black", linewidth=0.7) if "RT - correct" in label else None
        ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_title(label, fontsize=10)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labs, fontsize=7)
        style_ax(ax)
    fig.suptitle("Current selected model: M3 time+gap, age-specific", fontsize=13, fontweight="bold")
    save_all(fig, "fig1_current_model_overview", dirs, made)


def plot_error_rate_by_rt_bin(rtbin: pd.DataFrame, dirs: Dict[str, Path], made: List[str]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.6), sharex=True, sharey=False)
    for ax, group, cond in zip(axes.flat, [GROUPS[0], GROUPS[0], GROUPS[1], GROUPS[1]], ["congruent", "incongruent", "congruent", "incongruent"]):
        h = rtbin[(rtbin["source"].eq("human")) & (rtbin["analysis_group"].eq(group)) & (rtbin["congruency"].eq(cond))]
        m = rtbin[(rtbin["source"].eq("current_model")) & (rtbin["analysis_group"].eq(group)) & (rtbin["congruency"].eq(cond))]
        ax.plot(h["rt_bin"], h["error_rate"], marker="o", color=COLORS["human"], linewidth=1.8, label="Human")
        ax.plot(m["rt_bin"], m["error_rate"], marker="s", color=COLORS["model"], linewidth=1.8, label="Current model")
        if m["error_rate_ci_low"].notna().any():
            ax.fill_between(m["rt_bin"].to_numpy(float), m["error_rate_ci_low"].to_numpy(float), m["error_rate_ci_high"].to_numpy(float), color=COLORS["model"], alpha=0.15, linewidth=0)
        ax.set_title(f"{GROUP_LABEL[group]} - {COND_LABEL[cond]}", fontsize=10)
        ax.set_xlabel("RT bin (fast to slow)", fontsize=9)
        ax.set_ylabel("Error rate (proportion)", fontsize=9)
        ax.legend(frameon=False, fontsize=8)
        style_ax(ax)
    save_all(fig, "fig2_error_rate_by_rt_bin_current_model", dirs, made)


def plot_congruency_diagnostics(current: pd.DataFrame, selected: pd.DataFrame, dirs: Dict[str, Path], made: List[str]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.3))
    metrics = [
        ("congruent_error_rate", "Congruent error rate"),
        ("incongruent_error_rate", "Incongruent error rate"),
        ("congruent_error_rt_minus_correct_rt", "Congruent error RT - correct RT (s)"),
        ("incongruent_error_rt_minus_correct_rt", "Incongruent error RT - correct RT (s)"),
    ]
    for ax, (metric, title) in zip(axes.flat, metrics):
        vals, labels, colors = [], [], []
        for group in GROUPS:
            r = current[current["analysis_group"].eq(group)].iloc[0]
            vals.extend([r[f"human_{metric}_mean"], r[f"{metric}_mean"]])
            labels.extend([f"{GROUP_LABEL[group]}\nHuman", f"{GROUP_LABEL[group]}\nModel"])
            colors.extend([COLORS["human"], COLORS["model"]])
        ax.axhline(0, color="black", linewidth=0.7) if "RT - correct" in title else None
        ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=7)
        style_ax(ax)
    save_all(fig, "fig3_congruency_error_diagnostics_current_model", dirs, made)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0))
    comp_metrics = [
        ("congruent_error_rate", "Congruent error rate deviation"),
        ("incongruent_error_rate", "Incongruent error rate deviation"),
        ("congruent_error_rt_minus_correct_rt", "Congruent fast-error mismatch"),
    ]
    shared = selected[selected["selected_param_mode"].eq("best_shared")].copy()
    for ax, (metric, title) in zip(axes, comp_metrics):
        vals, labels, colors = [], [], []
        for model in ["M0_deterministic", "M1_time_only", "M2_gap_only", "M3_time_gap"]:
            rows = shared[shared["model"].eq(model)]
            if rows.empty:
                continue
            diffs = []
            for _, r in rows.iterrows():
                human = r[f"human_{metric}_mean"]
                model_val = r[f"{metric}_mean"]
                diffs.append(abs(model_val - human) if np.isfinite(model_val) and np.isfinite(human) else np.nan)
            vals.append(safe_mean(diffs))
            labels.append(MODEL_LABEL[model])
            colors.append(COLORS[model])
        ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        style_ax(ax)
    save_all(fig, "fig3b_mechanism_comparison_on_error_diagnostics", dirs, made)


def ecdf(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    values = np.sort(values[np.isfinite(values)])
    y = np.arange(1, len(values) + 1) / max(len(values), 1)
    return values, y


def plot_rt_distribution(trial_current: pd.DataFrame, dirs: Dict[str, Path], made: List[str]) -> None:
    once = trial_current[trial_current["seed_id"].eq(0)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, group in zip(axes, GROUPS):
        part = once[once["analysis_group"].eq(group)]
        xh, yh = ecdf(part["true_rt"].to_numpy(float))
        xm, ym = ecdf(part["model_rt"].to_numpy(float))
        ax.plot(xh, yh, color=COLORS["human"], linewidth=1.8, label="Human")
        ax.plot(xm, ym, color=COLORS["model"], linewidth=1.8, label="Current model")
        ax.set_title(GROUP_LABEL[group], fontsize=10)
        ax.set_xlabel("RT (s)", fontsize=9)
        ax.set_ylabel("Cumulative proportion", fontsize=9)
        ax.legend(frameon=False, fontsize=8)
        style_ax(ax)
    save_all(fig, "fig4_rt_distribution_current_model", dirs, made)

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharey=True)
    for ax, group, source in zip(axes.flat, [GROUPS[0], GROUPS[0], GROUPS[1], GROUPS[1]], ["human", "model", "human", "model"]):
        part = once[once["analysis_group"].eq(group)]
        if source == "human":
            ok = part["human_correct"].to_numpy(bool)
            rt = part["true_rt"].to_numpy(float)
            title_source = "Human"
        else:
            ok = part["model_correct"].to_numpy(bool)
            rt = part["model_rt"].to_numpy(float)
            title_source = "Current model"
        for flag, label, color in [(True, "Correct", "#0072B2"), (False, "Error", "#D55E00")]:
            x, y = ecdf(rt[ok == flag])
            ax.plot(x, y, linewidth=1.7, label=label, color=color)
        ax.set_title(f"{GROUP_LABEL[group]} - {title_source}", fontsize=10)
        ax.set_xlabel("RT (s)", fontsize=9)
        ax.set_ylabel("Cumulative proportion", fontsize=9)
        ax.legend(frameon=False, fontsize=8)
        style_ax(ax)
    save_all(fig, "fig4b_rt_distribution_by_accuracy_current_model", dirs, made)


def plot_mechanism_context(ranking: pd.DataFrame, selected: pd.DataFrame, dirs: Dict[str, Path], made: List[str]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4))
    shared = ranking[ranking["param_mode"].eq("shared")].copy()
    metrics = [
        ("composite_score", "Composite score", False),
        ("young_20_29_congruent_error_rate", "Young congruent error rate", True),
        ("older_80_89_congruent_error_rate", "Older congruent error rate", True),
        ("young_20_29_incongruent_error_rt_minus_correct_rt", "Young incongruent fast-error indicator", False),
    ]
    for ax, (col, title, add_human) in zip(axes.flat, metrics):
        vals, labels, colors = [], [], []
        for model in ["M0_deterministic", "M1_time_only", "M2_gap_only", "M3_time_gap"]:
            r = shared[shared["model"].eq(model)].head(1)
            vals.append(float(r.iloc[0][col]) if not r.empty else math.nan)
            labels.append(MODEL_LABEL[model])
            colors.append(COLORS[model])
        ax.axhline(0, color="black", linewidth=0.7)
        ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.5)
        if add_human:
            human_col = col.replace("_congruent_error_rate", "_human_congruent_error_rate")
            h = float(shared[shared["model"].eq("M3_time_gap")].head(1).iloc[0][human_col])
            ax.axhline(h, color="black", linestyle="--", linewidth=1.0, label="Human")
            ax.legend(frameon=False, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        style_ax(ax)
    save_all(fig, "fig5_mechanism_comparison_current_model_context", dirs, made)


def plot_robustness(boot: pd.DataFrame, split: pd.DataFrame, dirs: Dict[str, Path], made: List[str]) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    cur = boot[(boot["model"].eq("M3_time_gap")) & (boot["param_mode"].eq("shared")) & (boot["metric"].isin(["congruent_error_rate", "congruent_error_rt_minus_correct_rt", "incongruent_error_rt_minus_correct_rt", "target_recovery_before_readout_correct_minus_error"]))]
    labels, vals, lows, highs, colors = [], [], [], [], []
    for _, r in cur.iterrows():
        labels.append(f"{GROUP_LABEL[r['analysis_group']]}\n{r['metric'].replace('_', ' ')}")
        vals.append(float(r["mean"]))
        lows.append(float(r["ci_low"]) if np.isfinite(r["ci_low"]) else float(r["mean"]))
        highs.append(float(r["ci_high"]) if np.isfinite(r["ci_high"]) else float(r["mean"]))
        colors.append(COLORS["M3_time_gap"])
    x = np.arange(len(vals))
    ax.axhline(0, color="black", linewidth=0.7)
    ax.errorbar(x, vals, yerr=[np.asarray(vals) - np.asarray(lows), np.asarray(highs) - np.asarray(vals)], fmt="o", color=COLORS["M3_time_gap"], ecolor=COLORS["M3_time_gap"], capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("Metric value", fontsize=9)
    ax.set_title("Bootstrap / seed-level intervals for current mechanism family", fontsize=10)
    style_ax(ax)
    save_all(fig, "fig6b_bootstrap_ci_current_model", dirs, made)

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    m3 = split[split["model"].eq("M3_time_gap")]
    if not m3.empty:
        for group, marker in zip(GROUPS, ["o", "s"]):
            part = m3[m3["analysis_group"].eq(group)]
            ax.plot(part["split_id"], part["selected_congruent_error_rate"], marker=marker, linewidth=1.5, label=GROUP_LABEL[group])
            ax.axhline(float(part["human_congruent_error_rate"].iloc[0]), linestyle="--", linewidth=1.0, color="black")
    ax.set_xlabel("Split", fontsize=9)
    ax.set_ylabel("Congruent error rate", fontsize=9)
    ax.set_title("Split validation check: selected M3 parameters", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    save_all(fig, "fig6_split_validation_current_model", dirs, made)


def plot_target_recovery(current: pd.DataFrame, dirs: Dict[str, Path], made: List[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=True)
    for ax, group in zip(axes, GROUPS):
        r = current[current["analysis_group"].eq(group)].iloc[0]
        vals = [r["target_recovery_before_readout_correct_mean"], r["target_recovery_before_readout_error_mean"], r["target_recovery_before_readout_correct_minus_error_mean"]]
        labels = ["Correct", "Error", "Correct - error"]
        ax.axhline(0, color="black", linewidth=0.7)
        ax.bar(range(len(vals)), vals, color=["#0072B2", "#D55E00", "#009E73"], edgecolor="black", linewidth=0.5)
        ax.set_title(GROUP_LABEL[group], fontsize=10)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Target recovered before readout", fontsize=9)
        style_ax(ax)
    save_all(fig, "fig7_target_recovery_and_dynamics_current_model", dirs, made)


def make_selection_summary(ranking: pd.DataFrame, selected: pd.DataFrame, data_files: List[str]) -> str:
    best = ranking.iloc[0]
    lines = [
        "# Current Selected Model for Visualization",
        "",
        "## Selected model",
        "",
        "- Main display model: M3_time_gap, age-specific parameters.",
        f"- Ranking position: 1 of {len(ranking)} rows.",
        f"- Composite score: {best['composite_score']:.4f}.",
        "- Parameterization:",
    ]
    for group in GROUPS:
        lines.append(
            f"  - {group}: sigma_base={best[f'{group}_sigma_base']}, sigma_time={best[f'{group}_sigma_time']}, "
            f"sigma_gap={best[f'{group}_sigma_gap']}, gap_scale={best[f'{group}_gap_scale']}"
        )
    shared = ranking[ranking["param_mode"].eq("shared")]
    lines.extend(
        [
            "",
            "## Why this model",
            "",
            "- It is the top-ranked current readout/choice noise model.",
            "- It is the only selected configuration that brings older congruent errors close to the human level while also preserving fast-error patterns.",
            "- Shared M3 is useful as a comparison, but it still produces too few older congruent errors.",
            "",
            "## Advantage over alternatives",
            "",
        ]
    )
    for model in ["M0_deterministic", "M1_time_only", "M2_gap_only", "M3_time_gap"]:
        row = shared[shared["model"].eq(model)].head(1)
        if not row.empty:
            lines.append(f"- {MODEL_LABEL[model]} shared score: {float(row.iloc[0]['composite_score']):.4f}.")
    lines.extend(["", "## Data files available for plotting", ""])
    lines.extend([f"- {path}" for path in data_files])
    return "\n".join(lines)


def make_visual_summary(made: List[str], warnings: List[str], current: pd.DataFrame, ranking: pd.DataFrame) -> str:
    best = ranking.iloc[0]
    young = current[current["analysis_group"].eq("young_20_29")].iloc[0]
    older = current[current["analysis_group"].eq("older_80_89")].iloc[0]
    lines = [
        "# Current Selected Model Visualization Summary",
        "",
        "## Model shown",
        "",
        "The main model shown is M3_time_gap with age-specific parameters. It is the top-ranked current readout/choice noise model.",
        "",
        "## Input files",
        "",
        "- metrics/readout_choice_model_ranking.csv",
        "- metrics/readout_choice_model_selected_summary.csv",
        "- metrics/readout_choice_model_bootstrap_ci.csv",
        "- metrics/readout_choice_model_split_validation.csv",
        "- metrics/human_reference_rt_error_metrics.csv",
        "- fitting/representative_trial_level_predictions.csv",
        "- congruent_ww_dynamics_diagnostic/metrics/threshold_lowering_counterfactual_trial_level.csv",
        "",
        "## Figures generated",
        "",
        "- Figure 1: current model overview against human.",
        "- Figure 2: error rate by RT bin, split by group and congruency.",
        "- Figure 3: congruent and incongruent error diagnostics.",
        "- Figure 3b: deterministic/time-only/gap-only/time+gap mechanism context.",
        "- Figure 4: RT distribution ECDF for human and current model.",
        "- Figure 4b: RT distribution by correct/error.",
        "- Figure 5: mechanism comparison context.",
        "- Figure 6: split validation check.",
        "- Figure 6b: bootstrap/seed-level intervals.",
        "- Figure 7: target recovery preservation.",
        "",
        "## What looks good",
        "",
        f"- Young congruent error rate is close to human: model {young['congruent_error_rate_mean']:.4f}, human {young['human_congruent_error_rate_mean']:.4f}.",
        f"- Older congruent error rate is close under age-specific M3: model {older['congruent_error_rate_mean']:.4f}, human {older['human_congruent_error_rate_mean']:.4f}.",
        f"- Congruent errors are fast in both groups: young {young['congruent_error_rt_minus_correct_rt_mean']:.4f}s, older {older['congruent_error_rt_minus_correct_rt_mean']:.4f}s.",
        f"- Incongruent fast-error pattern is preserved: young {young['incongruent_error_rt_minus_correct_rt_mean']:.4f}s, older {older['incongruent_error_rt_minus_correct_rt_mean']:.4f}s.",
        f"- Target recovery preservation is positive in both groups: young {young['target_recovery_before_readout_correct_minus_error_mean']:.4f}, older {older['target_recovery_before_readout_correct_minus_error_mean']:.4f}.",
        "",
        "## Remaining problems",
        "",
        f"- Overall model accuracy remains far below human: young model {young['overall_accuracy_mean']:.4f} vs human {young['human_overall_accuracy_mean']:.4f}; older model {older['overall_accuracy_mean']:.4f} vs human {older['human_overall_accuracy_mean']:.4f}.",
        f"- Incongruent error rate is still much too high: young model {young['incongruent_error_rate_mean']:.4f} vs human {young['human_incongruent_error_rate_mean']:.4f}; older model {older['incongruent_error_rate_mean']:.4f} vs human {older['human_incongruent_error_rate_mean']:.4f}.",
        "- The RT distribution is not changed by readout-choice noise, so good RT preservation here means the choice-noise step did not disrupt the existing RT timing, not that it solved all RT-fit issues.",
        "",
        "## Direct answers",
        "",
        "- It successfully produces congruent errors under the age-specific M3 setting.",
        "- The congruent error RT difference is negative, supporting a fast-error pattern; Figure 2 gives the bin-level check.",
        "- The incongruent fast-error pattern is preserved.",
        "- The RT distribution is not directly altered by this noise mechanism.",
        "- Overall accuracy is not close to human.",
        "- Incongruent error rate remains too high.",
        "- Older is much closer under age-specific M3 than under shared M3.",
        "- These results support time+gap readout-choice uncertainty as an explanatory candidate, but still exploratory.",
        "",
        "## More formal conclusions",
        "",
        "- Deterministic readout fails to produce congruent errors.",
        "- Time+gap readout-choice uncertainty can produce human-like congruent errors and fast congruent errors in the representative subset.",
        "- The mechanism preserves target recovery and does not change RT timing.",
        "",
        "## Cautious / exploratory conclusions",
        "",
        "- The age-specific result suggests older group may require stronger readout-choice uncertainty, but this is not proof that older adults have more noise.",
        "- The model still has major accuracy and incongruent error-rate mismatches.",
        "- The current result should be validated on larger samples or more age groups before strong claims.",
        "",
        "## Recommended 3-5 figures for advisor",
        "",
        "1. Figure 2: error rate by RT bin.",
        "2. Figure 1: current model overview.",
        "3. Figure 3: congruent/incongruent error diagnostics.",
        "4. Figure 5: mechanism comparison context.",
        "5. Figure 7: target recovery preservation.",
        "",
        "## Warnings / unavailable plots",
        "",
    ]
    lines.extend([f"- {w}" for w in warnings] if warnings else ["- None."])
    lines.extend(["", "## Files written", ""])
    lines.extend([f"- {p}" for p in made])
    return "\n".join(lines)


def main() -> None:
    dirs = ensure_dirs()
    warnings: List[str] = []
    made: List[str] = []

    metrics_dir = RESULT_DIR / "metrics"
    data_files = [str(p.relative_to(RESULT_DIR)) for p in sorted(metrics_dir.glob("*.csv"))]
    ranking = read_csv(metrics_dir / "readout_choice_model_ranking.csv")
    selected = read_csv(metrics_dir / "readout_choice_model_selected_summary.csv")
    boot = read_csv(metrics_dir / "readout_choice_model_bootstrap_ci.csv")
    split = read_csv(metrics_dir / "readout_choice_model_split_validation.csv")

    model, params, score = selected_age_specific_params(ranking)
    if model != "M3_time_gap":
        warnings.append(f"Top model was {model}, not M3_time_gap. Figures still use the top model parameters where applicable.")

    current = select_summary_rows(selected)
    if current.empty:
        raise RuntimeError("Could not find best_age_specific M3_time_gap rows in selected summary.")

    trial_data = load_trial_data()
    trial_current = simulate_current_model(trial_data, params)
    rtbin = condition_rt_bins(trial_current)

    current.to_csv(dirs["tables"] / "current_selected_model_summary_table.csv", index=False)
    trial_current[trial_current["seed_id"].eq(0)].to_csv(dirs["tables"] / "current_selected_model_trial_level_seed0.csv", index=False)
    rtbin.to_csv(dirs["tables"] / "current_selected_model_error_rate_by_condition_rt_bin.csv", index=False)

    write_text(dirs["summary"] / "current_selected_model_for_visualization.md", make_selection_summary(ranking, selected, data_files))

    plot_overview(current, ranking, dirs, made)
    plot_error_rate_by_rt_bin(rtbin, dirs, made)
    plot_congruency_diagnostics(current, selected, dirs, made)
    plot_rt_distribution(trial_current, dirs, made)
    plot_mechanism_context(ranking, selected, dirs, made)
    plot_robustness(boot, split, dirs, made)
    plot_target_recovery(current, dirs, made)

    write_text(dirs["summary"] / "current_selected_model_visualization_summary.md", make_visual_summary(made, warnings, current, ranking))
    write_text(
        dirs["logs"] / "plot_current_selected_readout_choice_model_log.txt",
        "\n".join(
            [
                "plot_current_selected_readout_choice_model.py",
                f"Selected model: {model}",
                f"Composite score: {score:.6f}",
                f"Output directory: {OUT_DIR}",
                f"Figures written: {len(made)}",
                "Warnings:",
                *(warnings if warnings else ["None"]),
            ]
        ),
    )


if __name__ == "__main__":
    main()
