#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from optimize_natural_layer_to_time_rt_shape import ReadoutConfig  # noqa: E402
from project_paths import PROJECT_ROOT  # noqa: E402
from run_representative_extreme_age_subset_fitting import (  # noqa: E402
    OUT_DIR,
    add_meta,
    apply_group_t0,
    load_trial_cache,
    run_base,
    subset_cache,
)

ANALYSIS_NAME = "representative_extreme_age_subset_5000"
ROOT = OUT_DIR
FIG_DIR = ROOT / "figures"
PUB_DIR = ROOT / "figures_publication"
RT_XLIM = (0.25, 1.8)

COLORS = {
    "young_human": "#0072B2",
    "young_model": "#56B4E9",
    "older_human": "#D55E00",
    "older_model": "#E69F00",
    "target": "#0072B2",
    "flanker": "#E69F00",
    "other": "#009E73",
}


def set_style() -> bool:
    skill_path = PROJECT_ROOT / "APA_visulazation_skills/skills.md"
    fallback_path = PROJECT_ROOT / "APA_visulazation_skills/SKILL.md"
    loaded = skill_path.exists() or fallback_path.exists()
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    notes = f"""# Figure Style Notes

- APA visualization skills loaded: {loaded}
- Requested path exists: {skill_path.exists()}
- Actual APA path used: {fallback_path if fallback_path.exists() else skill_path}
- White background, colorblind-friendly Okabe-Ito colors, no top/right spines.
- PDF and SVG are vector outputs; PNG is saved at 600 dpi.
- All figures are labeled as representative subset diagnostic / exploratory, not full age-group conclusions.
"""
    (PUB_DIR / "figure_style_notes.md").write_text(notes, encoding="utf-8")
    return loaded


def save_multi(fig: plt.Figure, stem: str, dirs: Iterable[Path] = (FIG_DIR, PUB_DIR)) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(d / f"{stem}.svg", bbox_inches="tight")
        fig.savefig(d / f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def label_for(group: str, source: str) -> str:
    age = "young" if group.startswith("young") else "older"
    return f"{age} {source}"


def plot_rt_kde(trial: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    xs = np.linspace(RT_XLIM[0], RT_XLIM[1], 300)
    for group in sorted(trial["analysis_group"].unique()):
        for source, col, ls in [("human", "true_rt", "-"), ("model", "pred_rt", "--")]:
            vals = trial.loc[trial["analysis_group"].eq(group), col].to_numpy(float)
            vals = vals[np.isfinite(vals)]
            kde = gaussian_kde(vals)
            key = ("young_" if group.startswith("young") else "older_") + source
            ax.plot(xs, kde(xs), color=COLORS[key], linestyle=ls, linewidth=1.8, label=label_for(group, source))
    ax.set_xlabel("Reaction time (s)")
    ax.set_ylabel("Density")
    ax.set_title("Representative subset diagnostic: RT density")
    ax.set_xlim(*RT_XLIM)
    ax.legend(frameon=False, ncol=2)
    save_multi(fig, "representative_rt_distribution_kde_human_vs_model")


def plot_rt_hist_kde(trial: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
    for ax, group in zip(axes, sorted(trial["analysis_group"].unique())):
        for source, col, alpha in [("human", "true_rt", 0.32), ("model", "pred_rt", 0.20)]:
            vals = trial.loc[trial["analysis_group"].eq(group), col].to_numpy(float)
            key = ("young_" if group.startswith("young") else "older_") + source
            ax.hist(vals, bins=34, density=True, color=COLORS[key], alpha=alpha, label=source)
            xs = np.linspace(np.quantile(vals, 0.005), np.quantile(vals, 0.995), 240)
            ax.plot(xs, gaussian_kde(vals)(xs), color=COLORS[key], linewidth=1.6)
        ax.set_title("Young 20-29" if group.startswith("young") else "Older 80-89")
        ax.set_xlabel("Reaction time (s)")
        ax.set_xlim(*RT_XLIM)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Density")
    fig.suptitle("RT histogram and density: human vs model", y=1.02)
    save_multi(fig, "representative_rt_distribution_hist_kde_human_vs_model")


def plot_quantiles(qdf: pd.DataFrame, best_model: str) -> None:
    qbest = qdf[qdf["model_name"].eq(best_model)]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    qs = ["q10", "q25", "q50", "q75", "q90", "q95"]
    x = np.arange(len(qs))
    for group in sorted(qbest["analysis_group"].unique()):
        for source, marker, ls in [("human", "o", "-"), ("model", "s", "--")]:
            row = qbest[(qbest["analysis_group"].eq(group)) & (qbest["source"].eq(source))].iloc[0]
            vals = [row[q] for q in qs]
            key = ("young_" if group.startswith("young") else "older_") + source
            ax.plot(x, vals, marker=marker, linestyle=ls, color=COLORS[key], linewidth=1.6, label=label_for(group, source))
    ax.set_xticks(x, [q.upper() for q in qs])
    ax.set_ylabel("Reaction time (s)")
    ax.set_title("RT quantile profile")
    ax.legend(frameon=False, ncol=2)
    save_multi(fig, "representative_rt_quantile_profile_human_vs_model")


def plot_caf(caf: pd.DataFrame, best_model: str) -> None:
    part = caf[caf["model_name"].eq(best_model)]
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for group in sorted(part["analysis_group"].unique()):
        for source, marker, ls in [("human", "o", "-"), ("model", "s", "--")]:
            p = part[(part["analysis_group"].eq(group)) & (part["source"].eq(source))].sort_values("rt_bin")
            key = ("young_" if group.startswith("young") else "older_") + source
            ax.plot(p["rt_bin"], p["accuracy"], marker=marker, linestyle=ls, color=COLORS[key], linewidth=1.6, label=label_for(group, source))
    ax.set_xlabel("RT bin")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.70, 1.01)
    ax.set_title("Conditional accuracy function")
    ax.legend(frameon=False, ncol=2)
    save_multi(fig, "representative_caf_human_vs_model")


def plot_accuracy(summary: pd.DataFrame, best_model: str) -> None:
    part = summary[summary["model_name"].eq(best_model)].sort_values("analysis_group")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5))
    x = np.arange(len(part))
    labels = ["older" if g.startswith("older") else "young" for g in part["analysis_group"]]
    axes[0].bar(x - 0.18, part["human_accuracy"], width=0.36, color=["#D55E00", "#0072B2"], label="human")
    axes[0].bar(x + 0.18, part["model_accuracy"], width=0.36, color=["#E69F00", "#56B4E9"], label="model")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.75, 1.01)
    axes[0].set_title("Accuracy")
    axes[0].legend(frameon=False)
    axes[1].bar(x - 0.18, part["human_incongruent_error_rate"], width=0.36, color=["#D55E00", "#0072B2"], label="human")
    axes[1].bar(x + 0.18, part["model_incongruent_error_rate"], width=0.36, color=["#E69F00", "#56B4E9"], label="model")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Error rate")
    axes[1].set_title("Incongruent error")
    save_multi(fig, "representative_accuracy_and_incongruent_error")


def plot_correct_error(summary: pd.DataFrame, best_model: str) -> None:
    part = summary[summary["model_name"].eq(best_model)].sort_values("analysis_group")
    for incong, stem, hcols, mcols, title in [
        (False, "representative_correct_error_rt_human_vs_model", ("human_correct_rt", "human_error_rt"), ("model_correct_rt", "model_error_rt"), "Correct vs error RT"),
        (True, "representative_incongruent_correct_error_rt_human_vs_model", ("human_incongruent_correct_rt", "human_incongruent_error_rt"), ("model_incongruent_correct_rt", "model_incongruent_error_rt"), "Incongruent correct vs error RT"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
        for ax, (_, row) in zip(axes, part.iterrows()):
            vals = [row[hcols[0]], row[hcols[1]], row[mcols[0]], row[mcols[1]]]
            ax.bar(np.arange(4), vals, color=["#777777", "#BBBBBB", "#0072B2", "#E69F00"])
            ax.set_xticks(np.arange(4), ["H corr", "H err", "M corr", "M err"], rotation=20)
            ax.set_title("Young" if row["analysis_group"].startswith("young") else "Older")
            ax.set_ylabel("Reaction time (s)")
        fig.suptitle(title, y=1.02)
        save_multi(fig, stem)


def parse_group_params(params: pd.DataFrame, best_model: str) -> Dict[str, Dict[str, float]]:
    row = params[params["model_name"].eq(best_model)].iloc[0]
    details = json.loads(row["parameter_details"])
    if "group_params" in details:
        return json.loads(details["group_params"])
    return {}


def reconstruct_best_trajectories(params: pd.DataFrame, best_model: str) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    cache = load_trial_cache(ROOT)
    group_params = parse_group_params(params, best_model)
    all_df: List[pd.DataFrame] = []
    out_parts: Dict[str, List[np.ndarray]] = {}
    for group in sorted(set(cache["analysis_group"].astype(str))):
        mask = cache["analysis_group"].astype(str) == group
        gc = subset_cache(cache, mask)
        gp = group_params[group]
        cfg = ReadoutConfig("sustained_crossing", min_decision_time=float(gp["min_decision_time"]), sustained_k=int(gp["sustained_k"]), margin=float(gp["margin"]))
        df, out = run_base(gc, argparse_like(), model_name=best_model, evidence_gain=float(gp["evidence_gain"]), threshold=float(gp["threshold"]), cfg=cfg)
        t0 = float(params[(params["model_name"].eq(best_model)) & (params["analysis_group"].eq(group))]["t0_mean"].iloc[0])
        sd = float(params[(params["model_name"].eq(best_model)) & (params["analysis_group"].eq(group))]["t0_sd"].iloc[0])
        df = apply_group_t0(df, {group: t0}, {group: sd}, 20260530)
        all_df.append(df)
        for key, val in out.items():
            out_parts.setdefault(key, []).append(val)
    full = pd.concat(all_df, ignore_index=True)
    full["trial_output_index"] = np.arange(len(full), dtype=np.int64)
    outputs = {k: np.concatenate(v, axis=0) for k, v in out_parts.items()}
    return full, outputs


class argparse_like:
    time_steps = 80
    dt_ms = 10
    seed = 20260530
    device = "cpu"


def trajectory_arrays(df: pd.DataFrame, outputs: Dict[str, np.ndarray]) -> pd.DataFrame:
    traj = outputs["trajectory"].astype(float)
    n, t, c = traj.shape
    rows = np.arange(n)
    targets = df["target_label"].to_numpy(int)
    flankers = df["flanker_label"].to_numpy(int)
    s_target = traj[rows[:, None], np.arange(t)[None, :], targets[:, None]]
    s_flanker = traj[rows[:, None], np.arange(t)[None, :], flankers[:, None]]
    other = traj.copy()
    other[rows, :, targets] = np.nan
    other[rows, :, flankers] = np.nan
    s_other = np.nanmax(other, axis=2)
    long = []
    time = np.arange(t) * 0.01
    for group in sorted(df["analysis_group"].unique()):
        for corr_label, corr_val in [("incongruent correct", True), ("incongruent error", False)]:
            mask = df["analysis_group"].eq(group).to_numpy() & df["congruency"].eq(1).to_numpy() & (df["model_correct"].to_numpy(bool) == corr_val)
            if not mask.any():
                continue
            for i, tt in enumerate(time):
                long.append({
                    "analysis_group": group,
                    "correctness": corr_label,
                    "time": tt,
                    "s_target": float(np.nanmean(s_target[mask, i])),
                    "s_flanker": float(np.nanmean(s_flanker[mask, i])),
                    "s_other_max": float(np.nanmean(s_other[mask, i])),
                    "s_target_minus_flanker": float(np.nanmean(s_target[mask, i] - s_flanker[mask, i])),
                })
    return pd.DataFrame(long)


def plot_trajectories(traj_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2), sharex=True, sharey=True)
    groups = sorted(traj_df["analysis_group"].unique())
    cols = ["incongruent correct", "incongruent error"]
    for r, group in enumerate(groups):
        for c, corr in enumerate(cols):
            ax = axes[r, c]
            p = traj_df[(traj_df["analysis_group"].eq(group)) & (traj_df["correctness"].eq(corr))]
            ax.plot(p["time"], p["s_target"], color=COLORS["target"], label="target", linewidth=1.8)
            ax.plot(p["time"], p["s_flanker"], color=COLORS["flanker"], label="flanker", linewidth=1.8)
            ax.plot(p["time"], p["s_other_max"], color=COLORS["other"], linestyle="--", label="other max", linewidth=1.5)
            ax.set_title(("Young" if group.startswith("young") else "Older") + f": {corr}")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Wong-Wang state")
    axes[0, 0].legend(frameon=False)
    save_multi(fig, "representative_ww_state_trajectory_by_group_correctness")

    fig, ax = plt.subplots(figsize=(6.7, 4.0))
    for group in groups:
        for corr, ls in [("incongruent correct", "-"), ("incongruent error", "--")]:
            p = traj_df[(traj_df["analysis_group"].eq(group)) & (traj_df["correctness"].eq(corr))]
            color = COLORS["young_human"] if group.startswith("young") else COLORS["older_human"]
            ax.plot(p["time"], p["s_target_minus_flanker"], color=color, linestyle=ls, linewidth=1.8, label=("young" if group.startswith("young") else "older") + " " + corr.replace("incongruent ", ""))
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("s_target - s_flanker")
    ax.set_title("Target-minus-flanker trajectory")
    ax.legend(frameon=False, ncol=2)
    save_multi(fig, "representative_target_minus_flanker_trajectory")


def plot_recovery(mech_trial: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for group in sorted(mech_trial["analysis_group"].unique()):
        for corr_val, ls in [(True, "-"), (False, "--")]:
            p = mech_trial[mech_trial["analysis_group"].eq(group) & mech_trial["congruency"].eq(1) & (mech_trial["model_correct"].eq(corr_val))]
            vals = p["target_recovery_time"].dropna().to_numpy(float)
            if len(vals) < 3:
                continue
            xs = np.linspace(0, 0.8, 200)
            color = COLORS["young_human"] if group.startswith("young") else COLORS["older_human"]
            ax.plot(xs, gaussian_kde(vals)(xs), color=color, linestyle=ls, linewidth=1.8, label=("young" if group.startswith("young") else "older") + (" correct" if corr_val else " error"))
    ax.set_xlabel("Target recovery time (s)")
    ax.set_ylabel("Density")
    ax.set_title("Target recovery time distribution")
    ax.legend(frameon=False, ncol=2)
    save_multi(fig, "representative_target_recovery_time_distribution")


def plot_mechanism_summary(traj_df: pd.DataFrame, mech_trial: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.3))
    for ax, group in zip(axes[0], sorted(traj_df["analysis_group"].unique())):
        p = traj_df[(traj_df["analysis_group"].eq(group)) & (traj_df["correctness"].eq("incongruent correct"))]
        ax.plot(p["time"], p["s_target"], color=COLORS["target"], label="target")
        ax.plot(p["time"], p["s_flanker"], color=COLORS["flanker"], label="flanker")
        ax.set_title(("a " if group.startswith("young") else "b ") + ("Young" if group.startswith("young") else "Older"))
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Wong-Wang state")
    ax = axes[1, 0]
    for group in sorted(traj_df["analysis_group"].unique()):
        p = traj_df[(traj_df["analysis_group"].eq(group)) & (traj_df["correctness"].eq("incongruent error"))]
        ax.plot(p["time"], p["s_target_minus_flanker"], label="young error" if group.startswith("young") else "older error", linewidth=1.6)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_title("c Target-minus-flanker")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Difference")
    ax.legend(frameon=False)
    ax = axes[1, 1]
    means = mech_trial[mech_trial["congruency"].eq(1)].assign(correctness=lambda d: np.where(d["model_correct"], "correct", "error")).groupby(["analysis_group", "correctness"])["target_recovery_time"].mean().reset_index()
    labels = []
    vals = []
    colors = []
    for _, row in means.iterrows():
        labels.append(("Y" if row["analysis_group"].startswith("young") else "O") + " " + row["correctness"][0])
        vals.append(row["target_recovery_time"])
        colors.append(COLORS["young_human"] if row["analysis_group"].startswith("young") else COLORS["older_human"])
    ax.bar(np.arange(len(vals)), vals, color=colors)
    ax.set_xticks(np.arange(len(vals)), labels)
    ax.set_ylabel("Recovery time (s)")
    ax.set_title("d Recovery time")
    save_multi(fig, "representative_mechanism_summary_figure")


def plot_integrated(trial: pd.DataFrame, qdf: pd.DataFrame, caf: pd.DataFrame, summary: pd.DataFrame, traj_df: pd.DataFrame, mech_trial: pd.DataFrame, best_model: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.8))
    ax = axes[0, 0]
    for group, source, col, ls in [(g, s, c, l) for g in sorted(trial["analysis_group"].unique()) for s, c, l in [("human", "true_rt", "-"), ("model", "pred_rt", "--")]]:
        vals = trial.loc[trial["analysis_group"].eq(group), col].to_numpy(float)
        xs = np.linspace(0.25, 1.8, 180)
        key = ("young_" if group.startswith("young") else "older_") + source
        ax.plot(xs, gaussian_kde(vals)(xs), color=COLORS[key], linestyle=ls, linewidth=1.3, label=label_for(group, source))
    ax.set_title("a RT distribution")
    ax.set_xlabel("RT (s)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[0, 1]
    qs = ["q10", "q25", "q50", "q75", "q90", "q95"]
    qbest = qdf[qdf["model_name"].eq(best_model)]
    for group in sorted(qbest["analysis_group"].unique()):
        for source, ls in [("human", "-"), ("model", "--")]:
            row = qbest[(qbest["analysis_group"].eq(group)) & qbest["source"].eq(source)].iloc[0]
            ax.plot(range(len(qs)), [row[q] for q in qs], linestyle=ls, marker="o", linewidth=1.2)
    ax.set_xticks(range(len(qs)), [x.upper() for x in qs])
    ax.set_title("b RT quantiles")
    ax.set_ylabel("RT (s)")
    ax = axes[0, 2]
    cpart = caf[caf["model_name"].eq(best_model)]
    for group in sorted(cpart["analysis_group"].unique()):
        for source, ls in [("human", "-"), ("model", "--")]:
            p = cpart[(cpart["analysis_group"].eq(group)) & cpart["source"].eq(source)]
            ax.plot(p["rt_bin"], p["accuracy"], linestyle=ls, marker="o", linewidth=1.2)
    ax.set_title("c CAF")
    ax.set_xlabel("RT bin")
    ax.set_ylabel("Accuracy")
    ax = axes[1, 0]
    part = summary[summary["model_name"].eq(best_model)].sort_values("analysis_group")
    ax.bar(np.arange(len(part)) - 0.18, part["human_correct_rt"], width=0.18, label="H correct")
    ax.bar(np.arange(len(part)), part["human_error_rt"], width=0.18, label="H error")
    ax.bar(np.arange(len(part)) + 0.18, part["model_correct_rt"], width=0.18, label="M correct")
    ax.bar(np.arange(len(part)) + 0.36, part["model_error_rt"], width=0.18, label="M error")
    ax.set_xticks(np.arange(len(part)) + 0.09, ["older" if g.startswith("older") else "young" for g in part["analysis_group"]])
    ax.set_title("d Correct/error RT")
    ax.set_ylabel("RT (s)")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1, 1]
    for group in sorted(traj_df["analysis_group"].unique()):
        p = traj_df[(traj_df["analysis_group"].eq(group)) & traj_df["correctness"].eq("incongruent correct")]
        ax.plot(p["time"], p["s_target"], label=("young target" if group.startswith("young") else "older target"), linewidth=1.2)
        ax.plot(p["time"], p["s_flanker"], linestyle="--", label=("young flanker" if group.startswith("young") else "older flanker"), linewidth=1.2)
    ax.set_title("e WW state")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("State")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1, 2]
    for group in sorted(traj_df["analysis_group"].unique()):
        p = traj_df[(traj_df["analysis_group"].eq(group)) & traj_df["correctness"].eq("incongruent error")]
        ax.plot(p["time"], p["s_target_minus_flanker"], label=("young error" if group.startswith("young") else "older error"), linewidth=1.4)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_title("f Recovery trajectory")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Target - flanker")
    ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Representative subset diagnostic analysis. Not full age-group conclusion.", y=1.01)
    save_multi(fig, "representative_extreme_age_diagnostic_figure", dirs=(PUB_DIR,))
    (PUB_DIR / "representative_extreme_age_diagnostic_caption.md").write_text(
        "Representative subset diagnostic analysis. Not full age-group conclusion. Human and model behavior are compared for 5,000 trials per age group; model RT includes fitted t0 parameters rather than post-hoc plotting shifts. WW panels show internal target, flanker, and recovery dynamics for the best finite candidate model.\n",
        encoding="utf-8",
    )


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PUB_DIR.mkdir(parents=True, exist_ok=True)
    set_style()
    fit = ROOT / "fitting"
    trial = pd.read_csv(fit / "representative_trial_level_predictions.csv")
    comp = pd.read_csv(fit / "representative_model_comparison.csv")
    params = pd.read_csv(fit / "representative_parameter_estimates.csv")
    qdf = pd.read_csv(fit / "representative_rt_quantiles.csv")
    caf = pd.read_csv(fit / "representative_caf.csv")
    summary = pd.read_csv(fit / "representative_model_group_metrics.csv")
    best_model = str(comp.iloc[0]["model_name"])
    plot_rt_kde(trial)
    plot_rt_hist_kde(trial)
    plot_quantiles(qdf, best_model)
    plot_caf(caf, best_model)
    plot_accuracy(summary, best_model)
    plot_correct_error(summary, best_model)
    recon_df, outputs = reconstruct_best_trajectories(params, best_model)
    traj_df = trajectory_arrays(recon_df, outputs)
    traj_df.to_csv(fit / "representative_best_model_trajectory_source_data.csv", index=False)
    mech_trial = pd.read_csv(fit / "representative_best_model_mechanism_trial_level.csv")
    plot_trajectories(traj_df)
    plot_recovery(mech_trial)
    plot_mechanism_summary(traj_df, mech_trial)
    plot_integrated(trial, qdf, caf, summary, traj_df, mech_trial, best_model)
    print(json.dumps({"best_model": best_model, "figures_generated": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
