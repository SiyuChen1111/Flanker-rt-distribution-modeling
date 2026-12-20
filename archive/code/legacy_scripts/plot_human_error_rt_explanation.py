#!/usr/bin/env python3
"""Visualize why pooled error RTs and within-condition error RTs differ."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from run_human_signature_audit import (
    DEFAULT_DATA,
    PROJECT_ROOT,
    bootstrap_ci,
    load_human_data,
    setup_style,
)


OUTPUT = PROJECT_ROOT / "artifacts/results/human/errors/rt_explanation_20260918"
COLORS = {
    "congruent": "#0072B2",
    "incongruent": "#D55E00",
    "pooled": "#333333",
}


def participant_condition_cells(data: pd.DataFrame) -> pd.DataFrame:
    cells = (
        data.groupby(["user_id", "age_group", "congruency", "correct"], observed=True)["rt_s"]
        .agg(n_trials="size", mean_rt_s="mean")
        .reset_index()
    )
    cells["accuracy"] = np.where(cells["correct"], "correct", "error")
    return cells


def h2_participant_effect(data: pd.DataFrame) -> pd.DataFrame:
    correct = data[data["correct"]]
    means = correct.groupby(["user_id", "congruency"], observed=True)["rt_s"].mean().unstack()
    out = means.dropna().reset_index()
    out["rt_effect_s"] = out["incongruent"] - out["congruent"]
    return out


def h6_participant_effect(data: pd.DataFrame) -> pd.DataFrame:
    cells = participant_condition_cells(data)
    mean = cells.pivot(index=["user_id", "age_group"], columns=["congruency", "correct"], values="mean_rt_s")
    count = cells.pivot(index=["user_id", "age_group"], columns=["congruency", "correct"], values="n_trials")
    rows: list[dict[str, object]] = []
    for idx in mean.index:
        row = {"user_id": idx[0], "age_group": idx[1]}
        ok = True
        for condition in ["congruent", "incongruent"]:
            if (condition, True) not in mean or (condition, False) not in mean:
                ok = False
                continue
            row[f"n_{condition}_error"] = count.loc[idx, (condition, False)]
            row[f"{condition}_error_minus_correct_s"] = (
                mean.loc[idx, (condition, False)] - mean.loc[idx, (condition, True)]
            )
        if ok:
            rows.append(row)
    out = pd.DataFrame(rows)
    for condition in ["congruent", "incongruent"]:
        out = out[out[f"n_{condition}_error"] >= 20]
    return out.reset_index(drop=True)


def quantile_resample(values: np.ndarray, n: int) -> np.ndarray:
    """Deterministically sample n representative quantiles from values."""
    values = np.asarray(values, dtype=float)
    if n <= 0 or len(values) == 0:
        return np.array([], dtype=float)
    probs = (np.arange(n, dtype=float) + 0.5) / n
    return np.quantile(values, probs)


def counterfactual_error_mix(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for uid, part in data.groupby("user_id", observed=True):
        for condition in ["congruent", "incongruent"]:
            selected = part[part["congruency"].astype(str).eq(condition)]
            n_errors = int((~selected["correct"]).sum())
            sampled = quantile_resample(selected.loc[selected["correct"], "rt_s"].to_numpy(), n_errors)
            rows.extend(
                {"user_id": uid, "component": f"{condition} random errors", "rt_s": value}
                for value in sampled
            )
    return pd.DataFrame(rows)


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    for suffix in ["png", "pdf"]:
        fig.savefig(OUTPUT / f"{stem}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def setup_blank_axes(axes) -> None:
    for ax in np.ravel(axes):
        ax.grid(False)
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def plot_overall_mixture(data: pd.DataFrame, h2: pd.DataFrame, mix: pd.DataFrame) -> None:
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.0, 1.25]})
    setup_blank_axes(axes)

    # Panel A: participant-level congruency RT effect on correct trials.
    for _, row in h2.iterrows():
        axes[0].plot([0, 1], [row["congruent"] * 1000, row["incongruent"] * 1000], color="#B8B8B8", lw=0.7, alpha=0.45)
    means = h2[["congruent", "incongruent"]].mean() * 1000
    ci = {col: bootstrap_ci((h2[col] * 1000).to_numpy(), np.random.default_rng(20260918)) for col in ["congruent", "incongruent"]}
    axes[0].errorbar(
        [0, 1],
        [means["congruent"], means["incongruent"]],
        yerr=[
            [means["congruent"] - ci["congruent"][0], means["incongruent"] - ci["incongruent"][0]],
            [ci["congruent"][1] - means["congruent"], ci["incongruent"][1] - means["incongruent"]],
        ],
        marker="o",
        color=COLORS["pooled"],
        lw=2,
        capsize=3,
    )
    effect_ms = h2["rt_effect_s"].mean() * 1000
    axes[0].annotate(
        f"+{effect_ms:.0f} ms",
        xy=(0.5, means.mean() + 15),
        ha="center",
        va="bottom",
        fontsize=11,
        color=COLORS["pooled"],
    )
    axes[0].set_xticks([0, 1], ["Congruent", "Incongruent"])
    axes[0].set_ylabel("Correct-trial mean RT (ms)")
    axes[0].set_title("Human data: congruent trials are faster")

    # Panel B: counterfactual pooled errors if errors are random lapses after normal accumulation.
    sns.kdeplot(
        data=mix,
        x="rt_s",
        hue="component",
        common_norm=False,
        fill=True,
        alpha=0.28,
        linewidth=1.4,
        palette=[COLORS["congruent"], COLORS["incongruent"]],
        ax=axes[1],
    )
    component_means = mix.groupby("component", observed=True)["rt_s"].mean() * 1000
    for component, color in [
        ("congruent random errors", COLORS["congruent"]),
        ("incongruent random errors", COLORS["incongruent"]),
    ]:
        axes[1].axvline(component_means[component] / 1000, color=color, ls="--", lw=1.5)
    axes[1].set_xlim(0.25, np.quantile(mix["rt_s"], 0.995))
    axes[1].set_xlabel("RT in pooled error distribution (s)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Human data counterfactual: condition mixing makes congruent errors fast")
    axes[1].legend_.set_title("")
    save_figure(fig, "overall_error_distribution_mixture_explanation")


def plot_within_condition_effects(h6: pd.DataFrame) -> None:
    setup_style()
    long = h6.melt(
        id_vars=["user_id", "age_group"],
        value_vars=["congruent_error_minus_correct_s", "incongruent_error_minus_correct_s"],
        var_name="condition",
        value_name="error_minus_correct_s",
    )
    long["condition"] = long["condition"].map(
        {
            "congruent_error_minus_correct_s": "Congruent",
            "incongruent_error_minus_correct_s": "Incongruent",
        }
    )
    long["error_minus_correct_ms"] = long["error_minus_correct_s"] * 1000
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [0.9, 1.1]})
    setup_blank_axes(axes)

    sns.stripplot(
        data=long,
        x="condition",
        y="error_minus_correct_ms",
        hue="condition",
        palette=[COLORS["congruent"], COLORS["incongruent"]],
        jitter=0.18,
        alpha=0.55,
        legend=False,
        ax=axes[0],
    )
    sns.pointplot(
        data=long,
        x="condition",
        y="error_minus_correct_ms",
        hue="condition",
        palette=[COLORS["congruent"], COLORS["incongruent"]],
        errorbar=("ci", 95),
        markers="D",
        linestyles="none",
        legend=False,
        ax=axes[0],
    )
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_ylabel("Error RT - correct RT (ms)")
    axes[0].set_xlabel("")
    axes[0].set_title("Human data: within-condition fast-error size")

    paired = h6[["congruent_error_minus_correct_s", "incongruent_error_minus_correct_s"]].copy() * 1000
    for _, row in paired.iterrows():
        axes[1].plot([0, 1], [row["congruent_error_minus_correct_s"], row["incongruent_error_minus_correct_s"]], color="#B8B8B8", lw=0.8, alpha=0.45)
    means = paired.mean()
    axes[1].plot(
        [0, 1],
        [means["congruent_error_minus_correct_s"], means["incongruent_error_minus_correct_s"]],
        marker="o",
        color=COLORS["pooled"],
        lw=2.5,
    )
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks([0, 1], ["Congruent", "Incongruent"])
    axes[1].set_ylabel("Error RT - correct RT (ms)")
    axes[1].set_title("Human data: the incongruent gap is much larger")
    axes[1].annotate(f"{means['congruent_error_minus_correct_s']:.0f} ms", xy=(0, means["congruent_error_minus_correct_s"]), xytext=(-0.18, 13), textcoords="offset points")
    axes[1].annotate(f"{means['incongruent_error_minus_correct_s']:.0f} ms", xy=(1, means["incongruent_error_minus_correct_s"]), xytext=(8, -2), textcoords="offset points")
    save_figure(fig, "within_condition_error_correct_rt_contrast")


def plot_congruent_correct_error_distribution(data: pd.DataFrame) -> None:
    setup_style()
    congruent = data[data["congruency"].astype(str).eq("congruent")].copy()
    congruent["accuracy"] = np.where(congruent["correct"], "Correct", "Error")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), gridspec_kw={"width_ratios": [1.25, 0.85]})
    setup_blank_axes(axes)

    sns.kdeplot(
        data=congruent,
        x="rt_s",
        hue="accuracy",
        hue_order=["Correct", "Error"],
        common_norm=False,
        fill=True,
        alpha=0.26,
        linewidth=1.6,
        palette=["#0072B2", "#CC79A7"],
        ax=axes[0],
    )
    means = congruent.groupby("accuracy", observed=True)["rt_s"].mean() * 1000
    for label, color in [("Correct", "#0072B2"), ("Error", "#CC79A7")]:
        axes[0].axvline(means[label] / 1000, color=color, ls="--", lw=1.5)
    axes[0].set_xlim(0.25, np.quantile(congruent["rt_s"], 0.995))
    axes[0].set_xlabel("RT (s)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Human data: congruent correct vs error RT distribution")
    axes[0].legend_.set_title("")

    participant_cells = (
        congruent.groupby(["user_id", "accuracy"], observed=True)["rt_s"]
        .mean()
        .unstack()
        .dropna()
    )
    for _, row in participant_cells.iterrows():
        axes[1].plot([0, 1], [row["Correct"] * 1000, row["Error"] * 1000], color="#D0D0D0", lw=0.8, alpha=0.5)
    mean_correct = participant_cells["Correct"].mean() * 1000
    mean_error = participant_cells["Error"].mean() * 1000
    axes[1].plot([0, 1], [mean_correct, mean_error], marker="o", color="#333333", lw=2.5)
    axes[1].set_xticks([0, 1], ["Correct", "Error"])
    axes[1].set_ylabel("Participant mean RT (ms)")
    axes[1].set_title("Participant means")
    axes[1].annotate(
        f"{mean_error - mean_correct:.0f} ms",
        xy=(0.5, (mean_correct + mean_error) / 2),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontsize=11,
        color="#333333",
    )
    save_figure(fig, "human_congruent_correct_error_rt_distribution")


def write_outputs(data: pd.DataFrame, h2: pd.DataFrame, h6: pd.DataFrame, mix: pd.DataFrame) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cell_summary = (
        data.groupby(["congruency", "correct"], observed=True)["rt_s"]
        .agg(n_trials="size", mean_rt_s="mean", median_rt_s="median")
        .reset_index()
    )
    cell_summary["accuracy"] = np.where(cell_summary["correct"], "correct", "error")
    cell_summary.to_csv(OUTPUT / "human_condition_accuracy_rt_summary.csv", index=False)
    h2.to_csv(OUTPUT / "participant_congruency_rt_effects.csv", index=False)
    h6.to_csv(OUTPUT / "participant_within_condition_error_rt_effects.csv", index=False)
    mix_summary = mix.groupby("component", observed=True)["rt_s"].agg(n_trials="size", mean_rt_s="mean", median_rt_s="median").reset_index()
    mix_summary.to_csv(OUTPUT / "counterfactual_error_mixture_summary.csv", index=False)
    congruent_distribution = (
        data[data["congruency"].astype(str).eq("congruent")]
        .assign(accuracy=lambda x: np.where(x["correct"], "correct", "error"))
        .groupby("accuracy", observed=True)["rt_s"]
        .agg(n_trials="size", mean_rt_s="mean", median_rt_s="median")
        .reset_index()
    )
    congruent_distribution.to_csv(OUTPUT / "human_congruent_correct_error_rt_distribution_summary.csv", index=False)

    summary = {
        "n_clean_trials": int(len(data)),
        "n_participants": int(data["user_id"].nunique()),
        "mean_congruency_rt_effect_ms": float(h2["rt_effect_s"].mean() * 1000),
        "mean_congruent_error_minus_correct_ms": float(h6["congruent_error_minus_correct_s"].mean() * 1000),
        "mean_incongruent_error_minus_correct_ms": float(h6["incongruent_error_minus_correct_s"].mean() * 1000),
        "n_h6_participants_min_20_errors_per_condition": int(len(h6)),
        "counterfactual_congruent_error_mean_ms": float(mix_summary.loc[mix_summary["component"].eq("congruent random errors"), "mean_rt_s"].iloc[0] * 1000),
        "counterfactual_incongruent_error_mean_ms": float(mix_summary.loc[mix_summary["component"].eq("incongruent random errors"), "mean_rt_s"].iloc[0] * 1000),
        "pooled_congruent_correct_mean_ms": float(congruent_distribution.loc[congruent_distribution["accuracy"].eq("correct"), "mean_rt_s"].iloc[0] * 1000),
        "pooled_congruent_error_mean_ms": float(congruent_distribution.loc[congruent_distribution["accuracy"].eq("error"), "mean_rt_s"].iloc[0] * 1000),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "README.md").write_text(
        "# Human error RT explanation figures\n\n"
        "This folder contains two explanatory visualizations built from the cleaned human LIM/Flanker trials.\n\n"
        "- `overall_error_distribution_mixture_explanation`: shows that congruent errors can sit on the fast side of the pooled error RT distribution even under a counterfactual where errors in both conditions have the same RT distribution as correct trials from their own condition.\n"
        "- `within_condition_error_correct_rt_contrast`: shows participant-level error-minus-correct RT contrasts separately for congruent and incongruent trials.\n\n"
        "- `human_congruent_correct_error_rt_distribution`: focuses on the congruent condition only and compares human correct/error RT distributions.\n\n"
        "Cleaning follows `run_human_signature_audit.py`: valid four-direction responses, RT >= 250 ms, and participant-level 10-MAD RT filtering.\n",
        encoding="utf-8",
    )


def main() -> None:
    data, _, _ = load_human_data(DEFAULT_DATA)
    h2 = h2_participant_effect(data)
    h6 = h6_participant_effect(data)
    mix = counterfactual_error_mix(data)
    write_outputs(data, h2, h6, mix)
    plot_overall_mixture(data, h2, mix)
    plot_within_condition_effects(h6)
    plot_congruent_correct_error_distribution(data)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
