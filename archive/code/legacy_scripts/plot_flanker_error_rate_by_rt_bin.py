#!/usr/bin/env python3
"""Plot held-out human and model error rates across equal-count RT bins."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_RUN_DIR = Path(
    "artifacts/results/model/r5/pipeline/"
    "representative_extreme_age_subset_5000/flanker_rt_4bin_fitting/"
    "dual_track_4bin_20260716_final"
)

GROUP_LABELS = {"young_20_29": "Younger adults", "older_80_89": "Older adults"}
CONDITION_LABELS = {0: "Congruent", 1: "Incongruent"}
BIN_LABELS = ["Fastest", "Fast", "Slow", "Slowest"]
HUMAN_COLOR = "#000000"
MODEL_COLOR = "#0072B2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def _mean_sem(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    keys = ["analysis_group", "congruency", "rt_bin"]
    out = (
        frame.groupby(keys, as_index=False)["error_rate"]
        .agg(mean="mean", sem="sem", n_subjects="count")
        .assign(source=source)
    )
    out["sem"] = out["sem"].fillna(0.0)
    return out


def build_plot_data(run_dir: Path) -> pd.DataFrame:
    profiles = pd.read_csv(run_dir / "equal_count_subject_profiles.csv")
    summary = pd.read_csv(run_dir / "dual_track_model_summary.csv")

    selected = summary.loc[
        (summary["role"] == "test") & summary["dual_selected"].astype(bool),
        ["fold", "candidate_id"],
    ].drop_duplicates()
    if selected["fold"].duplicated().any() or selected.empty:
        raise ValueError("Expected exactly one dual-selected held-out candidate per fold")

    held_out = profiles.loc[profiles["role"] == "test"].copy()
    human = held_out.loc[held_out["source"] == "human"].copy()

    model = held_out.merge(selected, on=["fold", "candidate_id"], how="inner")
    model = model.loc[
        (model["source"] == "model")
        & model["seed_id"].astype(str).isin([str(i) for i in range(10)])
    ].copy()

    subject_keys = ["analysis_group", "user_id", "congruency", "rt_bin"]
    model_subject_means = model.groupby(subject_keys, as_index=False)["error_rate"].mean()

    plot_data = pd.concat(
        [_mean_sem(human, "Human"), _mean_sem(model_subject_means, "Model")],
        ignore_index=True,
    )
    plot_data["error_rate_percent"] = 100 * plot_data["mean"]
    plot_data["sem_percent"] = 100 * plot_data["sem"]
    return plot_data.sort_values(["analysis_group", "congruency", "source", "rt_bin"])


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 10,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.8,
            "lines.markersize": 6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _draw_series(ax: plt.Axes, subset: pd.DataFrame) -> None:
    styles = {
        "Human": dict(color=HUMAN_COLOR, marker="o", linestyle="-"),
        "Model": dict(color=MODEL_COLOR, marker="s", linestyle="--"),
    }
    for source in ["Human", "Model"]:
        values = subset.loc[subset["source"] == source].sort_values("rt_bin")
        x = values["rt_bin"].to_numpy()
        y = values["error_rate_percent"].to_numpy()
        sem = values["sem_percent"].to_numpy()
        ax.plot(x, y, label=source, **styles[source])
        ax.fill_between(x, np.maximum(0, y - sem), y + sem, color=styles[source]["color"], alpha=0.12)

    ax.set_xticks(range(1, 5), BIN_LABELS)
    ax.set_xlim(0.8, 4.2)
    ax.tick_params(direction="in")


def plot_four_panel(data: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharex=True)
    for row, group in enumerate(["young_20_29", "older_80_89"]):
        for col, congruency in enumerate([0, 1]):
            ax = axes[row, col]
            subset = data.loc[
                (data["analysis_group"] == group) & (data["congruency"] == congruency)
            ]
            _draw_series(ax, subset)
            ax.set_title(f"{GROUP_LABELS[group]} — {CONDITION_LABELS[congruency]}")
            if col == 0:
                ax.set_ylabel("Error rate (%)")
            if row == 1:
                ax.set_xlabel("Relative RT bin")

    for ax in axes[:, 0]:
        ax.set_ylim(0, 4)
    for ax in axes[:, 1]:
        ax.set_ylim(0, 35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False)
    fig.suptitle(
        "Figure 1. Error rate as a function of relative response time",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.005,
        "Note. Points are held-out subject means; shaded bands show ±1 SEM across subjects. "
        "Model values average 10 random seeds within each subject.",
        ha="center",
        va="bottom",
        fontsize=8.5,
        style="italic",
    )
    fig.tight_layout(rect=[0.02, 0.065, 0.98, 0.91])
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(output_dir / f"error_rate_by_relative_rt_bin_four_panel.{ext}")
    plt.close(fig)


def plot_incongruent_focus(data: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True, sharey=True)
    for ax, group in zip(axes, ["young_20_29", "older_80_89"]):
        subset = data.loc[
            (data["analysis_group"] == group) & (data["congruency"] == 1)
        ]
        _draw_series(ax, subset)
        ax.set_ylim(0, 35)
        ax.set_title(GROUP_LABELS[group])
        ax.set_xlabel("Relative RT bin")
        if group == "young_20_29":
            fast = subset.loc[subset["rt_bin"] == 1].set_index("source")["error_rate_percent"]
            ax.annotate(
                f"Fastest bin\nHuman {fast['Human']:.1f}%\nModel {fast['Model']:.1f}%",
                xy=(1, fast["Model"]),
                xytext=(1.35, 24.0),
                arrowprops=dict(arrowstyle="->", color="#555555", linewidth=0.8),
                fontsize=9,
            )

    axes[0].set_ylabel("Error rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.88), ncol=2, frameon=False)
    fig.suptitle(
        "Figure 2. Incongruent error-rate curves in held-out subjects",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.01,
        "Note. Equal-count bins are formed separately for each subject and condition. "
        "Shaded bands show ±1 SEM across subjects.",
        ha="center",
        va="bottom",
        fontsize=8.5,
        style="italic",
    )
    fig.tight_layout(rect=[0.02, 0.09, 0.98, 0.84])
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(output_dir / f"incongruent_error_rate_by_relative_rt_bin.{ext}")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = (args.output_dir or run_dir / "figures_publication").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data = build_plot_data(run_dir)
    data.to_csv(output_dir / "error_rate_by_relative_rt_bin_plot_data.csv", index=False)
    setup_style()
    plot_four_panel(data, output_dir)
    plot_incongruent_focus(data, output_dir)
    print(f"Wrote figures and plotting data to {output_dir}")


if __name__ == "__main__":
    main()
