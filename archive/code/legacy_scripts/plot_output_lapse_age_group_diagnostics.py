#!/usr/bin/env python3
"""Create age-group RT and CAF figures for the selected output-lapse model."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/vam-output-lapse-age-figures-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/vam-output-lapse-age-figures-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_output_lapse_validation import load_human, ordered_bins


TRIALS = ROOT / "artifacts/results/output_lapse_validation/02_model/lapse_trial_level.csv.gz"
DEFAULT_OUT = ROOT / "artifacts/results/output_lapse_age_group_figures_20260917"
AGES = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
CONDITIONS = ["congruent", "incongruent"]
BLUE = "#0072B2"
ORANGE = "#E69F00"
BLACK = "#222222"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.labelsize": 11, "legend.fontsize": 9, "figure.dpi": 130,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def save(fig: plt.Figure, out: Path, stem: str) -> None:
    fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def deterministic_subsample(values: np.ndarray, maximum: int = 100_000) -> np.ndarray:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) <= maximum:
        return values
    return values[np.linspace(0, len(values) - 1, maximum, dtype=int)]


def density(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    values = deterministic_subsample(np.sort(values))
    return gaussian_kde(values, bw_method="scott")(grid)


def caf_cells(data: pd.DataFrame, *, model: bool) -> pd.DataFrame:
    work = data.copy()
    work["rt_bin"] = np.int8(0)
    group_cols = ["seed", "user_id", "congruency"] if model else ["user_id", "congruency"]
    for _, idx in work.groupby(group_cols, observed=True, sort=False).groups.items():
        work.loc[idx, "rt_bin"] = ordered_bins(work.loc[idx, "rt_s"].to_numpy(), 5)
    participant_cols = (["seed"] if model else []) + ["user_id", "age_group", "congruency", "rt_bin"]
    cells = work.groupby(participant_cols, observed=True).agg(
        median_rt_s=("rt_s", "median"), accuracy=("correct", "mean"), n_trials=("correct", "size")
    ).reset_index()
    summary_cols = ["age_group", "congruency", "rt_bin"]
    return cells.groupby(summary_cols, observed=True).agg(
        median_rt_s=("median_rt_s", "mean"), accuracy=("accuracy", "mean"),
        n_participant_seed_cells=("accuracy", "size"), n_trials=("n_trials", "sum")
    ).reset_index()


def plot_rt_distributions(human: pd.DataFrame, model: pd.DataFrame, out: Path) -> pd.DataFrame:
    grid = np.linspace(.10, 2.00, 420)
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.2), sharex=True, sharey=True)
    for age, ax in zip(AGES, axes.flat[:7]):
        for condition, color in [("congruent", BLUE), ("incongruent", ORANGE)]:
            hv = human.loc[human.age_group.eq(age) & human.congruency.eq(condition), "rt_s"].to_numpy()
            mv = model.loc[model.age_group.eq(age) & model.congruency.eq(condition), "rt_s"].to_numpy()
            hd, md = density(hv, grid), density(mv, grid)
            ax.plot(grid, hd, color=color, lw=2.1, label=f"{condition.title()} – Human")
            ax.plot(grid, md, color=color, lw=2.1, ls="--", label=f"{condition.title()} – Model")
            rows.extend({"age_group": age, "congruency": condition, "source": source,
                         "rt_s": x, "density": y} for source, curve in [("human", hd), ("model", md)] for x, y in zip(grid, curve))
        ax.set_title(age)
        ax.set_xlim(.10, 2.00)
        ax.set_ylim(bottom=0)
        ax.tick_params(direction="out")
    axes[0, 0].set_ylabel("Density"); axes[1, 0].set_ylabel("Density")
    for ax in axes[1, :3]: ax.set_xlabel("Reaction time (s)")
    axes[1, 3].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 3].legend(handles, labels, loc="center", frameon=False, title="Condition and source")
    fig.suptitle("RT distributions by age group: human versus output-lapse model", fontsize=16, y=.985)
    fig.subplots_adjust(left=.06, right=.98, bottom=.08, top=.92, wspace=.10, hspace=.22)
    save(fig, out, "01_rt_distributions_by_age_group")
    return pd.DataFrame(rows)


def plot_all_age_caf(human_caf: pd.DataFrame, model_caf: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.6), sharey=True)
    for age, ax in zip(AGES, axes.flat[:7]):
        for condition, ls in [("congruent", "-"), ("incongruent", "--")]:
            h = human_caf[human_caf.age_group.eq(age) & human_caf.congruency.eq(condition)].sort_values("rt_bin")
            m = model_caf[model_caf.age_group.eq(age) & model_caf.congruency.eq(condition)].sort_values("rt_bin")
            ax.plot(h.median_rt_s, h.accuracy, color=BLACK, ls=ls, marker="o", ms=6, lw=1.8,
                    label=f"Human {condition}")
            ax.plot(m.median_rt_s, m.accuracy, color=BLUE, ls=ls, marker="o", ms=6, lw=1.8,
                    label=f"Model {condition}")
        ax.set_title(age)
        ax.set_ylim(.76, 1.005)
        ax.set_xlabel("Median RT in bin (s)")
        ax.grid(axis="y", color="#dddddd", lw=.7)
    axes[0, 0].set_ylabel("Accuracy"); axes[1, 0].set_ylabel("Accuracy")
    axes[1, 3].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 3].legend(handles, labels, loc="center", frameon=False)
    fig.suptitle("CAF by age group: human versus output-lapse model", fontsize=16, y=.985)
    fig.subplots_adjust(left=.06, right=.98, bottom=.08, top=.92, wspace=.12, hspace=.25)
    save(fig, out, "02_caf_by_age_group")


def plot_extreme_age_caf(human_caf: pd.DataFrame, model_caf: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8), sharey=True)
    for age, title, ax in zip(["20-29", "80-89"], ["Young adults (20–29)", "Older adults (80–89)"], axes):
        for condition, color in [("congruent", BLUE), ("incongruent", ORANGE)]:
            h = human_caf[human_caf.age_group.eq(age) & human_caf.congruency.eq(condition)].sort_values("rt_bin")
            m = model_caf[model_caf.age_group.eq(age) & model_caf.congruency.eq(condition)].sort_values("rt_bin")
            label = condition.title()
            ax.plot(h.median_rt_s, h.accuracy, color=color, marker="o", mfc="white", mec=color, mew=1.8,
                    ms=7, lw=2.2, label=f"{label} – Human")
            ax.plot(m.median_rt_s, m.accuracy, color=color, ls="--", marker="s", mfc=color, mec=color,
                    ms=7, lw=2.2, label=f"{label} – Model")
        ax.set_title(title, fontsize=15)
        ax.set_xlabel("Median RT in bin (s)", fontsize=13)
        ax.set_ylim(.76, 1.01)
        ax.grid(axis="y", color="#e0e0e0", lw=.7)
    axes[0].set_ylabel("Accuracy", fontsize=13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1.02), fontsize=11)
    fig.subplots_adjust(left=.07, right=.99, bottom=.14, top=.80, wspace=.18)
    save(fig, out, "03_caf_young_vs_older")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing figure bundle: {out}")
    out.mkdir(parents=True)
    setup_style()

    human, _ = load_human()
    human = human[["user_id", "age_group", "congruency", "rt_s", "correct"]].copy()
    human["age_group"] = human.age_group.astype(str)

    usecols = ["variant", "lambda", "seed", "user_id", "age_group", "congruency", "observed_rt_s", "observed_correct", "crossed"]
    model = pd.read_csv(TRIALS, usecols=usecols, low_memory=False)
    model = model[model.variant.eq("Lapse-ConfusionMatrix") & np.isclose(model["lambda"], .019) & model.crossed.astype(bool)].copy()
    if model.seed.nunique() != 10:
        raise AssertionError("Expected ten fixed seeds for the selected output-lapse model")
    model = model.rename(columns={"observed_rt_s": "rt_s", "observed_correct": "correct"})
    model["age_group"] = model.age_group.astype(str)

    # RT is invariant to the lapse draw, so one seed is sufficient for the KDE.
    model_rt = model[model.seed.eq(model.seed.min())].copy()
    kde = plot_rt_distributions(human, model_rt, out)
    human_caf = caf_cells(human, model=False).assign(source="human")
    model_caf = caf_cells(model, model=True).assign(source="model")
    plot_all_age_caf(human_caf, model_caf, out)
    plot_extreme_age_caf(human_caf, model_caf, out)

    pd.concat([human_caf, model_caf], ignore_index=True).to_csv(out / "caf_plot_data.csv", index=False)
    kde.to_csv(out / "rt_density_plot_data.csv.gz", index=False, compression="gzip")
    (out / "README.md").write_text(
        "# Output-lapse age-group figures\n\n"
        "These figures compare the full cleaned human dataset with the selected "
        "`Lapse-ConfusionMatrix` model at lambda=0.019. Model CAF values average the "
        "ten fixed seeds. RT distributions use one seed because the lapse layer leaves "
        "every RT unchanged. CAF bins are formed within participant and condition; bin "
        "RT and accuracy are then averaged across participants (and model seeds). The "
        "single no-crossing model trial is excluded as censored.\n",
        encoding="utf-8",
    )
    print(f"Created three figure families in {out}")


if __name__ == "__main__":
    main()
