#!/usr/bin/env python3
"""Plot held-out human and selected-model observed RT distributions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_flanker_rt_bin_fitting import CandidateSpec, load_human_master, normalize_candidate


DEFAULT_RUN_DIR = Path(
    "artifacts/results/model/r5/pipeline/"
    "representative_extreme_age_subset_5000/flanker_rt_4bin_fitting/"
    "dual_track_4bin_20260716_final"
)
GROUPS = ["young_20_29", "older_80_89"]
GROUP_LABELS = {"young_20_29": "Younger adults", "older_80_89": "Older adults"}
CONDITIONS = [0, 1]
CONDITION_LABELS = {0: "Congruent", 1: "Incongruent"}
HUMAN_COLOR = "#000000"
MODEL_COLOR = "#0072B2"
DISPLAY_MIN = 0.15
DISPLAY_MAX = 2.00
HISTOGRAM_WIDTH = 0.02


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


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
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _candidate_spec(row: pd.Series) -> CandidateSpec:
    seed_col = None if pd.isna(row["seed_col"]) or not str(row["seed_col"]).strip() else str(row["seed_col"])
    return CandidateSpec(
        family=str(row["family"]),
        source_path=Path(str(row["source_path"])),
        model_id_col=str(row["model_id_col"]),
        seed_col=seed_col,
        rt_col=str(row["rt_col"]),
        correct_col=str(row["correct_col"]),
        choice_col=None,
    )


def load_held_out_trials(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    human = load_human_master()
    split = pd.read_csv(run_dir / "split_manifest.csv")
    summary = pd.read_csv(run_dir / "dual_track_model_summary.csv")
    manifest = pd.read_csv(run_dir / "candidate_manifest.csv")

    selected = summary.loc[
        (summary["role"] == "test") & summary["dual_selected"].astype(bool),
        ["fold", "candidate_id"],
    ].drop_duplicates()
    if selected.empty or selected["fold"].duplicated().any():
        raise ValueError("Expected exactly one dual-selected held-out candidate per fold")

    candidate_frames: dict[str, pd.DataFrame] = {}
    for candidate_id in selected["candidate_id"].unique():
        rows = manifest.loc[manifest["candidate_id"] == candidate_id]
        if len(rows) != 1:
            raise ValueError(f"Candidate manifest does not uniquely identify {candidate_id}")
        normalized = normalize_candidate(_candidate_spec(rows.iloc[0]), human)
        candidate_frames[candidate_id] = normalized.loc[
            normalized["candidate_id"] == candidate_id
        ].copy()

    human_parts = []
    model_parts = []
    for fold, candidate_id in selected.sort_values("fold").itertuples(index=False):
        test_ids = set(
            split.loc[(split["fold"] == fold) & (split["role"] == "test"), "user_id"]
            .astype(str)
            .tolist()
        )
        human_part = human.loc[human["user_id"].astype(str).isin(test_ids)].copy()
        model_part = candidate_frames[candidate_id].loc[
            candidate_frames[candidate_id]["user_id"].astype(str).isin(test_ids)
        ].copy()
        human_parts.append(human_part.assign(fold=fold))
        model_parts.append(model_part.assign(fold=fold))

    held_human = pd.concat(human_parts, ignore_index=True)
    held_model = pd.concat(model_parts, ignore_index=True)
    if held_human["trial_uid"].duplicated().any():
        raise ValueError("A human trial appears in more than one held-out fold")
    if held_model.duplicated(["trial_uid", "seed_id"]).any():
        raise ValueError("A model trial/seed appears in more than one held-out fold")
    return held_human, held_model


def distribution_summary(human: pd.DataFrame, model: pd.DataFrame) -> pd.DataFrame:
    rows = []
    quantiles = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    for group in GROUPS:
        for condition in CONDITIONS:
            for source, frame, rt_col in [
                ("Human", human, "true_rt"),
                ("Model", model, "model_rt"),
            ]:
                values = frame.loc[
                    (frame["analysis_group"] == group) & (frame["congruency"] == condition),
                    rt_col,
                ].astype(float)
                record = {
                    "analysis_group": group,
                    "congruency": condition,
                    "source": source,
                    "n_rows": len(values),
                    "mean_rt": values.mean(),
                    "sd_rt": values.std(),
                    "percent_above_2s": 100 * values.gt(DISPLAY_MAX).mean(),
                }
                record.update({f"q{int(q * 100):02d}": values.quantile(q) for q in quantiles})
                rows.append(record)
    return pd.DataFrame(rows)


def histogram_plot_data(human: pd.DataFrame, model: pd.DataFrame) -> pd.DataFrame:
    edges = np.arange(DISPLAY_MIN, DISPLAY_MAX + HISTOGRAM_WIDTH, HISTOGRAM_WIDTH)
    centers = (edges[:-1] + edges[1:]) / 2
    rows = []
    for group in GROUPS:
        for condition in CONDITIONS:
            human_values = human.loc[
                (human["analysis_group"] == group) & (human["congruency"] == condition),
                "true_rt",
            ].to_numpy(float)
            human_density = np.histogram(human_values, bins=edges)[0] / (
                len(human_values) * HISTOGRAM_WIDTH
            )
            for center, density in zip(centers, human_density):
                rows.append((group, condition, "Human", center, density))

            seed_densities = []
            subset = model.loc[
                (model["analysis_group"] == group) & (model["congruency"] == condition)
            ]
            for _, seed in subset.groupby("seed_id"):
                values = seed["model_rt"].to_numpy(float)
                seed_densities.append(
                    np.histogram(values, bins=edges)[0] / (len(values) * HISTOGRAM_WIDTH)
                )
            model_density = np.mean(seed_densities, axis=0)
            for center, density in zip(centers, model_density):
                rows.append((group, condition, "Model", center, density))
    return pd.DataFrame(
        rows, columns=["analysis_group", "congruency", "source", "rt", "density"]
    )


def _save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(output_dir / f"{stem}.{ext}")
    plt.close(fig)


def plot_density(data: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharex=True, sharey=True)
    styles = {
        "Human": dict(color=HUMAN_COLOR, linestyle="-"),
        "Model": dict(color=MODEL_COLOR, linestyle="--"),
    }
    for row, group in enumerate(GROUPS):
        for col, condition in enumerate(CONDITIONS):
            ax = axes[row, col]
            subset = data.loc[
                (data["analysis_group"] == group) & (data["congruency"] == condition)
            ]
            for source in ["Human", "Model"]:
                values = subset.loc[subset["source"] == source]
                ax.plot(values["rt"], values["density"], label=source, **styles[source])
            ax.set_title(f"{GROUP_LABELS[group]} — {CONDITION_LABELS[condition]}")
            ax.set_xlim(DISPLAY_MIN, DISPLAY_MAX)
            ax.set_ylim(bottom=0)
            ax.tick_params(direction="in")
            if col == 0:
                ax.set_ylabel("Probability density")
            if row == 1:
                ax.set_xlabel("Observed RT (s)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False)
    fig.suptitle(
        "Figure 3. Held-out observed response-time distributions",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.005,
        "Note. Curves are 20-ms histograms shown as densities over 0.15–2.00 s. "
        "Model densities average 10 random seeds; mass outside the displayed range is not renormalized.",
        ha="center",
        va="bottom",
        fontsize=8.5,
        style="italic",
    )
    fig.tight_layout(rect=[0.02, 0.065, 0.98, 0.91])
    _save(fig, output_dir, "observed_rt_distribution_density_four_panel")


def _ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray(values, dtype=float))
    y = np.arange(1, len(x) + 1, dtype=float) / len(x)
    return x, y


def plot_ecdf(human: pd.DataFrame, model: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharex=True, sharey=True)
    for row, group in enumerate(GROUPS):
        for col, condition in enumerate(CONDITIONS):
            ax = axes[row, col]
            h = human.loc[
                (human["analysis_group"] == group) & (human["congruency"] == condition),
                "true_rt",
            ].to_numpy(float)
            m = model.loc[
                (model["analysis_group"] == group) & (model["congruency"] == condition),
                "model_rt",
            ].to_numpy(float)
            hx, hy = _ecdf(h)
            mx, my = _ecdf(m)
            ax.step(hx, hy, where="post", color=HUMAN_COLOR, label="Human")
            ax.step(mx, my, where="post", color=MODEL_COLOR, linestyle="--", label="Model")
            ax.set_title(f"{GROUP_LABELS[group]} — {CONDITION_LABELS[condition]}")
            ax.set_xlim(DISPLAY_MIN, DISPLAY_MAX)
            ax.set_ylim(0, 1.01)
            ax.tick_params(direction="in")
            if col == 0:
                ax.set_ylabel("Cumulative probability")
            if row == 1:
                ax.set_xlabel("Observed RT (s)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False)
    fig.suptitle(
        "Figure 4. Cumulative held-out response-time distributions",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.005,
        "Note. Empirical cumulative distributions use all held-out trials. "
        "The model curve pools 10 equally sized random-seed distributions.",
        ha="center",
        va="bottom",
        fontsize=8.5,
        style="italic",
    )
    fig.tight_layout(rect=[0.02, 0.065, 0.98, 0.91])
    _save(fig, output_dir, "observed_rt_distribution_ecdf_four_panel")


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = (args.output_dir or run_dir / "figures_publication").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    human, model = load_held_out_trials(run_dir)
    summary = distribution_summary(human, model)
    histogram = histogram_plot_data(human, model)
    summary.to_csv(output_dir / "observed_rt_distribution_summary.csv", index=False)
    histogram.to_csv(output_dir / "observed_rt_distribution_histogram_data.csv", index=False)
    setup_style()
    plot_density(histogram, output_dir)
    plot_ecdf(human, model, output_dir)
    print(f"Wrote RT distribution figures and data to {output_dir}")


if __name__ == "__main__":
    main()
