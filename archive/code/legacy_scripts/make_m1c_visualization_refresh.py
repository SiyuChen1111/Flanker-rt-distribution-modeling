#!/usr/bin/env python3
"""Build a visualization-only C0v2 versus M1-C comparison package."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/vam-m1c-visual-refresh-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/vam-m1c-visual-refresh-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
DEFAULT_OUTPUT = ROOT / "artifacts/results/m1c_visualization_refresh"

AGES = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
CONDITIONS = ["congruent", "incongruent"]

BLUE = "#13245c"
ORANGE = "#8a3f27"
BLACK = "#222222"
GRAY = "#777777"
LIGHT_GRAY = "#e5e5e5"
SOURCE_COLORS = {"Human": BLACK, "C0v2": GRAY, "M1-C": BLUE}
CONDITION_COLORS = {"congruent": BLUE, "incongruent": ORANGE}

STYLE_SCRIPT = ROOT / "code/scripts/plot_model_evaluation_standard.py"
STYLE_FIGURE_DIR = ROOT / "artifacts/results/serial/history_analysis/figures/c0v2"
STYLE_MANIFEST = STYLE_FIGURE_DIR / "plot_style_manifest.json"
STYLE_CAF = STYLE_FIGURE_DIR / "caf_by_age_group.png"
STYLE_RT = STYLE_FIGURE_DIR / "rt_distributions_by_age_group.png"
STYLE_FAST = STYLE_FIGURE_DIR / "fast_error_pattern.png"

C0_TRIALS = ROOT / "artifacts/results/current/c0v2/baseline/data/c0v2_all_age_trial_level_predictions.csv"
C0_README = ROOT / "artifacts/results/current/c0v2/baseline/README.md"
C0_QA = ROOT / "artifacts/results/current/c0v2/baseline/config/qa.json"
CANONICAL_MANIFEST = ROOT / "configs/canonical_baseline_manifest.json"

M1C_ROOT = ROOT / "artifacts/results/congruent_only_lapse"
M1C_REPORT = M1C_ROOT / "FINAL_REPORT.md"
M1C_AUDIT = M1C_ROOT / "00_integrity/implementation_audit.md"
M1C_INTEGRITY = M1C_ROOT / "00_integrity/integrity_manifest.json"
M1C_QA = M1C_ROOT / "qa.json"
M1C_CAF = M1C_ROOT / "01_model/m1c_caf.csv"
M1C_BEHAVIOR = M1C_ROOT / "01_model/m1c_behavior_summary.csv"
M1C_CONTRASTS = M1C_ROOT / "01_model/m1c_condition_rt_contrasts.csv"
M1C_RT_SUMMARY = M1C_ROOT / "01_model/m1c_rt_distributions.csv"
M1C_ERROR_SOURCES = M1C_ROOT / "01_model/m1c_error_source_summary.csv"
M1C_AGE = M1C_ROOT / "02_comparison/age_group_comparison.csv"
M1C_COMPARISON = M1C_ROOT / "02_comparison/model_comparison.csv"
CONFUSION_MATRIX = ROOT / "artifacts/results/output_lapse_validation/02_model/human_congruent_output_confusion_matrix.csv"
RT_DENSITY = ROOT / "artifacts/results/output_lapse_age_group_figures_20260917/rt_density_plot_data.csv.gz"
AGE_FIGURE_README = ROOT / "artifacts/results/output_lapse_age_group_figures_20260917/README.md"

REQUIRED_SOURCES = [
    STYLE_SCRIPT,
    STYLE_MANIFEST,
    STYLE_CAF,
    STYLE_RT,
    STYLE_FAST,
    C0_TRIALS,
    C0_README,
    C0_QA,
    CANONICAL_MANIFEST,
    M1C_REPORT,
    M1C_AUDIT,
    M1C_INTEGRITY,
    M1C_QA,
    M1C_CAF,
    M1C_BEHAVIOR,
    M1C_CONTRASTS,
    M1C_RT_SUMMARY,
    M1C_ERROR_SOURCES,
    M1C_AGE,
    M1C_COMPARISON,
    CONFUSION_MATRIX,
    RT_DENSITY,
    AGE_FIGURE_README,
]


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "legend.handlelength": 4.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, figure_dir: Path, stem: str) -> list[str]:
    outputs = []
    for extension in ["png", "pdf"]:
        path = figure_dir / f"{stem}.{extension}"
        kwargs: dict[str, object] = {"bbox_inches": "tight", "facecolor": "white"}
        if extension == "pdf":
            fixed_time = datetime(2026, 9, 17, tzinfo=timezone.utc)
            kwargs["metadata"] = {
                "Creator": "make_m1c_visualization_refresh.py",
                "Producer": "Matplotlib",
                "CreationDate": fixed_time,
                "ModDate": fixed_time,
            }
        fig.savefig(path, **kwargs)
        outputs.append(relative(path))
    plt.close(fig)
    return outputs


def normalize_source(value: str) -> str:
    mapping = {"human": "Human", "M0": "C0v2", "M1-C": "M1-C"}
    if value not in mapping:
        raise ValueError(f"Unexpected source label: {value}")
    return mapping[value]


def build_caf_table() -> pd.DataFrame:
    raw = pd.read_csv(M1C_CAF)
    raw = raw[raw.model.isin(["human", "M0", "M1-C"])].copy()
    raw["source"] = raw.model.map(normalize_source)
    grouped = (
        raw.groupby(["source", "age_group", "congruency", "rt_bin"], observed=True, as_index=False)
        .agg(
            median_rt_s=("median_rt_s", "mean"),
            accuracy=("accuracy", "mean"),
            n_participants=("n_participants", "max"),
            mean_trials_per_seed=("n_trials", "mean"),
            n_seeds=("seed", "nunique"),
        )
        .rename(columns={"congruency": "condition", "rt_bin": "bin"})
    )
    order = pd.CategoricalDtype(["Human", "C0v2", "M1-C"], ordered=True)
    grouped["source"] = grouped.source.astype(order)
    return grouped.sort_values(["age_group", "condition", "bin", "source"]).reset_index(drop=True)


def build_rt_density_table() -> pd.DataFrame:
    raw = pd.read_csv(RT_DENSITY)
    raw = raw.rename(columns={"congruency": "condition", "rt_s": "rt_s"})
    human = raw[raw.source.eq("human")].copy()
    human["source"] = "Human"
    model = raw[raw.source.eq("model")].copy()
    c0 = model.copy()
    c0["source"] = "C0v2"
    m1c = model.copy()
    m1c["source"] = "M1-C"
    out = pd.concat([human, c0, m1c], ignore_index=True)
    return out[["age_group", "condition", "rt_s", "density", "source"]].sort_values(
        ["age_group", "condition", "rt_s", "source"]
    ).reset_index(drop=True)


def build_condition_summary() -> pd.DataFrame:
    raw = pd.read_csv(M1C_COMPARISON)
    raw = raw[raw.model.isin(["human", "M0", "M1-C"])].copy()
    raw["source"] = raw.model.map(normalize_source)
    numeric = [
        "congruent_error_rate",
        "incongruent_error_rate",
        "overall_error_rate",
        "delta_rt_congruent",
        "delta_rt_incongruent",
        "delta_rt_overall",
    ]
    out = raw.groupby("source", as_index=False)[numeric].mean()
    out["congruent_accuracy"] = 1 - out.congruent_error_rate
    out["incongruent_accuracy"] = 1 - out.incongruent_error_rate
    out["overall_accuracy"] = 1 - out.overall_error_rate
    for col in ["delta_rt_congruent", "delta_rt_incongruent", "delta_rt_overall"]:
        out[col.replace("delta_rt_", "error_minus_correct_rt_") + "_ms"] = out[col] * 1000
    keep = [
        "source",
        "congruent_accuracy",
        "congruent_error_rate",
        "incongruent_accuracy",
        "incongruent_error_rate",
        "overall_accuracy",
        "overall_error_rate",
        "error_minus_correct_rt_overall_ms",
        "error_minus_correct_rt_congruent_ms",
        "error_minus_correct_rt_incongruent_ms",
    ]
    return out[keep].sort_values("source", key=lambda s: s.map({"Human": 0, "C0v2": 1, "M1-C": 2})).reset_index(drop=True)


def build_age_summary() -> pd.DataFrame:
    raw = pd.read_csv(M1C_AGE)
    raw = raw[raw.model.isin(["human", "M0", "M1-C"])].copy()
    raw["source"] = raw.model.map(normalize_source)
    out = (
        raw.groupby(["source", "age_group"], as_index=False)
        .agg(
            congruent_error_rate=("congruent_error_rate", "mean"),
            incongruent_error_rate=("incongruent_error_rate", "mean"),
            overall_accuracy=("overall_accuracy", "mean"),
            error_minus_correct_rt_overall_s=("delta_rt_all_s", "mean"),
            error_minus_correct_rt_congruent_s=("delta_rt_c_s", "mean"),
            error_minus_correct_rt_incongruent_s=("delta_rt_i_s", "mean"),
            n_seeds=("seed", "nunique"),
        )
    )
    for col in [
        "error_minus_correct_rt_overall_s",
        "error_minus_correct_rt_congruent_s",
        "error_minus_correct_rt_incongruent_s",
    ]:
        out[col.replace("_s", "_ms")] = out[col] * 1000
    return out.drop(columns=[c for c in out.columns if c.endswith("_s")]).sort_values(
        ["age_group", "source"], key=lambda s: s.map({"Human": 0, "C0v2": 1, "M1-C": 2}) if s.name == "source" else s
    ).reset_index(drop=True)


def build_error_source_table() -> pd.DataFrame:
    raw = pd.read_csv(M1C_ERROR_SOURCES)
    raw = raw[raw.model.eq("M1-C")].copy()
    out = (
        raw.groupby(["scope", "error_source"], as_index=False)
        .agg(
            mean_error_count_per_seed=("count", "mean"),
            mean_fraction=("fraction", "mean"),
            mean_observed_errors_per_seed=("observed_errors", "mean"),
            n_seeds=("seed", "nunique"),
        )
        .rename(columns={"scope": "condition"})
    )
    return out.sort_values(["condition", "error_source"]).reset_index(drop=True)


def build_confusion_table() -> pd.DataFrame:
    matrix = pd.read_csv(CONFUSION_MATRIX, index_col=0)
    rows = []
    for intended, values in matrix.iterrows():
        for observed, probability in values.items():
            rows.append(
                {
                    "intended_response": intended,
                    "observed_response_given_lapse": observed,
                    "probability": float(probability),
                }
            )
    return pd.DataFrame(rows)


def build_change_table(
    caf: pd.DataFrame,
    density: pd.DataFrame,
    summary: pd.DataFrame,
    age_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add_row(
        metric: str,
        condition: str,
        age_group: str,
        c0_value: float,
        m1c_value: float,
        *,
        bin_id: float = np.nan,
        rt_s: float = np.nan,
        note: str = "",
    ) -> None:
        difference = m1c_value - c0_value if np.isfinite(c0_value) and np.isfinite(m1c_value) else np.nan
        if np.isfinite(difference) and abs(difference) <= 1e-12:
            difference = 0.0
        if not np.isfinite(c0_value) or not np.isfinite(m1c_value):
            status = "not_comparable"
        elif abs(difference) <= 1e-12:
            status = "identical"
        else:
            status = "changed"
        rows.append(
            {
                "metric": metric,
                "age_group": age_group,
                "condition": condition,
                "bin": bin_id,
                "rt_s": rt_s,
                "c0v2_value": c0_value,
                "m1c_value": m1c_value,
                "m1c_minus_c0v2": difference,
                "status": status,
                "note": note,
            }
        )

    sw = summary.set_index("source")
    for condition in CONDITIONS + ["overall"]:
        add_row(
            "error_rate",
            condition,
            "all",
            float(sw.loc["C0v2", f"{condition}_error_rate"]),
            float(sw.loc["M1-C", f"{condition}_error_rate"]),
        )
        delta_col = f"error_minus_correct_rt_{condition}_ms"
        add_row(
            "error_minus_correct_rt_ms",
            condition,
            "all",
            float(sw.loc["C0v2", delta_col]),
            float(sw.loc["M1-C", delta_col]),
            note="C0v2 congruent contrast is undefined because it has no congruent errors."
            if condition == "congruent"
            else "",
        )

    age_wide = age_summary.pivot(index="age_group", columns="source")
    for age in AGES:
        for condition in CONDITIONS:
            col = f"{condition}_error_rate"
            add_row(
                "error_rate",
                condition,
                age,
                float(age_wide.loc[age, (col, "C0v2")]),
                float(age_wide.loc[age, (col, "M1-C")]),
            )

    for condition in CONDITIONS:
        for age in ["all", *AGES]:
            cell = caf[caf.age_group.eq(age) & caf.condition.eq(condition)]
            c0 = cell[cell.source.eq("C0v2")].set_index("bin")
            m1c = cell[cell.source.eq("M1-C")].set_index("bin")
            for bin_id in sorted(set(c0.index) & set(m1c.index)):
                add_row(
                    "caf_accuracy",
                    condition,
                    age,
                    float(c0.loc[bin_id, "accuracy"]),
                    float(m1c.loc[bin_id, "accuracy"]),
                    bin_id=float(bin_id),
                )
                add_row(
                    "caf_median_rt_s",
                    condition,
                    age,
                    float(c0.loc[bin_id, "median_rt_s"]),
                    float(m1c.loc[bin_id, "median_rt_s"]),
                    bin_id=float(bin_id),
                )

    for condition in CONDITIONS:
        for age in AGES:
            cell = density[density.age_group.eq(age) & density.condition.eq(condition)]
            c0 = cell[cell.source.eq("C0v2")].set_index("rt_s")
            m1c = cell[cell.source.eq("M1-C")].set_index("rt_s")
            for rt in sorted(set(c0.index) & set(m1c.index)):
                add_row(
                    "rt_density",
                    condition,
                    age,
                    float(c0.loc[rt, "density"]),
                    float(m1c.loc[rt, "density"]),
                    rt_s=float(rt),
                )
    return pd.DataFrame(rows)


def caf_cell(caf: pd.DataFrame, age: str, condition: str, source: str) -> pd.DataFrame:
    return caf[
        caf.age_group.eq(age) & caf.condition.eq(condition) & caf.source.eq(source)
    ].sort_values("bin")


def density_cell(density: pd.DataFrame, age: str, condition: str, source: str) -> pd.DataFrame:
    return density[
        density.age_group.eq(age) & density.condition.eq(condition) & density.source.eq(source)
    ].sort_values("rt_s")


def condition_legend() -> list[Line2D]:
    return [
        Line2D([0], [0], color=BLUE, lw=2.2, label="Congruent"),
        Line2D([0], [0], color=ORANGE, lw=2.2, label="Incongruent"),
    ]


def source_legend(model_label: str, *, markers: bool = True) -> list[Line2D]:
    return [
        Line2D(
            [0], [0], color=BLACK, lw=2, ls="-",
            marker="o" if markers else None, markerfacecolor="white", ms=5,
            label="Human: solid" + (" + open circle" if markers else ""),
        ),
        Line2D(
            [0], [0], color=BLACK, lw=2, ls="--",
            marker="s" if markers else None, ms=5,
            label=f"{model_label}: dashed" + (" + filled square" if markers else ""),
        ),
    ]


def add_split_axis_legends(ax: plt.Axes, model_label: str, *, markers: bool = True) -> None:
    condition_key = ax.legend(
        handles=condition_legend(), title="Color = condition",
        loc="upper center", bbox_to_anchor=(0.5, 0.9),
        frameon=False, handlelength=3,
    )
    ax.add_artist(condition_key)
    ax.legend(
        handles=source_legend(model_label, markers=markers),
        title="Line = source", loc="lower center", bbox_to_anchor=(0.5, 0.1),
        frameon=False, handlelength=3,
    )


def plot_a1(caf: pd.DataFrame, figure_dir: Path) -> list[str]:
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharey=True)
    for age, ax in zip(AGES, axes.flat[:7]):
        for condition in CONDITIONS:
            color = CONDITION_COLORS[condition]
            human = caf_cell(caf, age, condition, "Human")
            model = caf_cell(caf, age, condition, "M1-C")
            ax.plot(human.median_rt_s, human.accuracy, "-o", color=color, lw=1.7, ms=4, mfc="white")
            ax.plot(model.median_rt_s, model.accuracy, "--s", color=color, lw=1.7, ms=4)
        ax.set_title(age)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("Median RT in bin (s)")
    axes[0, 0].set_ylabel("Accuracy")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 3].axis("off")
    add_split_axis_legends(axes[1, 3], "M1-C")
    fig.suptitle("CAF by age group: Human vs M1-C")
    fig.tight_layout()
    return save_figure(fig, figure_dir, "A1_caf_by_age_human_vs_m1c")


def plot_a2(density: pd.DataFrame, figure_dir: Path) -> list[str]:
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey=True)
    for age, ax in zip(AGES, axes.flat[:7]):
        for condition in CONDITIONS:
            color = CONDITION_COLORS[condition]
            human = density_cell(density, age, condition, "Human")
            model = density_cell(density, age, condition, "M1-C")
            ax.plot(
                human.rt_s * 1000,
                human.density,
                color=color,
                lw=1.8,
                ls="-",
                marker="o",
                markevery=70,
                ms=3.5,
                mfc="white",
                mew=1.1,
            )
            ax.plot(
                model.rt_s * 1000,
                model.density,
                color=color,
                lw=1.8,
                ls="--",
                marker="s",
                markevery=(35, 70),
                ms=3.2,
            )
        ax.set_title(age)
        ax.set_xlim(100, 2000)
        ax.set_xlabel("Reaction time (ms)")
    axes[0, 0].set_ylabel("Density")
    axes[1, 0].set_ylabel("Density")
    axes[1, 3].axis("off")
    add_split_axis_legends(axes[1, 3], "M1-C")
    fig.suptitle("RT distributions by age group: Human vs M1-C")
    fig.tight_layout()
    return save_figure(fig, figure_dir, "A2_rt_distributions_by_age_human_vs_m1c")


def plot_a3(caf: pd.DataFrame, figure_dir: Path) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for age, label, ax in zip(["20-29", "80-89"], ["Young adults (20-29)", "Older adults (80-89)"], axes):
        for condition in CONDITIONS:
            color = CONDITION_COLORS[condition]
            human = caf_cell(caf, age, condition, "Human")
            model = caf_cell(caf, age, condition, "M1-C")
            ax.plot(human.median_rt_s, human.accuracy, "-o", color=color, lw=2, ms=6, mfc="white", mew=1.5)
            ax.plot(model.median_rt_s, model.accuracy, "--s", color=color, lw=2, ms=5.5)
        ax.set_title(label)
        ax.set_xlabel("Median RT in bin (s)")
        ax.set_ylim(0.75, 1.01)
    axes[0].set_ylabel("Accuracy")
    fig.suptitle("CAF in the youngest and oldest age groups", y=0.99)
    condition_key = fig.legend(
        handles=condition_legend(),
        title="Color = condition",
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.29, 0.93),
        handlelength=3,
    )
    fig.add_artist(condition_key)
    fig.legend(
        handles=source_legend("M1-C"),
        title="Line and marker = source",
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.72, 0.93),
        handlelength=3,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    return save_figure(fig, figure_dir, "A3_caf_young_vs_older_human_vs_m1c")


def plot_comparison_panel(ax: plt.Axes, caf: pd.DataFrame, age: str, model: str) -> None:
    for condition in CONDITIONS:
        color = CONDITION_COLORS[condition]
        human = caf_cell(caf, age, condition, "Human")
        candidate = caf_cell(caf, age, condition, model)
        ax.plot(human.median_rt_s, human.accuracy, "-o", color=color, lw=1.45, ms=4, mfc="white")
        ax.plot(candidate.median_rt_s, candidate.accuracy, "--s", color=color, lw=1.45, ms=3.5)
    ax.set_title(f"{age}\nHuman vs {model}", fontsize=10)
    ax.set_ylim(0.75, 1.01)
    ax.set_xlabel("Median RT (s)", fontsize=9)
    ax.tick_params(labelsize=8)


def plot_b1(caf: pd.DataFrame, figure_dir: Path) -> list[str]:
    fig, axes = plt.subplots(4, 4, figsize=(15, 12), sharey=True)
    for index, age in enumerate(AGES):
        row = index // 2
        col = (index % 2) * 2
        plot_comparison_panel(axes[row, col], caf, age, "C0v2")
        plot_comparison_panel(axes[row, col + 1], caf, age, "M1-C")
        if col == 0:
            axes[row, col].set_ylabel("Accuracy")
    axes[3, 2].axis("off")
    axes[3, 3].axis("off")
    source_handles = [
        Line2D([0], [0], color=BLACK, lw=1.8, ls="-", marker="o", mfc="white", ms=5, label="Human (solid)"),
        Line2D([0], [0], color=BLACK, lw=1.8, ls="--", marker="s", ms=5, label="Model (dashed)"),
        Line2D([0], [0], color=BLUE, lw=2, label="Congruent"),
        Line2D([0], [0], color=ORANGE, lw=2, label="Incongruent"),
    ]
    axes[3, 2].legend(handles=source_handles, loc="center", frameon=False)
    axes[3, 3].text(
        0.5,
        0.55,
        "Paired panels avoid a six-curve overlay.\nThe left panel shows the parent baseline;\nthe right panel shows the output-layer extension.",
        ha="center",
        va="center",
        fontsize=10,
    )
    fig.suptitle("CAF comparison: what changes from C0v2 to M1-C", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return save_figure(fig, figure_dir, "B1_caf_by_age_human_c0v2_m1c")


def plot_zero_panel(ax: plt.Axes, values: pd.Series, title: str, ylabel: str, limit: float) -> None:
    x = np.arange(len(AGES))
    ax.plot(x, values.reindex(AGES).to_numpy(), "o-", color=BLUE, lw=1.6, ms=5)
    ax.axhline(0, color=BLACK, lw=0.8)
    ax.set_xticks(x, AGES, rotation=35, ha="right")
    ax.set_ylim(-limit, limit)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=LIGHT_GRAY, lw=0.6)
    for xx in x:
        ax.annotate("0", (xx, 0), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)


def plot_b2(change: pd.DataFrame, integrity: dict[str, object], figure_dir: Path) -> list[str]:
    caf_diff = (
        change[
            change.metric.eq("caf_accuracy")
            & change.condition.eq("incongruent")
            & change.age_group.isin(AGES)
        ]
        .groupby("age_group")
        .m1c_minus_c0v2.apply(lambda x: x.abs().max())
    )
    density_diff = (
        change[
            change.metric.eq("rt_density")
            & change.condition.eq("incongruent")
            & change.age_group.isin(AGES)
        ]
        .groupby("age_group")
        .m1c_minus_c0v2.apply(lambda x: x.abs().max())
    )
    error_diff = (
        change[
            change.metric.eq("error_rate")
            & change.condition.eq("incongruent")
            & change.age_group.isin(AGES)
        ]
        .set_index("age_group")
        .m1c_minus_c0v2
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    plot_zero_panel(axes[0], caf_diff, "Incongruent CAF", "Max absolute accuracy difference", 0.001)
    plot_zero_panel(axes[1], density_diff, "Incongruent RT density", "Max absolute density difference", 0.001)
    plot_zero_panel(axes[2], error_diff, "Incongruent error rate", "M1-C minus C0v2", 0.001)
    identity_rows = int(integrity["incongruent_identity_rows"])
    fig.suptitle(
        f"Incongruent invariance check: exact equality in {identity_rows:,} seed-trial comparisons",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return save_figure(fig, figure_dir, "B2_incongruent_invariance_check")


def plot_b3(summary: pd.DataFrame, age_summary: pd.DataFrame, figure_dir: Path) -> list[str]:
    sources = ["Human", "C0v2", "M1-C"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [0.8, 2.2]})
    overall = summary.set_index("source").loc[sources, "congruent_error_rate"]
    bars = axes[0].bar(sources, overall, color=[SOURCE_COLORS[s] for s in sources], width=0.65)
    axes[0].set_title("Overall")
    axes[0].set_ylabel("Participant-mean congruent error rate")
    axes[0].set_ylim(0, max(0.025, overall.max() * 1.25))
    axes[0].bar_label(bars, labels=[f"{100*v:.2f}%" for v in overall], padding=3, fontsize=9)

    x = np.arange(len(AGES))
    width = 0.24
    for offset, source in zip([-width, 0, width], sources):
        vals = age_summary[age_summary.source.eq(source)].set_index("age_group").reindex(AGES).congruent_error_rate
        axes[1].bar(x + offset, vals, width, label=source, color=SOURCE_COLORS[source])
    axes[1].set_xticks(x, AGES)
    axes[1].set_title("By age group")
    axes[1].set_ylabel("Congruent error rate")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", color=LIGHT_GRAY, lw=0.6)
    fig.suptitle("Congruent error-rate improvement")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save_figure(fig, figure_dir, "B3_congruent_error_rate_improvement")


def plot_b4(summary: pd.DataFrame, figure_dir: Path) -> list[str]:
    sources = ["Human", "C0v2", "M1-C"]
    scopes = ["overall", "congruent", "incongruent"]
    labels = ["Overall", "Congruent", "Incongruent"]
    frame = summary.set_index("source")
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(scopes))
    width = 0.24
    for offset, source in zip([-width, 0, width], sources):
        values = [frame.loc[source, f"error_minus_correct_rt_{scope}_ms"] for scope in scopes]
        bars = ax.bar(x + offset, values, width, color=SOURCE_COLORS[source], label=source)
        for rect, value in zip(bars, values):
            if np.isfinite(value):
                va = "top" if value < 0 else "bottom"
                shift = -3 if value < 0 else 3
                ax.annotate(
                    f"{value:.1f}",
                    (rect.get_x() + rect.get_width() / 2, value),
                    xytext=(0, shift),
                    textcoords="offset points",
                    ha="center",
                    va=va,
                    fontsize=8,
                )
    ax.text(x[1], -4, "N/A\n(no C0v2 errors)", ha="center", va="top", color=GRAY, fontsize=8)
    ax.axhline(0, color=BLACK, lw=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Error minus correct RT (ms)")
    ax.set_title("Fast-error summary: remaining RT residuals")
    ax.legend(frameon=False, ncol=3)
    ax.grid(axis="y", color=LIGHT_GRAY, lw=0.6)
    fig.tight_layout()
    return save_figure(fig, figure_dir, "B4_fast_error_summary")


def plot_b5(error_sources: pd.DataFrame, figure_dir: Path) -> list[str]:
    rows = ["Congruent", "Incongruent"]
    columns = ["Output lapse", "Internal decision error"]
    mapping = {
        ("congruent", "CONGRUENT_OUTPUT_LAPSE"): (0, 0),
        ("incongruent", "INCONGRUENT_INTERNAL_DECISION_ERROR"): (1, 1),
    }
    fractions = np.zeros((2, 2), dtype=float)
    counts = np.zeros((2, 2), dtype=float)
    for _, record in error_sources.iterrows():
        key = (record.condition, record.error_source)
        if key in mapping:
            row, col = mapping[key]
            fractions[row, col] = record.mean_fraction
            counts[row, col] = record.mean_error_count_per_seed

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.invert_yaxis()
    ax.set_xticks([0.5, 1.5], columns)
    ax.set_yticks([0.5, 1.5], rows)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for row in range(2):
        for col in range(2):
            value = fractions[row, col]
            if value > 0:
                color = BLUE if col == 0 else ORANGE
                text_color = "white"
                label = f"{100*value:.0f}%\n{counts[row, col]:.1f} errors/seed"
            else:
                color = "#f2f2f2"
                text_color = GRAY
                label = "0%"
            ax.add_patch(Rectangle((col, row), 1, 1, facecolor=color, edgecolor="white", lw=3))
            ax.text(col + 0.5, row + 0.5, label, ha="center", va="center", color=text_color, fontsize=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("M1-C error-source decomposition", pad=42)
    fig.text(
        0.5,
        0.02,
        "Congruent errors enter after commitment through the lapse layer; incongruent errors remain internal conflict errors.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.03, 0.08, 0.97, 0.95))
    return save_figure(fig, figure_dir, "B5_error_source_decomposition")


def write_style_audit(path: Path) -> None:
    path.write_text(
        """# C0v2 visualization style audit

## Canonical template

The canonical comparison template is the standardized C0v2 set in `artifacts/results/serial/history_analysis/figures/c0v2/`, generated by `code/scripts/plot_model_evaluation_standard.py`. The key reference figures are `caf_by_age_group`, `rt_distributions_by_age_group`, and `fast_error_pattern`. This set was selected because it has an explicit style manifest and is the shared seven-age renderer used by later model comparisons. The mechanism-defining two-age C0v2 figures remain scientific provenance, but they are not the seven-age layout template used here.

## Visual conventions

- Seven age groups use a 2 x 4 panel layout; the eighth panel holds the legend.
- Congruent trials are deep blue (`#13245c`); incongruent trials are brown (`#8a3f27`).
- Human curves are solid and model curves are dashed. The readability revision adds hollow circles for human CAF points and filled squares for model CAF points, longer legend samples, and explicit solid/dashed legend labels. RT density curves remain unmarked.
- Figures use a white background, restrained titles, no top/right spines, and physical RT coordinates.
- CAF values use five within-participant RT bins and plot the participant-mean median RT against participant-mean accuracy.
- RT density panels use the same age order and condition colors; model censoring is respected.

## Data inputs

- Canonical style source: `artifacts/results/serial/history_analysis/runs/evidence_screen/C0v2/trials.csv.gz` and the saved figure tables beside the canonical figures.
- Current C0v2 parent used for this comparison: `artifacts/results/current/c0v2/baseline/data/c0v2_all_age_trial_level_predictions.csv`.
- Current M1-C comparison data: `artifacts/results/congruent_only_lapse/01_model/` and `02_comparison/`.
- Full-human age-group RT density support: `artifacts/results/output_lapse_age_group_figures_20260917/rt_density_plot_data.csv.gz`.

The older internal label `M0` inside the M1-C result bundle is the no-lapse replay of the canonical C0v2 input table. It is relabeled `C0v2` in every output produced here; it is not the archived historical `M0_fast_error_baseline`.
""",
        encoding="utf-8",
    )


def write_interpretation(
    path: Path,
    summary: pd.DataFrame,
    change: pd.DataFrame,
    integrity: dict[str, object],
) -> None:
    values = summary.set_index("source")
    human_c = 100 * values.loc["Human", "congruent_error_rate"]
    c0_c = 100 * values.loc["C0v2", "congruent_error_rate"]
    m1c_c = 100 * values.loc["M1-C", "congruent_error_rate"]
    human_i = 100 * values.loc["Human", "incongruent_error_rate"]
    c0_i = 100 * values.loc["C0v2", "incongruent_error_rate"]
    m1c_i = 100 * values.loc["M1-C", "incongruent_error_rate"]
    human_dc = values.loc["Human", "error_minus_correct_rt_congruent_ms"]
    m1c_dc = values.loc["M1-C", "error_minus_correct_rt_congruent_ms"]
    human_di = values.loc["Human", "error_minus_correct_rt_incongruent_ms"]
    m1c_di = values.loc["M1-C", "error_minus_correct_rt_incongruent_ms"]
    incongruent_changes = change[change.condition.eq("incongruent") & change.status.ne("not_comparable")]
    max_i_change = incongruent_changes.m1c_minus_c0v2.abs().max()
    identity_rows = int(integrity["incongruent_identity_rows"])
    path.write_text(
        f"""# M1-C visualization interpretation

## What M1-C adds

M1-C keeps C0v2 as the decision model and adds one post-commitment, congruent-only output lapse. The lapse rate is 0.019 and the wrong response is drawn from a frozen, non-uniform human congruent-error confusion matrix. It is therefore not a uniform random lapse and it does not alter evidence, competition, commitment time, or RT.

## Main improvement

The clearest result is Figure B3. Human congruent error rate is {human_c:.2f}%, C0v2 is {c0_c:.2f}%, and M1-C is {m1c_c:.2f}%. Figures A1 and B1 show the same improvement in the familiar age-group CAF format: C0v2's congruent curve is fixed at perfect accuracy, whereas M1-C produces rare congruent errors near the human aggregate rate.

## What is preserved

Incongruent behavior is unchanged by construction and by saved-output verification. C0v2 and M1-C incongruent error rates are both {c0_i:.2f}% (human: {human_i:.2f}%). Figure B2 shows zero differences in incongruent CAF, RT density, and age-specific error rate; the integrity audit also reports exact equality across {identity_rows:,} seed-trial comparisons. The largest saved incongruent comparison difference in the tidy change table is {max_i_change:.12g}.

## Remaining mismatches

M1-C broadens behavioral coverage but does not repair decision timing. The human congruent error-minus-correct RT difference is {human_dc:.2f} ms, compared with {m1c_dc:.2f} ms for M1-C, because the output lapse is independent of RT. The human incongruent contrast is {human_di:.2f} ms versus {m1c_di:.2f} ms for M1-C, and the age-specific incongruent CAF shapes remain imperfect. Long RT tails, participant heterogeneity, and serial dependence are also outside this extension.

## Figure guide

- A1 and A2 place M1-C in the canonical C0v2 seven-age CAF and RT layouts.
- A3 provides the established youngest-versus-oldest compact CAF view.
- B1 uses paired panels rather than a six-curve overlay: Human vs C0v2 is placed immediately beside Human vs M1-C for each age group.
- B2 is the direct invariance check for incongruent trials.
- B3 is the main improvement figure.
- B4 shows that RT residuals remain, especially for congruent errors.
- B5 shows the intended decomposition: congruent errors come from the output lapse, while incongruent errors remain internal conflict errors.

These results support a minimal response-layer augmentation of C0v2. They do not support calling M1-C a new incongruent decision mechanism or a final held-out population fit.
""",
        encoding="utf-8",
    )


def write_figure_notes(path: Path) -> None:
    path.write_text(
        """# Figure notes

- A1, A2, A3, and B1 use one source convention throughout: Human is a solid line with open circles; model curves are dashed lines with filled squares. Color continues to encode congruent versus incongruent condition.
- A3 is retained because the youngest-versus-oldest CAF format already exists in the current output-lapse figure family and is consistent with the canonical style.
- A3 compares Human with M1-C only; it does not compare C0v2 with M1-C. Human and model CAF bins are formed separately within source, participant, and condition, so their median-RT x coordinates can differ.
- B1 uses paired Human-vs-parent and Human-vs-extension panels. This is more readable than placing six curves in every age panel.
- B2 reports direct zero differences rather than relying on visual overlap alone.
- B4 leaves the C0v2 congruent RT contrast undefined because C0v2 has no congruent errors.
- B5 reports the saved M1-C source labels and ten-seed mean counts. It does not imply that biological response slips occur only on congruent trials.
""",
        encoding="utf-8",
    )


def validate_outputs(
    output: Path,
    caf: pd.DataFrame,
    density: pd.DataFrame,
    summary: pd.DataFrame,
    age_summary: pd.DataFrame,
    change: pd.DataFrame,
    integrity: dict[str, object],
) -> dict[str, object]:
    if set(caf.source.astype(str)) != {"Human", "C0v2", "M1-C"}:
        raise AssertionError("CAF sources are incomplete")
    if set(density.source) != {"Human", "C0v2", "M1-C"}:
        raise AssertionError("RT density sources are incomplete")
    if set(summary.source) != {"Human", "C0v2", "M1-C"}:
        raise AssertionError("Summary sources are incomplete")
    if set(age_summary.age_group) != set(AGES):
        raise AssertionError("Age summary is incomplete")
    if not bool(integrity["incongruent_identity_all"]):
        raise AssertionError("Upstream incongruent identity audit did not pass")
    if not bool(integrity["incongruent_caf_exact"]):
        raise AssertionError("Upstream incongruent CAF identity audit did not pass")
    if not bool(integrity["no_incongruent_lapse"]):
        raise AssertionError("An incongruent lapse was found upstream")

    incongruent = change[
        change.condition.eq("incongruent")
        & change.metric.isin(["error_rate", "caf_accuracy", "caf_median_rt_s", "rt_density"])
    ]
    max_incongruent_difference = float(incongruent.m1c_minus_c0v2.abs().max())
    if max_incongruent_difference > 1e-12:
        raise AssertionError(f"Incongruent outputs changed: {max_incongruent_difference}")

    expected_figures = [
        "A1_caf_by_age_human_vs_m1c",
        "A2_rt_distributions_by_age_human_vs_m1c",
        "A3_caf_young_vs_older_human_vs_m1c",
        "B1_caf_by_age_human_c0v2_m1c",
        "B2_incongruent_invariance_check",
        "B3_congruent_error_rate_improvement",
        "B4_fast_error_summary",
        "B5_error_source_decomposition",
    ]
    missing = [
        str(output / "figures" / f"{stem}.{ext}")
        for stem in expected_figures
        for ext in ["png", "pdf"]
        if not (output / "figures" / f"{stem}.{ext}").is_file()
    ]
    if missing:
        raise AssertionError(f"Missing generated figures: {missing}")
    return {
        "passed": True,
        "max_incongruent_difference": max_incongruent_difference,
        "incongruent_identity_rows": int(integrity["incongruent_identity_rows"]),
        "figure_files": len(expected_figures) * 2,
        "tidy_tables": 7,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    missing_sources = [relative(path) for path in REQUIRED_SOURCES if not path.is_file()]
    if missing_sources:
        raise FileNotFoundError("Missing required input files:\n" + "\n".join(missing_sources))
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing result bundle: {output}")

    data_dir = output / "data"
    figure_dir = output / "figures"
    data_dir.mkdir(parents=True)
    figure_dir.mkdir(parents=True)
    setup_style()

    caf = build_caf_table()
    density = build_rt_density_table()
    summary = build_condition_summary()
    age_summary = build_age_summary()
    error_sources = build_error_source_table()
    confusion = build_confusion_table()
    change = build_change_table(caf, density, summary, age_summary)

    tables = {
        "caf_by_age.csv": caf,
        "rt_density_by_age.csv": density,
        "condition_summary_metrics.csv": summary,
        "age_group_summary_metrics.csv": age_summary,
        "change_only_c0v2_vs_m1c.csv": change,
        "m1c_error_source_summary.csv": error_sources,
        "m1c_response_confusion_matrix.csv": confusion,
    }
    for name, frame in tables.items():
        frame.to_csv(data_dir / name, index=False)

    integrity = json.loads(M1C_INTEGRITY.read_text(encoding="utf-8"))
    figures: list[str] = []
    figures += plot_a1(caf, figure_dir)
    figures += plot_a2(density, figure_dir)
    figures += plot_a3(caf, figure_dir)
    figures += plot_b1(caf, figure_dir)
    figures += plot_b2(change, integrity, figure_dir)
    figures += plot_b3(summary, age_summary, figure_dir)
    figures += plot_b4(summary, figure_dir)
    figures += plot_b5(error_sources, figure_dir)

    write_style_audit(output / "00_style_audit.md")
    write_interpretation(output / "01_interpretation_memo.md", summary, change, integrity)
    write_figure_notes(figure_dir / "README.md")

    qa = validate_outputs(output, caf, density, summary, age_summary, change, integrity)
    source_roles = {
        relative(STYLE_SCRIPT): "canonical plotting implementation",
        relative(STYLE_MANIFEST): "canonical style rules",
        relative(STYLE_CAF): "canonical CAF visual reference",
        relative(STYLE_RT): "canonical RT visual reference",
        relative(STYLE_FAST): "canonical fast-error visual reference",
        relative(C0_TRIALS): "canonical C0v2 seven-age parent table",
        relative(C0_README): "C0v2 scope and interpretation",
        relative(C0_QA): "C0v2 validation status",
        relative(CANONICAL_MANIFEST): "canonical model identity",
        relative(M1C_REPORT): "latest M1-C result interpretation",
        relative(M1C_AUDIT): "M1-C implementation audit",
        relative(M1C_INTEGRITY): "M1-C exact identity checks",
        relative(M1C_QA): "M1-C validation status",
        relative(M1C_CAF): "Human, parent, and M1-C CAF values",
        relative(M1C_BEHAVIOR): "behavior summary provenance",
        relative(M1C_CONTRASTS): "error-minus-correct RT contrasts",
        relative(M1C_RT_SUMMARY): "RT distribution summary provenance",
        relative(M1C_ERROR_SOURCES): "M1-C error-source decomposition",
        relative(M1C_AGE): "age-specific behavior and RT contrasts",
        relative(M1C_COMPARISON): "top-level Human, parent, and M1-C comparison",
        relative(CONFUSION_MATRIX): "frozen non-uniform lapse response mapping",
        relative(RT_DENSITY): "full-human and RT-invariant model density support",
        relative(AGE_FIGURE_README): "density/CAF aggregation scope",
    }
    manifest = {
        "package": "m1c_visualization_refresh",
        "generated_on": "2026-09-17",
        "purpose": "visualization-only comparison of C0v2 and M1-C",
        "upstream_models_modified": False,
        "new_fit_created": False,
        "missing_files": [],
        "source_files": [
            {"path": relative(path), "role": source_roles[relative(path)], "sha256": sha256(path)}
            for path in REQUIRED_SOURCES
        ],
        "scripts": {
            "created": [relative(Path(__file__))],
            "style_reference_reused": [relative(STYLE_SCRIPT)],
        },
        "tables": [relative(data_dir / name) for name in tables],
        "figures": figures,
        "documents": [
            relative(output / "00_style_audit.md"),
            relative(output / "01_interpretation_memo.md"),
            relative(figure_dir / "README.md"),
        ],
        "assumptions": [
            "The M0 label inside the congruent_only_lapse bundle is the no-lapse replay of the canonical C0v2 input table and is relabeled C0v2 here.",
            "M1-C summaries average ten fixed seeds; Human and C0v2 each have one deterministic summary row.",
            "The saved model RT density is reused for both C0v2 and M1-C because the congruent-only lapse changes response identity only and leaves every RT unchanged.",
            "Human summaries use the frozen full cleaned 75-participant dataset; model summaries use the seven-age representative set with 5,000 selected trials per age group.",
            "The single no-crossing 70-79 model trial remains censored and is not treated as an observed RT.",
            "The 40-49 and 80-89 human age groups each contain four participants, so age-specific interpretation remains descriptive.",
            "B1 uses paired Human-vs-C0v2 and Human-vs-M1-C panels to avoid an unreadable six-curve overlay.",
        ],
        "qa": qa,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), **qa}, indent=2))


if __name__ == "__main__":
    main()
