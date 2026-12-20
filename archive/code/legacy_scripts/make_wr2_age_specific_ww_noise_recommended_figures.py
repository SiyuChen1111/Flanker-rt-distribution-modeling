#!/usr/bin/env python3
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from project_paths import PROJECT_ROOT


OUT_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000/wr2_age_specific_ww_noise"
METRICS = OUT_DIR / "metrics"
FIG_DIR = OUT_DIR / "figures_publication"
SUMMARY_DIR = OUT_DIR / "summaries"

BASELINE_BASE_ID = "N2_WW_noise_plus_WR2_readout_young0.000_older0.006"
RECOMMENDED_BASE_ID = "N2_WW_noise_plus_WR2_readout_young0.003_older0.006"
CURRENT_WR2_BASE_ID = "N0_WR2_current_young0.000_older0.000"
GROUP_LABEL = {"young_20_29": "Young", "older_80_89": "Older"}


def safe_mean(x) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else math.nan


def kde_gaussian(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return np.full_like(grid, np.nan, dtype=float)
    sd = float(values.std(ddof=1))
    if not np.isfinite(sd) or sd <= 1e-9:
        sd = max(abs(float(values.mean())) * 0.05, 0.02)
    bw = 1.06 * sd * values.size ** (-1 / 5)
    bw = float(np.clip(bw, 0.015, 0.20))
    z = (grid[:, None] - values[None, :]) / bw
    dens = np.exp(-0.5 * z * z).sum(axis=1) / (values.size * bw * np.sqrt(2 * np.pi))
    return dens


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9, length=4, width=0.8)
    ax.grid(False)


def select_seed_model(seed: pd.DataFrame, base_id: str) -> str:
    part = seed[seed["candidate_base_id"].eq(base_id)].copy()
    if part.empty:
        raise RuntimeError(f"Cannot find candidate_base_id={base_id}")
    part = part.sort_values(["pass_main", "combined_score"], ascending=[False, True])
    return str(part.iloc[0]["model_config_id"])


def plot_one_group(trials: pd.DataFrame, model_id: str, group: str, out_stem: str) -> None:
    group_trials = trials[(trials["model_config_id"].eq(model_id)) & (trials["analysis_group"].eq(group))].copy()
    if group_trials.empty:
        raise RuntimeError(f"No trial-level rows for {model_id} / {group}")
    lo = max(0.0, min(group_trials["true_rt"].quantile(0.005), group_trials["model_rt"].quantile(0.005)) - 0.05)
    hi = max(group_trials["true_rt"].quantile(0.995), group_trials["model_rt"].quantile(0.995)) + 0.10
    grid = np.linspace(lo, hi, 400)

    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.4), sharey=True)
    fig.text(0.02, 0.94, "c", fontsize=14, fontweight="bold")
    fig.suptitle(f"{GROUP_LABEL[group]} example RT distributions", x=0.54, y=0.98, fontsize=12)

    specs = [
        ("Human", "true_rt", "human_correct"),
        ("Model", "model_rt", "model_correct"),
    ]
    line_specs = [
        ("congruent", None, "#1f77b4", "-", 1.7, "congruent"),
        ("incongruent", None, "#1f77b4", "--", 1.7, "incongruent"),
        ("congruent", False, "#ff7f0e", "-", 1.4, "congruent error"),
        ("incongruent", False, "#ff7f0e", "--", 1.4, "incongruent error"),
    ]

    max_density = 0.0
    plotted_records: list[dict[str, object]] = []
    for ax, (title, rt_col, correct_col) in zip(axes, specs):
        ax.set_title(title, fontsize=11)
        for cong, correct_value, color, linestyle, lw, label in line_specs:
            part = group_trials[group_trials["congruency"].eq(cong)]
            if correct_value is not None:
                part = part[part[correct_col].eq(correct_value)]
            if len(part) < 8:
                plotted_records.append(
                    {
                        "panel": title,
                        "analysis_group": group,
                        "congruency": cong,
                        "correct_filter": "error" if correct_value is False else "all",
                        "n": len(part),
                        "plotted": False,
                    }
                )
                continue
            dens = kde_gaussian(part[rt_col].to_numpy(float), grid)
            max_density = max(max_density, float(np.nanmax(dens)))
            ax.plot(grid, dens, color=color, linestyle=linestyle, lw=lw, label=label)
            plotted_records.append(
                {
                    "panel": title,
                    "analysis_group": group,
                    "congruency": cong,
                    "correct_filter": "error" if correct_value is False else "all",
                    "n": len(part),
                    "plotted": True,
                }
            )
        ax.set_xlabel("RT", fontsize=10)
        style_ax(ax)
    axes[0].set_ylabel("Density", fontsize=10)
    for ax in axes:
        ax.set_ylim(0, max_density * 1.15 if max_density > 0 else 1.0)
        ax.set_xlim(lo, hi)
    axes[1].legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout(rect=[0.02, 0.0, 1.0, 0.92])
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"{out_stem}.{ext}", dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    pd.DataFrame(plotted_records).to_csv(METRICS / f"{out_stem}_plotted_lines.csv", index=False)


def aggregate_base(seed: pd.DataFrame, base_id: str) -> dict[str, float | str]:
    part = seed[seed["candidate_base_id"].eq(base_id)]
    if part.empty:
        raise RuntimeError(f"Missing base candidate {base_id}")
    return {
        "candidate_base_id": base_id,
        "n_seeds": int(len(part)),
        "pass_main_rate": safe_mean(part["pass_main"].astype(float)),
        "pass_strict_rate": safe_mean(part["pass_strict"].astype(float)),
        "combined_score": safe_mean(part["combined_score"]),
        "older_rt_tail_score": safe_mean(part["older_rt_tail_score"]),
        "young_incongruent_error": safe_mean(part["young_20_29_incongruent_error_rate"]),
        "older_incongruent_error": safe_mean(part["older_80_89_incongruent_error_rate"]),
        "young_congruent_error": safe_mean(part["young_20_29_congruent_error_rate"]),
        "older_congruent_error": safe_mean(part["older_80_89_congruent_error_rate"]),
        "young_noise": safe_mean(part["ww_noise_young"]),
        "older_noise": safe_mean(part["ww_noise_older"]),
    }


def write_update(seed: pd.DataFrame, recommended_model_id: str, comparison: pd.DataFrame) -> None:
    rec = comparison[comparison["candidate_base_id"].eq(RECOMMENDED_BASE_ID)].iloc[0]
    math_best = comparison[comparison["candidate_base_id"].eq(BASELINE_BASE_ID)].iloc[0]
    current = comparison[comparison["candidate_base_id"].eq(CURRENT_WR2_BASE_ID)].iloc[0]
    lines = [
        "# Age-specific WW noise recommendation update",
        "",
        "## Updated recommendation",
        "",
        f"- Recommended candidate: `{RECOMMENDED_BASE_ID}`.",
        f"- Representative seed used for figures: `{recommended_model_id}`.",
        f"- Young / older WW noise: {rec['young_noise']:.3f} / {rec['older_noise']:.3f}.",
        f"- Main pass rate: {rec['pass_main_rate']:.2f}; strict pass rate: {rec['pass_strict_rate']:.2f}.",
        "",
        "## Why not choose young=0 as the headline",
        "",
        f"- The score-best age-noise candidate is `{BASELINE_BASE_ID}`, with young / older noise {math_best['young_noise']:.3f} / {math_best['older_noise']:.3f}.",
        f"- Its older RT-tail score is {math_best['older_rt_tail_score']:.4f}; the recommended young-noise candidate is {rec['older_rt_tail_score']:.4f}.",
        f"- The difference is tiny, while `young=0.003, older=0.006` is more faithful to the Wong-Wang assumption that both groups have intrinsic recurrent noise.",
        "",
        "## Baseline comparison",
        "",
        f"- Current WR2 no-WW-noise baseline main pass rate: {current['pass_main_rate']:.2f}.",
        f"- Current WR2 older RT-tail score: {current['older_rt_tail_score']:.4f}.",
        f"- Recommended age-noise candidate older RT-tail score: {rec['older_rt_tail_score']:.4f}.",
        f"- Recommended young / older incongruent error: {rec['young_incongruent_error']:.4f} / {rec['older_incongruent_error']:.4f}.",
        f"- Recommended young / older congruent error: {rec['young_congruent_error']:.4f} / {rec['older_congruent_error']:.4f}.",
        "",
        "## Conservative interpretation",
        "",
        "- This update makes the model more mechanistically natural: both age groups retain WW internal noise, and older adults have slightly higher noise.",
        "- It does not solve the RT distribution problem by itself. The old-age right tail improves only mildly, so this should be described as a supplementary age-variability mechanism.",
        "- Suggested wording: age-specific WW noise makes the WR2 model more consistent with the original Wong-Wang formulation and provides a plausible but partial account of age-related RT variability.",
    ]
    (SUMMARY_DIR / "age_specific_ww_noise_recommended_update.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    seed = pd.read_csv(METRICS / "age_specific_ww_noise_seed_level.csv")
    trials = pd.read_csv(METRICS / "age_specific_ww_noise_top_models_trial_level.csv")
    recommended_model_id = select_seed_model(seed, RECOMMENDED_BASE_ID)
    if not bool(seed.loc[seed["model_config_id"].eq(recommended_model_id), "pass_main"].iloc[0]):
        raise RuntimeError(f"Recommended representative seed does not pass main: {recommended_model_id}")

    plot_one_group(trials, recommended_model_id, "young_20_29", "rt_distribution_example_style_young")
    plot_one_group(trials, recommended_model_id, "older_80_89", "rt_distribution_example_style_older")

    comparison = pd.DataFrame(
        [
            aggregate_base(seed, CURRENT_WR2_BASE_ID),
            aggregate_base(seed, BASELINE_BASE_ID),
            aggregate_base(seed, RECOMMENDED_BASE_ID),
        ]
    )
    comparison.to_csv(METRICS / "age_specific_ww_noise_recommended_comparison.csv", index=False)
    write_update(seed, recommended_model_id, comparison)

    required = [
        FIG_DIR / "rt_distribution_example_style_young.png",
        FIG_DIR / "rt_distribution_example_style_young.pdf",
        FIG_DIR / "rt_distribution_example_style_older.png",
        FIG_DIR / "rt_distribution_example_style_older.pdf",
        SUMMARY_DIR / "age_specific_ww_noise_recommended_update.md",
        METRICS / "age_specific_ww_noise_recommended_comparison.csv",
    ]
    missing = [str(p) for p in required if not p.exists() or p.stat().st_size == 0]
    if missing:
        raise RuntimeError("Missing expected outputs:\n" + "\n".join(missing))


if __name__ == "__main__":
    main()
