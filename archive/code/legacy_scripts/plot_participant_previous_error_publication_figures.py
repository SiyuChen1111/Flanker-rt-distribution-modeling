#!/usr/bin/env python3
"""Create a compact publication figure set for the previous-error result.

The script only visualizes completed human-audit outputs. It reads no cognitive
model prediction and does not modify C0v2 or any model parameter.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "artifacts/results/human/errors/participants"
DEFAULT_OUTPUT = ROOT / "artifacts/results/human/errors/participant_figures"
SEED = 20260815
N_BOOTSTRAP = 10_000

ACCENT = "#0072B2"       # Okabe-Ito blue
ACCENT_LIGHT = "#56B4E9"
NEUTRAL = "#767676"
LIGHT = "#D9D9D9"
DARK = "#222222"
NEGATIVE = "#B3B3B3"


def setup_style() -> None:
    """APA-like, print-safe defaults for all figures."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10.5,
        "axes.labelsize": 11,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "figure.titlesize": 12,
        "axes.linewidth": .8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "lines.linewidth": 1.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def pp(value: float, decimals: int = 1) -> str:
    return f"{100 * value:.{decimals}f} pp"


def pct_axis(value: float, _position: int) -> str:
    return f"{100 * value:.0f}%"


def pp_axis(value: float, _position: int) -> str:
    return f"{100 * value:.0f}"


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    values = np.asarray(values, float)
    draw = rng.choice(values, size=(N_BOOTSTRAP, len(values)), replace=True).mean(axis=1)
    return tuple(np.quantile(draw, [.025, .975]))


def add_figure_title(fig: plt.Figure, number: int, title: str) -> None:
    fig.suptitle(f"Figure {number}. {title}", x=.06, y=.985, ha="left", fontweight="bold")


def add_note(fig: plt.Figure, note: str, y: float = .008) -> None:
    fig.text(.06, y, r"$\it{Note.}$ " + note, ha="left", va="bottom", fontsize=8.5, color="#444444")


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-.12, 1.04, label, transform=ax.transAxes, fontsize=11.5, fontweight="bold", va="bottom")


def save_figure(fig: plt.Figure, output: Path, stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def load_inputs(input_dir: Path) -> dict[str, pd.DataFrame]:
    files = {
        "details": "participant_effect_details.csv",
        "heterogeneity": "participant_effect_heterogeneity.csv",
        "models": "nested_model_comparison.csv",
        "participant_cv": "crossvalidated_model_metrics.csv",
        "null_sims": "participant_null_simulation_summary.csv",
        "null_comparison": "participant_null_simulation_observed_comparison.csv",
    }
    data = {name: pd.read_csv(input_dir / filename) for name, filename in files.items()}
    if len(data["null_sims"]) != 300:
        raise AssertionError("Expected the completed 300 participant-only simulations")
    previous = data["details"][data["details"].effect.eq("previous_error")]
    if len(previous) != 75:
        raise AssertionError("Expected one previous-error contrast for each of 75 participants")
    return data


def build_helper_tables(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    details = data["details"]
    previous = details[details.effect.eq("previous_error")].copy()
    hetero = data["heterogeneity"].set_index("effect")

    condition_rows = []
    for label, column in [
        ("Previous trial correct", "shrunk_reference_rate"),
        ("Previous trial error", "shrunk_high_rate"),
    ]:
        values = previous[column].to_numpy(float)
        low, high = bootstrap_mean_ci(values, rng)
        condition_rows.append({
            "condition": label, "participant_mean_shrunk_risk": values.mean(),
            "participant_bootstrap_ci_low": low, "participant_bootstrap_ci_high": high,
            "n_participants": len(values),
        })
    conditional = pd.DataFrame(condition_rows)

    selected = ["previous_error", "rt_fastest_quintile", "target_D", "layout_0"]
    labels = {
        "previous_error": "Previous trial error",
        "rt_fastest_quintile": "Current RT: fastest quintile",
        "target_D": "Current target: down",
        "layout_0": "Current layout: 0",
    }
    effect_summary = hetero.loc[selected].reset_index()
    effect_summary["display_label"] = effect_summary.effect.map(labels)
    effect_summary["highlight"] = effect_summary.effect.eq("previous_error")

    participants = previous.sort_values("shrunk_risk_difference").reset_index(drop=True)
    participants["participant_rank"] = np.arange(1, len(participants) + 1)
    participants["approx_ci_low"] = participants.shrunk_risk_difference - 1.96 * participants.posterior_risk_difference_sd
    participants["approx_ci_high"] = participants.shrunk_risk_difference + 1.96 * participants.posterior_risk_difference_sd
    participants["positive_effect"] = participants.shrunk_risk_difference.gt(0)

    null = data["null_sims"][["simulation", "previous_error_risk_difference"]].copy()
    observed_row = data["null_comparison"].loc[
        data["null_comparison"].statistic.eq("previous_error_risk_difference")
    ].iloc[0]
    null["observed_previous_error_risk_difference"] = observed_row.observed
    null["null_mean"] = observed_row.null_mean
    null["null_ci_low"] = observed_row.null_ci_low
    null["null_ci_high"] = observed_row.null_ci_high
    null["observed_z_vs_null"] = observed_row.observed_z_vs_null
    null["simulation_p"] = observed_row.two_sided_simulation_p

    models = data["models"].copy()
    names = {
        "M0_subject_baseline": "Participant only",
        "M1_subject_plus_rt": "+ RT",
        "M2_subject_plus_stimulus": "+ Stimulus",
        "M3_subject_plus_history": "+ History",
        "M4_full_structured": "Full structured",
    }
    models["display_label"] = models.model.map(names)
    models["log_loss_improvement"] = -models.delta_log_loss_vs_m0
    models["improvement_ci_low"] = -models.participant_bootstrap_delta_log_loss_ci_high
    models["improvement_ci_high"] = -models.participant_bootstrap_delta_log_loss_ci_low
    model_order = list(names)
    models["order"] = models.model.map({name: i for i, name in enumerate(model_order)})
    models = models.sort_values("order")

    summary = pd.DataFrame([{
        "mean_risk_after_previous_correct": conditional.iloc[0].participant_mean_shrunk_risk,
        "mean_risk_after_previous_error": conditional.iloc[1].participant_mean_shrunk_risk,
        "mean_previous_error_risk_difference": hetero.loc["previous_error", "population_mean_shrunk_risk_difference"],
        "risk_difference_ci_low": hetero.loc["previous_error", "population_mean_ci_low"],
        "risk_difference_ci_high": hetero.loc["previous_error", "population_mean_ci_high"],
        "participants_positive": int(participants.positive_effect.sum()),
        "n_participants": len(participants),
        "proportion_positive": participants.positive_effect.mean(),
        "observed_null_statistic": observed_row.observed,
        "null_mean": observed_row.null_mean,
        "null_ci_low": observed_row.null_ci_low,
        "null_ci_high": observed_row.null_ci_high,
        "observed_z_vs_null": observed_row.observed_z_vs_null,
        "history_log_loss_improvement": models.loc[models.model.eq("M3_subject_plus_history"), "log_loss_improvement"].iloc[0],
        "full_log_loss_improvement": models.loc[models.model.eq("M4_full_structured"), "log_loss_improvement"].iloc[0],
        "bootstrap_seed": SEED,
        "n_bootstrap": N_BOOTSTRAP,
    }])
    return {
        "figure1_conditional_risks": conditional,
        "figure1_effect_summary": effect_summary,
        "figure2_participant_previous_error_effects": participants,
        "figure3_previous_error_null_distribution": null,
        "figure4_model_log_loss_improvement": models,
        "figure5_summary_values": summary,
    }


def figure1(output: Path, tables: dict[str, pd.DataFrame]) -> None:
    conditional = tables["figure1_conditional_risks"]
    effects = tables["figure1_effect_summary"].iloc[::-1].reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.9), gridspec_kw={"width_ratios": [1, 1.45]})
    fig.subplots_adjust(left=.10, right=.98, top=.82, bottom=.25, wspace=.48)
    add_figure_title(fig, 1, "Previous-trial errors elevate current congruent-error risk")

    ax = axes[0]
    x = np.arange(2)
    y = conditional.participant_mean_shrunk_risk.to_numpy()
    yerr = np.vstack([y - conditional.participant_bootstrap_ci_low, conditional.participant_bootstrap_ci_high - y])
    ax.errorbar(x, y, yerr=yerr, fmt="o", ms=8, capsize=4, color=ACCENT, ecolor=DARK, zorder=3)
    ax.plot(x, y, color=ACCENT_LIGHT, lw=1.5, zorder=2)
    for xi, yi in zip(x, y):
        ax.text(xi, yi + .006, f"{100 * yi:.2f}%", ha="center", fontweight="bold", color=DARK)
    ax.set_xticks(x, ["Previous\ncorrect", "Previous\nerror"])
    ax.set_ylabel("Current congruent-error risk")
    ax.yaxis.set_major_formatter(FuncFormatter(pct_axis))
    ax.set_ylim(0, .075)
    ax.yaxis.set_major_locator(MultipleLocator(.02))
    ax.tick_params(direction="in")
    panel_label(ax, "A")

    ax = axes[1]
    y_pos = np.arange(len(effects))
    mean = effects.population_mean_shrunk_risk_difference.to_numpy()
    low = effects.population_mean_ci_low.to_numpy()
    high = effects.population_mean_ci_high.to_numpy()
    colors = np.where(effects.highlight, ACCENT, NEUTRAL)
    ax.hlines(y_pos, low, high, color=colors, lw=2)
    ax.scatter(mean, y_pos, color=colors, s=np.where(effects.highlight, 54, 32), zorder=3)
    ax.axvline(0, color=DARK, lw=.8)
    ax.set_yticks(y_pos, effects.display_label)
    ax.set_xlabel("Within-participant risk difference\n(percentage points)")
    ax.xaxis.set_major_formatter(FuncFormatter(pp_axis))
    ax.set_xlim(-.012, .052)
    ax.xaxis.set_major_locator(MultipleLocator(.01))
    ax.tick_params(direction="in")
    key = effects[effects.highlight].iloc[0]
    ax.annotate(
        f"+{100 * key.population_mean_shrunk_risk_difference:.1f} pp\n95% CI [{100 * key.population_mean_ci_low:.1f}, {100 * key.population_mean_ci_high:.1f}]",
        xy=(key.population_mean_shrunk_risk_difference, effects.index[effects.highlight][0]),
        xytext=(.028, effects.index[effects.highlight][0] - .85),
        arrowprops={"arrowstyle": "-", "color": ACCENT, "lw": 1}, color=ACCENT, fontsize=9,
    )
    panel_label(ax, "B")
    add_note(fig, "Points are participant-level empirical-Bayes estimates; intervals summarize uncertainty across participants. N = 75.")
    save_figure(fig, output, "fig1_previous_error_main_effect")


def figure2(output: Path, tables: dict[str, pd.DataFrame]) -> None:
    data = tables["figure2_participant_previous_error_effects"]
    fig, ax = plt.subplots(figsize=(6.9, 7.4))
    fig.subplots_adjust(left=.14, right=.97, top=.90, bottom=.14)
    add_figure_title(fig, 2, "The previous-error effect is shared across participants")
    y = data.participant_rank.to_numpy()
    colors = np.where(data.positive_effect, ACCENT, NEGATIVE)
    ax.hlines(y, data.approx_ci_low, data.approx_ci_high, color=colors, alpha=.48, lw=.8)
    ax.scatter(data.shrunk_risk_difference, y, color=colors, s=19, edgecolor="white", linewidth=.25, zorder=3)
    ax.axvline(0, color=DARK, lw=.9)
    ax.axvline(data.shrunk_risk_difference.mean(), color=ACCENT, lw=1.2, ls="--")
    ax.set_xlabel("Increase in current congruent-error risk after a previous error\n(percentage points)")
    ax.xaxis.set_major_formatter(FuncFormatter(pp_axis))
    ax.set_ylabel("Participants, ordered by estimated effect")
    ax.set_yticks([1, 15, 30, 45, 60, 75])
    ax.set_ylim(0, 76)
    ax.tick_params(direction="in")
    ax.text(
        .985, .035,
        f"{data.positive_effect.sum()}/{len(data)} participants positive ({100 * data.positive_effect.mean():.1f}%)\nMean = +{100 * data.shrunk_risk_difference.mean():.1f} pp",
        transform=ax.transAxes, ha="right", va="bottom", color=ACCENT, fontweight="bold",
        bbox={"boxstyle": "round,pad=.35", "facecolor": "white", "edgecolor": ACCENT, "linewidth": .8},
    )
    add_note(fig, "Horizontal lines are approximate 95% posterior intervals for each shrunk risk difference; participants are shown by rank, not identity.")
    save_figure(fig, output, "fig2_within_participant_deltas")


def figure3(output: Path, tables: dict[str, pd.DataFrame]) -> None:
    data = tables["figure3_previous_error_null_distribution"]
    observed = data.observed_previous_error_risk_difference.iloc[0]
    null_mean = data.null_mean.iloc[0]
    low, high = data.null_ci_low.iloc[0], data.null_ci_high.iloc[0]
    z = data.observed_z_vs_null.iloc[0]
    fig, ax = plt.subplots(figsize=(7.1, 4.4))
    fig.subplots_adjust(left=.12, right=.97, top=.84, bottom=.24)
    add_figure_title(fig, 3, "Participant-specific random errors cannot reproduce the sequential effect")
    values = data.previous_error_risk_difference.to_numpy()
    ax.hist(values, bins=22, density=True, color=LIGHT, edgecolor="white", linewidth=.6, label="Participant-only simulations")
    ax.axvspan(low, high, color=ACCENT_LIGHT, alpha=.22, label="Null 95% range")
    ax.axvline(null_mean, color=NEUTRAL, lw=1.4, ls="--", label=f"Null mean: {100 * null_mean:.2f} pp")
    ax.axvline(observed, color=ACCENT, lw=3, label=f"Observed: {100 * observed:.2f} pp")
    ax.set_xlabel("Previous-error risk difference (percentage points)")
    ax.xaxis.set_major_formatter(FuncFormatter(pp_axis))
    ax.set_ylabel("Simulation density")
    ax.set_xlim(min(values.min() - .001, 0), observed + .006)
    ax.tick_params(direction="in")
    ax.legend(frameon=False, loc="upper right")
    ax.annotate(
        f"Observed effect lies {z:.1f} null SDs above the null mean",
        xy=(observed, ax.get_ylim()[1] * .28), xytext=(observed - .004, ax.get_ylim()[1] * .48),
        ha="right", color=ACCENT, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": ACCENT, "lw": 1.2},
    )
    add_note(fig, "The 300 simulations preserve participant, RT, stimulus, and sequence while redrawing errors from participant-specific baseline probabilities.")
    save_figure(fig, output, "fig3_previous_error_null_comparison")


def figure4(output: Path, tables: dict[str, pd.DataFrame]) -> None:
    data = tables["figure4_model_log_loss_improvement"].copy()
    fig, ax = plt.subplots(figsize=(7.1, 4.7))
    fig.subplots_adjust(left=.25, right=.97, top=.86, bottom=.20)
    add_figure_title(fig, 4, "Trial history provides the dominant held-out predictive gain")
    y = np.arange(len(data))[::-1]
    values = data.log_loss_improvement.to_numpy()
    low = data.improvement_ci_low.to_numpy()
    high = data.improvement_ci_high.to_numpy()
    colors = [ACCENT if m in {"M3_subject_plus_history", "M4_full_structured"} else NEUTRAL for m in data.model]
    ax.barh(y, values, color=colors, height=.58, edgecolor="none")
    xerr = np.vstack([np.maximum(0, values - low), np.maximum(0, high - values)])
    ax.errorbar(values, y, xerr=xerr, fmt="none", ecolor=DARK, capsize=3, lw=.8)
    ax.axvline(0, color=DARK, lw=.8)
    ax.set_yticks(y, data.display_label)
    ax.set_xlabel("Held-out log-loss improvement over participant-only M0")
    ax.set_xlim(-.0006, .0163)
    ax.tick_params(direction="in")
    for yi, value, model in zip(y, values, data.model):
        label = "Baseline" if model == "M0_subject_baseline" else f"{value:.4f}"
        ax.text(max(value, 0) + .00025, yi, label, va="center", fontsize=9, color=DARK)
    ax.text(.0085, y[list(data.model).index("M3_subject_plus_history")] + .42, "History", color=ACCENT, fontweight="bold", ha="center")
    add_note(fig, "Positive values indicate lower held-out log loss than M0; error bars are participant-bootstrap 95% intervals. Five temporal folds.")
    save_figure(fig, output, "fig4_incremental_predictive_value")


def figure5(output: Path, tables: dict[str, pd.DataFrame]) -> None:
    summary = tables["figure5_summary_values"].iloc[0]
    conditional = tables["figure1_conditional_risks"]
    null = tables["figure3_previous_error_null_distribution"]
    models = tables["figure4_model_log_loss_improvement"]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.55))
    fig.subplots_adjust(left=.07, right=.985, top=.77, bottom=.29, wspace=.48)
    add_figure_title(fig, 5, "Three converging tests identify within-participant sequential structure")

    ax = axes[0]
    y = conditional.participant_mean_shrunk_risk.to_numpy()
    ax.plot([0, 1], y, color=ACCENT_LIGHT, lw=1.5)
    ax.scatter([0, 1], y, color=ACCENT, s=55, zorder=3)
    ax.set_xticks([0, 1], ["Previous\ncorrect", "Previous\nerror"])
    ax.set_ylabel("Current error risk")
    ax.yaxis.set_major_formatter(FuncFormatter(pct_axis))
    ax.set_ylim(0, .07)
    ax.tick_params(direction="in")
    ax.text(.5, .064, f"+{100 * summary.mean_previous_error_risk_difference:.1f} pp", ha="center", color=ACCENT, fontweight="bold")
    ax.set_title("Conditional risk", fontsize=10.5)
    panel_label(ax, "A")

    ax = axes[1]
    positive = int(summary.participants_positive)
    ax.barh([0], [positive], color=ACCENT, height=.42)
    ax.barh([0], [int(summary.n_participants) - positive], left=[positive], color=LIGHT, height=.42)
    ax.set_xlim(0, summary.n_participants)
    ax.set_yticks([])
    ax.set_xlabel("Participants")
    ax.text(positive / 2, 0, f"{positive}/{int(summary.n_participants)} positive", ha="center", va="center", color="white", fontweight="bold")
    ax.set_title("Shared direction", fontsize=10.5)
    panel_label(ax, "B")

    ax = axes[2]
    ax.hlines(0, summary.null_ci_low, summary.null_ci_high, color=ACCENT_LIGHT, lw=10, alpha=.55)
    ax.scatter(summary.null_mean, 0, color=NEUTRAL, marker="s", s=45, zorder=3)
    ax.scatter(summary.observed_null_statistic, 0, color=ACCENT, s=70, zorder=3)
    ax.text(summary.null_mean, .12, "Null", ha="center", color=NEUTRAL, fontsize=9)
    ax.text(summary.observed_null_statistic, .12, "Observed", ha="center", color=ACCENT, fontsize=9, fontweight="bold")
    ax.set_xlabel("Risk difference (pp)")
    ax.xaxis.set_major_formatter(FuncFormatter(pp_axis))
    ax.set_yticks([])
    ax.set_ylim(-.22, .26)
    ax.set_xlim(0, summary.observed_null_statistic + .006)
    ax.set_title("Beyond participant-only null", fontsize=10.5)
    panel_label(ax, "C")
    add_note(fig, f"Participant-level estimates are shrunk; null distribution uses 300 simulations. The history model improves held-out log loss by {summary.history_log_loss_improvement:.4f}.")
    save_figure(fig, output, "fig5_compact_summary")


def write_summary(output: Path, tables: dict[str, pd.DataFrame]) -> None:
    s = tables["figure5_summary_values"].iloc[0]
    text = f"""# Previous-error visualization summary

These figures visualize completed human-only audit results. They do not refit or modify C0v2 or any cognitive-model parameter.

- **Figure 1 — main previous-error effect.** Participant-mean shrunk current congruent-error risk rises from {100*s.mean_risk_after_previous_correct:.2f}% after a correct trial to {100*s.mean_risk_after_previous_error:.2f}% after an error: **+{100*s.mean_previous_error_risk_difference:.2f} percentage points**, 95% CI [{100*s.risk_difference_ci_low:.2f}, {100*s.risk_difference_ci_high:.2f}].
- **Figure 2 — within-participant consistency.** {int(s.participants_positive)} of {int(s.n_participants)} participants (**{100*s.proportion_positive:.1f}%**) have a positive shrunk previous-error effect, showing that the result is not generated by a few outliers.
- **Figure 3 — participant-only null.** The observed previous-error risk difference is {100*s.observed_null_statistic:.2f} percentage points versus a simulated participant-only null mean of {100*s.null_mean:.2f} and 95% range [{100*s.null_ci_low:.2f}, {100*s.null_ci_high:.2f}]; the observation is {s.observed_z_vs_null:.1f} null SDs above the mean.
- **Figure 4 — held-out predictive value.** Adding history improves log loss by {s.history_log_loss_improvement:.6f} over participant-only M0, compared with much smaller RT-only and stimulus-only gains; the full model improves by {s.full_log_loss_improvement:.6f}.
- **Figure 5 — compact synthesis.** The three-panel summary combines the +{100*s.mean_previous_error_risk_difference:.1f}-point risk increase, {int(s.participants_positive)}/{int(s.n_participants)} directional consistency, and the participant-only null failure in one slide-ready visual.

## Recommendation

**Single strongest visual proof: Figure 2**, because it directly demonstrates the within-participant effect across all 75 people rather than relying on a pooled contrast. For a paper or two-slide sequence, pair **Figure 2 with Figure 3**: Figure 2 rules out a few-participant explanation, and Figure 3 rules out stable participant-specific random lapse rates. Figure 1 is the clearest opening effect-size figure; Figure 5 is best for a compact presentation summary.

## Style and uncertainty

Figures use an APA-style white background, embedded sans-serif text, the colorblind-safe Okabe-Ito blue accent, 300-DPI PNG, and vector PDF. Participant risk estimates use the completed empirical-Bayes audit. Figure 1 conditional-risk intervals use {N_BOOTSTRAP:,} participant bootstrap draws with seed {SEED}; Figure 2 participant intervals use the audit's posterior standard deviations; Figure 4 uses the audit's participant-bootstrap intervals.
"""
    (output / "visuals_summary.md").write_text(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty result directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    setup_style()
    data = load_inputs(args.input_dir)
    tables = build_helper_tables(data)
    for name, table in tables.items():
        table.to_csv(args.output_dir / f"{name}.csv", index=False)
    figure1(args.output_dir, tables)
    figure2(args.output_dir, tables)
    figure3(args.output_dir, tables)
    figure4(args.output_dir, tables)
    figure5(args.output_dir, tables)
    write_summary(args.output_dir, tables)
    qa = {
        "analysis": "publication visualization of participant-level previous-error effect",
        "input_dir": str(args.input_dir.relative_to(ROOT)),
        "n_participants": int(len(tables["figure2_participant_previous_error_effects"])),
        "n_null_simulations": int(len(tables["figure3_previous_error_null_distribution"])),
        "n_png": len(list(args.output_dir.glob("fig*.png"))),
        "n_pdf": len(list(args.output_dir.glob("fig*.pdf"))),
        "bootstrap_seed": SEED,
        "n_bootstrap": N_BOOTSTRAP,
        "c0v2_read_or_modified": False,
    }
    (args.output_dir / "visuals_qa.json").write_text(json.dumps(qa, indent=2))
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()
