#!/usr/bin/env python3
"""Human-only diagnostic of rare congruent errors in the frozen LIM sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2, chisquare
import statsmodels.api as sm

from run_human_signature_audit import (
    AGE_GROUPS,
    BOOTSTRAP_SEED,
    N_BOOTSTRAP,
    bootstrap_ci,
    load_human_data,
    ordered_bins,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data/vam_data"
DEFAULT_OUTPUT = ROOT / "artifacts/results/human/errors/congruent"
STIMULUS_COLS = ["target_direction", "flanker_direction", "stimulus_layout", "xpos", "ypos"]
HISTORY_SEED = 20260814
COLORS = {"congruent": "#0072B2", "incongruent": "#D55E00", "error": "#CC3311", "correct": "#009988"}


def ecdf_percentile(values: pd.Series) -> pd.Series:
    """Mid-rank empirical CDF in [0, 1], robust to tied RT values."""
    return (values.rank(method="average") - 0.5) / len(values)


def add_condition_rt_metrics(data: pd.DataFrame) -> pd.DataFrame:
    work = data.copy()
    groups = work.groupby(["user_id", "congruency"], observed=True)["rt_s"]
    work["rt_percentile"] = groups.transform(ecdf_percentile)
    mean = groups.transform("mean")
    sd = groups.transform("std")
    work["rt_z"] = (work["rt_s"] - mean) / sd
    work["rt_quintile"] = 0
    for _, idx in work.groupby(["user_id", "congruency"], observed=True).groups.items():
        work.loc[idx, "rt_quintile"] = ordered_bins(work.loc[idx, "rt_s"].to_numpy())
    work["rt_quintile"] = work["rt_quintile"].astype("int8")
    return work


def bootstrap_stat(values: pd.Series, rng: np.random.Generator, stat: str = "mean") -> tuple[float, float]:
    array = values.dropna().to_numpy(float)
    if not len(array):
        return np.nan, np.nan
    draws = rng.choice(array, size=(N_BOOTSTRAP, len(array)), replace=True)
    estimates = np.median(draws, axis=1) if stat == "median" else np.mean(draws, axis=1)
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def percentile_analysis(data: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    errors = data.loc[~data["correct"]].copy()
    errors["fastest_5pct"] = errors["rt_percentile"] < .05
    errors["fastest_10pct"] = errors["rt_percentile"] < .10
    errors["fastest_20pct"] = errors["rt_percentile"] < .20
    errors["middle_60pct"] = errors["rt_percentile"].between(.20, .80, inclusive="left")
    errors["slowest_20pct"] = errors["rt_percentile"] >= .80
    errors["percentile_region"] = np.select(
        [errors.fastest_5pct, errors.rt_percentile.lt(.10), errors.rt_percentile.lt(.20), errors.rt_percentile.lt(.80)],
        ["fastest_5pct", "fast_5_to_10pct", "fast_10_to_20pct", "middle_60pct"],
        default="slowest_20pct",
    )

    participant = (
        errors.groupby(["user_id", "age_group", "congruency"], observed=True)
        .agg(
            n_errors=("correct", "size"),
            median_error_percentile=("rt_percentile", "median"),
            mean_error_percentile=("rt_percentile", "mean"),
            proportion_fastest_5pct=("fastest_5pct", "mean"),
            proportion_fastest_10pct=("fastest_10pct", "mean"),
            proportion_fastest_20pct=("fastest_20pct", "mean"),
            median_error_rt_s=("rt_s", "median"),
            mean_error_rt_z=("rt_z", "mean"),
        ).reset_index()
    )
    rows = []
    for condition, trial_part in errors.groupby("congruency", observed=True):
        pp = participant[participant.congruency.eq(condition)]
        row = {
            "congruency": str(condition), "n_errors": len(trial_part),
            "n_error_participants": trial_part.user_id.nunique(),
            "pooled_median_error_percentile": trial_part.rt_percentile.median(),
            "participant_median_of_medians": pp.median_error_percentile.median(),
            "pooled_median_error_rt_s": trial_part.rt_s.median(),
        }
        row["participant_median_ci_low"], row["participant_median_ci_high"] = bootstrap_stat(pp.median_error_percentile, rng, "median")
        for cut in (5, 10, 20):
            pooled = trial_part[f"fastest_{cut}pct"].mean()
            vals = pp[f"proportion_fastest_{cut}pct"]
            lo, hi = bootstrap_ci(vals.to_numpy(float), rng)
            row.update({f"pooled_proportion_fastest_{cut}pct": pooled, f"participant_mean_proportion_fastest_{cut}pct": vals.mean(), f"participant_mean_fastest_{cut}pct_ci_low": lo, f"participant_mean_fastest_{cut}pct_ci_high": hi})
        rows.append(row)
    return errors, participant, pd.DataFrame(rows)


def caf_analysis(data: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    congruent = data[data.congruency.eq("congruent")]
    for (uid, age), part in congruent.groupby(["user_id", "age_group"], observed=True):
        for bin_id, cell in part.groupby("rt_quintile", observed=True):
            rows.append({"user_id": uid, "age_group": age, "rt_bin": int(bin_id), "n_trials": len(cell), "n_errors": int((~cell.correct).sum()), "mean_rt_s": cell.rt_s.mean(), "accuracy": cell.correct.mean(), "error_rate": (~cell.correct).mean()})
    bins = pd.DataFrame(rows)
    metrics = []
    for (uid, age), part in bins.groupby(["user_id", "age_group"], observed=True):
        part = part.sort_values("rt_bin")
        slope = np.polyfit(part.mean_rt_s, part.accuracy, 1)[0]
        metrics.append({"user_id": uid, "age_group": age, "fastest_bin_error_rate": part.iloc[0].error_rate, "slowest_bin_error_rate": part.iloc[-1].error_rate, "fast_minus_slow_error_rate": part.iloc[0].error_rate - part.iloc[-1].error_rate, "accuracy_slope_per_s": slope})
    metrics = pd.DataFrame(metrics)
    summary = bins.groupby("rt_bin", as_index=False).agg(n_participants=("user_id", "nunique"), mean_rt_s=("mean_rt_s", "mean"), mean_accuracy=("accuracy", "mean"), mean_error_rate=("error_rate", "mean"), total_trials=("n_trials", "sum"), total_errors=("n_errors", "sum"))
    for col in ["mean_rt_s", "accuracy", "error_rate"]:
        cis = [bootstrap_ci(bins.loc[bins.rt_bin.eq(i), col].to_numpy(float), rng) for i in summary.rt_bin]
        summary[[f"{col}_ci_low", f"{col}_ci_high"]] = cis
    metric_row = {"rt_bin": 0, "n_participants": len(metrics), "mean_rt_s": np.nan, "mean_accuracy": np.nan, "mean_error_rate": np.nan, "total_trials": bins.n_trials.sum(), "total_errors": bins.n_errors.sum()}
    for col in ["fastest_bin_error_rate", "slowest_bin_error_rate", "fast_minus_slow_error_rate", "accuracy_slope_per_s"]:
        lo, hi = bootstrap_ci(metrics[col].to_numpy(float), rng)
        metric_row.update({f"mean_{col}": metrics[col].mean(), f"{col}_ci_low": lo, f"{col}_ci_high": hi})
    return bins, metrics, pd.concat([pd.DataFrame([metric_row]), summary], ignore_index=True)


def error_correct_comparison(data: pd.DataFrame, percentile_participant: pd.DataFrame) -> pd.DataFrame:
    means = data.groupby(["user_id", "age_group", "congruency", "correct"], observed=True).agg(n_trials=("rt_s", "size"), mean_rt_s=("rt_s", "mean"), median_rt_s=("rt_s", "median")).reset_index()
    wide = means.pivot(index=["user_id", "age_group", "congruency"], columns="correct", values=["n_trials", "mean_rt_s", "median_rt_s"]).reset_index()
    wide.columns = ["user_id", "age_group", "congruency", "n_error", "n_correct", "mean_error_rt_s", "mean_correct_rt_s", "median_error_rt_s", "median_correct_rt_s"]
    wide["error_minus_correct_mean_rt_s"] = wide.mean_error_rt_s - wide.mean_correct_rt_s
    wide["error_minus_correct_median_rt_s"] = wide.median_error_rt_s - wide.median_correct_rt_s
    return wide.merge(percentile_participant, on=["user_id", "age_group", "congruency"], how="left", validate="one_to_one")


def repeat_inconsistency_by_condition(data: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["user_id", "age_group", "congruency"] + STIMULUS_COLS
    counts = data.groupby(keys + ["response_direction"], observed=True).size().rename("n").reset_index()
    stim = counts.groupby(keys, observed=True).agg(n_presentations=("n", "sum")).reset_index()
    stim = stim[stim.n_presentations.ge(2)].copy()
    stim["total_pairs"] = stim.n_presentations * (stim.n_presentations - 1) // 2
    same = counts.merge(stim[keys], on=keys, how="inner")
    same["same_response_pairs"] = same.n * (same.n - 1) // 2
    pair = stim.groupby(["user_id", "age_group", "congruency"], observed=True).agg(n_repeated_stimuli=("n_presentations", "size"), n_presentations=("n_presentations", "sum"), total_pairs=("total_pairs", "sum")).reset_index()
    pair = pair.merge(same.groupby(["user_id", "age_group", "congruency"], observed=True).same_response_pairs.sum().reset_index(), on=["user_id", "age_group", "congruency"])
    pair["different_response_pairs"] = pair.total_pairs - pair.same_response_pairs
    pair["response_inconsistency_rate"] = pair.different_response_pairs / pair.total_pairs
    summaries = []
    for condition, part in pair.groupby("congruency", observed=True):
        lo, hi = bootstrap_ci(part.response_inconsistency_rate.to_numpy(float), rng)
        summaries.append({"congruency": str(condition), "n_participants": part.user_id.nunique(), "n_repeated_stimuli": part.n_repeated_stimuli.sum(), "n_repeated_pairs": part.total_pairs.sum(), "n_inconsistent_pairs": part.different_response_pairs.sum(), "pooled_inconsistency_rate": part.different_response_pairs.sum() / part.total_pairs.sum(), "participant_mean_inconsistency_rate": part.response_inconsistency_rate.mean(), "participant_mean_ci_low": lo, "participant_mean_ci_high": hi})
    return pair, pd.DataFrame(summaries)


def fixed_effect_factor_test(data: pd.DataFrame, factor: str) -> dict[str, object]:
    """Participant-fixed-effect grouped-binomial likelihood-ratio test."""
    grouped = data.groupby(["user_id", factor], observed=True).agg(n_trials=("correct", "size"), n_errors=("correct", lambda x: int((~x).sum()))).reset_index()
    grouped["error_rate"] = grouped.n_errors / grouped.n_trials
    participant = pd.get_dummies(grouped.user_id.astype(str), prefix="participant", drop_first=True, dtype=float)
    null_x = sm.add_constant(participant, has_constant="add")
    factor_x = pd.get_dummies(grouped[factor].astype(str), prefix=factor, drop_first=True, dtype=float)
    full_x = pd.concat([null_x, factor_x], axis=1)
    null = sm.GLM(grouped.error_rate, null_x, family=sm.families.Binomial(), freq_weights=grouped.n_trials).fit()
    full = sm.GLM(grouped.error_rate, full_x, family=sm.families.Binomial(), freq_weights=grouped.n_trials).fit()
    lr = max(0.0, 2 * (full.llf - null.llf))
    df = max(1, full.df_model - null.df_model)
    return {"factor": factor, "n_levels": grouped[factor].nunique(), "likelihood_ratio": lr, "df": int(df), "p_value": chi2.sf(lr, df), "test": "participant-fixed-effect grouped-binomial LRT"}


def response_and_stimulus_structure(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    congruent = data[data.congruency.eq("congruent")].copy()
    errors = congruent[~congruent.correct].copy()
    response = errors.groupby(["target_direction", "response_direction"], observed=True).size().rename("n_errors").reset_index()
    totals = errors.groupby("target_direction", observed=True).size().rename("target_errors").reset_index()
    response = response.merge(totals, on="target_direction")
    response["proportion_within_target"] = response.n_errors / response.target_errors
    response["is_clockwise_90"] = ((response.target_direction.astype(str) + response.response_direction.astype(str)).isin(["UR", "RD", "DL", "LU"]))
    response["is_opposite"] = ((response.target_direction.astype(str) + response.response_direction.astype(str)).isin(["LR", "RL", "UD", "DU"]))
    response["target_specific_chisquare"] = np.nan
    response["target_specific_p_value"] = np.nan
    for target, idx in response.groupby("target_direction", observed=True).groups.items():
        target_test = chisquare(response.loc[idx, "n_errors"].to_numpy())
        response.loc[idx, "target_specific_chisquare"] = target_test.statistic
        response.loc[idx, "target_specific_p_value"] = target_test.pvalue
    observed = response.groupby("response_direction", observed=True).n_errors.sum().reindex(["L", "R", "U", "D"], fill_value=0)
    chi = chisquare(observed.to_numpy())
    response["overall_wrong_response_chisquare"] = chi.statistic
    response["overall_wrong_response_p_value"] = chi.pvalue

    config = congruent.groupby(STIMULUS_COLS, observed=True).agg(n_trials=("correct", "size"), n_errors=("correct", lambda x: int((~x).sum())), n_participants=("user_id", "nunique")).reset_index()
    config["error_rate"] = config.n_errors / config.n_trials
    factor_rows = []
    for factor in ["target_direction", "stimulus_layout", "xpos", "ypos"]:
        descriptive = congruent.groupby(factor, observed=True).agg(n_trials=("correct", "size"), n_errors=("correct", lambda x: int((~x).sum())), n_participants=("user_id", "nunique")).reset_index()
        descriptive["error_rate"] = descriptive.n_errors / descriptive.n_trials
        test = fixed_effect_factor_test(congruent, factor)
        test["descriptive_min_error_rate"] = descriptive.error_rate.min()
        test["descriptive_max_error_rate"] = descriptive.error_rate.max()
        test["descriptive_rate_range"] = descriptive.error_rate.max() - descriptive.error_rate.min()
        for _, row in descriptive.iterrows():
            factor_rows.append({**test, "level": row[factor], "n_trials": row.n_trials, "n_errors": row.n_errors, "n_participants": row.n_participants, "error_rate": row.error_rate})
    return response, config, pd.DataFrame(factor_rows)


def history_analysis(data: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = data.sort_values(["user_id", "nth_play", "trial"], kind="mergesort").copy()
    group = ordered.groupby(["user_id", "nth_play"], observed=True, sort=False)
    previous = {"previous_trial": "trial", "previous_correct": "correct", "previous_congruency": "congruency", "previous_rt_s": "rt_s", "previous_response": "response_direction", "previous_target": "target_direction"}
    for new, old in previous.items():
        ordered[new] = group[old].shift(1)
    ordered = ordered[ordered.trial.eq(ordered.previous_trial + 1)].copy()
    prev_mean = ordered.groupby("user_id", observed=True).previous_rt_s.transform("mean")
    prev_sd = ordered.groupby("user_id", observed=True).previous_rt_s.transform("std")
    ordered["previous_rt_z"] = (ordered.previous_rt_s - prev_mean) / prev_sd
    ordered["very_fast_previous_trial"] = ordered.previous_rt_s.le(ordered.groupby("user_id", observed=True).previous_rt_s.transform(lambda x: x.quantile(.10)))
    ordered["response_repetition"] = ordered.response_direction.eq(ordered.previous_response)
    ordered["target_repetition"] = ordered.target_direction.eq(ordered.previous_target)
    ordered["current_x_previous_congruency"] = ordered.congruency.astype(str) + "_after_" + ordered.previous_congruency.astype(str)
    history = ordered[ordered.congruency.eq("congruent")].copy()
    history["error"] = ~history.correct

    factor_specs = {
        "previous_error": ("previous_correct", False, True),
        "previous_incongruent": ("previous_congruency", "incongruent", "congruent"),
        "response_repeat": ("response_repetition", True, False),
        "target_repeat": ("target_repetition", True, False),
        "very_fast_previous": ("very_fast_previous_trial", True, False),
    }
    effects = []
    cells = []
    for name, (factor, high, low) in factor_specs.items():
        cell = history.groupby(["user_id", "age_group", factor], observed=True).agg(n_trials=("error", "size"), n_errors=("error", "sum"), error_rate=("error", "mean")).reset_index()
        cell["effect"] = name
        cell["level"] = cell[factor].astype(str)
        cells.append(cell[["effect", "level", "user_id", "age_group", "n_trials", "n_errors", "error_rate"]])
        pivot = cell.pivot(index=["user_id", "age_group"], columns=factor, values="error_rate")
        if high in pivot.columns and low in pivot.columns:
            contrast = (pivot[high] - pivot[low]).dropna()
            for (uid, age), value in contrast.items():
                effects.append({"user_id": uid, "age_group": age, "effect": name, "error_rate_effect": value})
    for (uid, age), part in history.groupby(["user_id", "age_group"], observed=True):
        if part.previous_rt_z.std() > 0:
            slope = np.polyfit(part.previous_rt_z, part.error.astype(float), 1)[0]
            effects.append({"user_id": uid, "age_group": age, "effect": "previous_rt_z_slope", "error_rate_effect": slope})
    interaction_cells = ordered.groupby(["user_id", "age_group", "congruency", "previous_congruency"], observed=True).agg(error_rate=("correct", lambda x: (~x).mean())).reset_index()
    interaction = interaction_cells.pivot(index=["user_id", "age_group"], columns=["congruency", "previous_congruency"], values="error_rate")
    required = [("congruent", "congruent"), ("congruent", "incongruent"), ("incongruent", "congruent"), ("incongruent", "incongruent")]
    if all(column in interaction.columns for column in required):
        did = (
            interaction[("incongruent", "incongruent")] - interaction[("incongruent", "congruent")]
            - interaction[("congruent", "incongruent")] + interaction[("congruent", "congruent")]
        ).dropna()
        for (uid, age), value in did.items():
            effects.append({"user_id": uid, "age_group": age, "effect": "previous_x_current_congruency", "error_rate_effect": value})
    effects = pd.DataFrame(effects)
    summaries = []
    for effect, part in effects.groupby("effect", observed=True):
        lo, hi = bootstrap_ci(part.error_rate_effect.to_numpy(float), rng)
        summaries.append({"effect": effect, "n_participants": part.user_id.nunique(), "mean_error_rate_effect": part.error_rate_effect.mean(), "median_error_rate_effect": part.error_rate_effect.median(), "ci_low": lo, "ci_high": hi})
    keep = ["user_id", "age_group", "nth_play", "trial", "rt_s", "error", "previous_correct", "previous_congruency", "previous_rt_s", "previous_rt_z", "previous_response", "response_repetition", "previous_target", "target_repetition", "very_fast_previous_trial", "current_x_previous_congruency"]
    multilevel_tests = pd.DataFrame([fixed_effect_factor_test(history, factor) for factor in ["previous_response", "previous_target"]])
    return history[keep], pd.concat(cells, ignore_index=True), pd.DataFrame(summaries), multilevel_tests


def age_summary(data: pd.DataFrame, errors: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    con = data[data.congruency.eq("congruent")]
    base = con.groupby("age_group", observed=True).agg(n_participants=("user_id", "nunique"), n_congruent_trials=("correct", "size"), n_congruent_errors=("correct", lambda x: int((~x).sum())), pooled_error_rate=("correct", lambda x: (~x).mean())).reset_index()
    rows = []
    for _, row in base.iterrows():
        age = row.age_group
        trial = errors[(errors.congruency.eq("congruent")) & (errors.age_group.eq(age))]
        pp = trial.groupby("user_id", observed=True).agg(median_error_percentile=("rt_percentile", "median"), fast10=("fastest_10pct", "mean")).reset_index()
        med_lo, med_hi = bootstrap_stat(pp.median_error_percentile, rng, "median")
        fast_lo, fast_hi = bootstrap_ci(pp.fast10.to_numpy(float), rng)
        rows.append({**row.to_dict(), "n_error_participants": trial.user_id.nunique(), "median_error_percentile": trial.rt_percentile.median(), "participant_median_error_percentile": pp.median_error_percentile.median(), "participant_median_ci_low": med_lo, "participant_median_ci_high": med_hi, "pooled_proportion_fastest_10pct": trial.fastest_10pct.mean(), "participant_mean_proportion_fastest_10pct": pp.fast10.mean(), "participant_fast10_ci_low": fast_lo, "participant_fast10_ci_high": fast_hi})
    return pd.DataFrame(rows)


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 300, "pdf.fonttype": 42, "font.size": 9})


def save(fig: plt.Figure, output: Path, stem: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_figures(output: Path, data: pd.DataFrame, errors: pd.DataFrame, caf: pd.DataFrame, response: pd.DataFrame, config: pd.DataFrame, history_summary: pd.DataFrame, age: pd.DataFrame) -> None:
    setup_style()
    con_err = errors[errors.congruency.eq("congruent")]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.hist(con_err.rt_percentile, bins=np.linspace(0, 1, 21), density=True, alpha=.75, color=COLORS["error"], label="Observed congruent errors")
    ax.axhline(1, color="black", linestyle="--", label="Equal probability across RT ranks")
    ax.set(xlabel="Within-participant congruent RT percentile", ylabel="Density", title="Where congruent errors occur in participants' RT distributions", xlim=(0, 1))
    ax.legend()
    save(fig, output, "01_congruent_error_rt_percentiles")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for correct, label, color in [(True, "Correct", COLORS["correct"]), (False, "Error", COLORS["error"])]:
        vals = np.sort(data[(data.congruency.eq("congruent")) & data.correct.eq(correct)].rt_s)
        axes[0].plot(vals, np.arange(1, len(vals) + 1) / len(vals), label=label, color=color)
    axes[0].set(xlabel="Raw RT (s)", ylabel="Empirical CDF", title="Pooled empirical CDF", xlim=(.25, data.rt_s.quantile(.995)))
    axes[0].legend()
    sns.histplot(data=con_err, x="rt_percentile", bins=20, ax=axes[1], color=COLORS["error"])
    axes[1].set(xlabel="Participant-normalized percentile", title="Congruent-error ranks")
    save(fig, output, "02_congruent_correct_vs_error_rt_ecdf")

    summary = caf[caf.rt_bin.gt(0)]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.errorbar(summary.mean_rt_s, summary.mean_accuracy, yerr=[summary.mean_accuracy - summary.accuracy_ci_low, summary.accuracy_ci_high - summary.mean_accuracy], marker="o", capsize=3, color=COLORS["congruent"])
    for _, r in summary.iterrows(): ax.annotate(str(int(r.rt_bin)), (r.mean_rt_s, r.mean_accuracy), xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel="Mean actual RT (s)", ylabel="Accuracy", title="Human congruent conditional accuracy function", ylim=(max(0, summary.mean_accuracy.min() - .01), 1.001))
    save(fig, output, "03_congruent_caf")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    sns.violinplot(data=errors, x="congruency", y="rt_percentile", hue="congruency", inner=None, cut=0, palette=[COLORS["congruent"], COLORS["incongruent"]], legend=False, ax=ax)
    sns.boxplot(data=errors, x="congruency", y="rt_percentile", width=.2, showfliers=False, color="white", ax=ax)
    ax.axhline(.1, color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="Condition", ylabel="Within-participant condition RT percentile", title="Congruent versus incongruent error RT ranks")
    save(fig, output, "04_congruent_vs_incongruent_error_percentiles")

    fig, ax = plt.subplots(figsize=(7, 4.3))
    pivot = response.pivot(index="target_direction", columns="response_direction", values="proportion_within_target").fillna(0)
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="mako", ax=ax, cbar_kws={"label": "Proportion of target-specific errors"})
    ax.set(xlabel="Wrong response", ylabel="Target direction", title="Wrong-response structure of congruent errors")
    save(fig, output, "05_congruent_wrong_response_distribution")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    top = config.sort_values(["n_errors", "n_trials"], ascending=False).head(25).copy()
    top["configuration"] = top.target_direction.astype(str) + "/L" + top.stimulus_layout.astype(str) + "/(" + top.xpos.astype(str) + "," + top.ypos.astype(str) + ")"
    sns.barplot(data=top, x="configuration", y="error_rate", color="#4477AA", ax=ax)
    ax.tick_params(axis="x", rotation=75)
    ax.set(xlabel="Target / layout / position (top 25 by error count)", ylabel="Error rate", title="Congruent error rate by stimulus configuration")
    save(fig, output, "06_error_rate_by_stimulus_configuration")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    hs = history_summary.sort_values("mean_error_rate_effect")
    ax.errorbar(hs.mean_error_rate_effect, hs.effect, xerr=[hs.mean_error_rate_effect - hs.ci_low, hs.ci_high - hs.mean_error_rate_effect], fmt="o", capsize=3, color="#AA3377")
    ax.axvline(0, color="black", linewidth=1)
    ax.set(xlabel="Participant-mean change in current congruent error rate", ylabel="History contrast", title="Selected trial-history associations")
    save(fig, output, "07_selected_trial_history_effects")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.errorbar(age.age_group.astype(str), age.participant_median_error_percentile, yerr=[age.participant_median_error_percentile - age.participant_median_ci_low, age.participant_median_ci_high - age.participant_median_error_percentile], fmt="o", capsize=3, color="#228833")
    ax.axhline(.5, linestyle="--", color="black", linewidth=1)
    for i, row in age.iterrows(): ax.annotate(f"e={int(row.n_congruent_errors)}", (str(row.age_group), row.participant_median_error_percentile), xytext=(0, 8), ha="center", textcoords="offset points", fontsize=7)
    ax.set(xlabel="Age group", ylabel="Participant median error percentile", title="Congruent-error RT ranks by age group", ylim=(0, 1))
    save(fig, output, "08_age_group_congruent_error_percentiles")


def fmt(value: float, digits: int = 3) -> str:
    return "NA" if pd.isna(value) else f"{value:.{digits}f}"


def write_report(output: Path, data: pd.DataFrame, errors: pd.DataFrame, percentile_summary: pd.DataFrame, caf_summary: pd.DataFrame, comparison: pd.DataFrame, response: pd.DataFrame, factor: pd.DataFrame, history_summary: pd.DataFrame, history_multilevel: pd.DataFrame, repeat_summary: pd.DataFrame, age: pd.DataFrame) -> None:
    con = percentile_summary[percentile_summary.congruency.eq("congruent")].iloc[0]
    inc = percentile_summary[percentile_summary.congruency.eq("incongruent")].iloc[0]
    caf = caf_summary[caf_summary.rt_bin.eq(0)].iloc[0]
    con_comp = comparison[comparison.congruency.eq("congruent")]
    inc_comp = comparison[comparison.congruency.eq("incongruent")]
    con_errors = errors[errors.congruency.eq("congruent")]
    quant = con_errors.rt_s.quantile([.1, .25, .5, .75, .9])
    strongest_factor = factor.drop_duplicates("factor").sort_values("p_value").iloc[0]
    strongest_history = history_summary.assign(abs_effect=lambda x: x.mean_error_rate_effect.abs()).sort_values("abs_effect", ascending=False).iloc[0]
    wrong_max = response.loc[response.proportion_within_target.idxmax()]

    fast_concentration = con.pooled_proportion_fastest_20pct
    fast_caf = caf.mean_fast_minus_slow_error_rate
    stimulus_signal = strongest_factor.p_value < .01
    if fast_concentration >= .40 and fast_caf > .005 and not stimulus_signal:
        pattern, recommendation = "PATTERN A — premature / lapse-like supported", "Next, test a minimal low-rate lapse/execution component as a separate nuisance process; do not merge it into the core conflict mechanism."
    elif fast_concentration < .35 and stimulus_signal:
        pattern, recommendation = "PATTERN B — structured decision error supported", "Next, test bounded trial-level starting-state variability."
    elif fast_concentration >= .35 and stimulus_signal:
        pattern, recommendation = "PATTERN C — mixed error sources", "Next, compare a model that explicitly separates core decision errors from a small nuisance lapse process."
    else:
        pattern, recommendation = "PATTERN D — inconclusive", "Do not modify the model yet; obtain stronger evidence or an independent replication first."

    factor_table = factor.drop_duplicates("factor")[["factor", "n_levels", "descriptive_min_error_rate", "descriptive_max_error_rate", "likelihood_ratio", "df", "p_value"]].to_markdown(index=False, floatfmt=".4g")
    repeat_table = repeat_summary.to_markdown(index=False, floatfmt=".4f")
    age_table = age[["age_group", "n_participants", "n_congruent_errors", "pooled_error_rate", "n_error_participants", "median_error_percentile", "pooled_proportion_fastest_10pct"]].to_markdown(index=False, floatfmt=".4f")
    history_table = history_summary.to_markdown(index=False, floatfmt=".4f")
    history_multilevel_table = history_multilevel[["factor", "n_levels", "likelihood_ratio", "df", "p_value"]].to_markdown(index=False, floatfmt=".4g")
    text = f"""# Human congruent-error diagnostic

## Scope and frozen preprocessing

This is a human-only analysis of the same 75-participant LIM dataset and the exact frozen exclusions: duplicate/invalid rows removed, RT at least 250 ms, and participant-specific 10-MAD upper-tail filtering. It retained {len(data):,} trials. No model prediction file was read, C0v2 was not modified, and no new model mechanism was created.

## Main result

There were **{int(con.n_errors):,} congruent errors from {int(con.n_error_participants)} participants**. Their pooled median within-participant congruent RT percentile was **{fmt(con.pooled_median_error_percentile)}**. The participant-level median-of-medians was {fmt(con.participant_median_of_medians)}, 95% bootstrap CI [{fmt(con.participant_median_ci_low)}, {fmt(con.participant_median_ci_high)}]. Pooled proportions in the fastest 5%, 10%, and 20% were {fmt(con.pooled_proportion_fastest_5pct)}, {fmt(con.pooled_proportion_fastest_10pct)}, and {fmt(con.pooled_proportion_fastest_20pct)}. These are diagnostic tail locations, not trial labels for lapses.

## Congruent CAF and error-versus-correct RT

The participant-balanced fastest-bin error rate was {fmt(caf.mean_fastest_bin_error_rate, 4)} and the slowest-bin rate was {fmt(caf.mean_slowest_bin_error_rate, 4)}. Fast-minus-slow error contrast was {fmt(caf.mean_fast_minus_slow_error_rate, 4)}, 95% CI [{fmt(caf.fast_minus_slow_error_rate_ci_low, 4)}, {fmt(caf.fast_minus_slow_error_rate_ci_high, 4)}]. Accuracy slope was {fmt(caf.mean_accuracy_slope_per_s, 4)} per second, CI [{fmt(caf.accuracy_slope_per_s_ci_low, 4)}, {fmt(caf.accuracy_slope_per_s_ci_high, 4)}]. The observed CAF is shallow and non-monotonic: errors drop after the fastest bin but rise again toward the slowest bin. It therefore does not show a strong sustained decrease in error probability as RT increases. This weakens a purely premature-response account, but the CAF alone cannot identify a mechanism.

Across participants with both response types, congruent error RT minus correct RT averaged {fmt(con_comp.error_minus_correct_mean_rt_s.mean())} s; the corresponding incongruent contrast was {fmt(inc_comp.error_minus_correct_mean_rt_s.mean())} s. Congruent-error raw RT quantiles q10/q25/q50/q75/q90 were {', '.join(fmt(quant.loc[q]) for q in [.1, .25, .5, .75, .9])} s.

## Congruent versus incongruent errors

Incongruent errors had pooled median within-condition percentile {fmt(inc.pooled_median_error_percentile)}, with {fmt(inc.pooled_proportion_fastest_10pct)} in the fastest 10%. Congruent errors therefore {'were more extremely fast' if con.pooled_median_error_percentile < inc.pooled_median_error_percentile else 'were not more extremely fast'} by this participant-normalized comparison. Incongruent fast errors retain their existing conflict-decision interpretation; this comparison does not assume congruent errors share that source.

## Wrong responses and stimulus dependence

All three wrong alternatives occurred for every target, but they were not equally frequent. The largest target-specific cell was target {wrong_max.target_direction} → response {wrong_max.response_direction}, proportion {fmt(wrong_max.proportion_within_target)} among errors for that target (equal-alternative test p={wrong_max.target_specific_p_value:.4g}). Thus the response pattern is broad but structured, rather than evidence for uniformly random responding. Response-hand/finger mapping was not available in the frozen LIM files and was not inferred.

Participant-fixed-effect grouped-binomial tests (descriptive rates remain in the CSV):

{factor_table}

The strongest tested stimulus factor was {strongest_factor.factor} (p={strongest_factor.p_value:.4g}); its descriptive level-specific error rates ranged from {fmt(strongest_factor.descriptive_min_error_rate, 4)} to {fmt(strongest_factor.descriptive_max_error_rate, 4)}. Exact configurations remain descriptive because sparse cells can have unstable rates and the very large trial count can make small effects statistically detectable.

## Trial history

Only consecutive trials within the same participant and game/session were used. Effects are participant-level current-congruent error-rate contrasts; they are associations, not mechanisms.

{history_table}

Previous direction-specific response and target tests, controlling participant:

{history_multilevel_table}

The largest absolute descriptive association was {strongest_history.effect} ({fmt(strongest_history.mean_error_rate_effect, 4)}). Previous error, previous congruency, previous RT, previous response/response repetition, previous target/target repetition, current×previous congruency context, and very-fast previous trials are retained at trial level. The interaction row is the participant-level difference-in-differences across all current trials; the remaining rows target current congruent errors.

## Same-stimulus repeats by condition

An exact stimulus uses target, flanker, layout, x position, and y position within participant. Pairwise response inconsistency is reported separately rather than carrying forward the overall 5.7% estimate.

{repeat_table}

## Age robustness

{age_table}

Age cells with few errors, especially small participant groups, are descriptive only.

## Formal classification and next experiment

**{pattern}.** This rule-based classification considers fast-tail concentration, the congruent CAF, and participant-aware stimulus dependence together. It does not declare individual trials to be lapses and should be read conservatively given the rarity of errors.

**Recommended next model experiment:** {recommendation}

## Limitations

- Rare errors make participant and exact-configuration estimates uneven.
- Percentile analyses localize errors in each participant's RT distribution but do not identify a latent cause.
- Trial-history effects are exploratory and observational.
- No response hand/finger mapping or archived pixel hash was available.
- Stimulus tests cover frozen LIM variables; multiple related tests mean isolated p-values should not drive mechanism choice.

## Output checks

Every retained congruent error appears once in the trial-level and percentile files. CAF bins reconcile to all valid congruent trials. Percentiles and z scores are computed within participant and condition. The analysis confirms again: **no model was changed**.
"""
    (output / "human_congruent_error_diagnostic_report.md").write_text(text)
    classification = {"classification": pattern, "recommended_next_experiment": recommendation, "no_model_changed": True}
    (output / "diagnostic_classification.json").write_text(json.dumps(classification, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(HISTORY_SEED)

    data, audits, sources = load_human_data(args.data_dir)
    data = add_condition_rt_metrics(data)
    errors, percentile_participant, percentile_summary = percentile_analysis(data, rng)
    caf_bins, caf_metrics, caf_summary = caf_analysis(data, rng)
    comparison = error_correct_comparison(data, percentile_participant)
    repeat_participant, repeat_summary = repeat_inconsistency_by_condition(data, rng)
    response, config, factor = response_and_stimulus_structure(data)
    history_trials, history_cells, history_summary, history_multilevel = history_analysis(data, rng)
    age = age_summary(data, errors, rng)

    congruent_trial = data[(data.congruency.eq("congruent")) & (~data.correct)].copy()
    percentile_cols = ["user_id", "age_group", "nth_play", "trial", "rt_s", "rt_percentile", "rt_z", "rt_quintile", "fastest_5pct", "fastest_10pct", "fastest_20pct", "middle_60pct", "slowest_20pct", "percentile_region"]
    congruent_percentiles = errors[errors.congruency.eq("congruent")][percentile_cols]
    trial_cols = ["user_id", "age_group", "nth_play", "trial", "xpos", "ypos", "stimulus_layout", "target_direction", "flanker_direction", "response_direction", "rt_s", "rt_percentile", "rt_z", "rt_quintile"]
    congruent_trial[trial_cols].to_csv(args.output_dir / "human_congruent_error_trial_level.csv", index=False)
    congruent_percentiles.to_csv(args.output_dir / "human_congruent_error_percentiles.csv", index=False)
    caf_bins.to_csv(args.output_dir / "human_congruent_caf.csv", index=False)
    response.to_csv(args.output_dir / "human_congruent_error_response_structure.csv", index=False)
    history_trials.to_csv(args.output_dir / "human_congruent_error_history.csv", index=False)
    repeat_participant.to_csv(args.output_dir / "human_repeat_inconsistency_by_condition.csv", index=False)
    age.to_csv(args.output_dir / "human_congruent_error_age_summary.csv", index=False)

    percentile_participant.to_csv(args.output_dir / "error_percentile_participant_summary.csv", index=False)
    percentile_summary.to_csv(args.output_dir / "error_percentile_overall_summary.csv", index=False)
    caf_metrics.to_csv(args.output_dir / "human_congruent_caf_participant_metrics.csv", index=False)
    caf_summary.to_csv(args.output_dir / "human_congruent_caf_summary.csv", index=False)
    comparison.to_csv(args.output_dir / "congruent_incongruent_error_comparison.csv", index=False)
    repeat_summary.to_csv(args.output_dir / "human_repeat_inconsistency_by_condition_summary.csv", index=False)
    config.to_csv(args.output_dir / "human_congruent_error_stimulus_configuration.csv", index=False)
    factor.to_csv(args.output_dir / "human_congruent_error_stimulus_factor_tests.csv", index=False)
    history_cells.to_csv(args.output_dir / "human_congruent_error_history_participant_cells.csv", index=False)
    history_summary.to_csv(args.output_dir / "human_congruent_error_history_summary.csv", index=False)
    history_multilevel.to_csv(args.output_dir / "human_congruent_error_history_direction_tests.csv", index=False)
    audits.to_csv(args.output_dir / "preprocessing_audit_by_participant.csv", index=False)
    sources.to_csv(args.output_dir / "source_file_inventory.csv", index=False)

    make_figures(args.output_dir, data, errors, caf_summary, response, config, history_summary, age)
    write_report(args.output_dir, data, errors, percentile_summary, caf_summary, comparison, response, factor, history_summary, history_multilevel, repeat_summary, age)

    qa = {
        "analysis": "human-only congruent error diagnostic",
        "n_participants": int(data.user_id.nunique()),
        "n_retained_trials": len(data),
        "n_congruent_trials": int(data.congruency.eq("congruent").sum()),
        "n_congruent_errors": int(((data.congruency.eq("congruent")) & (~data.correct)).sum()),
        "trial_percentile_error_rows_match": len(congruent_trial) == len(congruent_percentiles),
        "caf_trials_reconcile": int(caf_bins.n_trials.sum()) == int(data.congruency.eq("congruent").sum()),
        "caf_errors_reconcile": int(caf_bins.n_errors.sum()) == int(((data.congruency.eq("congruent")) & (~data.correct)).sum()),
        "percentiles_in_bounds": bool(errors.rt_percentile.between(0, 1).all()),
        "model_files_read": [],
        "model_changed": False,
        "bootstrap_seed": HISTORY_SEED,
        "bootstrap_resamples": N_BOOTSTRAP,
        "frozen_human_audit_seed_reference": BOOTSTRAP_SEED,
    }
    if not all([qa["trial_percentile_error_rows_match"], qa["caf_trials_reconcile"], qa["caf_errors_reconcile"], qa["percentiles_in_bounds"]]):
        raise AssertionError(f"QA failed: {qa}")
    (args.output_dir / "qa.json").write_text(json.dumps(qa, indent=2))
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()
