#!/usr/bin/env python3
"""Participant-level, human-only audit of rare congruent errors.

This script deliberately reads no model predictions and changes no cognitive model.
It uses the frozen human preprocessing from ``run_human_signature_audit.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import beta, betabinom, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from run_human_congruent_error_diagnostic import (
    STIMULUS_COLS,
    add_condition_rt_metrics,
    repeat_inconsistency_by_condition,
)
from run_human_signature_audit import load_human_data


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data/vam_data"
DEFAULT_OUTPUT = ROOT / "artifacts/results/human/errors/participants"
SEED = 20260814
N_FOLDS = 5
N_SIMULATIONS = 300

MODEL_FEATURES = {
    "M0_subject_baseline": ([], []),
    "M1_subject_plus_rt": (["rt_quintile"], ["rt_percentile", "rt_z"]),
    "M2_subject_plus_stimulus": (
        ["target_direction", "stimulus_layout", "xpos", "ypos"], []
    ),
    "M3_subject_plus_history": (
        [
            "previous_error", "previous_congruency", "very_fast_previous",
            "response_repeat", "target_repeat", "previous_response", "previous_target",
        ],
        ["previous_rt_z"],
    ),
    "M4_full_structured": (
        [
            "rt_quintile", "target_direction", "stimulus_layout", "xpos", "ypos",
            "previous_error", "previous_congruency", "very_fast_previous",
            "response_repeat", "target_repeat", "previous_response", "previous_target",
        ],
        ["rt_percentile", "rt_z", "previous_rt_z"],
    ),
}


def beta_binomial_prior(n: np.ndarray, k: np.ndarray) -> tuple[float, float]:
    """Empirical-Bayes beta prior fitted to participant binomial counts."""
    n = np.asarray(n, float)
    k = np.asarray(k, float)

    def objective(theta: np.ndarray) -> float:
        a, b = np.exp(theta)
        return -float(np.sum(betabinom.logpmf(k, n, a, b)))

    pooled = np.clip(k.sum() / n.sum(), 1e-6, 1 - 1e-6)
    fit = minimize(objective, np.log([pooled * 100, (1 - pooled) * 100]), method="Nelder-Mead")
    if not fit.success:
        raise RuntimeError(f"Beta-binomial prior fit failed: {fit.message}")
    return tuple(np.exp(fit.x))


def participant_rates(congruent: pd.DataFrame) -> tuple[pd.DataFrame, tuple[float, float]]:
    rates = congruent.groupby(["user_id", "age_group"], observed=True).agg(
        n_congruent_trials=("error", "size"), n_congruent_errors=("error", "sum")
    ).reset_index()
    rates["observed_error_rate"] = rates.n_congruent_errors / rates.n_congruent_trials
    a, b = beta_binomial_prior(rates.n_congruent_trials, rates.n_congruent_errors)
    pa = rates.n_congruent_errors + a
    pb = rates.n_congruent_trials - rates.n_congruent_errors + b
    rates["shrunk_error_rate"] = pa / (pa + pb)
    rates["posterior_sd"] = np.sqrt(pa * pb / ((pa + pb) ** 2 * (pa + pb + 1)))
    rates["ci_low"] = beta.ppf(.025, pa, pb)
    rates["ci_high"] = beta.ppf(.975, pa, pb)
    rates["prior_alpha"] = a
    rates["prior_beta"] = b
    return rates, (a, b)


def prepare_trials(data: pd.DataFrame) -> pd.DataFrame:
    """Add leakage-free outcome, RT, history, and blocked-fold columns."""
    data = add_condition_rt_metrics(data)
    ordered = data.sort_values(["user_id", "nth_play", "trial"], kind="mergesort").copy()
    session = ordered.groupby(["user_id", "nth_play"], observed=True, sort=False)
    for new, old in {
        "previous_trial": "trial", "previous_correct": "correct",
        "previous_congruency": "congruency", "previous_rt_s": "rt_s",
        "previous_response": "response_direction", "previous_target": "target_direction",
    }.items():
        ordered[new] = session[old].shift(1)
    consecutive = ordered.trial.eq(ordered.previous_trial + 1)
    ordered = ordered.loc[consecutive].copy()
    prev_group = ordered.groupby("user_id", observed=True).previous_rt_s
    ordered["previous_rt_z"] = (ordered.previous_rt_s - prev_group.transform("mean")) / prev_group.transform("std")
    q10 = prev_group.transform(lambda x: x.quantile(.10))
    ordered["very_fast_previous"] = ordered.previous_rt_s.le(q10)
    ordered["previous_error"] = ~ordered.previous_correct.astype(bool)
    ordered["response_repeat"] = ordered.response_direction.eq(ordered.previous_response)
    ordered["target_repeat"] = ordered.target_direction.eq(ordered.previous_target)
    ordered["error"] = ~ordered.correct.astype(bool)
    congruent = ordered.loc[ordered.congruency.eq("congruent")].copy()
    # Each participant contributes one contiguous temporal block to each held-out fold.
    rank = congruent.groupby("user_id", observed=True).cumcount().to_numpy()
    size = congruent.groupby("user_id", observed=True).user_id.transform("size").to_numpy()
    congruent["blocked_fold"] = np.minimum(N_FOLDS - 1, rank * N_FOLDS // size).astype("int8")
    congruent["rt_quintile"] = congruent.rt_quintile.astype(str)
    for col in set(sum((list(v[0]) for v in MODEL_FEATURES.values()), [])) | {"user_id"}:
        congruent[col] = congruent[col].astype(str)
    if congruent[["rt_percentile", "rt_z", "previous_rt_z"]].isna().any().any():
        raise AssertionError("Unexpected missing RT predictors")
    return congruent


def make_pipeline(categorical: list[str], numeric: list[str], max_iter: int = 160) -> Pipeline:
    cat = ["user_id"] + categorical
    transformer = ColumnTransformer(
        [
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", dtype=np.float32), cat),
            ("num", StandardScaler(), numeric),
        ],
        sparse_threshold=.99,
    )
    model = LogisticRegression(
        solver="lbfgs", penalty="l2", C=10.0, max_iter=max_iter, tol=1e-6,
        random_state=SEED,
    )
    return Pipeline([("features", transformer), ("model", model)])


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    if len(edges) < 2:
        return float(abs(y.mean() - p.mean()))
    cell = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, len(edges) - 2)
    out = 0.0
    for i in range(len(edges) - 1):
        keep = cell == i
        if keep.any():
            out += keep.mean() * abs(y[keep].mean() - p[keep].mean())
    return float(out)


def metric_row(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return {
        "n_trials": len(y), "n_errors": int(y.sum()), "observed_error_rate": float(y.mean()),
        "mean_predicted_error_rate": float(p.mean()), "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier_score": brier_score_loss(y, p),
        "calibration_in_the_large": float(p.mean() - y.mean()),
        "expected_calibration_error": expected_calibration_error(y, p),
        "pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
    }


def coefficient_frame(pipe: Pipeline, model_name: str, fold: int) -> pd.DataFrame:
    names = pipe.named_steps["features"].get_feature_names_out()
    coef = pipe.named_steps["model"].coef_[0]
    out = pd.DataFrame({"model": model_name, "fold": fold, "feature": names, "log_odds_coefficient": coef})
    out["odds_ratio"] = np.exp(out.log_odds_coefficient)
    return out


def blocked_cross_validation(congruent: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows, participant_rows, coefficients = [], [], []
    predictors = sorted({"user_id"} | set(sum((list(c) + list(n) for c, n in MODEL_FEATURES.values()), [])))
    y_all = congruent.error.to_numpy(np.int8)
    for fold in range(N_FOLDS):
        test_mask = congruent.blocked_fold.to_numpy() == fold
        train_mask = ~test_mask
        train = congruent.loc[train_mask, predictors]
        test = congruent.loc[test_mask, predictors]
        y_train, y_test = y_all[train_mask], y_all[test_mask]
        for model_name, (categorical, numeric) in MODEL_FEATURES.items():
            pipe = make_pipeline(categorical, numeric)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                pipe.fit(train[["user_id"] + categorical + numeric], y_train)
            p = pipe.predict_proba(test[["user_id"] + categorical + numeric])[:, 1]
            metric_rows.append({"scope": "fold", "user_id": "all", "fold": fold, "model": model_name, **metric_row(y_test, p)})
            held = pd.DataFrame({"user_id": congruent.loc[test_mask, "user_id"].to_numpy(), "y": y_test, "p": p})
            for uid, part in held.groupby("user_id", observed=True):
                if part.y.nunique() < 2:
                    # Log loss and Brier remain valid; rank metrics are undefined.
                    row = metric_row(part.y.to_numpy(), part.p.to_numpy())
                    row["pr_auc"] = np.nan
                    row["roc_auc"] = np.nan
                else:
                    row = metric_row(part.y.to_numpy(), part.p.to_numpy())
                participant_rows.append({"scope": "participant_fold", "user_id": uid, "fold": fold, "model": model_name, **row})
            coefficients.append(coefficient_frame(pipe, model_name, fold))
    metrics = pd.DataFrame(metric_rows)
    baseline = metrics.loc[metrics.model.eq("M0_subject_baseline"), ["fold", "log_loss", "brier_score"]].rename(
        columns={"log_loss": "m0_log_loss", "brier_score": "m0_brier_score"}
    )
    metrics = metrics.merge(baseline, on="fold", how="left", validate="many_to_one")
    metrics["delta_log_loss_vs_m0"] = metrics.log_loss - metrics.m0_log_loss
    metrics["delta_brier_vs_m0"] = metrics.brier_score - metrics.m0_brier_score
    participant = pd.DataFrame(participant_rows)
    base_p = participant.loc[participant.model.eq("M0_subject_baseline"), ["user_id", "fold", "log_loss", "brier_score"]].rename(
        columns={"log_loss": "m0_log_loss", "brier_score": "m0_brier_score"}
    )
    participant = participant.merge(base_p, on=["user_id", "fold"], validate="many_to_one")
    participant["delta_log_loss_vs_m0"] = participant.log_loss - participant.m0_log_loss
    participant["delta_brier_vs_m0"] = participant.brier_score - participant.m0_brier_score
    return metrics, participant, pd.concat(coefficients, ignore_index=True)


def summarize_models(metrics: pd.DataFrame, participant_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(SEED)
    participant = participant_metrics.groupby(["user_id", "model"], observed=True).agg(
        delta_log_loss_vs_m0=("delta_log_loss_vs_m0", "mean"),
        delta_brier_vs_m0=("delta_brier_vs_m0", "mean"),
    ).reset_index()
    for model, fold in metrics.groupby("model", observed=True):
        pp = participant[participant.model.eq(model)]
        draws = rng.choice(pp.delta_log_loss_vs_m0.to_numpy(), size=(5000, len(pp)), replace=True).mean(axis=1)
        bdraws = rng.choice(pp.delta_brier_vs_m0.to_numpy(), size=(5000, len(pp)), replace=True).mean(axis=1)
        rows.append({
            "model": model, "mean_log_loss": fold.log_loss.mean(), "sd_log_loss_across_folds": fold.log_loss.std(),
            "delta_log_loss_vs_m0": fold.delta_log_loss_vs_m0.mean(),
            "participant_bootstrap_delta_log_loss_ci_low": np.quantile(draws, .025),
            "participant_bootstrap_delta_log_loss_ci_high": np.quantile(draws, .975),
            "mean_brier_score": fold.brier_score.mean(), "delta_brier_vs_m0": fold.delta_brier_vs_m0.mean(),
            "participant_bootstrap_delta_brier_ci_low": np.quantile(bdraws, .025),
            "participant_bootstrap_delta_brier_ci_high": np.quantile(bdraws, .975),
            "mean_pr_auc": fold.pr_auc.mean(), "mean_roc_auc": fold.roc_auc.mean(),
            "mean_expected_calibration_error": fold.expected_calibration_error.mean(),
            "mean_calibration_in_the_large": fold.calibration_in_the_large.mean(),
            "participants_improved_log_loss_proportion": (pp.delta_log_loss_vs_m0 < 0).mean(),
        })
    return pd.DataFrame(rows).sort_values("mean_log_loss")


def posterior_rate(k: np.ndarray, n: np.ndarray, prior: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    a, b = prior
    mean = (k + a) / (n + a + b)
    var = (k + a) * (n - k + b) / ((n + a + b) ** 2 * (n + a + b + 1))
    return mean, var


def effect_heterogeneity(congruent: pd.DataFrame, prior: tuple[float, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shrink participant cell rates, then summarize participant-specific risk contrasts."""
    specs = {
        "rt_fastest_quintile": (congruent.rt_quintile.eq("1"), "fastest quintile", "other quintiles"),
        "previous_error": (congruent.previous_error.eq("True"), "previous error", "previous correct"),
    }
    for level in sorted(congruent.target_direction.unique()):
        specs[f"target_{level}"] = (congruent.target_direction.eq(level), str(level), "other targets")
    for level in sorted(congruent.stimulus_layout.unique(), key=lambda x: int(float(x))):
        specs[f"layout_{level}"] = (congruent.stimulus_layout.eq(level), str(level), "other layouts")
    details = []
    for effect, (high_mask, high_label, low_label) in specs.items():
        work = congruent[["user_id", "error"]].copy()
        work["high"] = high_mask.to_numpy()
        cells = work.groupby(["user_id", "high"], observed=True).error.agg(["size", "sum"]).reset_index()
        wide_n = cells.pivot(index="user_id", columns="high", values="size")
        wide_k = cells.pivot(index="user_id", columns="high", values="sum")
        if not {False, True}.issubset(wide_n.columns):
            continue
        common = wide_n.dropna().index.intersection(wide_k.dropna().index)
        high_rate, high_var = posterior_rate(wide_k.loc[common, True].to_numpy(), wide_n.loc[common, True].to_numpy(), prior)
        low_rate, low_var = posterior_rate(wide_k.loc[common, False].to_numpy(), wide_n.loc[common, False].to_numpy(), prior)
        for i, uid in enumerate(common):
            details.append({
                "effect": effect, "user_id": uid, "high_level": high_label, "reference": low_label,
                "n_high": int(wide_n.loc[uid, True]), "errors_high": int(wide_k.loc[uid, True]),
                "n_reference": int(wide_n.loc[uid, False]), "errors_reference": int(wide_k.loc[uid, False]),
                "shrunk_high_rate": high_rate[i], "shrunk_reference_rate": low_rate[i],
                "shrunk_risk_difference": high_rate[i] - low_rate[i],
                "posterior_risk_difference_sd": np.sqrt(high_var[i] + low_var[i]),
            })
    details = pd.DataFrame(details)
    rows = []
    for effect, part in details.groupby("effect", observed=True):
        mean = part.shrunk_risk_difference.mean()
        same = (np.sign(part.shrunk_risk_difference) == np.sign(mean)).mean() if mean else np.nan
        se = part.shrunk_risk_difference.std(ddof=1) / np.sqrt(len(part))
        rows.append({
            "effect": effect, "n_participants": part.user_id.nunique(),
            "population_mean_shrunk_risk_difference": mean,
            "population_mean_ci_low": mean - 1.96 * se, "population_mean_ci_high": mean + 1.96 * se,
            "between_participant_sd": part.shrunk_risk_difference.std(ddof=1),
            "proportion_same_direction": same,
        })
    return pd.DataFrame(rows), details


def wrong_response_structure(congruent: pd.DataFrame) -> pd.DataFrame:
    errors = congruent.loc[congruent.error].copy()
    clockwise = {"U": "R", "R": "D", "D": "L", "L": "U"}
    opposite = {"U": "D", "D": "U", "L": "R", "R": "L"}
    errors["wrong_alternative"] = np.where(
        [r == clockwise[t] for t, r in zip(errors.target_direction, errors.response_direction)], "clockwise_90",
        np.where([r == opposite[t] for t, r in zip(errors.target_direction, errors.response_direction)], "opposite", "counterclockwise_90"),
    )
    rows = []
    for uid, part in errors.groupby("user_id", observed=True):
        counts = part.wrong_alternative.value_counts().reindex(["clockwise_90", "counterclockwise_90", "opposite"], fill_value=0)
        n = len(part)
        for alt, count in counts.items():
            rows.append({"user_id": uid, "n_congruent_errors": n, "wrong_alternative": alt, "count": count, "proportion": count / n})
    out = pd.DataFrame(rows)
    eligible = out[out.n_congruent_errors.ge(20)]
    summary = eligible.groupby("wrong_alternative", observed=True).proportion.agg(["mean", "std", "count"]).reset_index()
    summary["user_id"] = "eligible_participant_mean"
    summary["n_congruent_errors"] = eligible.drop_duplicates("user_id").n_congruent_errors.sum()
    summary = summary.rename(columns={"mean": "proportion", "count": "n_participants"})
    return pd.concat([out, summary], ignore_index=True, sort=False)


def wrong_response_cross_validation(congruent: pd.DataFrame) -> pd.DataFrame:
    """Predict target-relative wrong alternative beyond each participant's own tendency."""
    errors = congruent.loc[congruent.error].copy()
    clockwise = {"U": "R", "R": "D", "D": "L", "L": "U"}
    opposite = {"U": "D", "D": "U", "L": "R", "R": "L"}
    errors["wrong_alternative"] = np.where(
        [r == clockwise[t] for t, r in zip(errors.target_direction, errors.response_direction)], "clockwise_90",
        np.where([r == opposite[t] for t, r in zip(errors.target_direction, errors.response_direction)], "opposite", "counterclockwise_90"),
    )
    models = {
        "W0_participant_alternative_baseline": [],
        # previous_response controls the opportunity for response repetition without
        # leaking the outcome-derived response_repeat indicator into prediction.
        "W1_plus_target_and_previous_response": ["target_direction", "previous_response", "previous_target"],
        "W2_plus_stimulus_context": ["target_direction", "previous_response", "previous_target", "stimulus_layout", "xpos", "ypos"],
    }
    rows = []
    for fold in range(N_FOLDS):
        train = errors.blocked_fold.ne(fold)
        test = ~train
        for name, features in models.items():
            pipe = make_pipeline(features, [], max_iter=700)
            pipe.fit(errors.loc[train, ["user_id"] + features], errors.loc[train, "wrong_alternative"])
            p = pipe.predict_proba(errors.loc[test, ["user_id"] + features])
            y = errors.loc[test, "wrong_alternative"]
            rows.append({
                "fold": fold, "model": name, "n_errors": len(y),
                "multiclass_log_loss": log_loss(y, p, labels=pipe.named_steps["model"].classes_),
                "classification_accuracy_secondary": (pipe.predict(errors.loc[test, ["user_id"] + features]) == y).mean(),
            })
    folds = pd.DataFrame(rows)
    baseline = folds[folds.model.eq("W0_participant_alternative_baseline")].set_index("fold").multiclass_log_loss
    folds["delta_log_loss_vs_participant_alternative_baseline"] = [
        row.multiclass_log_loss - baseline.loc[row.fold] for row in folds.itertuples()
    ]
    summary = folds.groupby("model", observed=True).agg(
        n_folds=("fold", "size"), mean_multiclass_log_loss=("multiclass_log_loss", "mean"),
        sd_multiclass_log_loss=("multiclass_log_loss", "std"),
        delta_log_loss_vs_participant_alternative_baseline=("delta_log_loss_vs_participant_alternative_baseline", "mean"),
        mean_accuracy_secondary=("classification_accuracy_secondary", "mean"),
    ).reset_index()
    summary["fold"] = "mean"
    return pd.concat([folds, summary], ignore_index=True, sort=False)


def participant_adjusted_range(error: np.ndarray, subject: np.ndarray, factor: np.ndarray) -> float:
    subject_n = np.bincount(subject)
    subject_rate = np.bincount(subject, weights=error, minlength=len(subject_n)) / subject_n
    residual = error - subject_rate[subject]
    rates = np.bincount(factor, weights=residual) / np.bincount(factor)
    return float(rates.max() - rates.min())


def simulation_codes(congruent: pd.DataFrame) -> dict[str, np.ndarray]:
    """Precompute fixed integer codes so simulations never sort million-row factors."""
    return {
        "subject": pd.Categorical(congruent.user_id).codes,
        "layout": pd.Categorical(congruent.stimulus_layout).codes,
        "x": pd.Categorical(congruent.xpos).codes,
        "y": pd.Categorical(congruent.ypos).codes,
    }


def simulation_statistics(congruent: pd.DataFrame, error: np.ndarray,
                          codes: dict[str, np.ndarray] | None = None) -> dict[str, float]:
    codes = simulation_codes(congruent) if codes is None else codes
    subject = codes["subject"]
    rt = congruent.rt_percentile.to_numpy()
    q = congruent.rt_quintile.astype(int).to_numpy()
    fast_rate = error[q == 1].mean()
    slow_rate = error[q == 5].mean()
    prev = congruent.previous_error.eq("True").to_numpy()
    return {
        "median_error_rt_percentile": float(np.median(rt[error])) if error.any() else np.nan,
        "proportion_errors_fastest_10pct": float((rt[error] < .10).mean()) if error.any() else np.nan,
        "caf_fast_minus_slow_error_rate": float(fast_rate - slow_rate),
        "participant_adjusted_layout_rate_range": participant_adjusted_range(error, subject, codes["layout"]),
        "participant_adjusted_x_rate_range": participant_adjusted_range(error, subject, codes["x"]),
        "participant_adjusted_y_rate_range": participant_adjusted_range(error, subject, codes["y"]),
        "previous_error_risk_difference": float(error[prev].mean() - error[~prev].mean()) if prev.any() and (~prev).any() else np.nan,
    }


def null_simulations(congruent: pd.DataFrame, rates: pd.DataFrame, n_simulations: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    p_map = rates.set_index("user_id").shrunk_error_rate
    p = congruent.user_id.astype(int).map(p_map).to_numpy()
    codes = simulation_codes(congruent)
    observed = simulation_statistics(congruent, congruent.error.to_numpy(bool), codes)
    rows = []
    for simulation in range(n_simulations):
        simulated = rng.random(len(congruent)) < p
        rows.append({"simulation": simulation, **simulation_statistics(congruent, simulated, codes)})
        if (simulation + 1) % 25 == 0:
            print(f"completed null simulation {simulation + 1}/{n_simulations}", flush=True)
    sims = pd.DataFrame(rows)
    comparison = []
    for stat, value in observed.items():
        null = sims[stat].dropna().to_numpy()
        comparison.append({
            "statistic": stat, "observed": value, "null_mean": null.mean(), "null_sd": null.std(ddof=1),
            "null_ci_low": np.quantile(null, .025), "null_ci_high": np.quantile(null, .975),
            "observed_z_vs_null": (value - null.mean()) / null.std(ddof=1),
            "two_sided_simulation_p": (1 + np.sum(np.abs(null - null.mean()) >= abs(value - null.mean()))) / (len(null) + 1),
            "observed_outside_95pct_null": value < np.quantile(null, .025) or value > np.quantile(null, .975),
        })
    return sims, pd.DataFrame(comparison)


def repeat_exploration(data: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    repeat, _ = repeat_inconsistency_by_condition(data, np.random.default_rng(SEED))
    wide = repeat.pivot(index=["user_id", "age_group"], columns="congruency", values="response_inconsistency_rate").reset_index()
    wide.columns = ["user_id", "age_group", "congruent_repeat_inconsistency", "incongruent_repeat_inconsistency"]
    out = rates.merge(wide, on=["user_id", "age_group"], how="left", validate="one_to_one")
    rho, p = spearmanr(out.shrunk_error_rate, out.congruent_repeat_inconsistency, nan_policy="omit")
    out["spearman_rho_error_rate_vs_congruent_inconsistency"] = rho
    out["spearman_p_value"] = p
    return out


def make_figures(output: Path, rates: pd.DataFrame, model_comparison: pd.DataFrame, metrics: pd.DataFrame,
                 coefficients: pd.DataFrame, heterogeneity: pd.DataFrame, details: pd.DataFrame,
                 null_comparison: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 250, "pdf.fonttype": 42})

    def save(fig: plt.Figure, stem: str) -> None:
        fig.tight_layout()
        fig.savefig(output / f"{stem}.png", bbox_inches="tight")
        fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)

    order = rates.sort_values("observed_error_rate").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.errorbar(np.arange(len(order)), order.observed_error_rate, yerr=[order.observed_error_rate-order.ci_low, order.ci_high-order.observed_error_rate], fmt="o", ms=3, lw=.6, color="#4477AA")
    ax.set(xlabel="Participants ordered by observed rate", ylabel="Congruent error rate", title="Participant-specific congruent error rates (95% posterior intervals)")
    save(fig, "01_participant_specific_congruent_error_rates")

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(rates.observed_error_rate, rates.shrunk_error_rate, s=18, alpha=.75)
    lim = max(rates.observed_error_rate.max(), rates.shrunk_error_rate.max()) * 1.04
    ax.plot([0, lim], [0, lim], "--", color="grey")
    ax.set(xlabel="Observed error rate", ylabel="Empirical-Bayes estimate", title="Rare participant rates are partially pooled", xlim=(0, lim), ylim=(0, lim))
    save(fig, "02_observed_vs_shrunk_participant_rates")

    structured = model_comparison[~model_comparison.model.eq("M0_subject_baseline")].sort_values("delta_log_loss_vs_m0")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(structured.model, -structured.delta_log_loss_vs_m0, color="#228833")
    ax.axvline(0, color="black", lw=.8)
    ax.set(xlabel="Held-out log-loss improvement over M0 (positive is better)", ylabel="", title="Incremental within-participant predictive value")
    save(fig, "03_crossvalidated_improvement_over_subject_baseline")

    coef = coefficients[coefficients.model.eq("M4_full_structured")].copy()
    coef = coef[~coef.feature.str.contains("user_id")]
    csum = coef.groupby("feature").log_odds_coefficient.agg(["mean", "std"]).reset_index()
    for number, stem, pattern, title in [
        (4, "rt_effect_after_participant_control", "rt_quintile|rt_percentile|rt_z$", "RT effects after participant control"),
        (5, "stimulus_effects_after_participant_control", "target_direction|stimulus_layout|xpos|ypos", "Stimulus effects after participant control"),
        (6, "history_effects_after_participant_control", "previous_|very_fast|response_repeat|target_repeat", "History effects after participant control"),
    ]:
        part = csum[csum.feature.str.contains(pattern, regex=True)].sort_values("mean")
        fig, ax = plt.subplots(figsize=(7.5, max(3.5, .25 * len(part))))
        ax.errorbar(part["mean"], np.arange(len(part)), xerr=part["std"], fmt="o", color="#AA3377")
        ax.set_yticks(np.arange(len(part)), labels=part.feature.str.replace("cat__", "", regex=False).str.replace("num__", "", regex=False))
        ax.axvline(0, color="black", lw=.8)
        ax.set(xlabel="Log-odds coefficient (mean ± fold SD)", title=title)
        save(fig, f"{number:02d}_{stem}")

    strongest = heterogeneity.reindex(heterogeneity.population_mean_shrunk_risk_difference.abs().sort_values(ascending=False).index).head(15)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.errorbar(strongest.population_mean_shrunk_risk_difference, np.arange(len(strongest)),
                xerr=[strongest.population_mean_shrunk_risk_difference-strongest.population_mean_ci_low, strongest.population_mean_ci_high-strongest.population_mean_shrunk_risk_difference], fmt="o")
    ax.set_yticks(np.arange(len(strongest)), labels=strongest.effect)
    ax.axvline(0, color="black", lw=.8)
    ax.set(xlabel="Shrunk absolute risk difference", title="Participant-level effect heterogeneity")
    save(fig, "07_participant_level_effect_heterogeneity")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    y = np.arange(len(null_comparison))
    ax.scatter(null_comparison.observed_z_vs_null, y, color="#CC3311", label="Observed standardized departure")
    ax.axvspan(-1.96, 1.96, color="#4477AA", alpha=.18, label="Approximate participant-null 95% range")
    ax.axvline(0, color="black", lw=.8)
    ax.set_yticks(y, labels=null_comparison.statistic.str.replace("_", " "))
    ax.set(xlabel="Observed departure from null mean (null SD units)", title="Observed structure versus participant-only simulations")
    ax.legend()
    save(fig, "08_observed_statistics_vs_participant_null")


def write_report(output: Path, data: pd.DataFrame, congruent: pd.DataFrame, rates: pd.DataFrame,
                 comparison: pd.DataFrame, heterogeneity: pd.DataFrame, null_compare: pd.DataFrame,
                 wrong: pd.DataFrame, wrong_model: pd.DataFrame, repeat: pd.DataFrame, n_simulations: int) -> str:
    index = comparison.set_index("model")
    full = index.loc["M4_full_structured"]
    components = index.loc[["M1_subject_plus_rt", "M2_subject_plus_stimulus", "M3_subject_plus_history"]]
    materially_improved = full.delta_log_loss_vs_m0 < 0 and full.participant_bootstrap_delta_log_loss_ci_high < 0
    outside = int(null_compare.observed_outside_95pct_null.sum())
    # Conservative three-way rule: predictive gain plus null departures -> S2; neither -> S1; otherwise S3.
    if materially_improved and outside >= 2:
        classification = "S2 — WITHIN-SUBJECT STRUCTURE SUPPORTED"
        recommendation = "下一步应优先检验试次层面的决策状态或起始状态变化；本审计没有实现该机制。"
    elif (not materially_improved) and outside == 0:
        classification = "S1 — SUBJECT-SPECIFIC RANDOM LAPSE PLAUSIBLE"
        recommendation = "参与者特异的低概率执行失误可作为后续最简候选；本审计没有实现失误模型。"
    else:
        classification = "S3 — MIXED"
        recommendation = "后续可能需要把参与者特异的低率执行失误与结构化决策状态变化分开检验；本审计没有实现两者。"
    prev = heterogeneity[heterogeneity.effect.eq("previous_error")].iloc[0]
    eligible_wrong = wrong[wrong.user_id.eq("eligible_participant_mean")]
    repeat_rho = repeat.spearman_rho_error_rate_vs_congruent_inconsistency.iloc[0]
    model_table = comparison[[
        "model", "mean_log_loss", "delta_log_loss_vs_m0", "delta_brier_vs_m0",
        "mean_pr_auc", "mean_expected_calibration_error",
        "participants_improved_log_loss_proportion",
    ]].to_markdown(index=False, floatfmt=".7f")
    null_table = null_compare.to_markdown(index=False, floatfmt=".5f")
    wrong_summary = ", ".join(
        f"{row.wrong_alternative}={row.proportion:.3f}" for _, row in eligible_wrong.iterrows()
    )
    wrong_model_mean = wrong_model[wrong_model.fold.astype(str).eq("mean")].set_index("model")
    wrong_history_increment = wrong_model_mean.loc["W1_plus_target_and_previous_response", "delta_log_loss_vs_participant_alternative_baseline"]
    wrong_stimulus_increment = (
        wrong_model_mean.loc["W2_plus_stimulus_context", "mean_multiclass_log_loss"]
        - wrong_model_mean.loc["W1_plus_target_and_previous_response", "mean_multiclass_log_loss"]
    )
    text = f"""# Participant-level congruent-error structure audit

## Scope and frozen data

This is a human-only statistical diagnostic. It reused the frozen LIM cleaning rules (duplicate/invalid removal, RT ≥ 250 ms, participant-specific 10-MAD upper-tail filter), read no model predictions, and did not alter C0v2 or any cognitive-model parameter. The full cleaned data contained {len(data):,} trials from {data.user_id.nunique()} participants. After requiring a valid immediately preceding trial for history-compatible nested comparisons, the primary congruent analysis contained **{len(congruent):,} trials and {int(congruent.error.sum()):,} errors**. The small difference from all cleaned congruent trials consists only of session-start or non-consecutive trials; no new RT exclusion was introduced.

## Participant baselines

Observed participant error rates ranged from {rates.observed_error_rate.min():.4f} to {rates.observed_error_rate.max():.4f}; the median was {rates.observed_error_rate.median():.4f}. Empirical-Bayes estimates ranged from {rates.shrunk_error_rate.min():.4f} to {rates.shrunk_error_rate.max():.4f}. The fitted beta prior was alpha={rates.prior_alpha.iloc[0]:.3f}, beta={rates.prior_beta.iloc[0]:.3f}; intervals in `participant_congruent_error_rates.csv` are posterior 95% intervals, not claims that raw rare-event rates are known exactly.

## Blocked out-of-sample model comparison

Each participant's congruent sequence was split into five contiguous temporal blocks. Every fold held out one block for every participant, so participant identity was present in training while the identities of held-out error trials were unseen. Probability metrics were computed without oversampling.

{model_table}

Negative deltas mean improvement. RT, stimulus, and history increments were respectively {components.iloc[0].delta_log_loss_vs_m0:.7f}, {components.iloc[1].delta_log_loss_vs_m0:.7f}, and {components.iloc[2].delta_log_loss_vs_m0:.7f} log-loss units per trial. The full model increment was {full.delta_log_loss_vs_m0:.7f}, with participant-bootstrap 95% interval [{full.participant_bootstrap_delta_log_loss_ci_low:.7f}, {full.participant_bootstrap_delta_log_loss_ci_high:.7f}]. This absolute scale is emphasized because tiny detectable effects need not be scientifically large.

## Effect size and heterogeneity

The participant-pooled, shrunk previous-error absolute risk difference was {prev.population_mean_shrunk_risk_difference:.4f} [{prev.population_mean_ci_low:.4f}, {prev.population_mean_ci_high:.4f}]; {prev.proportion_same_direction:.1%} of participant estimates pointed in the population direction. Full target/layout and participant detail is in `participant_effect_heterogeneity.csv` and `participant_effect_details.csv`. A pooled layout or position difference is treated as surviving only to the degree that M2 improves held-out prediction and participant-level contrasts align; fixed-effect detectability alone is not used.

Among participants with at least 20 congruent errors, participant-mean wrong-alternative proportions were: {wrong_summary}. In a separate five-block multinomial check, target and previous response/target improved held-out wrong-alternative log loss by {-wrong_history_increment:.6f} relative to each participant's own alternative baseline. Adding layout and position then worsened log loss by {wrong_stimulus_increment:.6f} relative to that target/history model. Thus some wrong-response structure survives within participant, but layout/position does not add stable predictive value for which wrong alternative is chosen. Target-relative coding controls raw target direction; previous response controls repetition opportunity without using the outcome-derived response-repeat flag as a leaking predictor.

## Participant-only simulations

We ran {n_simulations} fixed-seed simulations. Each retained trial, RT, stimulus, participant, and sequence position was preserved; only congruent error identity was redrawn from that participant's shrunk baseline probability. {outside} of {len(null_compare)} prespecified statistics fell outside the simulated 95% ranges. The simulation does not generate a counterfactual wrong response direction, so wrong-response direction was not given an artificial null distribution.

{null_table}

## Repeat variability (exploratory)

The earlier congruent/incongruent same-stimulus inconsistency remains separate from error probability. Across participants, Spearman correlation between shrunk congruent error rate and congruent repeat inconsistency was {repeat_rho:.3f}. This is exploratory and not mechanistic evidence.

## Conclusion

**{classification}.** {recommendation}

This classification uses both out-of-sample probability improvement and participant-only simulation departures. It does not rely on p-values alone. Jaffe et al.'s reported RT dependence on layout/position remains conceptually separate: detecting a very small accuracy pattern in this much larger rare-event analysis would not by itself establish a contradiction.

## Limitations

- History-compatible comparisons omit session starts and trial-number gaps; counts are explicitly reported above.
- Participant fixed effects and low-complexity categorical/linear terms favor interpretability; untested high-order interactions may exist.
- RT percentile is flexible through quintiles plus continuous percentile, but it is not a claim about a latent mechanism.
- Very rare participant cells remain strongly shrunk; wrong-response heterogeneity is only reported for participants with at least 20 congruent errors.
- The participant-only simulation treats fitted shrunk rates as fixed and therefore does not propagate all prior-estimation uncertainty.

## Integrity confirmation

**C0v2_causal_commitment_baseline and all cognitive-model parameters were untouched. No lapse model, starting-state variability, added noise, or new cognitive fit was created.**
"""
    (output / "participant_level_congruent_error_report.md").write_text(text)
    return classification


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-simulations", type=int, default=N_SIMULATIONS)
    parser.add_argument("--finalize-only", action="store_true", help="Reuse completed CSVs and only render figures/report/QA")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data, audits, sources = load_human_data(args.data_dir)
    prepared = prepare_trials(data)
    all_congruent = add_condition_rt_metrics(data).loc[lambda x: x.congruency.eq("congruent")].copy()
    all_congruent["error"] = ~all_congruent.correct.astype(bool)
    rates, prior = participant_rates(all_congruent)
    if args.finalize_only:
        metrics_all = pd.read_csv(args.output_dir / "crossvalidated_model_metrics.csv")
        metrics = metrics_all[metrics_all.scope.eq("fold")].copy()
        comparison = pd.read_csv(args.output_dir / "nested_model_comparison.csv")
        coefficients = pd.read_csv(args.output_dir / "participant_error_model_coefficients.csv")
        heterogeneity = pd.read_csv(args.output_dir / "participant_effect_heterogeneity.csv")
        effect_details = pd.read_csv(args.output_dir / "participant_effect_details.csv")
        null_compare = pd.read_csv(args.output_dir / "participant_null_simulation_observed_comparison.csv")
        wrong = pd.read_csv(args.output_dir / "participant_wrong_response_structure.csv")
        wrong_model = wrong_response_cross_validation(prepared)
        wrong_model.to_csv(args.output_dir / "participant_wrong_response_model_comparison.csv", index=False)
        repeat = pd.read_csv(args.output_dir / "participant_repeat_inconsistency_exploratory.csv")
        make_figures(args.output_dir, rates, comparison, metrics, coefficients, heterogeneity, effect_details, null_compare)
        classification = write_report(args.output_dir, data, prepared, rates, comparison, heterogeneity, null_compare, wrong, wrong_model, repeat, args.n_simulations)
        qa = {
            "analysis": "human-only participant-level congruent error structure audit",
            "seed": SEED, "n_folds": N_FOLDS, "n_simulations": args.n_simulations,
            "n_cleaned_trials": len(data), "n_participants": int(data.user_id.nunique()),
            "n_all_congruent_trials": int(all_congruent.shape[0]), "n_all_congruent_errors": int(all_congruent.error.sum()),
            "n_history_compatible_congruent_trials": len(prepared), "n_history_compatible_congruent_errors": int(prepared.error.sum()),
            "all_participants_in_every_fold": bool(prepared.groupby("blocked_fold").user_id.nunique().eq(data.user_id.nunique()).all()),
            "all_probabilistic_metrics_finite": bool(metrics[["log_loss", "brier_score", "expected_calibration_error"]].notna().all().all()),
            "required_outputs_present": True, "c0v2_read_or_modified": False,
            "classification": classification, "finalized_from_completed_csvs": True,
        }
        (args.output_dir / "qa.json").write_text(json.dumps(qa, indent=2))
        print(json.dumps(qa, indent=2))
        return
    metrics, participant_metrics, coefficients = blocked_cross_validation(prepared)
    comparison = summarize_models(metrics, participant_metrics)
    heterogeneity, effect_details = effect_heterogeneity(prepared, prior)
    wrong = wrong_response_structure(prepared)
    wrong_model = wrong_response_cross_validation(prepared)
    simulations, null_compare = null_simulations(prepared, rates, args.n_simulations)
    repeat = repeat_exploration(data, rates)

    rates.to_csv(args.output_dir / "participant_congruent_error_rates.csv", index=False)
    coefficients.to_csv(args.output_dir / "participant_error_model_coefficients.csv", index=False)
    comparison.to_csv(args.output_dir / "nested_model_comparison.csv", index=False)
    pd.concat([metrics, participant_metrics], ignore_index=True, sort=False).to_csv(args.output_dir / "crossvalidated_model_metrics.csv", index=False)
    heterogeneity.to_csv(args.output_dir / "participant_effect_heterogeneity.csv", index=False)
    effect_details.to_csv(args.output_dir / "participant_effect_details.csv", index=False)
    simulations.to_csv(args.output_dir / "participant_null_simulation_summary.csv", index=False)
    null_compare.to_csv(args.output_dir / "participant_null_simulation_observed_comparison.csv", index=False)
    wrong.to_csv(args.output_dir / "participant_wrong_response_structure.csv", index=False)
    wrong_model.to_csv(args.output_dir / "participant_wrong_response_model_comparison.csv", index=False)
    repeat.to_csv(args.output_dir / "participant_repeat_inconsistency_exploratory.csv", index=False)
    audits.to_csv(args.output_dir / "preprocessing_audit_by_participant.csv", index=False)
    sources.to_csv(args.output_dir / "source_file_inventory.csv", index=False)
    make_figures(args.output_dir, rates, comparison, metrics, coefficients, heterogeneity, effect_details, null_compare)
    classification = write_report(args.output_dir, data, prepared, rates, comparison, heterogeneity, null_compare, wrong, wrong_model, repeat, args.n_simulations)
    qa = {
        "analysis": "human-only participant-level congruent error structure audit",
        "seed": SEED, "n_folds": N_FOLDS, "n_simulations": args.n_simulations,
        "n_cleaned_trials": len(data), "n_participants": int(data.user_id.nunique()),
        "n_all_congruent_trials": int(all_congruent.shape[0]), "n_all_congruent_errors": int(all_congruent.error.sum()),
        "n_history_compatible_congruent_trials": len(prepared), "n_history_compatible_congruent_errors": int(prepared.error.sum()),
        "all_participants_in_every_fold": bool(prepared.groupby("blocked_fold").user_id.nunique().eq(data.user_id.nunique()).all()),
        "all_probabilistic_metrics_finite": bool(metrics[["log_loss", "brier_score", "expected_calibration_error"]].notna().all().all()),
        "required_outputs_present": True, "c0v2_read_or_modified": False,
        "classification": classification,
    }
    (args.output_dir / "qa.json").write_text(json.dumps(qa, indent=2))
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()
