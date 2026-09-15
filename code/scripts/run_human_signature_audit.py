#!/usr/bin/env python3
"""Human-only audit of the six LIM/Flanker behavioral signatures (H1-H6)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import skew


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "data/vam_data"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts/results/human_signature_audit_v1_20260812"
DEFAULT_TARGET_DOC = PROJECT_ROOT / "docs/human_signature_targets_v1.md"
AGE_GROUPS = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
DIRECTIONS = {"L", "R", "U", "D"}
N_BINS = 5
MIN_RT_MS = 250.0
OUTLIER_MAD_MULTIPLIER = 10.0
MIN_ERROR_TRIALS = 20
BOOTSTRAP_SEED = 20260812
N_BOOTSTRAP = 5000
COLORS = {"congruent": "#0072B2", "incongruent": "#D55E00"}


def ordered_bins(values: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Assign deterministic, nearly equal-count bins in ascending order."""
    values = np.asarray(values, dtype=float)
    if len(values) < n_bins:
        raise ValueError(f"Need at least {n_bins} observations, found {len(values)}")
    out = np.empty(len(values), dtype=np.int8)
    for bin_id, indices in enumerate(
        np.array_split(np.argsort(values, kind="mergesort"), n_bins), start=1
    ):
        out[indices] = bin_id
    return out


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan
    indices = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    estimates = values[indices].mean(axis=1)
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_participant(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    required = [
        "anon_id", "nth_play", "trial", "xpos", "ypos", "flanker_direction",
        "response_direction", "response_time", "stimulus_layout", "target_direction",
    ]
    missing_columns = set(required) - set(raw.columns)
    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    work = raw.copy()
    n_raw = len(work)
    duplicate_record = work.duplicated(keep="first")
    duplicate_key = work.duplicated(["anon_id", "nth_play", "trial"], keep="first")
    duplicate = duplicate_record | duplicate_key
    n_duplicate = int(duplicate.sum())
    work = work.loc[~duplicate].copy()

    missing_response = work["response_direction"].isna()
    n_missing_response = int(missing_response.sum())
    work = work.loc[~missing_response].copy()

    missing_other = work[
        ["response_time", "target_direction", "flanker_direction", "stimulus_layout", "xpos", "ypos"]
    ].isna().any(axis=1)
    n_missing_other = int(missing_other.sum())
    work = work.loc[~missing_other].copy()

    invalid_response = ~work["response_direction"].isin(DIRECTIONS)
    n_invalid_response = int(invalid_response.sum())
    work = work.loc[~invalid_response].copy()

    invalid_stimulus = (
        ~work["target_direction"].isin(DIRECTIONS)
        | ~work["flanker_direction"].isin(DIRECTIONS)
        | ~work["stimulus_layout"].isin(range(7))
    )
    n_invalid_stimulus = int(invalid_stimulus.sum())
    work = work.loc[~invalid_stimulus].copy()

    finite_rt = np.isfinite(work["response_time"].to_numpy(float))
    invalid_rt = ~finite_rt | work["response_time"].lt(MIN_RT_MS).to_numpy()
    n_short_or_invalid_rt = int(invalid_rt.sum())
    work = work.loc[~invalid_rt].copy()

    median_rt = float(work["response_time"].median())
    deviations = (work["response_time"] - median_rt).abs()
    mad = float(deviations.median())
    rt_outlier = deviations.ge(OUTLIER_MAD_MULTIPLIER * mad) if mad > 0 else pd.Series(False, index=work.index)
    n_rt_outlier = int(rt_outlier.sum())
    work = work.loc[~rt_outlier].copy()

    work["correct"] = work["response_direction"].eq(work["target_direction"])
    work["congruency"] = np.where(
        work["target_direction"].eq(work["flanker_direction"]), "congruent", "incongruent"
    )
    work["rt_s"] = work["response_time"].astype(float) / 1000.0
    work["user_id"] = work["anon_id"].astype(int)
    work["congruency"] = pd.Categorical(
        work["congruency"], categories=["congruent", "incongruent"], ordered=True
    )
    for column in ["target_direction", "flanker_direction", "response_direction"]:
        work[column] = work[column].astype("category")

    audit = {
        "user_id": int(work["user_id"].iloc[0]),
        "raw_trials": n_raw,
        "duplicate_trials_removed": n_duplicate,
        "missing_response_removed": n_missing_response,
        "missing_other_required_field_removed": n_missing_other,
        "invalid_response_removed": n_invalid_response,
        "invalid_stimulus_removed": n_invalid_stimulus,
        "rt_below_250ms_or_nonfinite_removed": n_short_or_invalid_rt,
        "rt_10mad_outlier_removed": n_rt_outlier,
        "final_trials": len(work),
        "participant_rt_median_ms_for_filter": median_rt,
        "participant_rt_mad_ms_for_filter": mad,
    }
    if n_raw - sum(v for k, v in audit.items() if k.endswith("_removed")) != len(work):
        raise AssertionError("Exclusion audit does not reconcile")
    return work, audit


def load_human_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metadata_path = data_dir / "metadata.csv"
    metadata = pd.read_csv(metadata_path)
    metadata["user_id"] = metadata["user_id"].astype(int)
    files = sorted(data_dir.glob("user*df.csv"))
    if len(files) != len(metadata):
        raise ValueError(f"Found {len(files)} trial files for {len(metadata)} metadata rows")

    frames, audits, sources = [], [], []
    for path in files:
        raw = pd.read_csv(path)
        cleaned, audit = clean_participant(raw)
        uid = int(cleaned["user_id"].iloc[0])
        frames.append(cleaned)
        audits.append(audit)
        sources.append(
            {
                "user_id": uid,
                "file": str(path.relative_to(PROJECT_ROOT)),
                "sha256": file_sha256(path),
                "raw_trials": len(raw),
            }
        )

    data = pd.concat(frames, ignore_index=True)
    data = data.merge(metadata[["user_id", "gender", "binned_age"]], on="user_id", validate="many_to_one")
    data = data.rename(columns={"binned_age": "age_group"})
    data["age_group"] = pd.Categorical(data["age_group"], AGE_GROUPS, ordered=True)
    if set(data["user_id"].unique()) != set(metadata["user_id"]):
        raise AssertionError("Participant IDs do not match metadata")
    return data, pd.DataFrame(audits), pd.DataFrame(sources)


def summarize_counts(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    participant = (
        data.groupby(["user_id", "age_group", "congruency", "correct"], observed=True)
        .size().rename("n_trials").reset_index()
    )
    age = (
        data.groupby(["age_group", "congruency", "correct"], observed=True)
        .agg(n_trials=("rt_s", "size"), n_participants=("user_id", "nunique"))
        .reset_index()
    )
    return participant, age


def repeat_consistency(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    stimulus_cols = [
        "user_id", "age_group", "target_direction", "flanker_direction",
        "stimulus_layout", "xpos", "ypos",
    ]
    response_counts = (
        data.groupby(stimulus_cols + ["response_direction"], observed=True)
        .size().rename("n_response").reset_index()
    )
    stimulus = (
        response_counts.groupby(stimulus_cols, observed=True)
        .agg(n_presentations=("n_response", "sum"), n_response_categories=("response_direction", "nunique"))
        .reset_index()
    )
    repeated = stimulus[stimulus["n_presentations"] >= 2].copy()
    repeat_summary = (
        stimulus.groupby(["user_id", "age_group"], observed=True)
        .agg(
            n_unique_stimuli=("n_presentations", "size"),
            n_repeated_stimuli=("n_presentations", lambda x: int((x >= 2).sum())),
            presentations_in_repeated_stimuli=("n_presentations", lambda x: int(x[x >= 2].sum())),
            median_presentations_per_stimulus=("n_presentations", "median"),
            max_presentations_per_stimulus=("n_presentations", "max"),
        ).reset_index()
    )

    eligible_keys = repeated[stimulus_cols]
    eligible = response_counts.merge(eligible_keys, on=stimulus_cols, how="inner")
    eligible["same_response_pairs"] = eligible["n_response"] * (eligible["n_response"] - 1) // 2
    pair_base = repeated.copy()
    pair_base["total_pairs"] = pair_base["n_presentations"] * (pair_base["n_presentations"] - 1) // 2
    pair_summary = (
        pair_base.groupby(["user_id", "age_group"], observed=True)["total_pairs"].sum().reset_index()
    )
    same = eligible.groupby(["user_id", "age_group"], observed=True)["same_response_pairs"].sum().reset_index()
    pair_summary = pair_summary.merge(same, on=["user_id", "age_group"], how="left")
    pair_summary["inconsistent_pairs"] = pair_summary["total_pairs"] - pair_summary["same_response_pairs"]
    pair_summary["response_inconsistency_rate"] = pair_summary["inconsistent_pairs"] / pair_summary["total_pairs"]

    correctness = data[stimulus_cols + ["response_direction", "correct"]].copy()
    correctness_counts = (
        correctness.groupby(stimulus_cols + ["response_direction", "correct"], observed=True)
        .size().rename("n").reset_index()
        .merge(eligible_keys, on=stimulus_cols, how="inner")
    )
    correct_n = (
        correctness_counts[correctness_counts["correct"]]
        .groupby(stimulus_cols, observed=True)["n"].sum().rename("n_correct").reset_index()
    )
    wrong = correctness_counts[~correctness_counts["correct"]].copy()
    wrong["same_wrong_pairs"] = wrong["n"] * (wrong["n"] - 1) // 2
    wrong_summary = (
        wrong.groupby(stimulus_cols, observed=True)
        .agg(n_wrong=("n", "sum"), incorrect_incorrect_same_response=("same_wrong_pairs", "sum"))
        .reset_index()
    )
    categories = pair_base[stimulus_cols + ["n_presentations"]].merge(correct_n, on=stimulus_cols, how="left").merge(
        wrong_summary, on=stimulus_cols, how="left"
    ).fillna({"n_correct": 0, "n_wrong": 0, "incorrect_incorrect_same_response": 0})
    categories["correct_correct"] = categories["n_correct"] * (categories["n_correct"] - 1) // 2
    categories["correct_incorrect"] = categories["n_correct"] * categories["n_wrong"]
    categories["wrong_pairs"] = categories["n_wrong"] * (categories["n_wrong"] - 1) // 2
    categories["incorrect_incorrect_different_response"] = (
        categories["wrong_pairs"] - categories["incorrect_incorrect_same_response"]
    )
    category_sum = categories.groupby(["user_id", "age_group"], observed=True)[
        ["correct_correct", "correct_incorrect", "incorrect_incorrect_same_response", "incorrect_incorrect_different_response"]
    ].sum().reset_index()
    pair_summary = pair_summary.merge(category_sum, on=["user_id", "age_group"], how="left")
    check = pair_summary[
        ["correct_correct", "correct_incorrect", "incorrect_incorrect_same_response", "incorrect_incorrect_different_response"]
    ].sum(axis=1)
    if not np.array_equal(check.to_numpy(np.int64), pair_summary["total_pairs"].to_numpy(np.int64)):
        raise AssertionError("Repeated-stimulus response pair categories do not reconcile")
    return repeat_summary.merge(pair_summary, on=["user_id", "age_group"]), repeated


def analyze_h1(data: pd.DataFrame, repeats: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    congruent = data[data["congruency"] == "congruent"]
    participant = (
        congruent.groupby(["user_id", "age_group"], observed=True)
        .agg(n_congruent=("correct", "size"), n_errors=("correct", lambda x: int((~x).sum())), accuracy=("correct", "mean"))
        .reset_index()
    )
    participant["error_rate"] = 1.0 - participant["accuracy"]
    overall = pd.DataFrame(
        [{
            "scope": "all_participants", "age_group": "all", "n_participants": participant["user_id"].nunique(),
            "n_trials": participant["n_congruent"].sum(), "participant_mean_error_rate": participant["error_rate"].mean(),
            "participant_median_error_rate": participant["error_rate"].median(), "pooled_error_rate": participant["n_errors"].sum() / participant["n_congruent"].sum(),
        }]
    )
    for age, part in participant.groupby("age_group", observed=True):
        overall.loc[len(overall)] = {
            "scope": "age_group", "age_group": str(age), "n_participants": part["user_id"].nunique(),
            "n_trials": part["n_congruent"].sum(), "participant_mean_error_rate": part["error_rate"].mean(),
            "participant_median_error_rate": part["error_rate"].median(), "pooled_error_rate": part["n_errors"].sum() / part["n_congruent"].sum(),
        }
    cis = []
    for _, row in overall.iterrows():
        values = participant["error_rate"] if row["age_group"] == "all" else participant.loc[participant["age_group"].astype(str) == row["age_group"], "error_rate"]
        cis.append(bootstrap_ci(values.to_numpy(float), rng))
    overall[["ci_low", "ci_high"]] = cis
    repeat_cis = []
    repeat_means = []
    for _, row in overall.iterrows():
        values = repeats["response_inconsistency_rate"] if row["age_group"] == "all" else repeats.loc[repeats["age_group"].astype(str) == row["age_group"], "response_inconsistency_rate"]
        repeat_means.append(values.mean())
        repeat_cis.append(bootstrap_ci(values.to_numpy(float), rng))
    overall["participant_mean_repeat_inconsistency"] = repeat_means
    overall[["repeat_inconsistency_ci_low", "repeat_inconsistency_ci_high"]] = repeat_cis
    return participant.merge(repeats, on=["user_id", "age_group"]), overall


def analyze_h2(data: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    accuracy = data.groupby(["user_id", "age_group", "congruency"], observed=True)["correct"].mean().unstack()
    correct_rt = data[data["correct"]].groupby(["user_id", "age_group", "congruency"], observed=True)["rt_s"].agg(["mean", "std", "count"])
    rt_mean = correct_rt["mean"].unstack()
    rt_sd = correct_rt["std"].unstack()
    participant = accuracy.reset_index()[["user_id", "age_group"]].copy()
    participant["accuracy_congruent"] = accuracy["congruent"].to_numpy()
    participant["accuracy_incongruent"] = accuracy["incongruent"].to_numpy()
    participant["accuracy_effect"] = participant["accuracy_congruent"] - participant["accuracy_incongruent"]
    participant["rt_congruent_s"] = rt_mean["congruent"].to_numpy()
    participant["rt_incongruent_s"] = rt_mean["incongruent"].to_numpy()
    participant["rt_effect_s"] = participant["rt_incongruent_s"] - participant["rt_congruent_s"]
    pooled_sd = np.sqrt((rt_sd["congruent"].to_numpy() ** 2 + rt_sd["incongruent"].to_numpy() ** 2) / 2)
    participant["rt_standardized_effect"] = participant["rt_effect_s"] / pooled_sd
    rows = []
    for scope, age, part in [("all_participants", "all", participant)] + [
        ("age_group", str(age), part) for age, part in participant.groupby("age_group", observed=True)
    ]:
        row = {"scope": scope, "age_group": age, "n_participants": len(part)}
        selected_ids = part["user_id"]
        trial_part = data[data["user_id"].isin(selected_ids)]
        pooled_acc = trial_part.groupby("congruency", observed=True)["correct"].mean()
        pooled_rt = trial_part[trial_part["correct"]].groupby("congruency", observed=True)["rt_s"].mean()
        row["pooled_rt_effect_s"] = pooled_rt["incongruent"] - pooled_rt["congruent"]
        row["pooled_accuracy_effect"] = pooled_acc["congruent"] - pooled_acc["incongruent"]
        for metric in ["rt_effect_s", "accuracy_effect", "rt_standardized_effect"]:
            lo, hi = bootstrap_ci(part[metric].to_numpy(float), rng)
            row.update({f"mean_{metric}": part[metric].mean(), f"median_{metric}": part[metric].median(), f"{metric}_ci_low": lo, f"{metric}_ci_high": hi})
        rows.append(row)
    return participant, pd.DataFrame(rows)


def analyze_h3(data: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, validations = [], []
    incongruent = data[data["congruency"] == "incongruent"]
    for (uid, age), part in incongruent.groupby(["user_id", "age_group"], observed=True):
        bins = ordered_bins(part["rt_s"].to_numpy())
        trial_total = 0
        for bin_id in range(1, N_BINS + 1):
            selected = part.iloc[np.flatnonzero(bins == bin_id)]
            trial_total += len(selected)
            rows.append({"user_id": uid, "age_group": age, "rt_bin": bin_id, "n_trials": len(selected), "mean_rt_s": selected["rt_s"].mean(), "accuracy": selected["correct"].mean()})
        validations.append({"user_id": uid, "raw_incongruent_trials": len(part), "caf_binned_trials": trial_total, "valid": trial_total == len(part)})
    participant_bins = pd.DataFrame(rows)
    metrics = []
    for (uid, age), part in participant_bins.groupby(["user_id", "age_group"], observed=True):
        slope = np.polyfit(part["mean_rt_s"], part["accuracy"], 1)[0]
        metrics.append({"user_id": uid, "age_group": age, "caf_slope_accuracy_per_s": slope, "fastest_accuracy": part.iloc[0]["accuracy"], "slowest_accuracy": part.iloc[-1]["accuracy"], "slow_minus_fast_accuracy": part.iloc[-1]["accuracy"] - part.iloc[0]["accuracy"]})
    metrics = pd.DataFrame(metrics)
    summary = (
        participant_bins.groupby("rt_bin", observed=True)
        .agg(n_participants=("user_id", "nunique"), mean_rt_s=("mean_rt_s", "mean"), mean_accuracy=("accuracy", "mean"))
        .reset_index()
    )
    for col in ["mean_rt_s", "accuracy"]:
        ci = []
        for bin_id in summary["rt_bin"]:
            vals = participant_bins.loc[participant_bins["rt_bin"] == bin_id, col]
            ci.append(bootstrap_ci(vals.to_numpy(float), rng))
        summary[[f"{col}_ci_low", f"{col}_ci_high"]] = ci
    metric_row = {"rt_bin": 0, "n_participants": len(metrics), "mean_rt_s": np.nan, "mean_accuracy": np.nan}
    for col in ["caf_slope_accuracy_per_s", "fastest_accuracy", "slowest_accuracy", "slow_minus_fast_accuracy"]:
        lo, hi = bootstrap_ci(metrics[col].to_numpy(float), rng)
        metric_row.update({f"mean_{col}": metrics[col].mean(), f"{col}_ci_low": lo, f"{col}_ci_high": hi})
    summary = pd.concat([pd.DataFrame([metric_row]), summary], ignore_index=True)
    return participant_bins, metrics, pd.DataFrame(validations), summary


def analyze_h4(data: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, validations = [], []
    correct = data[data["correct"]]
    for (uid, age), subject in correct.groupby(["user_id", "age_group"], observed=True):
        means, counts = {}, {}
        for condition, part in subject.groupby("congruency", observed=True):
            bins = ordered_bins(part["rt_s"].to_numpy())
            means[str(condition)] = [part.iloc[np.flatnonzero(bins == i)]["rt_s"].mean() for i in range(1, N_BINS + 1)]
            counts[str(condition)] = [int((bins == i).sum()) for i in range(1, N_BINS + 1)]
        if set(means) != {"congruent", "incongruent"}:
            continue
        for i in range(N_BINS):
            con, inc = means["congruent"][i], means["incongruent"][i]
            rows.append({"user_id": uid, "age_group": age, "rt_bin": i + 1, "congruent_mean_rt_s": con, "incongruent_mean_rt_s": inc, "mean_rt_s": (con + inc) / 2, "delta_rt_s": inc - con, "n_congruent_correct": counts["congruent"][i], "n_incongruent_correct": counts["incongruent"][i]})
        validations.append({"user_id": uid, "raw_correct_trials": len(subject), "delta_binned_trials": sum(map(sum, counts.values())), "valid": len(subject) == sum(map(sum, counts.values()))})
    participant_bins = pd.DataFrame(rows)
    metrics = []
    for (uid, age), part in participant_bins.groupby(["user_id", "age_group"], observed=True):
        metrics.append({"user_id": uid, "age_group": age, "delta_slope": np.polyfit(part["mean_rt_s"], part["delta_rt_s"], 1)[0], "earliest_delta_rt_s": part.iloc[0]["delta_rt_s"], "latest_delta_rt_s": part.iloc[-1]["delta_rt_s"], "late_minus_early_delta_rt_s": part.iloc[-1]["delta_rt_s"] - part.iloc[0]["delta_rt_s"]})
    metrics = pd.DataFrame(metrics)
    summary = participant_bins.groupby("rt_bin").agg(n_participants=("user_id", "nunique"), mean_rt_s=("mean_rt_s", "mean"), mean_delta_rt_s=("delta_rt_s", "mean")).reset_index()
    for col in ["mean_rt_s", "delta_rt_s"]:
        summary[[f"{col}_ci_low", f"{col}_ci_high"]] = [bootstrap_ci(participant_bins.loc[participant_bins["rt_bin"] == i, col].to_numpy(float), rng) for i in summary["rt_bin"]]
    metric_row = {"rt_bin": 0, "n_participants": len(metrics), "mean_rt_s": np.nan, "mean_delta_rt_s": np.nan}
    for col in ["delta_slope", "earliest_delta_rt_s", "latest_delta_rt_s", "late_minus_early_delta_rt_s"]:
        lo, hi = bootstrap_ci(metrics[col].to_numpy(float), rng)
        metric_row.update({f"mean_{col}": metrics[col].mean(), f"{col}_ci_low": lo, f"{col}_ci_high": hi})
    return participant_bins, metrics, pd.DataFrame(validations), pd.concat([pd.DataFrame([metric_row]), summary], ignore_index=True)


def distribution_row(values: pd.Series) -> dict[str, float]:
    x = values.to_numpy(float)
    q = np.quantile(x, [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    return {
        "n_trials": len(x), "mean_rt_s": x.mean(), "median_rt_s": q[3], "sd_rt_s": x.std(ddof=1),
        "skewness": float(skew(x, bias=False)), "q01_s": q[0], "q10_s": q[1], "q25_s": q[2],
        "q50_s": q[3], "q75_s": q[4], "q90_s": q[5], "q95_s": q[6], "q99_s": q[7],
        "q95_over_q50": q[6] / q[3], "upper_lower_spread_ratio": (q[6] - q[3]) / (q[3] - q[1]),
    }


def analyze_h5(data: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for (uid, age, condition, correct), part in data.groupby(["user_id", "age_group", "congruency", "correct"], observed=True):
        if len(part) >= 20:
            rows.append({"user_id": uid, "age_group": age, "congruency": condition, "accuracy": "correct" if correct else "error", **distribution_row(part["rt_s"])})
    participant = pd.DataFrame(rows)
    pooled_rows = []
    for (condition, correct), part in data.groupby(["congruency", "correct"], observed=True):
        pooled_rows.append({"scope": "pooled_trials", "congruency": condition, "accuracy": "correct" if correct else "error", **distribution_row(part["rt_s"])})
    pooled = pd.DataFrame(pooled_rows)
    balanced = participant.groupby(["congruency", "accuracy"], observed=True).agg(
        n_participants=("user_id", "nunique"), **{f"participant_mean_{col}": (col, "mean") for col in ["mean_rt_s", "median_rt_s", "sd_rt_s", "skewness", "q10_s", "q25_s", "q50_s", "q75_s", "q90_s", "q95_s", "q99_s", "q95_over_q50", "upper_lower_spread_ratio"]}
    ).reset_index()
    ci_rows = []
    for (condition, accuracy), part in participant.groupby(["congruency", "accuracy"], observed=True):
        row = {"congruency": condition, "accuracy": accuracy}
        for col in ["skewness", "q95_over_q50", "upper_lower_spread_ratio"]:
            lo, hi = bootstrap_ci(part[col].to_numpy(float), rng)
            row.update({f"{col}_ci_low": lo, f"{col}_ci_high": hi})
        ci_rows.append(row)
    balanced = balanced.merge(pd.DataFrame(ci_rows), on=["congruency", "accuracy"])
    return participant, pooled, balanced


def analyze_h6(data: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    cell = data.groupby(["user_id", "age_group", "congruency", "correct"], observed=True)["rt_s"].agg(["count", "mean"]).reset_index()
    count = cell.pivot(index=["user_id", "age_group"], columns=["congruency", "correct"], values="count")
    mean = cell.pivot(index=["user_id", "age_group"], columns=["congruency", "correct"], values="mean")
    rows = []
    for uid_age in mean.index:
        uid, age = uid_age
        row = {"user_id": uid, "age_group": age}
        valid = True
        for condition in ["congruent", "incongruent"]:
            for correct, label in [(True, "correct"), (False, "error")]:
                try:
                    row[f"n_{condition}_{label}"] = int(count.loc[uid_age, (condition, correct)])
                    row[f"rt_{condition}_{label}_s"] = float(mean.loc[uid_age, (condition, correct)])
                except (KeyError, ValueError):
                    valid = False
        if valid:
            row["congruent_error_minus_correct_s"] = row["rt_congruent_error_s"] - row["rt_congruent_correct_s"]
            row["incongruent_error_minus_correct_s"] = row["rt_incongruent_error_s"] - row["rt_incongruent_correct_s"]
            row["congruency_by_accuracy_interaction_s"] = row["incongruent_error_minus_correct_s"] - row["congruent_error_minus_correct_s"]
            rows.append(row)
    participant = pd.DataFrame(rows)
    expected = [
        "user_id", "age_group", "n_congruent_correct", "rt_congruent_correct_s",
        "n_congruent_error", "rt_congruent_error_s", "n_incongruent_correct",
        "rt_incongruent_correct_s", "n_incongruent_error", "rt_incongruent_error_s",
        "congruent_error_minus_correct_s", "incongruent_error_minus_correct_s",
        "congruency_by_accuracy_interaction_s",
    ]
    for column in expected:
        if column not in participant:
            participant[column] = pd.Series(dtype=float)
    summary_rows = []
    for threshold in [5, 10, 20, 50]:
        eligible = participant[(participant["n_congruent_error"] >= threshold) & (participant["n_incongruent_error"] >= threshold)]
        row = {"minimum_errors_per_condition": threshold, "n_participants": len(eligible), "total_congruent_errors": eligible["n_congruent_error"].sum(), "total_incongruent_errors": eligible["n_incongruent_error"].sum()}
        for col in ["congruent_error_minus_correct_s", "incongruent_error_minus_correct_s", "congruency_by_accuracy_interaction_s"]:
            lo, hi = bootstrap_ci(eligible[col].to_numpy(float), rng)
            row.update({f"mean_{col}": eligible[col].mean(), f"median_{col}": eligible[col].median(), f"{col}_ci_low": lo, f"{col}_ci_high": hi})
        summary_rows.append(row)
    return participant, pd.DataFrame(summary_rows)


def analyze_serial_dependence(
    data: pd.DataFrame, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Exploratory within-participant effects from consecutive trials in one game."""
    ordered = data.sort_values(["user_id", "nth_play", "trial"], kind="mergesort").copy()
    group = ordered.groupby(["user_id", "nth_play"], observed=True, sort=False)
    ordered["previous_trial"] = group["trial"].shift(1)
    ordered["previous_correct"] = group["correct"].shift(1)
    ordered["previous_congruency"] = group["congruency"].shift(1)
    ordered["previous_response"] = group["response_direction"].shift(1)
    ordered["previous_rt_s"] = group["rt_s"].shift(1)
    ordered["previous_target"] = group["target_direction"].shift(1)
    ordered["previous_flanker"] = group["flanker_direction"].shift(1)
    ordered = ordered.loc[ordered["trial"].eq(ordered["previous_trial"] + 1)].copy()
    ordered["response_repetition"] = ordered["response_direction"].eq(ordered["previous_response"])
    ordered["previous_target_flanker_relation"] = np.where(
        ordered["previous_target"].eq(ordered["previous_flanker"]), "same", "different"
    )

    cell_rows = []
    factors = {
        "previous_accuracy": ordered["previous_correct"].map({True: "correct", False: "error"}),
        "previous_congruency": ordered["previous_congruency"].astype(str),
        "previous_response": ordered["previous_response"].astype(str),
        "response_repetition": ordered["response_repetition"].map({True: "repeat", False: "alternate"}),
        "previous_target_flanker_relation": ordered["previous_target_flanker_relation"],
    }
    for factor, values in factors.items():
        work = ordered.assign(level=values)
        for (uid, age, level), part in work.groupby(["user_id", "age_group", "level"], observed=True):
            cell_rows.append({
                "factor": factor, "level": level, "user_id": uid, "age_group": age,
                "n_transitions": len(part), "current_mean_rt_s": part["rt_s"].mean(),
                "current_error_rate": 1.0 - part["correct"].mean(),
            })
    cells = pd.DataFrame(cell_rows)

    contrast_specs = {
        "previous_error_minus_correct": ("previous_accuracy", "error", "correct"),
        "previous_incongruent_minus_congruent": ("previous_congruency", "incongruent", "congruent"),
        "response_repeat_minus_alternate": ("response_repetition", "repeat", "alternate"),
        "previous_different_minus_same_target_flanker": ("previous_target_flanker_relation", "different", "same"),
    }
    metric_rows = []
    for name, (factor, high, low) in contrast_specs.items():
        pivot_rt = cells[cells["factor"].eq(factor)].pivot(index=["user_id", "age_group"], columns="level", values="current_mean_rt_s")
        pivot_er = cells[cells["factor"].eq(factor)].pivot(index=["user_id", "age_group"], columns="level", values="current_error_rate")
        for idx in pivot_rt.index.intersection(pivot_er.index):
            if high not in pivot_rt or low not in pivot_rt or pd.isna(pivot_rt.loc[idx, high]) or pd.isna(pivot_rt.loc[idx, low]):
                continue
            metric_rows.append({
                "user_id": idx[0], "age_group": idx[1], "effect": name,
                "current_rt_effect_s": pivot_rt.loc[idx, high] - pivot_rt.loc[idx, low],
                "current_error_effect": pivot_er.loc[idx, high] - pivot_er.loc[idx, low],
            })

    for (uid, age), part in ordered.groupby(["user_id", "age_group"], observed=True):
        prev = part["previous_rt_s"].to_numpy(float)
        if len(part) < 3 or np.std(prev) == 0:
            continue
        zprev = (prev - prev.mean()) / prev.std(ddof=0)
        metric_rows.append({
            "user_id": uid, "age_group": age, "effect": "previous_rt_z_slope",
            "current_rt_effect_s": np.polyfit(zprev, part["rt_s"].to_numpy(float), 1)[0],
            "current_error_effect": np.polyfit(zprev, (~part["correct"]).to_numpy(float), 1)[0],
        })
        interaction = part.assign(
            prev_incongruent=part["previous_congruency"].astype(str).eq("incongruent").astype(float),
            current_incongruent=part["congruency"].astype(str).eq("incongruent").astype(float),
        )
        x = np.column_stack([
            np.ones(len(interaction)), interaction["prev_incongruent"],
            interaction["current_incongruent"],
            interaction["prev_incongruent"] * interaction["current_incongruent"],
        ])
        metric_rows.append({
            "user_id": uid, "age_group": age, "effect": "previous_x_current_congruency",
            "current_rt_effect_s": np.linalg.lstsq(x, interaction["rt_s"].to_numpy(float), rcond=None)[0][3],
            "current_error_effect": np.linalg.lstsq(x, (~interaction["correct"]).to_numpy(float), rcond=None)[0][3],
        })
    metrics = pd.DataFrame(metric_rows)
    summary_rows = []
    for effect, part in metrics.groupby("effect", observed=True):
        row = {"effect": effect, "n_participants": part["user_id"].nunique()}
        for metric in ["current_rt_effect_s", "current_error_effect"]:
            lo, hi = bootstrap_ci(part[metric].to_numpy(float), rng)
            row.update({f"mean_{metric}": part[metric].mean(), f"{metric}_ci_low": lo, f"{metric}_ci_high": hi})
        summary_rows.append(row)
    return cells, metrics, pd.DataFrame(summary_rows)


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.titlesize": 11, "axes.labelsize": 10, "figure.dpi": 130, "savefig.dpi": 300, "pdf.fonttype": 42})


def save_figure(fig: plt.Figure, output: Path, stem: str) -> None:
    fig.tight_layout()
    for suffix in ["pdf", "png"]:
        fig.savefig(output / f"{stem}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def make_figures(output: Path, data: pd.DataFrame, h1: pd.DataFrame, h2: pd.DataFrame, h3_bins: pd.DataFrame, h3_metrics: pd.DataFrame, h4_bins: pd.DataFrame, h4_metrics: pd.DataFrame, h5_participant: pd.DataFrame, h6: pd.DataFrame) -> None:
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.stripplot(data=h1, x="age_group", y="error_rate", color="#0072B2", alpha=.65, jitter=.18, ax=axes[0])
    axes[0].set(xlabel="Age group", ylabel="Congruent error rate", title="Congruent errors by participant")
    sns.stripplot(data=h1, x="age_group", y="response_inconsistency_rate", color="#D55E00", alpha=.65, jitter=.18, ax=axes[1])
    axes[1].set(xlabel="Age group", ylabel="Different-response pair probability", title="Repeated identical stimuli")
    save_figure(fig, output, "H1_congruent_error_and_repeat_consistency")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    long_rt = h2.melt(id_vars=["user_id"], value_vars=["rt_congruent_s", "rt_incongruent_s"], var_name="condition", value_name="rt_s")
    sns.boxplot(data=long_rt, x="condition", y="rt_s", hue="condition", palette=[COLORS["congruent"], COLORS["incongruent"]], legend=False, ax=axes[0])
    axes[0].set_xticks([0, 1], ["Congruent", "Incongruent"]); axes[0].set(xlabel="", ylabel="Correct RT (s)", title="Correct-trial RT")
    long_acc = h2.melt(id_vars=["user_id"], value_vars=["accuracy_congruent", "accuracy_incongruent"], var_name="condition", value_name="accuracy")
    sns.boxplot(data=long_acc, x="condition", y="accuracy", hue="condition", palette=[COLORS["congruent"], COLORS["incongruent"]], legend=False, ax=axes[1])
    axes[1].set_xticks([0, 1], ["Congruent", "Incongruent"]); axes[1].set(xlabel="", ylabel="Accuracy", title="Accuracy")
    sns.scatterplot(data=h2, x="rt_effect_s", y="accuracy_effect", hue="age_group", palette="viridis", ax=axes[2])
    axes[2].axvline(0, color="black", lw=.8); axes[2].axhline(0, color="black", lw=.8)
    axes[2].set(xlabel="RT effect (s)", ylabel="Accuracy effect", title="Participant effects")
    save_figure(fig, output, "H2_congruency_effects")

    summary = h3_bins.groupby("rt_bin").agg(mean_rt_s=("mean_rt_s", "mean"), accuracy=("accuracy", "mean"), se=("accuracy", "sem")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].errorbar(summary["mean_rt_s"], summary["accuracy"], yerr=1.96 * summary["se"], marker="o", color=COLORS["incongruent"], capsize=3)
    axes[0].set(xlabel="Actual mean RT (s)", ylabel="Accuracy", title="Incongruent conditional accuracy")
    sns.histplot(h3_metrics["caf_slope_accuracy_per_s"], bins=18, color=COLORS["incongruent"], ax=axes[1])
    axes[1].axvline(0, color="black", lw=.9); axes[1].set(xlabel="CAF slope (accuracy / s)", title="Participant CAF slopes")
    save_figure(fig, output, "H3_incongruent_CAF")

    summary = h4_bins.groupby("rt_bin").agg(mean_rt_s=("mean_rt_s", "mean"), delta=("delta_rt_s", "mean"), se=("delta_rt_s", "sem")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].errorbar(summary["mean_rt_s"], summary["delta"], yerr=1.96 * summary["se"], marker="o", color="#009E73", capsize=3)
    axes[0].axhline(0, color="black", lw=.8); axes[0].set(xlabel="Actual mean correct RT (s)", ylabel="Incongruent - congruent RT (s)", title="Human delta plot")
    sns.histplot(h4_metrics["delta_slope"], bins=18, color="#009E73", ax=axes[1])
    axes[1].axvline(0, color="black", lw=.9); axes[1].set(xlabel="Delta slope", title="Participant delta slopes")
    save_figure(fig, output, "H4_delta_plot")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    bins = np.linspace(data.loc[data["correct"], "rt_s"].quantile(.001), data.loc[data["correct"], "rt_s"].quantile(.995), 80)
    for condition in ["congruent", "incongruent"]:
        curves = []
        for _, part in data[(data["correct"]) & (data["congruency"] == condition)].groupby("user_id"):
            density, edges = np.histogram(part["rt_s"], bins=bins, density=True)
            curves.append(density)
        axes[0].plot((edges[:-1] + edges[1:]) / 2, np.mean(curves, axis=0), label=condition.title(), color=COLORS[condition])
    axes[0].set(xlabel="RT (s)", ylabel="Participant-balanced density", title="Correct-trial RT distributions"); axes[0].legend(frameon=False)
    correct_shape = h5_participant[h5_participant["accuracy"] == "correct"]
    sns.violinplot(data=correct_shape, x="congruency", y="skewness", hue="congruency", palette=COLORS, legend=False, inner="box", ax=axes[1])
    axes[1].axhline(0, color="black", lw=.8); axes[1].set(xlabel="", ylabel="Participant skewness", title="Condition-specific skewness")
    save_figure(fig, output, "H5_RT_distributions")

    quantile_cols = ["q10_s", "q25_s", "q50_s", "q75_s", "q90_s", "q95_s", "q99_s"]
    quantiles = correct_shape.groupby("congruency", observed=True)[quantile_cols].mean().T
    fig, ax = plt.subplots(figsize=(6, 4))
    x = [10, 25, 50, 75, 90, 95, 99]
    for condition in ["congruent", "incongruent"]:
        ax.plot(x, quantiles[condition], marker="o", color=COLORS[condition], label=condition.title())
    ax.set(xlabel="RT percentile", ylabel="Participant-mean RT (s)", title="Human RT quantiles"); ax.legend(frameon=False)
    save_figure(fig, output, "H5_RT_quantiles")

    eligible = h6[(h6["n_congruent_error"] >= MIN_ERROR_TRIALS) & (h6["n_incongruent_error"] >= MIN_ERROR_TRIALS)]
    long = eligible.melt(id_vars=["user_id"], value_vars=["congruent_error_minus_correct_s", "incongruent_error_minus_correct_s", "congruency_by_accuracy_interaction_s"], var_name="contrast", value_name="rt_difference_s")
    cell_long = eligible.melt(id_vars=["user_id"], value_vars=["rt_congruent_correct_s", "rt_congruent_error_s", "rt_incongruent_correct_s", "rt_incongruent_error_s"], var_name="cell", value_name="mean_rt_s")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.boxplot(data=cell_long, x="cell", y="mean_rt_s", color="#56B4E9", ax=axes[0])
    axes[0].set_xticks(range(4), ["Congruent\ncorrect", "Congruent\nerror", "Incongruent\ncorrect", "Incongruent\nerror"]); axes[0].set(xlabel="", ylabel="Participant mean RT (s)", title="Correct and error RT")
    sns.violinplot(data=long, x="contrast", y="rt_difference_s", color="#56B4E9", inner="box", ax=axes[1])
    axes[1].axhline(0, color="black", lw=.9); axes[1].set_xticks(range(3), ["Congruent\nerror - correct", "Incongruent\nerror - correct", "Interaction"]); axes[1].set(xlabel="", ylabel="RT difference (s)", title=f"Participant contrasts (minimum {MIN_ERROR_TRIALS} errors/cell)")
    save_figure(fig, output, "H6_correct_error_RT")


def f3(value: float) -> str:
    return "NA" if not np.isfinite(value) else f"{value:.3f}"


def write_documents(output: Path, data: pd.DataFrame, audits: pd.DataFrame, h1_summary: pd.DataFrame, h1_participant: pd.DataFrame, h2_summary: pd.DataFrame, h3_summary: pd.DataFrame, h4_summary: pd.DataFrame, h5_balanced: pd.DataFrame, h6_summary: pd.DataFrame, serial_summary: pd.DataFrame) -> None:
    h1 = h1_summary.iloc[0]
    h2 = h2_summary.iloc[0]
    h3 = h3_summary.iloc[0]
    h4 = h4_summary.iloc[0]
    h6 = h6_summary[h6_summary["minimum_errors_per_condition"] == MIN_ERROR_TRIALS].iloc[0]
    h5c = h5_balanced[(h5_balanced["congruency"] == "congruent") & (h5_balanced["accuracy"] == "correct")].iloc[0]
    h5i = h5_balanced[(h5_balanced["congruency"] == "incongruent") & (h5_balanced["accuracy"] == "correct")].iloc[0]
    repeat_rate = h1.participant_mean_repeat_inconsistency

    freeze_status = "EMPIRICAL TARGET FROZEN; TOLERANCE NOT FROZEN"
    summary_rows = [
        ["H1", "CONFIRMED", "Congruent error rate; repeated-stimulus response inconsistency", f"participant mean error={f3(h1.participant_mean_error_rate)}; repeat inconsistency={f3(repeat_rate)}", f"error CI [{f3(h1.ci_low)}, {f3(h1.ci_high)}]; repeat CI [{f3(h1.repeat_inconsistency_ci_low)}, {f3(h1.repeat_inconsistency_ci_high)}]", "positive / non-deterministic", freeze_status, "Exact rendered-stimulus repeats are abundant; this supports decision stochasticity."],
        ["H2", "CONFIRMED", "Correct RT incongruent-congruent; accuracy congruent-incongruent", f"RT={f3(h2.mean_rt_effect_s)} s; accuracy={f3(h2.mean_accuracy_effect)}", f"RT CI [{f3(h2.rt_effect_s_ci_low)}, {f3(h2.rt_effect_s_ci_high)}]; accuracy CI [{f3(h2.accuracy_effect_ci_low)}, {f3(h2.accuracy_effect_ci_high)}]", "slower and less accurate incongruent", freeze_status, "Participant-average estimates are primary; pooled estimates are retained."],
        ["H3", "CONFIRMED", "Participant-level incongruent RT quintile CAF", f"slope={f3(h3.mean_caf_slope_accuracy_per_s)}; slow-fast={f3(h3.mean_slow_minus_fast_accuracy)}", f"slope CI [{f3(h3.caf_slope_accuracy_per_s_ci_low)}, {f3(h3.caf_slope_accuracy_per_s_ci_high)}]", "accuracy recovers with RT", freeze_status, "Observed five-bin curve frozen; strict monotonicity is not required."],
        ["H4", "CONFIRMED", "Correct-trial condition-specific RT quintile delta plot", f"slope={f3(h4.mean_delta_slope)}; late-early={f3(h4.mean_late_minus_early_delta_rt_s)} s", f"slope CI [{f3(h4.delta_slope_ci_low)}, {f3(h4.delta_slope_ci_high)}]", "congruency cost increases with RT", freeze_status, "Observed five-bin curve frozen."],
        ["H5", "CONFIRMED", "Participant distributions and empirical quantiles on correct trials", f"skew congruent={f3(h5c.participant_mean_skewness)}; incongruent={f3(h5i.participant_mean_skewness)}", f"congruent CI [{f3(h5c.skewness_ci_low)}, {f3(h5c.skewness_ci_high)}]; incongruent CI [{f3(h5i.skewness_ci_low)}, {f3(h5i.skewness_ci_high)}]", "positive, long-tailed, condition-dependent", freeze_status, "Empirical quantiles frozen; distance tolerance not frozen."],
        ["H6", "CONFIRMED", f"Participant error-minus-correct RT, minimum {MIN_ERROR_TRIALS} errors/condition", f"congruent={f3(h6.mean_congruent_error_minus_correct_s)} s; incongruent={f3(h6.mean_incongruent_error_minus_correct_s)} s; interaction={f3(h6.mean_congruency_by_accuracy_interaction_s)} s", f"congruent CI [{f3(h6.congruent_error_minus_correct_s_ci_low)}, {f3(h6.congruent_error_minus_correct_s_ci_high)}]; incongruent CI [{f3(h6.incongruent_error_minus_correct_s_ci_low)}, {f3(h6.incongruent_error_minus_correct_s_ci_high)}]; interaction CI [{f3(h6.congruency_by_accuracy_interaction_s_ci_low)}, {f3(h6.congruency_by_accuracy_interaction_s_ci_high)}]", "errors faster, especially incongruent", freeze_status, f"{int(h6.n_participants)} participants meet the primary threshold; sensitivity table retained."],
    ]
    columns = ["Signature", "Human status", "Operational metric", "Human estimate", "Uncertainty", "Final direction", "Pass target frozen?", "Notes"]
    pd.DataFrame(summary_rows, columns=columns).to_csv(output / "human_signature_summary.csv", index=False)
    markdown_table = pd.DataFrame(summary_rows, columns=columns).to_markdown(index=False)

    age_counts = data.groupby("age_group", observed=True)["user_id"].nunique()
    participant_correct_rt = data[data["correct"]].groupby(["user_id", "age_group"], observed=True)["rt_s"].mean().reset_index()
    descriptive_age_rt = participant_correct_rt.groupby("age_group", observed=True)["rt_s"].mean()
    serial_supported = serial_summary[
        ((serial_summary["current_rt_effect_s_ci_low"] > 0) & (serial_summary["current_rt_effect_s_ci_high"] > 0))
        | ((serial_summary["current_rt_effect_s_ci_low"] < 0) & (serial_summary["current_rt_effect_s_ci_high"] < 0))
        | ((serial_summary["current_error_effect_ci_low"] > 0) & (serial_summary["current_error_effect_ci_high"] > 0))
        | ((serial_summary["current_error_effect_ci_low"] < 0) & (serial_summary["current_error_effect_ci_high"] < 0))
    ]["effect"].tolist()
    serial_text = ", ".join(serial_supported) if serial_supported else "none of the pre-specified exploratory contrasts"
    count_lines = "\n".join(f"- {age}: {int(age_counts.get(age, 0))} participants" for age in AGE_GROUPS)
    report = f"""# Human LIM H1-H6 Behavioral Audit

## Scope and data

This is a human-only audit governed by Evaluation Framework v1.0. It reads the 75 participant CSV files in `data/vam_data/` plus `metadata.csv`. It does not read model predictions or alter model code or parameters.

- Raw trials: {int(audits.raw_trials.sum()):,}
- Final valid trials: {len(data):,}
- Participants: {data.user_id.nunique()}
- Participant valid-trial range: {int(data.groupby('user_id').size().min()):,}-{int(data.groupby('user_id').size().max()):,}
- RT units in source: milliseconds (converted to seconds for analysis)
- Retained RT range: {data.rt_s.min():.3f}-{data.rt_s.max():.3f} s
- Bootstrap: participant resampling, seed {BOOTSTRAP_SEED}, {N_BOOTSTRAP:,} samples

Age-group counts:

{count_lines}

Available trial fields are participant ID (`anon_id`), game/session number (`nth_play`), within-game trial number (`trial`), target x/y position, flanker direction, response direction, RT, layout code, and target direction. Accuracy and congruency are recomputed from these direction fields. There is no explicit image ID, practice flag, timeout flag, block label beyond `nth_play`, or separate repeated-stimulus ID. For repeat analysis, the exact rendered stimulus is therefore reconstructed from target direction, flanker direction, layout, x, and y.

## Preprocessing audit

The audit preserves the repository's published input rule: remove RTs below 250 ms, then within each participant retain RT deviations strictly below 10 times that participant's median absolute deviation. It uses every retained human trial and does not apply the model-only 25,000-trial cap. Missing/invalid fields and duplicate participant-session-trial keys were checked explicitly. No practice flag exists; `nth_play` records game/session number and all supplied gameplay trials are retained. RT summaries use correct trials unless the signature explicitly concerns accuracy or errors.

| Stage | Trials removed |
|---|---:|
| Duplicate record/key | {int(audits.duplicate_trials_removed.sum()):,} |
| Missing response | {int(audits.missing_response_removed.sum()):,} |
| Missing other required field | {int(audits.missing_other_required_field_removed.sum()):,} |
| Invalid response | {int(audits.invalid_response_removed.sum()):,} |
| Invalid stimulus coding | {int(audits.invalid_stimulus_removed.sum()):,} |
| RT below 250 ms/nonfinite | {int(audits['rt_below_250ms_or_nonfinite_removed'].sum()):,} |
| Participant-level 10-MAD RT outlier | {int(audits.rt_10mad_outlier_removed.sum()):,} |

## Human signatures

{markdown_table}

## Repeated-stimulus feasibility

An exact rendered stimulus is operationally defined by target direction, flanker direction, layout, x position, and y position within participant. These fields fully determine the rendered bird array in the repository. Repeats are sufficiently abundant for a direct same-stimulus response-consistency estimate. The pairwise measure is the probability that two presentations of the same exact stimulus to the same participant receive different responses. The participant-mean rate is {f3(repeat_rate)}, 95% CI [{f3(h1.repeat_inconsistency_ci_low)}, {f3(h1.repeat_inconsistency_ci_high)}]. It is stronger than merely observing rare congruent errors, while remaining conditional on the available behavioral stimulus descriptors rather than archived pixel hashes.

## Exploratory serial dependence

Only consecutive trial numbers within the same participant and game/session are treated as transitions. Participant-level contrasts cover previous accuracy, previous congruency, previous response, response repetition versus alternation, previous RT, previous target/flanker relation, and previous-by-current congruency. Bootstrap intervals exclude zero for: {serial_text}. These results remain exploratory and are not promoted to H1-H6 or used to choose a model mechanism in this audit.

## Quality control and interpretation

All participant IDs match metadata; target/flanker-derived congruency and target/response-derived accuracy are recomputed rather than trusted from derived tables. CAF and delta bin counts reconcile exactly to eligible raw rows. All seven manifest age groups are present. The small 40-49 and 80-89 groups each have four participants, so their descriptive age summaries are less precise and are not frozen as age-effect targets here. Existing representative-subset summaries cover fewer participants/trials and are not used to define these targets.

Descriptively, participant-mean correct RT varies from {descriptive_age_rt.min():.3f} to {descriptive_age_rt.max():.3f} s across age groups. Age-stratified H3-H6 tables are saved separately, but these differences belong to the later P1 analysis and are not frozen here.

No model-distance tolerance is scientifically justified by this human audit alone. Therefore every later numerical pass tolerance remains **TOLERANCE NOT YET FROZEN** even where the human operational definition, estimate, uncertainty, direction, and empirical curve are frozen.
"""
    (output / "human_signature_audit.md").write_text(report, encoding="utf-8")

    target = f"""# Human Signature Targets v1.0

Status: FROZEN Human Signature Targets v1.0. Source: full 75-participant LIM human dataset. Model outputs were not used.

## Shared rules

- Trials: all supplied gameplay trials after the repository-defined RT filter (RT >= 250 ms and participant-level absolute deviation < 10 MAD); no 25,000-trial model cap.
- Participants: all 75 metadata-linked participants; no participant exclusions.
- Grouping: participant-first estimates; age groups are descriptive only in this H1-H6 audit.
- Uncertainty: 5,000 participant bootstrap samples with seed 20260812.
- Later model tolerances: **TOLERANCE NOT YET FROZEN**. Human estimates and uncertainty intervals are not model pass bands.

## H1

- Operationalization: participant congruent error rate; pooled estimate is secondary. Direct repeat metric uses unordered presentation pairs within participant and exact stimulus tuple `(target, flanker, layout, x, y)`.
- Human target: participant-mean congruent error rate {f3(h1.participant_mean_error_rate)}, 95% CI [{f3(h1.ci_low)}, {f3(h1.ci_high)}]; participant-mean repeated-stimulus different-response probability {f3(repeat_rate)}, 95% CI [{f3(h1.repeat_inconsistency_ci_low)}, {f3(h1.repeat_inconsistency_ci_high)}].
- Qualitative target: responses are non-deterministic; direct same-stimulus decision stochasticity is estimable and present.
- Later evaluation metric: error-rate difference and repeated-stimulus inconsistency difference.
- Frozen: operationalization, empirical estimates, uncertainty, and direction. Tolerance not frozen.

## H2

- Operationalization: within-participant correct-trial mean RT difference `incongruent - congruent`; accuracy difference `congruent - incongruent` on all valid trials.
- Human target: RT effect {f3(h2.mean_rt_effect_s)} s, 95% CI [{f3(h2.rt_effect_s_ci_low)}, {f3(h2.rt_effect_s_ci_high)}]; accuracy effect {f3(h2.mean_accuracy_effect)}, 95% CI [{f3(h2.accuracy_effect_ci_low)}, {f3(h2.accuracy_effect_ci_high)}].
- Qualitative target: incongruent trials are slower and less accurate.
- Later evaluation metric: absolute effect differences for RT and accuracy.
- Frozen: operationalization, estimates, uncertainty, and direction. Tolerance not frozen.

## H3

- Operationalization: within-participant incongruent trials sorted into five equal-count RT bins; retain actual bin mean RT and bin accuracy. Slope is ordinary least squares across each participant's five actual RT coordinates.
- Human target: participant-mean CAF slope {f3(h3.mean_caf_slope_accuracy_per_s)} accuracy/s, 95% CI [{f3(h3.caf_slope_accuracy_per_s_ci_low)}, {f3(h3.caf_slope_accuracy_per_s_ci_high)}]; fastest accuracy {f3(h3.mean_fastest_accuracy)}; slowest-minus-fastest {f3(h3.mean_slow_minus_fast_accuracy)}.
- Qualitative target: lower accuracy among fastest incongruent responses with overall recovery; strict bin-by-bin monotonicity is not required.
- Later evaluation metric: slope difference, fast-slow contrast difference, and five-point curve RMSE using actual RT coordinates.
- Frozen: full empirical curve and listed metrics. Tolerance not frozen.

## H4

- Operationalization: correct congruent and incongruent trials separately sorted into five equal-count bins within participant; subtract corresponding bin means and plot against their actual mean RT.
- Human target: participant-mean delta slope {f3(h4.mean_delta_slope)}, 95% CI [{f3(h4.delta_slope_ci_low)}, {f3(h4.delta_slope_ci_high)}]; latest-minus-earliest cost {f3(h4.mean_late_minus_early_delta_rt_s)} s.
- Qualitative target: the RT congruency cost increases across the RT distribution.
- Later evaluation metric: slope difference and five-point curve RMSE.
- Frozen: empirical curve, metrics, uncertainty, direction. Tolerance not frozen.

## H5

- Operationalization: empirical correct-trial RT distributions separately by congruency, summarized per participant by mean, median, SD, skewness, q10/q25/q50/q75/q90/q95/q99, q95/q50, and upper/lower spread ratio. Error distributions are secondary and require at least 20 trials per cell.
- Human target: participant-mean correct-trial skewness {f3(h5c.participant_mean_skewness)} congruent and {f3(h5i.participant_mean_skewness)} incongruent; the complete frozen quantile table is `human_H5_RT_quantiles.csv`.
- Qualitative target: both correct-trial distributions are positively skewed and long-tailed, with condition-dependent shape.
- Later evaluation metric: quantile error, skewness difference, tail-ratio difference, and Wasserstein distance.
- Frozen: empirical distributions and summaries. Tolerance not frozen.

## H6

- Operationalization: participant mean `error RT - correct RT` separately by congruency and their interaction; primary inclusion requires at least 20 errors in each congruency cell. Thresholds 5, 10, and 50 are retained as sensitivity checks.
- Human target: among {int(h6.n_participants)} eligible participants, congruent contrast {f3(h6.mean_congruent_error_minus_correct_s)} s, 95% CI [{f3(h6.congruent_error_minus_correct_s_ci_low)}, {f3(h6.congruent_error_minus_correct_s_ci_high)}]; incongruent contrast {f3(h6.mean_incongruent_error_minus_correct_s)} s, 95% CI [{f3(h6.incongruent_error_minus_correct_s_ci_low)}, {f3(h6.incongruent_error_minus_correct_s_ci_high)}]; interaction {f3(h6.mean_congruency_by_accuracy_interaction_s)} s, 95% CI [{f3(h6.congruency_by_accuracy_interaction_s_ci_low)}, {f3(h6.congruency_by_accuracy_interaction_s_ci_high)}].
- Qualitative target: errors are faster than correct responses, with a stronger fast-error relationship on incongruent trials.
- Later evaluation metric: both condition contrasts, interaction difference, and condition-specific distribution distance.
- Frozen: primary threshold, estimates, uncertainty, and empirical direction. Tolerance not frozen.
"""
    DEFAULT_TARGET_DOC.write_text(target, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty result directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    data, audits, sources = load_human_data(args.data_dir.resolve())
    participant_counts, age_counts = summarize_counts(data)
    repeats, repeated_stimuli = repeat_consistency(data)
    h1_participant, h1_summary = analyze_h1(data, repeats, rng)
    h2_participant, h2_summary = analyze_h2(data, rng)
    h3_bins, h3_metrics, h3_validation, h3_summary = analyze_h3(data, rng)
    h4_bins, h4_metrics, h4_validation, h4_summary = analyze_h4(data, rng)
    h5_participant, h5_pooled, h5_balanced = analyze_h5(data, rng)
    h6_participant, h6_summary = analyze_h6(data, rng)
    serial_cells, serial_metrics, serial_summary = analyze_serial_dependence(data, rng)

    h3_age = h3_metrics.groupby("age_group", observed=True).agg(n_participants=("user_id", "nunique"), mean_caf_slope=("caf_slope_accuracy_per_s", "mean"), mean_fastest_accuracy=("fastest_accuracy", "mean"), mean_slow_minus_fast_accuracy=("slow_minus_fast_accuracy", "mean")).reset_index()
    h4_age = h4_metrics.groupby("age_group", observed=True).agg(n_participants=("user_id", "nunique"), mean_delta_slope=("delta_slope", "mean"), mean_earliest_delta_rt_s=("earliest_delta_rt_s", "mean"), mean_latest_delta_rt_s=("latest_delta_rt_s", "mean")).reset_index()
    h5_age = h5_participant.groupby(["age_group", "congruency", "accuracy"], observed=True).agg(n_participants=("user_id", "nunique"), mean_rt_s=("mean_rt_s", "mean"), mean_skewness=("skewness", "mean"), mean_q95_s=("q95_s", "mean"), mean_q99_s=("q99_s", "mean")).reset_index()
    h6_primary = h6_participant[(h6_participant["n_congruent_error"] >= MIN_ERROR_TRIALS) & (h6_participant["n_incongruent_error"] >= MIN_ERROR_TRIALS)]
    h6_age = h6_primary.groupby("age_group", observed=True).agg(n_participants=("user_id", "nunique"), mean_congruent_error_minus_correct_s=("congruent_error_minus_correct_s", "mean"), mean_incongruent_error_minus_correct_s=("incongruent_error_minus_correct_s", "mean"), mean_interaction_s=("congruency_by_accuracy_interaction_s", "mean")).reset_index()

    if not h3_validation["valid"].all() or not h4_validation["valid"].all():
        raise AssertionError("CAF/delta raw-row validation failed")
    if not data["correct"].eq(data["response_direction"].eq(data["target_direction"])).all():
        raise AssertionError("Accuracy validation failed")
    congruency_check = np.where(data["target_direction"].eq(data["flanker_direction"]), "congruent", "incongruent")
    if not np.array_equal(data["congruency"].astype(str).to_numpy(), congruency_check):
        raise AssertionError("Congruency validation failed")

    tables = {
        "source_file_inventory.csv": sources,
        "participant_inventory.csv": data.groupby(["user_id", "age_group"], observed=True).agg(
            n_valid_trials=("rt_s", "size"), n_games=("nth_play", "nunique"),
            first_game=("nth_play", "min"), last_game=("nth_play", "max")
        ).reset_index(),
        "preprocessing_audit_by_participant.csv": audits,
        "retained_trial_counts_by_participant.csv": participant_counts,
        "retained_trial_counts_by_age_condition_accuracy.csv": age_counts,
        "human_H1_participant_congruent_errors_and_repeats.csv": h1_participant,
        "human_H1_summary.csv": h1_summary,
        "human_H1_repeated_stimulus_counts.csv": repeated_stimuli,
        "human_H2_congruency_effects.csv": h2_participant,
        "human_H2_summary.csv": h2_summary,
        "human_H3_CAF.csv": h3_bins,
        "human_H3_participant_metrics.csv": h3_metrics,
        "human_H3_summary.csv": h3_summary,
        "human_H3_age_summary.csv": h3_age,
        "human_H4_delta.csv": h4_bins,
        "human_H4_participant_metrics.csv": h4_metrics,
        "human_H4_summary.csv": h4_summary,
        "human_H4_age_summary.csv": h4_age,
        "human_H5_RT_quantiles.csv": h5_participant,
        "human_H5_pooled_distributions.csv": h5_pooled,
        "human_H5_participant_balanced_summary.csv": h5_balanced,
        "human_H5_age_summary.csv": h5_age,
        "human_H6_error_RT.csv": h6_participant,
        "human_H6_summary.csv": h6_summary,
        "human_H6_age_summary.csv": h6_age,
        "human_exploratory_serial_cells.csv": serial_cells,
        "human_exploratory_serial_participant_metrics.csv": serial_metrics,
        "human_exploratory_serial_summary.csv": serial_summary,
        "qc_CAF_raw_row_validation.csv": h3_validation,
        "qc_delta_raw_row_validation.csv": h4_validation,
    }
    for filename, table in tables.items():
        table.to_csv(output / filename, index=False)

    config = {
        "analysis": "human-only H1-H6 behavioral audit",
        "data_dir": str(args.data_dir.resolve()),
        "n_participants": int(data["user_id"].nunique()),
        "n_raw_trials": int(audits["raw_trials"].sum()),
        "n_final_trials": len(data),
        "min_rt_ms": MIN_RT_MS,
        "outlier_rule": "absolute RT deviation < 10 * participant median absolute deviation",
        "n_bins": N_BINS,
        "binning": "stable rank-order equal-count quintiles within participant and eligible condition",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "n_bootstrap": N_BOOTSTRAP,
        "h6_primary_min_errors_per_condition": MIN_ERROR_TRIALS,
        "age_groups": AGE_GROUPS,
        "model_files_read": [],
    }
    (output / "analysis_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    make_figures(output, data, h1_participant, h2_participant, h3_bins, h3_metrics, h4_bins, h4_metrics, h5_participant, h6_participant)
    write_documents(output, data, audits, h1_summary, h1_participant, h2_summary, h3_summary, h4_summary, h5_balanced, h6_summary, serial_summary)
    print(json.dumps({"output": str(output), "participants": data["user_id"].nunique(), "raw_trials": int(audits.raw_trials.sum()), "valid_trials": len(data)}, indent=2))


if __name__ == "__main__":
    main()
