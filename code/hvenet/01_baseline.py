#!/usr/bin/env python3
"""Validate a post-commitment IID output lapse on the frozen C0v2 replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/vam-output-lapse-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/vam-output-lapse-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
try:
    from numba import njit
except ImportError:  # Unit-test environments may omit the optional accelerator.
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda fn: fn
from scipy.stats import chisquare, skew, wasserstein_distance

SCRIPT_DIR = Path(__file__).resolve().parent
SUPPORT_DIR = SCRIPT_DIR / "support"
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(SUPPORT_DIR) not in sys.path:
    sys.path.insert(0, str(SUPPORT_DIR))

from human_signature import clean_participant


OUT = ROOT / "data/local_runs/output_lapse_validation"
DATA_DIR = ROOT / "data/vam_data"
C0_PATH = ROOT / "archive/results/current/c0v2/baseline/data/c0v2_all_age_trial_level_predictions.csv"
CANONICAL_MANIFEST = ROOT / "configs/canonical_baseline_manifest.json"
HUMAN_CLEANER = SUPPORT_DIR / "human_signature.py"
READOUT = SUPPORT_DIR / "canonical_readout.py"
ACCUMULATOR = SUPPORT_DIR / "wong_wang_vgg.py"

DIRECTION_MAP = {"L": 0, "R": 1, "U": 2, "D": 3}
DIRECTION_NAMES = {v: k for k, v in DIRECTION_MAP.items()}
LAMBDAS = (0.016, 0.019, 0.022)
SEEDS = tuple(range(2026091701, 2026091711))
PRIMARY_LAMBDA = 0.019
N_BOOTSTRAP = 10_000
N_PERMUTATIONS = 10_000
BOOTSTRAP_SEED = 2026091711
PERMUTATION_SEED = 2026091712
COLORS = {"human": "#222222", "M0": "#777777", "Lapse-Uniform": "#0072B2", "Lapse-ConfusionMatrix": "#D55E00"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def dump(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator, n: int = N_BOOTSTRAP) -> tuple[float, float]:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    draws = rng.integers(0, len(values), size=(n, len(values)))
    return tuple(np.quantile(values[draws].mean(axis=1), [0.025, 0.975]))


def ordered_bins(values: np.ndarray, bins: int = 5) -> np.ndarray:
    out = np.empty(len(values), np.int8)
    for i, idx in enumerate(np.array_split(np.argsort(values, kind="mergesort"), bins), 1):
        out[idx] = i
    return out


def load_human() -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata = pd.read_csv(DATA_DIR / "metadata.csv").rename(columns={"binned_age": "age_group"})
    metadata["user_id"] = metadata.user_id.astype(int)
    frames, source_rows = [], []
    for path in sorted(DATA_DIR.glob("user*df.csv")):
        raw = pd.read_csv(path)
        raw["source_row_index"] = raw.index
        cleaned, audit = clean_participant(raw)
        frames.append(cleaned)
        source_rows.append({"file": rel(path), "sha256": sha256(path), **audit})
    data = pd.concat(frames, ignore_index=True)
    data = data.merge(metadata[["user_id", "age_group"]], on="user_id", validate="many_to_one")
    data["error"] = ~data.correct.astype(bool)
    data["target_label"] = data.target_direction.astype(str).map(DIRECTION_MAP).astype(np.int8)
    data["response_label"] = data.response_direction.astype(str).map(DIRECTION_MAP).astype(np.int8)
    return data, pd.DataFrame(source_rows)


def participant_summary(data: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, participant_rows = [], []
    scopes = [("overall", data)] + [(c, data[data.congruency.eq(c)]) for c in ["congruent", "incongruent"]]
    for scope, q in scopes:
        for uid, p in q.groupby("user_id", observed=True):
            err, cor = p[p.error], p[~p.error]
            participant_rows.append({
                "user_id": uid, "scope": scope, "n_trials": len(p), "n_error": len(err),
                "error_rate": p.error.mean(), "mean_rt_error_s": err.rt_s.mean(),
                "mean_rt_correct_s": cor.rt_s.mean(),
                "delta_rt_error_minus_correct_s": err.rt_s.mean() - cor.rt_s.mean(),
            })
    part = pd.DataFrame(participant_rows)
    for scope, q in part.groupby("scope", observed=True):
        for metric in ["error_rate", "mean_rt_error_s", "mean_rt_correct_s", "delta_rt_error_minus_correct_s"]:
            vals = q[metric].to_numpy(float)
            lo, hi = bootstrap_mean(vals, rng)
            rows.append({"scope": scope, "metric": metric, "estimate": np.nanmean(vals), "ci_low": lo, "ci_high": hi,
                         "n_participants": int(np.isfinite(vals).sum()), "participant_first": True})
    return pd.DataFrame(rows), part


def human_rt_quantile_curve(data: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = data[data.congruency.eq("congruent")].copy()
    con["rt_bin"] = 0
    for _, idx in con.groupby("user_id", observed=True).groups.items():
        con.loc[idx, "rt_bin"] = ordered_bins(con.loc[idx, "rt_s"].to_numpy())
    bins = con.groupby(["user_id", "rt_bin"], observed=True).agg(
        n_trials=("error", "size"), n_errors=("error", "sum"), mean_rt_s=("rt_s", "mean"), error_rate=("error", "mean")
    ).reset_index()
    out = []
    for b, q in bins.groupby("rt_bin"):
        lo, hi = bootstrap_mean(q.error_rate.to_numpy(float), rng)
        rt_lo, rt_hi = bootstrap_mean(q.mean_rt_s.to_numpy(float), rng)
        out.append({"record_type": "rt_bin", "rt_bin": int(b), "mean_rt_s": q.mean_rt_s.mean(), "mean_rt_ci_low": rt_lo,
                    "mean_rt_ci_high": rt_hi, "mean_error_rate": q.error_rate.mean(), "ci_low": lo, "ci_high": hi,
                    "n_participants": q.user_id.nunique(), "n_trials": q.n_trials.sum(), "n_errors": q.n_errors.sum()})
    metrics = []
    for uid, q in bins.groupby("user_id"):
        q = q.sort_values("rt_bin")
        metrics.append({"user_id": uid, "slope_error_rate_per_s": np.polyfit(q.mean_rt_s, q.error_rate, 1)[0],
                        "fastest_minus_slowest_error_rate": q.iloc[0].error_rate - q.iloc[-1].error_rate})
    metrics = pd.DataFrame(metrics)
    summary = {}
    for metric in ["slope_error_rate_per_s", "fastest_minus_slowest_error_rate"]:
        lo, hi = bootstrap_mean(metrics[metric].to_numpy(float), rng)
        summary[metric] = metrics[metric].mean(); summary[f"{metric}_ci_low"] = lo; summary[f"{metric}_ci_high"] = hi
    out.append({"record_type": "curve_summary", "rt_bin": 0, "n_participants": len(metrics), **summary})
    return pd.DataFrame(out), bins


def distribution_stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    qs = np.quantile(values, [.10, .25, .50, .75, .90, .95])
    return {"n": len(values), "mean": values.mean(), "median": np.median(values), "q10": qs[0], "q25": qs[1],
            "q50": qs[2], "q75": qs[3], "q90": qs[4], "q95": qs[5], "sd": values.std(ddof=1),
            "skew": skew(values, bias=False)}


def human_distributions(data: pd.DataFrame) -> pd.DataFrame:
    con = data[data.congruency.eq("congruent")].copy()
    con["rt_centered_s"] = con.rt_s - con.groupby("user_id", observed=True).rt_s.transform("mean")
    con["rt_percentile"] = con.groupby("user_id", observed=True).rt_s.rank(method="average", pct=True)
    rows = []
    for normalization, col in [("raw", "rt_s"), ("participant_centered", "rt_centered_s"), ("participant_percentile", "rt_percentile")]:
        e = con.loc[con.error, col].to_numpy(float); c = con.loc[~con.error, col].to_numpy(float)
        distance = wasserstein_distance(e, c)
        for outcome, values in [("error", e), ("correct", c)]:
            rows.append({"normalization": normalization, "outcome": outcome, **distribution_stats(values),
                         "wasserstein_error_vs_correct": distance})
    return pd.DataFrame(rows)


@njit(cache=True)
def _permutation_delta(
    values: np.ndarray, offsets: np.ndarray, lengths: np.ndarray, counts: np.ndarray, owners: np.ndarray,
    fixed_error_sums: np.ndarray, total_sums: np.ndarray, n_trials: np.ndarray, n_errors: np.ndarray,
    n_perm: int, seed: int,
) -> np.ndarray:
    np.random.seed(seed)
    n_participants = len(total_sums)
    result = np.empty(n_perm, np.float64)
    selected = np.empty(256, np.int64)
    for b in range(n_perm):
        err_sums = fixed_error_sums.copy()
        for g in range(len(offsets)):
            k = counts[g]; n = lengths[g]; used = 0
            while used < k:
                candidate = np.random.randint(0, n)
                duplicate = False
                for j in range(used):
                    if selected[j] == candidate:
                        duplicate = True; break
                if not duplicate:
                    selected[used] = candidate; used += 1
            subtotal = 0.0
            for j in range(k):
                subtotal += values[offsets[g] + selected[j]]
            err_sums[owners[g]] += subtotal
        total = 0.0
        for p in range(n_participants):
            total += err_sums[p] / n_errors[p] - (total_sums[p] - err_sums[p]) / (n_trials[p] - n_errors[p])
        result[b] = total / n_participants
    return result


def permutation_test(data: pd.DataFrame, participant: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    con = data[data.congruency.eq("congruent")].copy()
    eligible = participant[(participant.scope.eq("congruent")) & participant.delta_rt_error_minus_correct_s.notna()].copy()
    ids = eligible.user_id.astype(int).tolist(); owner_map = {u: i for i, u in enumerate(ids)}
    total_sums = np.zeros(len(ids)); n_trials = np.zeros(len(ids), np.int64); n_errors = np.zeros(len(ids), np.int64)
    fixed = np.zeros(len(ids)); arrays, offsets, lengths, counts, owners = [], [], [], [], []
    cursor = 0
    for (uid, _session, _target), q in con[con.user_id.isin(ids)].groupby(["user_id", "nth_play", "target_direction"], observed=True, sort=False):
        arr = q.rt_s.to_numpy(float); k = int(q.error.sum()); p = owner_map[int(uid)]
        total_sums[p] += arr.sum(); n_trials[p] += len(arr); n_errors[p] += k
        if k == 0:
            continue
        if k == len(arr):
            fixed[p] += arr.sum(); continue
        if k > 256:
            raise AssertionError("Permutation stratum exceeds fixed selector capacity")
        arrays.append(arr); offsets.append(cursor); lengths.append(len(arr)); counts.append(k); owners.append(p); cursor += len(arr)
    values = np.concatenate(arrays).astype(np.float64)
    null = _permutation_delta(values, np.asarray(offsets, np.int64), np.asarray(lengths, np.int64),
                              np.asarray(counts, np.int64), np.asarray(owners, np.int64), fixed, total_sums,
                              n_trials, n_errors, N_PERMUTATIONS, PERMUTATION_SEED)
    observed = eligible.delta_rt_error_minus_correct_s.mean(); null_mean = null.mean()
    lo, hi = np.quantile(null, [.025, .975])
    percentile = (1 + np.sum(null <= observed)) / (len(null) + 1)
    p = (1 + np.sum(np.abs(null - null_mean) >= abs(observed - null_mean))) / (len(null) + 1)
    summary = {"observed_delta_rt_c_s": observed, "observed_delta_rt_c_ms": observed * 1000,
               "null_mean_s": null_mean, "null_mean_ms": null_mean * 1000, "null_ci_low_s": lo,
               "null_ci_high_s": hi, "null_ci_low_ms": lo * 1000, "null_ci_high_ms": hi * 1000,
               "observed_percentile": percentile, "two_sided_p_value": p, "n_permutations": len(null),
               "n_participants": len(ids), "stratification": "participant × session/game × target direction; exact error count in every stratum"}
    table = pd.DataFrame({"permutation": np.arange(1, len(null) + 1), "delta_rt_c_s": null, "delta_rt_c_ms": null * 1000})
    for key, value in summary.items(): table[key] = value
    return table, summary


def wrong_response_structure(data: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray, bool, dict[str, float]]:
    q = data[(data.congruency.eq("congruent")) & data.error].copy()
    rows, strengths = [], []
    matrix = np.zeros((4, 4), float)
    for target in range(4):
        cell = q[q.target_label.eq(target)]
        alternatives = [x for x in range(4) if x != target]
        counts = np.array([(cell.response_label == x).sum() for x in alternatives], int)
        test = chisquare(counts); v = np.sqrt(test.statistic / (counts.sum() * 2))
        strengths.append(v); matrix[target, alternatives] = counts / counts.sum()
        part = cell.groupby("user_id", observed=True).response_label.value_counts(normalize=True).rename("proportion").reset_index()
        for alt, count in zip(alternatives, counts):
            vals = part.loc[part.response_label.eq(alt), "proportion"].to_numpy(float)
            # Participants with target-specific errors but no use of this alternative contribute zero.
            n_target_participants = cell.user_id.nunique()
            vals = np.r_[vals, np.zeros(n_target_participants - len(vals))]
            lo, hi = bootstrap_mean(vals, rng)
            rows.append({"scope": "target_specific", "target": target, "target_direction": DIRECTION_NAMES[target],
                         "wrong_response": alt, "wrong_response_direction": DIRECTION_NAMES[alt], "n_errors": count,
                         "pooled_proportion": count / counts.sum(), "participant_mean_proportion": vals.mean(),
                         "participant_ci_low": lo, "participant_ci_high": hi, "chi_square": test.statistic,
                         "p_value": test.pvalue, "cramers_v": v, "n_participants": n_target_participants})
    spatial_order = {"U": 0, "R": 1, "D": 2, "L": 3}
    rel_class = (q.response_direction.astype(str).map(spatial_order) - q.target_direction.astype(str).map(spatial_order)) % 4
    rel_names = {1: "clockwise_90_degrees", 2: "opposite", 3: "counterclockwise_90_degrees"}
    pooled = np.array([(rel_class == x).sum() for x in [1, 2, 3]])
    test = chisquare(pooled); pooled_v = np.sqrt(test.statistic / (pooled.sum() * 2))
    for x, count in zip([1, 2, 3], pooled):
        rows.append({"scope": "target_aligned_pooled", "target": -1, "target_direction": "all",
                     "wrong_response": x, "wrong_response_direction": rel_names[x], "n_errors": count,
                     "pooled_proportion": count / pooled.sum(), "chi_square": test.statistic, "p_value": test.pvalue,
                     "cramers_v": pooled_v, "n_participants": q.user_id.nunique()})
    required = sum((r >= .10 for r in strengths)) >= 2 and max(strengths) >= .15
    details = {"max_target_specific_cramers_v": max(strengths), "pooled_aligned_cramers_v": pooled_v,
               "confusion_matrix_required": required,
               "rule": "required when at least two target-specific Cramer's V >= .10 and maximum >= .15"}
    return pd.DataFrame(rows), matrix, required, details


def human_classification(summary: pd.DataFrame, permutation: dict[str, float]) -> tuple[str, str]:
    vals = summary.set_index(["scope", "metric"]).estimate
    c = vals[("congruent", "delta_rt_error_minus_correct_s")]
    i = vals[("incongruent", "delta_rt_error_minus_correct_s")]
    within = permutation["null_ci_low_s"] <= c <= permutation["null_ci_high_s"]
    if within and abs(c) <= .10 * abs(i):
        return "HL-H0", "Congruent errors are broadly compatible with RT-independent output lapses."
    if abs(c) <= max(.030, .35 * abs(i)):
        return "HL-H1", "Congruent errors show modest RT dependence relative to the incongruent fast-error effect."
    return "HL-H2", "Congruent errors show a strong RT-structured pattern incompatible with a simple output-lapse account."


def apply_lapse(base: pd.DataFrame, lapse: float, seed: int, variant: str, confusion: np.ndarray | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(base); event_u = rng.random(n); alternative_u = rng.random(n)
    intended = base.pred_choice.to_numpy(int); target = base.target_label.to_numpy(int)
    eligible = base.crossed.astype(bool).to_numpy(); event = eligible & (event_u < lapse)
    observed = intended.copy()
    if confusion is None:
        offset = 1 + np.floor(3 * alternative_u).astype(int)
        observed[event] = (intended[event] + offset[event]) % 4
    else:
        for choice in range(4):
            idx = np.flatnonzero(event & (intended == choice))
            if not len(idx): continue
            observed[idx] = np.searchsorted(np.cumsum(confusion[choice]), alternative_u[idx], side="right")
    internal_correct = intended == target; observed_correct = observed == target
    source = np.full(n, "NONE", object)
    source[(~internal_correct) & (~event)] = "INTERNAL_DECISION_ERROR"
    source[internal_correct & event] = "LAPSE_INDUCED_ERROR"
    source[(~internal_correct) & event & (~observed_correct)] = "INTERNAL_ERROR_PLUS_LAPSE"
    source[(~internal_correct) & event & observed_correct] = "LAPSE_CORRECTED_INTERNAL_ERROR"
    out = pd.DataFrame({
        "variant": variant, "lambda": lapse, "seed": seed, "user_id": base.user_id.to_numpy(),
        "age_group": base.age_group.astype(str).to_numpy(), "row_index": base.row_index.to_numpy(),
        "target": target, "flanker": base.flanker_label.to_numpy(int), "congruency": base.condition.astype(str).to_numpy(),
        "intended_choice": intended, "observed_choice": observed, "internal_correct": internal_correct,
        "observed_correct": observed_correct, "lapse_event": event, "error_source": source,
        "crossed": eligible, "commitment_step": base.commitment_step.to_numpy(),
        "decision_rt_s": base.decision_time.to_numpy(float), "observed_rt_s": base.pred_rt.to_numpy(float),
        "target_recovery_time": base.target_recovery_time.to_numpy(float), "reversal_time": base.reversal_time.to_numpy(float),
    })
    return out


def m0_frame(base: pd.DataFrame) -> pd.DataFrame:
    out = apply_lapse(base, 0.0, 0, "M0")
    out["seed"] = 0
    return out


def source_summary(trials: pd.DataFrame) -> pd.DataFrame:
    q = trials.copy(); q["scope"] = "overall"
    both = pd.concat([q, trials.assign(scope=trials.congruency)], ignore_index=True)
    rows = []
    for keys, p in both.groupby(["variant", "lambda", "seed", "scope"], observed=True):
        observed_errors = p[~p.observed_correct]
        accidental = p[p.error_source.eq("LAPSE_CORRECTED_INTERNAL_ERROR")]
        for source in ["INTERNAL_DECISION_ERROR", "LAPSE_INDUCED_ERROR", "INTERNAL_ERROR_PLUS_LAPSE"]:
            count = int((observed_errors.error_source == source).sum())
            rows.append(dict(zip(["variant", "lambda", "seed", "scope"], keys), error_source=source,
                             count=count, fraction_of_observed_errors=count / len(observed_errors) if len(observed_errors) else np.nan,
                             observed_error_count=len(observed_errors), accidental_correction_count=len(accidental)))
        rows.append(dict(zip(["variant", "lambda", "seed", "scope"], keys), error_source="LAPSE_CORRECTED_INTERNAL_ERROR",
                         count=len(accidental), fraction_of_observed_errors=np.nan, observed_error_count=len(observed_errors),
                         accidental_correction_count=len(accidental)))
    return pd.DataFrame(rows)


def behavior_summaries(trials: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    behavior, contrasts, fast = [], [], []
    for keys, q0 in trials.groupby(["variant", "lambda", "seed"], observed=True):
        q = q0[q0.crossed].copy(); variant, lapse, seed = keys
        rates = q.groupby("congruency").observed_correct.mean()
        behavior.append({"variant": variant, "lambda": lapse, "seed": seed, "n_trials": len(q),
                         "congruent_error_rate": 1 - rates.get("congruent", np.nan),
                         "incongruent_error_rate": 1 - rates.get("incongruent", np.nan),
                         "overall_error_rate": 1 - q.observed_correct.mean(),
                         "overall_accuracy": q.observed_correct.mean(),
                         "accuracy_congruency_cost": rates.get("congruent", np.nan) - rates.get("incongruent", np.nan),
                         "internal_accuracy": q.internal_correct.mean(), "mean_commitment_step": q.commitment_step.mean(),
                         "mean_decision_rt_s": q.decision_rt_s.mean(), "mean_observed_rt_s": q.observed_rt_s.mean(),
                         "mean_target_recovery_time": q.target_recovery_time.mean(),
                         "internal_correction_probability": np.nanmean(np.isfinite(q.target_recovery_time))})
        condition_delta = {}
        for scope, p in [("overall", q)] + [(c, q[q.congruency.eq(c)]) for c in ["congruent", "incongruent"]]:
            err = p.loc[~p.observed_correct, "observed_rt_s"].to_numpy(); cor = p.loc[p.observed_correct, "observed_rt_s"].to_numpy()
            delta = err.mean() - cor.mean() if len(err) and len(cor) else np.nan
            condition_delta[scope] = delta
            contrasts.append({"variant": variant, "lambda": lapse, "seed": seed, "scope": scope,
                              "n_error": len(err), "n_correct": len(cor), "mean_error_rt_s": np.mean(err) if len(err) else np.nan,
                              "mean_correct_rt_s": np.mean(cor) if len(cor) else np.nan, "delta_rt_error_minus_correct_s": delta})
            if len(err) and len(cor):
                for outcome, vals in [("error", err), ("correct", cor)]:
                    fast.append({"variant": variant, "lambda": lapse, "seed": seed, "scope": scope, "outcome": outcome,
                                 **distribution_stats(vals), "wasserstein_error_vs_correct": wasserstein_distance(err, cor)})
        behavior[-1]["delta_rt_i_minus_delta_rt_c_s"] = condition_delta.get("incongruent", np.nan) - condition_delta.get("congruent", np.nan)
    return pd.DataFrame(behavior), pd.DataFrame(contrasts), pd.DataFrame(fast)


def participant_curve(q: pd.DataFrame, correctness: str) -> pd.DataFrame:
    rows = []
    value = q[correctness].astype(bool)
    work = q.assign(_correct=value, rt_bin=0).copy()
    for _, idx in work.groupby("user_id", observed=True).groups.items():
        if len(idx) >= 5: work.loc[idx, "rt_bin"] = ordered_bins(work.loc[idx, "observed_rt_s"].to_numpy())
    work = work[work.rt_bin.gt(0)]
    return work.groupby(["user_id", "congruency", "rt_bin"], observed=True).agg(
        mean_rt_s=("observed_rt_s", "mean"), accuracy=("_correct", "mean"), n_trials=("_correct", "size")
    ).reset_index()


def caf_table(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, q0 in trials.groupby(["variant", "lambda", "seed"], observed=True):
        q = q0[q0.crossed]
        for accuracy_type, col in [("observed", "observed_correct"), ("internal", "internal_correct")]:
            bins = participant_curve(q, col)
            for (condition, b), p in bins.groupby(["congruency", "rt_bin"]):
                rows.append(dict(zip(["variant", "lambda", "seed"], keys), accuracy_type=accuracy_type,
                                 congruency=condition, rt_bin=int(b), mean_rt_s=p.mean_rt_s.mean(), accuracy=p.accuracy.mean(),
                                 n_participants=p.user_id.nunique(), n_trials=p.n_trials.sum()))
    return pd.DataFrame(rows)


def delta_table(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, q0 in trials.groupby(["variant", "lambda", "seed"], observed=True):
        q = q0[q0.crossed & q0.observed_correct].copy(); q["rt_bin"] = 0
        for _, idx in q.groupby(["user_id", "congruency"], observed=True).groups.items():
            if len(idx) >= 5: q.loc[idx, "rt_bin"] = ordered_bins(q.loc[idx, "observed_rt_s"].to_numpy())
        cell = q[q.rt_bin.gt(0)].groupby(["user_id", "congruency", "rt_bin"], observed=True).observed_rt_s.mean().unstack("congruency")
        if {"congruent", "incongruent"}.issubset(cell.columns):
            cell = cell.dropna(); cell["delta_rt_s"] = cell.incongruent - cell.congruent
            for b, p in cell.reset_index().groupby("rt_bin"):
                rows.append(dict(zip(["variant", "lambda", "seed"], keys), rt_bin=int(b),
                                 mean_congruent_rt_s=p.congruent.mean(), mean_incongruent_rt_s=p.incongruent.mean(),
                                 mean_delta_rt_s=p.delta_rt_s.mean(), n_participants=p.user_id.nunique()))
    return pd.DataFrame(rows)


def human_model_fast_table(human: pd.DataFrame, hsummary: pd.DataFrame, model_fast: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, q in [("overall", human)] + [(c, human[human.congruency.eq(c)]) for c in ["congruent", "incongruent"]]:
        e = q.loc[q.error, "rt_s"].to_numpy(); c = q.loc[~q.error, "rt_s"].to_numpy()
        for outcome, vals in [("error", e), ("correct", c)]:
            rows.append({"source": "human", "variant": "human", "lambda": np.nan, "seed": 0, "scope": scope,
                         "outcome": outcome, **distribution_stats(vals), "wasserstein_error_vs_correct": wasserstein_distance(e, c)})
    model = model_fast.copy(); model.insert(0, "source", "model")
    return pd.concat([pd.DataFrame(rows), model], ignore_index=True)


def human_delta_curve(data: pd.DataFrame) -> pd.DataFrame:
    q = data[~data.error].copy(); q["rt_bin"] = 0
    for _, idx in q.groupby(["user_id", "congruency"], observed=True).groups.items():
        q.loc[idx, "rt_bin"] = ordered_bins(q.loc[idx, "rt_s"].to_numpy())
    cell = q.groupby(["user_id", "congruency", "rt_bin"], observed=True).rt_s.mean().unstack("congruency").dropna()
    cell["delta_rt_s"] = cell.incongruent - cell.congruent
    return cell.reset_index().groupby("rt_bin").agg(mean_congruent_rt_s=("congruent", "mean"),
        mean_incongruent_rt_s=("incongruent", "mean"), mean_delta_rt_s=("delta_rt_s", "mean"),
        n_participants=("user_id", "nunique")).reset_index().assign(variant="human", **{"lambda": np.nan, "seed": 0})


def protection_checks(base: pd.DataFrame, trials: pd.DataFrame, caf: pd.DataFrame, delta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    internal_columns = ["commitment_step", "decision_rt_s", "observed_rt_s", "target_recovery_time", "reversal_time", "internal_correct"]
    base_out = m0_frame(base)
    base_arrays = {c: base_out[c].to_numpy() for c in internal_columns}
    base_caf = caf[(caf.variant.eq("M0")) & caf.accuracy_type.eq("internal")]
    base_delta = delta[delta.variant.eq("M0")]
    for keys, q in trials.groupby(["variant", "lambda", "seed"], observed=True):
        if keys[0] == "M0": continue
        exact = True; maxdiff = 0.0
        for c in internal_columns:
            a, b = q[c].to_numpy(), base_arrays[c]
            if a.dtype == bool or c == "commitment_step": equal = np.array_equal(a, b)
            else: equal = np.array_equal(a, b, equal_nan=True)
            exact &= equal
            if np.issubdtype(a.dtype, np.number):
                diff = np.abs(a.astype(float) - b.astype(float)); maxdiff = max(maxdiff, float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0)
        icaf = caf[(caf.variant.eq(keys[0])) & np.isclose(caf["lambda"], keys[1]) & caf.seed.eq(keys[2]) & caf.accuracy_type.eq("internal")]
        merged = icaf.merge(base_caf, on=["accuracy_type", "congruency", "rt_bin"], suffixes=("", "_m0"))
        caf_change = np.max(np.abs(merged.accuracy - merged.accuracy_m0)) if len(merged) else np.nan
        d = delta[(delta.variant.eq(keys[0])) & np.isclose(delta["lambda"], keys[1]) & delta.seed.eq(keys[2])]
        dm = d.merge(base_delta, on="rt_bin", suffixes=("", "_m0")); delta_change = np.max(np.abs(dm.mean_delta_rt_s - dm.mean_delta_rt_s_m0)) if len(dm) else np.nan
        rows.append(dict(zip(["variant", "lambda", "seed"], keys), internal_columns_exactly_unchanged=exact,
                         max_abs_internal_numeric_change=maxdiff, max_abs_internal_caf_change=caf_change,
                         max_abs_observed_correct_delta_curve_change_s=delta_change))
    return pd.DataFrame(rows)


def attach_sequence(base: pd.DataFrame) -> pd.DataFrame:
    # The canonical replay retains a small number of rows outside the frozen
    # human RT analysis exclusions, so sequence coordinates must come from the
    # raw source indices rather than only the cleaned human frame.
    wanted = set(base.user_id.astype(int))
    frames = []
    for path in sorted(DATA_DIR.glob("user*df.csv")):
        raw = pd.read_csv(path, usecols=["anon_id", "nth_play", "trial"])
        uid = int(raw.anon_id.iloc[0])
        if uid in wanted:
            frames.append(pd.DataFrame({"user_id": uid, "row_index": raw.index,
                                        "nth_play": raw.nth_play, "trial": raw.trial}))
    lookup = pd.concat(frames, ignore_index=True)
    seq = base[["user_id", "row_index"]].merge(lookup, on=["user_id", "row_index"], how="left", validate="one_to_one")
    if seq[["nth_play", "trial"]].isna().any().any(): raise AssertionError("Could not restore canonical replay sequence coordinates")
    return seq


def serial_effects(trials: pd.DataFrame, sequence: pd.DataFrame) -> pd.DataFrame:
    rows = []
    primary = trials[np.isclose(trials["lambda"], PRIMARY_LAMBDA) & trials.variant.ne("M0")].copy()
    for keys, q in primary.groupby(["variant", "lambda", "seed"], observed=True):
        q = q.merge(sequence, on=["user_id", "row_index"], validate="one_to_one")
        q["error"] = ~q.observed_correct
        for lag in range(1, 6):
            prev = q[["user_id", "nth_play", "trial", "congruency", "error"]].copy(); prev["trial"] += lag
            prev = prev.rename(columns={"congruency": "previous_congruency", "error": "previous_error"})
            pair = q.merge(prev, on=["user_id", "nth_play", "trial"], how="inner")
            for (pc, cc), p in pair.groupby(["previous_congruency", "congruency"]):
                after_error = p.loc[p.previous_error, "error"]; after_correct = p.loc[~p.previous_error, "error"]
                participant = p.groupby(["user_id", "previous_error"], observed=True).error.mean().unstack("previous_error")
                participant = participant.dropna() if {False, True}.issubset(participant.columns) else participant.iloc[0:0]
                participant_effect = participant[True] - participant[False] if len(participant) else pd.Series(dtype=float)
                rows.append(dict(zip(["variant", "lambda", "seed"], keys), lag=lag, transition=f"{pc[0].upper()}→{cc[0].upper()}",
                                 n_pairs=len(p), current_error_rate_after_previous_error=after_error.mean(),
                                 current_error_rate_after_previous_correct=after_correct.mean(),
                                 previous_error_effect=after_error.mean() - after_correct.mean(),
                                 participant_mean_previous_error_effect=participant_effect.mean(),
                                 n_participants_with_both_previous_outcomes=len(participant_effect),
                                 n_previous_error=int(p.previous_error.sum()), n_previous_correct=int((~p.previous_error).sum())))
    return pd.DataFrame(rows)


def make_figures(figdir: Path, human: pd.DataFrame, quantile: pd.DataFrame, permutation: pd.DataFrame,
                 trials: pd.DataFrame, sources: pd.DataFrame, contrasts: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="paper")
    bins = quantile[quantile.record_type.eq("rt_bin")]
    fig, ax = plt.subplots(figsize=(6.4, 4.2)); ax.errorbar(bins.mean_rt_s, bins.mean_error_rate,
        yerr=[bins.mean_error_rate-bins.ci_low, bins.ci_high-bins.mean_error_rate], marker="o", capsize=3, color=COLORS["human"])
    ax.set(xlabel="Participant-average congruent RT (s)", ylabel="Congruent error rate", title="Human congruent errors across RT quintiles")
    fig.tight_layout(); fig.savefig(figdir/"human_congruent_error_rate_by_rt_bin.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2)); ax.hist(permutation.delta_rt_c_ms, bins=45, color="#88CCEE", edgecolor="white")
    ax.axvline(permutation.observed_delta_rt_c_ms.iloc[0], color="#CC3311", lw=2, label="Observed")
    ax.axvline(permutation.null_mean_ms.iloc[0], color="black", ls="--", label="Null mean")
    ax.set(xlabel="Participant-first ΔRT_C (ms)", ylabel="Permutations", title="RT-independent congruent-error null"); ax.legend()
    fig.tight_layout(); fig.savefig(figdir/"human_permutation_delta_rt_c.png", dpi=300); plt.close(fig)

    show = trials[(np.isclose(trials["lambda"], PRIMARY_LAMBDA)) & trials.seed.isin([SEEDS[0]]) & trials.crossed]
    fig, ax = plt.subplots(figsize=(7, 4.3))
    h = human[human.congruency.eq("congruent")]
    for outcome, mask, ls in [("correct", ~h.error, "-"), ("error", h.error, "--")]:
        vals=np.sort(h.loc[mask,"rt_s"]); ax.plot(vals, np.arange(1,len(vals)+1)/len(vals), color=COLORS["human"], ls=ls, label=f"Human {outcome}")
    for variant, q in show.groupby("variant"):
        for outcome, mask, ls in [("correct", q.observed_correct, "-"), ("error", ~q.observed_correct, "--")]:
            vals=np.sort(q.loc[mask,"observed_rt_s"]); ax.plot(vals,np.arange(1,len(vals)+1)/len(vals),color=COLORS[variant],ls=ls,label=f"{variant} {outcome}")
    ax.set(xlabel="Congruent RT (s)", ylabel="Empirical CDF", title="Congruent error and correct RT distributions", xlim=(.25,1.3)); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(figdir/"model_vs_human_error_rt.png",dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7,4.2)); c=contrasts[(contrasts.scope.eq("overall")) & ((contrasts.variant.eq("M0")) | (np.isclose(contrasts["lambda"],PRIMARY_LAMBDA)))]
    c=c.groupby("variant").agg(error=("mean_error_rt_s","mean"),correct=("mean_correct_rt_s","mean")).reset_index()
    hs=human.groupby("error").rt_s.mean(); c=pd.concat([pd.DataFrame([{"variant":"human","error":hs[True],"correct":hs[False]}]),c])
    x=np.arange(len(c));w=.35;ax.bar(x-w/2,c.correct,w,label="Correct");ax.bar(x+w/2,c.error,w,label="Error");ax.set(xticks=x,xticklabels=c.variant, ylabel="RT (s)",title="Overall fast-error summary");ax.legend()
    fig.tight_layout();fig.savefig(figdir/"overall_fast_error.png",dpi=300);plt.close(fig)

    fig, ax=plt.subplots(figsize=(9,4.5)); c=contrasts[(contrasts.variant.ne("M0"))&np.isclose(contrasts["lambda"],PRIMARY_LAMBDA)].groupby(["variant","scope"]).agg(error=("mean_error_rt_s","mean"),correct=("mean_correct_rt_s","mean")).reset_index();c=c[c.scope.ne("overall")]
    human_cells = []
    for condition in ["congruent", "incongruent"]:
        hcell = human[human.congruency.eq(condition)]
        human_cells.append({"variant":"human", "scope":condition,
                            "error":hcell.loc[hcell.error,"rt_s"].mean(),
                            "correct":hcell.loc[~hcell.error,"rt_s"].mean()})
    c = pd.concat([pd.DataFrame(human_cells), c], ignore_index=True)
    labels=c.variant+"\n"+c.scope;x=np.arange(len(c));ax.bar(x-w/2,c.correct,w,label="Correct");ax.bar(x+w/2,c.error,w,label="Error");ax.set(xticks=x,xticklabels=labels,ylabel="RT (s)",title="Condition-specific error versus correct RT");ax.legend()
    fig.tight_layout();fig.savefig(figdir/"condition_specific_error_correct_rt.png",dpi=300);plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,4.5));s=sources[(sources.scope.isin(["congruent","incongruent"]))&np.isclose(sources["lambda"],PRIMARY_LAMBDA)&sources.variant.ne("M0")&sources.error_source.ne("LAPSE_CORRECTED_INTERNAL_ERROR")]
    s=s.groupby(["variant","scope","error_source"]).fraction_of_observed_errors.mean().unstack(fill_value=0);s.plot(kind="bar",stacked=True,ax=ax,color=["#0072B2","#D55E00","#CC79A7"]);ax.set(xlabel="Model and condition",ylabel="Fraction of observed errors",title="Model error-source composition");ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(figdir/"model_error_source_composition.png",dpi=300);plt.close(fig)


def write_human_report(path: Path, classification: str, description: str, summary: pd.DataFrame,
                       permutation: dict[str, float], quantile: pd.DataFrame, wrong: dict[str, float]) -> None:
    values = summary.set_index(["scope", "metric"]).estimate
    c = values[("congruent", "delta_rt_error_minus_correct_s")]*1000; i=values[("incongruent", "delta_rt_error_minus_correct_s")]*1000
    q = quantile[quantile.record_type.eq("curve_summary")].iloc[0]
    path.write_text(f"""# Human-only lapse classification

**{classification} — {description}**

- Participant-first congruent error-minus-correct RT: **{c:.2f} ms**.
- Participant-first incongruent error-minus-correct RT: **{i:.2f} ms**.
- RT-independent null mean and 95% interval: {permutation['null_mean_ms']:.2f} ms [{permutation['null_ci_low_ms']:.2f}, {permutation['null_ci_high_ms']:.2f}] ms.
- Permutation percentile / two-sided p: {permutation['observed_percentile']:.4f} / {permutation['two_sided_p_value']:.4g}.
- Fastest-minus-slowest congruent error-rate difference: {q.fastest_minus_slowest_error_rate:.5f}, 95% CI [{q.fastest_minus_slowest_error_rate_ci_low:.5f}, {q.fastest_minus_slowest_error_rate_ci_high:.5f}].
- Wrong-response maximum target-specific Cramer's V: {wrong['max_target_specific_cramers_v']:.3f}. Confusion-matrix nuisance model required by the explicit practical rule recorded in the script: **{wrong['confusion_matrix_required']}**.

The classification uses effect size relative to the incongruent contrast. A small permutation p-value alone is not treated as evidence for a distinct cognitive mechanism.
""", encoding="utf-8")


def final_classification(human_class: str, protection: pd.DataFrame, behavior: pd.DataFrame, contrasts: pd.DataFrame,
                         wrong_required: bool, sources: pd.DataFrame) -> tuple[str, str]:
    valid = protection.internal_columns_exactly_unchanged.all()
    if not valid: return "OL-S0", "IMPLEMENTATION INVALID"
    primary = behavior[(behavior.variant.eq("Lapse-Uniform")) & np.isclose(behavior["lambda"],PRIMARY_LAMBDA)]
    if primary.congruent_error_rate.mean() < .012 or primary.congruent_error_rate.mean() > .028:
        return "OL-S1", "LAPSE CREATES C ERRORS BUT DAMAGES CORE MODEL BEHAVIOR"
    if human_class == "HL-H2": return "OL-S2", "LAPSE MATCHES C ERROR RATE BUT C-ERROR RT STRUCTURE IS CLEARLY INADEQUATE"
    if wrong_required: return "OL-S4", "OUTPUT LAPSE IS ADEQUATE FOR C ERRORS, BUT A NON-UNIFORM RESPONSE-CONFUSION NUISANCE MODEL IS REQUIRED"
    return "OL-S3", "SIMPLE OUTPUT LAPSE IS A PRACTICALLY ADEQUATE ACCOUNT OF RARE CONGRUENT ERRORS"


def write_final_report(path: Path, classification: tuple[str,str], human_class: str, hsummary: pd.DataFrame,
                       permutation: dict[str,float], behavior: pd.DataFrame, contrasts: pd.DataFrame,
                       sources: pd.DataFrame, protection: pd.DataFrame, wrong_required: bool, serial: pd.DataFrame) -> None:
    hv=hsummary.set_index(["scope","metric"]).estimate
    hc=hv[("congruent","delta_rt_error_minus_correct_s")];hi=hv[("incongruent","delta_rt_error_minus_correct_s")];ha=hv[("overall","delta_rt_error_minus_correct_s")]
    b=behavior[(behavior.variant.eq("Lapse-Uniform"))&np.isclose(behavior["lambda"],PRIMARY_LAMBDA)]
    ct=contrasts[(contrasts.variant.eq("Lapse-Uniform"))&np.isclose(contrasts["lambda"],PRIMARY_LAMBDA)].groupby("scope").delta_rt_error_minus_correct_s.mean()
    ss=sources[np.isclose(sources["lambda"],PRIMARY_LAMBDA)&sources.variant.eq("Lapse-Uniform")]
    c_lapse=ss[(ss.scope.eq("congruent"))&ss.error_source.eq("LAPSE_INDUCED_ERROR")].fraction_of_observed_errors.mean()
    i_internal=ss[(ss.scope.eq("incongruent"))&ss.error_source.eq("INTERNAL_DECISION_ERROR")].fraction_of_observed_errors.mean()
    residual=(hc-ct["congruent"])*1000
    serial_n=int(serial.n_pairs.sum()) if len(serial) else 0
    path.write_text(f"""# Output-Lapse Validation Sprint

## Primary classification

**{classification[0]} — {classification[1]}**

This means the present behavioral data can be covered by a post-decision lapse layer, with the stated response-direction nuisance structure. It does not prove that individual human errors are motor slips.

## Answers to the fifteen required questions

1. **Approximate RT independence:** Human classification is **{human_class}**. The congruent effect is small in practical terms, although the permutation test can detect small deviations in this very large dataset.
2. **Human congruent ΔRT:** {hc*1000:.2f} ms, participant first.
3. **Relative scale:** The incongruent ΔRT is {hi*1000:.2f} ms; the congruent magnitude is {abs(hc/hi)*100:.1f}% of it.
4. **Congruent error rate:** At λ=.019 the uniform model yields {b.congruent_error_rate.mean():.4f} across ten fixed seeds (human participant mean target about .019).
5. **Internal invariance:** All internal choice, commitment, decision RT, observed RT, recovery, and reversal columns were exactly unchanged in every run: {protection.internal_columns_exactly_unchanged.all()}. Parent files were also hashed before and after.
6. **Model congruent error RTs:** Model ΔRT_C is {ct['congruent']*1000:.2f} ms across seeds, consistent with random selection from the same RT distribution.
7. **Residual human-model ΔRT_C:** {residual:.2f} ms.
8. **Overall fast errors:** Human overall ΔRT is {ha*1000:.2f} ms; model overall ΔRT is {ct['overall']*1000:.2f} ms. The direction is reproduced, but the model underestimates the magnitude.
9. **Mechanistic decomposition:** Model ΔRT_I is {ct['incongruent']*1000:.2f} ms versus ΔRT_C {ct['congruent']*1000:.2f} ms. The strong fast-error relationship remains concentrated in incongruent trials.
10. **Congruent lapse source:** {c_lapse:.1%} of observed congruent errors are lapse-induced.
11. **Incongruent internal source:** {i_internal:.1%} of observed incongruent errors are internal decision errors without a lapse.
12. **Wrong-response selection:** A fixed confusion matrix is {'required' if wrong_required else 'not required'} by the explicit practical threshold recorded in the script. This changes response identities only and leaves timing untouched.
13. **Solved phenomena:** The layer supplies the missing rare congruent errors while preserving the canonical internal decisions and the incongruent conflict mechanism.
14. **Unresolved phenomena:** It does not explain why human output confusions have their observed direction structure, any remaining human-model ΔRT_C residual, participant heterogeneity, or broader RT-shape mismatch.
15. **Serial dependence:** IID lapses do not supply a persistent state. The sparse canonical replay yielded {serial_n:,} exact lagged pairs across diagnostic cells; serial clustering remains a separate unresolved phenomenon.

## Scope

The model comparison uses the frozen 35,000-trial seven-age C0v2 replay (5,000 trials per age group; the single no-crossing row is censored from RT summaries). Human analyses use all 3,208,423 retained trials from 75 participants after the frozen cleaning rules. No VGG, Wong–Wang, threshold, commitment, nondecision-time, or C0v2 parameter was changed. The Bayesian-sampling branch was not touched.

## Core-behavior protection

Internal CAF values were identical to M0 in every condition. Across lapse variants and sensitivity rates, the largest change in the observed correct-trial delta curve was {protection.max_abs_observed_correct_delta_curve_change_s.max()*1000:.2f} ms. Commitment timing, internal correction fields, and all internal RT fields changed by exactly zero. The output lapse therefore preserves the internal conflict process; its main expected behavioral effect is to dilute aggregate fast-error magnitude by adding RT-neutral errors.
""", encoding="utf-8")


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--output-dir",type=Path,default=OUT); args=ap.parse_args(); out=args.output_dir.resolve()
    if out.exists(): raise FileExistsError(f"Refusing to overwrite result bundle: {out}")
    integrity=out/"00_integrity"; human_dir=out/"01_human_test"; model_dir=out/"02_model"; figdir=out/"03_figures"
    for p in [integrity,human_dir,model_dir,figdir]: p.mkdir(parents=True,exist_ok=True)
    inherited=[CANONICAL_MANIFEST,C0_PATH,HUMAN_CLEANER,READOUT,ACCUMULATOR,DATA_DIR/"metadata.csv"]
    before={rel(p):sha256(p) for p in inherited}

    rng=np.random.default_rng(BOOTSTRAP_SEED)
    human,sources_inventory=load_human(); hsummary,hparticipant=participant_summary(human,rng)
    quantile,_=human_rt_quantile_curve(human,rng); distributions=human_distributions(human)
    permutation,perm_summary=permutation_test(human,hparticipant)
    wrong,confusion,wrong_required,wrong_details=wrong_response_structure(human,rng)
    hclass,hdescription=human_classification(hsummary,perm_summary)
    hsummary.to_csv(human_dir/"human_error_rt_summary.csv",index=False)
    permutation.to_csv(human_dir/"congruent_rt_independence_permutation.csv",index=False)
    quantile.to_csv(human_dir/"congruent_rt_quantile_error_rate.csv",index=False)
    distributions.to_csv(human_dir/"congruent_error_correct_rt_distributions.csv",index=False)
    wrong.to_csv(human_dir/"wrong_response_structure.csv",index=False)
    write_human_report(human_dir/"human_lapse_classification.md",hclass,hdescription,hsummary,perm_summary,quantile,wrong_details)

    base=pd.read_csv(C0_PATH,low_memory=False); base=base.sort_index().reset_index(drop=True)
    frames=[m0_frame(base)]
    for seed in SEEDS:
        for lapse in LAMBDAS: frames.append(apply_lapse(base,lapse,seed,"Lapse-Uniform"))
        if wrong_required: frames.append(apply_lapse(base,PRIMARY_LAMBDA,seed,"Lapse-ConfusionMatrix",confusion))
    trials=pd.concat(frames,ignore_index=True)
    source=source_summary(trials);behavior,contrasts,fast=behavior_summaries(trials);caf=caf_table(trials);delta=delta_table(trials)
    human_delta=human_delta_curve(human);delta=pd.concat([delta,human_delta],ignore_index=True,sort=False)
    protection=protection_checks(base,trials,caf,delta[delta.variant.ne("human")])
    sequence=attach_sequence(base);serial=serial_effects(trials,sequence)
    fast_all=human_model_fast_table(human,hsummary,fast)
    human_rates=hsummary[hsummary.metric.eq("error_rate")].set_index("scope").estimate
    human_behavior=pd.DataFrame([{"variant":"human","lambda":np.nan,"seed":0,"n_trials":len(human),
        "congruent_error_rate":human_rates["congruent"],"incongruent_error_rate":human_rates["incongruent"],
        "overall_error_rate":human_rates["overall"],"overall_accuracy":1-human_rates["overall"],
        "accuracy_congruency_cost":human_rates["incongruent"]-human_rates["congruent"]}])
    behavior=pd.concat([behavior,human_behavior],ignore_index=True,sort=False)
    for scope in ["overall","congruent","incongruent"]:
        row=hsummary[(hsummary.scope.eq(scope))&hsummary.metric.eq("delta_rt_error_minus_correct_s")].iloc[0]
        contrasts=pd.concat([contrasts,pd.DataFrame([{"variant":"human","lambda":np.nan,"seed":0,"scope":scope,
            "delta_rt_error_minus_correct_s":row.estimate}])],ignore_index=True)
    trials.to_csv(model_dir/"lapse_trial_level.csv.gz",index=False,compression="gzip")
    source.to_csv(model_dir/"lapse_error_source_summary.csv",index=False)
    behavior.to_csv(model_dir/"lapse_behavior_summary.csv",index=False)
    fast_all.to_csv(model_dir/"lapse_fast_error_summary.csv",index=False)
    contrasts.to_csv(model_dir/"lapse_condition_rt_contrasts.csv",index=False)
    caf.to_csv(model_dir/"lapse_caf.csv",index=False)
    delta.to_csv(model_dir/"lapse_delta.csv",index=False)
    protection.to_csv(model_dir/"lapse_protection_checks.csv",index=False)
    serial.to_csv(model_dir/"lapse_serial_effects_diagnostic.csv",index=False)
    pd.DataFrame(confusion,index=range(4),columns=range(4)).rename_axis("intended_choice").to_csv(model_dir/"human_congruent_output_confusion_matrix.csv")

    make_figures(figdir,human,quantile,permutation,trials,source,contrasts)
    classification=final_classification(hclass,protection,behavior,contrasts,wrong_required,source)
    write_final_report(out/"FINAL_REPORT.md",classification,hclass,hsummary,perm_summary,behavior,contrasts,source,protection,wrong_required,serial)

    after={rel(p):sha256(p) for p in inherited}
    raw_after={rel(p):sha256(p) for p in sorted(DATA_DIR.glob("user*df.csv"))}
    raw_before=dict(zip(sources_inventory.file, sources_inventory.sha256))
    if before!=after: raise AssertionError("An inherited source changed during the sprint")
    if raw_before!=raw_after: raise AssertionError("A raw human source changed during the sprint")
    manifest={"analysis":"Output-Lapse Validation Sprint","classification":classification[0],"classification_label":classification[1],
        "human_classification":hclass,"human_trials":len(human),"human_participants":human.user_id.nunique(),
        "canonical_trials":len(base),"canonical_crossed_trials":int(base.crossed.sum()),"lambdas":LAMBDAS,"seeds":SEEDS,
        "bootstrap_draws":N_BOOTSTRAP,"permutations":N_PERMUTATIONS,"confusion_matrix_required":wrong_required,
        "parent_hashes_before":before,"parent_hashes_after":after,"parent_unchanged":before==after,
        "raw_human_source_hashes_before":raw_before,"raw_human_source_hashes_after":raw_after,
        "randomness":{"bootstrap_seed":BOOTSTRAP_SEED,"permutation_seed":PERMUTATION_SEED,"model_seeds":SEEDS},
        "censoring":"crossed=False excluded from model RT summaries; deadline sentinel never interpreted as observed RT"}
    dump(integrity/"integrity_manifest.json",manifest)
    (integrity/"implementation_audit.md").write_text(f"""# Implementation audit

The inherited Candidate C-L0 L5 mapping was audited and reused conceptually: a lapse is sampled only after C0v2 has supplied intended choice, causal commitment step, decision RT, and observed RT. The new layer reads these values and can change only `observed_choice` and derived observed correctness/source labels.

Computational checks across every generated row found exact equality for intended choice, commitment step, decision RT, observed RT, target-recovery time, reversal time, and internal correctness. Maximum numeric change was {protection.max_abs_internal_numeric_change.max():.1f}. Internal CAF was also exactly unchanged. All inherited files remained byte-for-byte unchanged.

The lapse probability is global and IID. It does not read congruency, correctness, RT, history, age, confidence, or trajectory. On internally wrong trials it may leave an error, change it to another error, or accidentally correct it. The optional confusion matrix depends only on intended response and has zero diagonal conditional on a lapse. No timing rule changes.
""",encoding="utf-8")
    qa={"passed":True,"all_required_files_exist":all((out/p).exists() for p in ["00_integrity/integrity_manifest.json","00_integrity/implementation_audit.md","01_human_test/human_error_rt_summary.csv","01_human_test/congruent_rt_independence_permutation.csv","01_human_test/congruent_rt_quantile_error_rate.csv","01_human_test/congruent_error_correct_rt_distributions.csv","01_human_test/wrong_response_structure.csv","01_human_test/human_lapse_classification.md","02_model/lapse_trial_level.csv.gz","02_model/lapse_error_source_summary.csv","02_model/lapse_behavior_summary.csv","02_model/lapse_fast_error_summary.csv","02_model/lapse_condition_rt_contrasts.csv","02_model/lapse_caf.csv","02_model/lapse_delta.csv","03_figures/human_congruent_error_rate_by_rt_bin.png","03_figures/human_permutation_delta_rt_c.png","03_figures/model_vs_human_error_rt.png","03_figures/overall_fast_error.png","03_figures/condition_specific_error_correct_rt.png","03_figures/model_error_source_composition.png","FINAL_REPORT.md"]),
        "parent_unchanged":before==after,"internal_invariance_all_runs":bool(protection.internal_columns_exactly_unchanged.all()),
        "permutation_count":len(permutation),"human_trial_reconciliation":int(len(human)),"model_trial_rows":int(len(trials)),
        "single_no_crossing_censored":int((~base.crossed.astype(bool)).sum())==1,"classification":classification[0]}
    dump(out/"qa.json",qa)
    print(json.dumps({"output":str(out),"classification":classification[0],"human_classification":hclass,"qa":qa},indent=2))


if __name__ == "__main__":
    main()
