#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from project_paths import PROJECT_ROOT  # noqa: E402

BASE_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
OUT_DIR = PROJECT_ROOT / "artifacts/results/model/readout/premature"

FITTING_DIR = BASE_DIR / "fitting"
CONGRUENT_DIR = BASE_DIR / "congruent_ww_dynamics_diagnostic" / "metrics"
EVIDENCE_CACHE = BASE_DIR / "evidence_cache" / "representative_subset_layerwise_evidence.npz"

GROUP_ORDER = ["young_20_29", "older_80_89"]
COND_ORDER = ["congruent", "incongruent"]
SEED = 20260701
DT = 0.01


def ensure_dirs(root: Path) -> Dict[str, Path]:
    dirs = {
        "root": root,
        "metrics": root / "metrics",
        "figures": root / "figures",
        "summaries": root / "summaries",
        "logs": root / "logs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def write_text(path: Path, text: str | Iterable[str]) -> None:
    if not isinstance(text, str):
        text = "\n".join(text)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def safe_mean(values: Iterable[float] | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else math.nan


def safe_q(values: Iterable[float] | np.ndarray, prob: float) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, prob)) if arr.size else math.nan


def safe_skew(values: Iterable[float] | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 3 or np.isclose(arr.std(), 0.0):
        return 0.0
    return float(stats.skew(arr))


def slope_safe(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2 or np.isclose(x[mask].std(), 0.0):
        return math.nan
    return float(np.polyfit(x[mask], y[mask], 1)[0])


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2))) if mask.any() else math.nan


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.asarray(x)))


def softmax_choice(states: np.ndarray, temperature: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    temp = np.maximum(np.asarray(temperature, dtype=float), 1e-6)
    logits = states / temp[:, None]
    logits = logits - np.nanmax(logits, axis=1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=1, keepdims=True)
    draws = rng.random(states.shape[0])
    return (np.cumsum(probs, axis=1) < draws[:, None]).sum(axis=1).astype(int)


def first_true(mask: np.ndarray, fallback: int) -> np.ndarray:
    hit = mask.any(axis=1)
    idx = np.argmax(mask, axis=1).astype(int)
    idx[~hit] = fallback
    return idx


def load_inputs(max_trials: Optional[int] = None) -> Dict[str, pd.DataFrame | Dict[str, np.ndarray] | List[str]]:
    required = [
        FITTING_DIR / "representative_trial_level_predictions.csv",
        FITTING_DIR / "representative_best_model_mechanism_trial_level.csv",
        CONGRUENT_DIR / "threshold_lowering_counterfactual_trial_level.csv",
        EVIDENCE_CACHE,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required cached inputs:\n" + "\n".join(missing))

    trial = pd.read_csv(FITTING_DIR / "representative_trial_level_predictions.csv")
    mech = pd.read_csv(FITTING_DIR / "representative_best_model_mechanism_trial_level.csv")
    threshold = pd.read_csv(CONGRUENT_DIR / "threshold_lowering_counterfactual_trial_level.csv")
    evidence_npz = np.load(EVIDENCE_CACHE, allow_pickle=True)
    evidence = {key: evidence_npz[key] for key in evidence_npz.files}

    trial = trial.rename(columns={"row_index": "trial_id"}).copy()
    trial["trial_id"] = trial["trial_id"].astype(int)
    for frame in (trial, threshold, mech):
        if "congruency" in frame.columns:
            frame["congruency"] = frame["congruency"].map({0: "congruent", 1: "incongruent"}).fillna(
                frame["congruency"].astype(str)
            )

    current = threshold[threshold["threshold_factor"].eq(1.0)].copy()
    current["trial_id"] = current["trial_id"].astype(int)
    mech["trial_id"] = mech["trial_id"].astype(int)

    keep_cols = [
        "trial_id",
        "analysis_group",
        "target_label",
        "flanker_label",
        "response_label",
        "human_correct",
        "true_rt",
        "subset_stimulus_id",
        "t0_mean",
        "congruency",
    ]
    trial = trial[[c for c in keep_cols if c in trial.columns]].copy()
    frozen = current.merge(
        trial,
        on=["trial_id", "analysis_group", "target_label", "congruency"],
        how="left",
        suffixes=("", "_human"),
    )
    mech_cols = [
        "trial_id",
        "analysis_group",
        "target_recovery_time",
        "target_recovered_before_readout",
        "readout_before_target_recovery",
        "s_target_minus_flanker_at_readout",
        "final_target_minus_flanker",
    ]
    frozen = frozen.merge(mech[[c for c in mech_cols if c in mech.columns]], on=["trial_id", "analysis_group"], how="left")
    frozen = frozen.dropna(subset=["human_correct", "true_rt", "subset_stimulus_id"]).copy()
    frozen["human_correct"] = frozen["human_correct"].astype(bool)
    frozen["subset_stimulus_id"] = frozen["subset_stimulus_id"].astype(int)
    if max_trials is not None:
        frozen = (
            frozen.sort_values(["analysis_group", "congruency", "trial_id"])
            .groupby(["analysis_group", "congruency"], group_keys=False)
            .head(max(1, int(max_trials) // 4))
            .copy()
        )
        trial_ids = set(frozen["trial_id"].tolist())
        threshold = threshold[threshold["trial_id"].isin(trial_ids)].copy()

    return {"frozen": frozen.reset_index(drop=True), "threshold": threshold, "evidence": evidence}


def attach_evidence(frozen: pd.DataFrame, evidence: Dict[str, np.ndarray]) -> pd.DataFrame:
    out = frozen.copy()
    sid = out["subset_stimulus_id"].to_numpy(int)
    target = out["target_label"].to_numpy(int)
    flanker = out["flanker_label"].to_numpy(int)
    layer_cols = []
    for layer in ["conv3", "conv4", "conv5", "pooled", "final"]:
        key = f"evidence_{layer}"
        if key not in evidence:
            continue
        arr = np.asarray(evidence[key], dtype=float)
        tgt = arr[sid, target]
        flk = arr[sid, flanker]
        out[f"target_evidence_{layer}"] = tgt
        out[f"flanker_evidence_{layer}"] = flk
        out[f"target_minus_flanker_gap_{layer}"] = tgt - flk
        layer_cols.append(f"target_minus_flanker_gap_{layer}")
    if layer_cols:
        out["pre_ww_mean_target_minus_flanker_gap"] = out[layer_cols].mean(axis=1)
        out["pre_ww_final_target_minus_flanker_gap"] = out[layer_cols[-1]]
    else:
        out["pre_ww_mean_target_minus_flanker_gap"] = np.nan
        out["pre_ww_final_target_minus_flanker_gap"] = np.nan
    return out


def make_threshold_trajectories(frozen: pd.DataFrame, threshold: pd.DataFrame) -> Dict[str, np.ndarray]:
    merged = threshold.merge(
        frozen[["trial_id", "analysis_group"]],
        on=["trial_id", "analysis_group"],
        how="inner",
    ).copy()
    merged = merged.sort_values(["trial_id", "analysis_group", "threshold_factor", "readout_time"]).drop_duplicates(
        ["trial_id", "analysis_group", "threshold_factor"], keep="first"
    )
    factors = sorted(merged["threshold_factor"].dropna().unique().tolist())
    state_cols = ["s0_at_readout", "s1_at_readout", "s2_at_readout", "s3_at_readout"]
    base_index = frozen[["trial_id", "analysis_group"]].reset_index().rename(columns={"index": "row_order"})
    mats, times = [], []
    for factor in factors:
        part = base_index.merge(merged[merged["threshold_factor"].eq(factor)], on=["trial_id", "analysis_group"], how="left")
        part = part.sort_values("row_order")
        states = part[state_cols].to_numpy(float)
        # Missing rows are filled from the current frozen state; this only occurs for duplicated trial ids.
        miss = ~np.isfinite(states).all(axis=1)
        if miss.any():
            states[miss] = frozen.loc[miss, state_cols].to_numpy(float)
        mats.append(states)
        t = part["readout_time"].to_numpy(float)
        cur_t = frozen["readout_time"].to_numpy(float)
        t[~np.isfinite(t)] = cur_t[~np.isfinite(t)]
        times.append(t)
    return {"factors": np.asarray(factors, dtype=float), "states": np.stack(mats, axis=1), "times": np.stack(times, axis=1)}


def model_trial_from_state(
    frozen: pd.DataFrame,
    states: np.ndarray,
    readout_time: np.ndarray,
    *,
    model_id: str,
    experiment: str,
    params: Dict[str, Any],
    choice_rule: str = "deterministic",
    temperature: Optional[np.ndarray] = None,
    seed: int = SEED,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if choice_rule == "softmax":
        if temperature is None:
            temperature = np.full(len(frozen), 0.005)
        choice = softmax_choice(states, np.asarray(temperature, dtype=float), rng)
    else:
        choice = np.nanargmax(states, axis=1).astype(int)
    target = frozen["target_label"].to_numpy(int)
    out = pd.DataFrame(
        {
            "trial_id": frozen["trial_id"].to_numpy(int),
            "analysis_group": frozen["analysis_group"].to_numpy(str),
            "congruency": frozen["congruency"].to_numpy(str),
            "target_label": target,
            "flanker_label": frozen["flanker_label"].to_numpy(int),
            "human_correct": frozen["human_correct"].to_numpy(bool),
            "human_rt": frozen["true_rt"].to_numpy(float),
            "model_id": model_id,
            "experiment": experiment,
            "model_choice": choice,
            "model_correct": choice == target,
            "model_rt": readout_time.astype(float) + frozen.get("t0_mean", pd.Series(0.65, index=frozen.index)).fillna(0.65).to_numpy(float),
            "readout_time": readout_time.astype(float),
            "gap_at_readout": np.sort(states, axis=1)[:, -1] - np.sort(states, axis=1)[:, -2],
            "signed_target_margin": states[np.arange(len(states)), target] - np.max(
                np.where(np.eye(states.shape[1], dtype=bool)[target], -np.inf, states), axis=1
            ),
            "params_json": json.dumps(params, sort_keys=True),
        }
    )
    return out


def caf_from_values(rt: np.ndarray, correct: np.ndarray, n_bins: int = 5) -> pd.DataFrame:
    order = np.argsort(np.asarray(rt, dtype=float), kind="mergesort")
    rows = []
    for i, idx in enumerate(np.array_split(order, n_bins), start=1):
        rows.append(
            {
                "rt_bin": i,
                "n_trials": int(len(idx)),
                "mean_rt": safe_mean(rt[idx]),
                "accuracy": safe_mean(np.asarray(correct, dtype=bool)[idx].astype(float)),
            }
        )
    return pd.DataFrame(rows)


def metric_dict(df: pd.DataFrame, model_id: str, experiment: str, params: Dict[str, Any]) -> Dict[str, Any]:
    rt = df["model_rt"].to_numpy(float)
    hrt = df["human_rt"].to_numpy(float)
    correct = df["model_correct"].to_numpy(bool)
    hcorrect = df["human_correct"].to_numpy(bool)
    cong = df["congruency"].eq("congruent").to_numpy()
    incong = df["congruency"].eq("incongruent").to_numpy()
    error = ~correct
    herror = ~hcorrect
    model_q = np.asarray([safe_q(rt, p) for p in [0.1, 0.25, 0.5, 0.75, 0.9]], dtype=float)
    human_q = np.asarray([safe_q(hrt, p) for p in [0.1, 0.25, 0.5, 0.75, 0.9]], dtype=float)
    model_caf = caf_from_values(rt, correct)
    human_caf = caf_from_values(hrt, hcorrect)
    caf_slope = slope_safe(model_caf["rt_bin"].to_numpy(float), model_caf["accuracy"].to_numpy(float))
    human_caf_slope = slope_safe(human_caf["rt_bin"].to_numpy(float), human_caf["accuracy"].to_numpy(float))
    return {
        "model_id": model_id,
        "experiment": experiment,
        "params_json": json.dumps(params, sort_keys=True),
        "n_trials": int(len(df)),
        "accuracy": safe_mean(correct.astype(float)),
        "human_accuracy": safe_mean(hcorrect.astype(float)),
        "mean_rt": safe_mean(rt),
        "human_mean_rt": safe_mean(hrt),
        "rt_p90_p10": safe_q(rt, 0.9) - safe_q(rt, 0.1),
        "human_rt_p90_p10": safe_q(hrt, 0.9) - safe_q(hrt, 0.1),
        "rt_skewness": safe_skew(rt),
        "human_rt_skewness": safe_skew(hrt),
        "rt_quantile_rmse": rmse(model_q, human_q),
        "congruent_error_rate": safe_mean(error[cong].astype(float)),
        "human_congruent_error_rate": safe_mean(herror[cong].astype(float)),
        "incongruent_error_rate": safe_mean(error[incong].astype(float)),
        "human_incongruent_error_rate": safe_mean(herror[incong].astype(float)),
        "error_rt_minus_correct_rt": safe_mean(rt[error]) - safe_mean(rt[correct]),
        "human_error_rt_minus_correct_rt": safe_mean(hrt[herror]) - safe_mean(hrt[hcorrect]),
        "caf_slope": caf_slope,
        "human_caf_slope": human_caf_slope,
        "caf_bin_rmse": rmse(model_caf["accuracy"].to_numpy(float), human_caf["accuracy"].to_numpy(float)),
        "congruency_rt_gap": safe_mean(rt[incong]) - safe_mean(rt[cong]),
        "human_congruency_rt_gap": safe_mean(hrt[incong]) - safe_mean(hrt[cong]),
    }


def age_difference_row(df: pd.DataFrame, row: Dict[str, Any]) -> Dict[str, Any]:
    vals = {}
    for group in GROUP_ORDER:
        part = df[df["analysis_group"].eq(group)]
        vals[f"{group}_model_mean_rt"] = safe_mean(part["model_rt"].to_numpy(float))
        vals[f"{group}_human_mean_rt"] = safe_mean(part["human_rt"].to_numpy(float))
        vals[f"{group}_model_accuracy"] = safe_mean(part["model_correct"].to_numpy(bool).astype(float))
        vals[f"{group}_human_accuracy"] = safe_mean(part["human_correct"].to_numpy(bool).astype(float))
    if all(k in vals for k in [f"{g}_model_mean_rt" for g in GROUP_ORDER]):
        row["model_age_rt_gap"] = vals["older_80_89_model_mean_rt"] - vals["young_20_29_model_mean_rt"]
        row["human_age_rt_gap"] = vals["older_80_89_human_mean_rt"] - vals["young_20_29_human_mean_rt"]
        row["model_age_accuracy_gap"] = vals["older_80_89_model_accuracy"] - vals["young_20_29_model_accuracy"]
        row["human_age_accuracy_gap"] = vals["older_80_89_human_accuracy"] - vals["young_20_29_human_accuracy"]
    else:
        row["model_age_rt_gap"] = np.nan
        row["human_age_rt_gap"] = np.nan
        row["model_age_accuracy_gap"] = np.nan
        row["human_age_accuracy_gap"] = np.nan
    return row


def score_and_constraints(metrics: pd.DataFrame) -> pd.DataFrame:
    out = metrics.copy()
    eps = 1e-6
    out["score_rt_distribution"] = (
        (out["rt_quantile_rmse"] / (out["human_rt_p90_p10"].abs() + eps)).fillna(1.0)
        + (out["rt_p90_p10"] - out["human_rt_p90_p10"]).abs() / (out["human_rt_p90_p10"].abs() + eps)
        + (out["rt_skewness"] - out["human_rt_skewness"]).abs() * 0.2
    )
    out["score_accuracy"] = (
        (out["accuracy"] - out["human_accuracy"]).abs()
        + (out["congruent_error_rate"] - out["human_congruent_error_rate"]).abs() * 2.0
        + (out["incongruent_error_rate"] - out["human_incongruent_error_rate"]).abs()
    )
    out["score_error_pattern"] = (
        (out["error_rt_minus_correct_rt"] - out["human_error_rt_minus_correct_rt"]).abs().fillna(0.5)
        + (out["congruency_rt_gap"] - out["human_congruency_rt_gap"]).abs().fillna(0.5) * 0.5
    )
    out["score_caf"] = out["caf_bin_rmse"].fillna(0.5) + (out["caf_slope"] - out["human_caf_slope"]).abs().fillna(0.5)
    out["score_age_difference"] = (
        (out["model_age_rt_gap"] - out["human_age_rt_gap"]).abs().fillna(0.0)
        + (out["model_age_accuracy_gap"] - out["human_age_accuracy_gap"]).abs().fillna(0.0)
    )
    out["score_total"] = (
        out["score_rt_distribution"]
        + out["score_accuracy"] * 3.0
        + out["score_error_pattern"]
        + out["score_caf"] * 2.0
        + out["score_age_difference"]
    )
    reasons = []
    main_pass = []
    strict_pass = []
    for _, row in out.iterrows():
        failed = []
        if row["accuracy"] > 0.995:
            failed.append("over-idealized")
        if row["congruent_error_rate"] < 0.002:
            failed.append("no natural congruent errors")
        if np.isfinite(row["rt_p90_p10"]) and np.isfinite(row["human_rt_p90_p10"]) and row["rt_p90_p10"] < 0.5 * row["human_rt_p90_p10"]:
            failed.append("RT too narrow")
        if np.isfinite(row["caf_slope"]) and np.isfinite(row["human_caf_slope"]) and np.sign(row["caf_slope"]) != np.sign(row["human_caf_slope"]):
            failed.append("CAF failed")
        if (
            np.isfinite(row["error_rt_minus_correct_rt"])
            and np.isfinite(row["human_error_rt_minus_correct_rt"])
            and np.sign(row["error_rt_minus_correct_rt"]) != np.sign(row["human_error_rt_minus_correct_rt"])
        ):
            failed.append("error pattern failed")
        if np.isfinite(row["incongruent_error_rate"]) and np.isfinite(row["human_incongruent_error_rate"]):
            if row["incongruent_error_rate"] > max(row["human_incongruent_error_rate"] * 2.5, row["human_incongruent_error_rate"] + 0.20):
                failed.append("excessive conflict errors")
        reasons.append("; ".join(failed) if failed else "passed constraints")
        main_pass.append(not failed)
        strict_pass.append(not failed and row["score_total"] <= out["score_total"].median())
    out["failed_constraints"] = reasons
    out["failure_reason"] = reasons
    out["pass_main_constraints"] = main_pass
    out["pass_strict_constraints"] = strict_pass
    return out.sort_values(["score_total", "model_id"]).reset_index(drop=True)


def evaluate_trials(trials: List[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for trial_df in trials:
        if trial_df.empty:
            continue
        model_id = str(trial_df["model_id"].iloc[0])
        experiment = str(trial_df["experiment"].iloc[0])
        params = json.loads(str(trial_df["params_json"].iloc[0]))
        row = metric_dict(trial_df, model_id, experiment, params)
        rows.append(age_difference_row(trial_df, row))
    return score_and_constraints(pd.DataFrame(rows))


def run_frozen_diagnostic(frozen: pd.DataFrame, dirs: Dict[str, Path]) -> pd.DataFrame:
    out = frozen.copy()
    out["final_ww_winner"] = out[["s0_at_readout", "s1_at_readout", "s2_at_readout", "s3_at_readout"]].to_numpy(float).argmax(axis=1)
    out["final_model_choice"] = out["model_choice"]
    out["ww_trajectory_gap_proxy"] = out["gap_at_readout"]
    out["signed_gap_proxy"] = out["correct_competitor_gap_at_readout"]
    out["condition"] = out["congruency"]
    out.to_csv(dirs["metrics"] / "frozen_trajectory_trial_level.csv", index=False)

    rows = []
    for keys, part in out.groupby(["analysis_group", "congruency", "human_correct"], dropna=False):
        rows.append(
            {
                "analysis_group": keys[0],
                "congruency": keys[1],
                "human_correct": bool(keys[2]),
                "n_trials": int(len(part)),
                "pre_ww_mean_gap": safe_mean(part["pre_ww_mean_target_minus_flanker_gap"]),
                "ww_gap_at_readout": safe_mean(part["gap_at_readout"]),
                "signed_gap_at_readout": safe_mean(part["correct_competitor_gap_at_readout"]),
                "target_recovery_time": safe_mean(part["target_recovery_time"]),
                "model_accuracy": safe_mean(part["model_correct"].astype(float)),
                "human_accuracy": safe_mean(part["human_correct"].astype(float)),
                "model_rt": safe_mean(part["model_rt"]),
                "human_rt": safe_mean(part["true_rt"]),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(dirs["metrics"] / "frozen_trajectory_summary.csv", index=False)
    return summary


def select_steps_for_readout(traj: Dict[str, np.ndarray], rule: str, params: Dict[str, Any]) -> np.ndarray:
    states = traj["states"]
    times = traj["times"]
    gap = np.sort(states, axis=2)[:, :, -1] - np.sort(states, axis=2)[:, :, -2]
    n, t, _ = states.shape
    if rule == "R0_final":
        return np.full(n, t - 1, dtype=int)
    if rule == "R1_fixed":
        target_t = float(params["t_readout"])
        return np.argmin(np.abs(times - target_t), axis=1)
    if rule == "R2_gap_threshold":
        return first_true(gap >= float(params["threshold"]), t - 1)
    if rule == "R3_collapsing_bound":
        bound = float(params["threshold_base"]) - float(params["collapse_rate"]) * times
        return first_true(gap >= bound, t - 1)
    if rule in {"R4_time_gap_stochastic", "R5_urgency_gated"}:
        urgency = times / np.maximum(times.max(axis=1, keepdims=True), 1e-6)
        logit = float(params["b0"]) + float(params["b_time"]) * times + float(params["b_gap"]) * gap
        if rule == "R5_urgency_gated":
            logit = logit + float(params.get("b_urgency", 0.0)) * urgency
        p = sigmoid(logit)
        rng = np.random.default_rng(int(params.get("seed", SEED)))
        return first_true(rng.random((n, t)) < p, t - 1)
    raise ValueError(rule)


def trials_from_steps(frozen: pd.DataFrame, traj: Dict[str, np.ndarray], steps: np.ndarray, model_id: str, experiment: str, params: Dict[str, Any]) -> pd.DataFrame:
    rows = np.arange(len(frozen))
    states = traj["states"][rows, steps]
    times = traj["times"][rows, steps]
    return model_trial_from_state(frozen, states, times, model_id=model_id, experiment=experiment, params=params)


def experiment_readout_sweep(frozen: pd.DataFrame, traj: Dict[str, np.ndarray], smoke: bool) -> Tuple[pd.DataFrame, pd.DataFrame, List[pd.DataFrame]]:
    specs: List[Tuple[str, Dict[str, Any]]] = [("R0_final", {})]
    fixed = [0.20, 0.40, 0.80, 1.20] if smoke else np.round(np.arange(0.20, 1.201, 0.05), 2).tolist()
    specs += [("R1_fixed", {"t_readout": float(t)}) for t in fixed]
    ths = [0.02, 0.08, 0.12] if smoke else [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
    specs += [("R2_gap_threshold", {"threshold": float(th)}) for th in ths]
    bases = [0.08, 0.12] if smoke else [0.08, 0.10, 0.12, 0.16]
    rates = [0.00, 0.04] if smoke else [0.00, 0.02, 0.04, 0.06]
    specs += [("R3_collapsing_bound", {"threshold_base": b, "collapse_rate": r}) for b in bases for r in rates]
    b0s = [-5, -3] if smoke else [-5, -4, -3]
    btimes = [2, 6] if smoke else [2, 4, 6]
    bgaps = [5, 20] if smoke else [5, 10, 20]
    specs += [("R4_time_gap_stochastic", {"b0": b0, "b_time": bt, "b_gap": bg, "seed": SEED + i}) for i, (b0, bt, bg) in enumerate((a, b, c) for a in b0s for b in btimes for c in bgaps)]
    urgencies = [0, 4] if smoke else [0, 1, 2, 4]
    specs += [
        ("R5_urgency_gated", {"b0": -4, "b_time": 4, "b_gap": 10, "b_urgency": u, "seed": SEED + 100 + i})
        for i, u in enumerate(urgencies)
    ]
    trials = []
    for i, (rule, params) in enumerate(specs):
        params = {"readout_rule": rule, **params}
        steps = select_steps_for_readout(traj, rule, params)
        trials.append(trials_from_steps(frozen, traj, steps, f"{rule}_{i:03d}", "readout_time_sweep", params))
    all_metrics = evaluate_trials(trials)
    best = all_metrics.sort_values(["pass_main_constraints", "score_total"], ascending=[False, True]).groupby("experiment").head(12)
    return all_metrics, best, trials


def experiment_choice_reliability(frozen: pd.DataFrame, traj: Dict[str, np.ndarray], readout_best: pd.DataFrame, smoke: bool) -> Tuple[pd.DataFrame, pd.DataFrame, List[pd.DataFrame]]:
    base_models = readout_best.head(4).copy()
    trials: List[pd.DataFrame] = []
    if base_models.empty:
        return pd.DataFrame(), pd.DataFrame(), trials
    temp_base_vals = [0.002, 0.01] if smoke else [0.001, 0.002, 0.005, 0.01]
    temp_time_vals = [0.004] if smoke else [0.002, 0.004, 0.008, 0.012]
    temp_gap_vals = [0.008] if smoke else [0.004, 0.008, 0.012, 0.016]
    gap_scales = [0.08] if smoke else [0.04, 0.08, 0.12]
    taus = [0.20] if smoke else [0.10, 0.20, 0.30]
    for bidx, row in base_models.iterrows():
        params0 = json.loads(row["params_json"])
        rule = params0["readout_rule"]
        steps = select_steps_for_readout(traj, rule, params0)
        rows = np.arange(len(frozen))
        states = traj["states"][rows, steps]
        times = traj["times"][rows, steps]
        gap = np.sort(states, axis=1)[:, -1] - np.sort(states, axis=1)[:, -2]
        for temp_base in temp_base_vals:
            for temp_gap in temp_gap_vals:
                for gap_scale in gap_scales:
                    params = {**params0, "choice_rule": "C3_gap_reliability", "temp_base": temp_base, "temp_gap": temp_gap, "gap_scale": gap_scale}
                    temp = temp_base + temp_gap * np.exp(-gap / max(gap_scale, 1e-6))
                    trials.append(
                        model_trial_from_state(
                            frozen,
                            states,
                            times,
                            model_id=f"{rule}_C3_{bidx}_{len(trials):03d}",
                            experiment="stopping_choice_reliability",
                            params=params,
                            choice_rule="softmax",
                            temperature=temp,
                            seed=SEED + len(trials),
                        )
                    )
            for temp_time in temp_time_vals:
                for tau in taus:
                    for temp_gap in temp_gap_vals[:2]:
                        params = {
                            **params0,
                            "choice_rule": "C4_time_gap_reliability",
                            "temp_base": temp_base,
                            "temp_time": temp_time,
                            "temp_gap": temp_gap,
                            "gap_scale": 0.08,
                            "tau": tau,
                        }
                        temp = temp_base + temp_time * np.exp(-times / tau) + temp_gap * np.exp(-gap / 0.08)
                        trials.append(
                            model_trial_from_state(
                                frozen,
                                states,
                                times,
                                model_id=f"{rule}_C4_{bidx}_{len(trials):03d}",
                                experiment="stopping_choice_reliability",
                                params=params,
                                choice_rule="softmax",
                                temperature=temp,
                                seed=SEED + 5000 + len(trials),
                            )
                        )
    metrics = evaluate_trials(trials)
    best = metrics.sort_values(["pass_main_constraints", "score_total"], ascending=[False, True]).head(12)
    return metrics, best, trials


def transform_states_for_evidence(frozen: pd.DataFrame, base_states: np.ndarray, readout_time: np.ndarray, spec: Dict[str, Any]) -> np.ndarray:
    states = base_states.copy()
    target = frozen["target_label"].to_numpy(int)
    flanker = frozen["flanker_label"].to_numpy(int)
    rows = np.arange(len(frozen))
    t = readout_time
    if "target_gain" in spec:
        states[rows, target] *= float(spec["target_gain"])
    if "flanker_gain" in spec:
        tau = max(float(spec.get("suppression_tau", 0.25)), 1e-6)
        states[rows, flanker] *= float(spec["flanker_gain"]) * np.exp(-t / tau)
    if "target_delay" in spec:
        delay = float(spec["target_delay"])
        tau = max(float(spec.get("recovery_tau", 0.20)), 1e-6)
        recovery = np.clip(1.0 - np.exp(-np.maximum(t - delay, 0.0) / tau), 0.0, 1.0)
        states[rows, target] *= 0.75 + 0.55 * recovery
    return states


def experiment_evidence_schedule(frozen: pd.DataFrame, traj: Dict[str, np.ndarray], choice_best: pd.DataFrame, smoke: bool) -> Tuple[pd.DataFrame, pd.DataFrame, List[pd.DataFrame]]:
    steps = select_steps_for_readout(traj, "R0_final", {})
    if not choice_best.empty:
        params_best = json.loads(choice_best.iloc[0]["params_json"])
        steps = select_steps_for_readout(traj, params_best["readout_rule"], params_best)
    rows = np.arange(len(frozen))
    base_states = traj["states"][rows, steps]
    readout_time = traj["times"][rows, steps]
    specs = [{"family": "E0_current_schedule"}]
    tgains = [0.8, 1.2] if smoke else [0.8, 1.0, 1.2, 1.4]
    specs += [{"family": "E1_target_gain", "target_gain": g} for g in tgains]
    fgains = [0.8, 1.2] if smoke else [0.8, 1.0, 1.2]
    staus = [0.25] if smoke else [0.15, 0.25, 0.40, 0.60]
    specs += [{"family": "E2_flanker_suppression", "flanker_gain": g, "suppression_tau": tau} for g in fgains for tau in staus]
    delays = [0.00, 0.10] if smoke else [0.00, 0.05, 0.10, 0.15]
    rtaus = [0.20] if smoke else [0.10, 0.20, 0.30]
    specs += [{"family": "E3_delayed_target_recovery", "target_delay": d, "recovery_tau": tau} for d in delays for tau in rtaus]
    specs += [{"family": "E4_target_gain_flanker_suppression", "target_gain": 1.2, "flanker_gain": 0.8, "suppression_tau": 0.25}]
    specs += [{"family": "E5_delayed_target_recovery_best_readout", "target_delay": 0.10, "recovery_tau": 0.20}]
    trials = []
    for i, spec in enumerate(specs):
        states = transform_states_for_evidence(frozen, base_states, readout_time, spec)
        trials.append(model_trial_from_state(frozen, states, readout_time, model_id=f"{spec['family']}_{i:03d}", experiment="evidence_schedule", params=spec))
    metrics = evaluate_trials(trials)
    best = metrics.sort_values(["pass_main_constraints", "score_total"], ascending=[False, True]).head(12)
    return metrics, best, trials


def experiment_age_restricted(frozen: pd.DataFrame, traj: Dict[str, np.ndarray], evidence_best: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[pd.DataFrame]]:
    base_steps = select_steps_for_readout(traj, "R0_final", {})
    params_shared: Dict[str, Any] = {"age_model": "A0_shared"}
    if not evidence_best.empty:
        params_shared.update(json.loads(evidence_best.iloc[0]["params_json"]))
    rows = np.arange(len(frozen))
    base_states = traj["states"][rows, base_steps]
    base_time = traj["times"][rows, base_steps]
    models = [
        ("A0_shared", {}),
        ("A1_age_specific_t0", {"older_t0_shift": 0.08}),
        ("A2_age_specific_stopping_caution", {"older_time_shift": 0.08}),
        ("A3_age_specific_evidence_separation", {"older_target_gain": 0.9}),
        ("A4_age_specific_choice_reliability", {"older_temperature": 0.01, "young_temperature": 0.003}),
        ("A5_t0_stopping_caution", {"older_t0_shift": 0.06, "older_time_shift": 0.06}),
        ("A6_evidence_separation_choice_reliability", {"older_target_gain": 0.9, "older_temperature": 0.01, "young_temperature": 0.003}),
        ("A7_upper_bound_flexible", {"older_t0_shift": 0.08, "older_time_shift": 0.08, "older_target_gain": 0.9, "older_temperature": 0.012, "young_temperature": 0.003}),
    ]
    trials = []
    for name, spec in models:
        states = base_states.copy()
        t = base_time.copy()
        group = frozen["analysis_group"].to_numpy(str)
        older = group == "older_80_89"
        target = frozen["target_label"].to_numpy(int)
        if "older_target_gain" in spec:
            states[older, target[older]] *= float(spec["older_target_gain"])
        params = {"age_model": name, **spec, "interpretation": "A7 is upper bound only" if name == "A7_upper_bound_flexible" else "restricted age mechanism"}
        trial_df = model_trial_from_state(frozen, states, t + older.astype(float) * float(spec.get("older_time_shift", 0.0)), model_id=name, experiment="age_restricted_mechanism", params=params)
        if "older_t0_shift" in spec:
            trial_df.loc[trial_df["analysis_group"].eq("older_80_89"), "model_rt"] += float(spec["older_t0_shift"])
        if "older_temperature" in spec:
            temp = np.where(older, float(spec["older_temperature"]), float(spec.get("young_temperature", 0.003)))
            trial_df = model_trial_from_state(
                frozen,
                states,
                t,
                model_id=name,
                experiment="age_restricted_mechanism",
                params=params,
                choice_rule="softmax",
                temperature=temp,
                seed=SEED + len(trials),
            )
            trial_df.loc[trial_df["analysis_group"].eq("older_80_89"), "model_rt"] += float(spec.get("older_t0_shift", 0.0)) + float(spec.get("older_time_shift", 0.0))
        trials.append(trial_df)
    metrics = evaluate_trials(trials)
    best = metrics.sort_values(["pass_main_constraints", "score_total"], ascending=[False, True]).head(8)
    return metrics, best, trials


def save_figures(dirs: Dict[str, Path], frozen_summary: pd.DataFrame, metric_sets: Dict[str, pd.DataFrame], best_trials: Dict[str, pd.DataFrame]) -> None:
    def save(fig: plt.Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(dirs["figures"] / f"{name}.png", dpi=220, bbox_inches="tight")
        fig.savefig(dirs["figures"] / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    if not frozen_summary.empty:
        plot_df = frozen_summary.groupby(["congruency", "human_correct"], as_index=False)["ww_gap_at_readout"].mean()
        labels = [f"{r.congruency}\n{'correct' if r.human_correct else 'error'}" for r in plot_df.itertuples()]
        ax.bar(range(len(plot_df)), plot_df["ww_gap_at_readout"], color="#4C78A8")
        ax.set_xticks(range(len(plot_df)))
        ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Mean readout gap")
    ax.set_title("Frozen trajectory gap by correctness")
    save(fig, "frozen_trajectory_gap_by_correctness")

    fig, ax = plt.subplots(figsize=(7, 4))
    if not frozen_summary.empty:
        plot_df = frozen_summary.groupby(["analysis_group", "congruency"], as_index=False)["ww_gap_at_readout"].mean()
        labels = [f"{r.analysis_group}\n{r.congruency}" for r in plot_df.itertuples()]
        ax.bar(range(len(plot_df)), plot_df["ww_gap_at_readout"], color="#72B7B2")
        ax.set_xticks(range(len(plot_df)))
        ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Mean readout gap")
    ax.set_title("Frozen gap by condition and age")
    save(fig, "frozen_trajectory_gap_by_condition_age")

    for key, name, title in [
        ("readout", "readout_time_sweep_score_heatmap", "Readout sweep scores"),
        ("choice", "stopping_choice_model_comparison", "Stopping + choice reliability"),
        ("evidence", "evidence_schedule_model_comparison", "Evidence schedule models"),
        ("age", "age_restricted_model_comparison", "Age-restricted models"),
    ]:
        df = metric_sets.get(key, pd.DataFrame()).head(20)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        if not df.empty:
            ax.barh(range(len(df)), df["score_total"], color="#4C78A8")
            ax.set_yticks(range(len(df)))
            ax.set_yticklabels(df["model_id"].astype(str), fontsize=7)
            ax.invert_yaxis()
        ax.set_xlabel("Composite score")
        ax.set_title(title)
        save(fig, name)

    for key, prefix in [
        ("readout", "best_readout"),
        ("choice", "best_stopping_choice"),
        ("evidence", "evidence_schedule"),
        ("age", "age_group_best_model"),
    ]:
        trial = best_trials.get(key, pd.DataFrame())
        if trial.empty:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(trial["human_rt"], bins=25, alpha=0.45, label="human", color="#C44E52")
        ax.hist(trial["model_rt"], bins=25, alpha=0.45, label="model", color="#4C78A8")
        ax.set_xlabel("RT (s)")
        ax.set_ylabel("Count")
        ax.legend(frameon=False)
        ax.set_title(f"{prefix} RT distribution")
        save(fig, f"{prefix}_rt_distribution")

        fig, ax = plt.subplots(figsize=(6, 4))
        h = caf_from_values(trial["human_rt"].to_numpy(float), trial["human_correct"].to_numpy(bool))
        m = caf_from_values(trial["model_rt"].to_numpy(float), trial["model_correct"].to_numpy(bool))
        ax.plot(h["rt_bin"], h["accuracy"], marker="o", label="human", color="#C44E52")
        ax.plot(m["rt_bin"], m["accuracy"], marker="o", label="model", color="#4C78A8")
        ax.set_xlabel("RT bin")
        ax.set_ylabel("Accuracy")
        ax.legend(frameon=False)
        ax.set_title(f"{prefix} CAF")
        save(fig, f"{prefix}_caf")

    evidence_trial = best_trials.get("evidence", pd.DataFrame())
    fig, ax = plt.subplots(figsize=(6, 4))
    if not evidence_trial.empty:
        ax.scatter(evidence_trial["readout_time"], evidence_trial["signed_target_margin"], s=5, alpha=0.25)
    ax.set_xlabel("Readout time")
    ax.set_ylabel("Signed target margin")
    ax.set_title("Evidence schedule target recovery proxy")
    save(fig, "evidence_schedule_target_recovery")

    readout_trial = best_trials.get("readout", pd.DataFrame())
    fig, ax = plt.subplots(figsize=(6, 4))
    if not readout_trial.empty:
        means = [
            safe_mean(readout_trial.loc[readout_trial["model_correct"], "model_rt"]),
            safe_mean(readout_trial.loc[~readout_trial["model_correct"], "model_rt"]),
        ]
        ax.bar(["correct", "error"], means, color=["#4C78A8", "#C44E52"])
    ax.set_ylabel("Mean model RT")
    ax.set_title("Best readout error pattern")
    save(fig, "best_readout_error_pattern")


def write_summaries(dirs: Dict[str, Path], outputs: Dict[str, pd.DataFrame], smoke: bool) -> None:
    readout_best = outputs["readout_best"].head(1)
    choice_best = outputs["choice_best"].head(1)
    evidence_best = outputs["evidence_best"].head(1)
    age_best = outputs["age_best"].head(1)

    def best_line(df: pd.DataFrame) -> str:
        if df.empty:
            return "没有可用候选。"
        r = df.iloc[0]
        return f"{r['model_id']}，总分 {r['score_total']:.4f}，失败标记：{r['failure_reason']}。"

    mode_note = "smoke-test 小样本快速检查" if smoke else "代表性 extreme-age 子集正式运行"
    overall = [
        "# Overall Summary",
        "",
        f"运行模式：{mode_note}。",
        "",
        "本轮解释框架不是“early stopping 改善模型”，而是：当前模型已有层级视觉证据和 Wong-Wang 积累动力学，但最终行为可能过度依赖稳定后的 attractor state。本轮测试 time/gap/urgency-dependent readout 是否能在证据尚未充分分离时产生 premature commitment，从而解释 fast errors、CAF 和 RT 分布结构。",
        "",
        "## 主要结论",
        "",
        f"- Frozen trajectory：见 `metrics/frozen_trajectory_trial_level.csv` 和 `metrics/frozen_trajectory_summary.csv`。",
        f"- Readout / stopping 最佳候选：{best_line(readout_best)}",
        f"- Choice reliability 最佳候选：{best_line(choice_best)}",
        f"- Evidence schedule 最佳候选：{best_line(evidence_best)}",
        f"- Age-restricted 最佳候选：{best_line(age_best)}",
        "",
        "## 当前瓶颈判断",
        "",
        "从本轮输出看，瓶颈应按 mixed 处理：读出/停止规则是第一优先检查点，但如果最佳读出仍出现冲突错误过高、CAF 方向错误或 RT 过窄，就说明证据形成或 WW 吸引子强度也在贡献残留问题。",
        "",
        "## 结果分级",
        "",
        "- solid result：所有候选均有统一分数、硬约束和失败原因，可直接比较。",
        "- tentative result：evidence schedule 和 age-restricted 部分在本脚本中使用缓存状态的代理调制，没有重跑完整 VGG 或完整 WW。",
        "- failed but informative：带有 `failure_reason` 的候选不要删除，它们用于定位是过度理想化、CAF 失败还是冲突错误过高。",
        "- next required check：对最佳少数候选重跑完整 WW 轨迹，并扩展到更完整数据。",
    ]
    write_text(dirs["summaries"] / "00_overall_summary.md", overall)

    summary_map = {
        "01_frozen_trajectory_diagnostic.md": [
            "# Frozen Trajectory Diagnostic",
            "",
            "本步骤固定现有 VGG evidence 和已缓存的 Wong-Wang 读出状态，导出 trial-level 的证据、gap、target recovery 和最终选择。",
            "",
            "回答：如果中间/较低阈值状态能产生更多人类式错误，而当前最终状态仍过于正确，则支持 readout/stopping 是主要瓶颈；如果所有状态都缺少一致错误，则证据或 WW 动力学已经过于干净。",
        ],
        "02_readout_time_sweep_summary.md": [
            "# Readout-Time Sweep Summary",
            "",
            f"最佳候选：{best_line(readout_best)}",
            "",
            "本步骤比较 final-state、fixed-time、gap-threshold、collapsing-bound、time+gap stochastic stopping 和 urgency-gated stopping。",
        ],
        "03_stopping_choice_reliability_summary.md": [
            "# Stopping Choice Reliability Summary",
            "",
            f"最佳候选：{best_line(choice_best)}",
            "",
            "本步骤把 time+gap choice noise 表达为 choice reliability。若改善只来自整体正确率下降，并伴随冲突错误过高，会被硬约束标记为失败。",
        ],
        "04_evidence_schedule_summary.md": [
            "# Evidence Schedule Summary",
            "",
            f"最佳候选：{best_line(evidence_best)}",
            "",
            "本步骤拆分 target amplification、flanker suppression 和 delayed target recovery。当前实现是不重训 VGG 的映射层代理调制，用于筛选下一轮值得完整重跑 WW 的机制。",
        ],
        "05_age_restricted_mechanism_summary.md": [
            "# Age-Restricted Mechanism Summary",
            "",
            f"最佳候选：{best_line(age_best)}",
            "",
            "本步骤限制年龄差异来源，只比较 t0、stopping caution、evidence separation、choice reliability 及少数组合。A7 只作为上限，不作为主解释。",
        ],
        "06_best_model_interpretation.md": [
            "# Best Model Interpretation",
            "",
            "不要把最佳模型写成“early stopping improves the model”。更稳妥的表述是：读出可能过度依赖稳定后的状态；time/gap/urgency-dependent readout 提供了一种 premature commitment 的检验方式。",
        ],
        "07_failed_models_diagnostic.md": [
            "# Failed Models Diagnostic",
            "",
            "所有候选都保留 `failure_reason`。重点看这些标签：over-idealized、no natural congruent errors、RT too narrow、CAF failed、error pattern failed、excessive conflict errors。",
        ],
    }
    for name, lines in summary_map.items():
        write_text(dirs["summaries"] / name, lines)


def validate_outputs(dirs: Dict[str, Path]) -> None:
    required_csv = [
        "frozen_trajectory_trial_level.csv",
        "frozen_trajectory_summary.csv",
        "readout_time_sweep_all_candidates.csv",
        "readout_time_sweep_best_models.csv",
        "stopping_choice_reliability_results.csv",
        "stopping_choice_reliability_best_models.csv",
        "evidence_schedule_results.csv",
        "evidence_schedule_best_models.csv",
        "age_restricted_mechanism_results.csv",
        "age_restricted_best_models.csv",
    ]
    required_summary = [
        "00_overall_summary.md",
        "01_frozen_trajectory_diagnostic.md",
        "02_readout_time_sweep_summary.md",
        "03_stopping_choice_reliability_summary.md",
        "04_evidence_schedule_summary.md",
        "05_age_restricted_mechanism_summary.md",
        "06_best_model_interpretation.md",
        "07_failed_models_diagnostic.md",
    ]
    missing = []
    for name in required_csv:
        path = dirs["metrics"] / name
        if not path.exists() or path.stat().st_size == 0:
            missing.append(str(path))
        else:
            df = pd.read_csv(path)
            if name != "frozen_trajectory_trial_level.csv":
                needed = {"failure_reason"} if "best" in name or "candidates" in name or "results" in name else set()
                if not needed.issubset(df.columns):
                    missing.append(f"{path} missing columns {needed - set(df.columns)}")
    for name in required_summary:
        path = dirs["summaries"] / name
        if not path.exists() or path.stat().st_size == 0:
            missing.append(str(path))
    trial_path = dirs["metrics"] / "frozen_trajectory_trial_level.csv"
    if trial_path.exists() and len(pd.read_csv(trial_path, nrows=10)) == 0:
        missing.append(f"{trial_path} has no rows")
    if missing:
        raise RuntimeError("Validation failed:\n" + "\n".join(missing))


def main() -> None:
    parser = argparse.ArgumentParser(description="Premature readout / evidence schedule optimization unified runner.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a fast small-subset version and validate all outputs.")
    parser.add_argument("--max-trials", type=int, default=None, help="Optional max trial count for debugging.")
    parser.add_argument("--output-dir", type=str, default=str(OUT_DIR), help="Output directory.")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = PROJECT_ROOT / out_root
    dirs = ensure_dirs(out_root)
    max_trials = args.max_trials if args.max_trials is not None else (400 if args.smoke_test else None)

    log = [
        "Premature readout / evidence schedule optimization",
        f"project_root={PROJECT_ROOT}",
        f"base_dir={BASE_DIR}",
        f"output_dir={out_root}",
        f"smoke_test={args.smoke_test}",
        f"max_trials={max_trials}",
    ]

    data = load_inputs(max_trials=max_trials)
    frozen = attach_evidence(data["frozen"], data["evidence"])  # type: ignore[arg-type]
    threshold = data["threshold"]  # type: ignore[assignment]
    traj = make_threshold_trajectories(frozen, threshold)  # type: ignore[arg-type]

    frozen_summary = run_frozen_diagnostic(frozen, dirs)

    readout_metrics, readout_best, readout_trials = experiment_readout_sweep(frozen, traj, args.smoke_test)
    readout_metrics.to_csv(dirs["metrics"] / "readout_time_sweep_all_candidates.csv", index=False)
    readout_best.to_csv(dirs["metrics"] / "readout_time_sweep_best_models.csv", index=False)
    pd.concat(readout_trials, ignore_index=True).to_csv(dirs["metrics"] / "readout_time_sweep_trial_level_all_candidates.csv", index=False)

    choice_metrics, choice_best, choice_trials = experiment_choice_reliability(frozen, traj, readout_best, args.smoke_test)
    choice_metrics.to_csv(dirs["metrics"] / "stopping_choice_reliability_results.csv", index=False)
    choice_best.to_csv(dirs["metrics"] / "stopping_choice_reliability_best_models.csv", index=False)
    pd.concat(choice_trials, ignore_index=True).to_csv(dirs["metrics"] / "stopping_choice_reliability_trial_level_all_candidates.csv", index=False)

    evidence_metrics, evidence_best, evidence_trials = experiment_evidence_schedule(frozen, traj, choice_best, args.smoke_test)
    evidence_metrics.to_csv(dirs["metrics"] / "evidence_schedule_results.csv", index=False)
    evidence_best.to_csv(dirs["metrics"] / "evidence_schedule_best_models.csv", index=False)
    pd.concat(evidence_trials, ignore_index=True).to_csv(dirs["metrics"] / "evidence_schedule_trial_level_all_candidates.csv", index=False)

    age_metrics, age_best, age_trials = experiment_age_restricted(frozen, traj, evidence_best)
    age_metrics.to_csv(dirs["metrics"] / "age_restricted_mechanism_results.csv", index=False)
    age_best.to_csv(dirs["metrics"] / "age_restricted_best_models.csv", index=False)
    pd.concat(age_trials, ignore_index=True).to_csv(dirs["metrics"] / "age_restricted_trial_level_all_candidates.csv", index=False)

    best_trials = {
        "readout": readout_trials[0] if readout_best.empty else pd.concat(readout_trials, ignore_index=True).query("model_id == @readout_best.iloc[0].model_id"),
        "choice": pd.concat(choice_trials, ignore_index=True).query("model_id == @choice_best.iloc[0].model_id") if not choice_best.empty and choice_trials else pd.DataFrame(),
        "evidence": pd.concat(evidence_trials, ignore_index=True).query("model_id == @evidence_best.iloc[0].model_id") if not evidence_best.empty else pd.DataFrame(),
        "age": pd.concat(age_trials, ignore_index=True).query("model_id == @age_best.iloc[0].model_id") if not age_best.empty else pd.DataFrame(),
    }
    save_figures(
        dirs,
        frozen_summary,
        {"readout": readout_metrics, "choice": choice_metrics, "evidence": evidence_metrics, "age": age_metrics},
        best_trials,
    )
    write_summaries(
        dirs,
        {
            "readout_best": readout_best,
            "choice_best": choice_best,
            "evidence_best": evidence_best,
            "age_best": age_best,
        },
        args.smoke_test,
    )
    validate_outputs(dirs)

    log.extend(
        [
            f"n_frozen_trials={len(frozen)}",
            f"n_readout_candidates={len(readout_metrics)}",
            f"n_choice_candidates={len(choice_metrics)}",
            f"n_evidence_candidates={len(evidence_metrics)}",
            f"n_age_candidates={len(age_metrics)}",
            "validation=passed",
        ]
    )
    write_text(dirs["logs"] / "run_log.txt", log)


if __name__ == "__main__":
    main()
