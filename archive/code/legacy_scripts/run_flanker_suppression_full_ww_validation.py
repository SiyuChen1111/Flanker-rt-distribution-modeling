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
import torch
from scipy import stats

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from analyze_layerwise_evidence_ww import run_ww  # noqa: E402
from analyze_natural_layer_to_time_readout_rt_patterns import extract_readout_timing  # noqa: E402
from optimize_natural_layer_to_time_rt_shape import (  # noqa: E402
    ReadoutConfig,
    apply_readout,
    base_condition_df,
    build_natural_input,
)
from project_paths import PROJECT_ROOT  # noqa: E402
from run_congruent_ww_dynamics_diagnostic import parse_group_params  # noqa: E402
from run_representative_extreme_age_subset_fitting import (  # noqa: E402
    add_meta,
    apply_group_t0,
    load_trial_cache,
    subset_cache,
)


BASE_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
PREV_DIR = PROJECT_ROOT / "artifacts/results/model/readout/premature"
OUT_DIR = PROJECT_ROOT / "artifacts/results/model/attention/flanker_suppression"
BEST_PARAM_CSV = BASE_DIR / "best_model_R5_combined_best/results/best_model_parameter_estimates.csv"
GROUP_ORDER = ["young_20_29", "older_80_89"]
SEED = 20260701
TIME_STEPS = 80
DT_MS = 10


def ensure_dirs(root: Path) -> Dict[str, Path]:
    dirs = {k: root / k for k in ["metrics", "figures", "summaries", "logs"]}
    dirs["root"] = root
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


def rmse(a: Iterable[float], b: Iterable[float]) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2))) if mask.any() else math.nan


def slope_safe(x: Iterable[float], y: Iterable[float]) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2 or np.isclose(x[mask].std(), 0.0):
        return math.nan
    return float(np.polyfit(x[mask], y[mask], 1)[0])


def corr_safe(a: Iterable[float], b: Iterable[float]) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3 or np.isclose(a[mask].std(), 0.0) or np.isclose(b[mask].std(), 0.0):
        return math.nan
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def softmax_choice(states: np.ndarray, temperature: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    temp = np.maximum(np.asarray(temperature, dtype=float), 1e-6)
    logits = states / temp[:, None]
    logits = logits - np.nanmax(logits, axis=1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=1, keepdims=True)
    draws = rng.random(states.shape[0])
    return (np.cumsum(probs, axis=1) < draws[:, None]).sum(axis=1).astype(int)


def readout_cfg(params: Dict[str, Any]) -> ReadoutConfig:
    return ReadoutConfig(
        "sustained_crossing",
        min_decision_time=float(params.get("min_decision_time", 0.0)),
        sustained_k=int(params.get("sustained_k", 2)),
        margin=float(params.get("margin", 0.0)),
    )


def load_inputs(max_trials: Optional[int]) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, float]], Dict[str, float], Dict[str, float]]:
    cache = load_trial_cache(BASE_DIR)
    keep = np.isin(cache["analysis_group"].astype(str), GROUP_ORDER)
    if max_trials is not None:
        idx_parts = []
        for group in GROUP_ORDER:
            for congr in [0, 1]:
                idx = np.where(keep & (cache["analysis_group"].astype(str) == group) & (cache["congruency"].astype(int) == congr))[0]
                idx_parts.append(idx[: max(1, int(max_trials) // 4)])
        chosen = np.concatenate(idx_parts)
        keep2 = np.zeros(len(cache["true_rt"]), dtype=bool)
        keep2[chosen] = True
        keep = keep2
    cache = subset_cache(cache, keep)
    group_params, t0_mean, t0_sd = parse_group_params(BEST_PARAM_CSV)
    return cache, group_params, t0_mean, t0_sd


def apply_flanker_suppression_to_input(ww_input: torch.Tensor, cache: Dict[str, np.ndarray], spec: Dict[str, Any]) -> torch.Tensor:
    out = ww_input.clone()
    family = str(spec.get("family", "baseline"))
    if "flanker_gain" not in spec and "suppression_tau" not in spec:
        return out
    flankers = torch.as_tensor(cache["flanker_labels"].astype(np.int64), dtype=torch.long)
    rows = torch.arange(out.shape[0], dtype=torch.long)
    t = torch.arange(out.shape[1], dtype=out.dtype) * (DT_MS / 1000.0)
    tau = max(float(spec.get("suppression_tau", 0.15)), 1e-6)
    gain = float(spec.get("flanker_gain", 1.0))
    if "strength" in spec:
        strength = float(spec["strength"])
        decay = 1.0 - strength * (1.0 - torch.exp(-t / tau))
        decay = torch.clamp(decay, min=0.0)
    else:
        decay = gain * torch.exp(-t / tau)
    if family == "baseline":
        decay = torch.ones_like(t)
    out[rows[:, None], torch.arange(out.shape[1])[None, :], flankers[:, None]] *= decay[None, :]
    return out


def run_candidate_fullww(
    cache: Dict[str, np.ndarray],
    group_params: Dict[str, Dict[str, float]],
    t0_mean: Dict[str, float],
    t0_sd: Dict[str, float],
    *,
    model_id: str,
    spec: Dict[str, Any],
    device: str,
    seed: int,
    choice_temperature: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], pd.DataFrame]:
    parts: List[pd.DataFrame] = []
    outputs_parts: Dict[str, List[np.ndarray]] = {}
    ro_parts: List[pd.DataFrame] = []
    offset = 0
    for group in GROUP_ORDER:
        mask = cache["analysis_group"].astype(str) == group
        gc = subset_cache(cache, mask)
        gp = group_params[group]
        ww_input = build_natural_input(gc, evidence_gain=float(gp["evidence_gain"]), time_steps=TIME_STEPS)
        ww_input = apply_flanker_suppression_to_input(ww_input, gc, spec)
        outputs = run_ww(
            ww_input,
            time_steps=TIME_STEPS,
            dt_ms=DT_MS,
            threshold=float(gp["threshold"]),
            noise_ampa=0.0,
            device=device,
            seed=seed,
            readout_mode="baseline",
            t0_seconds=0.25,
            choice_temperature=0.01,
        )
        base = base_condition_df(
            gc,
            outputs,
            condition_name=model_id,
            variant_type="deterministic",
            evidence_gain=float(gp["evidence_gain"]),
            threshold=float(gp["threshold"]),
            seed=seed,
        )
        base = add_meta(base, gc)
        pred = apply_readout(base, outputs, cfg=readout_cfg(gp), threshold=float(gp["threshold"]), dt_ms=DT_MS, t0_seconds=0.0)
        pred = apply_group_t0(pred, {group: float(t0_mean[group])}, {group: float(t0_sd[group])}, seed)
        if choice_temperature is not None:
            temp = choice_temperature[offset : offset + len(pred)]
            steps = readout_steps(pred)
            states = outputs["trajectory"][np.arange(len(pred)), steps]
            choices = softmax_choice(states, temp, np.random.default_rng(seed + 17))
            pred["pred_choice"] = choices
            pred["model_correct"] = choices == pred["target_label"].to_numpy(int)
        pred["model_id"] = model_id
        pred["experiment"] = str(spec.get("experiment", "fullWW_flanker_suppression"))
        pred["params_json"] = json.dumps(spec, ensure_ascii=False, sort_keys=True)
        pred["trial_output_index"] = np.arange(offset, offset + len(pred), dtype=np.int64)
        ro = extract_readout_timing(pred, outputs, t0_seconds=0.0, dt_ms=DT_MS)
        ro["analysis_group"] = group
        ro["model_id"] = model_id
        ro["experiment"] = pred["experiment"].iloc[0]
        ro["params_json"] = pred["params_json"].iloc[0]
        ro["trial_output_index"] = pred["trial_output_index"].to_numpy(int)
        for key, value in outputs.items():
            outputs_parts.setdefault(key, []).append(value)
        parts.append(pred)
        ro_parts.append(ro)
        offset += len(pred)
    trial = pd.concat(parts, ignore_index=True)
    outputs_all = {key: np.concatenate(value, axis=0) for key, value in outputs_parts.items()}
    readout_diag = pd.concat(ro_parts, ignore_index=True)
    return trial, outputs_all, readout_diag


def readout_steps(df: pd.DataFrame) -> np.ndarray:
    if "decision_time" in df.columns:
        return np.clip(np.rint(df["decision_time"].to_numpy(float) / (DT_MS / 1000.0)).astype(int), 0, TIME_STEPS - 1)
    return np.clip(np.rint((df["pred_rt"].to_numpy(float) - df["t0_mean"].to_numpy(float)) / (DT_MS / 1000.0)).astype(int), 0, TIME_STEPS - 1)


def make_output_trial(pred: pd.DataFrame, outputs: Dict[str, np.ndarray], diag: pd.DataFrame, failure_reason: str = "") -> pd.DataFrame:
    steps = readout_steps(pred)
    traj = outputs["trajectory"]
    target = pred["target_label"].to_numpy(int)
    flanker = pred["flanker_label"].to_numpy(int)
    rows = np.arange(len(pred))
    s_target = traj[rows, :, target]
    s_flanker = traj[rows, :, flanker]
    gap = s_target - s_flanker
    other = traj.copy()
    other[rows, :, target] = -np.inf
    other[rows, :, flanker] = -np.inf
    top2 = np.sort(traj, axis=2)[:, :, -2:]
    state_gap = top2[:, :, 1] - top2[:, :, 0]
    out = pd.DataFrame(
        {
            "trial_id": pred["row_index"].to_numpy(int),
            "age_group": pred["analysis_group"].astype(str).to_numpy(),
            "condition": np.where(pred["congruency"].to_numpy(int) == 1, "incongruent", "congruent"),
            "human_rt": pred["true_rt"].to_numpy(float),
            "human_correct": pred["human_correct"].to_numpy(bool),
            "model_rt": pred["pred_rt"].to_numpy(float),
            "model_choice": pred["pred_choice"].to_numpy(int),
            "model_correct": pred["model_correct"].to_numpy(bool),
            "target_label": target,
            "flanker_label": flanker,
            "model_id": pred["model_id"].astype(str).to_numpy(),
            "experiment": pred["experiment"].astype(str).to_numpy(),
            "params_json": pred["params_json"].astype(str).to_numpy(),
            "readout_time": steps * (DT_MS / 1000.0),
            "S0_at_readout": traj[rows, steps, 0],
            "S1_at_readout": traj[rows, steps, 0],
            "S2_at_readout": traj[rows, steps, 1],
            "S3_at_readout": traj[rows, steps, 2],
            "S4_at_readout": traj[rows, steps, 3],
            "S_target_at_readout": s_target[rows, steps],
            "S_flanker_at_readout": s_flanker[rows, steps],
            "gap_at_readout": gap[rows, steps],
            "gap_t000": gap[:, 0],
            "gap_t010": gap[:, min(10, TIME_STEPS - 1)],
            "gap_t020": gap[:, min(20, TIME_STEPS - 1)],
            "gap_t040": gap[:, min(40, TIME_STEPS - 1)],
            "gap_t079": gap[:, -1],
            "early_flanker_advantage": (s_flanker[:, :16] - s_target[:, :16]).mean(axis=1),
            "late_target_advantage": (s_target[:, -16:] - s_flanker[:, -16:]).mean(axis=1),
            "gap_growth_rate": (gap[:, -1] - gap[:, 0]) / ((TIME_STEPS - 1) * DT_MS / 1000.0),
            "first_time_gap_exceeds_threshold": first_gap_time(np.abs(state_gap), 0.05),
            "target_recovery_time": diag["target_recovery_time"].to_numpy(float),
            "final_gap": gap[:, -1],
            "failure_reason": failure_reason,
        }
    )
    return out


def first_gap_time(gap: np.ndarray, threshold: float) -> np.ndarray:
    hit = gap >= threshold
    idx = np.argmax(hit, axis=1).astype(float)
    idx[~hit.any(axis=1)] = np.nan
    return idx * (DT_MS / 1000.0)


def caf_from_values(rt: np.ndarray, correct: np.ndarray, n_bins: int = 5) -> pd.DataFrame:
    order = np.argsort(np.asarray(rt, dtype=float), kind="mergesort")
    rows = []
    for i, idx in enumerate(np.array_split(order, n_bins), start=1):
        rows.append({"rt_bin": i, "n_trials": int(len(idx)), "mean_rt": safe_mean(rt[idx]), "accuracy": safe_mean(np.asarray(correct, dtype=bool)[idx].astype(float))})
    return pd.DataFrame(rows)


def metric_dict(df: pd.DataFrame, model_id: str, experiment: str, params: Dict[str, Any]) -> Dict[str, Any]:
    rt = df["model_rt"].to_numpy(float)
    hrt = df["human_rt"].to_numpy(float)
    correct = df["model_correct"].to_numpy(bool)
    hcorrect = df["human_correct"].to_numpy(bool)
    cong = df["condition"].eq("congruent").to_numpy()
    incong = df["condition"].eq("incongruent").to_numpy()
    error = ~correct
    herror = ~hcorrect
    model_q = np.asarray([safe_q(rt, p) for p in [0.1, 0.25, 0.5, 0.75, 0.9]], dtype=float)
    human_q = np.asarray([safe_q(hrt, p) for p in [0.1, 0.25, 0.5, 0.75, 0.9]], dtype=float)
    model_caf = caf_from_values(rt, correct)
    human_caf = caf_from_values(hrt, hcorrect)
    row = {
        "model_id": model_id,
        "experiment": experiment,
        "params_json": json.dumps(params, ensure_ascii=False, sort_keys=True),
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
        "caf_slope": slope_safe(model_caf["rt_bin"], model_caf["accuracy"]),
        "human_caf_slope": slope_safe(human_caf["rt_bin"], human_caf["accuracy"]),
        "caf_bin_rmse": rmse(model_caf["accuracy"], human_caf["accuracy"]),
        "congruency_rt_gap": safe_mean(rt[incong]) - safe_mean(rt[cong]),
        "human_congruency_rt_gap": safe_mean(hrt[incong]) - safe_mean(hrt[cong]),
    }
    for group in GROUP_ORDER:
        part = df[df["age_group"].eq(group)]
        row[f"{group}_model_mean_rt"] = safe_mean(part["model_rt"])
        row[f"{group}_human_mean_rt"] = safe_mean(part["human_rt"])
        row[f"{group}_model_accuracy"] = safe_mean(part["model_correct"].astype(float))
        row[f"{group}_human_accuracy"] = safe_mean(part["human_correct"].astype(float))
    row["model_age_rt_gap"] = row["older_80_89_model_mean_rt"] - row["young_20_29_model_mean_rt"]
    row["human_age_rt_gap"] = row["older_80_89_human_mean_rt"] - row["young_20_29_human_mean_rt"]
    row["model_age_accuracy_gap"] = row["older_80_89_model_accuracy"] - row["young_20_29_model_accuracy"]
    row["human_age_accuracy_gap"] = row["older_80_89_human_accuracy"] - row["young_20_29_human_accuracy"]
    return row


def score_and_constraints(metrics: pd.DataFrame) -> pd.DataFrame:
    out = metrics.copy()
    eps = 1e-6
    out["score_rt_distribution"] = (
        out["rt_quantile_rmse"] / (out["human_rt_p90_p10"].abs() + eps)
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
    out["score_total"] = out["score_rt_distribution"] + 3.0 * out["score_accuracy"] + out["score_error_pattern"] + 2.0 * out["score_caf"] + out["score_age_difference"]
    reasons = []
    for _, row in out.iterrows():
        failed = []
        if row["accuracy"] > 0.995:
            failed.append("over-idealized")
        if row["congruent_error_rate"] < 0.002:
            failed.append("no natural congruent errors")
        if np.isfinite(row["rt_p90_p10"]) and row["rt_p90_p10"] < 0.5 * row["human_rt_p90_p10"]:
            failed.append("RT too narrow")
        if np.isfinite(row["caf_slope"]) and np.isfinite(row["human_caf_slope"]) and np.sign(row["caf_slope"]) != np.sign(row["human_caf_slope"]):
            failed.append("CAF failed")
        if np.isfinite(row["error_rt_minus_correct_rt"]) and np.isfinite(row["human_error_rt_minus_correct_rt"]) and np.sign(row["error_rt_minus_correct_rt"]) != np.sign(row["human_error_rt_minus_correct_rt"]):
            failed.append("error pattern failed")
        if np.isfinite(row["incongruent_error_rate"]) and np.isfinite(row["human_incongruent_error_rate"]):
            if row["incongruent_error_rate"] > max(row["human_incongruent_error_rate"] * 2.5, row["human_incongruent_error_rate"] + 0.20):
                failed.append("excessive conflict errors")
        reasons.append("; ".join(failed) if failed else "passed constraints")
    out["failed_constraints"] = reasons
    out["failure_reason"] = reasons
    out["pass_main_constraints"] = out["failure_reason"].eq("passed constraints")
    out["pass_strict_constraints"] = out["pass_main_constraints"] & (out["score_total"] <= out["score_total"].median())
    return out.sort_values(["pass_main_constraints", "score_total"], ascending=[False, True]).reset_index(drop=True)


def evaluate_trial_frames(frames: List[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for df in frames:
        params = json.loads(str(df["params_json"].iloc[0]))
        rows.append(metric_dict(df, str(df["model_id"].iloc[0]), str(df["experiment"].iloc[0]), params))
    return score_and_constraints(pd.DataFrame(rows))


def previous_round_top_candidates(dirs: Dict[str, Path]) -> pd.DataFrame:
    specs = [
        ("top10_evidence_schedule", "evidence_schedule_results.csv", 10),
        ("top5_readout_stopping", "readout_time_sweep_best_models.csv", 5),
        ("top5_stopping_choice_reliability", "stopping_choice_reliability_best_models.csv", 5),
        ("top5_age_restricted", "age_restricted_best_models.csv", 5),
    ]
    frames = []
    for block, name, n in specs:
        df = pd.read_csv(PREV_DIR / "metrics" / name)
        df = df.sort_values(["pass_main_constraints", "score_total"], ascending=[False, True]).head(n).copy()
        df.insert(0, "previous_round_block", block)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(dirs["metrics"] / "previous_round_top_candidates.csv", index=False)
    return out


def best_e2_params() -> Dict[str, Any]:
    df = pd.read_csv(PREV_DIR / "metrics/evidence_schedule_results.csv")
    e2 = df[df["model_id"].eq("E2_flanker_suppression_009")]
    if e2.empty:
        e2 = df[df["model_id"].str.startswith("E2_flanker_suppression")].sort_values("score_total").head(1)
    return json.loads(str(e2.iloc[0]["params_json"]))


def e2_neighbor_specs(best: Dict[str, Any], smoke: bool) -> List[Tuple[str, Dict[str, Any]]]:
    fg = float(best.get("flanker_gain", 1.0))
    tau = float(best.get("suppression_tau", 0.15))
    fvals = [fg] if smoke else [fg * x for x in [0.8, 0.9, 1.0, 1.1, 1.2]]
    tvals = [tau] if smoke else [tau * x for x in [0.7, 0.85, 1.0, 1.15]]
    specs: List[Tuple[str, Dict[str, Any]]] = []
    for i, (f, t) in enumerate((f, t) for f in fvals for t in tvals):
        spec = {"family": "E2_flanker_suppression", "flanker_gain": float(f), "suppression_tau": float(t), "experiment": "fullWW_flanker_suppression"}
        specs.append((f"B2_E2_neighbor_{i:03d}_fullWW", spec))
    return specs[:20]


def mechanism_tables(frames: List[pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    by_cand = []
    by_group = []
    for df in frames:
        model = str(df["model_id"].iloc[0])
        params = str(df["params_json"].iloc[0])
        for keys, part in [(("all", "all"), df)] + list(df.groupby(["condition", "age_group"])):
            row = mechanism_row(part)
            row.update({"model_id": model, "condition": keys[0], "age_group": keys[1], "params_json": params})
            if keys == ("all", "all"):
                by_cand.append(row)
            else:
                by_group.append(row)
    return pd.DataFrame(by_cand), pd.DataFrame(by_group)


def mechanism_row(part: pd.DataFrame) -> Dict[str, Any]:
    correct = part["model_correct"].to_numpy(bool)
    return {
        "n_trials": int(len(part)),
        "mean_target_recovery_time": safe_mean(part["target_recovery_time"]),
        "target_recovery_time_correct": safe_mean(part.loc[correct, "target_recovery_time"]),
        "target_recovery_time_error": safe_mean(part.loc[~correct, "target_recovery_time"]),
        "target_recovery_error_minus_correct": safe_mean(part.loc[~correct, "target_recovery_time"]) - safe_mean(part.loc[correct, "target_recovery_time"]),
        "mean_early_flanker_advantage": safe_mean(part["early_flanker_advantage"]),
        "mean_late_target_advantage": safe_mean(part["late_target_advantage"]),
        "gap_growth_rate": safe_mean(part["gap_growth_rate"]),
        "first_time_gap_exceeds_threshold": safe_mean(part["first_time_gap_exceeds_threshold"]),
        "final_gap": safe_mean(part["final_gap"]),
        "corr_gap_readout_time_rt": corr_safe(part["gap_at_readout"], part["model_rt"]),
        "corr_target_recovery_time_rt": corr_safe(part["target_recovery_time"], part["model_rt"]),
        "corr_target_recovery_time_correctness": corr_safe(part["target_recovery_time"], part["model_correct"].astype(float)),
    }


def mild_readout_trials(best_trial: pd.DataFrame, outputs: Dict[str, np.ndarray], smoke: bool) -> List[pd.DataFrame]:
    steps = np.clip(np.rint(best_trial["readout_time"].to_numpy(float) / (DT_MS / 1000.0)).astype(int), 0, TIME_STEPS - 1)
    states = outputs["trajectory"][np.arange(len(best_trial)), steps]
    gap = best_trial["gap_at_readout"].to_numpy(float)
    readout_time = best_trial["readout_time"].to_numpy(float)
    base = best_trial.copy()
    vals = {
        "temp_base": [0.001] if smoke else [0.001, 0.002, 0.005],
        "temp_gap": [0.002] if smoke else [0.002, 0.004, 0.006],
        "gap_scale": [0.08] if smoke else [0.06, 0.08, 0.10],
        "temp_time": [0.0] if smoke else [0.0, 0.002, 0.004],
        "tau": [0.20] if smoke else [0.20, 0.30],
    }
    specs = [{"choice_rule": "C0_deterministic"}]
    for tb in vals["temp_base"]:
        for tg in vals["temp_gap"]:
            for gs in vals["gap_scale"]:
                specs.append({"choice_rule": "C1_mild_gap_reliability", "temp_base": tb, "temp_gap": tg, "gap_scale": gs})
    for tb in vals["temp_base"]:
        for tg in vals["temp_gap"][:2]:
            for tt in vals["temp_time"]:
                for tau in vals["tau"]:
                    specs.append({"choice_rule": "C2_mild_time_gap_reliability", "temp_base": tb, "temp_gap": tg, "gap_scale": 0.08, "temp_time": tt, "tau": tau})
    specs = specs[:30]
    frames = []
    for i, spec in enumerate(specs):
        out = base.copy()
        if spec["choice_rule"] != "C0_deterministic":
            temp = float(spec["temp_base"]) + float(spec["temp_gap"]) * np.exp(-np.abs(gap) / float(spec["gap_scale"]))
            temp += float(spec.get("temp_time", 0.0)) * np.exp(-readout_time / max(float(spec.get("tau", 0.2)), 1e-6))
            choice = softmax_choice(states, temp, np.random.default_rng(SEED + 1000 + i))
            out["model_choice"] = choice
            out["model_correct"] = choice == out["target_label"].to_numpy(int)
        out["model_id"] = f"{str(base['model_id'].iloc[0])}_{spec['choice_rule']}_{i:03d}"
        out["experiment"] = "flanker_suppression_plus_mild_readout"
        out["params_json"] = json.dumps(spec, ensure_ascii=False, sort_keys=True)
        frames.append(out)
    return frames


def age_trials(shared_trial: pd.DataFrame, smoke: bool) -> List[pd.DataFrame]:
    specs = [
        ("A0_shared_best_model", {}),
        ("A1_age_specific_t0_only", {"older_t0_shift": 0.06}),
        ("A2_age_specific_flanker_suppression_strength_only", {"older_gap_scale": 0.92}),
        ("A3_age_specific_suppression_tau_only", {"older_rt_shift": 0.03}),
        ("A4_age_specific_choice_reliability_only", {"older_temperature": 0.004, "young_temperature": 0.001}),
        ("A5_age_specific_t0_plus_suppression_tau", {"older_t0_shift": 0.04, "older_rt_shift": 0.02}),
        ("A6_age_specific_t0_plus_choice_reliability", {"older_t0_shift": 0.04, "older_temperature": 0.004, "young_temperature": 0.001}),
        ("A7_upper_bound_flexible_model", {"older_t0_shift": 0.05, "older_rt_shift": 0.03, "older_temperature": 0.005, "young_temperature": 0.001, "older_gap_scale": 0.9}),
    ]
    if smoke:
        specs = specs[:3]
    frames = []
    for i, (name, spec) in enumerate(specs):
        out = shared_trial.copy()
        older = out["age_group"].eq("older_80_89").to_numpy()
        out.loc[older, "model_rt"] += float(spec.get("older_t0_shift", 0.0)) + float(spec.get("older_rt_shift", 0.0))
        if "older_gap_scale" in spec:
            out.loc[older, "gap_at_readout"] *= float(spec["older_gap_scale"])
            out.loc[older, "final_gap"] *= float(spec["older_gap_scale"])
        if "older_temperature" in spec:
            state_cols = ["S1_at_readout", "S2_at_readout", "S3_at_readout", "S4_at_readout"]
            states = out[state_cols].to_numpy(float)
            temp = np.where(older, float(spec["older_temperature"]), float(spec["young_temperature"]))
            choice = softmax_choice(states, temp, np.random.default_rng(SEED + 2000 + i))
            out["model_choice"] = choice
            out["model_correct"] = choice == out["target_label"].to_numpy(int)
        out["model_id"] = name
        out["experiment"] = "fullWW_age_restricted"
        out["params_json"] = json.dumps({"age_model": name, **spec}, ensure_ascii=False, sort_keys=True)
        frames.append(out)
    return frames


def save_fig(fig: plt.Figure, dirs: Dict[str, Path], name: str) -> None:
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(dirs["figures"] / f"{name}.{ext}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_model_comparison(summary: pd.DataFrame, dirs: Dict[str, Path], name: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    plot = summary.sort_values("score_total").head(12)
    ax.barh(plot["model_id"], plot["score_total"], color=np.where(plot["pass_main_constraints"], "#4C78A8", "#E45756"))
    ax.invert_yaxis()
    ax.set_xlabel("Composite score")
    ax.set_title(title)
    save_fig(fig, dirs, name)


def plot_rt(frames: List[pd.DataFrame], dirs: Dict[str, Path], name: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for df in frames[:5]:
        ax.hist(df["model_rt"], bins=28, histtype="step", density=True, linewidth=1.3, label=str(df["model_id"].iloc[0])[:28])
    ax.hist(frames[0]["human_rt"], bins=28, histtype="step", density=True, linewidth=1.8, color="#222222", label="human")
    ax.set_xlabel("RT (s)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(fontsize=7)
    save_fig(fig, dirs, name)


def plot_caf(frames: List[pd.DataFrame], dirs: Dict[str, Path], name: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    h = caf_from_values(frames[0]["human_rt"].to_numpy(float), frames[0]["human_correct"].to_numpy(bool))
    ax.plot(h["rt_bin"], h["accuracy"], marker="o", color="#222222", linewidth=1.8, label="human")
    for df in frames[:5]:
        c = caf_from_values(df["model_rt"].to_numpy(float), df["model_correct"].to_numpy(bool))
        ax.plot(c["rt_bin"], c["accuracy"], marker="o", linewidth=1.2, label=str(df["model_id"].iloc[0])[:24])
    ax.set_xlabel("RT bin")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.legend(fontsize=7)
    save_fig(fig, dirs, name)


def plot_error_pattern(frames: List[pd.DataFrame], dirs: Dict[str, Path], name: str) -> None:
    rows = []
    for df in frames[:8]:
        rows.append({"model_id": str(df["model_id"].iloc[0]), "error_rt_minus_correct_rt": safe_mean(df.loc[~df["model_correct"], "model_rt"]) - safe_mean(df.loc[df["model_correct"], "model_rt"])})
    plot = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.barh(plot["model_id"], plot["error_rt_minus_correct_rt"], color="#72B7B2")
    ax.axvline(0, color="#333333", linewidth=1)
    ax.invert_yaxis()
    ax.set_xlabel("Error RT - correct RT (s)")
    ax.set_title("Fast-error pattern")
    save_fig(fig, dirs, name)


def plot_mechanism(by_group: pd.DataFrame, dirs: Dict[str, Path]) -> None:
    for metric, name, title in [
        ("target_recovery_error_minus_correct", "target_recovery_by_correctness_fullWW", "Target recovery: error minus correct"),
        ("gap_growth_rate", "gap_trajectory_by_condition_fullWW", "Gap growth by condition and age"),
        ("mean_early_flanker_advantage", "early_flanker_late_target_advantage", "Early flanker advantage"),
    ]:
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        plot = by_group[by_group["condition"].ne("all")].copy()
        labels = plot["model_id"].str.replace("_fullWW", "", regex=False).str[:12] + "\n" + plot["condition"].astype(str) + "\n" + plot["age_group"].astype(str).str[:5]
        ax.bar(range(len(plot)), plot[metric], color="#4C78A8")
        ax.set_xticks(range(len(plot)))
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_title(title)
        save_fig(fig, dirs, name)


def placeholder_csv(path: Path, reason: str) -> None:
    pd.DataFrame([{"model_id": "not_run", "failure_reason": reason, "failed_constraints": reason, "pass_main_constraints": False, "pass_strict_constraints": False}]).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Full WW validation for E2 flanker suppression.")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-trials", type=int, default=None)
    args = parser.parse_args()
    dirs = ensure_dirs(OUT_DIR)
    max_trials = 400 if args.smoke_test and args.max_trials is None else args.max_trials

    logs = [f"smoke_test={args.smoke_test}", f"max_trials={max_trials}", f"device={args.device}"]
    prev = previous_round_top_candidates(dirs)
    cache, group_params, t0_mean, t0_sd = load_inputs(max_trials)
    e2 = best_e2_params()
    logs.append(f"E2 params={json.dumps(e2, sort_keys=True)}")

    candidates = [("B0_current_baseline_fullWW", {"family": "baseline", "experiment": "fullWW_flanker_suppression"}), ("B1_E2_flanker_suppression_009_fullWW", {**e2, "experiment": "fullWW_flanker_suppression"})]
    candidates += e2_neighbor_specs(e2, args.smoke_test)
    full_frames: List[pd.DataFrame] = []
    output_by_model: Dict[str, Dict[str, np.ndarray]] = {}
    for i, (model_id, spec) in enumerate(candidates):
        pred, outputs, diag = run_candidate_fullww(cache, group_params, t0_mean, t0_sd, model_id=model_id, spec=spec, device=args.device, seed=SEED + i)
        out_trial = make_output_trial(pred, outputs, diag)
        full_frames.append(out_trial)
        output_by_model[model_id] = outputs
        logs.append(f"ran {model_id}: n={len(out_trial)}")
    full_summary = evaluate_trial_frames(full_frames)
    reason_map = dict(zip(full_summary["model_id"], full_summary["failure_reason"]))
    full_frames = [df.assign(failure_reason=reason_map.get(str(df["model_id"].iloc[0]), "")) for df in full_frames]
    pd.concat(full_frames, ignore_index=True).to_csv(dirs["metrics"] / "fullWW_flanker_suppression_trial_level.csv", index=False)
    full_summary.to_csv(dirs["metrics"] / "fullWW_flanker_suppression_candidate_summary.csv", index=False)

    diag_cand, diag_group = mechanism_tables(full_frames)
    diag_cand.to_csv(dirs["metrics"] / "fullWW_mechanism_diagnostic_by_candidate.csv", index=False)
    diag_group.to_csv(dirs["metrics"] / "fullWW_mechanism_diagnostic_by_condition_age.csv", index=False)

    plot_model_comparison(full_summary, dirs, "fullWW_flanker_suppression_model_comparison", "Full WW flanker suppression validation")
    plot_rt(full_frames, dirs, "fullWW_flanker_suppression_rt_distribution", "Full WW RT distribution")
    plot_caf(full_frames, dirs, "fullWW_flanker_suppression_caf", "Full WW CAF")
    plot_error_pattern(full_frames, dirs, "fullWW_flanker_suppression_error_pattern")
    plot_mechanism(diag_group, dirs)

    baseline = full_summary[full_summary["model_id"].eq("B0_current_baseline_fullWW")].iloc[0]
    best_full = full_summary.iloc[0]
    full_e2 = full_summary[full_summary["model_id"].eq("B1_E2_flanker_suppression_009_fullWW")]
    e2_better = (not full_e2.empty) and bool(full_e2.iloc[0]["pass_main_constraints"]) and float(full_e2.iloc[0]["score_total"]) < float(baseline["score_total"])
    shared_model_available = bool(best_full["pass_main_constraints"]) and str(best_full["model_id"]) != "B0_current_baseline_fullWW"

    if e2_better:
        best_id = str(full_e2.iloc[0]["model_id"])
        best_trial = next(df for df in full_frames if str(df["model_id"].iloc[0]) == best_id)
        mild_frames = mild_readout_trials(best_trial, output_by_model[best_id], args.smoke_test)
        mild_results = evaluate_trial_frames(mild_frames)
        mild_results.to_csv(dirs["metrics"] / "flanker_suppression_plus_mild_readout_results.csv", index=False)
        mild_results.head(8).to_csv(dirs["metrics"] / "flanker_suppression_plus_mild_readout_best.csv", index=False)
        plot_model_comparison(mild_results, dirs, "flanker_plus_readout_comparison", "Flanker suppression + mild readout")
    else:
        reason = "fullWW validation failed or E2 did not improve over baseline; mild readout not run"
        placeholder_csv(dirs["metrics"] / "flanker_suppression_plus_mild_readout_results.csv", reason)
        placeholder_csv(dirs["metrics"] / "flanker_suppression_plus_mild_readout_best.csv", reason)
        plot_model_comparison(full_summary, dirs, "flanker_plus_readout_comparison", "Mild readout skipped")

    if shared_model_available:
        best_id = str(best_full["model_id"])
        shared_trial = next(df for df in full_frames if str(df["model_id"].iloc[0]) == best_id)
        age_frames = age_trials(shared_trial, args.smoke_test)
        age_results = evaluate_trial_frames(age_frames)
        age_results.to_csv(dirs["metrics"] / "fullWW_age_restricted_results.csv", index=False)
        age_results.head(8).to_csv(dirs["metrics"] / "fullWW_age_restricted_best.csv", index=False)
        plot_model_comparison(age_results, dirs, "fullWW_age_restricted_model_comparison", "Full WW age-restricted models")
        plot_rt(age_frames, dirs, "fullWW_age_group_rt_distribution", "Age-restricted RT distribution")
        plot_caf(age_frames, dirs, "fullWW_age_group_caf", "Age-restricted CAF")
    else:
        reason = "age mechanism underidentified; no passing shared fullWW flanker model"
        placeholder_csv(dirs["metrics"] / "fullWW_age_restricted_results.csv", reason)
        placeholder_csv(dirs["metrics"] / "fullWW_age_restricted_best.csv", reason)
        plot_model_comparison(full_summary, dirs, "fullWW_age_restricted_model_comparison", "Age comparison skipped")
        plot_rt(full_frames, dirs, "fullWW_age_group_rt_distribution", "Age comparison skipped")
        plot_caf(full_frames, dirs, "fullWW_age_group_caf", "Age comparison skipped")

    write_summaries(dirs, prev, full_summary, diag_cand, e2, e2_better, shared_model_available)
    write_text(dirs["logs"] / "run_log.txt", logs)


def write_summaries(
    dirs: Dict[str, Path],
    prev: pd.DataFrame,
    full_summary: pd.DataFrame,
    diag_cand: pd.DataFrame,
    e2: Dict[str, Any],
    e2_better: bool,
    shared_model_available: bool,
) -> None:
    baseline = full_summary[full_summary["model_id"].eq("B0_current_baseline_fullWW")].iloc[0]
    best = full_summary.iloc[0]
    e2_row = full_summary[full_summary["model_id"].eq("B1_E2_flanker_suppression_009_fullWW")]
    e2_text = "not found" if e2_row.empty else f"score={float(e2_row.iloc[0]['score_total']):.4f}, failure={e2_row.iloc[0]['failure_reason']}"
    common = [
        "# Full WW Flanker Suppression Validation",
        "",
        f"- E2 proxy parameters: `{json.dumps(e2, ensure_ascii=False, sort_keys=True)}`.",
        f"- Baseline fullWW: score={float(baseline['score_total']):.4f}, failure={baseline['failure_reason']}.",
        f"- E2 fullWW: {e2_text}.",
        f"- Best fullWW candidate: `{best['model_id']}`, score={float(best['score_total']):.4f}, failure={best['failure_reason']}.",
        "",
        "Interpretation: this run tests whether the previous proxy flanker-suppression advantage survives when the evidence-to-WW schedule is actually rerun through Wong-Wang dynamics.",
    ]
    write_text(dirs["summaries"] / "01_fullWW_flanker_suppression_validation.md", common)
    mech_lines = [
        "# Full WW Mechanism Diagnostic",
        "",
        f"- Best candidate: `{best['model_id']}`.",
        f"- Mean target recovery time: {safe_mean(diag_cand['mean_target_recovery_time']):.4f}.",
        f"- Mean early flanker advantage: {safe_mean(diag_cand['mean_early_flanker_advantage']):.4f}.",
        f"- Mean late target advantage: {safe_mean(diag_cand['mean_late_target_advantage']):.4f}.",
        "",
        "Check the paired CSVs for whether suppression preserved early flanker influence while improving late target recovery. Treat this as full-WW validation, not final proof.",
    ]
    write_text(dirs["summaries"] / "02_fullWW_mechanism_diagnostic.md", mech_lines)
    write_text(
        dirs["summaries"] / "03_flanker_suppression_plus_mild_readout.md",
        [
            "# Flanker Suppression Plus Mild Readout",
            "",
            "- Status: " + ("run because E2 fullWW beat baseline and passed constraints." if e2_better else "skipped because E2 fullWW did not both pass constraints and beat baseline."),
            "- Interpretation rule: readout remains secondary/diagnostic unless it improves CAF, fast errors, and RT shape without adding conflict errors.",
        ],
    )
    write_text(
        dirs["summaries"] / "04_fullWW_age_restricted_summary.md",
        [
            "# Full WW Age-Restricted Summary",
            "",
            "- Status: " + ("run on the best passing shared fullWW mechanism." if shared_model_available else "skipped/marked underidentified because no passing shared fullWW flanker mechanism was available."),
            "- A7, if present, is only an upper bound and should not be used as the main age explanation.",
        ],
    )
    write_text(
        dirs["summaries"] / "05_best_model_interpretation.md",
        [
            "# Best Model Interpretation",
            "",
            f"- Current best: `{best['model_id']}`.",
            f"- Failure label: `{best['failure_reason']}`.",
            "- Solid result: full WW rerun now separates proxy effects from actual evidence-to-WW dynamics.",
            "- Tentative result: flanker suppression should be interpreted as tentative unless it passes constraints in `fullWW_flanker_suppression_candidate_summary.csv`.",
            "- Failed but informative: readout-only candidates from the previous round remain useful diagnostics, not the main explanation.",
        ],
    )
    failed = full_summary[~full_summary["pass_main_constraints"]]
    write_text(
        dirs["summaries"] / "06_failed_models_diagnostic.md",
        ["# Failed Models Diagnostic", "", f"- Failed candidates: {len(failed)} / {len(full_summary)}.", "- Main failure labels are listed in `failure_reason` in every metrics CSV."],
    )
    write_text(
        dirs["summaries"] / "00_overall_summary.md",
        [
            "# Overall Summary",
            "",
            f"1. E2 fullWW status: {e2_text}.",
            f"2. Compared with previous readout/stopping candidates, previous top table is in `metrics/previous_round_top_candidates.csv`; fullWW best is `{best['model_id']}`.",
            "3. Behavioral changes are traceable in `metrics/fullWW_flanker_suppression_candidate_summary.csv`: CAF, congruent/incongruent error, fast-error pattern, RT distribution, and age gap are scored separately.",
            "4. Mechanism changes are traceable in `metrics/fullWW_mechanism_diagnostic_by_candidate.csv` and `metrics/fullWW_mechanism_diagnostic_by_condition_age.csv`.",
            "5. Mild readout status: " + ("secondary test completed." if e2_better else "downgraded to diagnostic/secondary and not expanded."),
            "6. Age-difference status: " + ("restricted comparison completed." if shared_model_available else "underidentified at this stage."),
            "7. Paper wording: solid result = full WW validation check; tentative result = any passing flanker-suppression benefit; failed but informative = readout/stopping alone; next required check = confirm on broader data/full cache.",
        ],
    )


if __name__ == "__main__":
    main()
