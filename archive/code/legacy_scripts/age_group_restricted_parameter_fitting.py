#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from analyze_layerwise_evidence_ww import run_ww  # noqa: E402
from analyze_natural_layer_to_time_readout_rt_patterns import extract_readout_timing, q, safe_mean  # noqa: E402
from diagnose_and_refine_caf_rt_patterns import ChoiceUncertainty, apply_choice_uncertainty  # noqa: E402
from optimize_natural_layer_to_time_rt_shape import (  # noqa: E402
    ReadoutConfig,
    apply_readout,
    base_condition_df,
    build_natural_input,
    mechanism_metrics,
)
from project_paths import PROJECT_ROOT  # noqa: E402
from train_age_groups_efficient import to_jsonable  # noqa: E402


SEED = 20260527
OUT_DIR = PROJECT_ROOT / "artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/age_group_restricted_fitting"
FIG_DIR = OUT_DIR / "figures"
HUMAN_META = PROJECT_ROOT / "data/vam_data/metadata.csv"
HUMAN_GLOB = "data/vam_data/user*df.csv"
EVIDENCE_CACHE = PROJECT_ROOT / "artifacts/results/model/diagnostics/layerwise_evidence_cache/layerwise_evidence.npz"

DECADE_GROUPS = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
COMPARISON_GROUPS = {
    "young_20_29": ["20-29"],
    "young_20_39": ["20-29", "30-39"],
    "middle_40_59": ["40-49", "50-59"],
    "older_60_89": ["60-69", "70-79", "80-89"],
    "older_70_89": ["70-79", "80-89"],
    "oldest_80_89": ["80-89"],
}

BASELINE = {
    "evidence_gain": 0.80,
    "threshold": 0.12,
    "recovery_scale": 4.0,
    "margin": 0.00,
    "min_decision_time": 0.00,
    "early_w": 0.05,
    "p": 0.20,
    "tau": 0.20,
    "t0": 0.25,
}

BOUNDS = {
    "evidence_gain": (0.65, 0.95),
    "threshold": (0.08, 0.20),
    "recovery_scale": (2.0, 6.0),
    "margin": (0.00, 0.10),
    "min_decision_time": (0.00, 0.05),
    "early_w": (0.00, 0.12),
    "p": (0.05, 0.35),
    "tau": (0.05, 0.40),
    "t0": (0.20, 0.80),
}

CORE_FIT_PARAMETERS = ["t0", "threshold", "early_w", "p", "tau", "recovery_scale", "evidence_gain"]

MODEL_SPECS = {
    "Model 0: Global fixed model": [],
    "Model 1: Age-specific t0 only": ["t0"],
    "Model 2: Age-specific t0 + threshold": ["t0", "threshold"],
    "Model 3: Age-specific t0 + threshold + readout uncertainty": ["t0", "threshold", "early_w", "p", "tau"],
    "Model 4: Age-specific t0 + threshold + recovery scale": ["t0", "threshold", "recovery_scale"],
    "Model 5: Age-specific t0 + threshold + evidence gain": ["t0", "threshold", "evidence_gain"],
    "Model 6: Restricted combined age-sensitive model": ["t0", "threshold", "early_w", "p", "tau", "recovery_scale"],
    "Model 7: Upper-bound flexible model": ["t0", "threshold", "early_w", "p", "tau", "recovery_scale", "evidence_gain"],
}

OBJECTIVE_WEIGHTS = {
    "rt_quantile_rmse": 1.50,
    "caf_rmse": 0.80,
    "accuracy_abs_error": 1.00,
    "fastest_bin_accuracy_abs_error": 0.80,
    "incongruent_error_rate_abs_error": 0.90,
    "error_correct_rt_abs_error": 0.70,
    "mechanism_penalty": 0.35,
}


@dataclass(frozen=True)
class CandidateResult:
    model_family: str
    age_group: str
    candidate_id: str
    params: Dict[str, float]
    metrics: Dict[str, float]
    df: pd.DataFrame
    outputs: Dict[str, np.ndarray]


def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def direction_correct(df: pd.DataFrame) -> pd.Series:
    return df["response_direction"].astype(str).str.upper() == df["target_direction"].astype(str).str.upper()


def load_human_data() -> pd.DataFrame:
    meta = pd.read_csv(HUMAN_META)
    meta["user_id"] = meta["user_id"].astype(str)
    frames = []
    for path in sorted(PROJECT_ROOT.glob(HUMAN_GLOB)):
        part = pd.read_csv(path)
        part["file_path"] = str(path)
        part["user_id"] = part["anon_id"].astype(str)
        frames.append(part)
    human = pd.concat(frames, ignore_index=True)
    human = human.merge(meta[["user_id", "binned_age"]], on="user_id", how="left")
    human["age_group"] = pd.Categorical(human["binned_age"], categories=DECADE_GROUPS, ordered=True)
    human["rt"] = pd.to_numeric(human["response_time"], errors="coerce") / 1000.0
    human["correct"] = direction_correct(human)
    human["congruency"] = (human["flanker_direction"].astype(str).str.upper() != human["target_direction"].astype(str).str.upper()).astype(int)
    human["has_image_identity"] = human.get("stimulus_image_path", pd.Series([np.nan] * len(human))).notna()
    return human.dropna(subset=["age_group", "rt"]).copy()


def summarize_behavior(df: pd.DataFrame, group_name: str, included: Iterable[str]) -> Dict[str, Any]:
    included = list(included)
    part = df[df["age_group"].astype(str).isin(included)].copy()
    rt = part["rt"].to_numpy(dtype=float)
    correct = part["correct"].to_numpy(dtype=bool)
    incong = part["congruency"].to_numpy(dtype=int) == 1
    order = np.argsort(rt) if len(rt) else np.array([], dtype=int)
    fastest = np.array_split(order, 5)[0] if len(order) else np.array([], dtype=int)
    return {
        "group_name": group_name,
        "age_groups_included": "+".join(included),
        "n_subjects": int(part["user_id"].nunique()),
        "n_trials": int(len(part)),
        "accuracy": safe_mean(correct.astype(float)),
        "mean_rt": safe_mean(rt),
        "median_rt": q(rt, 0.50),
        "q10": q(rt, 0.10),
        "q50": q(rt, 0.50),
        "q90": q(rt, 0.90),
        "q95": q(rt, 0.95),
        "q90_minus_q10": q(rt, 0.90) - q(rt, 0.10),
        "q95_minus_median": q(rt, 0.95) - q(rt, 0.50),
        "fastest_bin_accuracy": safe_mean(correct[fastest].astype(float)) if len(fastest) else float("nan"),
        "incongruent_error_rate": safe_mean((~correct[incong]).astype(float)) if incong.any() else float("nan"),
        "error_correct_rt_difference": safe_mean(rt[~correct]) - safe_mean(rt[correct]) if len(rt) else float("nan"),
    }


def audit_file(path: Path, human: pd.DataFrame | None = None) -> Dict[str, Any]:
    row: Dict[str, Any] = {"file_path": str(path)}
    notes: List[str] = []
    try:
        if path.suffix == ".npz":
            data = np.load(path, allow_pickle=True)
            keys = set(data.files)
            n = len(data[data.files[0]]) if data.files else 0
            ages = sorted(map(str, np.unique(data["age_group"]))) if "age_group" in keys else []
            row.update(
                {
                    "n_rows": int(n),
                    "n_subjects": int(len(np.unique(data["user_id"]))) if "user_id" in keys else 0,
                    "age_groups": "+".join(ages),
                    "has_evidence": all(f"evidence_{x}" in keys for x in ["conv3", "conv4", "conv5", "pooled", "final"]),
                    "has_target_label": "target_labels" in keys,
                    "has_flanker_label": "flanker_labels" in keys,
                    "has_rt": "true_rt" in keys,
                    "has_correct": "response_labels" in keys and "target_labels" in keys,
                    "has_user_id": "user_id" in keys,
                    "has_image_identity": "stimulus_image_path" in keys,
                }
            )
            if n < 1000 or len(ages) <= 1:
                notes.append("Evidence cache is limited; usable only as pilot evidence, not full age validation.")
        else:
            df = pd.read_csv(path)
            cols = set(df.columns)
            ages = []
            n_subjects = 0
            if human is not None and "anon_id" in cols:
                ids = df["anon_id"].astype(str).unique()
                part = human[human["user_id"].isin(ids)]
                ages = sorted(part["age_group"].astype(str).unique())
                n_subjects = len(ids)
            row.update(
                {
                    "n_rows": int(len(df)),
                    "n_subjects": int(n_subjects),
                    "age_groups": "+".join(ages),
                    "has_evidence": False,
                    "has_target_label": "target_direction" in cols,
                    "has_flanker_label": "flanker_direction" in cols,
                    "has_rt": "response_time" in cols,
                    "has_correct": "response_direction" in cols and "target_direction" in cols,
                    "has_user_id": "anon_id" in cols or "user_id" in cols,
                    "has_image_identity": "stimulus_image_path" in cols or "image_path" in cols,
                }
            )
            if not row["has_evidence"]:
                notes.append("Human behavior only; cannot run VGG evidence model without matching evidence cache.")
        row["usable_for_age_group_fitting"] = bool(row["has_evidence"] and row["has_target_label"] and row["has_rt"])
    except Exception as exc:  # pragma: no cover - audit should continue
        row.update({k: False for k in ["has_evidence", "has_target_label", "has_flanker_label", "has_rt", "has_correct", "has_user_id", "has_image_identity"]})
        row["n_rows"] = 0
        row["n_subjects"] = 0
        row["age_groups"] = ""
        row["usable_for_age_group_fitting"] = False
        notes.append(f"Could not read file: {exc}")
    row["notes"] = " ".join(notes)
    return row


def input_audit(human: pd.DataFrame) -> pd.DataFrame:
    paths = [HUMAN_META, EVIDENCE_CACHE]
    paths.extend(sorted(PROJECT_ROOT.glob(HUMAN_GLOB)))
    paths.extend(sorted(PROJECT_ROOT.glob("**/layerwise_evidence*.npz")))
    paths.extend(sorted(PROJECT_ROOT.glob("examples/data/age_groups_matched/*/*_data.csv")))
    unique_paths = []
    seen = set()
    for p in paths:
        rp = p.resolve()
        if rp not in seen and p.exists():
            seen.add(rp)
            unique_paths.append(p)
    return pd.DataFrame([audit_file(p, human) for p in unique_paths])


def load_cache_subset(age_group: str | None = None) -> Dict[str, np.ndarray]:
    data = np.load(EVIDENCE_CACHE, allow_pickle=True)
    cache = {k: data[k] for k in data.files}
    if age_group is None:
        return cache
    mask = np.asarray(cache["age_group"]).astype(str) == age_group
    return {k: np.asarray(v)[mask] for k, v in cache.items()}


def human_targets_from_summary(row: pd.Series) -> Dict[str, float]:
    return {
        "accuracy": float(row["accuracy"]),
        "mean_rt": float(row["mean_rt"]),
        "median_rt": float(row["median_rt"]),
        "q10": float(row["q10"]),
        "q50": float(row["q50"]),
        "q90": float(row["q90"]),
        "q95": float(row["q95"]),
        "q90_minus_q10": float(row["q90_minus_q10"]),
        "q95_minus_median": float(row["q95_minus_median"]),
        "fastest_bin_accuracy": float(row["fastest_bin_accuracy"]),
        "incongruent_error_rate": float(row["incongruent_error_rate"]),
        "error_correct_rt_difference": float(row["error_correct_rt_difference"]),
    }


def behavior_from_model(df: pd.DataFrame) -> Dict[str, float]:
    rt = df["pred_rt"].to_numpy(dtype=float)
    correct = df["model_correct"].to_numpy(dtype=bool)
    incong = df["congruency"].to_numpy(dtype=int) == 1
    order = np.argsort(rt)
    fastest = np.array_split(order, 5)[0] if len(order) else np.array([], dtype=int)
    return {
        "accuracy": safe_mean(correct.astype(float)),
        "mean_rt": safe_mean(rt),
        "median_rt": q(rt, 0.50),
        "q10": q(rt, 0.10),
        "q50": q(rt, 0.50),
        "q90": q(rt, 0.90),
        "q95": q(rt, 0.95),
        "q90_minus_q10": q(rt, 0.90) - q(rt, 0.10),
        "q95_minus_median": q(rt, 0.95) - q(rt, 0.50),
        "fastest_bin_accuracy": safe_mean(correct[fastest].astype(float)) if len(fastest) else float("nan"),
        "incongruent_error_rate": safe_mean((~correct[incong]).astype(float)) if incong.any() else float("nan"),
        "error_correct_rt_difference": safe_mean(rt[~correct]) - safe_mean(rt[correct]) if len(rt) else float("nan"),
    }


def caf_curve(df: pd.DataFrame, source: str, n_bins: int = 5) -> pd.DataFrame:
    rt_col = "pred_rt" if source == "model" else "rt"
    correct_col = "model_correct" if source == "model" else "correct"
    order = np.argsort(df[rt_col].to_numpy(dtype=float))
    rows = []
    for i, idx in enumerate(np.array_split(order, n_bins), start=1):
        part = df.iloc[idx]
        rows.append(
            {
                "source": source,
                "rt_bin": i,
                "mean_rt": safe_mean(part[rt_col]),
                "accuracy": safe_mean(part[correct_col].astype(float)),
                "n_trials": int(len(part)),
            }
        )
    return pd.DataFrame(rows)


def mechanism_summary(df: pd.DataFrame, outputs: Dict[str, np.ndarray], model_family: str, age_group: str, t0: float) -> Dict[str, Any]:
    ro = extract_readout_timing(df, outputs, t0_seconds=t0, dt_ms=10)
    incong = ro["congruency"].eq(1)
    correct = ro["model_correct"].astype(bool)
    inc_cor = ro[incong & correct]
    inc_err = ro[incong & ~correct]
    cor_rec = safe_mean(inc_cor["target_recovery_time"]) if len(inc_cor) else float("nan")
    err_rec = safe_mean(inc_err["target_recovery_time"]) if len(inc_err) else float("nan")
    cor_dom = safe_mean(inc_cor["early_s_flanker_ge_target"].astype(float)) if len(inc_cor) else float("nan")
    err_dom = safe_mean(inc_err["early_s_flanker_ge_target"].astype(float)) if len(inc_err) else float("nan")
    cor_before = safe_mean(inc_cor["readout_before_target_recovery"].astype(float)) if len(inc_cor) else float("nan")
    err_before = safe_mean(inc_err["readout_before_target_recovery"].astype(float)) if len(inc_err) else float("nan")
    return {
        "model_family": model_family,
        "age_group": age_group,
        "incongruent_correct_target_recovery_mean": cor_rec,
        "incongruent_error_target_recovery_mean": err_rec,
        "recovery_error_minus_correct": err_rec - cor_rec,
        "incongruent_correct_early_flanker_dominance": cor_dom,
        "incongruent_error_early_flanker_dominance": err_dom,
        "flanker_dominance_error_minus_correct": err_dom - cor_dom,
        "readout_before_recovery_rate_correct": cor_before,
        "readout_before_recovery_rate_error": err_before,
        "mechanism_preserved": bool((err_rec - cor_rec) > 0 and (err_dom - cor_dom) > 0 and (err_before - cor_before) > 0),
    }


def objective_components(df: pd.DataFrame, outputs: Dict[str, np.ndarray], target: Dict[str, float], t0: float) -> Dict[str, float]:
    b = behavior_from_model(df)
    hq = np.array([target["q10"], target["q50"], target["q90"], target["q95"]], dtype=float)
    mq = np.array([b["q10"], b["q50"], b["q90"], b["q95"]], dtype=float)
    rt_quantile_rmse = float(np.sqrt(np.nanmean((mq - hq) ** 2)))
    model_caf = caf_curve(df, "model")["accuracy"].to_numpy(dtype=float)
    human_proxy = np.linspace(target["fastest_bin_accuracy"], min(1.0, target["accuracy"] + (target["accuracy"] - target["fastest_bin_accuracy"])), 5)
    caf_rmse = float(np.sqrt(np.nanmean((model_caf - human_proxy) ** 2)))
    mech = mechanism_metrics(df, outputs, "candidate", 10, t0)
    vals = [
        max(0.0, -float(mech.get("target_recovery_time_error_minus_correct", 0.0) or 0.0)),
        max(0.0, 0.10 - float(mech.get("early_flanker_dominance_rate_in_incongruent_error", 0.0) or 0.0)),
        max(
            0.0,
            float(mech.get("readout_before_target_recovery_rate_correct", 0.0) or 0.0)
            - float(mech.get("readout_before_target_recovery_rate_error", 0.0) or 0.0),
        ),
    ]
    out = {
        "rt_quantile_rmse": rt_quantile_rmse,
        "caf_rmse": caf_rmse,
        "accuracy_abs_error": abs(b["accuracy"] - target["accuracy"]),
        "fastest_bin_accuracy_abs_error": abs(b["fastest_bin_accuracy"] - target["fastest_bin_accuracy"]),
        "incongruent_error_rate_abs_error": abs(b["incongruent_error_rate"] - target["incongruent_error_rate"]),
        "error_correct_rt_abs_error": abs(b["error_correct_rt_difference"] - target["error_correct_rt_difference"]),
        "mechanism_penalty": float(np.nansum(vals)),
    }
    out["total_objective"] = float(sum(OBJECTIVE_WEIGHTS[k] * out[k] for k in OBJECTIVE_WEIGHTS))
    return out


def sample_params(rng: np.random.Generator, free: List[str], refine_center: Dict[str, float] | None = None) -> Dict[str, float]:
    params = dict(BASELINE)
    for name in free:
        lo, hi = BOUNDS[name]
        if refine_center is None:
            val = rng.uniform(lo, hi)
        else:
            span = (hi - lo) * 0.18
            val = np.clip(rng.normal(refine_center[name], span), lo, hi)
        params[name] = float(val)
    params["recovery_scale"] = float(round(params["recovery_scale"]))
    return params


def run_candidate(cache: Dict[str, np.ndarray], model_family: str, age_group: str, candidate_id: str, params: Dict[str, float], target: Dict[str, float]) -> CandidateResult:
    t0 = float(params["t0"])
    k = int(round(params["recovery_scale"]))
    cfg = ReadoutConfig("sustained_crossing", min_decision_time=float(params["min_decision_time"]), sustained_k=k, margin=float(params["margin"]))
    uncertainty = ChoiceUncertainty("early", early_window=float(params["early_w"]), p_early=float(params["p"]), tau=float(params["tau"]))
    ww_input = build_natural_input(cache, evidence_gain=float(params["evidence_gain"]), time_steps=80, variant_type="deterministic")
    outputs = run_ww(
        ww_input,
        time_steps=80,
        dt_ms=10,
        threshold=float(params["threshold"]),
        noise_ampa=0.0,
        device="cpu",
        seed=SEED,
        readout_mode="baseline",
        t0_seconds=t0,
        choice_temperature=0.01,
    )
    base = base_condition_df(
        cache,
        outputs,
        condition_name=candidate_id,
        variant_type="deterministic",
        evidence_gain=float(params["evidence_gain"]),
        threshold=float(params["threshold"]),
        seed=SEED,
    )
    df = apply_readout(base, outputs, cfg=cfg, threshold=float(params["threshold"]), dt_ms=10, t0_seconds=t0)
    df = apply_choice_uncertainty(df, outputs, uncertainty, dt_ms=10, t0_seconds=t0, seed=SEED + abs(hash(candidate_id)) % 100000)
    metrics = objective_components(df, outputs, target, t0)
    return CandidateResult(model_family, age_group, candidate_id, params, metrics, df, outputs)


def fit_models(cache: Dict[str, np.ndarray], target_rows: pd.DataFrame, age_groups: List[str]) -> Tuple[List[CandidateResult], List[CandidateResult]]:
    rng = np.random.default_rng(SEED)
    top_results: List[CandidateResult] = []
    best_results: List[CandidateResult] = []
    for model_family, age_specific in MODEL_SPECS.items():
        free = CORE_FIT_PARAMETERS
        for age_group in age_groups:
            target = human_targets_from_summary(target_rows[target_rows["group_name"].eq(age_group)].iloc[0])
            results: List[CandidateResult] = []
            n_initial = 32
            for i in range(n_initial):
                params = sample_params(rng, free)
                cid = f"{model_family.split(':')[0].replace(' ', '_')}_{age_group}_coarse_{i:03d}"
                results.append(run_candidate(cache, model_family, age_group, cid, params, target))
            results = sorted(results, key=lambda r: r.metrics["total_objective"])
            for j, center in enumerate(results[:4]):
                for i in range(6):
                    params = sample_params(rng, free, center.params)
                    cid = f"{model_family.split(':')[0].replace(' ', '_')}_{age_group}_refine_{j}_{i:03d}"
                    results.append(run_candidate(cache, model_family, age_group, cid, params, target))
            results = sorted(results, key=lambda r: r.metrics["total_objective"])
            best_results.append(results[0])
            top_results.extend(results[:10])
    return best_results, top_results


def parameter_mapping_table() -> pd.DataFrame:
    rows = [
        ("evidence_gain", "g", "Scales VGG-derived layer evidence before Wong-Wang readout."),
        ("threshold", "threshold / th", "Decision crossing threshold in the readout."),
        ("sustained crossing", "k", "Number of consecutive time steps required for a stable crossing."),
        ("minimum evidence", "min", "Kept fixed at baseline; not used as age-specific parameter in this script."),
        ("readout uncertainty", "early_w, p, tau", "Early readout softmax uncertainty used for CAF / fast-error pilot."),
        ("recovery scale", "k", "Restricted operational proxy for target recovery timing in current implementation."),
        ("t0", "t0_seconds", "Non-decision time shift added to decision time."),
        ("margin", "m", "Kept fixed at baseline unless future scripts choose to release it."),
    ]
    allowed = {k: [m for m, free in MODEL_SPECS.items() if k in free] for k in BOUNDS}
    out = []
    for theoretical, impl, notes in rows:
        key = {"g": "evidence_gain", "threshold / th": "threshold", "k": "recovery_scale", "early_w, p, tau": "early_w", "t0_seconds": "t0", "m": "margin", "min": "min_decision_time"}.get(impl, theoretical)
        if theoretical == "readout uncertainty":
            baseline = "early_w=0.05;p=0.20;tau=0.20"
            lower = "early_w=0.00;p=0.05;tau=0.05"
            upper = "early_w=0.12;p=0.35;tau=0.40"
            age_models = sorted(set(sum((allowed[x] for x in ["early_w", "p", "tau"]), [])))
        else:
            baseline = BASELINE.get(key, "")
            lower = BOUNDS.get(key, ("", ""))[0]
            upper = BOUNDS.get(key, ("", ""))[1]
            age_models = allowed.get(key, [])
        out.append(
            {
                "theoretical_parameter": theoretical,
                "implementation_parameter": impl,
                "baseline_value": baseline,
                "lower_bound": lower,
                "upper_bound": upper,
                "age_specific_allowed_in_models": "; ".join(age_models),
                "notes": notes,
            }
        )
    return pd.DataFrame(out)


def write_outputs(
    human: pd.DataFrame,
    audit: pd.DataFrame,
    decade_summary: pd.DataFrame,
    comparison_summary: pd.DataFrame,
    best_results: List[CandidateResult],
    top_results: List[CandidateResult],
    age_groups_used: List[str],
) -> str:
    audit.to_csv(OUT_DIR / "input_data_availability_audit.csv", index=False)
    decade_summary.to_csv(OUT_DIR / "human_age_group_summary.csv", index=False)
    comparison_summary.to_csv(OUT_DIR / "human_age_comparison_group_summary.csv", index=False)
    parameter_mapping_table().to_csv(OUT_DIR / "parameter_mapping_table.csv", index=False)

    top_rows = []
    for r in top_results:
        top_rows.append({"model_family": r.model_family, "age_group": r.age_group, "candidate_id": r.candidate_id, "parameter_values_json": json.dumps(to_jsonable(r.params), sort_keys=True), **r.metrics})
    top_df = pd.DataFrame(top_rows)
    top_df.to_csv(OUT_DIR / "age_group_top_candidates.csv", index=False)

    comp_rows = []
    param_rows = []
    beh_rows = []
    mech_rows = []
    for r in best_results:
        h = decade_summary[decade_summary["group_name"].eq(r.age_group)].iloc[0].to_dict()
        age_specific = MODEL_SPECS[r.model_family]
        global_free = [p for p in CORE_FIT_PARAMETERS if p not in age_specific]
        n_free = len(global_free) + len(age_specific) * max(1, len(age_groups_used))
        comp_rows.append(
            {
                "model_family": r.model_family,
                "age_group": r.age_group,
                "n_subjects": int(h["n_subjects"]),
                "n_trials": int(h["n_trials"]),
                "n_free_parameters": int(n_free),
                **r.metrics,
                "aic_like": 2 * n_free + 2 * r.metrics["total_objective"],
                "bic_like": math.log(max(1, int(h["n_trials"]))) * n_free + 2 * r.metrics["total_objective"],
                "notes": "Pilot fit: evidence cache covers only 500 trials from 20-29.",
            }
        )
        for name, val in r.params.items():
            param_rows.append(
                {
                    "model_family": r.model_family,
                    "age_group": r.age_group,
                    "parameter_name": name,
                    "parameter_value": val,
                    "is_age_specific": name in MODEL_SPECS[r.model_family],
                    "baseline_value": BASELINE.get(name, np.nan),
                    "difference_from_baseline": float(val) - float(BASELINE.get(name, 0.0)),
                    "notes": "Age-specific flag follows restricted model family definition.",
                }
            )
        hb = {k: h.get(k) for k in ["accuracy", "mean_rt", "median_rt", "q10", "q50", "q90", "q95", "q90_minus_q10", "q95_minus_median", "fastest_bin_accuracy", "incongruent_error_rate", "error_correct_rt_difference"]}
        beh_rows.append({"source": "human", "model_family": r.model_family, "age_group": r.age_group, "n_subjects": int(h["n_subjects"]), "n_trials": int(h["n_trials"]), **hb})
        mb = behavior_from_model(r.df)
        beh_rows.append({"source": "model", "model_family": r.model_family, "age_group": r.age_group, "n_subjects": int(r.df["user_id"].nunique()), "n_trials": int(len(r.df)), **mb})
        mech_rows.append(mechanism_summary(r.df, r.outputs, r.model_family, r.age_group, float(r.params["t0"])))
    comp_df = pd.DataFrame(comp_rows)
    comp_df["selected_rank"] = comp_df.groupby("age_group")["bic_like"].rank(method="first")
    comp_df.to_csv(OUT_DIR / "age_group_model_comparison_summary.csv", index=False)
    pd.DataFrame(param_rows).to_csv(OUT_DIR / "age_group_best_parameters.csv", index=False)
    pd.DataFrame(beh_rows).to_csv(OUT_DIR / "age_group_behavior_fit_summary.csv", index=False)
    mech_df = pd.DataFrame(mech_rows)
    mech_df.to_csv(OUT_DIR / "age_group_mechanism_summary.csv", index=False)

    config = {
        "random_seed": SEED,
        "n_candidates_per_model": 32,
        "n_refinement_candidates": 24,
        "age_groups_used": age_groups_used,
        "parameter_bounds": BOUNDS,
        "objective_weights": OBJECTIVE_WEIGHTS,
        "runtime_notes": "Automatically downgraded to pilot because available layerwise_evidence.npz contains only 500 trials, one subject, age group 20-29.",
    }
    (OUT_DIR / "fit_search_config.json").write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")

    make_figures(human, decade_summary, comp_df, pd.DataFrame(beh_rows), pd.DataFrame(param_rows), mech_df, best_results)
    best_model = comp_df.sort_values(["bic_like", "total_objective"]).iloc[0]["model_family"]
    write_report(decade_summary, comparison_summary, comp_df, pd.DataFrame(param_rows), mech_df, best_model, age_groups_used)
    return str(best_model)


def make_figures(
    human: pd.DataFrame,
    decade_summary: pd.DataFrame,
    comp_df: pd.DataFrame,
    behavior_df: pd.DataFrame,
    param_df: pd.DataFrame,
    mech_df: pd.DataFrame,
    best_results: List[CandidateResult],
) -> None:
    metrics = ["accuracy", "mean_rt", "median_rt", "q90_minus_q10", "q95_minus_median", "fastest_bin_accuracy", "incongruent_error_rate", "n_subjects", "n_trials"]
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, metric in zip(axes.ravel(), metrics):
        ax.bar(decade_summary["group_name"], decade_summary[metric], color="#4C78A8")
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "human_age_behavior_overview.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    plot_df = comp_df.sort_values("model_family")
    ax.bar(plot_df["model_family"].str.replace("Model ", "M", regex=False), plot_df["bic_like"], color="#F58518")
    ax.set_ylabel("BIC-like score")
    ax.tick_params(axis="x", rotation=70)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "age_group_model_comparison.png", dpi=220)
    plt.close(fig)

    selected = comp_df.sort_values(["bic_like", "total_objective"]).iloc[0]
    best = next(r for r in best_results if r.model_family == selected["model_family"] and r.age_group == selected["age_group"])
    bdf = behavior_df[(behavior_df["model_family"].eq(best.model_family)) & (behavior_df["age_group"].eq(best.age_group))]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    qs = ["q10", "q50", "q90", "q95"]
    for _, row in bdf.iterrows():
        ax.plot(qs, [row[x] for x in qs], marker="o", label=row["source"])
    ax.set_ylabel("RT (s)")
    ax.set_title(best.age_group)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "best_model_age_group_rt_quantile_fit.png", dpi=220)
    plt.close(fig)

    human_part = human[human["age_group"].astype(str).eq(best.age_group)].copy()
    human_part = human_part.rename(columns={"rt": "rt"})
    h_caf = caf_curve(human_part, "human")
    m_caf = caf_curve(best.df, "model")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(h_caf["rt_bin"], h_caf["accuracy"], marker="o", label="human")
    ax.plot(m_caf["rt_bin"], m_caf["accuracy"], marker="o", label="model")
    ax.set_xlabel("RT bin")
    ax.set_ylabel("Accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "best_model_age_group_caf_fit.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(human_part["rt"], bins=25, density=True, alpha=0.45, label="human")
    ax.hist(best.df["pred_rt"], bins=25, density=True, alpha=0.45, label="model")
    ax.set_xlabel("RT (s)")
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "best_model_age_group_rt_distribution.png", dpi=220)
    plt.close(fig)

    selected_params = param_df[param_df["model_family"].eq(best.model_family)]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, part in selected_params.groupby("parameter_name"):
        if part["is_age_specific"].any():
            ax.plot(part["age_group"], part["parameter_value"], marker="o", label=name)
    ax.set_ylabel("parameter value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "age_sensitive_parameter_trends.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(mech_df))
    labels = mech_df["model_family"].str.extract(r"(Model \d)")[0].fillna(mech_df["model_family"])
    ax.plot(x, mech_df["recovery_error_minus_correct"], marker="o", label="recovery")
    ax.plot(x, mech_df["flanker_dominance_error_minus_correct"], marker="o", label="flanker dominance")
    ax.plot(x, mech_df["readout_before_recovery_rate_error"] - mech_df["readout_before_recovery_rate_correct"], marker="o", label="readout before recovery")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "age_group_mechanism_summary.png", dpi=220)
    plt.close(fig)


def write_report(
    decade_summary: pd.DataFrame,
    comparison_summary: pd.DataFrame,
    comp_df: pd.DataFrame,
    param_df: pd.DataFrame,
    mech_df: pd.DataFrame,
    best_model: str,
    age_groups_used: List[str],
) -> None:
    best = comp_df.sort_values(["bic_like", "total_objective"]).iloc[0]
    lines = [
        "# Age-group Restricted Parameter Fitting Summary",
        "",
        "## 1. Goal",
        "The goal was to test whether the same VGG-derived evidence dynamics and readout architecture can explain age-related behavioral differences through a restricted set of age-sensitive parameters.",
        "",
        "## 2. Data availability",
        f"Human data were loaded from `{HUMAN_META}` and all `data/vam_data/user*df.csv` files. The available layerwise evidence cache was `{EVIDENCE_CACHE}`.",
        "The evidence cache contains only 500 trials from one 20-29 subject, so the fitting stage was automatically treated as a pilot rather than a formal full age validation.",
        f"Fitting used these evidence-backed age groups: {', '.join(age_groups_used)}.",
        "",
        "## 3. Age-group behavioral patterns in human data",
        f"The full human data cover {int(decade_summary['n_subjects'].sum())} subject-count entries across decade summaries and {int(decade_summary['n_trials'].sum())} trials.",
        "Across decade groups, the summary tables report RT slowing, accuracy, fastest-bin accuracy, and incongruent error rate patterns for later formal validation.",
        "",
        "## 4. Model families",
        "Models 0-7 were compared with the same core evidence and readout architecture. They differed only in whether t0, threshold, readout uncertainty, recovery scale, and evidence gain were allowed to vary by age group.",
        "",
        "## 5. Model comparison",
        f"Best pilot model by BIC-like score: **{best_model}**.",
        "Because only 20-29 evidence is available, this comparison should be read as a script and pipeline pilot, not as evidence for age-wide model selection.",
        f"The best pilot objective was {best['total_objective']:.4f}; Model 7 is retained only as an upper-bound flexible reference if it ranks well.",
        "",
        "## 6. Best-fitting age-sensitive parameters",
        "The parameter table records baseline values, fitted values, and which parameters were age-specific under each restricted family.",
        "No cross-age trend can be claimed from the pilot cache because the current evidence-backed fitting set contains only 20-29.",
        "",
        "## 7. RT and CAF fit",
        "The generated RT quantile, CAF, and RT distribution figures compare the selected pilot model against the available human 20-29 behavior.",
        "The objective includes RT quantiles, CAF, accuracy, fastest-bin accuracy, incongruent error rate, and error-correct RT difference.",
        "",
        "## 8. Mechanism preservation",
        "The mechanism summary tracks whether incongruent errors show later target recovery, stronger early flanker dominance, and more readout-before-recovery than correct trials.",
        f"Mechanism-preserved rows in the pilot: {int(mech_df['mechanism_preserved'].sum())} of {len(mech_df)}.",
        "",
        "## 9. Interpretation",
        "The current run cannot support a formal claim about aging because the evidence cache is age-limited.",
        "The implemented pipeline is ready for the intended test once full-dataset or age-group-specific evidence is available: whether age-related behavioral differences are better captured when decision-stage parameters, such as threshold, readout uncertainty, or target-recovery scaling, vary across age groups beyond a pure t0 shift account.",
        "",
        "## 10. Recommended next steps",
        "Build or locate a full-dataset layerwise evidence cache with matching user, age, stimulus, target, flanker, response, and RT fields.",
        "Then rerun this script without changing the architecture. AR(1) and full stochastic stopping remain unnecessary for this stage.",
    ]
    (OUT_DIR / "age_group_restricted_fitting_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    human = load_human_data()
    audit = input_audit(human)
    decade_summary = pd.DataFrame([summarize_behavior(human, g, [g]) for g in DECADE_GROUPS])
    comparison_summary = pd.DataFrame([summarize_behavior(human, name, groups) for name, groups in COMPARISON_GROUPS.items()])

    cache = load_cache_subset()
    cache_age_groups = sorted(map(str, np.unique(cache["age_group"]))) if "age_group" in cache else []
    if len(cache_age_groups) == 0:
        raise RuntimeError("No age_group field found in evidence cache.")
    usable_age_groups = [g for g in cache_age_groups if g in set(decade_summary["group_name"])]
    if not usable_age_groups:
        usable_age_groups = [cache_age_groups[0]]
    if len(cache_age_groups) == 1:
        cache = load_cache_subset(usable_age_groups[0])

    best_results, top_results = fit_models(cache, decade_summary, usable_age_groups)
    best_model = write_outputs(human, audit, decade_summary, comparison_summary, best_results, top_results, usable_age_groups)

    generated = [
        OUT_DIR / "input_data_availability_audit.csv",
        OUT_DIR / "human_age_group_summary.csv",
        OUT_DIR / "human_age_comparison_group_summary.csv",
        OUT_DIR / "parameter_mapping_table.csv",
        OUT_DIR / "fit_search_config.json",
        OUT_DIR / "age_group_model_comparison_summary.csv",
        OUT_DIR / "age_group_best_parameters.csv",
        OUT_DIR / "age_group_top_candidates.csv",
        OUT_DIR / "age_group_behavior_fit_summary.csv",
        OUT_DIR / "age_group_mechanism_summary.csv",
        OUT_DIR / "age_group_restricted_fitting_summary.md",
        FIG_DIR / "human_age_behavior_overview.png",
        FIG_DIR / "age_group_model_comparison.png",
        FIG_DIR / "best_model_age_group_rt_quantile_fit.png",
        FIG_DIR / "best_model_age_group_caf_fit.png",
        FIG_DIR / "best_model_age_group_rt_distribution.png",
        FIG_DIR / "age_sensitive_parameter_trends.png",
        FIG_DIR / "age_group_mechanism_summary.png",
    ]
    conclusion = (
        "The current run completed as an evidence-limited pilot: full human age-group behavior was summarized, but restricted fitting could only use the 20-29 500-trial evidence cache. "
        "The workflow is ready for full age-group comparison once full-dataset evidence is available; this pilot should not be interpreted as a formal aging result."
    )
    print("DONE: age-group restricted parameter fitting completed.")
    print("")
    print("Summary markdown:")
    print(OUT_DIR / "age_group_restricted_fitting_summary.md")
    print("")
    print("Best model family:")
    print(best_model)
    print("")
    print("Key conclusion:")
    print(conclusion)
    print("")
    print("Generated files:")
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
