#!/usr/bin/env python3
"""Validate participant-specific WR2 evidence mapping before Wong-Wang.

The formal E2 model tilts normalized VGG layers, rebuilds the WR2 schedule, and
reruns Wong-Wang.  It never edits saved readout states.  Smoke mode is a wiring
and invariance check; full mode runs the preregistered grid and nested
participant calibration analysis.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-codex-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from project_paths import PROJECT_ROOT


BASE = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
BASE_SCRIPT = BASE / "wr2_uncertainty_schedule_fine_search/scripts/run_mechanism_redesign_conflict_adaptive_schedule.py"
OUT = BASE / "wr2_upstream_evidence_mapping_individual_validation"
MAP_PATH = BASE / "fitting/representative_trial_level_predictions.csv"
GROUPS = ["young_20_29", "older_80_89"]
AGE_NOISE = {"young_20_29": 0.003, "older_80_89": 0.006}
LAYER_DEPTH = {"conv3": -1.0, "conv4": -0.5, "conv5": 0.0, "pooled": 0.5, "final": 1.0}
FULL_BETAS = np.array([-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
WR2 = {
    "compression_low": 0.72, "compression_high": 0.42,
    "theta_quantile": 0.50, "temp": 0.22, "score_window_s": 0.15,
    "late_shift_ms": -40, "early_phase_shortening_ms": 30,
    "transition_width": 1.0,
}
SEED0 = 20260720


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WR2 upstream evidence mapping individual validation")
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--seeds", type=int, default=None)
    p.add_argument("--force", action="store_true", help="Ignore a compatible saved control-grid cache")
    return p.parse_args()


def ensure_dirs() -> None:
    for name in ["metrics", "figures_publication", "summaries", "logs", "scripts", "cache"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)


def stable_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode()
    return hashlib.sha1(raw).hexdigest()[:12]


def file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def load_base():
    spec = importlib.util.spec_from_file_location("wr2_upstream_base", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {BASE_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wr2_upstream_base"] = mod
    spec.loader.exec_module(mod)
    mod.OUT_DIR = OUT
    return mod


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    sd = np.nanstd(x)
    return np.zeros_like(x) if not np.isfinite(sd) or sd < 1e-12 else (x - np.nanmean(x)) / sd


def uncertainty_score(mu: np.ndarray, hi: int) -> np.ndarray:
    logits = mu[:, :hi] - mu[:, :hi].max(axis=2, keepdims=True)
    prob = np.exp(logits)
    prob /= np.maximum(prob.sum(axis=2, keepdims=True), 1e-9)
    entropy = -(prob * np.log(np.maximum(prob, 1e-9))).sum(axis=2).mean(axis=1)
    ordered = np.sort(mu[:, :hi], axis=2)
    gap = (ordered[:, :, -1] - ordered[:, :, -2]).mean(axis=1)
    return ((zscore(entropy) + zscore(-gap)) / 2).astype(np.float32)


def wr2_mu(m, layers: dict[str, np.ndarray], evidence_gain: float,
           frozen_strength: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    low_df = m.schedule_df_from_params(WR2["compression_low"], WR2["late_shift_ms"],
                                       WR2["transition_width"], WR2["early_phase_shortening_ms"])
    high_df = m.schedule_df_from_params(WR2["compression_high"], WR2["late_shift_ms"],
                                        WR2["transition_width"], WR2["early_phase_shortening_ms"])
    low = m.deterministic_schedule_mu(layers, low_df, evidence_gain)
    high = m.deterministic_schedule_mu(layers, high_df, evidence_gain)
    score = uncertainty_score(low, max(1, int(WR2["score_window_s"] / m.DT)))
    if frozen_strength is None:
        theta = np.quantile(score, WR2["theta_quantile"])
        strength = m.sigmoid((score - theta) / WR2["temp"]).astype(np.float32)
    else:
        strength = np.asarray(frozen_strength, np.float32)
    mu = low + strength[:, None, None] * (high - low)
    return mu.astype(np.float32), score, strength


def tilted_layers(layers: dict[str, np.ndarray], beta: float) -> dict[str, np.ndarray]:
    return {k: np.asarray(v, np.float32) * np.float32(np.exp(beta * LAYER_DEPTH[k])) for k, v in layers.items()}


def rms(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.asarray(x, float) ** 2, axis=(1, 2)))


def normalize_mu_to_baseline(mu: np.ndarray, baseline_mu: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    before = rms(mu)
    target = rms(baseline_mu)
    scale = target / np.maximum(before, 1e-9)
    out = mu * scale[:, None, None]
    return out.astype(np.float32), before, rms(out)


def make_spec(beta: float, seed_index: int, oracle: float | None = None) -> dict[str, Any]:
    label = f"beta{beta:+.2f}" if oracle is None else f"oracle{oracle:.2f}"
    return {
        "model_family": "WR2_upstream_evidence_tilt" if oracle is None else "oracle_flanker_suppression",
        "candidate_base_id": label,
        "model_config_id": f"{label}_seed{seed_index:02d}",
        "schedule_config_id": "WR2_fine_3744359a_schedule",
        "adaptive_schedule_config_id": "WR2_recomputed",
        "lapse_config_id": "none", "noise_config_id": "time_gap_selected",
        "schedule": {"compression": WR2["compression_low"], "late_shift_ms": WR2["late_shift_ms"],
                     "transition_width": WR2["transition_width"],
                     "early_phase_shortening_ms": WR2["early_phase_shortening_ms"]},
        "adaptive": {"type": "WR2_uncertainty_schedule"},
        "noise_mode": "time_gap_selected", "custom_noise": None, "lapse": {"type": "none"},
        "display_name": label, "beta": float(beta), "oracle_suppression": oracle,
        "wr2_mode": "recomputed",
        "seed_index": int(seed_index), "ww_seed": SEED0 + 1009 * int(seed_index),
    }


def install_overrides(m):
    original_build = m.build_candidate_mu
    original_run_ww = m.run_ww
    original_run_candidate = m.run_candidate
    original_time_gap = m.apply_time_gap_noise
    state: dict[str, Any] = {"spec": None, "group_i": 0, "build_group_i": 0,
                             "captures": [], "energy": [], "mediation": []}

    def build_candidate(group_layers, target, flanker, evidence_gain, spec):
        beta = float(spec.get("beta", 0.0))
        group = GROUPS[state["build_group_i"] % 2]
        state["build_group_i"] += 1
        base_mu, base_score, base_strength = wr2_mu(m, group_layers, evidence_gain)
        oracle = spec.get("oracle_suppression")
        if oracle is None:
            layers2 = tilted_layers(group_layers, beta)
            changed_mu, score, strength = wr2_mu(m, layers2, evidence_gain)
        else:
            changed_mu = base_mu.copy()
            hi = max(1, int(0.15 / m.DT))
            rows = np.arange(len(target))[:, None]
            times = np.arange(hi)[None, :]
            changed_mu[rows, times, flanker[:, None]] *= np.float32(1.0 - float(oracle))
            score, strength = base_score, base_strength
        mu, before, after = normalize_mu_to_baseline(changed_mu, base_mu)
        frozen_mu, _, _ = wr2_mu(m, tilted_layers(group_layers, beta), evidence_gain, base_strength)
        frozen_mu, _, _ = normalize_mu_to_baseline(frozen_mu, base_mu)
        if spec.get("wr2_mode") == "frozen" and oracle is None:
            mu, score, strength = frozen_mu, base_score, base_strength
        state["energy"].append(pd.DataFrame({
            "model_config_id": spec["model_config_id"], "trial_local_index": np.arange(len(mu)),
            "analysis_group": group, "beta": beta, "wr2_mode": spec.get("wr2_mode", "recomputed"),
            "baseline_rms": rms(base_mu), "tilted_rms_before": before,
            "tilted_rms_after": after, "relative_error": np.abs(after-rms(base_mu))/np.maximum(rms(base_mu), 1e-9),
        }))
        state["mediation"].append(pd.DataFrame({
            "model_config_id": spec["model_config_id"], "trial_local_index": np.arange(len(mu)),
            "analysis_group": group, "beta": beta, "wr2_mode": spec.get("wr2_mode", "recomputed"),
            "base_control": base_strength, "recomputed_control": strength,
            "control_change": strength-base_strength,
            "direct_mu_rms_change": rms(frozen_mu-base_mu), "total_mu_rms_change": rms(mu-base_mu),
        }))
        comp = WR2["compression_low"] - (WR2["compression_low"]-WR2["compression_high"]) * strength
        return mu, score, comp.astype(np.float32), np.repeat(strength[:, None], m.TIME_STEPS, axis=1)

    def run_ww(ww_input, time_steps, dt_ms, threshold, noise_ampa, device, seed,
               readout_mode, t0_seconds, choice_temperature):
        spec = state["spec"]
        group = GROUPS[state["group_i"] % 2]
        state["group_i"] += 1
        out = original_run_ww(ww_input, time_steps=time_steps, dt_ms=dt_ms, threshold=threshold,
                              noise_ampa=AGE_NOISE[group], device=device, seed=int(spec["ww_seed"]),
                              readout_mode=readout_mode, t0_seconds=t0_seconds,
                              choice_temperature=choice_temperature)
        state["captures"].append({"model_config_id": spec["model_config_id"], "analysis_group": group,
                                  "wr2_mode": spec.get("wr2_mode", "recomputed"),
                                  "beta": float(spec.get("beta", 0.0)),
                                  "seed_index": int(spec.get("seed_index", 0)),
                                  "trajectory": np.asarray(out["trajectory"], np.float32),
                                  "mu": np.asarray(ww_input, np.float32)})
        return out

    def run_candidate(data, spec, selected_noise):
        state["spec"] = spec
        state["group_i"] = 0
        state["build_group_i"] = 0
        return original_run_candidate(data, spec, selected_noise)

    def stable_time_gap_noise(states, readout_time, gap, noise_cfg, seed_key):
        max_time=max(float(np.max(readout_time)),1e-9)
        earlyness=1.0-np.asarray(readout_time,float)/max_time
        sigma=(noise_cfg["sigma_base"]+noise_cfg["sigma_time"]*earlyness+
               noise_cfg["sigma_gap"]*np.exp(-np.clip(gap,0,None)/max(noise_cfg["gap_scale"],1e-9)))
        spec=state["spec"]
        # Common random numbers: beta/oracle/model id are deliberately excluded.
        group=str(seed_key[-1]) if seed_key else "unknown"
        stable_seed=SEED0+1009*int(spec["seed_index"])+int(stable_hash(group)[:8],16)%1000000
        rng=np.random.default_rng(stable_seed)
        choice=(np.asarray(states)+rng.normal(0.0,sigma[:,None],size=np.asarray(states).shape)).argmax(axis=1)
        return choice.astype(int),np.asarray(sigma,float)

    m.build_candidate_mu = build_candidate
    m.run_ww = run_ww
    m.run_candidate = run_candidate
    m.apply_time_gap_noise = stable_time_gap_noise
    state["restore"] = lambda: (setattr(m, "build_candidate_mu", original_build),
                                setattr(m, "run_ww", original_run_ww),
                                setattr(m, "run_candidate", original_run_candidate),
                                setattr(m, "apply_time_gap_noise", original_time_gap))
    return state


def attach_identity(trials: pd.DataFrame) -> pd.DataFrame:
    mapping = pd.read_csv(MAP_PATH)
    cols = ["row_index", "analysis_group", "user_id", "subset_stimulus_id", "true_rt", "human_correct"]
    key = mapping[cols].drop_duplicates()
    z = trials.reset_index(names="_order").merge(
        key, left_on=["trial_id", "analysis_group"], right_on=["row_index", "analysis_group"],
        how="left", suffixes=("", "_map"))
    z["_match"] = np.abs(z.true_rt-z.true_rt_map) + 1000*(z.human_correct.astype(bool) != z.human_correct_map.astype(bool))
    z = z.sort_values(["_order", "_match"]).drop_duplicates("_order").sort_values("_order")
    if z.user_id.isna().any() or z._match.max() > 1e-4:
        raise AssertionError("Could not attach participant/stimulus identity exactly")
    z["user_id"] = z.user_id.astype(str)
    z["subset_stimulus_id"] = z.subset_stimulus_id.astype(str)
    return z.drop(columns=["_order", "_match", "row_index", "true_rt_map", "human_correct_map"])


def caf_slope(rt: pd.Series, correct: pd.Series) -> float:
    q = pd.DataFrame({"rt": rt, "ok": correct}).dropna()
    if len(q) < 25:
        return math.nan
    try:
        q["bin"] = pd.qcut(q.rt, 5, labels=False, duplicates="drop")
    except ValueError:
        return math.nan
    z = q.groupby("bin", observed=True).agg(rt=("rt", "mean"), ok=("ok", "mean"))
    return float(np.polyfit(z.rt, z.ok, 1)[0]) if len(z) >= 3 else math.nan


def effects(q: pd.DataFrame, rt: str, correct: str) -> dict[str, float]:
    by = q.groupby("congruency").agg(rt=(rt, "mean"), acc=(correct, "mean"))
    if not {"congruent", "incongruent"}.issubset(by.index):
        return {"mean_rt": q[rt].mean(), "accuracy": q[correct].mean(), "rt_effect": math.nan,
                "accuracy_effect": math.nan, "rt_tail": math.nan, "caf_slope": math.nan}
    return {"mean_rt": q[rt].mean(), "accuracy": q[correct].mean(),
            "rt_effect": by.loc["incongruent", "rt"]-by.loc["congruent", "rt"],
            "accuracy_effect": by.loc["congruent", "acc"]-by.loc["incongruent", "acc"],
            "rt_tail": np.quantile(q[rt], .95)-np.quantile(q[rt], .5),
            "caf_slope": caf_slope(q[rt], q[correct])}


def build_splits(base: pd.DataFrame, users: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, audit = [], []
    unique = base.drop_duplicates(["user_id", "subset_stimulus_id"])
    for u in users:
        p = unique[unique.user_id.eq(u)].copy()
        # Stratified greedy assignment by congruency and target direction, grouped by stimulus.
        rng = np.random.default_rng(SEED0 + int(stable_hash(u)[:8], 16))
        p["_rand"] = rng.random(len(p))
        p["stratum"] = p.congruency.astype(str) + "_" + p.target_label.astype(str)
        adapt = set()
        for _, s in p.groupby("stratum"):
            adapt.update(s.nsmallest(max(1, round(.25*len(s))), "_rand").subset_stimulus_id)
        p["split"] = np.where(p.subset_stimulus_id.isin(adapt), "adapt", "test")
        rows.append(p[["user_id", "analysis_group", "subset_stimulus_id", "split", "congruency", "target_label"]])
        aa, tt = set(p[p.split.eq("adapt")].subset_stimulus_id), set(p[p.split.eq("test")].subset_stimulus_id)
        original = base[base.user_id.eq(u) & base.seed_index.eq(0) & base.beta.eq(0)]
        for split in ["adapt", "test"]:
            ids = aa if split == "adapt" else tt
            z = original[original.subset_stimulus_id.isin(ids)]
            audit.append({"user_id": u, "analysis_group": z.analysis_group.iloc[0], "split": split,
                          "n_trials": len(z), "n_errors": int((~z.human_correct).sum()),
                          "n_congruent": int(z.congruency.eq("congruent").sum()),
                          "n_incongruent": int(z.congruency.eq("incongruent").sum()),
                          "stimulus_overlap": len(aa & tt)})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(audit)


def add_split(d: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    return d.merge(manifest[["user_id", "subset_stimulus_id", "split"]].drop_duplicates(),
                   on=["user_id", "subset_stimulus_id"], how="inner", validate="many_to_one")


def calibration_loss(q: pd.DataFrame, speed: float, rt_scale: float, acc_scale: float) -> float:
    h, m = effects(q, "true_rt", "human_correct"), effects(q.assign(adj_rt=q.model_rt+speed), "adj_rt", "model_correct")
    return .5*abs(m["rt_effect"]-h["rt_effect"])/rt_scale + .5*abs(m["accuracy_effect"]-h["accuracy_effect"])/acc_scale


def choose_inner_settings(d: pd.DataFrame, outer: str, betas: np.ndarray) -> tuple[float, float, float]:
    train = [u for u in d.user_id.unique() if u != outer]
    scales = []
    for u in train:
        q = d[(d.user_id.eq(u)) & (d.seed_index.eq(0)) & (d.beta.eq(0))]
        h = effects(q, "true_rt", "human_correct")
        scales.append((h["rt_effect"], h["accuracy_effect"]))
    rt_scale = max(float(np.nanstd([x[0] for x in scales])), .02)
    acc_scale = max(float(np.nanstd([x[1] for x in scales])), .02)
    candidates = []
    for lam in [.25, 1.0, 4.0]:
        losses = []
        for u in train:
            ad = d[(d.user_id.eq(u)) & d.split.eq("adapt") & d.seed_index.eq(0)]
            te = d[(d.user_id.eq(u)) & d.split.eq("test") & d.seed_index.eq(0)]
            scores = []
            for b in betas:
                q = ad[ad.beta.eq(b)]
                speed = q.true_rt.mean()-q.model_rt.mean()
                scores.append((calibration_loss(q, speed, rt_scale, acc_scale)+lam*b*b, b, speed))
            _, b, speed = min(scores)
            losses.append(calibration_loss(te[te.beta.eq(b)], speed, rt_scale, acc_scale))
        candidates.append((float(np.mean(losses)), lam))
    return min(candidates)[1], rt_scale, acc_scale


def nested_validation(grid: pd.DataFrame, users: list[str], betas: np.ndarray, seeds: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, pars, predictions = [], [], []
    for fold, u in enumerate(users):
        lam, rt_scale, acc_scale = choose_inner_settings(grid, u, betas)
        group = grid[grid.user_id.eq(u)].analysis_group.iloc[0]
        others = [x for x in users if x != u and grid[grid.user_id.eq(x)].analysis_group.iloc[0] == group]
        raw_beta = []
        for x in others:
            ad0 = grid[(grid.user_id.eq(x)) & grid.split.eq("adapt") & grid.seed_index.eq(0)]
            vals = [(calibration_loss(ad0[ad0.beta.eq(b)], 0, rt_scale, acc_scale), b) for b in betas]
            raw_beta.append(min(vals)[1])
        center = float(np.mean(raw_beta)) if raw_beta else 0.0
        for seed in range(seeds):
            ad = grid[(grid.user_id.eq(u)) & grid.split.eq("adapt") & grid.seed_index.eq(seed)]
            te = grid[(grid.user_id.eq(u)) & grid.split.eq("test") & grid.seed_index.eq(seed)]
            e1 = ad[ad.beta.eq(0)]
            speed1 = float(e1.true_rt.mean()-e1.model_rt.mean())
            enough = int((~e1.human_correct).sum()) >= 5 and e1.congruency.nunique() == 2
            e2_scores = []
            allowed = betas if enough else np.asarray([betas[np.argmin(abs(betas-center))]])
            for b in allowed:
                q = ad[ad.beta.eq(b)]
                speed = float(q.true_rt.mean()-q.model_rt.mean())
                loss = calibration_loss(q, speed, rt_scale, acc_scale) + lam*(b-center)**2
                e2_scores.append((loss, abs(b-center), b, speed))
            _, _, beta2, speed2 = min(e2_scores)
            for model, b, speed in [("E0_group_WR2", 0.0, 0.0), ("E1_speed_only", 0.0, speed1),
                                    ("E2_speed_evidence_control", beta2, speed2)]:
                q = te[te.beta.eq(b)].copy()
                q["pred_rt"] = np.clip(q.model_rt+speed, .15, 2.5)
                q["pred_correct"] = q.model_correct
                h, m = effects(q, "true_rt", "human_correct"), effects(q, "pred_rt", "pred_correct")
                joint = .5*abs(m["rt_effect"]-h["rt_effect"])/rt_scale + .5*abs(m["accuracy_effect"]-h["accuracy_effect"])/acc_scale
                yi = q[q.congruency.eq("incongruent")]
                rows.append({"model": model, "outer_fold": fold, "user_id": u, "analysis_group": group,
                             "seed_index": seed, "speed": speed, "beta": b, "shrinkage_lambda": lam,
                             "rt_scale": rt_scale, "accuracy_scale": acc_scale, "joint_conflict_loss": joint,
                             **{f"human_{k}": v for k,v in h.items()}, **{f"model_{k}": v for k,v in m.items()},
                             "incongruent_error_rate": 1-yi.model_correct.mean(), "n_test": len(q)})
                pars.append({"model": model, "outer_fold": fold, "user_id": u, "analysis_group": group,
                             "seed_index": seed, "speed_i": speed, "evidence_control_i": b,
                             "group_center_beta": center, "shrinkage_lambda": lam,
                             "adapt_errors": int((~e1.human_correct).sum()), "strong_shrinkage_fallback": not enough,
                             "latent_count": 0 if model.startswith("E0") else (1 if model.startswith("E1") else 2)})
                predictions.append(q.assign(model=model, outer_fold=fold, selected_beta=b, speed_i=speed))
    return pd.DataFrame(rows), pd.DataFrame(pars), pd.concat(predictions, ignore_index=True)


def safe_corr(a: pd.Series, b: pd.Series) -> float:
    keep = np.isfinite(a) & np.isfinite(b)
    return float(stats.spearmanr(a[keep], b[keep]).statistic) if keep.sum() >= 3 and a[keep].std() > 0 and b[keep].std() > 0 else math.nan


def participant_bootstrap_ci(p: pd.DataFrame, col: str, seed: int = 17) -> tuple[float,float]:
    users = p.user_id.unique(); rng = np.random.default_rng(seed); vals=[]
    for _ in range(1000):
        draw = rng.choice(users, len(users), replace=True)
        vals.append(np.mean([p[p.user_id.eq(u)][col].mean() for u in draw]))
    return float(np.quantile(vals,.025)), float(np.quantile(vals,.975))


def summarize_models(folds: pd.DataFrame, params: pd.DataFrame, baseline_tail: float) -> pd.DataFrame:
    out=[]
    e0 = folds[folds.model.eq("E0_group_WR2")]
    e1 = folds[folds.model.eq("E1_speed_only")]
    for model,p in folds.groupby("model"):
        ci = participant_bootstrap_ci(p, "joint_conflict_loss")
        rec={"model":model, "joint_conflict_loss":p.joint_conflict_loss.mean(),
             "joint_conflict_loss_ci_low":ci[0], "joint_conflict_loss_ci_high":ci[1],
             "mean_rt_mae":np.mean(abs(p.model_mean_rt-p.human_mean_rt)),
             "rt_effect_mae":np.mean(abs(p.model_rt_effect-p.human_rt_effect)),
             "accuracy_effect_mae":np.mean(abs(p.model_accuracy_effect-p.human_accuracy_effect)),
             "mean_rt_residual_corr":safe_corr(p.model_mean_rt-p.groupby("analysis_group").model_mean_rt.transform("mean"),
                                               p.human_mean_rt-p.groupby("analysis_group").human_mean_rt.transform("mean")),
             "accuracy_within_group_corr_median":np.nanmedian([safe_corr(q.model_accuracy,q.human_accuracy) for _,q in p.groupby("analysis_group")]),
             "accuracy_effect_within_group_corr_median":np.nanmedian([safe_corr(q.model_accuracy_effect,q.human_accuracy_effect) for _,q in p.groupby("analysis_group")]),
             "caf_direction_rate":np.nanmean(np.sign(p.model_caf_slope)==np.sign(p.human_caf_slope)),
             "rt_tail_ratio":np.nanmean(p.model_rt_tail)/max(baseline_tail,1e-9),
             "young_incongruent_error":p[p.analysis_group.eq(GROUPS[0])].incongruent_error_rate.mean(),
             "older_incongruent_error":p[p.analysis_group.eq(GROUPS[1])].incongruent_error_rate.mean()}
        if model=="E2_speed_evidence_control":
            paired=p.merge(e1,on=["user_id","seed_index"],suffixes=("","_e1"))
            rec["loss_reduction_vs_e1"]=1-rec["joint_conflict_loss"]/max(e1.joint_conflict_loss.mean(),1e-9)
            rec["seed_improvement_rate"]=np.mean([q.joint_conflict_loss.mean()<q.joint_conflict_loss_e1.mean() for _,q in paired.groupby("seed_index")])
            rec["participant_improvement_rate"]=np.mean([q.joint_conflict_loss.mean()<q.joint_conflict_loss_e1.mean() for _,q in paired.groupby("user_id")])
            ep=params[params.model.eq(model)]
            rec["beta_boundary_rate"]=np.mean(np.isclose(abs(ep.evidence_control_i),1.0))
            rec["mean_rt_mae_reduction_vs_e0"]=1-rec["mean_rt_mae"]/max(np.mean(abs(e0.model_mean_rt-e0.human_mean_rt)),1e-9)
            rec["pass_upgrade"]=(rec["loss_reduction_vs_e1"]>=.25 and rec["seed_improvement_rate"]>=.8 and
                rec["participant_improvement_rate"]>=.8 and rec["young_incongruent_error"]<=.11 and
                rec["older_incongruent_error"]<=.06 and rec["caf_direction_rate"]>=.9 and
                rec["rt_tail_ratio"]<=1.1 and rec["mean_rt_mae"]<=np.mean(abs(e1.model_mean_rt-e1.human_mean_rt)) and
                rec["mean_rt_mae_reduction_vs_e0"]>=.3 and rec["rt_effect_mae"]<=.06 and rec["beta_boundary_rate"]<=.2)
            failures=[]
            checks=[("loss_reduction",rec["loss_reduction_vs_e1"]>=.25),
                    ("seed_stability",rec["seed_improvement_rate"]>=.8),
                    ("participant_stability",rec["participant_improvement_rate"]>=.8),
                    ("young_conflict_error",rec["young_incongruent_error"]<=.11),
                    ("older_conflict_error",rec["older_incongruent_error"]<=.06),
                    ("caf_direction",rec["caf_direction_rate"]>=.9),
                    ("rt_tail",rec["rt_tail_ratio"]<=1.1),
                    ("mean_rt_vs_e1",rec["mean_rt_mae"]<=np.mean(abs(e1.model_mean_rt-e1.human_mean_rt))),
                    ("mean_rt_reduction",rec["mean_rt_mae_reduction_vs_e0"]>=.3),
                    ("rt_effect_mae",rec["rt_effect_mae"]<=.06),
                    ("beta_boundary",rec["beta_boundary_rate"]<=.2)]
            failures=[name for name,passed in checks if not passed]
            rec["failure_reason"]="passed" if not failures else ";".join(failures)
        out.append(rec)
    return pd.DataFrame(out)


def group_screen(grid: pd.DataFrame, betas: np.ndarray) -> pd.DataFrame:
    rows=[]
    for (seed,beta,group),q in grid.groupby(["seed_index","beta","analysis_group"]):
        h,m=effects(q,"true_rt","human_correct"),effects(q,"model_rt","model_correct")
        inc=q[q.congruency.eq("incongruent")]
        rows.append({"seed_index":seed,"beta":beta,"analysis_group":group,
                     **{f"human_{k}":v for k,v in h.items()},**{f"model_{k}":v for k,v in m.items()},
                     "incongruent_error_rate":1-inc.model_correct.mean(),
                     "early_flanker_dominance":inc.early_flanker_dominance.mean(),
                     "target_recovery_time":inc.target_recovery_time.mean()})
    return pd.DataFrame(rows)


def parameter_recovery(grid: pd.DataFrame, betas: np.ndarray) -> pd.DataFrame:
    rows=[]
    # Recover planted beta from aggregate model signatures, without human labels.
    signatures={}
    for b,q in grid[grid.seed_index.eq(0)].groupby("beta"):
        signatures[b]=np.array([q.model_rt.mean(),q.model_correct.mean(),q[q.congruency.eq("incongruent")].model_correct.mean()])
    scale=np.std(np.stack(list(signatures.values())),axis=0);scale[scale<1e-6]=1
    for planted in betas:
        target=signatures[planted]
        losses={b:np.mean(((v-target)/scale)**2) for b,v in signatures.items()}
        recovered=min(losses,key=losses.get)
        rows.append({"planted_beta":planted,"recovered_beta":recovered,"absolute_error":abs(planted-recovered),
                     "recovered_exactly":planted==recovered})
    return pd.DataFrame(rows)


def oracle_summary(trials: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for (supp,seed,group),q in trials.groupby(["oracle_suppression","seed_index","analysis_group"]):
        h,m=effects(q,"true_rt","human_correct"),effects(q,"model_rt","model_correct")
        inc=q[q.congruency.eq("incongruent")]
        rows.append({"oracle_suppression":supp,"seed_index":seed,"analysis_group":group,
                     "incongruent_error_rate":1-inc.model_correct.mean(),"rt_effect":m["rt_effect"],
                     "accuracy_effect":m["accuracy_effect"],"target_recovery_time":inc.target_recovery_time.mean(),
                     "human_rt_effect":h["rt_effect"],"human_accuracy_effect":h["accuracy_effect"]})
    return pd.DataFrame(rows)


def mediation_summary(trials: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for (mode,beta,seed,group),q in trials.groupby(["wr2_mode","beta","seed_index","analysis_group"]):
        h,m=effects(q,"true_rt","human_correct"),effects(q,"model_rt","model_correct")
        inc=q[q.congruency.eq("incongruent")]
        rows.append({"wr2_mode":mode,"beta":beta,"seed_index":seed,"analysis_group":group,
                     "overall_accuracy":m["accuracy"],"rt_effect":m["rt_effect"],
                     "accuracy_effect":m["accuracy_effect"],"incongruent_error_rate":1-inc.model_correct.mean(),
                     "early_flanker_dominance":inc.early_flanker_dominance.mean(),
                     "target_recovery_time":inc.target_recovery_time.mean(),
                     "human_rt_effect":h["rt_effect"],"human_accuracy_effect":h["accuracy_effect"]})
    return pd.DataFrame(rows)


def plots(screen: pd.DataFrame, folds: pd.DataFrame, params: pd.DataFrame) -> None:
    fig,axs=plt.subplots(1,3,figsize=(11,3.4))
    s=screen.groupby(["analysis_group","beta"],as_index=False).mean(numeric_only=True)
    colors={GROUPS[0]:"#3C6FA8",GROUPS[1]:"#D88C62"}
    for g,q in s.groupby("analysis_group"):
        axs[0].plot(q.beta,q.incongruent_error_rate,marker="o",color=colors[g],label=g)
        axs[1].plot(q.beta,q.target_recovery_time,marker="o",color=colors[g])
    axs[0].set(title="Conflict error dose-response",xlabel="Evidence control beta",ylabel="Error rate");axs[0].legend(frameon=False,fontsize=7)
    axs[1].set(title="Target recovery",xlabel="Evidence control beta",ylabel="Time (s)")
    p=params[params.model.eq("E2_speed_evidence_control")].groupby(["user_id","analysis_group"],as_index=False).mean(numeric_only=True)
    human=folds[folds.model.eq("E2_speed_evidence_control")].groupby("user_id",as_index=False).mean(numeric_only=True)
    p=p.merge(human[["user_id","human_rt_effect","human_accuracy_effect"]],on="user_id")
    axs[2].scatter(p.evidence_control_i,p.human_rt_effect,c=p.analysis_group.map(colors))
    axs[2].set(title="Individual control and human conflict",xlabel="Evidence control beta",ylabel="Human RT effect (s)")
    for ax in axs: ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout();fig.savefig(OUT/"figures_publication/evidence_mapping_validation_overview.png",dpi=300);plt.close(fig)

    e=folds[folds.model.eq("E2_speed_evidence_control")].groupby(["user_id","analysis_group"],as_index=False).mean(numeric_only=True)
    fig,axs=plt.subplots(1,2,figsize=(8,3.5))
    for ax,key,title in [(axs[0],"rt_effect","RT congruency effect"),(axs[1],"accuracy_effect","Accuracy congruency effect")]:
        ax.scatter(e[f"human_{key}"],e[f"model_{key}"],c=e.analysis_group.map(colors),s=34)
        lo=min(ax.get_xlim()[0],ax.get_ylim()[0]);hi=max(ax.get_xlim()[1],ax.get_ylim()[1]);ax.plot([lo,hi],[lo,hi],color="black",lw=1)
        ax.set(xlabel="Human",ylabel="E2",title=title);ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout();fig.savefig(OUT/"figures_publication/participant_congruency_effects.png",dpi=300);plt.close(fig)


def trajectory_summary(captures: list[dict[str,Any]], data: dict[str,Any]) -> pd.DataFrame:
    rows=[];cache=data["cache"]
    for cap in captures:
        if cap["wr2_mode"]!="recomputed" or cap["seed_index"]!=0 or cap["beta"] not in {-1.0,0.0,1.0}: continue
        group=cap["analysis_group"];mask=cache["analysis_group"].astype(str)==group
        target=cache["target_labels"][mask].astype(int);flanker=cache["flanker_labels"][mask].astype(int)
        cong=np.where(cache["congruency"][mask].astype(int)==0,"congruent","incongruent")
        traj=cap["trajectory"];idx=np.arange(len(traj))[:,None];times=np.arange(traj.shape[1])[None,:]
        tv=traj[idx,times,target[:,None]];fv=traj[idx,times,flanker[:,None]]
        for condition in ["congruent","incongruent"]:
            keep=cong==condition
            for ti in range(traj.shape[1]):
                rows.append({"analysis_group":group,"beta":cap["beta"],"congruency":condition,"time":ti*.01,
                             "target_state":float(tv[keep,ti].mean()),"flanker_state":float(fv[keep,ti].mean())})
    return pd.DataFrame(rows).drop_duplicates(["analysis_group","beta","congruency","time"])


def plot_trajectories(traj: pd.DataFrame) -> None:
    fig,axs=plt.subplots(2,3,figsize=(11,6),sharex=True,sharey=True)
    for ri,g in enumerate(GROUPS):
        for ci,beta in enumerate([-1.0,0.0,1.0]):
            q=traj[(traj.analysis_group.eq(g))&traj.beta.eq(beta)&traj.congruency.eq("incongruent")]
            axs[ri,ci].plot(q.time,q.target_state,label="Target",color="#3C6FA8")
            axs[ri,ci].plot(q.time,q.flanker_state,label="Flanker",color="#D95F59")
            axs[ri,ci].set_title(f"{g}, beta={beta:+.1f}",fontsize=9);axs[ri,ci].spines[["top","right"]].set_visible(False)
    axs[0,0].legend(frameon=False);fig.supxlabel("Time (s)");fig.supylabel("Wong-Wang state")
    fig.tight_layout();fig.savefig(OUT/"figures_publication/target_flanker_ww_trajectories.png",dpi=300);plt.close(fig)


def validate(mode: str, users: list[str], seeds: int) -> None:
    required=["group_evidence_tilt_screen.csv","full_ww_control_grid_predictions.csv","individual_fold_seed_metrics.csv",
              "individual_evidence_parameters.csv","leakage_audit.csv","oracle_diagnostic_comparison.csv",
              "mechanism_identifiability.csv","wr2_mediation_ablation.csv","participant_stimulus_split_manifest.csv",
              "evidence_energy_audit.csv","parameter_recovery.csv","model_upgrade_summary.csv"]
    for f in required:
        p=OUT/"metrics"/f
        if not p.exists() or p.stat().st_size==0: raise AssertionError(f"Missing output {f}")
    leak=pd.read_csv(OUT/"metrics/leakage_audit.csv")
    if leak.stimulus_overlap.max()!=0: raise AssertionError("Adapt/test stimulus leakage")
    energy=pd.read_csv(OUT/"metrics/evidence_energy_audit.csv")
    if energy.relative_error_max.max()>.01: raise AssertionError("Evidence RMS invariant failed")
    pars=pd.read_csv(OUT/"metrics/individual_evidence_parameters.csv")
    if pars.latent_count.max()>2: raise AssertionError("More than two participant latent variables")
    if pars.user_id.nunique()!=len(users) or pars.seed_index.nunique()!=seeds: raise AssertionError("Incomplete folds/seeds")


def main() -> None:
    a=parse_args();ensure_dirs();shutil.copy2(Path(__file__),OUT/"scripts"/Path(__file__).name)
    m=load_base();m.check_inputs();data=m.load_inputs();selected_noise=m.selected_time_gap_params(data["readout_rank"])
    betas=FULL_BETAS if a.mode=="full" else np.array([-1.0,0.0,1.0])
    seeds=a.seeds or (10 if a.mode=="full" else 2)
    config={"mode":a.mode,"betas":betas.tolist(),"seeds":seeds,"wr2":WR2,"age_noise":AGE_NOISE,
            "layer_depth":LAYER_DEPTH,"input_hash":file_hash(BASE/"evidence_cache/representative_subset_layerwise_evidence.npz"),
            "code_hash":file_hash(Path(__file__))}
    cache_id=stable_hash(config);cache_path=OUT/"cache"/f"control_grid_{cache_id}.csv.gz"
    energy_cache=OUT/"cache"/f"control_grid_energy_{cache_id}.csv.gz"
    mediation_cache=OUT/"cache"/f"control_grid_mediation_{cache_id}.csv.gz"
    state=install_overrides(m)
    if cache_path.exists() and energy_cache.exists() and mediation_cache.exists() and not a.force:
        grid=pd.read_csv(cache_path,dtype={"user_id":str,"subset_stimulus_id":str})
        state["energy"].append(pd.read_csv(energy_cache))
        state["mediation"].append(pd.read_csv(mediation_cache))
    else:
        frames=[]
        for seed in range(seeds):
            for beta in betas:
                spec=make_spec(float(beta),seed)
                trials,*_=m.run_candidate(data,spec,selected_noise)
                frames.append(attach_identity(trials).assign(beta=beta,seed_index=seed,oracle_suppression=np.nan))
        grid=pd.concat(frames,ignore_index=True);grid.to_csv(cache_path,index=False,compression="gzip")
        pd.concat(state["energy"],ignore_index=True).to_csv(energy_cache,index=False,compression="gzip")
        pd.concat(state["mediation"],ignore_index=True).to_csv(mediation_cache,index=False,compression="gzip")
    users=sorted(grid.user_id.unique())
    if a.mode=="smoke": users=[u for g in GROUPS for u in sorted(grid[grid.analysis_group.eq(g)].user_id.unique())[:2]]
    grid=grid[grid.user_id.isin(users)].copy()
    manifest,leak=build_splits(grid,users);grid=add_split(grid,manifest)
    screen=group_screen(grid,betas)
    recovery=parameter_recovery(grid,betas)
    ident=screen.groupby(["analysis_group","beta"],as_index=False).mean(numeric_only=True)
    ident["error_monotonic_direction"]=ident.groupby("analysis_group").incongruent_error_rate.transform(lambda x: np.sign(stats.spearmanr(ident.loc[x.index,"beta"],x).statistic))
    zero_energy=pd.concat(state["energy"],ignore_index=True)
    zero_energy=zero_energy[zero_energy.beta.eq(0)]
    zero_reproduction_max_error=float(zero_energy.relative_error.max()) if len(zero_energy) else math.nan
    ident["beta_zero_rms_reproduction_max_error"]=zero_reproduction_max_error
    folds,params,preds=nested_validation(grid,users,betas,seeds)
    baseline_tail=folds[folds.model.eq("E0_group_WR2")].model_rt_tail.mean()
    summary=summarize_models(folds,params,baseline_tail)
    # Always regenerate three representative trajectories, including cache-resume runs.
    for beta in [-1.0,0.0,1.0]:
        spec=make_spec(beta,0)
        m.run_candidate(data,spec,selected_noise)
    # Rerun the same tilted evidence with the original WR2 control strength held fixed.
    # This separates the direct evidence effect from the indirect schedule response.
    mediation_frames=[grid[grid.seed_index.eq(0)].assign(wr2_mode="recomputed")]
    for beta in betas:
        spec=make_spec(float(beta),0);spec["wr2_mode"]="frozen"
        trials,*_=m.run_candidate(data,spec,selected_noise)
        mediation_frames.append(attach_identity(trials).assign(beta=beta,seed_index=0,
                                                                oracle_suppression=np.nan,wr2_mode="frozen"))
    mediation_behavior=mediation_summary(pd.concat(mediation_frames,ignore_index=True))
    # Oracle is deliberately small and diagnostic-only; all levels use paired seed 0.
    oracle_frames=[]
    for supp in [0.0,.1,.2,.3]:
        spec=make_spec(0.0,0,oracle=supp)
        trials,*_=m.run_candidate(data,spec,selected_noise)
        oracle_frames.append(attach_identity(trials).assign(seed_index=0,oracle_suppression=supp))
    oracle=oracle_summary(pd.concat(oracle_frames,ignore_index=True))
    energy_raw=pd.concat(state["energy"],ignore_index=True)
    energy=energy_raw.groupby(["model_config_id","analysis_group","beta","wr2_mode"],as_index=False).agg(
        n_trials=("trial_local_index","size"),baseline_rms_mean=("baseline_rms","mean"),
        tilted_rms_before_mean=("tilted_rms_before","mean"),tilted_rms_after_mean=("tilted_rms_after","mean"),
        relative_error_mean=("relative_error","mean"),relative_error_max=("relative_error","max"))
    mediation_raw=pd.concat(state["mediation"],ignore_index=True)
    metrics=OUT/"metrics"
    screen.to_csv(metrics/"group_evidence_tilt_screen.csv",index=False)
    grid.to_csv(metrics/"full_ww_control_grid_predictions.csv",index=False)
    folds.to_csv(metrics/"individual_fold_seed_metrics.csv",index=False)
    params.to_csv(metrics/"individual_evidence_parameters.csv",index=False)
    leak.to_csv(metrics/"leakage_audit.csv",index=False)
    manifest.to_csv(metrics/"participant_stimulus_split_manifest.csv",index=False)
    oracle.to_csv(metrics/"oracle_diagnostic_comparison.csv",index=False)
    ident.to_csv(metrics/"mechanism_identifiability.csv",index=False)
    mediation_behavior.to_csv(metrics/"wr2_mediation_ablation.csv",index=False)
    energy.to_csv(metrics/"evidence_energy_audit.csv",index=False)
    recovery.to_csv(metrics/"parameter_recovery.csv",index=False)
    summary.to_csv(metrics/"model_upgrade_summary.csv",index=False)
    preds.to_csv(metrics/"heldout_trial_predictions.csv",index=False)
    traj=trajectory_summary(state["captures"],data)
    traj.to_csv(metrics/"target_flanker_trajectory_summary.csv",index=False)
    (metrics/"run_config.json").write_text(json.dumps({**config,"cache_id":cache_id},indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    plots(screen,folds,params);plot_trajectories(traj)
    e2=summary[summary.model.eq("E2_speed_evidence_control")].iloc[0]
    base0=screen[screen.beta.eq(0)].incongruent_error_rate.mean(); best=screen.groupby("beta").incongruent_error_rate.mean().min()
    direct=mediation_raw.groupby("beta").direct_mu_rms_change.mean(); total=mediation_raw.groupby("beta").total_mu_rms_change.mean()
    oracle_gain=oracle[oracle.oracle_suppression.eq(0)].incongruent_error_rate.mean()-oracle[oracle.oracle_suppression.eq(.3)].incongruent_error_rate.mean()
    lines=["# WR2 上游证据映射个体差异验证总结","",f"- 运行模式：{a.mode}",f"- 参与者：{len(users)}",f"- 配对噪声种子：{seeds}",
           f"- E2 是否通过升级标准：{bool(e2.get('pass_upgrade',False))}","","## 关键回答","",
           f"- 上游 tilt 是否可行：组网格最佳冲突错误率由 {base0:.3f} 变为 {best:.3f}；完整判断见可识别性表。",
           f"- E2 是否优于 E1：联合冲突损失相对变化 {float(e2.get('loss_reduction_vs_e1',math.nan)):.1%}。",
           f"- 改善路径：固定 WR2 时的直接变化与重算 WR2 后的总变化均已输出；平均直接/总变化比为 {float((direct/total.replace(0,np.nan)).mean()):.3f}。",
           f"- Oracle 诊断：30%早期干扰抑制使冲突错误率变化 {oracle_gain:+.3f}；仅作为VGG信息来源上限，不参与模型选择。","",
           f"- 未升级原因：{e2.get('failure_reason','未记录')}。","",
           "## 结论边界","","- 本分析是新参与者使用25%刺激校准后对其余75%刺激的预测，不是零样本预测。",
           "- 若E2未通过，按预注册停止规则收口，不增加第三个个体潜变量。"]
    (OUT/"summaries/final_chinese_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (OUT/"logs/run_log.txt").write_text(json.dumps({**config,"users":users,"cache_id":cache_id},indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    validate(a.mode,users,seeds)
    print(f"completed: {OUT}")


if __name__ == "__main__":
    main()
