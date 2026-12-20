#!/usr/bin/env python3
"""Strict four-model test of stimulus-linked conflict recovery in Flanker.

The recovery signal is constructed from model evidence only. Human RT,
correctness, and response are available solely to select the single recovery
strength on outer-training participants and to evaluate held-out participants.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

from project_paths import PROJECT_ROOT
from run_flanker_measurement_mechanism_followup import (
    BASE,
    DUAL_DIR,
    GROUPS,
    classify_error_source,
    evaluate_candidates,
    evaluate_fold_stability,
    file_sha256,
    first_passage_readout,
    load_human_with_stimulus,
    make_common_random_draws,
    normalize_congruency,
    restrict_to_upstream_test_trials,
    stable_hash,
    subject_equal_group_profile,
    summarize_seed_stability,
)


UPSTREAM_SCRIPT = PROJECT_ROOT / "code/scripts/run_wr2_upstream_evidence_mapping_individual_validation.py"
UPSTREAM_SPLITS = BASE / "wr2_upstream_evidence_mapping_individual_validation/metrics/participant_stimulus_split_manifest.csv"
EVIDENCE_CACHE = BASE / "evidence_cache/representative_subset_layerwise_evidence.npz"
DEFAULT_OUTPUT_ROOT = BASE / "trial_variable_conflict_recovery"
FAMILIES = ("current", "fixed_recovery", "trial_varying_recovery", "shuffled_placebo")
ALPHA_GRID = (0.10, 0.25, 0.40)
DT = 0.01
N_SEEDS = 10
SEED0 = 20260721
BASELINE_ID = "current"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--mode", choices=["smoke", "full"], default="full")
    p.add_argument("--seeds", type=int, default=None)
    return p.parse_args()


def load_upstream_module():
    spec = importlib.util.spec_from_file_location("trial_recovery_upstream", UPSTREAM_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {UPSTREAM_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["trial_recovery_upstream"] = mod
    spec.loader.exec_module(mod)
    return mod


def compute_recovery_raw(
    mu_current: np.ndarray,
    mu_final: np.ndarray,
    target: Iterable[int],
    flanker: Iterable[int],
    *,
    early_steps: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evidence-only early-to-late recovery; no behavioral columns accepted."""
    current = np.asarray(mu_current, float)
    final = np.asarray(mu_final, float)
    target = np.asarray(target, int)
    flanker = np.asarray(flanker, int)
    if current.shape != final.shape or current.ndim != 3:
        raise ValueError("Current and final evidence must share trial × time × class shape")
    n, steps, classes = current.shape
    if len(target) != n or len(flanker) != n:
        raise ValueError("Label and evidence lengths differ")
    hi = int(np.clip(early_steps, 1, steps))
    early_mean = current[:, :hi].mean(axis=1)
    final_mean = final[:, -1]
    competitor = flanker.copy()
    congruent = target == flanker
    if congruent.any():
        masked = early_mean[congruent].copy()
        masked[np.arange(congruent.sum()), target[congruent]] = -np.inf
        competitor[congruent] = masked.argmax(axis=1)
    rows = np.arange(n)
    early_margin = early_mean[rows, target] - early_mean[rows, competitor]
    late_margin = final_mean[rows, target] - final_mean[rows, competitor]
    return (late_margin - early_margin).astype(np.float32), early_margin.astype(np.float32), late_margin.astype(np.float32)


def fit_recovery_scaler(raw: Iterable[float]) -> tuple[float, float]:
    values = np.asarray(list(raw), float)
    values = values[np.isfinite(values)]
    if len(values) < 4:
        raise ValueError("Too few training recovery values")
    center = float(np.median(values))
    q25, q75 = np.quantile(values, [0.25, 0.75])
    scale = float(max(q75 - q25, 1e-6))
    return center, scale


def apply_recovery_scaler(raw: Iterable[float], center: float, scale: float) -> np.ndarray:
    z = (np.asarray(list(raw), float) - float(center)) / max(float(scale), 1e-6)
    return (2.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))).astype(np.float32)


def make_stimulus_placebo(
    amplitude: Iterable[float],
    stimulus_id: Iterable[str],
    group: Iterable[str],
    congruency: Iterable[int],
    *,
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Shuffle unique-stimulus amplitudes within age × congruency strata."""
    frame = pd.DataFrame(
        {
            "amplitude": np.asarray(list(amplitude), float),
            "stimulus_id": pd.Series(list(stimulus_id)).astype(str),
            "analysis_group": list(group),
            "congruency": np.asarray(list(congruency), int),
        }
    )
    unique = frame.groupby(["analysis_group", "congruency", "stimulus_id"], as_index=False).agg(
        amplitude=("amplitude", "mean"), repeat_count=("amplitude", "size")
    )
    unique["shuffled_amplitude"] = np.nan
    rng = np.random.default_rng(int(seed))
    # Equal-repeat strata preserve both the unique-stimulus and trial-weighted
    # amplitude distributions exactly.
    for _, idx in unique.groupby(["analysis_group", "congruency", "repeat_count"]).groups.items():
        idx = np.asarray(list(idx), int)
        unique.loc[idx, "shuffled_amplitude"] = rng.permutation(unique.loc[idx, "amplitude"].to_numpy(float))
    out = frame.merge(
        unique[["analysis_group", "congruency", "stimulus_id", "shuffled_amplitude"]],
        on=["analysis_group", "congruency", "stimulus_id"],
        how="left",
        validate="many_to_one",
    ).shuffled_amplitude.to_numpy(float)
    audit = []
    for (g, c), p in frame.assign(shuffled=out).groupby(["analysis_group", "congruency"]):
        audit.append(
            {
                "analysis_group": g,
                "congruency": int(c),
                "n_trials": len(p),
                "original_mean": float(p.amplitude.mean()),
                "shuffled_mean": float(p.shuffled.mean()),
                "original_sd": float(p.amplitude.std(ddof=0)),
                "shuffled_sd": float(p.shuffled.std(ddof=0)),
                "distribution_max_abs_diff": float(np.max(np.abs(np.sort(p.amplitude) - np.sort(p.shuffled)))),
                "trial_alignment_correlation": float(np.corrcoef(p.amplitude, p.shuffled)[0, 1]) if p.amplitude.std() > 0 else np.nan,
            }
        )
    return out.astype(np.float32), pd.DataFrame(audit)


def blend_recovery(
    mu_current: np.ndarray,
    mu_final: np.ndarray,
    amplitude: Iterable[float],
    late_gate: Iterable[float],
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    current = np.asarray(mu_current, np.float32)
    final = np.asarray(mu_final, np.float32)
    amp = np.asarray(list(amplitude), np.float32)
    gate = np.asarray(list(late_gate), np.float32)
    if current.shape != final.shape or current.shape[:2] != (len(amp), len(gate)):
        raise ValueError("Recovery blend dimensions do not align")
    blend = np.clip(float(alpha) * amp[:, None] * gate[None, :], 0.0, 0.90).astype(np.float32)
    recovered = current * (1.0 - blend[:, :, None]) + final * blend[:, :, None]
    return recovered.astype(np.float32), blend


def build_cache_index(data: dict[str, Any], human: pd.DataFrame) -> pd.DataFrame:
    c = data["cache"]
    cache = pd.DataFrame(
        {
            "row_index": c["row_indices"].astype(int),
            "user_id": c["user_id"].astype(str),
            "subset_stimulus_id": c["subset_stimulus_id"].astype(str),
            "analysis_group": c["analysis_group"].astype(str),
            "congruency": c["congruency"].astype(int),
            "target_label": c["target_labels"].astype(int),
            "flanker_label": c["flanker_labels"].astype(int),
            "cache_index": np.arange(len(c["true_rt"]), dtype=int),
        }
    )
    left = human.copy()
    left["row_index"] = left.trial_id.astype(int)
    left["user_id"] = left.user_id.astype(str)
    left["subset_stimulus_id"] = left.subset_stimulus_id.astype(str)
    keys = [
        "row_index", "user_id", "subset_stimulus_id", "analysis_group",
        "congruency", "target_label", "flanker_label",
    ]
    if left.duplicated(keys).any() or cache.duplicated(keys).any():
        raise ValueError("Stable human/cache identity key is not unique")
    out = left.merge(cache, on=keys, how="left", validate="one_to_one")
    if out.cache_index.isna().any():
        raise ValueError("Human/cache complete-key mapping is incomplete")
    return out


def raw_uncertainty_components(mu: np.ndarray, hi: int) -> tuple[np.ndarray, np.ndarray]:
    logits = mu[:, :hi] - mu[:, :hi].max(axis=2, keepdims=True)
    prob = np.exp(logits)
    prob /= np.maximum(prob.sum(axis=2, keepdims=True), 1e-9)
    entropy = -(prob * np.log(np.maximum(prob, 1e-9))).sum(axis=2).mean(axis=1)
    ordered = np.sort(mu[:, :hi], axis=2)
    negative_gap = -(ordered[:, :, -1] - ordered[:, :, -2]).mean(axis=1)
    return entropy, negative_gap


def train_scaled_layers(
    raw_layers: dict[str, np.ndarray], train_mask: np.ndarray
) -> tuple[dict[str, np.ndarray], list[dict[str, float]]]:
    out, rows = {}, []
    for layer, arr in raw_layers.items():
        x = np.asarray(arr, np.float32)
        centered = x - x.mean(axis=1, keepdims=True)
        class_sd = centered.std(axis=1)
        scale = float(class_sd[train_mask].mean())
        scale = 1.0 if not np.isfinite(scale) or scale < 1e-6 else scale
        out[layer] = (centered / scale).astype(np.float32)
        rows.append({"statistic": "layer_gap_scale", "layer": layer, "value": scale})
    return out, rows


def prepare_fold_evidence(
    u,
    m,
    data: dict[str, Any],
    indexed: pd.DataFrame,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    cache_idx = indexed.cache_index.to_numpy(int)
    raw_layers = {
        layer: np.asarray(data["cache"][f"evidence_{layer}"], np.float32)[cache_idx]
        for layer in ("conv3", "conv4", "conv5", "pooled", "final")
    }
    layers, stats_rows = train_scaled_layers(raw_layers, train_mask)
    current_eval = np.empty((len(indexed), m.TIME_STEPS, 4), np.float32)
    final_eval = np.empty_like(current_eval)
    low_df = m.schedule_df_from_params(
        u.WR2["compression_low"], u.WR2["late_shift_ms"], u.WR2["transition_width"], u.WR2["early_phase_shortening_ms"]
    )
    high_df = m.schedule_df_from_params(
        u.WR2["compression_high"], u.WR2["late_shift_ms"], u.WR2["transition_width"], u.WR2["early_phase_shortening_ms"]
    )
    for group in GROUPS:
        group_mask = indexed.analysis_group.eq(group).to_numpy()
        group_train = train_mask[group_mask]
        gp = data["group_params"][group]
        group_layers = {key: value[group_mask] for key, value in layers.items()}
        low = m.deterministic_schedule_mu(group_layers, low_df, float(gp["evidence_gain"]))
        high = m.deterministic_schedule_mu(group_layers, high_df, float(gp["evidence_gain"]))
        entropy, negative_gap = raw_uncertainty_components(low, max(1, int(u.WR2["score_window_s"] / m.DT)))
        components = []
        for name, values in (("entropy", entropy), ("negative_gap", negative_gap)):
            center = float(values[group_train].mean())
            scale = float(values[group_train].std())
            scale = 1.0 if not np.isfinite(scale) or scale < 1e-12 else scale
            components.append((values - center) / scale)
            stats_rows.extend(
                [
                    {"statistic": f"uncertainty_{name}_mean", "layer": group, "value": center},
                    {"statistic": f"uncertainty_{name}_sd", "layer": group, "value": scale},
                ]
            )
        score = (components[0] + components[1]) / 2.0
        theta = float(np.quantile(score[group_train], u.WR2["theta_quantile"]))
        strength = m.sigmoid((score - theta) / u.WR2["temp"]).astype(np.float32)
        current_eval[group_mask] = low + strength[:, None, None] * (high - low)
        final_eval[group_mask] = np.repeat(
            (group_layers["final"] * float(gp["evidence_gain"]))[:, None, :], m.TIME_STEPS, axis=1
        )
        stats_rows.append({"statistic": "uncertainty_theta", "layer": group, "value": theta})
    raw, early, late = compute_recovery_raw(
        current_eval,
        final_eval,
        indexed.target_label,
        indexed.flanker_label,
        early_steps=max(1, int(0.15 / m.DT)),
    )
    late_gate = np.clip(low_df["pooled"].to_numpy(float) + low_df["final"].to_numpy(float), 0.0, 1.0).astype(np.float32)
    signal = indexed[["trial_uid", "user_id", "analysis_group", "congruency", "subset_stimulus_id", "target_label", "flanker_label"]].copy()
    signal["recovery_raw"] = raw
    signal["early_margin"] = early
    signal["late_margin"] = late
    return current_eval, final_eval, late_gate, signal, pd.DataFrame(stats_rows)


def make_timing_draws(human: pd.DataFrame, data: dict[str, Any], seed: int) -> pd.DataFrame:
    ordered = human[["trial_uid", "analysis_group"]].drop_duplicates().sort_values("trial_uid").reset_index(drop=True)
    common = make_common_random_draws(human, seed)[["trial_uid", "execution_draw"]]
    rng = np.random.default_rng(SEED0 + 70001 + 997 * int(seed))
    t0 = np.zeros(len(ordered), float)
    for group in GROUPS:
        idx = ordered.analysis_group.eq(group).to_numpy()
        sd = float(data["t0_sd"][group])
        noise = np.clip(rng.normal(0.0, sd, idx.sum()), -2.5 * sd, 2.5 * sd)
        t0[idx] = float(data["t0_mean"][group]) + noise
    ordered["t0_draw"] = t0
    return ordered.merge(common, on="trial_uid", how="left", validate="one_to_one")


def run_prediction(
    m,
    data: dict[str, Any],
    human: pd.DataFrame,
    mu_current: np.ndarray,
    mu_final: np.ndarray,
    late_gate: np.ndarray,
    amplitude: np.ndarray,
    *,
    family: str,
    alpha: float,
    seed: int,
    timing: pd.DataFrame,
) -> pd.DataFrame:
    if family == "current":
        mu, blend = mu_current, np.zeros(mu_current.shape[:2], np.float32)
    else:
        mu, blend = blend_recovery(mu_current, mu_final, amplitude, late_gate, alpha)
    parts = []
    timing = timing.set_index("trial_uid")
    for group in GROUPS:
        mask = human.analysis_group.eq(group).to_numpy()
        p = human.loc[mask].copy().reset_index(drop=True)
        gp = data["group_params"][group]
        out = m.run_ww(
            torch.as_tensor(mu[mask], dtype=torch.float32),
            time_steps=m.TIME_STEPS,
            dt_ms=int(m.DT * 1000),
            threshold=float(gp["threshold"]),
            noise_ampa=float({"young_20_29": 0.003, "older_80_89": 0.006}[group]),
            device="cpu",
            seed=SEED0 + 1009 * int(seed),
            readout_mode="baseline",
            t0_seconds=0.25,
            choice_temperature=0.01,
        )
        traj = np.asarray(out["trajectory"], np.float32)
        fp = first_passage_readout(
            traj,
            float(gp["threshold"]),
            dt=m.DT,
            min_decision_time=float(gp["min_decision_time"]),
        )
        td = timing.loc[p.trial_uid]
        p["candidate_id"] = family
        p["seed_id"] = int(seed)
        p["alpha"] = float(alpha)
        p["recovery_amplitude"] = amplitude[mask]
        p["recovery_blend_mean"] = blend[mask].mean(axis=1)
        p["final_choice"] = fp.choice
        p["model_correct"] = fp.choice == p.target_label.to_numpy(int)
        p["readout_time"] = fp.time
        p["model_rt"] = np.clip(fp.time + td.t0_draw.to_numpy(float) + td.execution_draw.to_numpy(float), 0.15, 2.5)
        p["stop_step"] = fp.step
        p["deadline_response"] = fp.deadline_response
        p["error_source"] = classify_error_source(traj, fp.step, fp.choice, p.target_label)
        p["post_stop_flip"] = False
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def continuous_score(pred: pd.DataFrame) -> float:
    scores = []
    for (group, cong), p in pred.groupby(["analysis_group", "congruency"]):
        error_gap = abs((1.0 - p.model_correct.mean()) - (1.0 - p.human_correct.mean()))
        w_all = stats.wasserstein_distance(p.true_rt, p.model_rt)
        hc, mc = p[p.human_correct], p[p.model_correct]
        he, me = p[~p.human_correct], p[~p.model_correct]
        w_correct = stats.wasserstein_distance(hc.true_rt, mc.model_rt) if len(hc) > 1 and len(mc) > 1 else w_all
        w_error = stats.wasserstein_distance(he.true_rt, me.model_rt) if len(he) > 1 and len(me) > 1 else w_all
        scores.append(error_gap + w_all + 0.5 * w_correct + 0.5 * w_error)
    return float(np.mean(scores))


def make_fold_signals(
    signal_by_fold: dict[int, pd.DataFrame], splits: pd.DataFrame, seed: int
) -> tuple[dict[int, dict[str, np.ndarray]], pd.DataFrame, pd.DataFrame]:
    rows, placebo_audits, by_fold = [], [], {}
    for fold in sorted(splits.fold.unique()):
        signal = signal_by_fold[int(fold)]
        train_users = set(splits[(splits.fold.eq(fold)) & (splits.role.eq("train"))].user_id.astype(str))
        test_users = set(splits[(splits.fold.eq(fold)) & (splits.role.eq("test"))].user_id.astype(str))
        if train_users & test_users:
            raise AssertionError("Participant leakage in recovery scaler")
        train_mask = signal.user_id.astype(str).isin(train_users).to_numpy()
        center, scale = fit_recovery_scaler(signal.loc[train_mask, "recovery_raw"])
        amplitude = apply_recovery_scaler(signal.recovery_raw, center, scale)
        test_mask = signal.user_id.astype(str).isin(test_users).to_numpy()
        shuffled = np.empty(len(signal), np.float32)
        for role_offset, (role, role_mask) in enumerate((("train", train_mask), ("test", test_mask))):
            role_shuffled, audit = make_stimulus_placebo(
                amplitude[role_mask],
                signal.loc[role_mask, "subset_stimulus_id"],
                signal.loc[role_mask, "analysis_group"],
                signal.loc[role_mask, "congruency"],
                seed=SEED0 + 5003 * int(seed) + 37 * int(fold) + role_offset,
            )
            shuffled[role_mask] = role_shuffled
            audit["fold"] = int(fold)
            audit["seed_id"] = int(seed)
            audit["role"] = role
            placebo_audits.append(audit)
        by_fold[int(fold)] = {
            "train_mask": train_mask,
            "test_mask": test_mask,
            "fixed": np.ones(len(signal), np.float32),
            "trial_varying": amplitude,
            "shuffled": shuffled,
        }
        rows.append(
            {
                "fold": int(fold),
                "seed_id": int(seed),
                "center_train_only": center,
                "scale_iqr_train_only": scale,
                "n_train_subjects": len(train_users),
                "n_test_subjects": len(test_users),
                "n_train_trials": int(train_mask.sum()),
                "n_test_trials": int(test_mask.sum()),
            }
        )
    return by_fold, pd.DataFrame(rows), pd.concat(placebo_audits, ignore_index=True)


def select_alphas(
    m,
    data: dict[str, Any],
    human: pd.DataFrame,
    evidence_by_fold: dict[int, dict[str, Any]],
    fold_signals_by_seed: dict[int, dict[int, dict[str, np.ndarray]]],
    alpha_grid: tuple[float, ...],
    calibration_seeds: tuple[int, ...],
    timings: dict[int, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    mapping = {
        "fixed_recovery": "fixed",
        "trial_varying_recovery": "trial_varying",
        "shuffled_placebo": "shuffled",
    }
    reference_signals = fold_signals_by_seed[calibration_seeds[0]]
    for fold, signals in reference_signals.items():
        evidence = evidence_by_fold[int(fold)]
        idx = signals["train_mask"]
        for family, key in mapping.items():
            for alpha in alpha_grid:
                for seed in calibration_seeds:
                    seed_signals = fold_signals_by_seed[seed][fold]
                    p = run_prediction(
                        m,
                        data,
                        human.loc[idx].reset_index(drop=True),
                        evidence["current"][idx],
                        evidence["final"][idx],
                        evidence["late_gate"],
                        seed_signals[key][idx],
                        family=family,
                        alpha=alpha,
                        seed=seed,
                        timing=timings[seed],
                    )
                    rows.append({"fold": fold, "family": family, "alpha": alpha, "seed_id": seed, "train_continuous_score": continuous_score(p)})
    grid = pd.DataFrame(rows)
    mean = grid.groupby(["fold", "family", "alpha"], as_index=False).train_continuous_score.mean()
    selected = mean.sort_values(["fold", "family", "train_continuous_score", "alpha"]).groupby(["fold", "family"], as_index=False).first()
    selected["selected_at_max_boundary"] = np.isclose(selected.alpha, max(alpha_grid))
    return grid, selected


def run_final_predictions(
    m,
    data: dict[str, Any],
    human: pd.DataFrame,
    evidence_by_fold: dict[int, dict[str, Any]],
    fold_signals_by_seed: dict[int, dict[int, dict[str, np.ndarray]]],
    selected: pd.DataFrame,
    seeds: int,
    timings: dict[int, pd.DataFrame],
) -> pd.DataFrame:
    frames = []
    keys = {"fixed_recovery": "fixed", "trial_varying_recovery": "trial_varying", "shuffled_placebo": "shuffled"}
    for fold in sorted(selected.fold.unique()):
        evidence = evidence_by_fold[int(fold)]
        test_mask = fold_signals_by_seed[0][int(fold)]["test_mask"]
        h = human.loc[test_mask].reset_index(drop=True)
        for seed in range(seeds):
            frames.append(
                run_prediction(
                    m,
                    data,
                    h,
                    evidence["current"][test_mask],
                    evidence["final"][test_mask],
                    evidence["late_gate"],
                    np.zeros(test_mask.sum(), np.float32),
                    family="current",
                    alpha=0.0,
                    seed=seed,
                    timing=timings[seed],
                ).assign(outer_fold=int(fold))
            )
            for family, key in keys.items():
                alpha = float(selected[(selected.fold.eq(fold)) & (selected.family.eq(family))].alpha.iloc[0])
                amplitude = fold_signals_by_seed[seed][int(fold)][key][test_mask]
                frames.append(
                    run_prediction(
                        m,
                        data,
                        h,
                        evidence["current"][test_mask],
                        evidence["final"][test_mask],
                        evidence["late_gate"],
                        amplitude,
                        family=family,
                        alpha=alpha,
                        seed=seed,
                        timing=timings[seed],
                    ).assign(outer_fold=int(fold))
                )
    out = pd.concat(frames, ignore_index=True)
    if out.duplicated(["candidate_id", "seed_id", "trial_uid"]).any():
        raise AssertionError("Final recovery predictions contain duplicates")
    expected = len(FAMILIES) * seeds * human.trial_uid.nunique()
    if len(out) != expected:
        raise AssertionError(f"Incomplete final predictions: {len(out)} != {expected}")
    return out


def plot_results(profiles: pd.DataFrame, output: Path) -> None:
    gp = subject_equal_group_profile(profiles)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, (group, cong) in zip(axes.ravel(), [(g, c) for g in GROUPS for c in (0, 1)]):
        h = gp[(gp.source.eq("human")) & (gp.analysis_group.eq(group)) & (gp.congruency.eq(cong)) & (gp.candidate_id.eq("current")) & (gp.seed_id.eq(0))]
        ax.plot(h.rt_bin, h.error_rate, "o-k", lw=2, label="Human")
        for family in FAMILIES:
            p = gp[(gp.source.eq("model")) & (gp.analysis_group.eq(group)) & (gp.congruency.eq(cong)) & (gp.candidate_id.eq(family))]
            p = p.groupby("rt_bin", as_index=False).error_rate.mean()
            ax.plot(p.rt_bin, p.error_rate, "o-", label=family)
        ax.set(title=f"{group} | {'incongruent' if cong else 'congruent'}", xlabel="Relative RT bin", ylabel="Error rate", xticks=[1, 2, 3, 4])
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "error_rate_by_relative_rt_bin.png", dpi=180)
    plt.close(fig)


def make_mechanism_contrasts(seed_metrics: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "continuous_joint_score",
        "young_incongruent_fast_error_gap",
        "young_incongruent_median_rt_gap_s",
    ]
    wide = seed_metrics.pivot(index="seed_id", columns="candidate_id", values=metrics)
    rows = []
    for comparator in ("current", "fixed_recovery", "shuffled_placebo"):
        for metric in metrics:
            delta = wide[metric]["trial_varying_recovery"] - wide[metric][comparator]
            rows.append(
                {
                    "focal": "trial_varying_recovery",
                    "comparator": comparator,
                    "metric": metric,
                    "mean_delta_focal_minus_comparator": float(delta.mean()),
                    "focal_better_seed_rate": float((delta < 0).mean()),
                    "n_seeds": int(delta.notna().sum()),
                }
            )
    return pd.DataFrame(rows)


def make_placebo_superiority_audit(
    seed_metrics: pd.DataFrame, fold_metrics: pd.DataFrame
) -> pd.DataFrame:
    seed_wide = seed_metrics.pivot(index="seed_id", columns="candidate_id", values="continuous_joint_score")
    seed_delta = seed_wide.trial_varying_recovery - seed_wide.shuffled_placebo
    fold_wide = fold_metrics.pivot(
        index=["seed_id", "fold"], columns="candidate_id", values="continuous_score"
    )
    fold_delta = (fold_wide.trial_varying_recovery - fold_wide.shuffled_placebo).rename("delta").reset_index()
    fold_mean = fold_delta.groupby("fold").delta.mean()
    return pd.DataFrame(
        [
            {
                "comparison": "trial_varying_recovery_vs_shuffled_placebo",
                "paired_seed_better_rate": float((seed_delta < 0).mean()),
                "n_paired_seeds": int(seed_delta.notna().sum()),
                "folds_with_better_mean": int((fold_mean < 0).sum()),
                "n_folds": int(fold_mean.notna().sum()),
                "seed_8_of_10_pass": bool(len(seed_delta) >= 10 and (seed_delta < 0).mean() >= 0.8),
                "fold_3_of_4_pass": bool(len(fold_mean) >= 4 and (fold_mean < 0).sum() >= 3),
            }
        ]
    )


def write_summary(
    output: Path,
    model_summary: pd.DataFrame,
    selected: pd.DataFrame,
    placebo: pd.DataFrame,
    contrasts: pd.DataFrame,
    placebo_superiority: pd.DataFrame,
    cells: pd.DataFrame,
) -> None:
    s = model_summary.set_index("candidate_id")
    variable = s.loc["trial_varying_recovery"]
    fixed = s.loc["fixed_recovery"]
    shuffled = s.loc["shuffled_placebo"]
    paired_pass = bool(
        placebo_superiority.seed_8_of_10_pass.iloc[0]
        and placebo_superiority.fold_3_of_4_pass.iloc[0]
    )
    mechanism_pass = bool(
        variable.diagnostic_threshold_status == "PASS"
        and variable.mean_continuous_joint_score < fixed.mean_continuous_joint_score
        and variable.mean_continuous_joint_score < shuffled.mean_continuous_joint_score
        and not selected[selected.family.eq("trial_varying_recovery")].selected_at_max_boundary.any()
        and paired_pass
    )
    corr = float(placebo.trial_alignment_correlation.mean())
    vs_shuffle = contrasts[
        contrasts.comparator.eq("shuffled_placebo")
        & contrasts.metric.eq("continuous_joint_score")
    ].iloc[0]
    fast_vs_shuffle = contrasts[
        contrasts.comparator.eq("shuffled_placebo")
        & contrasts.metric.eq("young_incongruent_fast_error_gap")
    ].iloc[0]
    variable_cells = cells[cells.candidate_id.eq("trial_varying_recovery")]
    congruent_error = variable_cells[variable_cells.congruency.eq(0)].groupby("analysis_group").model_error_rate.mean()
    boundary_count = int(selected[selected.family.eq("trial_varying_recovery")].selected_at_max_boundary.sum())
    lines = [
        "# 试次间冲突恢复机制检验",
        "",
        "## 结论",
        "",
        f"- 试次变化恢复是否通过完整行为门槛：**{'通过' if mechanism_pass else '未通过'}**。",
        f"- 当前模型连续联合分数：{s.loc['current'].mean_continuous_joint_score:.4f}。",
        f"- 固定恢复：{fixed.mean_continuous_joint_score:.4f}；试次变化恢复：{variable.mean_continuous_joint_score:.4f}；随机打乱安慰剂：{shuffled.mean_continuous_joint_score:.4f}。",
        f"- 试次变化恢复的年轻不一致最快 bin 差距为 {variable.mean_fast_error_gap:.1%}，RT 中位数差距为 {variable.mean_young_incongruent_median_gap_s*1000:.0f} ms。",
        f"- 与随机打乱相比，连续联合分数仅改善 {abs(vs_shuffle.mean_delta_focal_minus_comparator):.6f}，{int(vs_shuffle.n_seeds)} 次中 {int(round(vs_shuffle.focal_better_seed_rate*vs_shuffle.n_seeds))} 次更好；快速错误差距仅 {int(round(fast_vs_shuffle.focal_better_seed_rate*fast_vs_shuffle.n_seeds))} 次更好。",
        f"- 安慰剂配对稳定性门槛（至少8/10种子且3/4折）是否通过：{'是' if paired_pass else '否'}。",
        f"- 试次变化恢复在年轻/老年一致条件的模型错误率分别为 {congruent_error.get('young_20_29', np.nan):.1%} 和 {congruent_error.get('older_80_89', np.nan):.1%}。",
        f"- 4 个训练折中有 {boundary_count} 个选择了预设网格的最大恢复强度。",
        f"- 随机打乱后原始对应相关平均为 {corr:.3f}；每个分层的幅度分布保持不变。",
        "",
        "## 判断规则",
        "",
        "- fixed 优于 current，才说明一般性晚期恢复有价值。",
        "- trial-varying 同时优于 fixed 与 shuffled，才支持刺激特异恢复匹配。",
        "- 若 shuffled 同样改善，只能说明增加变异有帮助，不能支持恢复信号。",
        "- 若最快错误差距、RT 中位数、一致条件自然错误、3/4折和8/10种子任一关键门槛失败，则停止扩大这个机制的参数搜索。",
        "",
        "## 限制",
        "",
        "- 恢复信号只使用 VGG/WR2 证据和任务刺激标签，不读取 human RT、correctness 或 response；human 行为只用于训练参与者上的 alpha 选择与测试参与者评价。",
        "- 仓库没有独立保存中央 target 与 flanker 的空间来源证据；final-template 混合仍是响应通道层面的代理机制。",
        "- 本结果仍是相同16名参与者的内部诊断，老年组仅4人。",
    ]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    seeds = args.seeds or (1 if args.mode == "smoke" else N_SEEDS)
    if args.mode == "full" and seeds < N_SEEDS:
        raise ValueError("Full mode requires at least 10 seeds")
    alpha_grid = ALPHA_GRID if args.mode == "full" else (0.10, 0.25)
    calibration_seeds = (0, 1) if args.mode == "full" else (0,)
    output = args.output_root / args.run_id
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)

    human_all = load_human_with_stimulus()
    human = restrict_to_upstream_test_trials(human_all).sort_values("trial_uid").reset_index(drop=True)
    human["congruency"] = normalize_congruency(human.congruency)
    splits = pd.read_csv(DUAL_DIR / "split_manifest.csv", dtype={"user_id": str})
    u = load_upstream_module()
    m = u.load_base()
    data = m.load_inputs()
    human = build_cache_index(data, human).sort_values("trial_uid").reset_index(drop=True)
    timings = {seed: make_timing_draws(human, data, seed) for seed in range(seeds)}

    evidence_by_fold, signal_by_fold, evidence_stats = {}, {}, []
    for fold in sorted(splits.fold.unique()):
        train_users = set(splits[(splits.fold.eq(fold)) & splits.role.eq("train")].user_id.astype(str))
        train_mask = human.user_id.astype(str).isin(train_users).to_numpy()
        current, final, late_gate, fold_signal, fold_stats = prepare_fold_evidence(
            u, m, data, human, train_mask
        )
        evidence_by_fold[int(fold)] = {"current": current, "final": final, "late_gate": late_gate}
        signal_by_fold[int(fold)] = fold_signal
        fold_stats["fold"] = int(fold)
        fold_stats["source"] = "outer_train_participants_only"
        evidence_stats.append(fold_stats)
    evidence_stats = pd.concat(evidence_stats, ignore_index=True)

    fold_signals_by_seed, scaler_frames, placebo_frames = {}, [], []
    for seed in range(seeds):
        fs, scaler, placebo = make_fold_signals(signal_by_fold, splits, seed)
        fold_signals_by_seed[seed] = fs
        scaler_frames.append(scaler)
        placebo_frames.append(placebo)
    scalers = pd.concat(scaler_frames, ignore_index=True)
    placebo_audit = pd.concat(placebo_frames, ignore_index=True)
    if placebo_audit.distribution_max_abs_diff.max() > 1e-7:
        raise AssertionError("Placebo did not preserve amplitude distributions")

    selection_grid, selected = select_alphas(
        m,
        data,
        human,
        evidence_by_fold,
        fold_signals_by_seed,
        tuple(alpha_grid),
        tuple(calibration_seeds),
        timings,
    )
    predictions = run_final_predictions(
        m,
        data,
        human,
        evidence_by_fold,
        fold_signals_by_seed,
        selected,
        seeds,
        timings,
    )
    if not predictions.final_choice.eq(predictions.final_choice.astype(int)).all() or predictions.post_stop_flip.any():
        raise AssertionError("Choice and RT are not coupled to the same first-passage event")
    subject_profiles, cell_metrics, seed_metrics = evaluate_candidates(
        predictions, human, splits, baseline_id=BASELINE_ID
    )
    fold_metrics = evaluate_fold_stability(predictions, human, splits, baseline_id=BASELINE_ID)
    model_summary = summarize_seed_stability(seed_metrics, fold_metrics, baseline_id=BASELINE_ID)
    error_sources = predictions.groupby(
        ["candidate_id", "seed_id", "analysis_group", "congruency", "error_source"], as_index=False
    ).agg(n_trials=("trial_uid", "size"), mean_rt=("model_rt", "mean"), deadline_rate=("deadline_response", "mean"))
    signal_frames = []
    for fold in sorted(splits.fold.unique()):
        signal_out = signal_by_fold[int(fold)].copy()
        signal_out["fold"] = int(fold)
        signal_out["fold_role"] = np.where(
            fold_signals_by_seed[0][int(fold)]["train_mask"], "train", "test"
        )
        signal_out["recovery_amplitude"] = fold_signals_by_seed[0][int(fold)]["trial_varying"]
        signal_frames.append(signal_out)
    signal_out = pd.concat(signal_frames, ignore_index=True)

    config = {
        "run_id": args.run_id,
        "mode": args.mode,
        "seeds": seeds,
        "calibration_seeds": list(calibration_seeds),
        "alpha_grid": list(alpha_grid),
        "families": list(FAMILIES),
        "evaluation_trials": "frozen upstream stimulus-test trials",
        "evidence_calibration": "all layer scales, uncertainty moments, theta, and recovery scaler fit on outer-train participants only",
        "signal_forbidden_inputs": ["human_correct", "human_response", "human_rt", "WW_future_trajectory"],
        "claim_level": "internal diagnostic",
        "ww_seed_by_seed_id": {str(seed): SEED0 + 1009 * seed for seed in range(seeds)},
        "input_hashes": {
            "analysis_script": file_sha256(Path(__file__)),
            "followup_script": file_sha256(PROJECT_ROOT / "code/scripts/run_flanker_measurement_mechanism_followup.py"),
            "upstream_script": file_sha256(UPSTREAM_SCRIPT),
            "evidence_cache": file_sha256(EVIDENCE_CACHE),
            "upstream_splits": file_sha256(UPSTREAM_SPLITS),
            "subject_splits": file_sha256(DUAL_DIR / "split_manifest.csv"),
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__},
    }
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, capture_output=True, check=False)
    config["git_commit"] = git.stdout.strip() if git.returncode == 0 else "unavailable"
    config["config_hash"] = stable_hash(config)
    contrasts = make_mechanism_contrasts(seed_metrics)
    placebo_superiority = make_placebo_superiority_audit(seed_metrics, fold_metrics)

    signal_out.to_csv(output / "recovery_signal_trial_level.csv.gz", index=False, compression="gzip")
    scalers.to_csv(output / "recovery_signal_scalers.csv", index=False)
    evidence_stats.to_csv(output / "evidence_train_only_scalers.csv", index=False)
    placebo_audit.to_csv(output / "placebo_permutation_audit.csv", index=False)
    selection_grid.to_csv(output / "alpha_selection_train_scores.csv", index=False)
    selected.to_csv(output / "fold_selected_parameters.csv", index=False)
    predictions.to_csv(output / "four_model_trial_predictions.csv.gz", index=False, compression="gzip")
    subject_profiles.to_csv(output / "equal_count_subject_profiles.csv", index=False)
    subject_equal_group_profile(subject_profiles).to_csv(output / "equal_count_group_profiles.csv", index=False)
    cell_metrics.to_csv(output / "continuous_joint_cell_metrics.csv", index=False)
    seed_metrics.to_csv(output / "four_model_seed_metrics.csv", index=False)
    fold_metrics.to_csv(output / "four_model_fold_metrics.csv", index=False)
    error_sources.to_csv(output / "error_source_decomposition.csv", index=False)
    model_summary.to_csv(output / "model_summary.csv", index=False)
    contrasts.to_csv(output / "mechanism_contrasts.csv", index=False)
    placebo_superiority.to_csv(output / "placebo_superiority_audit.csv", index=False)
    splits.to_csv(output / "split_manifest.csv", index=False)
    (output / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "input_and_script_hashes.json").write_text(
        json.dumps(config["input_hashes"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_results(subject_profiles, output)
    write_summary(
        output, model_summary, selected, placebo_audit, contrasts,
        placebo_superiority, cell_metrics
    )
    print(output)


if __name__ == "__main__":
    main()
