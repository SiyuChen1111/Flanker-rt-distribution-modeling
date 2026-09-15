#!/usr/bin/env python3
"""M1: conservative trial-level effective-evidence variability pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from itertools import combinations
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/vam-m1-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/vam-m1-cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import wasserstein_distance

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_layerwise_evidence_ww import run_ww  # noqa: E402
from canonical_choice_rt import CANONICAL_CHOICE_RULE, apply_canonical_readout  # noqa: E402
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig  # noqa: E402
from run_corrected_model_all_age_groups import (  # noqa: E402
    load_group_cache,
    normalize_with_reference,
    reference_scales,
)
from run_c0_canonical_h1_h6_audit import (  # noqa: E402
    BASE,
    c0_distances,
    enrich_summary,
    load_human_module,
    matched_behavior_tables,
    normalize_layers,
    raw_layer_arrays,
    summarize_model,
    summarize_trajectories,
    trajectory_audit,
)
from run_c0v2_causal_commitment_audit import identity_gate  # noqa: E402
from run_natural_layer_to_time_var_ww_diagnostic import build_mu_schedule  # noqa: E402
from run_r5_choice_coupled_schedule_optimization import compressed_schedule  # noqa: E402
from run_representative_extreme_age_subset_fitting import (  # noqa: E402
    load_trial_cache,
    subset_cache,
)

MANIFEST_PATH = ROOT / "configs/canonical_baseline_manifest.json"
C0V2_CORE = ROOT / "artifacts/results/c0v2_causal_commitment_baseline_20260813_v2/c0v2_core_trial_level_predictions.csv"
ALL_AGE_ROOT = ROOT / "artifacts/results/all_age_groups_20260806"
ALL_AGE_C0V2 = ROOT / "artifacts/results/c0v2_causal_commitment_baseline_20260813_v2/c0v2_all_age_trial_level_predictions.csv"
ALL_AGE_PARAMS = ALL_AGE_ROOT / "results/all_age_group_parameters.csv"
ALL_AGE_TIMING = ALL_AGE_ROOT / "all_age_model_update_20260807/results/updated_model_parameters_by_age.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/results/m1_evidence_variability_pilot_20260814"
SIGMAS = (0.0, 0.005, 0.010, 0.020, 0.040)
SEEDS = (2026081401, 2026081402, 2026081403, 2026081404, 2026081405)
GROUPS = ("young_20_29", "older_80_89")
AGE_ORDER = ("20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89")
AGE_TO_GROUP = {"20-29": "young_20_29", "80-89": "older_80_89"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--skip-all-age", action="store_true", help="Development-only shortcut.")
    return parser.parse_args()


def load_manifest() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("model_id") != "C0v2_causal_commitment_baseline":
        raise AssertionError("M1 requires C0v2_causal_commitment_baseline as its parent.")
    if manifest["decision_semantics"].get("choice_rule") != "winner_at_commitment_completion":
        raise AssertionError("C0v2 commitment semantics are not active.")
    return manifest


def centered_evidence_noise(shape: tuple[int, ...], sigma: float, seed: int) -> np.ndarray:
    """IID Gaussian draws, centered across trials at each time/channel cell."""
    if sigma == 0:
        return np.zeros(shape, dtype=np.float32)
    rng = np.random.default_rng(seed)
    epsilon = rng.standard_normal(shape, dtype=np.float32)
    epsilon -= epsilon.mean(axis=0, keepdims=True)
    return np.asarray(sigma * epsilon, dtype=np.float32)


def perturb_effective_evidence(base: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
    noise = centered_evidence_noise(tuple(base.shape), sigma, seed)
    perturbed = base.detach().cpu().numpy().astype(np.float32, copy=False) + noise
    if not np.allclose(perturbed.mean(axis=0), base.detach().cpu().numpy().mean(axis=0), atol=2e-7):
        raise AssertionError("Empirical mean evidence trajectory was not preserved.")
    return torch.as_tensor(perturbed, dtype=torch.float32)


def make_base_trial(cache: dict[str, np.ndarray], group: str) -> pd.DataFrame:
    return pd.DataFrame({
        "analysis_group": cache["analysis_group"].astype(str),
        "row_index": cache["row_indices"].astype(np.int64),
        "user_id": cache["user_id"].astype(str),
        "subset_stimulus_id": cache.get("subset_stimulus_id", cache["row_indices"]),
        "target_label": cache["target_labels"].astype(np.int64),
        "flanker_label": cache["flanker_labels"].astype(np.int64),
        "response_label": cache["response_labels"].astype(np.int64),
        "human_correct": cache["human_correct"].astype(bool),
        "true_rt": cache["true_rt"].astype(float),
        "congruency": cache["congruency"].astype(np.int64),
    })


def simulate_from_input(
    base_trial: pd.DataFrame,
    base_input: torch.Tensor,
    cfg: dict,
    sigma: float,
    seed: int,
    manifest: dict,
    device: str,
    *,
    rt_scale: float = 1.0,
    t0_mean: float | None = None,
    t0_sd: float | None = None,
    t0_seed_offset: int = 0,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    effective = perturb_effective_evidence(base_input, sigma, seed)
    outputs = run_ww(
        effective,
        time_steps=int(manifest["time_grid"]["steps"]),
        dt_ms=int(round(float(manifest["time_grid"]["dt_seconds"]) * 1000)),
        threshold=float(cfg["threshold"]), noise_ampa=0.0, device=device,
        seed=int(manifest["random_seed"]), readout_mode="baseline",
        t0_seconds=0.0, choice_temperature=0.01,
    )
    trial = apply_canonical_readout(
        base_trial.copy(), outputs,
        cfg=ReadoutConfig("sustained_crossing", min_decision_time=float(cfg.get("min_decision_time_seconds", cfg.get("min_decision_time", 0.0))), sustained_k=int(cfg["sustained_k"]), margin=float(cfg["margin"])),
        threshold=float(cfg["threshold"]),
        dt_ms=int(round(float(manifest["time_grid"]["dt_seconds"]) * 1000)), t0_seconds=0.0,
    )
    mean = float(cfg["nondecision_time_mean_seconds"] if t0_mean is None else t0_mean)
    sd = float(cfg["nondecision_time_sd_seconds"] if t0_sd is None else t0_sd)
    z = np.clip(np.random.default_rng(int(manifest["random_seed"]) + t0_seed_offset).normal(size=len(trial)), -2.5, 2.5)
    crossed = trial["crossed"].astype(bool).to_numpy()
    trial["raw_decision_time"] = trial["decision_time"].to_numpy(float)
    trial["decision_time"] = trial["raw_decision_time"] * rt_scale
    trial["pred_rt"] = np.where(crossed, np.maximum(trial["decision_time"] + mean + z * sd, 0.05), np.nan)
    trial["model_correct"] = trial["pred_choice"].to_numpy(int) == trial["target_label"].to_numpy(int)
    trial["threshold"] = float(cfg["threshold"])
    trial["t0_mean"] = mean
    trial["t0_sd"] = sd
    trial["sigma"] = sigma
    trial["evidence_seed"] = seed
    trial["choice_rule"] = CANONICAL_CHOICE_RULE
    trial["decision_time_scale"] = rt_scale
    return trial, np.asarray(outputs["trajectory"], dtype=np.float32), effective.numpy()


def core_inputs(manifest: dict) -> dict[str, tuple[pd.DataFrame, torch.Tensor, dict, int]]:
    cache = load_trial_cache(BASE)
    normalized = normalize_layers(raw_layer_arrays(cache), "per_layer_gap_scale")
    result = {}
    for group in GROUPS:
        mask = cache["analysis_group"].astype(str) == group
        group_cache = subset_cache(cache, mask)
        layers = {key: value[mask] for key, value in normalized.items()}
        cfg = manifest["group_parameters"][group]
        schedule = compressed_schedule(
            compression=float(cfg["schedule"]["compression"]),
            late_shift_s=float(cfg["schedule"]["late_shift_seconds"]),
            width_scale=float(cfg["schedule"]["width_scale"]),
            time_steps=int(manifest["time_grid"]["steps"]),
            dt_s=float(manifest["time_grid"]["dt_seconds"]),
        )
        base_input = build_mu_schedule(layers, schedule, float(cfg["evidence_gain"]))
        result[group] = (make_base_trial(group_cache, group), base_input, cfg, 1 if group == "young_20_29" else 0)
    return result


def run_core_sigma(sigma: float, seed: int, inputs: dict, manifest: dict, device: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    frames, states, effective = [], [], []
    for group in GROUPS:
        base, ww_input, cfg, offset = inputs[group]
        trial, trajectory, delivered = simulate_from_input(base, ww_input, cfg, sigma, seed + offset * 100_000, manifest, device, t0_seed_offset=offset)
        frames.append(trial); states.append(trajectory); effective.append(delivered)
    frame = pd.concat(frames, ignore_index=True)
    trajectory = np.concatenate(states)
    delivered = np.concatenate(effective)
    gate = identity_gate(frame, trajectory, manifest)
    gate["crossing_rate"] = float(frame["crossed"].mean())
    gate["mean_evidence_shift_max_abs"] = float(max(np.abs(e.mean(axis=0) - inputs[g][1].numpy().mean(axis=0)).max() for e, g in zip(effective, GROUPS)))
    return frame, trajectory, delivered, gate


def evaluate(frame: pd.DataFrame, trajectory: np.ndarray, delivered: np.ndarray, human_module) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame, dict]:
    tables, _ = matched_behavior_tables(frame, human_module)
    results = {"human": tables["human"], "c0": tables["model"]}
    summary = enrich_summary(pd.DataFrame([summarize_model(results[k], k) for k in ["human", "c0"]]), results)
    distance = c0_distances(summary, results).iloc[0].to_dict()
    model = summary[summary.source.eq("c0")].iloc[0].to_dict()
    traj_trial = trajectory_audit(frame, trajectory, delivered)
    traj_summary = summarize_trajectories(traj_trial)
    curves = []
    for signature, key, value in [("H3_CAF", "h3b", "accuracy"), ("H4_delta", "h4b", "delta_rt_s")]:
        for source in ["human", "c0"]:
            part = results[source][key].groupby("rt_bin", as_index=False).agg(rt_coordinate_s=("mean_rt_s", "mean"), value=(value, "mean"))
            part["signature"] = signature; part["source"] = "matched_human" if source == "human" else "M1"
            curves.append(part)
    human_data = results["human"]["data"]
    model_data = results["c0"]["data"]
    distribution = {}
    for condition in ["congruent", "incongruent"]:
        h = human_data.loc[human_data.congruency.eq(condition) & human_data.correct, "rt_s"].to_numpy(float)
        m = model_data.loc[model_data.congruency.eq(condition) & model_data.correct, "rt_s"].to_numpy(float)
        q = np.quantile(m, [.10, .50, .90, .95, .99])
        distribution.update({
            f"h5_{condition}_sd_pooled_s": float(np.std(m, ddof=1)),
            f"h5_{condition}_q90_s": float(q[2]), f"h5_{condition}_q95_s": float(q[3]), f"h5_{condition}_q99_s": float(q[4]),
            f"h5_{condition}_q95_over_q50": float(q[3] / q[1]),
            f"h5_{condition}_upper_lower_spread_ratio": float((q[3] - q[1]) / (q[1] - q[0])),
            f"h5_wasserstein_{condition}_s": float(wasserstein_distance(h, m)),
        })
    return model, distance, traj_summary, pd.concat(curves, ignore_index=True), distribution


def seed_row(sigma: float, seed: int, model: dict, distance: dict, traj: pd.DataFrame, distribution: dict, gate: dict) -> dict:
    con = traj[traj.scope.eq("congruent")].iloc[0]
    inc = traj[traj.scope.eq("incongruent")].iloc[0]
    row = {"sigma": sigma, "seed": seed, **model, **{k: v for k, v in distance.items() if k not in model}, **distribution}
    row.update({
        "p_any_wrong_leader_congruent": con.p_any_wrong_leader_before_commitment,
        "p_first_wrong_congruent": con.p_first_meaningful_leader_wrong,
        "wrong_peak_congruent": con.mean_wrong_state_peak_before_commitment,
        "distance_to_threshold_congruent": con.median_distance_wrong_peak_to_threshold,
        "target_minus_wrong_commit_congruent": con.mean_target_minus_wrong_at_commitment,
        "wrong_commitment_congruent": con.wrong_commitment_error_proportion,
        "pC_pre_congruent": con.pC_pre_correct_commitment_given_early_wrong,
        "p_any_wrong_leader_incongruent": inc.p_any_wrong_leader_before_commitment,
        "p_first_wrong_incongruent": inc.p_first_meaningful_leader_wrong,
        "wrong_peak_incongruent": inc.mean_wrong_state_peak_before_commitment,
        "distance_to_threshold_incongruent": inc.median_distance_wrong_peak_to_threshold,
        "target_minus_wrong_commit_incongruent": inc.mean_target_minus_wrong_at_commitment,
        "wrong_commitment_incongruent": inc.wrong_commitment_error_proportion,
        "pC_pre": inc.pC_pre_correct_commitment_given_early_wrong,
        "crossing_rate": gate["crossing_rate"], "identity_gate_passed": gate["passed"],
        "mean_evidence_shift_max_abs": gate["mean_evidence_shift_max_abs"],
    })
    return row


def add_inconsistency(seed_metrics: pd.DataFrame, predictions: dict[tuple[float, int], np.ndarray]) -> pd.DataFrame:
    out = seed_metrics.copy()
    out["same_stimulus_response_inconsistency"] = 0.0
    for sigma in sorted(out.sigma.unique()):
        seeds = out.loc[out.sigma.eq(sigma), "seed"].astype(int).tolist()
        if len(seeds) < 2:
            continue
        pair_rates = {(a, b): float(np.mean(predictions[(sigma, a)] != predictions[(sigma, b)])) for a, b in combinations(seeds, 2)}
        for seed in seeds:
            rates = [rate for pair, rate in pair_rates.items() if seed in pair]
            out.loc[out.sigma.eq(sigma) & out.seed.eq(seed), "same_stimulus_response_inconsistency"] = float(np.mean(rates))
    return out


def aggregate_metrics(seed: pd.DataFrame) -> pd.DataFrame:
    numeric = [c for c in seed.select_dtypes(include=[np.number]).columns if c not in {"seed", "sigma"}]
    rows = []
    for sigma, part in seed.groupby("sigma", sort=True):
        row = {"sigma": sigma, "n_seeds": len(part)}
        for column in numeric:
            values = part[column].dropna().to_numpy(float)
            row[f"{column}_mean"] = float(np.mean(values)) if len(values) else np.nan
            row[f"{column}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0 if len(values) else np.nan
            row[f"{column}_min"] = float(np.min(values)) if len(values) else np.nan
            row[f"{column}_max"] = float(np.max(values)) if len(values) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def guardrail_failed(aggregate_row: pd.Series, baseline: pd.Series) -> tuple[bool, str]:
    reasons = []
    if aggregate_row.h3_curve_rmse_mean > baseline.h3_curve_rmse_mean + 0.02:
        reasons.append("H3 CAF RMSE increased by >0.02")
    if aggregate_row.incongruent_error_rate_mean > baseline.incongruent_error_rate_mean + 0.02:
        reasons.append("incongruent error rate increased by >0.02")
    if aggregate_row.pC_pre_mean < baseline.pC_pre_mean - 0.05:
        reasons.append("pC_pre decreased by >0.05")
    if aggregate_row.crossing_rate_min < 0.999:
        reasons.append("crossing rate fell below 0.999")
    return bool(reasons), "; ".join(reasons)


def pareto_flags(frame: pd.DataFrame, x: str, y: str) -> np.ndarray:
    values = frame[[x, y]].to_numpy(float)
    flags = np.ones(len(frame), dtype=bool)
    for i, point in enumerate(values):
        flags[i] = not np.any(np.all(values <= point, axis=1) & np.any(values < point, axis=1))
    return flags


def build_pareto(seed: pd.DataFrame) -> pd.DataFrame:
    out = seed.copy()
    out["h1_congruent_error_distance"] = out["h1_abs_distance"]
    out["h1_repeat_inconsistency_distance"] = np.abs(out["same_stimulus_response_inconsistency"] - 0.057)
    out["h2_rt_cost_distance"] = out["h2_rt_cost_abs_distance_s"]
    out["h2_accuracy_cost_distance"] = out["h2_accuracy_cost_abs_distance"]
    out["h3_caf_rmse"] = out["h3_curve_rmse"]
    out["h4_curve_rmse"] = out["h4_curve_rmse_s"]
    out["h5_skew_distance"] = np.sqrt((out.h5_correct_skew_congruent - 2.758630895387318) ** 2 + (out.h5_correct_skew_incongruent - 2.625796304914087) ** 2)
    out["h5_wasserstein_distance"] = (out.h5_wasserstein_congruent_s + out.h5_wasserstein_incongruent_s) / 2
    out["h6_congruent_estimable"] = out.h6_error_minus_correct_congruent_s.notna()
    out["crossing_validity"] = out.identity_gate_passed & out.crossing_rate.ge(.999)
    out["pareto_h1_h3"] = pareto_flags(out, "h1_congruent_error_distance", "h3_caf_rmse")
    out["pareto_h1_h5"] = pareto_flags(out, "h1_congruent_error_distance", "h5_skew_distance")
    columns = ["sigma", "seed", "h1_congruent_error_distance", "h1_repeat_inconsistency_distance", "h2_rt_cost_distance", "h2_accuracy_cost_distance", "h3_caf_rmse", "h4_curve_rmse", "h5_skew_distance", "h5_wasserstein_distance", "h6_error_minus_correct_congruent_s", "h6_error_minus_correct_incongruent_s", "pC_pre", "crossing_validity", "pareto_h1_h3", "pareto_h1_h5"]
    return out[columns]


def plot_outputs(seed: pd.DataFrame, score: pd.DataFrame, pareto: pd.DataFrame, curves: pd.DataFrame, rt_samples: pd.DataFrame, trajectory: pd.DataFrame, output: Path) -> None:
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
    def error_plot(column: str, ylabel: str, name: str) -> None:
        fig, ax = plt.subplots(figsize=(5.4, 3.8)); x = score.sigma
        ax.errorbar(x, score[f"{column}_mean"], yerr=score[f"{column}_sd"], marker="o", capsize=3)
        ax.set(xlabel="Evidence variability σ", ylabel=ylabel); fig.tight_layout(); fig.savefig(output / name, dpi=220); plt.close(fig)
    error_plot("congruent_error_rate", "Congruent error rate", "01_sigma_vs_congruent_error.png")
    error_plot("same_stimulus_response_inconsistency", "Same-stimulus inconsistency", "02_sigma_vs_inconsistency.png")
    for xcol, ycol, name, ylabel in [("h1_congruent_error_distance", "h3_caf_rmse", "03_h1_h3_pareto.png", "H3 CAF RMSE"), ("h1_congruent_error_distance", "h5_skew_distance", "04_h1_h5_pareto.png", "H5 skew distance")]:
        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        means = pareto.groupby("sigma", as_index=False)[[xcol, ycol]].mean()
        ax.scatter(means[xcol], means[ycol], c=means.sigma, cmap="viridis", s=55)
        for _, r in means.iterrows(): ax.annotate(f"σ={r.sigma:g}", (r[xcol], r[ycol]), xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.set(xlabel="H1 distance to matched human", ylabel=ylabel); fig.tight_layout(); fig.savefig(output / name, dpi=220); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    selected = curves[curves.signature.eq("H3_CAF")]
    human = selected[selected.source.eq("matched_human")].drop_duplicates("rt_bin").sort_values("rt_bin")
    ax.plot(human.rt_coordinate_s, human.value, "k--o", label="Matched human")
    for sigma, part in selected[selected.source.eq("M1")].groupby("sigma"):
        mean = part.groupby("rt_bin", as_index=False).agg(rt=("rt_coordinate_s", "mean"), value=("value", "mean")); ax.plot(mean.rt, mean.value, marker="o", label=f"σ={sigma:g}")
    ax.set(xlabel="Actual RT (s)", ylabel="Incongruent accuracy"); ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(output / "05_caf_selected_sigma.png", dpi=220); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    for ax, condition in zip(axes, ["congruent", "incongruent"]):
        for sigma, part in rt_samples[rt_samples.condition.eq(condition)].groupby("sigma"):
            ax.hist(part.pred_rt, bins=45, density=True, histtype="step", label=f"σ={sigma:g}")
        ax.set(title=condition.title(), xlabel="Correct RT (s)")
    axes[0].set_ylabel("Density"); axes[0].legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(output / "06_rt_distributions_selected_sigma.png", dpi=220); plt.close(fig)
    error_plot("p_any_wrong_leader_congruent", "P(any congruent wrong leader)", "07_congruent_wrong_competition.png")
    error_plot("pC_pre", "Incongruent pC_pre", "08_pc_pre.png")


def run_all_age(promising_sigma: float, seeds: list[int], manifest: dict, device: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    params = pd.read_csv(ALL_AGE_PARAMS).set_index("age_group")
    timing = pd.read_csv(ALL_AGE_TIMING).set_index("age_group")
    saved = pd.read_csv(ALL_AGE_C0V2, low_memory=False)
    baseline_age_mean = (
        saved[saved["crossed"].astype(bool)]
        .groupby("age_group")["pred_rt"].mean().reindex(AGE_ORDER)
    )
    baseline_sign = np.sign(
        baseline_age_mean.to_numpy()[:, None] - baseline_age_mean.to_numpy()[None, :]
    )
    pair_index = np.triu_indices(len(AGE_ORDER), 1)
    core = core_inputs(manifest)
    scales = reference_scales()
    input_cache = {}
    for age in AGE_ORDER:
        p = params.loc[age]
        if age in AGE_TO_GROUP:
            group = AGE_TO_GROUP[age]
            base, ww_input, _, offset = core[group]
            cfg = {"threshold": p.threshold, "sustained_k": p.sustained_k, "margin": p.margin, "min_decision_time": 0.0}
        else:
            cache = load_group_cache(ALL_AGE_ROOT, age)
            layers = normalize_with_reference(cache, scales)
            schedule = compressed_schedule(compression=float(p.compression), late_shift_s=float(p.late_shift_s), width_scale=float(p.width_scale), time_steps=80, dt_s=.01)
            ww_input = build_mu_schedule(layers, schedule, float(p.evidence_gain))
            base = make_base_trial(cache, age)
            offset = int(age.split("-")[0])
            cfg = {"threshold": p.threshold, "sustained_k": p.sustained_k, "margin": p.margin, "min_decision_time": 0.0}
        input_cache[age] = (base, ww_input, cfg, offset)
    rows, curves = [], []
    for seed in seeds:
        age_frames = []
        for age in AGE_ORDER:
            base, ww_input, cfg, offset = input_cache[age]
            t = timing.loc[age]
            trial, _, _ = simulate_from_input(base, ww_input, cfg, promising_sigma, seed + offset * 100_000, manifest, device, rt_scale=float(t.decision_time_scale), t0_mean=float(t.t0_mean), t0_sd=float(t.t0_sd), t0_seed_offset=offset)
            trial["age_group"] = age; age_frames.append(trial)
            valid = trial[trial.crossed.astype(bool)]
            inc = valid[valid.congruency.eq(1)].sort_values("pred_rt", kind="mergesort")
            caf_cells = list(np.array_split(inc, 5))
            caf = [cell.model_correct.mean() for cell in caf_cells]
            rows.append({"sigma": promising_sigma, "seed": seed, "age_group": age, "n_trials": len(trial), "crossing_rate": trial.crossed.mean(), "mean_rt_s": valid.pred_rt.mean(), "accuracy": valid.model_correct.mean(), "congruent_error_rate": 1 - valid.loc[valid.congruency.eq(0), "model_correct"].mean(), "incongruent_error_rate": 1 - valid.loc[valid.congruency.eq(1), "model_correct"].mean(), "caf_fastest_accuracy": caf[0], "caf_slowest_accuracy": caf[-1], "caf_slow_minus_fast": caf[-1] - caf[0]})
            curves.extend({"sigma": promising_sigma, "seed": seed, "age_group": age, "rt_bin": i + 1, "mean_rt_s": float(cell.pred_rt.mean()), "accuracy": float(cell.model_correct.mean()), "n_trials": len(cell)} for i, cell in enumerate(caf_cells))
        # Protect the inherited C0v2 age ordering. C0v2 itself is not strictly
        # monotone because 40-49 is slightly faster than 30-39.
        age_mean = pd.concat(age_frames).groupby("age_group").pred_rt.mean().reindex(AGE_ORDER)
        new_sign = np.sign(age_mean.to_numpy()[:, None] - age_mean.to_numpy()[None, :])
        pairwise_preservation = float(np.mean(baseline_sign[pair_index] == new_sign[pair_index]))
        rank_correlation = float(pd.Series(baseline_age_mean).corr(pd.Series(age_mean), method="spearman"))
        for row in rows[-7:]:
            row["c0v2_age_pairwise_order_preservation"] = pairwise_preservation
            row["c0v2_age_rank_correlation"] = rank_correlation
    return pd.DataFrame(rows), pd.DataFrame(curves)


def file_hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def main() -> None:
    args = parse_args(); output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty result directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    parent_paths = [MANIFEST_PATH, C0V2_CORE, ALL_AGE_C0V2]
    before = file_hashes(parent_paths)
    manifest = load_manifest(); inputs = core_inputs(manifest); human_module = load_human_module()
    grid = pd.DataFrame([{"sigma": s, "planned_seeds": 1 if s == 0 else len(SEEDS), "seed_list": str([int(manifest['random_seed'])] if s == 0 else list(SEEDS)), "amplitude_fraction_of_baseline_input_sd": s / .821, "status": "planned"} for s in SIGMAS])
    seed_rows, traj_rows, curve_rows, predictions, rt_rows = [], [], [], {}, []
    baseline_aggregate = None; stopped = False; stop_reason = ""
    for sigma in SIGMAS:
        if stopped:
            grid.loc[grid.sigma.eq(sigma), "status"] = "not_run_after_guardrail_stop"; continue
        seeds = [int(manifest["random_seed"])] if sigma == 0 else list(SEEDS)
        for seed in seeds:
            print(f"M1 core sigma={sigma:g} seed={seed}", flush=True)
            frame, states, delivered, gate = run_core_sigma(sigma, seed, inputs, manifest, args.device)
            if sigma == 0:
                saved = pd.read_csv(C0V2_CORE); exact = np.array_equal(saved.pred_choice.to_numpy(), frame.pred_choice.to_numpy()) and np.allclose(saved.pred_rt, frame.pred_rt, atol=1e-6)
                if not exact: raise AssertionError("sigma=0 failed exact C0v2 reproduction.")
            model, distance, traj, curves, distribution = evaluate(frame, states, delivered, human_module)
            seed_rows.append(seed_row(sigma, seed, model, distance, traj, distribution, gate))
            predictions[(sigma, seed)] = frame.pred_choice.to_numpy(int)
            traj.insert(0, "seed", seed); traj.insert(0, "sigma", sigma); traj_rows.append(traj)
            curves.insert(0, "seed", seed); curves.insert(0, "sigma", sigma); curve_rows.append(curves)
            correct = frame[frame.model_correct & frame.crossed.astype(bool)].copy(); correct["condition"] = np.where(correct.congruency.eq(0), "congruent", "incongruent")
            rt_rows.append(correct[["sigma", "evidence_seed", "condition", "pred_rt"]].rename(columns={"evidence_seed": "seed"}))
        grid.loc[grid.sigma.eq(sigma), "status"] = "completed"
        current_seed = add_inconsistency(pd.DataFrame(seed_rows), predictions)
        current_agg = aggregate_metrics(current_seed)
        if sigma == 0:
            baseline_aggregate = current_agg.iloc[0]
        else:
            failed, reason = guardrail_failed(current_agg[current_agg.sigma.eq(sigma)].iloc[0], baseline_aggregate)
            if failed:
                stopped = True; stop_reason = reason
                grid.loc[grid.sigma.eq(sigma), "status"] = "completed_guardrail_stop"
    seed_df = add_inconsistency(pd.DataFrame(seed_rows), predictions)
    score = aggregate_metrics(seed_df)
    pareto = build_pareto(seed_df)
    trajectory = pd.concat(traj_rows, ignore_index=True); curves = pd.concat(curve_rows, ignore_index=True); rt_samples = pd.concat(rt_rows, ignore_index=True)
    # Choose only among completed non-zero regimes that pass guardrails; do not promote it.
    baseline = score[score.sigma.eq(0)].iloc[0]
    eligible = []
    for _, row in score[score.sigma.gt(0)].iterrows():
        failed, _ = guardrail_failed(row, baseline)
        if not failed: eligible.append(row)
    promising = min(eligible, key=lambda r: (r.h1_abs_distance_mean, r.h5_wasserstein_congruent_s_mean + r.h5_wasserstein_incongruent_s_mean)) if eligible else None
    age_summary = pd.DataFrame(); age_curves = pd.DataFrame()
    if promising is not None and not args.skip_all_age:
        promising_sigma = float(promising.sigma)
        print(f"M1 seven-age preservation sigma={promising_sigma:g}", flush=True)
        age_summary, age_curves = run_all_age(promising_sigma, list(SEEDS), manifest, args.device)
        age_summary.to_csv(output / "m1_age_group_summary.csv", index=False); age_curves.to_csv(output / "m1_age_group_caf.csv", index=False)
    # Classification uses directions and guardrails, not a weighted loss.
    any_h1 = bool((score.loc[score.sigma.gt(0), "h1_abs_distance_mean"] < baseline.h1_abs_distance_mean - .001).any())
    base_skew_dist = float(np.hypot(baseline.h5_correct_skew_congruent_mean - 2.758630895387318, baseline.h5_correct_skew_incongruent_mean - 2.625796304914087))
    any_h5 = bool(any(np.hypot(r.h5_correct_skew_congruent_mean - 2.758630895387318, r.h5_correct_skew_incongruent_mean - 2.625796304914087) < base_skew_dist - .05 for _, r in score[score.sigma.gt(0)].iterrows()))
    any_guardrail_failure = bool((grid.status == "completed_guardrail_stop").any())
    if promising is not None and (any_h1 or any_h5): classification = "SUCCESS"
    elif any_guardrail_failure and (any_h1 or any_h5): classification = "TRADE-OFF"
    elif any_guardrail_failure: classification = "OVER-DISRUPTIVE"
    else: classification = "NO EFFECT"
    recommendation = "停止本轮，不叠加第二机制；下一步可单独比较结构化（时间相关）证据变异。" if classification != "SUCCESS" else "保留为未晋升的候选，仅在独立重复与更严格阈值预注册后再评估。"
    after = file_hashes(parent_paths); unchanged = before == after
    if not unchanged: raise AssertionError("A C0v2 parent artifact changed during M1.")
    grid.to_csv(output / "m1_variability_config_grid.csv", index=False)
    seed_df.to_csv(output / "m1_seed_level_metrics.csv", index=False)
    score.to_csv(output / "m1_h1_h6_scorecard.csv", index=False)
    trajectory.to_csv(output / "m1_trajectory_summary.csv", index=False)
    pareto.to_csv(output / "m1_pareto_table.csv", index=False)
    curves.to_csv(output / "m1_h3_h4_curve_points.csv", index=False)
    plot_outputs(seed_df, score, pareto, curves, rt_samples, trajectory, output)
    best_text = "none" if promising is None else f"sigma={float(promising.sigma):g} (pilot candidate only; not promoted)"
    comparison = promising if promising is not None else score.sort_values("sigma").iloc[-1]
    age_text = "Not run because no regime passed core guardrails." if age_summary.empty else f"Run for {len(age_summary)} seed-by-age cells; the inherited C0v2 pairwise age ordering was preserved at {age_summary.c0v2_age_pairwise_order_preservation.mean():.1%}, with mean Spearman rank correlation {age_summary.c0v2_age_rank_correlation.mean():.3f}."
    report = f"""# M1 — Minimal Evidence Variability Pilot

## Intervention and invariants

Parent: `C0v2_causal_commitment_baseline`. The intervention is applied to the effective four-channel current after deterministic VGG evidence and its frozen layer-to-time schedule have been constructed, immediately before Wong–Wang recurrence:

`I_i^(trial)(t) = I_i^C0v2(t) + sigma * [z_i^(trial)(t) - mean_trial z_i^(trial)(t)]`, with `z ~ Normal(0,1)`.

Centering is performed separately at every time and channel, so the empirical mean C0v2 evidence trajectory is preserved (maximum observed shift: {seed_df.mean_evidence_shift_max_abs.max():.3g}). VGG weights, representation, schedules, recurrent parameters, evidence gain, threshold, sustained_k, margin, minimum decision time, causal commitment semantics, starting states, t0, age parameters, and trial sets were fixed.

## Design

- Sigma values completed: {grid.loc[grid.status.str.startswith('completed'), 'sigma'].tolist()}.
- Non-zero fixed seeds: {list(SEEDS)}; sigma=0 is the exact deterministic C0v2 reference.
- Planned grid status and any conservative stop are recorded in `m1_variability_config_grid.csv`.
- Guardrail stop: {stop_reason or 'not triggered'}.

## Outcome

**{classification}**. Pareto candidate: {best_text}.

- H1: congruent error changed from {baseline.congruent_error_rate_mean:.4f} to {comparison.congruent_error_rate_mean:.4f}; same-stimulus inconsistency reached {comparison.same_stimulus_response_inconsistency_mean:.4f} (human reference about 0.057).
- H2: RT cost changed from {baseline.h2_rt_cost_s_mean:.4f} to {comparison.h2_rt_cost_s_mean:.4f} s and accuracy cost from {baseline.h2_accuracy_cost_mean:.4f} to {comparison.h2_accuracy_cost_mean:.4f}; incongruent error rate changed from {baseline.incongruent_error_rate_mean:.4f} to {comparison.incongruent_error_rate_mean:.4f}.
- H3: fastest/slowest accuracy changed from {baseline.h3_fastest_accuracy_mean:.4f}/{baseline.h3_slowest_accuracy_mean:.4f} to {comparison.h3_fastest_accuracy_mean:.4f}/{comparison.h3_slowest_accuracy_mean:.4f}; curve RMSE changed from {baseline.h3_curve_rmse_mean:.5f} to {comparison.h3_curve_rmse_mean:.5f}. This was the primary stop rule.
- H4: delta curve RMSE changed from {baseline.h4_curve_rmse_s_mean:.5f} to {comparison.h4_curve_rmse_s_mean:.5f}.
- H5: skew changed from {baseline.h5_correct_skew_congruent_mean:.4f}/{baseline.h5_correct_skew_incongruent_mean:.4f} to {comparison.h5_correct_skew_congruent_mean:.4f}/{comparison.h5_correct_skew_incongruent_mean:.4f}; Wasserstein distance changed from {baseline.h5_wasserstein_congruent_s_mean:.4f}/{baseline.h5_wasserstein_incongruent_s_mean:.4f} to {comparison.h5_wasserstein_congruent_s_mean:.4f}/{comparison.h5_wasserstein_incongruent_s_mean:.4f} s. Width, q90/q95/q99, and tail ratios are in the scorecard.
- H6: congruent error-minus-correct RT is {'estimable' if np.isfinite(comparison.h6_error_minus_correct_congruent_s_mean) else 'not estimable'}; incongruent error-minus-correct RT changed from {baseline.h6_error_minus_correct_incongruent_s_mean:.4f} to {comparison.h6_error_minus_correct_incongruent_s_mean:.4f} s.
- Mechanism: congruent wrong-leader probability changed from {baseline.p_any_wrong_leader_congruent_mean:.4f} to {comparison.p_any_wrong_leader_congruent_mean:.4f}; incongruent pC_pre changed from {baseline.pC_pre_mean:.4f} to {comparison.pC_pre_mean:.4f}.
- Fast error / fast correct / slow correct rows are retained for every sigma and seed in the trajectory table.
- Seven-age preservation: {age_text}

## Decision and next step

{recommendation}

No M1 model was promoted. C0v2 remained byte-for-byte unchanged: **{unchanged}**.
"""
    (output / "m1_pilot_report.md").write_text(report, encoding="utf-8")
    qa = {"parent": manifest["model_id"], "sigma_zero_exact_reproduction": True, "c0v2_parent_hashes_before": before, "c0v2_parent_hashes_after": after, "c0v2_unchanged": unchanged, "classification": classification, "promising_sigma": None if promising is None else float(promising.sigma), "guardrail_stop_reason": stop_reason, "files": sorted({p.name for p in output.iterdir()} | {"m1_pilot_report.md", "qa.json"})}
    (output / "qa.json").write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"classification": classification, "promising_sigma": qa["promising_sigma"], "c0v2_unchanged": unchanged, "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
