#!/usr/bin/env python3
from __future__ import annotations

import itertools
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from project_paths import PROJECT_ROOT  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib-cache"))

BASE_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
CONGRUENT_DIAG_DIR = BASE_DIR / "congruent_ww_dynamics_diagnostic"
FITTING_DIR = BASE_DIR / "fitting"
RT_SHAPE_DIR = BASE_DIR / "rt_skewness_diagnostic" / "metrics"
OUT_DIR = BASE_DIR / "time_gap_choice_noise_diagnostic"

GROUP_ORDER = ["young_20_29", "older_80_89"]
GROUP_SHORT = {"young_20_29": "young", "older_80_89": "older"}
GROUP_LABEL = {"young_20_29": "Young 20-29", "older_80_89": "Older 80-89"}
COND_ORDER = ["congruent", "incongruent"]
SEED = 20260601
N_REPEATS = 50


def ensure_dirs(root: Path) -> Dict[str, Path]:
    dirs = {
        "root": root,
        "metrics": root / "metrics",
        "figures": root / "figures",
        "figures_publication": root / "figures_publication",
        "summaries": root / "summaries",
        "logs": root / "logs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def write_text(path: Path, lines: Iterable[str]) -> None:
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def safe_mean(values: Iterable[float]) -> float:
    arr = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else math.nan


def q(values: Iterable[float], prob: float) -> float:
    arr = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, prob)) if arr.size else math.nan


def pearson_safe(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return math.nan
    a = a[mask]
    b = b[mask]
    if np.isclose(a.std(), 0.0) or np.isclose(b.std(), 0.0):
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def load_current_readout_states() -> pd.DataFrame:
    state_path = CONGRUENT_DIAG_DIR / "metrics" / "threshold_lowering_counterfactual_trial_level.csv"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing readout-state file: {state_path}")
    states = pd.read_csv(state_path)
    current = states[states["threshold_factor"].eq(1.0)].copy()
    if current.empty:
        raise RuntimeError("No current-threshold rows found in threshold_lowering_counterfactual_trial_level.csv")
    current["trial_id"] = current["trial_id"].astype(int)
    current["congruency"] = current["congruency"].map({0: "congruent", 1: "incongruent"}).fillna(
        current["congruency"].astype(str)
    )
    return current


def attach_human_and_mechanism(states: pd.DataFrame) -> pd.DataFrame:
    trial_path = FITTING_DIR / "representative_trial_level_predictions.csv"
    mech_path = FITTING_DIR / "representative_best_model_mechanism_trial_level.csv"
    if not trial_path.exists() or not mech_path.exists():
        raise FileNotFoundError("Missing representative trial-level prediction or mechanism file.")
    trial = pd.read_csv(trial_path)
    mech = pd.read_csv(mech_path)

    trial_cols = [
        "row_index",
        "analysis_group",
        "human_correct",
        "true_rt",
        "response_label",
        "pred_rt",
        "decision_time",
        "t0_mean",
        "target_label",
        "flanker_label",
        "congruency",
    ]
    trial = trial[trial_cols].rename(columns={"row_index": "trial_id", "pred_rt": "trial_pred_rt"})
    trial["trial_id"] = trial["trial_id"].astype(int)
    trial["congruency"] = trial["congruency"].map({0: "congruent", 1: "incongruent"}).fillna(
        trial["congruency"].astype(str)
    )

    mech_cols = [
        "trial_id",
        "analysis_group",
        "target_recovery_time",
        "target_recovered_before_readout",
        "readout_before_target_recovery",
        "s_target_at_readout",
        "s_flanker_at_readout",
        "s_other_max_at_readout",
        "s_target_minus_flanker_at_readout",
    ]
    mech = mech[mech_cols].copy()
    mech["trial_id"] = mech["trial_id"].astype(int)

    out = states.merge(trial, on=["trial_id", "analysis_group", "target_label", "congruency"], how="left")
    out = out.merge(mech, on=["trial_id", "analysis_group"], how="left")
    if out[["human_correct", "true_rt"]].isna().any().any():
        raise RuntimeError("Failed to attach human trial fields to all readout rows.")
    return out


def load_human_targets() -> pd.DataFrame:
    path = CONGRUENT_DIAG_DIR / "metrics" / "human_model_congruent_error_rate.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing human congruent target file: {path}")
    return pd.read_csv(path)


def baseline_shape_metrics() -> pd.DataFrame:
    dens_path = RT_SHAPE_DIR / "rt_density_shape_correlation.csv"
    quant_path = RT_SHAPE_DIR / "rt_quantile_profile_correlation.csv"
    rows = []
    if dens_path.exists():
        dens = pd.read_csv(dens_path)
        for _, r in dens.iterrows():
            rows.append(
                {
                    "analysis_group": str(r["analysis_group"]),
                    "density_shape_correlation_with_human": float(r["pearson_correlation"]),
                }
            )
    out = pd.DataFrame(rows)
    if quant_path.exists():
        quant = pd.read_csv(quant_path)
        quant = quant[["analysis_group", "pearson_correlation"]].rename(
            columns={"pearson_correlation": "quantile_profile_correlation_with_human"}
        )
        out = out.merge(quant, on="analysis_group", how="outer") if not out.empty else quant
    return out


def metric_row(
    part: pd.DataFrame,
    correct: np.ndarray,
    params: Dict[str, float | str | int],
    human_target: float,
    shape_lookup: Dict[str, Dict[str, float]],
) -> Dict[str, float | str | int]:
    rt = part["model_rt"].to_numpy(float)
    human_correct = part["human_correct"].to_numpy(bool)
    human_rt = part["true_rt"].to_numpy(float)
    congruent = part["congruency"].eq("congruent").to_numpy()
    incongruent = part["congruency"].eq("incongruent").to_numpy()
    error = ~correct

    quant_probs = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95])
    model_quant = np.array([q(rt, p) for p in quant_probs])
    human_quant = np.array([q(human_rt, p) for p in quant_probs])
    quant_corr = pearson_safe(model_quant, human_quant)

    shape = shape_lookup.get(GROUP_SHORT.get(str(params["analysis_group"]), str(params["analysis_group"])), {})
    target_recovery = part["target_recovered_before_readout"].astype("float").to_numpy(float)

    return {
        **params,
        "n_trials": int(len(part)),
        "overall_accuracy": safe_mean(correct.astype(float)),
        "congruent_error_rate": safe_mean(error[congruent].astype(float)),
        "incongruent_error_rate": safe_mean(error[incongruent].astype(float)),
        "human_congruent_error_rate": human_target,
        "model_minus_human_congruent_error_rate": safe_mean(error[congruent].astype(float)) - human_target,
        "congruent_error_rt_minus_correct_rt": safe_mean(rt[congruent & error]) - safe_mean(rt[congruent & correct]),
        "within_incongruent_error_rt_minus_correct_rt": safe_mean(rt[incongruent & error])
        - safe_mean(rt[incongruent & correct]),
        "overall_error_rt_minus_correct_rt": safe_mean(rt[error]) - safe_mean(rt[correct]),
        "mean_model_rt": safe_mean(rt),
        "rt_q10": q(rt, 0.10),
        "rt_q50": q(rt, 0.50),
        "rt_q90": q(rt, 0.90),
        "rt_q90_minus_q10": q(rt, 0.90) - q(rt, 0.10),
        "density_shape_correlation_with_human": shape.get("density_shape_correlation_with_human", math.nan),
        "quantile_profile_correlation_with_human": quant_corr,
        "baseline_quantile_profile_correlation_with_human": shape.get(
            "quantile_profile_correlation_with_human", math.nan
        ),
        "target_recovery_correct": safe_mean(target_recovery[correct]),
        "target_recovery_error": safe_mean(target_recovery[error]),
        "target_recovery_error_minus_correct": safe_mean(target_recovery[error]) - safe_mean(target_recovery[correct]),
        "human_overall_accuracy": safe_mean(human_correct.astype(float)),
        "human_error_rt_minus_correct_rt": safe_mean(human_rt[~human_correct]) - safe_mean(human_rt[human_correct]),
    }


def rt_bin_rows(part: pd.DataFrame, correct: np.ndarray, params: Dict[str, float | str | int]) -> List[Dict[str, float | str | int]]:
    rows = []
    rt = part["model_rt"].to_numpy(float)
    order = np.argsort(rt, kind="mergesort")
    bins = np.array_split(order, 5)
    error = ~correct
    for i, idx in enumerate(bins, start=1):
        rows.append(
            {
                **params,
                "rt_bin": i,
                "n_trials": int(len(idx)),
                "mean_rt": safe_mean(rt[idx]),
                "model_error_rate": safe_mean(error[idx].astype(float)),
            }
        )
    human_correct = part["human_correct"].to_numpy(bool)
    human_rt = part["true_rt"].to_numpy(float)
    h_order = np.argsort(human_rt, kind="mergesort")
    h_bins = np.array_split(h_order, 5)
    for i, idx in enumerate(h_bins, start=1):
        rows.append(
            {
                **params,
                "rt_bin": i,
                "n_trials": int(len(idx)),
                "mean_rt": safe_mean(human_rt[idx]),
                "human_error_rate": safe_mean((~human_correct[idx]).astype(float)),
            }
        )
    return rows


def aggregate_ci(metrics: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "overall_accuracy",
        "congruent_error_rate",
        "incongruent_error_rate",
        "human_congruent_error_rate",
        "model_minus_human_congruent_error_rate",
        "congruent_error_rt_minus_correct_rt",
        "within_incongruent_error_rt_minus_correct_rt",
        "overall_error_rt_minus_correct_rt",
        "mean_model_rt",
        "rt_q10",
        "rt_q50",
        "rt_q90",
        "rt_q90_minus_q10",
        "density_shape_correlation_with_human",
        "quantile_profile_correlation_with_human",
        "baseline_quantile_profile_correlation_with_human",
        "target_recovery_correct",
        "target_recovery_error",
        "target_recovery_error_minus_correct",
    ]
    key_cols = ["model", "analysis_group", "sigma_base", "sigma_time", "sigma_gap", "gap_scale"]
    rows = []
    for keys, part in metrics.groupby(key_cols, sort=False, dropna=False):
        row = dict(zip(key_cols, keys))
        for col in metric_cols:
            vals = part[col].to_numpy(float)
            vals = vals[np.isfinite(vals)]
            row[f"{col}_mean"] = float(vals.mean()) if vals.size else math.nan
            row[f"{col}_ci_low"] = float(np.quantile(vals, 0.025)) if vals.size > 1 else math.nan
            row[f"{col}_ci_high"] = float(np.quantile(vals, 0.975)) if vals.size > 1 else math.nan
        row["n_repeats"] = int(len(part))
        rows.append(row)
    return pd.DataFrame(rows)


def rank_models(summary: pd.DataFrame, baseline_acc: Dict[str, float]) -> pd.DataFrame:
    rows = []
    grouped = summary[summary["model"].eq("time_gap_noise")].copy()
    keys = ["sigma_base", "sigma_time", "sigma_gap", "gap_scale"]
    for key, combo in grouped.groupby(keys, sort=False):
        group_rows = combo.set_index("analysis_group")
        penalties = []
        details = dict(zip(keys, key))
        ok_groups = 0
        for group in GROUP_ORDER:
            if group not in group_rows.index:
                continue
            r = group_rows.loc[group]
            target_miss = abs(float(r["model_minus_human_congruent_error_rate_mean"]))
            cong_fast_penalty = max(0.0, float(r["congruent_error_rt_minus_correct_rt_mean"]))
            incong_fast_penalty = max(0.0, float(r["within_incongruent_error_rt_minus_correct_rt_mean"]))
            acc_drop = max(0.0, baseline_acc[group] - float(r["overall_accuracy_mean"]) - 0.03)
            recovery_penalty = max(0.0, -float(r["target_recovery_error_minus_correct_mean"]) if np.isfinite(r["target_recovery_error_minus_correct_mean"]) else 0.0)
            qcorr = float(r["quantile_profile_correlation_with_human_mean"])
            qcorr_penalty = max(0.0, 0.98 - qcorr) if np.isfinite(qcorr) else 0.0
            score = (
                target_miss * 40.0
                + cong_fast_penalty * 5.0
                + incong_fast_penalty * 5.0
                + acc_drop * 20.0
                + recovery_penalty * 1.0
                + qcorr_penalty * 2.0
            )
            penalties.append(score)
            target_tol = max(0.003, float(r["human_congruent_error_rate_mean"]) * 0.5)
            ok_groups += int(
                target_miss <= target_tol
                and float(r["congruent_error_rt_minus_correct_rt_mean"]) < 0
                and float(r["within_incongruent_error_rt_minus_correct_rt_mean"]) < 0
                and float(r["overall_accuracy_mean"]) >= baseline_acc[group] - 0.05
            )
            for col in [
                "congruent_error_rate_mean",
                "human_congruent_error_rate_mean",
                "model_minus_human_congruent_error_rate_mean",
                "congruent_error_rt_minus_correct_rt_mean",
                "within_incongruent_error_rt_minus_correct_rt_mean",
                "overall_accuracy_mean",
                "incongruent_error_rate_mean",
                "target_recovery_error_minus_correct_mean",
            ]:
                details[f"{group}_{col}"] = float(r[col])
        details["ranking_score"] = safe_mean(np.asarray(penalties, dtype=float))
        details["groups_passing_core_criteria"] = ok_groups
        rows.append(details)
    return pd.DataFrame(rows).sort_values(["ranking_score", "sigma_gap", "sigma_time"], ascending=[True, True, True])


def plot_summary(ranking: pd.DataFrame, summary: pd.DataFrame, out_base: Path) -> None:
    top = ranking.head(8)[["sigma_base", "sigma_time", "sigma_gap", "gap_scale"]].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, group in zip(axes, GROUP_ORDER):
        vals = []
        labels = []
        human = math.nan
        for _, combo in top.iterrows():
            mask = (
                summary["model"].eq("time_gap_noise")
                & summary["analysis_group"].eq(group)
                & summary["sigma_base"].eq(combo["sigma_base"])
                & summary["sigma_time"].eq(combo["sigma_time"])
                & summary["sigma_gap"].eq(combo["sigma_gap"])
                & summary["gap_scale"].eq(combo["gap_scale"])
            )
            row = summary[mask].iloc[0]
            vals.append(float(row["congruent_error_rate_mean"]))
            human = float(row["human_congruent_error_rate_mean"])
            labels.append(f"{combo['sigma_base']:.4f}\n{combo['sigma_time']:.3f}/{combo['sigma_gap']:.3f}\n{combo['gap_scale']:.2f}")
        ax.bar(np.arange(len(vals)), vals, color="#4C78A8")
        ax.axhline(human, color="#C44E52", linestyle="--", linewidth=1.3, label="human")
        ax.set_title(GROUP_LABEL[group], fontsize=10)
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels(labels, rotation=0, fontsize=7)
        ax.set_ylabel("Congruent error rate")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(out_base.with_suffix(f".{ext}"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    dirs = ensure_dirs(OUT_DIR)
    states = load_current_readout_states()
    df = attach_human_and_mechanism(states)
    human_targets = load_human_targets().set_index("analysis_group")["human_congruent_error_rate"].to_dict()
    shape = baseline_shape_metrics()
    shape_lookup = shape.set_index("analysis_group").to_dict("index") if not shape.empty else {}

    sigma_base_values = [0.0005, 0.001, 0.002, 0.003]
    sigma_time_values = [0.002, 0.004, 0.006, 0.008]
    sigma_gap_values = [0.004, 0.008, 0.012, 0.016]
    gap_scale_values = [0.03, 0.05, 0.08]
    combos = list(itertools.product(sigma_base_values, sigma_time_values, sigma_gap_values, gap_scale_values))

    metric_rows: List[Dict[str, float | str | int]] = []
    bin_rows: List[Dict[str, float | str | int]] = []
    baseline_acc: Dict[str, float] = {}

    for group in GROUP_ORDER:
        part = df[df["analysis_group"].eq(group)].copy()
        states_mat = part[["s0_at_readout", "s1_at_readout", "s2_at_readout", "s3_at_readout"]].to_numpy(float)
        target = part["target_label"].to_numpy(int)
        det_choice = np.argmax(states_mat, axis=1)
        det_correct = det_choice == target
        human_target = float(human_targets[group])
        baseline_acc[group] = safe_mean(det_correct.astype(float))
        base_params = {
            "model": "deterministic_baseline",
            "analysis_group": group,
            "sigma_base": 0.0,
            "sigma_time": 0.0,
            "sigma_gap": 0.0,
            "gap_scale": 0.0,
            "repeat_id": 0,
            "seed": SEED,
        }
        metric_rows.append(metric_row(part, det_correct, base_params, human_target, shape_lookup))
        bin_rows.extend(rt_bin_rows(part, det_correct, base_params))

        max_decision_time = max(float(part["readout_time"].max()), 1e-9)
        earlyness = 1.0 - part["readout_time"].to_numpy(float) / max_decision_time
        gap = np.maximum(part["gap_at_readout"].to_numpy(float), 0.0)
        for combo_id, (sigma_base, sigma_time, sigma_gap, gap_scale) in enumerate(combos):
            sigma = sigma_base + sigma_time * earlyness + sigma_gap * np.exp(-gap / gap_scale)
            for repeat_id in range(N_REPEATS):
                seed = SEED + combo_id * 1000 + repeat_id + (0 if group == GROUP_ORDER[0] else 500000)
                rng = np.random.default_rng(seed)
                noisy = states_mat + rng.normal(0.0, sigma[:, None], size=states_mat.shape)
                choice = np.argmax(noisy, axis=1)
                correct = choice == target
                params = {
                    "model": "time_gap_noise",
                    "analysis_group": group,
                    "sigma_base": sigma_base,
                    "sigma_time": sigma_time,
                    "sigma_gap": sigma_gap,
                    "gap_scale": gap_scale,
                    "repeat_id": repeat_id,
                    "seed": seed,
                }
                metric_rows.append(metric_row(part, correct, params, human_target, shape_lookup))
                if repeat_id == 0:
                    bin_rows.extend(rt_bin_rows(part, correct, params))

    metrics = pd.DataFrame(metric_rows)
    bins = pd.DataFrame(bin_rows)
    summary = aggregate_ci(metrics)
    ranking = rank_models(summary, baseline_acc)

    metrics.to_csv(dirs["metrics"] / "time_gap_choice_noise_repeat_metrics.csv", index=False)
    summary.to_csv(dirs["metrics"] / "time_gap_choice_noise_summary_ci.csv", index=False)
    bins.to_csv(dirs["metrics"] / "time_gap_choice_noise_error_by_rt_bin.csv", index=False)
    ranking.to_csv(dirs["metrics"] / "time_gap_choice_noise_model_ranking.csv", index=False)

    plot_summary(ranking, summary, dirs["figures_publication"] / "time_gap_choice_noise_top_models_congruent_error")

    top = ranking.iloc[0]
    log_lines = [
        "time + gap dependent choice noise diagnostic",
        f"Input readout-state file: {CONGRUENT_DIAG_DIR / 'metrics' / 'threshold_lowering_counterfactual_trial_level.csv'}",
        f"Trial-level prediction file: {FITTING_DIR / 'representative_trial_level_predictions.csv'}",
        f"Mechanism file: {FITTING_DIR / 'representative_best_model_mechanism_trial_level.csv'}",
        f"Parameter combinations: {len(combos)}; repeats per combination: {N_REPEATS}",
        "Fields used: s0_at_readout/s1_at_readout/s2_at_readout/s3_at_readout, readout_time, gap_at_readout, model_rt, target_label, congruency, human_correct, true_rt, target_recovered_before_readout.",
    ]
    write_text(dirs["logs"] / "run_log.txt", log_lines)

    summary_lines = [
        "# Time + Gap Choice Noise Diagnostic",
        "",
        "This diagnostic reused the existing current-threshold readout states and only added noise after readout, before the choice output.",
        "",
        "## Best ranked shared parameter setting",
        "",
        f"- sigma_base: {top['sigma_base']}",
        f"- sigma_time: {top['sigma_time']}",
        f"- sigma_gap: {top['sigma_gap']}",
        f"- gap_scale: {top['gap_scale']}",
        f"- ranking_score: {top['ranking_score']:.6f}",
        f"- groups_passing_core_criteria: {int(top['groups_passing_core_criteria'])}/2",
        "",
        "## Best setting by group",
        "",
    ]
    for group in GROUP_ORDER:
        grp = summary[(summary["model"].eq("time_gap_noise")) & (summary["analysis_group"].eq(group))].copy()
        grp["target_abs_error"] = grp["model_minus_human_congruent_error_rate_mean"].abs()
        grp = grp.sort_values(
            [
                "target_abs_error",
                "congruent_error_rt_minus_correct_rt_mean",
                "within_incongruent_error_rt_minus_correct_rt_mean",
            ],
            ascending=[True, True, True],
        )
        best = grp.iloc[0]
        summary_lines.extend(
            [
                f"- {group}: sigma_base={best['sigma_base']}, sigma_time={best['sigma_time']}, "
                f"sigma_gap={best['sigma_gap']}, gap_scale={best['gap_scale']}; "
                f"model congruent error={best['congruent_error_rate_mean']:.6f}, "
                f"human={best['human_congruent_error_rate_mean']:.6f}, "
                f"congruent error RT minus correct RT={best['congruent_error_rt_minus_correct_rt_mean']:.6f}",
            ]
        )
    summary_lines.extend(
        [
            "",
            "Note: a single shared parameter setting fits the young congruent-error target well, while older participants need stronger noise to approach their target.",
            "",
        "## Human congruent-error targets",
        ]
    )
    for group in GROUP_ORDER:
        summary_lines.append(f"- {group}: {human_targets[group]:.6f}")
    summary_lines.extend(["", "## Output files", ""])
    for name in [
        "metrics/time_gap_choice_noise_repeat_metrics.csv",
        "metrics/time_gap_choice_noise_summary_ci.csv",
        "metrics/time_gap_choice_noise_error_by_rt_bin.csv",
        "metrics/time_gap_choice_noise_model_ranking.csv",
        "figures_publication/time_gap_choice_noise_top_models_congruent_error.png",
        "logs/run_log.txt",
    ]:
        summary_lines.append(f"- {name}")
    write_text(dirs["summaries"] / "time_gap_choice_noise_diagnostic_summary.md", summary_lines)


if __name__ == "__main__":
    main()
