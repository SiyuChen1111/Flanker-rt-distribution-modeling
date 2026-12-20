#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from analyze_layerwise_evidence_ww import run_ww  # noqa: E402
from analyze_natural_layer_to_time_readout_rt_patterns import BEST_DET, load_cache, q, resolve_path, safe_mean  # noqa: E402
from optimize_natural_layer_to_time_rt_shape import (  # noqa: E402
    NORMALIZATION,
    SCHEDULE,
    ReadoutConfig,
    apply_readout,
    base_condition_df,
    build_natural_input,
    finite_skew,
    human_reference,
    mechanism_metrics,
    rt_bins,
    shape_metrics,
)
from train_age_groups_efficient import to_jsonable  # noqa: E402


OUT_DIR = "artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/rt_pareto_refinement"
PREV_OPT = "det_g1.00_th0.14_sustained_crossing_min0.00_k3_m0.00_ha0_hb0_none_seeddet"


def fmt_param(value: float) -> str:
    return f"{float(value):.2f}"


def pareto_name(prefix: str, gain: float, threshold: float, k: int, margin: float, min_dt: float, sigma: str = "none", seed: int | str = "det") -> str:
    return (
        f"{prefix}_g{gain:.2f}_th{threshold:.2f}_sustained_crossing"
        f"_min{min_dt:.2f}_k{k}_m{margin:.2f}_{sigma}_seed{seed}"
    )


def human_baseline_check(cache: Dict[str, np.ndarray]) -> pd.DataFrame:
    rt = np.asarray(cache["true_rt"], dtype=np.float64)
    target = np.asarray(cache["target_labels"], dtype=np.int64)
    response = np.asarray(cache["response_labels"], dtype=np.int64)
    cong = np.asarray(cache["congruency"], dtype=np.int64)
    correct = response == target
    order = np.argsort(rt)
    bins = np.array_split(order, 5)
    fastest = bins[0]
    slowest = bins[-1]
    inc_idx = np.where(cong == 1)[0]
    inc_order = np.argsort(rt[cong == 1])
    inc_bins = np.array_split(inc_order, 5)
    inc_fastest = inc_idx[inc_bins[0]]

    def trimmed_skew(frac: float) -> float:
        lo, hi = np.quantile(rt, [frac, 1.0 - frac])
        vals = rt[(rt >= lo) & (rt <= hi)]
        return finite_skew(vals)

    row = {
        "n_human_trials": int(len(rt)),
        "n_correct": int(correct.sum()),
        "n_error": int((~correct).sum()),
        "n_congruent": int((cong == 0).sum()),
        "n_incongruent": int((cong == 1).sum()),
        "human_mean_rt": safe_mean(rt),
        "human_median_rt": q(rt, 0.50),
        "human_rt_sd": float(np.std(rt, ddof=1)),
        "human_rt_iqr": q(rt, 0.75) - q(rt, 0.25),
        "human_q10": q(rt, 0.10),
        "human_q25": q(rt, 0.25),
        "human_q50": q(rt, 0.50),
        "human_q75": q(rt, 0.75),
        "human_q90": q(rt, 0.90),
        "human_q95": q(rt, 0.95),
        "human_q99": q(rt, 0.99),
        "human_q90_minus_q10": q(rt, 0.90) - q(rt, 0.10),
        "human_q95_minus_median": q(rt, 0.95) - q(rt, 0.50),
        "human_skewness_pandas": float(pd.Series(rt).skew()),
        "human_skewness_scipy": float(stats.skew(rt)),
        "human_skewness_trimmed_1pct": trimmed_skew(0.01),
        "human_skewness_trimmed_5pct": trimmed_skew(0.05),
        "human_correct_rt_mean": safe_mean(rt[correct]),
        "human_error_rt_mean": safe_mean(rt[~correct]),
        "human_error_minus_correct_rt": safe_mean(rt[~correct]) - safe_mean(rt[correct]),
        "human_congruent_rt_mean": safe_mean(rt[cong == 0]),
        "human_incongruent_rt_mean": safe_mean(rt[cong == 1]),
        "human_fastest_bin_accuracy": safe_mean(correct[fastest].astype(float)),
        "human_slowest_bin_accuracy": safe_mean(correct[slowest].astype(float)),
        "human_fastest_incongruent_bin_accuracy": safe_mean((response[inc_fastest] == target[inc_fastest]).astype(float)),
        "min_rt": float(np.min(rt)),
        "max_rt": float(np.max(rt)),
        "n_rt_le_zero": int((rt <= 0).sum()),
        "n_rt_extreme_high": int((rt > 3.0).sum()),
    }
    return pd.DataFrame([row])


def plot_human_baseline(cache: Dict[str, np.ndarray], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    rt = np.asarray(cache["true_rt"], dtype=np.float64)
    target = np.asarray(cache["target_labels"], dtype=np.int64)
    response = np.asarray(cache["response_labels"], dtype=np.int64)
    cong = np.asarray(cache["congruency"], dtype=np.int64)
    correct = response == target

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.hist(rt, bins=30, density=True, color="#555555", alpha=0.75)
    ax.set_xlabel("human RT (s)")
    ax.set_ylabel("density")
    ax.set_title("Human RT distribution")
    fig.tight_layout()
    fig.savefig(fig_dir / "human_rt_distribution_check.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.hist(rt[correct], bins=24, density=True, histtype="step", linewidth=1.8, label="correct")
    ax.hist(rt[~correct], bins=24, density=True, histtype="step", linewidth=1.8, label="error")
    ax.set_xlabel("human RT (s)")
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "human_rt_correct_error_distribution.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.hist(rt[cong == 0], bins=24, density=True, histtype="step", linewidth=1.8, label="congruent")
    ax.hist(rt[cong == 1], bins=24, density=True, histtype="step", linewidth=1.8, label="incongruent")
    ax.set_xlabel("human RT (s)")
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "human_rt_by_congruency_distribution.png", dpi=220)
    plt.close(fig)


def cfg_from_row(row: pd.Series) -> ReadoutConfig:
    return ReadoutConfig(
        "sustained_crossing",
        min_decision_time=float(row["min_decision_time"]),
        sustained_k=int(row["sustained_k"]),
        margin=float(row["margin"]),
    )


def candidate_metric_row(
    *,
    name: str,
    df: pd.DataFrame,
    outputs: Dict[str, np.ndarray],
    href: Dict[str, float],
    gain: float,
    threshold: float,
    cfg: ReadoutConfig,
    seed: int | str,
    variant_type: str,
    sigma_type: str,
    sigma_base: float,
    sigma_middle: float,
    sigma_conflict: float,
    dt_ms: int,
    t0_seconds: float,
) -> Dict[str, Any]:
    metrics = shape_metrics(name, df, href)
    mech = mechanism_metrics(df, outputs, name, dt_ms, t0_seconds)
    cong = df["congruency"].to_numpy(dtype=np.int64) == 0
    err = ~df["model_correct"].to_numpy(dtype=bool)
    metrics.update(mech)
    metrics.update(
        {
            "condition_name": name,
            "schedule": SCHEDULE,
            "normalization": NORMALIZATION,
            "readout_rule": cfg.readout_rule,
            "evidence_gain": gain,
            "threshold": threshold,
            "sustained_k": cfg.sustained_k,
            "margin": cfg.margin,
            "min_decision_time": cfg.min_decision_time,
            "sigma_type": sigma_type,
            "sigma_base": sigma_base,
            "sigma_middle": sigma_middle,
            "sigma_conflict": sigma_conflict,
            "seed": seed,
            "variant_type": variant_type,
            "congruent_error_rate": safe_mean(err[cong].astype(float)),
            "gap_q90_minus_q10": metrics["q90_minus_q10"] - href["human_q90_minus_q10"],
            "gap_q95_minus_median": metrics["q95_minus_median"] - href["human_q95_minus_median"],
            "gap_skewness": metrics["skewness"] - href["human_skewness"],
            "gap_fastest_bin_accuracy": metrics["fastest_bin_accuracy"] - href["human_fastest_bin_accuracy"],
            "gap_caf_slope": metrics["caf_slope_proxy"] - (href["human_slowest_bin_accuracy"] - href["human_fastest_bin_accuracy"]),
            "gap_error_minus_correct_rt": metrics["error_minus_correct_rt"] - href["human_error_minus_correct_rt"],
        }
    )
    return metrics


def add_constraints_and_scores(df: pd.DataFrame, href: Dict[str, float]) -> pd.DataFrame:
    out = df.copy()
    out["hard_accuracy"] = out["accuracy"] >= 0.65
    out["hard_incong_low"] = out["incongruent_error_rate"] >= 0.10
    out["hard_incong_high"] = out["incongruent_error_rate"] <= 0.50
    out["hard_q90"] = out["q90_minus_q10"] >= 0.08
    out["hard_q95"] = out["q95_minus_median"] >= 0.08
    out["hard_recovery"] = out["target_recovery_time_error_minus_correct"] > 0
    out["hard_late"] = out["late_target_recovery_rate_in_incongruent_correct"] >= 0.70
    out["hard_early_flanker"] = out["early_flanker_dominance_rate_in_incongruent_error"] >= 0.70
    hard_cols = [c for c in out.columns if c.startswith("hard_")]
    out["passes_hard_constraints"] = out[hard_cols].all(axis=1)
    out["preferred_accuracy"] = out["accuracy"] >= 0.70
    out["preferred_incong"] = out["incongruent_error_rate"] <= 0.40
    out["preferred_hca"] = out["human_choice_agreement"] >= (float(out["human_choice_agreement"].max()) - 0.03)
    out["target_incong_distance"] = np.where(
        out["incongruent_error_rate"].between(0.20, 0.40),
        0.0,
        np.minimum((out["incongruent_error_rate"] - 0.20).abs(), (out["incongruent_error_rate"] - 0.40).abs()),
    )
    out["pareto_balance_score"] = (
        1.2 * out["accuracy"]
        + 0.8 * out["human_choice_agreement"]
        + 1.0 / (1.0 + out["abs_gap_q90_minus_q10"])
        + 1.0 / (1.0 + out["abs_gap_q95_minus_median"])
        + 1.0 / (1.0 + (out["fastest_bin_accuracy"] - href["human_fastest_bin_accuracy"]).abs())
        + 0.25 * out["target_recovery_time_error_minus_correct"].clip(lower=0)
        - 0.8 * out["target_incong_distance"]
    )
    return out.sort_values(["passes_hard_constraints", "preferred_accuracy", "pareto_balance_score"], ascending=[False, False, False])


def pareto_front(df: pd.DataFrame) -> pd.DataFrame:
    part = df[df["passes_hard_constraints"]].copy()
    if part.empty:
        part = df.copy()
    max_cols = ["accuracy", "human_choice_agreement", "target_recovery_time_error_minus_correct"]
    min_cols = ["abs_gap_q90_minus_q10", "abs_gap_q95_minus_median", "target_incong_distance"]
    if "abs_gap_fastest_bin_accuracy" not in part:
        part["abs_gap_fastest_bin_accuracy"] = part["gap_fastest_bin_accuracy"].abs()
    min_cols.append("abs_gap_fastest_bin_accuracy")
    vals_max = part[max_cols].to_numpy(dtype=float)
    vals_min = part[min_cols].to_numpy(dtype=float)
    dominated = np.zeros(len(part), dtype=bool)
    for i in range(len(part)):
        if dominated[i]:
            continue
        better_or_equal_max = vals_max >= vals_max[i]
        better_or_equal_min = vals_min <= vals_min[i]
        all_better_or_equal = better_or_equal_max.all(axis=1) & better_or_equal_min.all(axis=1)
        strictly = (vals_max > vals_max[i]).any(axis=1) | (vals_min < vals_min[i]).any(axis=1)
        dom = all_better_or_equal & strictly
        dom[i] = False
        if dom.any():
            dominated[i] = True
    return part.loc[~dominated].sort_values("pareto_balance_score", ascending=False)


def assign_top_labels(front: pd.DataFrame) -> pd.DataFrame:
    out = front.copy()
    labels = {idx: [] for idx in out.index}
    if out.empty:
        out["pareto_label"] = ""
        return out
    labels[out["abs_gap_q90_minus_q10"].add(out["abs_gap_q95_minus_median"]).idxmin()].append("best_rt_shape")
    labels[out["accuracy"].sub(out["target_incong_distance"]).idxmax()].append("best_accuracy_balance")
    labels[out["gap_fastest_bin_accuracy"].abs().idxmin()].append("best_caf")
    labels[out["target_recovery_time_error_minus_correct"].idxmax()].append("best_mechanism")
    labels[out["pareto_balance_score"].idxmax()].append("best_overall_pareto")
    out["pareto_label"] = [";".join(labels[idx]) for idx in out.index]
    return out


def run_candidate(
    cache: Dict[str, np.ndarray],
    outputs_cache: Dict[Tuple[float, int, str, float, float, float], Dict[str, np.ndarray]],
    *,
    href: Dict[str, float],
    gain: float,
    threshold: float,
    cfg: ReadoutConfig,
    seed: int,
    sigma_type: str,
    sigma_base: float,
    sigma_middle: float,
    sigma_conflict: float,
    dt_ms: int,
    t0_seconds: float,
    time_steps: int,
    noise_ampa: float,
    choice_temperature: float,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    variant_type = "deterministic" if sigma_type == "none" else "variational"
    key = (float(gain), int(seed), sigma_type, float(sigma_base), float(sigma_middle), float(sigma_conflict))
    if key not in outputs_cache:
        ww_input = build_natural_input(
            cache,
            evidence_gain=gain,
            time_steps=time_steps,
            variant_type=variant_type,
            sigma_type=sigma_type,
            sigma_base=sigma_base,
            sigma_middle=sigma_middle,
            sigma_conflict=sigma_conflict,
            seed=seed,
        )
        outputs_cache[key] = run_ww(
            ww_input,
            time_steps=time_steps,
            dt_ms=dt_ms,
            threshold=threshold,
            noise_ampa=noise_ampa,
            device="cpu",
            seed=seed,
            readout_mode="baseline",
            t0_seconds=t0_seconds,
            choice_temperature=choice_temperature,
        )
    outputs = outputs_cache[key]
    name = pareto_name("pareto", gain, threshold, cfg.sustained_k, cfg.margin, cfg.min_decision_time, f"{sigma_type}_sb{sigma_base:.2f}_sm{sigma_middle:.2f}_sc{sigma_conflict:.2f}", seed)
    base = base_condition_df(
        cache,
        outputs,
        condition_name=name,
        variant_type=variant_type,
        evidence_gain=gain,
        threshold=threshold,
        seed=seed,
        sigma_type=sigma_type,
        sigma_base=sigma_base,
        sigma_middle=sigma_middle,
        sigma_conflict=sigma_conflict,
    )
    df = apply_readout(base, outputs, cfg=cfg, threshold=threshold, dt_ms=dt_ms, t0_seconds=t0_seconds)
    df["condition_name"] = name
    df["condition"] = name
    return df, outputs


def plot_refinement(
    out_dir: Path,
    *,
    cache: Dict[str, np.ndarray],
    summary: pd.DataFrame,
    front: pd.DataFrame,
    top10: pd.DataFrame,
    caf: pd.DataFrame,
    human_check: pd.DataFrame,
    top_dfs: Dict[str, pd.DataFrame],
    t0_seconds: float,
) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    human_rt = np.asarray(cache["true_rt"], dtype=float)

    def shifted(df: pd.DataFrame) -> np.ndarray:
        decision = df["pred_rt"].to_numpy(dtype=float) - t0_seconds
        return decision + (human_rt.mean() - decision.mean())

    for x, y, fname, xlabel, ylabel in [
        ("accuracy", "q90_minus_q10", "pareto_accuracy_vs_rt_spread.png", "accuracy", "q90 - q10"),
        ("accuracy", "q95_minus_median", "pareto_accuracy_vs_q95_tail.png", "accuracy", "q95 - median"),
        ("incongruent_error_rate", "q95_minus_median", "pareto_incongruent_error_vs_rt_tail.png", "incongruent error rate", "q95 - median"),
        ("fastest_bin_accuracy", "q90_minus_q10", "pareto_fastest_bin_accuracy_vs_rt_spread.png", "fastest bin accuracy", "q90 - q10"),
    ]:
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        ax.scatter(summary[x], summary[y], s=22, alpha=0.35, label="local candidates")
        ax.scatter(front[x], front[y], s=48, alpha=0.9, label="Pareto front")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / fname, dpi=220)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    ax.hist(human_rt, bins=30, density=True, histtype="step", linewidth=2.0, label="human", color="#222222")
    for name, label in list(top_dfs.items())[:5]:
        ax.hist(shifted(label), bins=30, density=True, histtype="step", linewidth=1.5, label=name[:34])
    ax.set_xlabel("RT after t0 mean alignment (s)")
    ax.set_ylabel("density")
    ax.set_title("t0 shifts location but not shape")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "rt_distribution_t0_shifted_top_candidates_vs_human.png", dpi=220)
    plt.close(fig)

    qs = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    qlabels = ["q10", "q25", "q50", "q75", "q90", "q95"]
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(qlabels, [q(human_rt, p) for p in qs], marker="o", color="#222222", label="human")
    for name, df in list(top_dfs.items())[:5]:
        ax.plot(qlabels, [q(shifted(df), p) for p in qs], marker="o", label=name[:28])
    ax.set_ylabel("RT after t0 mean alignment (s)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "rt_quantile_comparison_top_candidates.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    human_caf = caf[caf["source"].eq("human")].drop_duplicates("rt_bin")
    ax.plot(human_caf["rt_bin"], human_caf["accuracy"], marker="o", color="#222222", label="human")
    for name in list(top_dfs.keys())[:5]:
        part = caf[(caf["condition_name"].eq(name)) & (caf["source"].eq("model"))]
        ax.plot(part["rt_bin"], part["accuracy"], marker="o", label=name[:28])
    ax.set_xlabel("RT bin")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "caf_top_candidates_vs_human.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
    for name, df in list(top_dfs.items())[:3]:
        axes[0].hist(df.loc[df["model_correct"], "pred_rt"], bins=22, density=True, histtype="step", label=f"{name[:18]} correct")
        axes[0].hist(df.loc[~df["model_correct"], "pred_rt"], bins=22, density=True, histtype="step", linestyle="--", label=f"{name[:18]} error")
        inc = df[df["congruency"].eq(1)]
        axes[1].hist(inc.loc[inc["model_correct"], "pred_rt"], bins=22, density=True, histtype="step", label=f"{name[:18]} inc cor")
        axes[1].hist(inc.loc[~inc["model_correct"], "pred_rt"], bins=22, density=True, histtype="step", linestyle="--", label=f"{name[:18]} inc err")
    axes[0].set_title("Correct vs error")
    axes[1].set_title("Incongruent correct vs error")
    for ax in axes:
        ax.set_xlabel("model RT (s)")
        ax.legend(fontsize=6)
    axes[0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(fig_dir / "correct_vs_error_rt_distribution_top_candidates.png", dpi=220)
    fig.savefig(fig_dir / "incongruent_correct_vs_error_rt_distribution_top_candidates.png", dpi=220)
    plt.close(fig)

    topm = top10.head(8)
    x = np.arange(len(topm))
    labels = [str(v)[:18] for v in topm["condition_name"]]
    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    ax.bar(x - 0.18, topm["target_recovery_time_correct_mean"], width=0.36, label="correct")
    ax.bar(x + 0.18, topm["target_recovery_time_error_mean"], width=0.36, label="error")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("target recovery time (s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "target_recovery_time_correct_vs_error_top_candidates.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    ax.bar(x - 0.18, topm["s_target_minus_flanker_at_readout_correct"], width=0.36, label="correct")
    ax.bar(x + 0.18, topm["s_target_minus_flanker_at_readout_error"], width=0.36, label="error")
    ax.axhline(0, color="#222222", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("s_target - s_flanker at readout")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "readout_s_target_minus_flanker_top_candidates.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    ax.plot(x, topm["early_flanker_dominance_rate_in_incongruent_error"], marker="o", label="early flanker in errors")
    ax.plot(x, topm["late_target_recovery_rate_in_incongruent_correct"], marker="o", label="late target in correct")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "mechanism_summary_top_candidates.png", dpi=220)
    plt.close(fig)


def write_markdown(
    path: Path,
    *,
    human_check: pd.DataFrame,
    summary: pd.DataFrame,
    front: pd.DataFrame,
    top10: pd.DataFrame,
    var_summary: pd.DataFrame,
) -> None:
    h = human_check.iloc[0]
    best = top10.iloc[0]
    prev = summary[summary["condition_name"].eq(PREV_OPT)]
    prev_text = ""
    if not prev.empty:
        p = prev.iloc[0]
        prev_text = f"Previous optimized best: accuracy={p['accuracy']:.3f}, q90-q10={p['q90_minus_q10']:.3f}, q95-median={p['q95_minus_median']:.3f}, incongruent error={p['incongruent_error_rate']:.3f}."
    var_best_text = "Variational retest unavailable."
    if not var_summary.empty:
        vb = var_summary.iloc[0]
        var_best_text = f"Best variational seed-average: `{vb['condition_name']}`, accuracy={vb['accuracy']:.3f}, q90-q10={vb['q90_minus_q10']:.3f}, q95-median={vb['q95_minus_median']:.3f}."

    rows = []
    for _, row in top10.head(5).iterrows():
        rows.append(
            f"- {row['pareto_label'] or 'pareto'}: `{row['condition_name']}`; "
            f"acc={row['accuracy']:.3f}, HCA={row['human_choice_agreement']:.3f}, "
            f"inc_err={row['incongruent_error_rate']:.3f}, q90-q10={row['q90_minus_q10']:.3f}, "
            f"q95-med={row['q95_minus_median']:.3f}, fastest={row['fastest_bin_accuracy']:.3f}, "
            f"err-corr={row['error_minus_correct_rt']:.3f}, recovery_gap={row['target_recovery_time_error_minus_correct']:.3f}"
        )

    text = f"""# RT Pareto Refinement for Natural Layer-to-Time Wong-Wang Model

## 1. Goal

This stage performs local Pareto refinement around the previous sustained-crossing RT-shape solution. The goal is to balance RT shape, accuracy, CAF, error pattern, and DMC-like mechanism preservation. Mean RT is not the main selection target because t0 can shift location.

## 2. Starting Point

Sustained crossing with k=3 improved q90-q10 from 0.020s to about 0.120s and q95-median from 0.020s to about 0.140s, while preserving DMC-like target/flanker dynamics. The remaining issue is balance: accuracy was low, incongruent error rate was high, and fastest-bin accuracy was still above human.

{prev_text}

## 3. Human RT Baseline Check

Human RT uses the same 500 diagnostic trials. mean={h['human_mean_rt']:.3f}, median={h['human_median_rt']:.3f}, q90-q10={h['human_q90_minus_q10']:.3f}, q95-median={h['human_q95_minus_median']:.3f}. pandas skew={h['human_skewness_pandas']:.3f}, scipy skew={h['human_skewness_scipy']:.3f}, 1% trimmed skew={h['human_skewness_trimmed_1pct']:.3f}, 5% trimmed skew={h['human_skewness_trimmed_5pct']:.3f}. min RT={h['min_rt']:.3f}, max RT={h['max_rt']:.3f}, non-positive RT count={int(h['n_rt_le_zero'])}, extreme-high RT count={int(h['n_rt_extreme_high'])}.

The skewness is negative in this 500-trial subset under both pandas and scipy, and remains negative after trimming. This should be reported as a property of the current diagnostic subset, not assumed to represent the full human RT distribution.

## 4. Local Refinement Methods

The script tested local gain/threshold values around gain=1.00 and threshold=0.14, sustained_k in 2-5, margin in 0.00-0.05, and minimum decision time in 0.00-0.10. It then selected deterministic candidates satisfying RT and mechanism constraints, generated a Pareto front, and ran a lightweight variational retest on the top deterministic candidates.

## 5. Main Results: RT Shape

Best top candidate q90-q10={best['q90_minus_q10']:.3f}; human q90-q10={h['human_q90_minus_q10']:.3f}. q95-median={best['q95_minus_median']:.3f}; human q95-median={h['human_q95_minus_median']:.3f}. t0-aligned visualizations are saved, but t0 was not used to select the model.

## 6. Main Results: Accuracy and Incongruent Error Balance

Best top candidate accuracy={best['accuracy']:.3f}, incongruent error rate={best['incongruent_error_rate']:.3f}. This checks whether the model can keep RT spread without collapsing into final-only or middle-only behavior.

## 7. Main Results: CAF and Fast-error Pattern

Best top candidate fastest-bin accuracy={best['fastest_bin_accuracy']:.3f}; human fastest-bin accuracy={h.get('human_fastest_bin_accuracy', float('nan')):.3f}. error-minus-correct RT={best['error_minus_correct_rt']:.3f}; incongruent error-minus-correct RT={best['incongruent_error_minus_correct_rt']:.3f}. CAF tables and plots are exported.

## 8. Main Results: Mechanism Preservation

Best top candidate target recovery error-minus-correct gap={best['target_recovery_time_error_minus_correct']:.3f}. Early flanker dominance in incongruent errors={best['early_flanker_dominance_rate_in_incongruent_error']:.3f}; late target recovery in incongruent correct={best['late_target_recovery_rate_in_incongruent_correct']:.3f}. The DMC-like mechanism is preserved for Pareto candidates passing hard constraints.

## 9. Variational Retest

{var_best_text} Variational sampling did not become the main explanation unless a listed seed-average improves the Pareto balance without hurting accuracy or mechanism preservation.

## 10. Best Candidates and Trade-offs

{chr(10).join(rows)}

## 11. Interpretation

Sustained crossing remains the key readout change that converts natural layer-to-time internal dynamics into broader RT distributions. Mean RT can be handled by t0, but RT shape must come from decision/readout dynamics. If the current Pareto front is adequate, the next step should be subject-level and image-identity validation. AR(1) should only be considered if right tail remains insufficient after local readout refinement. Stochastic stopping should remain secondary and only be considered if fast-error behavior remains missing.

## 12. Recommended Next Steps

1. Keep the best Pareto candidate as the next local working model.
2. Validate at subject level.
3. Validate across image identities.
4. Keep variational sampling as a secondary uncertainty check.
5. Do not add AR(1) yet.
6. Do not add stochastic stopping yet.
7. The results are suitable for a meeting summary with the trade-off caveat.

## 13. Short Chinese Summary for Discussion

我们已经确认 natural layer-to-time evidence 可以产生 DMC-like 的 early flanker / late target 内部动态。之前模型 RT 太窄，sustained crossing 明显改善了 RT shape；当前问题是 accuracy、incongruent error、CAF 和 RT spread 的平衡。本次局部 Pareto refinement 只围绕 previous optimized best 附近做细化，不做大规模扫参。mean RT 不是核心，因为 t0 可以整体平移；核心是 RT 分布右尾、fast-error、CAF 和 target/flanker 机制是否同时成立。当前结果用于选择下一步 subject-level / image-identity validation 的候选模型。
"""
    path.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_path", default="artifacts/results/model/diagnostics/layerwise_evidence_cache/layerwise_evidence.npz")
    parser.add_argument("--output_dir", default=OUT_DIR)
    parser.add_argument("--max_trials", type=int, default=500)
    parser.add_argument("--time_steps", type=int, default=160)
    parser.add_argument("--dt_ms", type=int, default=10)
    parser.add_argument("--t0_seconds", type=float, default=0.25)
    parser.add_argument("--noise_ampa", type=float, default=0.02)
    parser.add_argument("--choice_temperature", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20260527)
    parser.add_argument("--n_variational_seeds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = resolve_path(args.output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cache = load_cache(resolve_path(args.cache_path), args.max_trials)
    href = human_reference(cache)
    human_check = human_baseline_check(cache)
    human_check.to_csv(out_dir / "human_rt_baseline_check.csv", index=False)
    plot_human_baseline(cache, fig_dir)

    outputs_cache: Dict[Tuple[float, int, str, float, float, float], Dict[str, np.ndarray]] = {}
    candidate_params: Dict[Tuple[float, float, int, float, float], str] = {}

    for gain in [0.90, 1.00, 1.10, 1.20, 1.30, 1.40]:
        for th in [0.13, 0.14, 0.15, 0.16, 0.17]:
            candidate_params[(gain, th, 3, 0.00, 0.00)] = "step_a_gain_threshold"
    for k in [2, 3, 4, 5]:
        candidate_params[(1.00, 0.14, k, 0.00, 0.00)] = "step_a_k"
    for margin in [0.00, 0.01, 0.02, 0.03, 0.05]:
        candidate_params[(1.00, 0.14, 3, margin, 0.00)] = "step_a_margin"
    for min_dt in [0.00, 0.03, 0.05, 0.08, 0.10]:
        candidate_params[(1.00, 0.14, 3, 0.00, min_dt)] = "step_a_min_dt"

    rows: List[Dict[str, Any]] = []
    caf_parts: List[pd.DataFrame] = []
    mech_rows: List[Dict[str, Any]] = []
    top_trial_frames: List[pd.DataFrame] = []
    top_dfs: Dict[str, pd.DataFrame] = {}
    output_lookup: Dict[str, Dict[str, np.ndarray]] = {}

    def eval_param(gain: float, th: float, k: int, margin: float, min_dt: float, stage: str) -> Tuple[Dict[str, Any], pd.DataFrame, Dict[str, np.ndarray]]:
        cfg = ReadoutConfig("sustained_crossing", min_decision_time=min_dt, sustained_k=k, margin=margin)
        df, outputs = run_candidate(
            cache,
            outputs_cache,
            href=href,
            gain=gain,
            threshold=th,
            cfg=cfg,
            seed=args.seed,
            sigma_type="none",
            sigma_base=0.0,
            sigma_middle=0.0,
            sigma_conflict=0.0,
            dt_ms=args.dt_ms,
            t0_seconds=args.t0_seconds,
            time_steps=args.time_steps,
            noise_ampa=args.noise_ampa,
            choice_temperature=args.choice_temperature,
        )
        name = str(df["condition_name"].iloc[0])
        row = candidate_metric_row(
            name=name,
            df=df,
            outputs=outputs,
            href=href,
            gain=gain,
            threshold=th,
            cfg=cfg,
            seed=args.seed,
            variant_type="deterministic",
            sigma_type="none",
            sigma_base=0.0,
            sigma_middle=0.0,
            sigma_conflict=0.0,
            dt_ms=args.dt_ms,
            t0_seconds=args.t0_seconds,
        )
        row["refinement_stage"] = stage
        return row, df, outputs

    for (gain, th, k, margin, min_dt), stage in sorted(candidate_params.items()):
        row, df, outputs = eval_param(gain, th, k, margin, min_dt, stage)
        rows.append(row)
        mech_rows.append({k: row[k] for k in row.keys() if k in {
            "condition_name", "schedule", "normalization", "readout_rule", "evidence_gain", "threshold",
            "sustained_k", "margin", "min_decision_time", "sigma_type", "sigma_base", "sigma_middle",
            "sigma_conflict", "seed", "variant_type", "target_recovery_time_correct_mean",
            "target_recovery_time_error_mean", "target_recovery_time_error_minus_correct",
            "early_flanker_dominance_rate_in_incongruent_error", "late_target_recovery_rate_in_incongruent_correct",
            "s_target_minus_flanker_at_readout_correct", "s_target_minus_flanker_at_readout_error",
            "readout_before_target_recovery_rate_correct", "readout_before_target_recovery_rate_error",
        }})
        caf_parts.append(rt_bins(df, row["condition_name"]))
        output_lookup[row["condition_name"]] = outputs

    step_a = add_constraints_and_scores(pd.DataFrame(rows), href)
    eligible = step_a[
        (step_a["accuracy"] >= 0.65)
        & (step_a["q90_minus_q10"] >= 0.08)
        & (step_a["q95_minus_median"] >= 0.08)
        & (step_a["incongruent_error_rate"].between(0.15, 0.50))
        & (step_a["target_recovery_time_error_minus_correct"] > 0)
    ].head(20)

    step_c_params: Dict[Tuple[float, float, int, float, float], str] = {}
    for _, r in eligible.iterrows():
        gains = sorted(set([round(float(r["evidence_gain"]) + d, 2) for d in [-0.10, 0.0, 0.10] if 0.80 <= float(r["evidence_gain"]) + d <= 1.50]))
        ths = sorted(set([round(float(r["threshold"]) + d, 2) for d in [-0.01, 0.0, 0.01] if 0.12 <= float(r["threshold"]) + d <= 0.18]))
        ks = sorted(set([int(r["sustained_k"]) + d for d in [-1, 0, 1] if 1 <= int(r["sustained_k"]) + d <= 6]))
        margins = sorted(set([round(max(0.0, float(r["margin"]) + d), 2) for d in [-0.01, 0.0, 0.01] if max(0.0, float(r["margin"]) + d) <= 0.06]))
        mins = sorted(set([round(max(0.0, float(r["min_decision_time"]) + d), 2) for d in [-0.02, 0.0, 0.02] if max(0.0, float(r["min_decision_time"]) + d) <= 0.12]))
        for gain in gains:
            for th in ths:
                for k in ks:
                    for margin in margins:
                        for min_dt in mins:
                            step_c_params[(gain, th, k, margin, min_dt)] = "step_c_local_combo"

    existing = set(candidate_params.keys())
    for param, stage in sorted(step_c_params.items()):
        if param in existing:
            continue
        row, df, outputs = eval_param(*param, stage)
        rows.append(row)
        mech_rows.append({k: row[k] for k in row.keys() if k in {
            "condition_name", "schedule", "normalization", "readout_rule", "evidence_gain", "threshold",
            "sustained_k", "margin", "min_decision_time", "sigma_type", "sigma_base", "sigma_middle",
            "sigma_conflict", "seed", "variant_type", "target_recovery_time_correct_mean",
            "target_recovery_time_error_mean", "target_recovery_time_error_minus_correct",
            "early_flanker_dominance_rate_in_incongruent_error", "late_target_recovery_rate_in_incongruent_correct",
            "s_target_minus_flanker_at_readout_correct", "s_target_minus_flanker_at_readout_error",
            "readout_before_target_recovery_rate_correct", "readout_before_target_recovery_rate_error",
        }})
        caf_parts.append(rt_bins(df, row["condition_name"]))
        output_lookup[row["condition_name"]] = outputs

    summary = add_constraints_and_scores(pd.DataFrame(rows), href)

    # Lightweight variational retest on top 5 deterministic candidates.
    top5_det = summary[summary["passes_hard_constraints"]].head(5)
    sigma_specs = [("none", 0.0, 0.0, 0.0)]
    sigma_specs += [("fixed_sigma", sb, 0.0, 0.0) for sb in [0.02, 0.05, 0.08]]
    sigma_specs += [("conflict_dependent_sigma", sb, 0.0, sc) for sb in [0.02, 0.05] for sc in [0.05, 0.10]]
    sigma_specs += [("layer_weighted_sigma", sb, sm, 0.0) for sb in [0.02, 0.05] for sm in [0.05, 0.10]]
    var_seed_rows: List[Dict[str, Any]] = []
    var_avg_rows: List[Dict[str, Any]] = []
    for _, cand in top5_det.iterrows():
        cfg = cfg_from_row(cand)
        for sigma_type, sigma_base, sigma_middle, sigma_conflict in sigma_specs:
            seed_rows = []
            seeds = [args.seed] if sigma_type == "none" else [args.seed + i for i in range(args.n_variational_seeds)]
            for seed in seeds:
                df, outputs = run_candidate(
                    cache,
                    outputs_cache,
                    href=href,
                    gain=float(cand["evidence_gain"]),
                    threshold=float(cand["threshold"]),
                    cfg=cfg,
                    seed=seed,
                    sigma_type=sigma_type,
                    sigma_base=sigma_base,
                    sigma_middle=sigma_middle,
                    sigma_conflict=sigma_conflict,
                    dt_ms=args.dt_ms,
                    t0_seconds=args.t0_seconds,
                    time_steps=args.time_steps,
                    noise_ampa=args.noise_ampa,
                    choice_temperature=args.choice_temperature,
                )
                name = str(df["condition_name"].iloc[0])
                row = candidate_metric_row(
                    name=name,
                    df=df,
                    outputs=outputs,
                    href=href,
                    gain=float(cand["evidence_gain"]),
                    threshold=float(cand["threshold"]),
                    cfg=cfg,
                    seed=seed,
                    variant_type="deterministic" if sigma_type == "none" else "variational",
                    sigma_type=sigma_type,
                    sigma_base=sigma_base,
                    sigma_middle=sigma_middle,
                    sigma_conflict=sigma_conflict,
                    dt_ms=args.dt_ms,
                    t0_seconds=args.t0_seconds,
                )
                row["parent_deterministic_condition"] = cand["condition_name"]
                var_seed_rows.append(row)
                seed_rows.append(row)
            part = pd.DataFrame(seed_rows)
            numeric = part.select_dtypes(include=[np.number]).mean(numeric_only=True).to_dict()
            avg = dict(numeric)
            avg.update(
                {
                    "condition_name": f"seedavg_{cand['condition_name']}_{sigma_type}_sb{sigma_base:.2f}_sm{sigma_middle:.2f}_sc{sigma_conflict:.2f}",
                    "parent_deterministic_condition": cand["condition_name"],
                    "schedule": SCHEDULE,
                    "normalization": NORMALIZATION,
                    "readout_rule": "sustained_crossing",
                    "evidence_gain": float(cand["evidence_gain"]),
                    "threshold": float(cand["threshold"]),
                    "sustained_k": int(cand["sustained_k"]),
                    "margin": float(cand["margin"]),
                    "min_decision_time": float(cand["min_decision_time"]),
                    "sigma_type": sigma_type,
                    "sigma_base": sigma_base,
                    "sigma_middle": sigma_middle,
                    "sigma_conflict": sigma_conflict,
                    "seed": "avg",
                    "variant_type": "deterministic" if sigma_type == "none" else "variational",
                    "n_seeds": len(seeds),
                    "refinement_stage": "variational_seedavg",
                }
            )
            var_avg_rows.append(avg)

    var_seed_summary = add_constraints_and_scores(pd.DataFrame(var_avg_rows), href) if var_avg_rows else pd.DataFrame()
    # Keep the deterministic sigma=none seed-average in the variational file for audit,
    # but do not duplicate it in the Pareto front because the deterministic row already exists.
    var_for_front = var_seed_summary[~var_seed_summary["sigma_type"].eq("none")].copy() if not var_seed_summary.empty else var_seed_summary
    combined = add_constraints_and_scores(pd.concat([summary, var_for_front], ignore_index=True, sort=False), href)
    front = assign_top_labels(pareto_front(combined))
    top10 = front.head(10).copy()
    if len(top10) < 10:
        top10 = assign_top_labels(pd.concat([top10, combined.head(10 - len(top10))], ignore_index=True).drop_duplicates("condition_name"))

    # Recompute top candidate data frames for plots and trial-level export.
    for _, cand in top10.head(8).iterrows():
        if str(cand["seed"]) == "avg":
            parent_name = cand.get("parent_deterministic_condition", cand["condition_name"])
            parent = summary[summary["condition_name"].eq(parent_name)]
            if parent.empty:
                continue
            cand_eval = parent.iloc[0]
        else:
            cand_eval = cand
        cfg = cfg_from_row(cand_eval)
        df, outputs = run_candidate(
            cache,
            outputs_cache,
            href=href,
            gain=float(cand_eval["evidence_gain"]),
            threshold=float(cand_eval["threshold"]),
            cfg=cfg,
            seed=args.seed,
            sigma_type="none",
            sigma_base=0.0,
            sigma_middle=0.0,
            sigma_conflict=0.0,
            dt_ms=args.dt_ms,
            t0_seconds=args.t0_seconds,
            time_steps=args.time_steps,
            noise_ampa=args.noise_ampa,
            choice_temperature=args.choice_temperature,
        )
        df["condition_name"] = str(cand_eval["condition_name"])
        df["condition"] = str(cand_eval["condition_name"])
        top_dfs[str(cand_eval["condition_name"])] = df
        top_trial_frames.append(df.assign(export_group="top_pareto"))

    # Ensure current and previous candidates are present in CAF/plot context if not already selected.
    for gain, th, k, margin, min_dt, label in [(1.0, 0.14, 3, 0.0, 0.0, PREV_OPT), (2.0, 0.12, 1, 0.0, 0.0, BEST_DET)]:
        cfg = ReadoutConfig("sustained_crossing", min_decision_time=min_dt, sustained_k=k, margin=margin)
        df, outputs = run_candidate(
            cache,
            outputs_cache,
            href=href,
            gain=gain,
            threshold=th,
            cfg=cfg,
            seed=args.seed,
            sigma_type="none",
            sigma_base=0.0,
            sigma_middle=0.0,
            sigma_conflict=0.0,
            dt_ms=args.dt_ms,
            t0_seconds=args.t0_seconds,
            time_steps=args.time_steps,
            noise_ampa=args.noise_ampa,
            choice_temperature=args.choice_temperature,
        )
        df["condition_name"] = label
        df["condition"] = label
        if label not in top_dfs:
            top_dfs[label] = df
            top_trial_frames.append(df.assign(export_group="reference"))
        caf_parts.append(rt_bins(df, label))

    caf = pd.concat(caf_parts, ignore_index=True)
    trial_level = pd.concat(top_trial_frames, ignore_index=True) if top_trial_frames else pd.DataFrame()
    mechanism_summary = pd.DataFrame(mech_rows)

    combined.to_csv(out_dir / "rt_pareto_refinement_summary.csv", index=False)
    front.to_csv(out_dir / "rt_pareto_front_candidates.csv", index=False)
    top10.to_csv(out_dir / "rt_pareto_top10_candidates.csv", index=False)
    caf.to_csv(out_dir / "rt_pareto_caf_by_condition.csv", index=False)
    mechanism_summary.to_csv(out_dir / "rt_pareto_mechanism_summary.csv", index=False)
    pd.DataFrame(var_seed_rows).to_csv(out_dir / "rt_pareto_variational_seed_level.csv", index=False)
    var_seed_summary.to_csv(out_dir / "rt_pareto_variational_seed_summary.csv", index=False)
    trial_level.to_csv(out_dir / "rt_pareto_refinement_trial_level.csv", index=False)

    plot_refinement(
        out_dir,
        cache=cache,
        summary=combined,
        front=front,
        top10=top10,
        caf=caf,
        human_check=human_check,
        top_dfs=top_dfs,
        t0_seconds=args.t0_seconds,
    )
    write_markdown(out_dir / "rt_pareto_refinement_summary.md", human_check=human_check, summary=combined, front=front, top10=top10, var_summary=var_seed_summary)
    (out_dir / "metadata.json").write_text(
        json.dumps(to_jsonable({"n_candidates": int(len(combined)), "n_pareto_front": int(len(front)), "top_candidate": str(top10.iloc[0]["condition_name"])}), indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
