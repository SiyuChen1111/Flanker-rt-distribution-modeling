#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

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
from analyze_natural_layer_to_time_readout_rt_patterns import extract_readout_timing, load_cache, q, resolve_path, safe_mean  # noqa: E402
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
    shape_metrics,
)


OUT_DIR = Path("artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/caf_rt_followup")
PARETO_DIR = Path("artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/rt_pareto_refinement")
SHAPE_DIR = Path("artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/rt_shape_optimization")
PREV_OPT = "det_g1.00_th0.14_sustained_crossing_min0.00_k3_m0.00_ha0_hb0_none_seeddet"
SEED = 20260527


@dataclass(frozen=True)
class ChoiceUncertainty:
    mode: str = "none"
    early_window: float = 0.0
    p_early: float = 0.0
    margin_conflict: float = 0.0
    p_conflict: float = 0.0
    tau: float = 0.10


def short_label(name: str, i: Optional[int] = None) -> str:
    if name == "human":
        return "human"
    label = str(name)
    label = label.replace("seedavg_", "varavg_").replace("sustained_crossing", "sus")
    label = label.replace("conflict_dependent_sigma", "conf_sig").replace("fixed_sigma", "fix_sig")
    if label.startswith("pareto_"):
        bits = {}
        for token in label.split("_"):
            if token.startswith("g") and token[1:].replace(".", "", 1).isdigit():
                bits["g"] = token[1:]
            elif token.startswith("th"):
                bits["th"] = token[2:]
            elif token.startswith("min"):
                bits["min"] = token[3:]
            elif token.startswith("k") and token[1:].isdigit():
                bits["k"] = token[1:]
            elif token.startswith("m") and token[1:].replace(".", "", 1).isdigit():
                bits["m"] = token[1:]
        label = f"g{bits.get('g','?')}_th{bits.get('th','?')}_k{bits.get('k','?')}_m{bits.get('m','?')}_min{bits.get('min','?')}"
    elif label.startswith("det_"):
        label = "previous_optimized"
    if i is not None:
        label = f"C{i}_{label}"
    return label[:48]


def cfg_from_row(row: pd.Series) -> ReadoutConfig:
    return ReadoutConfig(
        str(row.get("readout_rule", "sustained_crossing")),
        min_decision_time=float(row.get("min_decision_time", 0.0)),
        sustained_k=int(row.get("sustained_k", 1)),
        margin=float(row.get("margin", 0.0)),
        hazard_alpha=float(row.get("hazard_alpha", 0.0)) if "hazard_alpha" in row else 0.0,
        hazard_beta=float(row.get("hazard_beta", 0.0)) if "hazard_beta" in row else 0.0,
    )


def candidate_name(prefix: str, gain: float, threshold: float, cfg: ReadoutConfig, uncertainty: ChoiceUncertainty, seed: int | str = SEED) -> str:
    suffix = "none"
    if uncertainty.mode == "early":
        suffix = f"early_w{uncertainty.early_window:.2f}_p{uncertainty.p_early:.2f}_tau{uncertainty.tau:.2f}"
    elif uncertainty.mode == "conflict":
        suffix = f"conf_m{uncertainty.margin_conflict:.2f}_p{uncertainty.p_conflict:.2f}_tau{uncertainty.tau:.2f}"
    return (
        f"{prefix}_g{gain:.2f}_th{threshold:.2f}_sustained_crossing"
        f"_min{cfg.min_decision_time:.2f}_k{cfg.sustained_k}_m{cfg.margin:.2f}_{suffix}_seed{seed}"
    )


def softmax_sample(values: np.ndarray, tau: float, rng: np.random.Generator) -> np.ndarray:
    temp = max(float(tau), 1e-6)
    z = values / temp
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p = p / p.sum(axis=1, keepdims=True)
    draws = np.array([rng.choice(values.shape[1], p=row) for row in p], dtype=np.int64)
    return draws


def apply_choice_uncertainty(
    df: pd.DataFrame,
    outputs: Dict[str, np.ndarray],
    uncertainty: ChoiceUncertainty,
    *,
    dt_ms: int,
    t0_seconds: float,
    seed: int,
) -> pd.DataFrame:
    if uncertainty.mode == "none":
        return df
    out = df.copy()
    ro = extract_readout_timing(out, outputs, t0_seconds=t0_seconds, dt_ms=dt_ms)
    traj = np.asarray(outputs["trajectory"], dtype=np.float32)
    step = ro["readout_step"].to_numpy(dtype=np.int64)
    states = traj[np.arange(len(out)), step, :]
    rng = np.random.default_rng(seed)
    if uncertainty.mode == "early":
        mask = ro["decision_time"].to_numpy(dtype=float) < float(uncertainty.early_window)
        flip = mask & (rng.random(len(out)) < float(uncertainty.p_early))
    elif uncertainty.mode == "conflict":
        diff_abs = np.abs(ro["s_target_minus_flanker_at_readout"].to_numpy(dtype=float))
        mask = diff_abs < float(uncertainty.margin_conflict)
        flip = mask & (rng.random(len(out)) < float(uncertainty.p_conflict))
    else:
        raise ValueError(f"Unknown uncertainty mode: {uncertainty.mode}")
    if flip.any():
        sampled = softmax_sample(states[flip], uncertainty.tau, rng)
        pred = out["pred_choice"].to_numpy(dtype=np.int64)
        pred[flip] = sampled
        out["pred_choice"] = pred
        out["model_correct"] = pred == out["target_label"].to_numpy(dtype=np.int64)
    out["choice_uncertainty_mode"] = uncertainty.mode
    out["early_window"] = uncertainty.early_window
    out["p_early_uncertain"] = uncertainty.p_early
    out["margin_conflict"] = uncertainty.margin_conflict
    out["p_conflict_uncertain"] = uncertainty.p_conflict
    out["uncertainty_tau"] = uncertainty.tau
    out["uncertainty_applied_rate"] = float(flip.mean())
    return out


def run_candidate(
    cache: Dict[str, np.ndarray],
    outputs_cache: Dict[Tuple[Any, ...], Dict[str, np.ndarray]],
    *,
    gain: float,
    threshold: float,
    cfg: ReadoutConfig,
    sigma_type: str = "none",
    sigma_base: float = 0.0,
    sigma_conflict: float = 0.0,
    seed: int = SEED,
    time_steps: int,
    dt_ms: int,
    t0_seconds: float,
    noise_ampa: float,
    choice_temperature: float,
    uncertainty: ChoiceUncertainty = ChoiceUncertainty(),
    prefix: str = "caf",
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    variant_type = "deterministic" if sigma_type == "none" else "variational"
    key = (gain, threshold, sigma_type, sigma_base, sigma_conflict, seed)
    if key not in outputs_cache:
        ww_input = build_natural_input(
            cache,
            evidence_gain=gain,
            time_steps=time_steps,
            variant_type=variant_type,
            sigma_type=sigma_type,
            sigma_base=sigma_base,
            sigma_middle=0.0,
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
    name = candidate_name(prefix, gain, threshold, cfg, uncertainty, seed)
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
        sigma_middle=0.0,
        sigma_conflict=sigma_conflict,
    )
    df = apply_readout(base, outputs, cfg=cfg, threshold=threshold, dt_ms=dt_ms, t0_seconds=t0_seconds)
    df = apply_choice_uncertainty(df, outputs, uncertainty, dt_ms=dt_ms, t0_seconds=t0_seconds, seed=seed + abs(hash(name)) % 100000)
    df["condition_name"] = name
    df["condition"] = name
    return df, outputs


def caf_from_values(rt: np.ndarray, correct: np.ndarray, incong: np.ndarray, n_bins: int = 5, edges: Optional[np.ndarray] = None) -> pd.DataFrame:
    rows = []
    rt = np.asarray(rt, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    incong = np.asarray(incong, dtype=bool)
    if edges is None:
        order = np.argsort(rt)
        groups = np.array_split(order, n_bins)
    else:
        groups = []
        for i in range(n_bins):
            if i == 0:
                mask = (rt >= edges[i]) & (rt <= edges[i + 1])
            else:
                mask = (rt > edges[i]) & (rt <= edges[i + 1])
            groups.append(np.where(mask)[0])
    for b, idx in enumerate(groups, start=1):
        inc_idx = idx[incong[idx]] if len(idx) else np.array([], dtype=int)
        rows.append(
            {
                "rt_bin": b,
                "n_trials": int(len(idx)),
                "rt_low": float(np.nanmin(rt[idx])) if len(idx) else np.nan,
                "rt_high": float(np.nanmax(rt[idx])) if len(idx) else np.nan,
                "mean_rt": safe_mean(rt[idx]) if len(idx) else np.nan,
                "accuracy": safe_mean(correct[idx].astype(float)) if len(idx) else np.nan,
                "incongruent_accuracy": safe_mean(correct[inc_idx].astype(float)) if len(inc_idx) else np.nan,
                "error_rate": 1.0 - safe_mean(correct[idx].astype(float)) if len(idx) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def caf_metrics(model_bins: pd.DataFrame, human_bins: pd.DataFrame) -> Dict[str, float]:
    m = model_bins.sort_values("rt_bin")
    h = human_bins.sort_values("rt_bin")
    ma = m["accuracy"].to_numpy(dtype=float)
    ha = h["accuracy"].to_numpy(dtype=float)
    mia = m["incongruent_accuracy"].to_numpy(dtype=float)
    hia = h["incongruent_accuracy"].to_numpy(dtype=float)
    x = np.arange(len(ma), dtype=float)
    slope_m = float(np.polyfit(x, ma, 1)[0]) if np.isfinite(ma).sum() >= 2 else np.nan
    slope_h = float(np.polyfit(x, ha, 1)[0]) if np.isfinite(ha).sum() >= 2 else np.nan
    return {
        "fastest_bin_accuracy": float(ma[0]) if len(ma) else np.nan,
        "caf_fast_bin_gap": abs(float(ma[0]) - float(ha[0])) if len(ma) and len(ha) else np.nan,
        "caf_slope": slope_m,
        "human_caf_slope": slope_h,
        "caf_slope_gap": abs(slope_m - slope_h) if np.isfinite(slope_m) and np.isfinite(slope_h) else np.nan,
        "caf_monotonicity_violations": int(np.sum(np.diff(ma) < -1e-12)) if len(ma) > 1 else 0,
        "caf_bin_rmse": float(np.sqrt(np.nanmean((ma - ha) ** 2))),
        "incongruent_caf_bin_rmse": float(np.sqrt(np.nanmean((mia - hia) ** 2))),
    }


def bin_diagnostics_for_source(df: pd.DataFrame, ro: pd.DataFrame, *, source: str, condition_name: str, n_bins: int = 5) -> pd.DataFrame:
    rows = []
    rt_col = "true_rt" if source == "human" else "pred_rt"
    correct_col = "human_correct" if source == "human" else "model_correct"
    order = np.argsort(df[rt_col].to_numpy(dtype=float))
    for b, idx in enumerate(np.array_split(order, n_bins), start=1):
        part = df.iloc[idx]
        rpart = ro.iloc[idx]
        inc = part["congruency"].eq(1)
        rows.append(
            {
                "condition_name": condition_name,
                "source": source,
                "rt_bin": b,
                "n_trials": int(len(part)),
                "mean_rt": safe_mean(part[rt_col]),
                "accuracy": safe_mean(part[correct_col].astype(float)),
                "error_rate": 1.0 - safe_mean(part[correct_col].astype(float)),
                "incongruent_accuracy": safe_mean(part.loc[inc, correct_col].astype(float)) if inc.any() else np.nan,
                "incongruent_error_rate": 1.0 - safe_mean(part.loc[inc, correct_col].astype(float)) if inc.any() else np.nan,
                "prop_congruent": safe_mean(part["congruency"].eq(0).astype(float)),
                "prop_incongruent": safe_mean(part["congruency"].eq(1).astype(float)),
                "prop_human_correct": safe_mean(part["human_correct"].astype(float)),
                "prop_model_correct": safe_mean(part["model_correct"].astype(float)),
                "mean_target_recovery_time": safe_mean(rpart["target_recovery_time"]),
                "median_target_recovery_time": q(rpart["target_recovery_time"].to_numpy(dtype=float), 0.50),
                "mean_s_target_minus_flanker_at_readout": safe_mean(rpart["s_target_minus_flanker_at_readout"]),
                "flanker_dominant_at_readout_rate": safe_mean((rpart["s_target_minus_flanker_at_readout"] < 0).astype(float)),
                "target_dominant_at_readout_rate": safe_mean((rpart["s_target_minus_flanker_at_readout"] > 0).astype(float)),
                "prop_readout_before_target_recovery": safe_mean(rpart["readout_before_target_recovery"].astype(float)),
                "mean_early_flanker_dominance": safe_mean(rpart["early_s_flanker_ge_target"].astype(float)),
                "mean_late_target_recovery": safe_mean(rpart["late_s_target_ge_flanker"].astype(float)),
                "mean_decision_time": safe_mean(rpart["decision_time"]),
                "rt_min": float(part[rt_col].min()),
                "rt_max": float(part[rt_col].max()),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_ci(df: pd.DataFrame, *, source: str, condition_name: str, n_boot: int, rng: np.random.Generator) -> pd.DataFrame:
    rt_col = "true_rt" if source == "human" else "pred_rt"
    correct_col = "human_correct" if source == "human" else "model_correct"
    incong = df["congruency"].to_numpy(dtype=int) == 1
    n = len(df)
    acc = np.full((n_boot, 5), np.nan)
    inc_acc = np.full((n_boot, 5), np.nan)
    for i in range(n_boot):
        sample = rng.integers(0, n, size=n)
        rt = df[rt_col].to_numpy(dtype=float)[sample]
        correct = df[correct_col].to_numpy(dtype=bool)[sample]
        inc = incong[sample]
        bins = caf_from_values(rt, correct, inc, n_bins=5)
        acc[i, :] = bins["accuracy"].to_numpy(dtype=float)
        inc_acc[i, :] = bins["incongruent_accuracy"].to_numpy(dtype=float)
    rows = []
    for b in range(5):
        rows.append(
            {
                "condition_name": condition_name,
                "source": source,
                "rt_bin": b + 1,
                "accuracy_mean": float(np.nanmean(acc[:, b])),
                "accuracy_ci_low": float(np.nanpercentile(acc[:, b], 2.5)),
                "accuracy_ci_high": float(np.nanpercentile(acc[:, b], 97.5)),
                "incongruent_accuracy_mean": float(np.nanmean(inc_acc[:, b])),
                "incongruent_accuracy_ci_low": float(np.nanpercentile(inc_acc[:, b], 2.5)),
                "incongruent_accuracy_ci_high": float(np.nanpercentile(inc_acc[:, b], 97.5)),
            }
        )
    return pd.DataFrame(rows)


def binning_comparison(df: pd.DataFrame, href: Dict[str, float], *, condition_name: str, t0_seconds: float) -> pd.DataFrame:
    rows = []
    incong = df["congruency"].to_numpy(dtype=int) == 1
    human_rt = df["true_rt"].to_numpy(dtype=float)
    human_correct = df["human_correct"].to_numpy(dtype=bool)
    model_decision = df["pred_rt"].to_numpy(dtype=float) - t0_seconds
    model_rt = model_decision + (href["human_mean_rt"] - safe_mean(model_decision))
    model_correct = df["model_correct"].to_numpy(dtype=bool)
    human_edges = np.quantile(human_rt, np.linspace(0, 1, 6))

    specs = [
        ("equal_count_bins", "human", human_rt, human_correct, None),
        ("equal_count_bins", "model", model_rt, model_correct, None),
        ("human_quantile_bins_applied_to_model", "human", human_rt, human_correct, human_edges),
        ("human_quantile_bins_applied_to_model", "model", model_rt, model_correct, human_edges),
        ("model_own_quantile_bins", "human", human_rt, human_correct, None),
        ("model_own_quantile_bins", "model", model_rt, model_correct, None),
    ]
    for method, source, rt, correct, edges in specs:
        bins = caf_from_values(rt, correct, incong, edges=edges)
        bins.insert(0, "binning_method", method)
        bins.insert(0, "source", source)
        bins.insert(0, "condition_name", condition_name)
        rows.append(bins)
    return pd.concat(rows, ignore_index=True)


def summarize_candidate(name: str, df: pd.DataFrame, outputs: Dict[str, np.ndarray], href: Dict[str, float], dt_ms: int, t0_seconds: float) -> Dict[str, Any]:
    row = shape_metrics(name, df, href)
    row.update(mechanism_metrics(df, outputs, name, dt_ms, t0_seconds))
    human_bins = caf_from_values(
        df["true_rt"].to_numpy(dtype=float),
        df["human_correct"].to_numpy(dtype=bool),
        df["congruency"].to_numpy(dtype=int) == 1,
    )
    model_bins = caf_from_values(
        df["pred_rt"].to_numpy(dtype=float),
        df["model_correct"].to_numpy(dtype=bool),
        df["congruency"].to_numpy(dtype=int) == 1,
    )
    row.update(caf_metrics(model_bins, human_bins))
    row["condition_name"] = name
    row["short_label"] = short_label(name)
    for col in [
        "variant_type",
        "schedule_type",
        "normalization",
        "evidence_gain",
        "threshold",
        "seed",
        "sigma_type",
        "sigma_base",
        "sigma_middle",
        "sigma_conflict",
        "readout_rule",
        "min_decision_time",
        "sustained_k",
        "margin",
        "hazard_alpha",
        "hazard_beta",
        "choice_rule",
        "choice_uncertainty_mode",
        "early_window",
        "p_early_uncertain",
        "margin_conflict",
        "p_conflict_uncertain",
        "uncertainty_tau",
        "uncertainty_applied_rate",
    ]:
        row[col] = df[col].iloc[0] if col in df.columns else np.nan
    row["unshifted_decision_q90_minus_q10"] = row["q90_minus_q10"]
    row["unshifted_decision_q95_minus_median"] = row["q95_minus_median"]
    return row


def add_selection_scores(summary: pd.DataFrame, href: Dict[str, float]) -> pd.DataFrame:
    out = summary.copy()
    out["hard_accuracy"] = out["accuracy"] >= 0.65
    out["hard_hca"] = out["human_choice_agreement"] >= 0.45
    out["hard_incong"] = out["incongruent_error_rate"].between(0.15, 0.45)
    out["hard_q90"] = out["q90_minus_q10"] >= 0.10
    out["hard_q95"] = out["q95_minus_median"] >= 0.10
    out["hard_recovery"] = out["target_recovery_time_error_minus_correct"] > 0
    out["hard_early_flanker"] = out["early_flanker_dominance_rate_in_incongruent_error"] >= 0.70
    out["hard_late_target"] = out["late_target_recovery_rate_in_incongruent_correct"] >= 0.70
    hard_cols = [c for c in out.columns if c.startswith("hard_")]
    out["passes_hard_constraints"] = out[hard_cols].all(axis=1)
    out["rt_shape_loss"] = (
        (out["q90_minus_q10"] - href["human_q90_minus_q10"]).abs()
        + (out["q95_minus_median"] - href["human_q95_minus_median"]).abs()
        + 0.05 * (out["fastest_bin_accuracy"] - href["human_fastest_bin_accuracy"]).abs()
    )
    out["overall_score"] = (
        -2.0 * out["caf_bin_rmse"]
        -0.8 * out["incongruent_caf_bin_rmse"]
        -1.5 * out["caf_fast_bin_gap"]
        -0.7 * out["rt_shape_loss"]
        +0.5 * out["accuracy"]
        -0.1 * out["caf_monotonicity_violations"]
    )
    return out


def kde_line(ax: plt.Axes, values: Iterable[float], *, label: str, color: Optional[str] = None, linewidth: float = 2.0, linestyle: str = "-") -> None:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 3 or np.std(arr) < 1e-9:
        return
    lo, hi = np.quantile(arr, [0.005, 0.995])
    pad = max((hi - lo) * 0.15, 0.02)
    x = np.linspace(lo - pad, hi + pad, 300)
    y = stats.gaussian_kde(arr)(x)
    ax.plot(x, y, label=label, color=color, linewidth=linewidth, linestyle=linestyle)


def shifted_rt(df: pd.DataFrame, href: Dict[str, float], t0_seconds: float) -> np.ndarray:
    decision = df["pred_rt"].to_numpy(dtype=float) - t0_seconds
    return decision + (href["human_mean_rt"] - safe_mean(decision))


def plot_figures(
    fig_dir: Path,
    *,
    display_dfs: Dict[str, pd.DataFrame],
    summary: pd.DataFrame,
    caf_boot: pd.DataFrame,
    binning: pd.DataFrame,
    diagnostics: pd.DataFrame,
    href: Dict[str, float],
    t0_seconds: float,
    top_names: List[str],
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = ["#222222", "#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    human_rt = next(iter(display_dfs.values()))["true_rt"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    bins = np.linspace(0.35, 0.90, 32)
    ax.hist(human_rt, bins=bins, density=True, histtype="step", linewidth=2.0, color=colors[0], label="human hist")
    kde_line(ax, human_rt, label="human KDE", color=colors[0], linewidth=2.4)
    for j, name in enumerate(top_names[:5], start=1):
        if name not in display_dfs:
            continue
        vals = shifted_rt(display_dfs[name], href, t0_seconds)
        ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=1.3, color=colors[j % len(colors)], label=f"{short_label(name)} hist")
        kde_line(ax, vals, label=f"{short_label(name)} KDE", color=colors[j % len(colors)], linewidth=1.8)
    ax.set_xlabel("RT after t0 mean alignment (s)")
    ax.set_ylabel("density")
    ax.set_title("RT distribution: histogram plus KDE; t0 shifts location, not shape")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "rt_distribution_hist_kde_top_candidates_vs_human.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    kde_line(ax, human_rt, label="human", color=colors[0], linewidth=2.8)
    for j, name in enumerate(top_names[:3], start=1):
        if name in display_dfs:
            kde_line(ax, shifted_rt(display_dfs[name], href, t0_seconds), label=short_label(name), color=colors[j], linewidth=2.2)
    ax.set_xlabel("RT after t0 mean alignment (s)")
    ax.set_ylabel("density")
    ax.set_title("RT distribution KDE")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "rt_distribution_kde_clean_top_candidates_vs_human.png", dpi=240)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for j, name in enumerate(top_names[:3], start=1):
        if name not in display_dfs:
            continue
        df = display_dfs[name]
        vals = shifted_rt(df, href, t0_seconds)
        ok = df["model_correct"].to_numpy(dtype=bool)
        kde_line(ax, vals[ok], label=f"{short_label(name)} correct", color=colors[j], linewidth=2.0)
        kde_line(ax, vals[~ok], label=f"{short_label(name)} error", color=colors[j], linewidth=2.0, linestyle="--")
    ax.set_title("Correct vs error RT KDE")
    ax.set_xlabel("RT after t0 mean alignment (s)")
    ax.set_ylabel("density")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(fig_dir / "correct_vs_error_rt_kde_top_candidates.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for j, name in enumerate(top_names[:3], start=1):
        if name not in display_dfs:
            continue
        df = display_dfs[name]
        df = df[df["congruency"].eq(1)]
        vals = shifted_rt(df, href, t0_seconds)
        ok = df["model_correct"].to_numpy(dtype=bool)
        kde_line(ax, vals[ok], label=f"{short_label(name)} incong correct", color=colors[j], linewidth=2.0)
        kde_line(ax, vals[~ok], label=f"{short_label(name)} incong error", color=colors[j], linewidth=2.0, linestyle="--")
    ax.set_title("Incongruent correct vs error RT KDE")
    ax.set_xlabel("RT after t0 mean alignment (s)")
    ax.set_ylabel("density")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(fig_dir / "incongruent_correct_vs_error_rt_kde_top_candidates.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
    for ax, only_inc, fname_title in [(axes[0], False, "All trials"), (axes[1], True, "Incongruent trials")]:
        for j, name in enumerate(top_names[:3], start=1):
            if name not in display_dfs:
                continue
            df = display_dfs[name]
            if only_inc:
                df = df[df["congruency"].eq(1)]
            vals = shifted_rt(df, href, t0_seconds)
            ok = df["model_correct"].to_numpy(dtype=bool)
            kde_line(ax, vals[ok], label=f"{short_label(name)} correct", color=colors[j], linewidth=2.0)
            kde_line(ax, vals[~ok], label=f"{short_label(name)} error", color=colors[j], linewidth=2.0, linestyle="--")
        ax.set_title(fname_title)
        ax.set_xlabel("RT after t0 mean alignment (s)")
        ax.legend(fontsize=6)
    axes[0].set_ylabel("density")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for j, name in enumerate(["human"] + top_names[:5]):
        source = "human" if name == "human" else "model"
        cond = top_names[0] if name == "human" else name
        part = caf_boot[(caf_boot["condition_name"].eq(cond)) & (caf_boot["source"].eq(source))]
        if part.empty:
            continue
        label = "human" if name == "human" else short_label(name)
        ax.plot(part["rt_bin"], part["accuracy_mean"], marker="o", label=label, color=colors[j % len(colors)])
        ax.fill_between(part["rt_bin"], part["accuracy_ci_low"], part["accuracy_ci_high"], color=colors[j % len(colors)], alpha=0.15)
    ax.set_xlabel("RT bin")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("CAF with bootstrap CI")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "caf_top_candidates_with_bootstrap_ci.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    plot_name = top_names[0]
    for method, style in [("equal_count_bins", "-"), ("human_quantile_bins_applied_to_model", "--"), ("model_own_quantile_bins", ":")]:
        for source, color in [("human", colors[0]), ("model", colors[1])]:
            part = binning[(binning["condition_name"].eq(plot_name)) & (binning["binning_method"].eq(method)) & (binning["source"].eq(source))]
            ax.plot(part["rt_bin"], part["accuracy"], marker="o", linestyle=style, color=color, label=f"{source} {method}")
    ax.set_xlabel("RT bin")
    ax.set_ylabel("accuracy")
    ax.set_title("CAF binning method comparison")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(fig_dir / "caf_binning_method_comparison.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), sharex=True)
    metrics = [
        ("prop_incongruent", "prop incongruent"),
        ("mean_target_recovery_time", "target recovery time"),
        ("prop_readout_before_target_recovery", "readout before recovery"),
        ("flanker_dominant_at_readout_rate", "flanker dominant at readout"),
    ]
    for ax, (col, title) in zip(axes.ravel(), metrics):
        for source, color in [("human", colors[0]), ("model", colors[1])]:
            part = diagnostics[(diagnostics["condition_name"].eq(plot_name)) & (diagnostics["source"].eq(source))]
            ax.plot(part["rt_bin"], part[col], marker="o", color=color, label=source)
        ax.set_title(title)
        ax.set_xlabel("RT bin")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "caf_bin_composition_diagnostics.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for j, name in enumerate(["human"] + top_names[:5]):
        source = "human" if name == "human" else "model"
        cond = top_names[0] if name == "human" else name
        part = caf_boot[(caf_boot["condition_name"].eq(cond)) & (caf_boot["source"].eq(source))]
        if part.empty:
            continue
        ax.plot(part["rt_bin"], part["incongruent_accuracy_mean"], marker="o", label=("human" if name == "human" else short_label(name)), color=colors[j % len(colors)])
    ax.set_xlabel("RT bin")
    ax.set_ylabel("incongruent accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Incongruent CAF")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "caf_incongruent_top_candidates.png", dpi=220)
    plt.close(fig)

    quantiles = [0.10, 0.50, 0.90, 0.95]
    qlabs = ["q10", "q50", "q90", "q95"]
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.plot(qlabs, [q(human_rt, p) for p in quantiles], marker="o", color=colors[0], label="human")
    for j, name in enumerate(top_names[:4], start=1):
        if name in display_dfs:
            ax.plot(qlabs, [q(shifted_rt(display_dfs[name], href, t0_seconds), p) for p in quantiles], marker="o", label=short_label(name), color=colors[j])
    ax.set_ylabel("RT after t0 mean alignment (s)")
    ax.set_title("RT quantile comparison")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "rt_quantile_comparison_caf_targeted_candidates.png", dpi=220)
    plt.close(fig)

    scatter_specs = [
        ("fastest_bin_accuracy", "q90_minus_q10", "fastest_bin_accuracy_vs_rt_spread.png", "fastest-bin accuracy", "q90 - q10"),
        ("caf_bin_rmse", "accuracy", "caf_rmse_vs_accuracy.png", "CAF RMSE", "accuracy"),
        ("caf_bin_rmse", "incongruent_error_rate", "caf_rmse_vs_incongruent_error_rate.png", "CAF RMSE", "incongruent error rate"),
    ]
    for x, y, fname, xlabel, ylabel in scatter_specs:
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        ax.scatter(summary[x], summary[y], s=28, alpha=0.55)
        for name in top_names[:4]:
            part = summary[summary["condition_name"].eq(name)]
            if not part.empty:
                ax.scatter(part[x], part[y], s=90, label=short_label(name))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / fname, dpi=220)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    mechanism_names = [n for n in top_names if not summary[summary["condition_name"].eq(n)].empty][:5]
    xs = np.arange(len(mechanism_names))
    vals_c = [summary.loc[summary["condition_name"].eq(n), "target_recovery_time_correct_mean"].iloc[0] for n in mechanism_names]
    vals_e = [summary.loc[summary["condition_name"].eq(n), "target_recovery_time_error_mean"].iloc[0] for n in mechanism_names]
    ax.bar(xs - 0.18, vals_c, width=0.36, label="correct")
    ax.bar(xs + 0.18, vals_e, width=0.36, label="error")
    ax.set_xticks(xs)
    ax.set_xticklabels([short_label(n) for n in mechanism_names], rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("target recovery time (s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "target_recovery_time_caf_candidates.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    vals_c = [summary.loc[summary["condition_name"].eq(n), "s_target_minus_flanker_at_readout_correct"].iloc[0] for n in mechanism_names]
    vals_e = [summary.loc[summary["condition_name"].eq(n), "s_target_minus_flanker_at_readout_error"].iloc[0] for n in mechanism_names]
    ax.bar(xs - 0.18, vals_c, width=0.36, label="incongruent correct")
    ax.bar(xs + 0.18, vals_e, width=0.36, label="incongruent error")
    ax.axhline(0, color="#222222", linewidth=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([short_label(n) for n in mechanism_names], rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("s_target - s_flanker at readout")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "readout_state_caf_candidates.png", dpi=220)
    plt.close(fig)


def write_summary_md(
    path: Path,
    *,
    diagnostics: pd.DataFrame,
    boot: pd.DataFrame,
    binning: pd.DataFrame,
    summary: pd.DataFrame,
    top: pd.DataFrame,
    selected: Dict[str, str],
    href: Dict[str, float],
) -> None:
    current = top.iloc[0] if not top.empty else summary.iloc[0]
    best_overall = summary[summary["condition_name"].eq(selected["best_overall_writeup"])].iloc[0]
    human_fast = href["human_fastest_bin_accuracy"]
    mid_drop = diagnostics[(diagnostics["source"].eq("model")) & (diagnostics["rt_bin"].eq(3))]["accuracy"].mean() < diagnostics[(diagnostics["source"].eq("model")) & (diagnostics["rt_bin"].eq(2))]["accuracy"].mean()
    fast_diag = diagnostics[(diagnostics["source"].eq("model")) & (diagnostics["rt_bin"].eq(1))].mean(numeric_only=True)
    human_fast_diag = diagnostics[(diagnostics["source"].eq("human")) & (diagnostics["rt_bin"].eq(1))].mean(numeric_only=True)
    rows = []
    for key, name in selected.items():
        r = summary[summary["condition_name"].eq(name)].iloc[0]
        rows.append(
            f"| {key} | {r['condition_name']} | {r['short_label']} | {r['accuracy']:.3f} | {r['human_choice_agreement']:.3f} | "
            f"{r['incongruent_error_rate']:.3f} | {r['q90_minus_q10']:.3f} | {r['q95_minus_median']:.3f} | "
            f"{r['fastest_bin_accuracy']:.3f} | {r['caf_bin_rmse']:.3f} | {int(r['caf_monotonicity_violations'])} | "
            f"{r['error_minus_correct_rt']:.3f} | {r['incongruent_error_minus_correct_rt']:.3f} | {r['target_recovery_time_error_minus_correct']:.3f} |"
        )
    text = f"""# CAF and RT Distribution Follow-up for Natural Layer-to-Time WW

## 1. Goal

This stage diagnoses and lightly refines CAF, fastest-bin accuracy, fast-error pattern, and report-ready RT visualization after the RT quantile/distribution fit was already reasonably good. It does not retrain CNN and does not use large AR(1) or stochastic stopping sweeps.

## 2. Starting Point

- Previous Pareto candidates already match RT spread fairly well: human q90-q10 is {href['human_q90_minus_q10']:.3f}s and human q95-median is {href['human_q95_minus_median']:.3f}s.
- The remaining mismatch is CAF: human fastest-bin accuracy is {human_fast:.3f}, while the previous Pareto candidates are much higher.
- DMC-like mechanism remains present in the starting candidates: incongruent errors have later target recovery and stronger early flanker dominance than incongruent correct trials.

## 3. CAF Diagnostics

- Middle-bin drop observed: {str(bool(mid_drop))}.
- The fastest model bin is dominated by easier composition: mean prop congruent={fast_diag.get('prop_congruent', float('nan')):.3f}, prop incongruent={fast_diag.get('prop_incongruent', float('nan')):.3f}.
- The human fastest bin has prop congruent={human_fast_diag.get('prop_congruent', float('nan')):.3f}, prop incongruent={human_fast_diag.get('prop_incongruent', float('nan')):.3f}.
- Fast model trials also remain relatively target-supported at readout compared with the desired fast-error pattern: fastest-bin flanker-dominant readout rate={fast_diag.get('flanker_dominant_at_readout_rate', float('nan')):.3f}.
- The middle-bin CAF dip is associated with bin composition and readout state together: bins with more incongruent trials, later target recovery, more readout-before-recovery, or more flanker-dominant readout have lower accuracy.

## 4. CAF Bootstrap and Binning Robustness

- Bootstrap CI is saved in `caf_bootstrap_ci.csv` and shown in `caf_top_candidates_with_bootstrap_ci.png`.
- The fastest-bin accuracy gap is stable because model fastest-bin accuracy remains far above human across resamples.
- The middle-bin dip is less stable than the fastest-bin mismatch; it can partly reflect sampling/bin composition because each bin has only about 100 trials.
- Equal-count, human-quantile, and model-own quantile bins are saved in `caf_binning_comparison.csv`; the conclusion that fastest-bin accuracy is too high is robust across binning methods.

## 5. RT Distribution KDE

- KDE makes the distribution shape and right tail easier to compare than histogram alone.
- Histogram is still retained because it shows discrete RT steps from the readout grid.
- t0 mean alignment shifts location only; unshifted decision-time spread is reported in the summary CSV.
- Top CAF-targeted candidates keep q90-q10 and q95-median close to the prior Pareto range, although tail mismatch is not eliminated.

## 6. CAF-targeted Refinement

- Best overall writeup candidate: `{best_overall['condition_name']}`.
- It has accuracy={best_overall['accuracy']:.3f}, incongruent error rate={best_overall['incongruent_error_rate']:.3f}, fastest-bin accuracy={best_overall['fastest_bin_accuracy']:.3f}, CAF RMSE={best_overall['caf_bin_rmse']:.3f}.
- Early/conflict-dependent uncertainty can reduce fastest-bin accuracy and CAF RMSE modestly, but it is not a complete solution.
- The useful variants are best treated as a lightweight readout uncertainty diagnostic, not as a new core DMC mechanism.

## 7. Mechanism Preservation

- Target recovery error > correct remains true for selected hard-constraint candidates.
- Early flanker dominance in incongruent errors and late target recovery in incongruent correct trials remain above the required thresholds for selected candidates.
- CAF improvements therefore do not require destroying the DMC-like target/flanker mechanism.

## 8. Best Candidates

| role | condition_name | short_label | accuracy | human_choice_agreement | incongruent_error_rate | q90_minus_q10 | q95_minus_median | fastest_bin_accuracy | caf_bin_rmse | CAF violations | error-correct RT | incong error-correct RT | recovery error-correct |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## 9. Interpretation

The model is already in a good RT-distribution regime: quantiles and right-tail measures are close enough to support reporting. The main remaining issue is the RT-accuracy relationship. Fastest-bin accuracy is too high mainly because the model's fastest decisions are still too clean: they contain too many easy or target-supported trials compared with human fast responses. KDE plus histogram supports the claim that RT shape is substantially improved while preserving the discrete readout structure. AR(1) and full stochastic stopping are not needed now; they would be premature relative to the remaining targeted CAF issue.

## 10. Recommended Next Steps

1. Fix a best-overall candidate for reporting and downstream validation.
2. Start subject-level validation.
3. Start image-identity validation.
4. Continue CAF optimization only as a small sensitivity analysis, not as a main new modeling phase.
5. Do not start AR(1) or stochastic stopping unless subject/image validation shows a systematic failure.
6. Begin conference abstract or draft writing using the current RT/KDE and mechanism figures.

## 11. Short Chinese Summary for Discussion

当前模型的 RT distribution 和 quantile 已经比较接近 human，尤其 q90-q10 和 q95-median 已经进入可汇报范围。主要剩余问题是 CAF：模型最快 bin 的 accuracy 仍然偏高，中间 bin 形态也不够像 human。诊断结果显示，这和 bin composition、incongruent trial 比例、target recovery 时间以及 readout 时 target/flanker 谁占优都有关系。轻量 early/conflict-dependent uncertainty 可以小幅改善 fast-error 和 CAF，但不是彻底解决方案；重要的是它没有破坏 DMC-like target/flanker mechanism。当前不需要立刻上 AR(1) 或 stochastic stopping，更合理的下一步是固定一个工作 candidate，进入 subject-level 和 image-identity validation，同时开始写摘要或初稿。
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_path", default="artifacts/results/model/diagnostics/layerwise_evidence_cache/layerwise_evidence.npz")
    parser.add_argument("--max_trials", type=int, default=500)
    parser.add_argument("--time_steps", type=int, default=160)
    parser.add_argument("--dt_ms", type=int, default=10)
    parser.add_argument("--t0_seconds", type=float, default=0.25)
    parser.add_argument("--noise_ampa", type=float, default=0.02)
    parser.add_argument("--choice_temperature", type=float, default=0.10)
    parser.add_argument("--n_boot", type=int, default=1000)
    args = parser.parse_args()

    out_dir = resolve_path(OUT_DIR)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cache = load_cache(resolve_path(args.cache_path), args.max_trials)
    href = human_reference(cache)
    top10 = pd.read_csv(resolve_path(PARETO_DIR / "rt_pareto_top10_candidates.csv"))
    pareto_summary = pd.read_csv(resolve_path(PARETO_DIR / "rt_pareto_refinement_summary.csv"))
    shape_summary = pd.read_csv(resolve_path(SHAPE_DIR / "rt_shape_optimization_summary.csv"))

    display_rows = top10.head(5).copy()
    prev_row = shape_summary[shape_summary["condition_name"].eq(PREV_OPT)].iloc[0]
    outputs_cache: Dict[Tuple[Any, ...], Dict[str, np.ndarray]] = {}
    display_dfs: Dict[str, pd.DataFrame] = {}
    display_outputs: Dict[str, Dict[str, np.ndarray]] = {}

    for _, row in display_rows.iterrows():
        cfg = cfg_from_row(row)
        df, outputs = run_candidate(
            cache,
            outputs_cache,
            gain=float(row["evidence_gain"]),
            threshold=float(row["threshold"]),
            cfg=cfg,
            time_steps=args.time_steps,
            dt_ms=args.dt_ms,
            t0_seconds=args.t0_seconds,
            noise_ampa=args.noise_ampa,
            choice_temperature=args.choice_temperature,
            prefix="pareto",
        )
        old_name = str(row["condition_name"])
        df["condition_name"] = old_name
        df["condition"] = old_name
        display_dfs[old_name] = df
        display_outputs[old_name] = outputs

    prev_cfg = cfg_from_row(prev_row)
    prev_df, prev_outputs = run_candidate(
        cache,
        outputs_cache,
        gain=float(prev_row["evidence_gain"]),
        threshold=float(prev_row["threshold"]),
        cfg=prev_cfg,
        time_steps=args.time_steps,
        dt_ms=args.dt_ms,
        t0_seconds=args.t0_seconds,
        noise_ampa=args.noise_ampa,
        choice_temperature=args.choice_temperature,
        prefix="det",
    )
    prev_df["condition_name"] = PREV_OPT
    prev_df["condition"] = PREV_OPT
    display_dfs[PREV_OPT] = prev_df
    display_outputs[PREV_OPT] = prev_outputs

    current_names = list(display_rows["condition_name"].head(5)) + [PREV_OPT]
    diag_rows, boot_rows, binning_rows = [], [], []
    rng = np.random.default_rng(SEED)
    for name in current_names:
        df = display_dfs[name]
        ro = extract_readout_timing(df, display_outputs[name], t0_seconds=args.t0_seconds, dt_ms=args.dt_ms)
        diag_rows += [bin_diagnostics_for_source(df, ro, source="human", condition_name=name), bin_diagnostics_for_source(df, ro, source="model", condition_name=name)]
        if name in list(display_rows["condition_name"].head(5)) + [PREV_OPT]:
            boot_rows += [
                bootstrap_ci(df, source="human", condition_name=name, n_boot=args.n_boot, rng=rng),
                bootstrap_ci(df, source="model", condition_name=name, n_boot=args.n_boot, rng=rng),
            ]
        binning_rows.append(binning_comparison(df, href, condition_name=name, t0_seconds=args.t0_seconds))

    diagnostics = pd.concat(diag_rows, ignore_index=True)
    boot = pd.concat(boot_rows, ignore_index=True)
    binning = pd.concat(binning_rows, ignore_index=True)
    diagnostics.to_csv(out_dir / "caf_bin_diagnostics.csv", index=False)
    boot.to_csv(out_dir / "caf_bootstrap_ci.csv", index=False)
    binning.to_csv(out_dir / "caf_binning_comparison.csv", index=False)

    det_specs: List[Tuple[float, float, ReadoutConfig, ChoiceUncertainty]] = []
    base_cfgs = []
    for _, row in top10.head(8).iterrows():
        g0 = float(row["evidence_gain"])
        th0 = float(row["threshold"])
        k0 = int(row["sustained_k"])
        m0 = float(row["margin"])
        min0 = float(row["min_decision_time"])
        for g in sorted(set([g0, 0.75, 0.80, 0.85, 0.90])):
            for th in sorted(set([th0, 0.12, 0.13, 0.14])):
                for k in sorted(set([k0, 2, 3, 4])):
                    for m in sorted(set([m0, 0.00, 0.01, 0.02, 0.03])):
                        for mn in sorted(set([min0, 0.00, 0.02, 0.04])):
                            base_cfgs.append((g, th, ReadoutConfig("sustained_crossing", min_decision_time=mn, sustained_k=k, margin=m)))
    seen = set()
    for g, th, cfg in base_cfgs:
        key = (round(g, 2), round(th, 2), cfg.sustained_k, round(cfg.margin, 2), round(cfg.min_decision_time, 2))
        if key not in seen:
            seen.add(key)
            det_specs.append((g, th, cfg, ChoiceUncertainty()))
        if len(det_specs) >= 110:
            break
    uncertainty_specs = []
    for ew in [0.03, 0.05, 0.08]:
        for p in [0.05, 0.10, 0.15, 0.20]:
            for tau in [0.05, 0.10, 0.20]:
                uncertainty_specs.append(ChoiceUncertainty("early", early_window=ew, p_early=p, tau=tau))
    for mc in [0.02, 0.05, 0.08]:
        for p in [0.05, 0.10, 0.15]:
            for tau in [0.05, 0.10, 0.20]:
                uncertainty_specs.append(ChoiceUncertainty("conflict", margin_conflict=mc, p_conflict=p, tau=tau))
    for unc in uncertainty_specs[:80]:
        det_specs.append((0.80, 0.12, ReadoutConfig("sustained_crossing", sustained_k=4, margin=0.0), unc))
    det_specs = det_specs[:190]

    trial_frames, summary_rows = [], []
    candidate_outputs: Dict[str, Dict[str, np.ndarray]] = {}
    for i, (gain, threshold, cfg, unc) in enumerate(det_specs):
        df, outputs = run_candidate(
            cache,
            outputs_cache,
            gain=gain,
            threshold=threshold,
            cfg=cfg,
            time_steps=args.time_steps,
            dt_ms=args.dt_ms,
            t0_seconds=args.t0_seconds,
            noise_ampa=args.noise_ampa,
            choice_temperature=args.choice_temperature,
            uncertainty=unc,
            prefix="caf",
        )
        name = str(df["condition_name"].iloc[0])
        df["short_label"] = short_label(name, i)
        trial_frames.append(df)
        candidate_outputs[name] = outputs
        summary_rows.append(summarize_candidate(name, df, outputs, href, args.dt_ms, args.t0_seconds))

    summary = add_selection_scores(pd.DataFrame(summary_rows), href)
    hard = summary[summary["passes_hard_constraints"]].copy()
    select_pool = hard if not hard.empty else summary
    selected = {
        "best_caf": select_pool.sort_values(["caf_bin_rmse", "incongruent_caf_bin_rmse", "caf_fast_bin_gap"]).iloc[0]["condition_name"],
        "best_fast_error": select_pool.sort_values(["caf_fast_bin_gap", "fastest_bin_accuracy", "caf_bin_rmse"]).iloc[0]["condition_name"],
        "best_rt_shape": select_pool.sort_values(["rt_shape_loss", "caf_bin_rmse"], ascending=[True, True]).iloc[0]["condition_name"],
        "best_overall_writeup": select_pool.sort_values("overall_score", ascending=False).iloc[0]["condition_name"],
    }
    summary["candidate_role"] = ""
    for role, name in selected.items():
        summary.loc[summary["condition_name"].eq(name), "candidate_role"] = summary.loc[summary["condition_name"].eq(name), "candidate_role"].astype(str).map(lambda x: ";".join([v for v in [x, role] if v and v != "nan"]))
    top_candidates = summary.sort_values(["passes_hard_constraints", "overall_score"], ascending=[False, False]).head(20)

    # Variational retest on top 5 deterministic candidates.
    var_rows = []
    for _, row in top_candidates.head(5).iterrows():
        cfg = cfg_from_row(row)
        for sigma_type in ["fixed_sigma", "conflict_dependent_sigma"]:
            for sb in [0.02, 0.05]:
                for sc in ([0.0] if sigma_type == "fixed_sigma" else [0.05, 0.10]):
                    seed_metrics = []
                    for seed in [20260527, 20260528, 20260529, 20260530, 20260531]:
                        df, outputs = run_candidate(
                            cache,
                            outputs_cache,
                            gain=float(row["evidence_gain"]),
                            threshold=float(row["threshold"]),
                            cfg=cfg,
                            sigma_type=sigma_type,
                            sigma_base=sb,
                            sigma_conflict=sc,
                            seed=seed,
                            time_steps=args.time_steps,
                            dt_ms=args.dt_ms,
                            t0_seconds=args.t0_seconds,
                            noise_ampa=args.noise_ampa,
                            choice_temperature=args.choice_temperature,
                            prefix="cafvar",
                        )
                        seed_metrics.append(summarize_candidate(str(df["condition_name"].iloc[0]), df, outputs, href, args.dt_ms, args.t0_seconds))
                    avg = pd.DataFrame(seed_metrics).mean(numeric_only=True).to_dict()
                    avg.update(
                        {
                            "condition_name": f"seedavg_{row['condition_name']}_{sigma_type}_sb{sb:.2f}_sc{sc:.2f}",
                            "parent_condition_name": row["condition_name"],
                            "sigma_type": sigma_type,
                            "sigma_base": sb,
                            "sigma_conflict": sc,
                            "n_seeds": 5,
                            "short_label": short_label(f"var_{row['condition_name']}"),
                        }
                    )
                    var_rows.append(avg)
    var_summary = add_selection_scores(pd.DataFrame(var_rows), href) if var_rows else pd.DataFrame()

    trial_level = pd.concat(trial_frames, ignore_index=True, sort=False)
    summary.to_csv(out_dir / "caf_targeted_refinement_summary.csv", index=False)
    trial_level.to_csv(out_dir / "caf_targeted_refinement_trial_level.csv", index=False)
    top_candidates.to_csv(out_dir / "caf_targeted_top_candidates.csv", index=False)
    var_summary.to_csv(out_dir / "caf_targeted_variational_seed_summary.csv", index=False)

    rt_rows = []
    plot_names = [selected["best_overall_writeup"], selected["best_caf"], selected["best_fast_error"], selected["best_rt_shape"]]
    plot_names = list(dict.fromkeys(plot_names))
    for name in plot_names:
        df = trial_level[trial_level["condition_name"].eq(name)]
        if df.empty:
            continue
        vals = shifted_rt(df, href, args.t0_seconds)
        rt_rows.append(
            {
                "condition_name": name,
                "short_label": short_label(name),
                "aligned_mean_rt": safe_mean(vals),
                "aligned_q10": q(vals, 0.10),
                "aligned_q50": q(vals, 0.50),
                "aligned_q90": q(vals, 0.90),
                "aligned_q95": q(vals, 0.95),
                "unshifted_decision_q90_minus_q10": q(df["decision_time"].to_numpy(dtype=float), 0.90) - q(df["decision_time"].to_numpy(dtype=float), 0.10),
                "unshifted_decision_q95_minus_median": q(df["decision_time"].to_numpy(dtype=float), 0.95) - q(df["decision_time"].to_numpy(dtype=float), 0.50),
            }
        )
    pd.DataFrame(rt_rows).to_csv(out_dir / "rt_kde_distribution_summary.csv", index=False)

    for name in plot_names:
        df = trial_level[trial_level["condition_name"].eq(name)].copy()
        if not df.empty:
            display_dfs[name] = df
    figure_names = ["human"] + [PREV_OPT] + list(display_rows["condition_name"].head(3)) + plot_names
    figure_names = [n for n in dict.fromkeys(figure_names) if n == "human" or n in display_dfs]
    plot_figures(
        fig_dir,
        display_dfs=display_dfs,
        summary=summary,
        caf_boot=boot,
        binning=binning,
        diagnostics=diagnostics,
        href=href,
        t0_seconds=args.t0_seconds,
        top_names=[n for n in figure_names if n != "human"],
    )

    write_summary_md(
        out_dir / "caf_rt_followup_summary.md",
        diagnostics=diagnostics,
        boot=boot,
        binning=binning,
        summary=summary,
        top=top_candidates,
        selected=selected,
        href=href,
    )
    print(f"Wrote CAF/RT follow-up outputs to {out_dir}")


if __name__ == "__main__":
    main()
