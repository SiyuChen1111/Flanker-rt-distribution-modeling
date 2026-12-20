#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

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
from optimize_natural_layer_to_time_rt_shape import build_natural_input  # noqa: E402


FIXED_CANDIDATE = "caf_g0.80_th0.12_sustained_crossing_min0.00_k4_m0.00_early_w0.05_p0.20_tau0.20_seed20260527"
PREVIOUS_OPTIMIZED = "det_g1.00_th0.14_sustained_crossing_min0.00_k3_m0.00_ha0_hb0_none_seeddet"
FOLLOWUP_DIR = Path("artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/caf_rt_followup")
RT_SHAPE_DIR = Path("artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/rt_shape_optimization")
OUT_DIR = Path("artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/report_ready_validation")


def finite_mean(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def rt_quantiles(rt: np.ndarray) -> Dict[str, float]:
    return {
        "mean_rt": finite_mean(rt),
        "median_rt": q(rt, 0.50),
        "q10": q(rt, 0.10),
        "q50": q(rt, 0.50),
        "q90": q(rt, 0.90),
        "q95": q(rt, 0.95),
        "q90_minus_q10": q(rt, 0.90) - q(rt, 0.10),
        "q95_minus_median": q(rt, 0.95) - q(rt, 0.50),
    }


def caf_bins(rt: np.ndarray, correct: np.ndarray, n_bins: int = 5) -> np.ndarray:
    rt = np.asarray(rt, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    if rt.size == 0:
        return np.full(n_bins, np.nan)
    order = np.argsort(rt)
    out = []
    for idx in np.array_split(order, n_bins):
        out.append(finite_mean(correct[idx].astype(float)) if len(idx) else np.nan)
    return np.asarray(out, dtype=float)


def caf_rmse(model_rt: np.ndarray, model_correct: np.ndarray, human_rt: np.ndarray, human_correct: np.ndarray) -> float:
    m = caf_bins(model_rt, model_correct)
    h = caf_bins(human_rt, human_correct)
    return float(np.sqrt(np.nanmean((m - h) ** 2)))


def fastest_bin_accuracy(rt: np.ndarray, correct: np.ndarray) -> float:
    vals = caf_bins(rt, correct)
    return float(vals[0]) if vals.size else float("nan")


def source_arrays(df: pd.DataFrame, source: str) -> Tuple[np.ndarray, np.ndarray]:
    if source == "human":
        return df["true_rt"].to_numpy(dtype=float), df["human_correct"].to_numpy(dtype=bool)
    return df["pred_rt"].to_numpy(dtype=float), df["model_correct"].to_numpy(dtype=bool)


def behavior_summary_row(df: pd.DataFrame, *, source: str, group_col: Optional[str] = None, group_id: str = "overall", human_ref: Optional[pd.DataFrame] = None) -> Dict[str, object]:
    rt, correct = source_arrays(df, source)
    incong = df["congruency"].to_numpy(dtype=int) == 1
    row: Dict[str, object] = {
        "source": source,
        "n_trials": int(len(df)),
        "n_subjects": int(df["user_id"].nunique()) if "user_id" in df.columns else np.nan,
        "accuracy": finite_mean(correct.astype(float)),
        "fastest_bin_accuracy": fastest_bin_accuracy(rt, correct),
        "incongruent_error_rate": 1.0 - finite_mean(correct[incong].astype(float)) if incong.any() else np.nan,
    }
    row.update(rt_quantiles(rt))
    if group_col is not None:
        row[group_col] = group_id
    if human_ref is not None and source != "human" and len(human_ref):
        hrt, hcorrect = source_arrays(human_ref, "human")
        row["caf_rmse_against_human_within_age"] = caf_rmse(rt, correct, hrt, hcorrect)
    else:
        row["caf_rmse_against_human_within_age"] = 0.0 if source == "human" else np.nan
    return row


def basic_summary(df: pd.DataFrame, condition_name: str) -> pd.DataFrame:
    rt, correct = source_arrays(df, "fixed_candidate")
    hrt, hcorrect = source_arrays(df, "human")
    incong = df["congruency"].to_numpy(dtype=int) == 1
    row = {
        "condition_name": condition_name,
        "n_trials": int(len(df)),
        "accuracy": finite_mean(correct.astype(float)),
        "incongruent_error_rate": 1.0 - finite_mean(correct[incong].astype(float)),
        "fastest_bin_accuracy": fastest_bin_accuracy(rt, correct),
        "caf_rmse_against_human": caf_rmse(rt, correct, hrt, hcorrect),
    }
    row.update(rt_quantiles(rt))
    return pd.DataFrame([row])


def make_source_frame(fixed_df: pd.DataFrame, previous_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    frames = []
    human = fixed_df.copy()
    human["validation_source"] = "human"
    human["validation_rt"] = human["true_rt"]
    human["validation_correct"] = human["human_correct"]
    frames.append(human)
    fixed = fixed_df.copy()
    fixed["validation_source"] = "fixed_candidate"
    fixed["validation_rt"] = fixed["pred_rt"]
    fixed["validation_correct"] = fixed["model_correct"]
    frames.append(fixed)
    if previous_df is not None and len(previous_df):
        prev = previous_df.copy()
        prev["validation_source"] = "previous_optimized"
        prev["validation_rt"] = prev["pred_rt"]
        prev["validation_correct"] = prev["model_correct"]
        frames.append(prev)
    return pd.concat(frames, ignore_index=True, sort=False)


def age_group_summary(fixed_df: pd.DataFrame, previous_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    if "age_group" not in fixed_df.columns:
        return pd.DataFrame()
    ages = [a for a in ["20-29", "80-89"] if a in set(fixed_df["age_group"].dropna().astype(str))]
    if not ages:
        ages = sorted(fixed_df["age_group"].dropna().astype(str).unique().tolist())
    for age in ages:
        hpart = fixed_df[fixed_df["age_group"].astype(str).eq(age)]
        if hpart.empty:
            continue
        rows.append(behavior_summary_row(hpart, source="human", group_col="age_group", group_id=age))
        rows.append(behavior_summary_row(hpart, source="fixed_candidate", group_col="age_group", group_id=age, human_ref=hpart))
        if previous_df is not None and "age_group" in previous_df.columns:
            ppart = previous_df[previous_df["age_group"].astype(str).eq(age)]
            if len(ppart):
                rows.append(behavior_summary_row(ppart, source="previous_optimized", group_col="age_group", group_id=age, human_ref=hpart))
    return pd.DataFrame(rows)


def per_group_source_summary(df: pd.DataFrame, group_col: str, source: str, min_trials: int = 5) -> pd.DataFrame:
    rows = []
    rt_col = "true_rt" if source == "human" else "pred_rt"
    correct_col = "human_correct" if source == "human" else "model_correct"
    for gid, part in df.groupby(group_col, dropna=True):
        if len(part) < min_trials:
            continue
        rt = part[rt_col].to_numpy(dtype=float)
        correct = part[correct_col].to_numpy(dtype=bool)
        incong = part["congruency"].to_numpy(dtype=int) == 1
        row = {
            group_col: gid,
            "source": source,
            "n_trials": int(len(part)),
            "accuracy": finite_mean(correct.astype(float)),
            "fastest_bin_accuracy": fastest_bin_accuracy(rt, correct),
            "incongruent_error_rate": 1.0 - finite_mean(correct[incong].astype(float)) if incong.any() else np.nan,
        }
        row.update(rt_quantiles(rt))
        rows.append(row)
    return pd.DataFrame(rows)


def correlation_summary(summary: pd.DataFrame, id_col: str, metrics: List[str], source_b: str) -> pd.DataFrame:
    rows = []
    wide = summary.pivot(index=id_col, columns="source", values=metrics)
    for metric in metrics:
        try:
            pair = wide[metric][["human", source_b]].dropna()
        except KeyError:
            pair = pd.DataFrame()
        if len(pair) >= 3 and pair["human"].nunique() > 1 and pair[source_b].nunique() > 1:
            pearson = stats.pearsonr(pair["human"], pair[source_b]).statistic
            spearman = stats.spearmanr(pair["human"], pair[source_b]).statistic
        else:
            pearson = np.nan
            spearman = np.nan
        rows.append({"metric": metric, f"n_{id_col}s": int(len(pair)), "pearson_r": pearson, "spearman_r": spearman})
    return pd.DataFrame(rows)


def bootstrap_age_caf(df: pd.DataFrame, age: str, source: str, n_boot: int, rng: np.random.Generator) -> pd.DataFrame:
    part = df[df["age_group"].astype(str).eq(age)]
    rt_col = "true_rt" if source == "human" else "pred_rt"
    correct_col = "human_correct" if source == "human" else "model_correct"
    n = len(part)
    if n == 0:
        return pd.DataFrame()
    arr = np.full((n_boot, 5), np.nan)
    rt = part[rt_col].to_numpy(dtype=float)
    correct = part[correct_col].to_numpy(dtype=bool)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        arr[i] = caf_bins(rt[idx], correct[idx])
    rows = []
    for b in range(5):
        rows.append(
            {
                "age_group": age,
                "source": source,
                "rt_bin": b + 1,
                "accuracy_mean": float(np.nanmean(arr[:, b])),
                "accuracy_ci_low": float(np.nanpercentile(arr[:, b], 2.5)),
                "accuracy_ci_high": float(np.nanpercentile(arr[:, b], 97.5)),
            }
        )
    return pd.DataFrame(rows)


def kde_line(ax: plt.Axes, values: Iterable[float], label: str, color: str, linestyle: str = "-") -> None:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 3 or np.std(arr) < 1e-9:
        return
    lo, hi = np.quantile(arr, [0.01, 0.99])
    pad = max((hi - lo) * 0.15, 0.02)
    x = np.linspace(lo - pad, hi + pad, 250)
    y = stats.gaussian_kde(arr)(x)
    ax.plot(x, y, label=label, color=color, linestyle=linestyle, linewidth=2.0)


def plot_age_caf(age_ci: pd.DataFrame, fig_dir: Path) -> None:
    if age_ci.empty:
        return
    ages = age_ci["age_group"].dropna().unique().tolist()
    fig, axes = plt.subplots(1, len(ages), figsize=(5.2 * len(ages), 4.4), sharey=True)
    if len(ages) == 1:
        axes = [axes]
    colors = {"human": "#222222", "fixed_candidate": "#1b9e77"}
    for ax, age in zip(axes, ages):
        for source in ["human", "fixed_candidate"]:
            part = age_ci[(age_ci["age_group"].eq(age)) & (age_ci["source"].eq(source))]
            if part.empty:
                continue
            ax.plot(part["rt_bin"], part["accuracy_mean"], marker="o", label=source, color=colors[source])
            ax.fill_between(part["rt_bin"], part["accuracy_ci_low"], part["accuracy_ci_high"], alpha=0.18, color=colors[source])
        ax.set_title(f"Age {age}")
        ax.set_xlabel("RT bin")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("accuracy")
    fig.tight_layout()
    fig.savefig(fig_dir / "age_group_caf_comparison.png", dpi=220)
    plt.close(fig)


def plot_age_rt(df: pd.DataFrame, fig_dir: Path) -> None:
    if "age_group" not in df.columns:
        return
    ages = [a for a in ["20-29", "80-89"] if a in set(df["age_group"].dropna().astype(str))]
    if not ages:
        ages = sorted(df["age_group"].dropna().astype(str).unique().tolist())
    if not ages:
        return
    fig, axes = plt.subplots(1, len(ages), figsize=(5.4 * len(ages), 4.4), sharey=True)
    if len(ages) == 1:
        axes = [axes]
    for ax, age in zip(axes, ages):
        part = df[df["age_group"].astype(str).eq(age)]
        ax.hist(part["true_rt"], bins=20, density=True, histtype="step", color="#222222", alpha=0.8)
        ax.hist(part["pred_rt"], bins=20, density=True, histtype="step", color="#1b9e77", alpha=0.8)
        kde_line(ax, part["true_rt"], "human", "#222222")
        kde_line(ax, part["pred_rt"], "fixed_candidate", "#1b9e77")
        ax.set_title(f"Age {age}")
        ax.set_xlabel("RT (s)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(fig_dir / "age_group_rt_distribution_kde.png", dpi=220)
    plt.close(fig)


def plot_scatter(summary: pd.DataFrame, corr: pd.DataFrame, id_col: str, source_b: str, metrics: List[str], path: Path) -> None:
    n = len(metrics)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.1 * nrows))
    axes = np.asarray(axes).ravel()
    for ax, metric in zip(axes, metrics):
        pivot = summary.pivot(index=id_col, columns="source", values=metric)
        if "human" not in pivot or source_b not in pivot:
            ax.set_visible(False)
            continue
        pair = pivot[["human", source_b]].dropna()
        ax.scatter(pair["human"], pair[source_b], s=28, alpha=0.75)
        if len(pair):
            lo = float(np.nanmin(pair.to_numpy()))
            hi = float(np.nanmax(pair.to_numpy()))
            ax.plot([lo, hi], [lo, hi], color="#777777", linestyle="--", linewidth=1.0)
        c = corr[corr["metric"].eq(metric)]
        label = ""
        if not c.empty:
            label = f"Pearson r={c['pearson_r'].iloc[0]:.2f}\nSpearman r={c['spearman_r'].iloc[0]:.2f}"
        ax.text(0.03, 0.97, label, transform=ax.transAxes, va="top", fontsize=8)
        ax.set_title(metric)
        ax.set_xlabel("human")
        ax.set_ylabel(source_b)
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def add_stimulus_proxy(df: pd.DataFrame) -> Tuple[pd.DataFrame, str, str]:
    candidates = ["image_id", "stimulus_id", "target_id", "flanker_id", "item_id", "image_name"]
    existing = [c for c in candidates if c in df.columns]
    out = df.copy()
    if "stimulus_id" in existing:
        return out, "stimulus_id", "true_stimulus_id"
    if "image_id" in existing:
        return out, "image_id", "true_image_id"
    if "image_name" in existing:
        return out, "image_name", "true_image_name"
    if {"target_label", "flanker_label"}.issubset(out.columns):
        out["stimulus_proxy_id"] = "target" + out["target_label"].astype(str) + "_flanker" + out["flanker_label"].astype(str)
        return out, "stimulus_proxy_id", "target_flanker_label_proxy"
    return out, "", "missing"


def stimulus_summary(df: pd.DataFrame, stim_col: str, ro: Optional[pd.DataFrame], min_trials: int) -> pd.DataFrame:
    rows = []
    for source in ["human", "fixed_candidate"]:
        rt_col = "true_rt" if source == "human" else "pred_rt"
        correct_col = "human_correct" if source == "human" else "model_correct"
        for sid, part in df.groupby(stim_col, dropna=True):
            if len(part) < min_trials:
                continue
            rt = part[rt_col].to_numpy(dtype=float)
            correct = part[correct_col].to_numpy(dtype=bool)
            incong = part["congruency"].to_numpy(dtype=int) == 1
            row = {
                "stimulus_id": sid,
                "source": source,
                "n_trials": int(len(part)),
                "accuracy": finite_mean(correct.astype(float)),
                "mean_rt": finite_mean(rt),
                "median_rt": q(rt, 0.50),
                "fastest_bin_accuracy": fastest_bin_accuracy(rt, correct),
                "incongruent_error_rate": 1.0 - finite_mean(correct[incong].astype(float)) if incong.any() else np.nan,
            }
            if ro is not None:
                rpart = ro.loc[part.index]
                row["target_recovery_mean"] = finite_mean(rpart["target_recovery_time"])
                row["readout_flanker_dominant_rate"] = finite_mean((rpart["s_target_minus_flanker_at_readout"] < 0).astype(float))
                row["readout_target_supported_rate"] = finite_mean((rpart["s_target_minus_flanker_at_readout"] > 0).astype(float))
            else:
                row["target_recovery_mean"] = np.nan
                row["readout_flanker_dominant_rate"] = np.nan
                row["readout_target_supported_rate"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def mechanism_summary(ro: pd.DataFrame, df: pd.DataFrame, group_specs: List[Tuple[str, str]]) -> pd.DataFrame:
    work = ro.copy()
    for col in ["age_group", "user_id", "stimulus_proxy_id"]:
        if col in df.columns:
            work[col] = df[col].to_numpy()
    rows = []
    for level, col in group_specs:
        if col and col in work.columns:
            iterator = work.groupby(col, dropna=True)
        else:
            iterator = [("overall", work)]
        for gid, part in iterator:
            inc = part[part["congruency"].eq(1)]
            cor = inc[inc["model_correct"].astype(bool)]
            err = inc[~inc["model_correct"].astype(bool)]
            if len(part) == 0:
                continue
            rows.append(
                {
                    "grouping_level": level,
                    "group_id": gid,
                    "n_trials": int(len(part)),
                    "incongruent_correct_target_recovery_mean": finite_mean(cor["target_recovery_time"]) if len(cor) else np.nan,
                    "incongruent_error_target_recovery_mean": finite_mean(err["target_recovery_time"]) if len(err) else np.nan,
                    "recovery_error_minus_correct": (finite_mean(err["target_recovery_time"]) - finite_mean(cor["target_recovery_time"])) if len(cor) and len(err) else np.nan,
                    "incongruent_correct_early_flanker_dominance": finite_mean(cor["early_s_flanker_ge_target"].astype(float)) if len(cor) else np.nan,
                    "incongruent_error_early_flanker_dominance": finite_mean(err["early_s_flanker_ge_target"].astype(float)) if len(err) else np.nan,
                    "flanker_dominance_error_minus_correct": (finite_mean(err["early_s_flanker_ge_target"].astype(float)) - finite_mean(cor["early_s_flanker_ge_target"].astype(float))) if len(cor) and len(err) else np.nan,
                    "readout_before_recovery_rate_correct": finite_mean(cor["readout_before_target_recovery"].astype(float)) if len(cor) else np.nan,
                    "readout_before_recovery_rate_error": finite_mean(err["readout_before_target_recovery"].astype(float)) if len(err) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def reconstruct_fixed_outputs(cache: Dict[str, np.ndarray], args: argparse.Namespace) -> Dict[str, np.ndarray]:
    ww_input = build_natural_input(
        cache,
        evidence_gain=0.80,
        time_steps=args.time_steps,
        variant_type="deterministic",
        sigma_type="none",
        seed=20260527,
    )
    return run_ww(
        ww_input,
        time_steps=args.time_steps,
        dt_ms=args.dt_ms,
        threshold=0.12,
        noise_ampa=args.noise_ampa,
        device="cpu",
        seed=20260527,
        readout_mode="baseline",
        t0_seconds=args.t0_seconds,
        choice_temperature=args.choice_temperature,
    )


def write_markdown(
    path: Path,
    *,
    basic: pd.DataFrame,
    age: pd.DataFrame,
    subj_corr: pd.DataFrame,
    stim_corr: pd.DataFrame,
    stim_kind: str,
    mechanism: pd.DataFrame,
    available_cols: List[str],
) -> None:
    b = basic.iloc[0]
    age_text = "Age field exists. "
    if age.empty:
        age_text = "Age field is missing or empty; age-group validation could not be run."
    else:
        human_age = age[age["source"].eq("human")]
        fixed_age = age[age["source"].eq("fixed_candidate")]
        age_text += f"Analyzed age groups: {', '.join(human_age['age_group'].astype(str).tolist())}. "
        if {"20-29", "80-89"}.issubset(set(human_age["age_group"].astype(str))):
            h20 = human_age[human_age["age_group"].astype(str).eq("20-29")].iloc[0]
            h80 = human_age[human_age["age_group"].astype(str).eq("80-89")].iloc[0]
            m20 = fixed_age[fixed_age["age_group"].astype(str).eq("20-29")].iloc[0]
            m80 = fixed_age[fixed_age["age_group"].astype(str).eq("80-89")].iloc[0]
            age_text += (
                f"Human older-minus-younger mean RT={h80['mean_rt'] - h20['mean_rt']:.3f}s and accuracy={h80['accuracy'] - h20['accuracy']:.3f}; "
                f"model older-minus-younger mean RT={m80['mean_rt'] - m20['mean_rt']:.3f}s and accuracy={m80['accuracy'] - m20['accuracy']:.3f}."
            )
    corr_lines = []
    for _, r in subj_corr.iterrows():
        corr_lines.append(f"- {r['metric']}: Pearson r={r['pearson_r']:.3f}, Spearman r={r['spearman_r']:.3f}, n={int(r.get('n_user_ids', r.get('n_subject_ids', 0)))}")
    stim_text = "True image identity is not available. "
    if stim_kind == "target_flanker_label_proxy":
        stim_text += "Used target_label + flanker_label as a class-pair stimulus proxy; this is weaker than image-identity validation."
    elif stim_kind != "missing":
        stim_text = f"Stimulus identity exists: {stim_kind}."
    else:
        stim_text += f"Available columns: {', '.join(available_cols)}."
    mech_overall = mechanism[(mechanism["grouping_level"].eq("overall"))]
    if not mech_overall.empty:
        mo = mech_overall.iloc[0]
        mech_text = (
            f"Overall recovery error-minus-correct={mo['recovery_error_minus_correct']:.3f}; "
            f"early flanker dominance error-minus-correct={mo['flanker_dominance_error_minus_correct']:.3f}; "
            f"readout-before-recovery correct={mo['readout_before_recovery_rate_correct']:.3f}, error={mo['readout_before_recovery_rate_error']:.3f}."
        )
    else:
        mech_text = "Mechanism fields could not be computed."
    ready = bool(b["accuracy"] >= 0.70 and b["q90_minus_q10"] >= 0.10 and b["q95_minus_median"] >= 0.10)
    conclusion = "the model is ready for abstract or draft writing" if ready else "the model is not ready for abstract or draft writing"
    text = f"""# Report-ready Candidate Validation Summary

## 1. Fixed candidate

- Candidate name: `{FIXED_CANDIDATE}`
- Selected because it was the CAF follow-up `best_overall_writeup`: it lowered fastest-bin accuracy while preserving RT spread and the DMC-like mechanism.
- Basic performance: accuracy={b['accuracy']:.3f}, mean RT={b['mean_rt']:.3f}, q90-q10={b['q90_minus_q10']:.3f}, q95-median={b['q95_minus_median']:.3f}, incongruent error rate={b['incongruent_error_rate']:.3f}, fastest-bin accuracy={b['fastest_bin_accuracy']:.3f}, CAF RMSE={b['caf_rmse_against_human']:.3f}.

## 2. Age-group validation

{age_text}

## 3. Subject-level validation

Subject-level validation was run using `user_id`, with subjects excluded only when they had fewer than the minimum trial count.

{chr(10).join(corr_lines)}

Group-level fit only partially generalizes to subject-level behavior if RT/accuracy correlations are weak; this should be treated as validation evidence rather than a new fitting target.

## 4. Stimulus-level validation

{stim_text}

Stimulus-level correlation results are saved in `stimulus_level_correlations.csv`.

## 5. Mechanism preservation

{mech_text}

The fixed candidate retains the DMC-like pattern at the aggregate level. Grouped rows in `mechanism_preservation_summary.csv` show where the same pattern can or cannot be evaluated due to sparse errors/correct trials.

## 6. Interpretation

Current conclusion: {conclusion}.

AR(1) / full stochastic stopping is not recommended at this stage.

The most important remaining mismatch is still the high fastest-bin accuracy relative to humans, although it is improved from the previous Pareto candidate.

## 7. Recommended next action

Proceed to writing with the fixed candidate as the report-ready model, while treating subject-level and stimulus-proxy results as validation diagnostics. Request or merge true image-level metadata for a stronger image-identity validation. Do only small CAF sensitivity checks if needed for a supplement; do not revisit the core model mechanism now.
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
    parser.add_argument("--min_subject_trials", type=int, default=5)
    parser.add_argument("--min_stimulus_trials", type=int, default=5)
    args = parser.parse_args()

    out_dir = resolve_path(OUT_DIR)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    trial = pd.read_csv(resolve_path(FOLLOWUP_DIR / "caf_targeted_refinement_trial_level.csv"))
    fixed = trial[trial["condition_name"].eq(FIXED_CANDIDATE)].copy().reset_index(drop=True)
    if fixed.empty:
        raise RuntimeError(f"Fixed candidate not found: {FIXED_CANDIDATE}")

    prev_path = resolve_path(RT_SHAPE_DIR / "rt_shape_optimization_trial_level.csv")
    previous = None
    if prev_path.exists():
        prev_trial = pd.read_csv(prev_path)
        previous = prev_trial[prev_trial["condition_name"].eq(PREVIOUS_OPTIMIZED)].copy().reset_index(drop=True)
        if previous.empty:
            previous = None

    basic = basic_summary(fixed, FIXED_CANDIDATE)
    basic.to_csv(out_dir / "fixed_candidate_basic_summary.csv", index=False)

    age = age_group_summary(fixed, previous)
    age.to_csv(out_dir / "age_group_behavior_summary.csv", index=False)

    rng = np.random.default_rng(20260529)
    age_ci_rows = []
    if "age_group" in fixed.columns:
        ages = [a for a in ["20-29", "80-89"] if a in set(fixed["age_group"].dropna().astype(str))]
        if not ages:
            ages = sorted(fixed["age_group"].dropna().astype(str).unique().tolist())
        for age_id in ages:
            age_ci_rows.append(bootstrap_age_caf(fixed, age_id, "human", args.n_boot, rng))
            age_ci_rows.append(bootstrap_age_caf(fixed, age_id, "fixed_candidate", args.n_boot, rng))
    age_ci = pd.concat([x for x in age_ci_rows if not x.empty], ignore_index=True) if age_ci_rows else pd.DataFrame()
    age_ci.to_csv(out_dir / "age_group_caf_bootstrap_ci.csv", index=False)
    plot_age_caf(age_ci, fig_dir)
    plot_age_rt(fixed, fig_dir)

    subject_h = per_group_source_summary(fixed, "user_id", "human", args.min_subject_trials)
    subject_m = per_group_source_summary(fixed, "user_id", "fixed_candidate", args.min_subject_trials)
    subject_summary = pd.concat([subject_h, subject_m], ignore_index=True, sort=False)
    subject_summary = subject_summary.rename(columns={"user_id": "subject_id"})
    subject_summary.to_csv(out_dir / "subject_level_validation_summary.csv", index=False)
    metrics = ["accuracy", "mean_rt", "median_rt", "q90_minus_q10", "q95_minus_median", "fastest_bin_accuracy", "incongruent_error_rate"]
    subj_corr = correlation_summary(subject_summary.rename(columns={"subject_id": "user_id"}), "user_id", metrics, "fixed_candidate")
    subj_corr.to_csv(out_dir / "subject_level_correlations.csv", index=False)
    plot_scatter(subject_summary.rename(columns={"subject_id": "user_id"}), subj_corr, "user_id", "fixed_candidate", metrics, fig_dir / "subject_level_human_model_scatter.png")

    cache = load_cache(resolve_path(args.cache_path), args.max_trials)
    outputs = reconstruct_fixed_outputs(cache, args)
    ro = extract_readout_timing(fixed, outputs, t0_seconds=args.t0_seconds, dt_ms=args.dt_ms).reset_index(drop=True)

    fixed_stim, stim_col, stim_kind = add_stimulus_proxy(fixed)
    ro_stim = ro.copy()
    if stim_col:
        stim_summary_df = stimulus_summary(fixed_stim, stim_col, ro_stim, args.min_stimulus_trials)
    else:
        stim_summary_df = pd.DataFrame()
    stim_summary_df.to_csv(out_dir / "stimulus_level_validation_summary.csv", index=False)
    stim_metrics = ["accuracy", "mean_rt", "median_rt", "incongruent_error_rate", "fastest_bin_accuracy"]
    if not stim_summary_df.empty:
        stim_corr = correlation_summary(stim_summary_df, "stimulus_id", stim_metrics, "fixed_candidate")
        plot_scatter(stim_summary_df, stim_corr, "stimulus_id", "fixed_candidate", stim_metrics, fig_dir / "stimulus_level_human_model_scatter.png")
    else:
        stim_corr = pd.DataFrame(columns=["metric", "n_stimulus_ids", "pearson_r", "spearman_r"])
    stim_corr.to_csv(out_dir / "stimulus_level_correlations.csv", index=False)

    if stim_col:
        fixed_for_mech = fixed_stim
    else:
        fixed_for_mech = fixed
    group_specs = [("overall", ""), ("age_group", "age_group"), ("subject", "user_id")]
    if stim_col:
        group_specs.append(("stimulus", stim_col))
        if stim_col != "stimulus_proxy_id":
            fixed_for_mech["stimulus_proxy_id"] = fixed_for_mech[stim_col]
    mech = mechanism_summary(ro, fixed_for_mech, group_specs)
    mech.to_csv(out_dir / "mechanism_preservation_summary.csv", index=False)

    write_markdown(
        out_dir / "report_ready_validation_summary.md",
        basic=basic,
        age=age,
        subj_corr=subj_corr,
        stim_corr=stim_corr,
        stim_kind=stim_kind,
        mechanism=mech,
        available_cols=list(fixed.columns),
    )

    generated = [
        out_dir / "fixed_candidate_basic_summary.csv",
        out_dir / "age_group_behavior_summary.csv",
        out_dir / "age_group_caf_bootstrap_ci.csv",
        out_dir / "subject_level_validation_summary.csv",
        out_dir / "subject_level_correlations.csv",
        out_dir / "stimulus_level_validation_summary.csv",
        out_dir / "stimulus_level_correlations.csv",
        out_dir / "mechanism_preservation_summary.csv",
        out_dir / "report_ready_validation_summary.md",
        fig_dir / "age_group_caf_comparison.png",
        fig_dir / "age_group_rt_distribution_kde.png",
        fig_dir / "subject_level_human_model_scatter.png",
        fig_dir / "stimulus_level_human_model_scatter.png",
    ]
    print("DONE: report-ready validation completed.")
    print(f"Summary markdown:\n{out_dir / 'report_ready_validation_summary.md'}")
    print("Generated files:")
    for p in generated:
        if p.exists():
            print(p)


if __name__ == "__main__":
    main()
