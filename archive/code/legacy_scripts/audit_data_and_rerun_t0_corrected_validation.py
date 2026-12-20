#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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

from analyze_natural_layer_to_time_readout_rt_patterns import q, resolve_path, safe_mean  # noqa: E402


FIXED_CANDIDATE = "caf_g0.80_th0.12_sustained_crossing_min0.00_k4_m0.00_early_w0.05_p0.20_tau0.20_seed20260527"
PREVIOUS_OPTIMIZED = "det_g1.00_th0.14_sustained_crossing_min0.00_k3_m0.00_ha0_hb0_none_seeddet"
FOLLOWUP_DIR = Path("artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/caf_rt_followup")
PARETO_DIR = Path("artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/rt_pareto_refinement")
RT_SHAPE_DIR = Path("artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/rt_shape_optimization")
LAYER_CACHE = Path("artifacts/results/model/diagnostics/layerwise_evidence_cache/layerwise_evidence.npz")
OUT_DIR = Path("artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/data_audit_t0_corrected_validation")
AGE_ORDER = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
DIRECTION_TO_LABEL = {"D": 0, "L": 1, "U": 2, "R": 3}


def finite_mean(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def quantile_summary(rt: np.ndarray) -> Dict[str, float]:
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


def caf_values(rt: np.ndarray, correct: np.ndarray, n_bins: int = 5) -> np.ndarray:
    rt = np.asarray(rt, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    if len(rt) == 0:
        return np.full(n_bins, np.nan)
    order = np.argsort(rt)
    vals = []
    for idx in np.array_split(order, n_bins):
        vals.append(finite_mean(correct[idx].astype(float)) if len(idx) else np.nan)
    return np.asarray(vals, dtype=float)


def fastest_acc(rt: np.ndarray, correct: np.ndarray) -> float:
    vals = caf_values(rt, correct)
    return float(vals[0]) if len(vals) else float("nan")


def caf_rmse(rt_a: np.ndarray, correct_a: np.ndarray, rt_b: np.ndarray, correct_b: np.ndarray) -> float:
    a = caf_values(rt_a, correct_a)
    b = caf_values(rt_b, correct_b)
    return float(np.sqrt(np.nanmean((a - b) ** 2)))


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(stats.ks_2samp(a, b).statistic)


def detect_cols(cols: List[str], patterns: List[str]) -> List[str]:
    low = {c.lower(): c for c in cols}
    out = []
    for c in cols:
        lc = c.lower()
        if any(p in lc for p in patterns):
            out.append(c)
    return out


def file_audit_row(path: Path) -> Dict[str, object]:
    row: Dict[str, object] = {
        "file_path": str(path),
        "file_name": path.name,
        "n_rows": np.nan,
        "n_columns": np.nan,
        "columns": "",
        "has_user_id": False,
        "has_subject_id": False,
        "has_age": False,
        "has_age_group": False,
        "has_rt": False,
        "has_model_rt": False,
        "has_t0": False,
        "has_condition_name": False,
        "has_image_id": False,
        "has_target_label": False,
        "has_flanker_label": False,
        "min_age": np.nan,
        "max_age": np.nan,
        "unique_age_values": "",
        "n_subjects": np.nan,
        "n_trials": np.nan,
        "notes": "",
    }
    try:
        suffix = path.suffix.lower()
        if suffix in {".csv", ".tsv"}:
            sep = "\t" if suffix == ".tsv" else ","
            head = pd.read_csv(path, sep=sep, nrows=200, low_memory=False)
            cols = list(head.columns)
            try:
                row["n_rows"] = int(sum(1 for _ in path.open("r", encoding="utf-8", errors="ignore")) - 1)
            except Exception:
                row["n_rows"] = np.nan
            row["n_columns"] = len(cols)
            row["columns"] = "|".join(cols)
            row["n_trials"] = row["n_rows"]
            user_cols = detect_cols(cols, ["user_id", "anon_id"])
            subj_cols = detect_cols(cols, ["subject"])
            age_cols = [c for c in cols if c.lower() in {"age", "binned_age"} or "age_group" in c.lower()]
            rt_cols = detect_cols(cols, ["rt", "response_time"])
            model_rt_cols = detect_cols(cols, ["pred_rt", "model_rt", "decision_time", "aligned_rt"])
            image_cols = detect_cols(cols, ["image_id", "stimulus_id", "image_name", "image_path", "stimulus_image", "file_name", "item_id", "stim_id"])
            row["has_user_id"] = bool(user_cols)
            row["has_subject_id"] = bool(subj_cols)
            row["has_age"] = any(c.lower() == "age" or c.lower() == "binned_age" for c in cols)
            row["has_age_group"] = any("age_group" in c.lower() or c.lower() == "binned_age" for c in cols)
            row["has_rt"] = bool(rt_cols)
            row["has_model_rt"] = bool(model_rt_cols)
            row["has_t0"] = bool(detect_cols(cols, ["t0", "non_decision"]))
            row["has_condition_name"] = "condition_name" in cols
            row["has_image_id"] = bool(image_cols)
            row["has_target_label"] = any(c in cols for c in ["target_label", "target_direction"])
            row["has_flanker_label"] = any(c in cols for c in ["flanker_label", "flanker_direction"])
            if user_cols:
                row["n_subjects"] = int(head[user_cols[0]].nunique())
            if age_cols:
                vals = head[age_cols[0]].dropna().astype(str).unique().tolist()
                row["unique_age_values"] = "|".join(map(str, vals[:20]))
            if "age" in cols:
                nums = pd.to_numeric(head["age"], errors="coerce")
                row["min_age"] = float(nums.min()) if nums.notna().any() else np.nan
                row["max_age"] = float(nums.max()) if nums.notna().any() else np.nan
            if "layerwise_evidence_cache" in str(path):
                row["notes"] = "natural_layer_to_time evidence cache candidate source"
        elif suffix == ".npz":
            z = np.load(path, allow_pickle=True)
            cols = list(z.files)
            row["n_columns"] = len(cols)
            row["columns"] = "|".join(cols)
            n = len(z[cols[0]]) if cols and hasattr(z[cols[0]], "__len__") else np.nan
            row["n_rows"] = int(n) if np.isfinite(n) else np.nan
            row["n_trials"] = row["n_rows"]
            row["has_user_id"] = "user_id" in cols
            row["has_subject_id"] = "subject_id" in cols
            row["has_age"] = "age" in cols
            row["has_age_group"] = "age_group" in cols
            row["has_rt"] = any(c in cols for c in ["true_rt", "rts", "rt"])
            row["has_model_rt"] = any(c in cols for c in ["pred_rt", "model_rt", "decision_time"])
            row["has_t0"] = any("t0" in c.lower() for c in cols)
            row["has_condition_name"] = "condition_name" in cols
            row["has_image_id"] = any(c in cols for c in ["stimulus_image_path", "image_id", "stimulus_id", "image_name"])
            row["has_target_label"] = "target_labels" in cols
            row["has_flanker_label"] = "flanker_labels" in cols
            if "age_group" in cols:
                vals = np.asarray(z["age_group"]).astype(str)
                row["unique_age_values"] = "|".join(sorted(set(vals.tolist()))[:20])
            if "user_id" in cols:
                row["n_subjects"] = int(len(set(np.asarray(z["user_id"]).astype(str).tolist())))
            if path == resolve_path(LAYER_CACHE):
                row["notes"] = "500-trial natural layer-to-time evidence cache; source for RT Pareto/CAF outputs"
        elif suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            keys = list(data.keys()) if isinstance(data, dict) else []
            row["n_columns"] = len(keys)
            row["columns"] = "|".join(keys)
            row["has_t0"] = any("t0" in k.lower() or "non_decision" in k.lower() for k in keys)
            row["notes"] = "json metadata/config"
    except Exception as exc:
        row["notes"] = f"audit_read_error: {type(exc).__name__}: {exc}"
    return row


def collect_candidate_files() -> List[Path]:
    roots = [Path("data"), Path("examples/data"), Path("artifacts/results/model/diagnostics/natural_layer_to_time_var_ww"), Path("artifacts/results/model/diagnostics/layerwise_evidence_cache"), Path("artifacts/checkpoints/age_groups"), Path("artifacts/checkpoints/age_groups_matched")]
    files: List[Path] = []
    for root in roots:
        r = resolve_path(root)
        if not r.exists():
            continue
        for suffix in ("*.csv", "*.tsv", "*.npz", "*.json"):
            files.extend(r.rglob(suffix))
    keep = []
    for p in files:
        sp = str(p)
        if any(skip in sp for skip in ["/stimulus_images/", "/images/"]):
            continue
        keep.append(p)
    return sorted(set(keep))


def load_full_human_behavior() -> pd.DataFrame:
    meta_path = resolve_path("data/vam_data/metadata.csv")
    meta = pd.read_csv(meta_path)
    rows = []
    for _, m in meta.iterrows():
        uid = str(m["user_id"])
        p = resolve_path(f"data/vam_data/user{uid}df.csv")
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df["user_id"] = int(m["user_id"])
        df["age_group"] = str(m["binned_age"])
        df["gender"] = m.get("gender", np.nan)
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True, sort=False)
    out["human_rt"] = pd.to_numeric(out["response_time"], errors="coerce") / 1000.0
    out["human_correct"] = out["response_direction"].astype(str).str.upper() == out["target_direction"].astype(str).str.upper()
    out["congruency"] = (out["flanker_direction"].astype(str).str.upper() != out["target_direction"].astype(str).str.upper()).astype(int)
    out["target_label"] = out["target_direction"].astype(str).str.upper().map(DIRECTION_TO_LABEL)
    out["flanker_label"] = out["flanker_direction"].astype(str).str.upper().map(DIRECTION_TO_LABEL)
    out["stimulus_proxy_id"] = (
        "layout" + out["stimulus_layout"].astype(str)
        + "_target" + out["target_direction"].astype(str)
        + "_flanker" + out["flanker_direction"].astype(str)
    )
    return out


def behavior_row(df: pd.DataFrame, source: str, group: str) -> Dict[str, object]:
    if source == "human":
        rt = df["human_rt"].to_numpy(dtype=float)
        correct = df["human_correct"].to_numpy(dtype=bool)
    else:
        rt = df["model_rt_t0_corrected"].to_numpy(dtype=float)
        correct = df["model_correct"].to_numpy(dtype=bool)
    incong = df["congruency"].to_numpy(dtype=int) == 1
    row: Dict[str, object] = {
        "source": source,
        "age_group_or_comparison_group": group,
        "n_subjects": int(df["user_id"].nunique()) if "user_id" in df.columns else np.nan,
        "n_trials": int(len(df)),
        "accuracy": finite_mean(correct.astype(float)),
        "fastest_bin_accuracy": fastest_acc(rt, correct),
        "incongruent_error_rate": 1.0 - finite_mean(correct[incong].astype(float)) if incong.any() else np.nan,
    }
    row.update(quantile_summary(rt))
    return row


def human_age_distribution(human: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for age in AGE_ORDER:
        part = human[human["age_group"].astype(str).eq(age)]
        if part.empty:
            rows.append({"age_group": age, "n_subjects": 0, "n_trials": 0})
            continue
        row = behavior_row(part, "human", age)
        row["age_group"] = age
        row.pop("source", None)
        row.pop("age_group_or_comparison_group", None)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_human_age_overview(age_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.0))
    axes = axes.ravel()
    x = np.arange(len(age_df))
    labels = age_df["age_group"].tolist()
    specs = [
        ("accuracy", "accuracy"),
        ("mean_rt", "mean RT"),
        ("median_rt", "median RT"),
        ("q90_minus_q10", "q90 - q10"),
        ("fastest_bin_accuracy", "fastest-bin accuracy"),
        ("n_subjects", "n subjects"),
    ]
    for ax, (col, title) in zip(axes, specs):
        ax.bar(x, pd.to_numeric(age_df[col], errors="coerce"))
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
    ax2 = axes[-1].twinx()
    ax2.plot(x, age_df["n_trials"], color="#d95f02", marker="o", label="n trials")
    ax2.set_ylabel("n trials")
    fig.tight_layout()
    fig.savefig(fig_dir / "human_age_group_behavior_overview.png", dpi=220)
    plt.close(fig)


def older_merge_diagnostics(human: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for age in ["70-79", "80-89"]:
        part = human[human["age_group"].astype(str).eq(age)]
        if part.empty:
            rows.append({"age_group": age, "n_subjects": 0, "n_trials": 0})
        else:
            row = behavior_row(part, "human", age)
            row["age_group"] = age
            row.pop("source", None)
            row.pop("age_group_or_comparison_group", None)
            rows.append(row)
    out = pd.DataFrame(rows)
    p70 = human[human["age_group"].astype(str).eq("70-79")]
    p80 = human[human["age_group"].astype(str).eq("80-89")]
    if len(p70) and len(p80):
        caf = caf_rmse(p70["human_rt"].to_numpy(float), p70["human_correct"].to_numpy(bool), p80["human_rt"].to_numpy(float), p80["human_correct"].to_numpy(bool))
        ks = ks_distance(p70["human_rt"].to_numpy(float), p80["human_rt"].to_numpy(float))
    else:
        caf, ks = np.nan, np.nan
    out["caf_rmse_between_70_79_and_80_89"] = caf
    out["rt_ks_between_70_79_and_80_89"] = ks
    n80 = int(out.loc[out["age_group"].eq("80-89"), "n_subjects"].iloc[0]) if "80-89" in set(out["age_group"]) else 0
    n70 = int(out.loc[out["age_group"].eq("70-79"), "n_subjects"].iloc[0]) if "70-79" in set(out["age_group"]) else 0
    if n80 < 3 and n70 + n80 >= 3:
        rec = "use_70_89" if np.isfinite(ks) and ks < 0.20 else "insufficient_data"
    elif n80 >= 3 and np.isfinite(ks) and ks < 0.20 and np.isfinite(caf) and caf < 0.15:
        rec = "use_70_89"
    elif n80 >= 3:
        rec = "use_80_89_only"
    else:
        rec = "insufficient_data"
    out["older_group_merge_recommendation"] = rec
    return out


def candidate_t0_corrected(fixed: pd.DataFrame, cache_audit: Optional[Path] = None) -> pd.DataFrame:
    out = fixed.copy()
    out["model_rt_original"] = out["pred_rt"].astype(float)
    if "decision_time" in out.columns:
        out["model_decision_time"] = out["decision_time"].astype(float)
    else:
        out["model_decision_time"] = out["pred_rt"].astype(float) - 0.25
    out["human_rt"] = out["true_rt"].astype(float)
    # Existing scripts used global t0=0.25, and pred_rt already equals decision_time + 0.25.
    out["model_rt_global_t0"] = out["model_decision_time"] + 0.25
    t0_visual = float(np.nanmedian(out["human_rt"]) - np.nanmedian(out["model_decision_time"]))
    out["model_rt_t0_corrected"] = out["model_decision_time"] + t0_visual
    out["t0_used"] = t0_visual
    out["t0_source"] = "visualization_only_median_alignment_no_candidate_specific_raw_t0"
    return out


def rt_scale_audit(fixed_corr: pd.DataFrame, human: pd.DataFrame) -> pd.DataFrame:
    specs = [
        ("fixed_candidate", "pred_rt/model_rt_original", fixed_corr["model_rt_original"], "global_t0_or_model_output", "pred_rt from CAF file; equals decision_time + 0.25 global t0"),
        ("fixed_candidate", "decision_time", fixed_corr["model_decision_time"], "decision_time", "pred_rt minus global t0=0.25"),
        ("fixed_candidate", "model_rt_global_t0", fixed_corr["model_rt_global_t0"], "global_t0_corrected_rt", "decision_time + 0.25; still far below human raw RT"),
        ("fixed_candidate", "model_rt_t0_corrected", fixed_corr["model_rt_t0_corrected"], "visualization_only_median_aligned_rt", "decision_time + estimated t0 aligning model median to subset human median"),
        ("human_subset", "true_rt/human_rt", fixed_corr["human_rt"], "raw_human_rt_seconds", "same 500-trial subset"),
        ("human_full", "human_rt", human["human_rt"], "raw_human_rt_seconds", "all available VAM human data"),
    ]
    rows = []
    for source, col, values, scale, notes in specs:
        arr = np.asarray(values, dtype=float)
        rows.append(
            {
                "source": source,
                "rt_column": col,
                "mean": finite_mean(arr),
                "median": q(arr, 0.50),
                "q10": q(arr, 0.10),
                "q50": q(arr, 0.50),
                "q90": q(arr, 0.90),
                "q95": q(arr, 0.95),
                "min": float(np.nanmin(arr)) if len(arr) else np.nan,
                "max": float(np.nanmax(arr)) if len(arr) else np.nan,
                "likely_scale": scale,
                "notes": notes,
            }
        )
    return pd.DataFrame(rows)


def bootstrap_caf(df: pd.DataFrame, source: str, group: str, n_boot: int, rng: np.random.Generator) -> pd.DataFrame:
    if source == "human":
        rt = df["human_rt"].to_numpy(float)
        correct = df["human_correct"].to_numpy(bool)
    else:
        rt = df["model_rt_t0_corrected"].to_numpy(float)
        correct = df["model_correct"].to_numpy(bool)
    n = len(df)
    if n == 0:
        return pd.DataFrame()
    vals = np.full((n_boot, 5), np.nan)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[i] = caf_values(rt[idx], correct[idx])
    rows = []
    for b in range(5):
        rows.append(
            {
                "source": source,
                "age_group_or_comparison_group": group,
                "rt_bin": b + 1,
                "accuracy_mean": float(np.nanmean(vals[:, b])),
                "accuracy_ci_low": float(np.nanpercentile(vals[:, b], 2.5)),
                "accuracy_ci_high": float(np.nanpercentile(vals[:, b], 97.5)),
            }
        )
    return pd.DataFrame(rows)


def kde_line(ax: plt.Axes, values: Iterable[float], label: str, color: str, linestyle: str = "-") -> None:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 3 or np.nanstd(arr) < 1e-9:
        return
    lo, hi = np.nanquantile(arr, [0.01, 0.99])
    pad = max((hi - lo) * 0.15, 0.03)
    x = np.linspace(lo - pad, hi + pad, 250)
    ax.plot(x, stats.gaussian_kde(arr)(x), label=label, color=color, linestyle=linestyle, linewidth=2.0)


def plot_age_validation(summary: pd.DataFrame, caf_ci: pd.DataFrame, fixed_corr: pd.DataFrame, fig_dir: Path) -> None:
    groups = summary["age_group_or_comparison_group"].dropna().astype(str).unique().tolist()
    groups = [g for g in groups if g]
    if not groups:
        return
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 4.4), sharey=True)
    if len(groups) == 1:
        axes = [axes]
    for ax, g in zip(axes, groups):
        for source, color in [("human", "#222222"), ("fixed_candidate_t0_corrected", "#1b9e77")]:
            part = caf_ci[(caf_ci["age_group_or_comparison_group"].eq(g)) & (caf_ci["source"].eq(source))]
            if part.empty:
                continue
            ax.plot(part["rt_bin"], part["accuracy_mean"], marker="o", color=color, label=source)
            ax.fill_between(part["rt_bin"], part["accuracy_ci_low"], part["accuracy_ci_high"], color=color, alpha=0.16)
        ax.set_title(f"{g}: CAF, t0-corrected model")
        ax.set_xlabel("RT bin")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("accuracy")
    fig.tight_layout()
    fig.savefig(fig_dir / "age_group_caf_comparison_t0_corrected.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 4.4), sharey=True)
    if len(groups) == 1:
        axes = [axes]
    for ax, g in zip(axes, groups):
        part = fixed_corr[fixed_corr["age_group"].astype(str).eq(g)] if g in AGE_ORDER else fixed_corr
        kde_line(ax, part["human_rt"], "human raw RT", "#222222")
        kde_line(ax, part["model_rt_t0_corrected"], "fixed candidate t0-corrected", "#1b9e77")
        ax.hist(part["human_rt"], bins=22, density=True, histtype="step", color="#222222", alpha=0.6)
        ax.hist(part["model_rt_t0_corrected"], bins=22, density=True, histtype="step", color="#1b9e77", alpha=0.6)
        ax.set_title(f"{g}: RT distribution")
        ax.set_xlabel("RT (s)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(fig_dir / "age_group_rt_distribution_kde_t0_corrected.png", dpi=220)
    plt.close(fig)

    qcols = ["q10", "q50", "q90", "q95"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for source, color in [("human", "#222222"), ("fixed_candidate_t0_corrected", "#1b9e77")]:
        part = summary[summary["source"].eq(source)]
        if part.empty:
            continue
        label = source
        ax.plot(qcols, [part[c].iloc[0] for c in qcols], marker="o", color=color, label=label)
    ax.set_title("RT quantiles, t0-corrected model")
    ax.set_ylabel("RT (s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "age_group_rt_quantile_comparison_t0_corrected.png", dpi=220)
    plt.close(fig)


def plot_subject_scatter(subj: pd.DataFrame, corr: pd.DataFrame, fig_dir: Path) -> None:
    metrics = ["accuracy", "mean_rt", "median_rt", "q90_minus_q10", "q95_minus_median", "fastest_bin_accuracy", "incongruent_error_rate"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    axes = axes.ravel()
    for ax, metric in zip(axes, metrics):
        try:
            wide = subj.pivot(index="subject_id", columns="source", values=metric)[["human", "fixed_candidate_t0_corrected"]].dropna()
        except Exception:
            wide = pd.DataFrame()
        ax.scatter(wide["human"], wide["fixed_candidate_t0_corrected"], s=28) if len(wide) else None
        if len(wide):
            lo, hi = np.nanmin(wide.to_numpy()), np.nanmax(wide.to_numpy())
            ax.plot([lo, hi], [lo, hi], "--", color="#777777", linewidth=1)
        c = corr[corr["metric"].eq(metric)]
        if not c.empty:
            ax.text(0.03, 0.97, f"r={c['pearson_r'].iloc[0]:.2f}\nrho={c['spearman_r'].iloc[0]:.2f}", transform=ax.transAxes, va="top", fontsize=8)
        ax.set_title(metric)
        ax.set_xlabel("human")
        ax.set_ylabel("model")
    for ax in axes[len(metrics):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "subject_level_human_model_scatter_t0_corrected.png", dpi=220)
    plt.close(fig)


def subject_validation(fixed_corr: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for source in ["human", "fixed_candidate_t0_corrected"]:
        for sid, part in fixed_corr.groupby("user_id"):
            if len(part) < 5:
                continue
            row = behavior_row(part, "human" if source == "human" else "model", str(sid))
            row["source"] = source
            row["subject_id"] = sid
            row.pop("age_group_or_comparison_group", None)
            rows.append(row)
    subj = pd.DataFrame(rows)
    metrics = ["accuracy", "mean_rt", "median_rt", "q90_minus_q10", "q95_minus_median", "fastest_bin_accuracy", "incongruent_error_rate"]
    corr_rows = []
    for metric in metrics:
        try:
            wide = subj.pivot(index="subject_id", columns="source", values=metric)[["human", "fixed_candidate_t0_corrected"]].dropna()
        except Exception:
            wide = pd.DataFrame()
        if len(wide) >= 3 and wide["human"].nunique() > 1 and wide["fixed_candidate_t0_corrected"].nunique() > 1:
            pr = float(stats.pearsonr(wide["human"], wide["fixed_candidate_t0_corrected"]).statistic)
            sr = float(stats.spearmanr(wide["human"], wide["fixed_candidate_t0_corrected"]).statistic)
        else:
            pr = np.nan
            sr = np.nan
        corr_rows.append({"metric": metric, "n_subjects": int(len(wide)), "pearson_r": pr, "spearman_r": sr, "notes": "invalid_n_lt_3" if len(wide) < 3 else ""})
    return subj, pd.DataFrame(corr_rows)


def stimulus_identity_audit() -> pd.DataFrame:
    rows = []
    paths = [
        resolve_path(FOLLOWUP_DIR / "caf_targeted_refinement_trial_level.csv"),
        resolve_path(LAYER_CACHE),
        resolve_path("data/age_groups/20-29/test_data.csv"),
        resolve_path("data/age_groups/80-89/test_data.csv"),
        resolve_path("data/vam_data/user677df.csv"),
    ]
    fields = ["image_id", "stimulus_id", "image_name", "file_name", "target_image", "flanker_image", "item_id", "stim_id", "image_path", "stimulus_image_idx", "stimulus_image_path"]
    for p in paths:
        if not p.exists():
            continue
        if p.suffix == ".npz":
            z = np.load(p, allow_pickle=True)
            cols = list(z.files)
            for f in fields:
                matches = [c for c in cols if f.lower() == c.lower() or f.lower() in c.lower()]
                for c in matches:
                    arr = np.asarray(z[c])
                    rows.append({"file_path": str(p), "field": c, "unique_count": int(len(set(arr.astype(str).tolist()))), "notes": "npz field"})
        else:
            df = pd.read_csv(p, nrows=10000, low_memory=False)
            cols = list(df.columns)
            for f in fields:
                matches = [c for c in cols if f.lower() == c.lower() or f.lower() in c.lower()]
                for c in matches:
                    rows.append({"file_path": str(p), "field": c, "unique_count": int(df[c].nunique(dropna=True)), "notes": "csv field"})
    return pd.DataFrame(rows)


def write_audit_summary(path: Path, audit: pd.DataFrame, fixed_corr: pd.DataFrame, human_age: pd.DataFrame, rec: str) -> None:
    cache_row = audit[audit["file_path"].str.endswith(str(LAYER_CACHE))]
    cache_text = "not found"
    if not cache_row.empty:
        r = cache_row.iloc[0]
        cache_text = f"{int(r['n_rows'])} rows, age groups {r['unique_age_values']}, n_subjects={r['n_subjects']}"
    text = f"""# Data Source Audit Summary

1. Current fixed candidate was optimized/evaluated on the natural layer-to-time evidence cache: `{LAYER_CACHE}`. Audit: {cache_text}.
2. It corresponds to the 500-trial cache subset, not the full behavioral dataset. In this workspace that subset is user 677, age group 20-29.
3. Current fixed candidate trial-level output does not contain complete age ranges; it only contains the rows exported in the evidence cache.
4. Complete human age metadata is available through `data/vam_data/metadata.csv` plus `data/vam_data/user*df.csv`; age-group specific train/test files also exist for at least 20-29 and 80-89.
5. Current model output should be interpreted as a subset-specific / group-level proof-of-concept output, not as valid age- or subject-level validation across the full dataset.

Older-group recommendation from available human data: `{rec}`.
"""
    path.write_text(text, encoding="utf-8")


def write_final_summary(
    path: Path,
    *,
    fixed_corr: pd.DataFrame,
    rt_audit: pd.DataFrame,
    human_age: pd.DataFrame,
    age_val: pd.DataFrame,
    older_diag: pd.DataFrame,
    subj_corr: pd.DataFrame,
    stim_audit: pd.DataFrame,
    data_audit: pd.DataFrame,
) -> str:
    t0_used = fixed_corr["t0_used"].iloc[0]
    source = fixed_corr["t0_source"].iloc[0]
    fixed_age_groups = sorted(fixed_corr["age_group"].astype(str).unique().tolist())
    fixed_subjects = fixed_corr["user_id"].nunique()
    available_ages = human_age.loc[human_age["n_trials"].fillna(0).astype(float) > 0, ["age_group", "n_subjects", "n_trials"]]
    rec = older_diag["older_group_merge_recommendation"].dropna().iloc[0] if not older_diag.empty else "insufficient_data"
    true_image = stim_audit[stim_audit["field"].str.contains("image_path|stimulus_image", case=False, na=False)] if not stim_audit.empty else pd.DataFrame()
    image_text = "True/proxy image path fields exist in raw data or evidence cache, but the fixed candidate CSV does not carry complete full-dataset image identity."
    if true_image.empty:
        image_text = "No true image identity is available in the current trial-level output. target_label + flanker_label is only a class-pair proxy and cannot support image-identity validation."
    valid_subject = bool((subj_corr["n_subjects"] >= 3).any()) if not subj_corr.empty else False
    age_valid = len(fixed_age_groups) > 1
    conclusion = (
        "The model is ready for abstract/draft writing only as a 20-29 subset-level proof-of-concept for RT shape, CAF improvement, and DMC-like mechanism. "
        "It is not yet a valid age- or subject-level validation result because fixed candidate outputs cover only one subject and one age group."
    )
    text = f"""# T0-corrected Validation and Data Audit Summary

## 1. Why previous validation needed correction

- The fixed candidate `pred_rt` is not directly comparable to human raw RT as a final raw RT claim. It equals decision time plus the earlier global t0 of 0.25s, yielding mean RT around {fixed_corr['model_rt_original'].mean():.3f}s while human subset mean RT is {fixed_corr['human_rt'].mean():.3f}s.
- Previous validation only found age group {', '.join(fixed_age_groups)} and n={fixed_subjects} subject because it read the 500-trial CAF follow-up output.
- Therefore previous age/subject conclusions were not reliable.

## 2. Data provenance

- The fixed candidate output file is `caf_targeted_refinement_trial_level.csv`.
- The underlying natural layer-to-time evidence cache is `{LAYER_CACHE}`.
- Fixed candidate output: {len(fixed_corr)} trials, {fixed_subjects} subject, age groups {fixed_age_groups}.
- Complete human data are available from `data/vam_data/metadata.csv` plus `data/vam_data/user*df.csv`.
- Current model output is subset-specific / group-level proof-of-concept, not a full age/subject validation output.

## 3. RT scale and t0 correction

- Original model RT column: `pred_rt`, likely `decision_time + global t0=0.25`.
- `decision_time` mean is {fixed_corr['model_decision_time'].mean():.3f}s.
- For raw RT visualization, this script used t0={t0_used:.3f}s from `{source}`.
- This t0 is visualization-only median alignment, not a newly fitted mechanism parameter.
- Corrected model median RT is {fixed_corr['model_rt_t0_corrected'].median():.3f}s; human subset median RT is {fixed_corr['human_rt'].median():.3f}s.

## 4. Human age distribution

Available human age groups:

{available_ages.to_markdown(index=False)}

Human behavior varies substantially across age groups in the full raw data; see `human_age_distribution_summary.csv` and `human_age_group_behavior_overview.png`.

## 5. Age-group validation

- Older-group merge recommendation: `{rec}`.
- The fixed candidate cannot support true age-group validation because its output contains only {fixed_age_groups}.
- The t0-corrected age validation table is therefore limited to the available fixed-candidate subset and should not be interpreted as 20-29 vs older validation.
- Remaining mismatch: fastest-bin accuracy remains higher than human even after RT scale correction; RT distribution comparison is visualization-only aligned.

## 6. Subject-level validation

- Valid subject-level validation: {valid_subject}.
- Current fixed output has only {fixed_subjects} subject, so n=1 correlations are invalid and are reported as NaN with notes.
- Subject-level validation requires rerunning the fixed candidate simulation for all subjects or exporting/merging model outputs for a multi-subject evidence cache.

## 7. Stimulus-level validation

{image_text}

The current fixed candidate CSV lacks complete true image identity for full-dataset image validation. Use `stimulus_identity_audit.csv` to identify fields available in raw data/cache.

## 8. Mechanism interpretation

The DMC-like mechanism should still be described as emerging from VGG/logit dynamics plus sustained readout and lightweight early-readout uncertainty. It should not be described as hard-coded DMC. Full age/subject mechanism validation needs model outputs beyond the current 500-trial subset.

## 9. Current conclusion

- Is the model ready for abstract/draft writing? Yes, but only as a group-level / subset-level proof-of-concept.
- Is it ready as age/subject-level validation? No.
- Is AR(1) / full stochastic stopping recommended? No.
- Needed next: build or export a full multi-age evidence cache/model-output table with user_id, age_group, image identity, model decision_time, and the chosen t0 convention; then rerun this validation without changing model parameters.
"""
    path.write_text(text, encoding="utf-8")
    return conclusion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_boot", type=int, default=1000)
    args = parser.parse_args()

    out_dir = resolve_path(OUT_DIR)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    files = collect_candidate_files()
    audit = pd.DataFrame([file_audit_row(p) for p in files])
    audit.to_csv(out_dir / "data_source_audit.csv", index=False)

    trial = pd.read_csv(resolve_path(FOLLOWUP_DIR / "caf_targeted_refinement_trial_level.csv"), low_memory=False)
    fixed = trial[trial["condition_name"].eq(FIXED_CANDIDATE)].copy()
    if fixed.empty:
        raise RuntimeError(f"Fixed candidate not found: {FIXED_CANDIDATE}")
    fixed_corr = candidate_t0_corrected(fixed)
    fixed_corr.to_csv(out_dir / "fixed_candidate_t0_corrected_trial_level.csv", index=False)

    human = load_full_human_behavior()
    human_age = human_age_distribution(human)
    human_age.to_csv(out_dir / "human_age_distribution_summary.csv", index=False)
    plot_human_age_overview(human_age, fig_dir)

    older_diag = older_merge_diagnostics(human)
    older_diag.to_csv(out_dir / "older_group_merge_diagnostics.csv", index=False)
    rec = older_diag["older_group_merge_recommendation"].dropna().iloc[0] if not older_diag.empty else "insufficient_data"

    rt_audit = rt_scale_audit(fixed_corr, human)
    rt_audit.to_csv(out_dir / "rt_scale_audit.csv", index=False)

    age_rows = []
    caf_rows = []
    rng = np.random.default_rng(20260529)
    for group in sorted(fixed_corr["age_group"].astype(str).unique()):
        part = fixed_corr[fixed_corr["age_group"].astype(str).eq(group)]
        hrow = behavior_row(part, "human", group)
        hrow["source"] = "human"
        mrow = behavior_row(part, "model", group)
        mrow["source"] = "fixed_candidate_t0_corrected"
        mrow["caf_rmse_against_human_within_group"] = caf_rmse(part["model_rt_t0_corrected"].to_numpy(float), part["model_correct"].to_numpy(bool), part["human_rt"].to_numpy(float), part["human_correct"].to_numpy(bool))
        hrow["caf_rmse_against_human_within_group"] = 0.0
        age_rows += [hrow, mrow]
        caf_rows.append(bootstrap_caf(part, "human", group, args.n_boot, rng))
        caf_rows.append(bootstrap_caf(part, "fixed_candidate_t0_corrected", group, args.n_boot, rng))
    age_val = pd.DataFrame(age_rows)
    age_val.to_csv(out_dir / "age_group_behavior_summary_t0_corrected.csv", index=False)
    caf_ci = pd.concat(caf_rows, ignore_index=True) if caf_rows else pd.DataFrame()
    caf_ci.to_csv(out_dir / "age_group_caf_bootstrap_ci_t0_corrected.csv", index=False)
    plot_age_validation(age_val, caf_ci, fixed_corr, fig_dir)

    subj, subj_corr = subject_validation(fixed_corr)
    subj.to_csv(out_dir / "subject_level_validation_summary_t0_corrected.csv", index=False)
    subj_corr.to_csv(out_dir / "subject_level_correlations_t0_corrected.csv", index=False)
    plot_subject_scatter(subj, subj_corr, fig_dir)

    stim_audit = stimulus_identity_audit()
    stim_audit.to_csv(out_dir / "stimulus_identity_audit.csv", index=False)

    write_audit_summary(out_dir / "data_source_audit_summary.md", audit, fixed_corr, human_age, rec)
    conclusion = write_final_summary(
        out_dir / "t0_corrected_validation_summary.md",
        fixed_corr=fixed_corr,
        rt_audit=rt_audit,
        human_age=human_age,
        age_val=age_val,
        older_diag=older_diag,
        subj_corr=subj_corr,
        stim_audit=stim_audit,
        data_audit=audit,
    )

    generated = [
        out_dir / "data_source_audit.csv",
        out_dir / "data_source_audit_summary.md",
        out_dir / "rt_scale_audit.csv",
        out_dir / "fixed_candidate_t0_corrected_trial_level.csv",
        out_dir / "human_age_distribution_summary.csv",
        out_dir / "older_group_merge_diagnostics.csv",
        out_dir / "age_group_behavior_summary_t0_corrected.csv",
        out_dir / "age_group_caf_bootstrap_ci_t0_corrected.csv",
        out_dir / "subject_level_validation_summary_t0_corrected.csv",
        out_dir / "subject_level_correlations_t0_corrected.csv",
        out_dir / "stimulus_identity_audit.csv",
        out_dir / "t0_corrected_validation_summary.md",
        fig_dir / "human_age_group_behavior_overview.png",
        fig_dir / "age_group_caf_comparison_t0_corrected.png",
        fig_dir / "age_group_rt_distribution_kde_t0_corrected.png",
        fig_dir / "age_group_rt_quantile_comparison_t0_corrected.png",
        fig_dir / "subject_level_human_model_scatter_t0_corrected.png",
    ]
    print("DONE: data audit and t0-corrected validation completed.")
    print("Summary markdown:")
    print(out_dir / "t0_corrected_validation_summary.md")
    print("Key conclusion:")
    print(conclusion)
    print("Generated files:")
    for p in generated:
        if p.exists():
            print(p)


if __name__ == "__main__":
    main()
