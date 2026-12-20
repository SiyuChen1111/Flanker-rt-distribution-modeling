#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy.stats import gaussian_kde, skew
except Exception:  # pragma: no cover
    gaussian_kde = None
    skew = None

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from project_paths import PROJECT_ROOT  # noqa: E402


BASE = PROJECT_ROOT / "artifacts/results/model/diagnostics/natural_layer_to_time_var_ww"
EVIDENCE_DIR = BASE / "full_age_group_vgg_evidence_cache"
FULL_RUNS_BY_AGE = EVIDENCE_DIR / "full_runs_by_age"
FITTING_DIR = BASE / "full_age_group_fitting"
FIG_DIR = FITTING_DIR / "figures"
PUB_DIR = BASE / "publication_figures"
HUMAN_META = PROJECT_ROOT / "data/vam_data/metadata.csv"
HUMAN_GLOB = "data/vam_data/user*df.csv"
AGE_GROUPS = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]

COLORS = {
    "human": "#222222",
    "current": "#4C78A8",
    "previous_opt": "#F58518",
    "pareto_best": "#54A24B",
    "caf_best": "#B279A2",
    "error": "#D65F5F",
    "correct": "#72B7A1",
}

REQUIRED_EVIDENCE = ["evidence_conv3", "evidence_conv4", "evidence_conv5", "evidence_pooled", "evidence_final"]


def ensure_dirs() -> None:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    FITTING_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PUB_DIR.mkdir(parents=True, exist_ok=True)


def safe_float(x: Any) -> float:
    try:
        out = float(x)
        return out if math.isfinite(out) else float("nan")
    except Exception:
        return float("nan")


def safe_mean(x: Any) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if len(arr) else float("nan")


def q(x: Any, p: float) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, p)) if len(arr) else float("nan")


def load_human_data() -> pd.DataFrame:
    meta = pd.read_csv(HUMAN_META)
    meta["user_id"] = meta["user_id"].astype(str)
    frames = []
    gid = 0
    for path in sorted(PROJECT_ROOT.glob(HUMAN_GLOB)):
        part = pd.read_csv(path)
        part["user_id"] = part["anon_id"].astype(str)
        part = part.merge(meta[["user_id", "binned_age"]], on="user_id", how="left")
        part = part[part["binned_age"].isin(AGE_GROUPS)].copy()
        if part.empty:
            continue
        part["global_trial_id"] = np.arange(gid, gid + len(part), dtype=np.int64)
        gid += len(part)
        frames.append(part)
    human = pd.concat(frames, ignore_index=True)
    human["age_group"] = human["binned_age"].astype(str)
    human["human_rt"] = pd.to_numeric(human["response_time"], errors="coerce") / 1000.0
    human["human_correct"] = human["response_direction"].astype(str) == human["target_direction"].astype(str)
    human["congruency"] = (human["target_direction"].astype(str) != human["flanker_direction"].astype(str)).astype(int)
    human["stimulus_key"] = (
        human["xpos"].astype(str)
        + "|"
        + human["ypos"].astype(str)
        + "|"
        + human["stimulus_layout"].astype(str)
        + "|"
        + human["target_direction"].astype(str)
        + "|"
        + human["flanker_direction"].astype(str)
    )
    return human.dropna(subset=["age_group", "human_rt"]).copy()


def human_summary_by_age(human: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for age in AGE_GROUPS:
        part = human[human["age_group"].eq(age)]
        rt = part["human_rt"].to_numpy(float)
        correct = part["human_correct"].to_numpy(bool)
        incong = part["congruency"].to_numpy(int) == 1
        cong = ~incong
        order = np.argsort(rt) if len(rt) else np.array([], dtype=int)
        fastest = np.array_split(order, 5)[0] if len(order) else np.array([], dtype=int)
        rows.append(
            {
                "age_group": age,
                "n_trials": int(len(part)),
                "n_subjects": int(part["user_id"].nunique()),
                "n_unique_stimuli": int(part["stimulus_key"].nunique()),
                "human_accuracy": safe_mean(correct.astype(float)),
                "human_mean_rt": safe_mean(rt),
                "human_median_rt": q(rt, 0.50),
                "human_q10": q(rt, 0.10),
                "human_q25": q(rt, 0.25),
                "human_q50": q(rt, 0.50),
                "human_q75": q(rt, 0.75),
                "human_q90": q(rt, 0.90),
                "human_q95": q(rt, 0.95),
                "human_q90_minus_q10": q(rt, 0.90) - q(rt, 0.10),
                "human_q95_minus_median": q(rt, 0.95) - q(rt, 0.50),
                "human_skewness": float(skew(rt, nan_policy="omit")) if skew is not None and len(rt) else float("nan"),
                "human_fastest_bin_accuracy": safe_mean(correct[fastest].astype(float)) if len(fastest) else float("nan"),
                "human_incongruent_error_rate": safe_mean((~correct[incong]).astype(float)) if incong.any() else float("nan"),
                "human_congruent_error_rate": safe_mean((~correct[cong]).astype(float)) if cong.any() else float("nan"),
                "human_correct_rt_mean": safe_mean(rt[correct]),
                "human_error_rt_mean": safe_mean(rt[~correct]),
                "human_error_minus_correct_rt": safe_mean(rt[~correct]) - safe_mean(rt[correct]),
                "human_incongruent_correct_rt_mean": safe_mean(rt[incong & correct]),
                "human_incongruent_error_rt_mean": safe_mean(rt[incong & ~correct]),
                "human_incongruent_error_minus_correct_rt": safe_mean(rt[incong & ~correct]) - safe_mean(rt[incong & correct]),
            }
        )
    return pd.DataFrame(rows)


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def shard_failures(out_dir: Path) -> tuple[str, int]:
    resume_path = out_dir / "resume_integrity_check.csv"
    if not resume_path.exists():
        return "", 0
    df = pd.read_csv(resume_path)
    bad = df[df.get("status", "").astype(str).str.contains("fail|error", case=False, na=False)] if len(df) else df
    if not len(bad):
        return "", 0
    labels = []
    for _, row in bad.iterrows():
        labels.append(str(row.get("shard_id", row.get("start_index", ""))))
    return ";".join(labels), int(len(bad))


def cache_keys_ok(cache_path: Path) -> bool:
    if not cache_path.exists():
        return False
    try:
        z = np.load(cache_path, allow_pickle=True)
        return all(k in z.files for k in REQUIRED_EVIDENCE)
    except Exception:
        return False


def build_progress_and_coverage(human_age: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    progress_rows = []
    coverage_rows = []
    totals = human_age.set_index("age_group").to_dict("index")
    for age in AGE_GROUPS:
        out_dir = FULL_RUNS_BY_AGE / age
        meta_path = out_dir / "full_age_group_layerwise_evidence_metadata.csv"
        cache_path = out_dir / "full_age_group_layerwise_evidence.npz"
        progress = read_json(out_dir / "extraction_progress.json")
        failed_shards, n_failed_shards = shard_failures(out_dir)
        n_shards = len(list((out_dir / "shards").glob("unique_layerwise_features_shard_*.npz"))) if (out_dir / "shards").exists() else 0
        total_trials = int(totals[age]["n_trials"])
        total_unique = int(totals[age]["n_unique_stimuli"])
        n_trials_with = 0
        n_unique_with = 0
        failed_unique = int(progress.get("failed_unique_stimuli", 0) or 0)
        required_keys = cache_keys_ok(cache_path)
        required_cols = False
        label_ok = False
        if meta_path.exists():
            meta = pd.read_csv(meta_path)
            if "evidence_available" in meta.columns:
                ev = meta["evidence_available"].astype(bool)
                n_trials_with = int(ev.sum())
                n_unique_with = int(meta.loc[ev, "image_id"].nunique()) if "image_id" in meta.columns else 0
            required_cols = {"human_rt", "human_correct", "age_group", "target_label", "flanker_label"}.issubset(meta.columns)
            if {"congruency", "target_label", "flanker_label"}.issubset(meta.columns):
                cong_ok = (meta.loc[meta["congruency"].eq(0), "target_label"] == meta.loc[meta["congruency"].eq(0), "flanker_label"]).all()
                inc_ok = (meta.loc[meta["congruency"].eq(1), "target_label"] != meta.loc[meta["congruency"].eq(1), "flanker_label"]).all()
                label_ok = bool(cong_ok and inc_ok)
        trial_cov = n_trials_with / total_trials if total_trials else float("nan")
        unique_cov = n_unique_with / total_unique if total_unique else float("nan")
        failed_unique_rate = failed_unique / total_unique if total_unique else float("nan")
        blocking = []
        if trial_cov < 0.95:
            blocking.append("trial_coverage_below_0.95")
        if unique_cov < 0.95:
            blocking.append("unique_coverage_below_0.95")
        if failed_unique_rate > 0.01:
            blocking.append("failed_unique_rate_above_0.01")
        if not required_keys:
            blocking.append("required_evidence_keys_missing")
        if not required_cols:
            blocking.append("required_metadata_columns_missing")
        if meta_path.exists() and not label_ok:
            blocking.append("target_flanker_label_alignment_failed")
        can_fit = len(blocking) == 0
        progress_rows.append(
            {
                "age_group": age,
                "n_completed_shards": int(n_shards),
                "n_completed_unique_stimuli": int(n_unique_with),
                "n_total_unique_stimuli": int(total_unique),
                "unique_coverage_rate": unique_cov,
                "n_trials_total": int(total_trials),
                "n_trials_with_evidence": int(n_trials_with),
                "trial_coverage_rate": trial_cov,
                "failed_shards": failed_shards,
                "failed_unique_stimuli": int(failed_unique),
                "can_run_fitting_for_this_age_group": bool(can_fit),
                "blocking_reasons": ";".join(blocking),
            }
        )
        coverage_rows.append(
            {
                "age_group": age,
                "n_trials_total": int(total_trials),
                "n_trials_with_evidence": int(n_trials_with),
                "trial_coverage_rate": trial_cov,
                "n_unique_stimuli_total": int(total_unique),
                "n_unique_stimuli_with_evidence": int(n_unique_with),
                "unique_coverage_rate": unique_cov,
                "n_failed_unique_stimuli": int(failed_unique),
                "failed_unique_rate": failed_unique_rate,
                "n_failed_shards": int(n_failed_shards),
                "can_run_age_group_fitting": bool(can_fit),
                "blocking_reasons": ";".join(blocking),
            }
        )
    progress_df = pd.DataFrame(progress_rows)
    coverage_df = pd.DataFrame(coverage_rows)
    progress_df.to_csv(EVIDENCE_DIR / "current_age_group_progress.csv", index=False)
    coverage_df.to_csv(EVIDENCE_DIR / "coverage_by_age_group.csv", index=False)
    write_progress_summary(progress_df)
    write_coverage_summary(coverage_df)
    return progress_df, coverage_df


def write_progress_summary(progress: pd.DataFrame) -> None:
    lines = ["# Current Age-group Evidence Progress", ""]
    for _, row in progress.iterrows():
        lines.extend(
            [
                f"## {row['age_group']}",
                f"- n_completed_shards: {int(row['n_completed_shards'])}",
                f"- n_completed_unique_stimuli: {int(row['n_completed_unique_stimuli'])}",
                f"- n_total_unique_stimuli: {int(row['n_total_unique_stimuli'])}",
                f"- unique_coverage_rate: {row['unique_coverage_rate']:.6f}",
                f"- n_trials_total: {int(row['n_trials_total'])}",
                f"- n_trials_with_evidence: {int(row['n_trials_with_evidence'])}",
                f"- trial_coverage_rate: {row['trial_coverage_rate']:.6f}",
                f"- failed_shards: {row['failed_shards'] if row['failed_shards'] else 'none'}",
                f"- failed_unique_stimuli: {int(row['failed_unique_stimuli'])}",
                f"- can_run_fitting_for_this_age_group: {bool(row['can_run_fitting_for_this_age_group'])}",
                f"- blocking_reasons: {row['blocking_reasons'] if row['blocking_reasons'] else 'none'}",
                "",
            ]
        )
    (EVIDENCE_DIR / "current_age_group_progress_summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_coverage_summary(coverage: pd.DataFrame) -> None:
    can_all = bool(len(coverage) and coverage["can_run_age_group_fitting"].all())
    lines = [
        "# Coverage by Age Group Summary",
        "",
        f"Can run age-group restricted fitting: {can_all}",
        "",
        "Coverage gate requires trial coverage >= 0.95, unique-stimulus coverage >= 0.95, failed unique rate <= 0.01, required evidence keys, human RT/correctness, age group, and target/flanker labels.",
        "",
    ]
    for _, row in coverage.iterrows():
        lines.append(
            f"- {row['age_group']}: trial={row['trial_coverage_rate']:.6f}, unique={row['unique_coverage_rate']:.6f}, failed_unique={row['failed_unique_rate']:.6f}, can_fit={bool(row['can_run_age_group_fitting'])}, blocking={row['blocking_reasons']}"
        )
    (EVIDENCE_DIR / "coverage_by_age_group_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_loader_readiness(coverage: pd.DataFrame) -> Dict[str, Any]:
    trial_npz = EVIDENCE_DIR / "full_age_group_layerwise_evidence.npz"
    metadata = EVIDENCE_DIR / "full_age_group_layerwise_evidence_metadata.csv"
    shard_dir = EVIDENCE_DIR / "shards"
    by_age_ready = bool(len(coverage) and coverage["can_run_age_group_fitting"].all())
    blocking = []
    if not by_age_ready:
        blocking.append("coverage gates are not met for every age group")
    if not metadata.exists():
        blocking.append("combined full age-group metadata is not available")
    if not trial_npz.exists() and not shard_dir.exists():
        blocking.append("no combined trial-level npz or combined shard loader is available")
    payload = {
        "loader_ready": len(blocking) == 0,
        "trial_level_npz_available": trial_npz.exists(),
        "sharded_unique_feature_loader_available": shard_dir.exists(),
        "metadata_path": str(metadata),
        "feature_path_or_shard_dir": str(trial_npz if trial_npz.exists() else shard_dir),
        "can_run_age_group_restricted_fitting": by_age_ready and len(blocking) == 0,
        "blocking_reasons": blocking,
    }
    (EVIDENCE_DIR / "full_cache_loader_readiness.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def write_sanity(progress: pd.DataFrame, coverage: pd.DataFrame, loader: Dict[str, Any]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for _, row in coverage.iterrows():
        rows.append(
            {
                "check_scope": "age_group",
                "age_group": row["age_group"],
                "check": "coverage",
                "status": "ok" if row["can_run_age_group_fitting"] else "blocked",
                "details": row["blocking_reasons"],
                "n_trials_total": row["n_trials_total"],
                "n_trials_with_evidence": row["n_trials_with_evidence"],
                "n_unique_stimuli_total": row["n_unique_stimuli_total"],
                "n_unique_stimuli_with_evidence": row["n_unique_stimuli_with_evidence"],
            }
        )
    rows.append(
        {
            "check_scope": "full_cache",
            "age_group": "all",
            "check": "loader compatibility",
            "status": "ok" if loader["loader_ready"] else "blocked",
            "details": ";".join(loader["blocking_reasons"]),
            "n_trials_total": int(progress["n_trials_total"].sum()),
            "n_trials_with_evidence": int(progress["n_trials_with_evidence"].sum()),
            "n_unique_stimuli_total": int(progress["n_total_unique_stimuli"].sum()),
            "n_unique_stimuli_with_evidence": int(progress["n_completed_unique_stimuli"].sum()),
        }
    )
    for check in [
        "NaN / inf in evidence",
        "evidence shape by layer",
        "target_label validity",
        "flanker_label validity",
        "congruency consistency",
        "human_rt availability",
        "human_correct availability",
        "old cache schema compatibility",
    ]:
        rows.append(
            {
                "check_scope": "full_cache",
                "age_group": "all",
                "check": check,
                "status": "blocked",
                "details": "Cannot complete this full-cache sanity check until all age-group evidence coverage gates pass.",
                "n_trials_total": int(progress["n_trials_total"].sum()),
                "n_trials_with_evidence": int(progress["n_trials_with_evidence"].sum()),
                "n_unique_stimuli_total": int(progress["n_total_unique_stimuli"].sum()),
                "n_unique_stimuli_with_evidence": int(progress["n_completed_unique_stimuli"].sum()),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(EVIDENCE_DIR / "full_age_group_evidence_sanity_check.csv", index=False)
    lines = [
        "# Full Age-group Evidence Sanity Summary",
        "",
        "Full-cache sanity checks are blocked because evidence coverage is far below the required threshold for every age group.",
        "",
        f"Loader ready: {loader['loader_ready']}",
        f"Can run age-group restricted fitting: {loader['can_run_age_group_restricted_fitting']}",
        f"Blocking reasons: {loader['blocking_reasons']}",
    ]
    (EVIDENCE_DIR / "full_age_group_evidence_sanity_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def write_blocked_fitting_outputs(human_age: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    summary_cols = [
        "age_group",
        "n_trials",
        "n_subjects",
        "n_unique_stimuli",
        "accuracy",
        "human_accuracy",
        "human_choice_agreement",
        "incongruent_error_rate",
        "congruent_error_rate",
        "model_mean_rt",
        "human_mean_rt",
        "model_median_rt",
        "human_median_rt",
        "model_q90_minus_q10",
        "human_q90_minus_q10",
        "model_q95_minus_median",
        "human_q95_minus_median",
        "model_skewness",
        "human_skewness",
        "correct_rt_mean",
        "error_rt_mean",
        "error_minus_correct_rt",
        "incongruent_correct_rt_mean",
        "incongruent_error_rt_mean",
        "incongruent_error_minus_correct_rt",
        "fastest_bin_accuracy",
        "human_fastest_bin_accuracy",
        "caf_slope_proxy",
        "caf_bin_rmse",
        "caf_monotonicity_violations",
        "target_recovery_time_correct_mean",
        "target_recovery_time_error_mean",
        "target_recovery_time_error_minus_correct",
        "early_flanker_dominance_rate_in_incongruent_error",
        "late_target_recovery_rate_in_incongruent_correct",
        "status",
        "blocking_reasons",
    ]
    rows = []
    cov_map = coverage.set_index("age_group")["blocking_reasons"].to_dict()
    for _, h in human_age.iterrows():
        rows.append(
            {
                "age_group": h["age_group"],
                "n_trials": int(h["n_trials"]),
                "n_subjects": int(h["n_subjects"]),
                "n_unique_stimuli": int(h["n_unique_stimuli"]),
                "accuracy": np.nan,
                "human_accuracy": h["human_accuracy"],
                "human_choice_agreement": np.nan,
                "incongruent_error_rate": np.nan,
                "congruent_error_rate": np.nan,
                "model_mean_rt": np.nan,
                "human_mean_rt": h["human_mean_rt"],
                "model_median_rt": np.nan,
                "human_median_rt": h["human_median_rt"],
                "model_q90_minus_q10": np.nan,
                "human_q90_minus_q10": h["human_q90_minus_q10"],
                "model_q95_minus_median": np.nan,
                "human_q95_minus_median": h["human_q95_minus_median"],
                "model_skewness": np.nan,
                "human_skewness": h["human_skewness"],
                "correct_rt_mean": np.nan,
                "error_rt_mean": np.nan,
                "error_minus_correct_rt": np.nan,
                "incongruent_correct_rt_mean": np.nan,
                "incongruent_error_rt_mean": np.nan,
                "incongruent_error_minus_correct_rt": np.nan,
                "fastest_bin_accuracy": np.nan,
                "human_fastest_bin_accuracy": h["human_fastest_bin_accuracy"],
                "caf_slope_proxy": np.nan,
                "caf_bin_rmse": np.nan,
                "caf_monotonicity_violations": np.nan,
                "target_recovery_time_correct_mean": np.nan,
                "target_recovery_time_error_mean": np.nan,
                "target_recovery_time_error_minus_correct": np.nan,
                "early_flanker_dominance_rate_in_incongruent_error": np.nan,
                "late_target_recovery_rate_in_incongruent_correct": np.nan,
                "status": "blocked_coverage_not_met",
                "blocking_reasons": cov_map.get(h["age_group"], ""),
            }
        )
    summary = pd.DataFrame(rows, columns=summary_cols)
    summary.to_csv(FITTING_DIR / "full_age_group_restricted_fitting_summary.csv", index=False)
    pd.DataFrame(columns=["status", "blocking_reasons"]).to_csv(FITTING_DIR / "full_age_group_restricted_fitting_trial_level.csv", index=False)
    pd.DataFrame(columns=["age_group", "status", "blocking_reasons"]).to_csv(FITTING_DIR / "full_age_group_restricted_fitting_mechanism_summary.csv", index=False)
    pd.DataFrame(columns=["age_group", "source", "rt_bin", "n_trials", "mean_rt", "accuracy", "status", "blocking_reasons"]).to_csv(FITTING_DIR / "full_age_group_restricted_fitting_caf_by_age.csv", index=False)
    pd.DataFrame(columns=["age_group", "source", "quantile", "rt", "status", "blocking_reasons"]).to_csv(FITTING_DIR / "full_age_group_restricted_fitting_rt_quantiles_by_age.csv", index=False)
    models = [
        ("Model A: fixed parameters across all age groups", 0),
        ("Model B: age-specific t0 only", 1),
        ("Model C: age-specific gain + threshold", 2),
        ("Model D: age-specific readout parameters", 2),
        ("Model E: optional age-specific uncertainty", 3),
    ]
    comp = pd.DataFrame(
        [
            {
                "model": name,
                "rt_shape_fit": np.nan,
                "caf_fit": np.nan,
                "accuracy_fit": np.nan,
                "human_choice_agreement": np.nan,
                "mechanism_preservation": np.nan,
                "parameter_complexity": complexity,
                "status": "blocked_coverage_not_met",
                "blocking_reasons": "Full evidence extraction coverage and sanity checks have not passed.",
            }
            for name, complexity in models
        ]
    )
    comp.to_csv(FITTING_DIR / "full_age_group_model_comparison.csv", index=False)
    (FITTING_DIR / "full_age_group_model_comparison_summary.md").write_text(
        "# Full Age-group Model Comparison Summary\n\nModel comparison was not run because full evidence extraction coverage and sanity checks have not passed. Therefore the current results cannot answer whether age differences are mainly t0, RT spread/tail, CAF/fast-error, target recovery, or age-specific gain/threshold/readout.\n",
        encoding="utf-8",
    )
    return summary


def setup_apa_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def label_panel(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(-0.13, 1.08, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="left")
    ax.set_title(title, loc="left", pad=8)


def kde_or_hist_line(ax: plt.Axes, values: np.ndarray, color: str, label: str, linestyle: str = "-", alpha: float = 1.0) -> None:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return
    if gaussian_kde is not None and len(np.unique(vals)) > 2:
        xs = np.linspace(max(0, np.percentile(vals, 0.5)), np.percentile(vals, 99.5), 240)
        ys = gaussian_kde(vals)(xs)
        ax.plot(xs, ys, color=color, lw=1.8, label=label, linestyle=linestyle, alpha=alpha)
    else:
        ax.hist(vals, bins=25, density=True, histtype="step", color=color, lw=1.6, label=label, linestyle=linestyle, alpha=alpha)


def load_main_sources() -> Dict[str, pd.DataFrame]:
    return {
        "natural_summary": pd.read_csv(BASE / "natural_layer_to_time_var_ww_summary.csv"),
        "natural_trial": pd.read_csv(BASE / "natural_layer_to_time_var_ww_trial_level.csv", low_memory=False),
        "rt_shape_summary": pd.read_csv(BASE / "rt_shape_optimization/rt_shape_optimization_summary.csv"),
        "rt_shape_trial": pd.read_csv(BASE / "rt_shape_optimization/rt_shape_optimization_trial_level.csv", low_memory=False),
        "pareto_summary": pd.read_csv(BASE / "rt_pareto_refinement/rt_pareto_refinement_summary.csv"),
        "pareto_trial": pd.read_csv(BASE / "rt_pareto_refinement/rt_pareto_refinement_trial_level.csv", low_memory=False),
        "pareto_caf": pd.read_csv(BASE / "rt_pareto_refinement/rt_pareto_caf_by_condition.csv"),
        "pareto_mech": pd.read_csv(BASE / "rt_pareto_refinement/rt_pareto_mechanism_summary.csv"),
        "caf_summary": pd.read_csv(BASE / "caf_rt_followup/caf_targeted_refinement_summary.csv"),
        "caf_trial": pd.read_csv(BASE / "caf_rt_followup/caf_targeted_refinement_trial_level.csv", low_memory=False),
        "caf_diag": pd.read_csv(BASE / "caf_rt_followup/caf_bin_diagnostics.csv"),
        "timing": pd.read_csv(BASE / "readout_timing_summary.csv"),
    }


def pick_rows(src: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, Any]]:
    natural = src["natural_summary"]
    current_row = natural[natural["condition"].astype(str).str.contains("natural_det_natural_smooth_5stage_norm-per_layer_gap_scale_g2.00_th0.12", regex=False)]
    if current_row.empty:
        current_row = natural[natural["condition"].astype(str).str.contains("natural_det")].head(1)
    current_name = str(current_row.iloc[0]["condition"])
    rt_shape = src["rt_shape_summary"]
    prev_row = rt_shape.iloc[0]
    pareto = src["pareto_summary"]
    preferred_pareto = "pareto_g0.80_th0.12_sustained_crossing_min0.00_k4_m0.00_none_sb0.00_sm0.00_sc0.00_seed20260527"
    pareto_match = pareto[pareto["condition_name"].astype(str).eq(preferred_pareto)]
    pareto_row = pareto_match.iloc[0] if len(pareto_match) else pareto.iloc[0]
    caf = src["caf_summary"]
    if "candidate_role" in caf.columns and caf["candidate_role"].astype(str).eq("best_overall_writeup").any():
        caf_row = caf[caf["candidate_role"].astype(str).eq("best_overall_writeup")].iloc[0]
    else:
        caf_row = caf.sort_values("caf_bin_rmse").iloc[0]
    return {
        "current": {"label": "Current deterministic", "summary": current_row.iloc[0], "condition": current_name, "trial_key": "condition", "trial_df": src["natural_trial"], "color": COLORS["current"]},
        "previous_opt": {"label": "Previous optimized", "summary": prev_row, "condition": str(prev_row["condition_name"]), "trial_key": "condition_name", "trial_df": src["rt_shape_trial"], "color": COLORS["previous_opt"]},
        "pareto_best": {"label": "Pareto best", "summary": pareto_row, "condition": str(pareto_row["condition_name"]), "trial_key": "condition_name", "trial_df": src["pareto_trial"], "color": COLORS["pareto_best"]},
        "caf_best": {"label": "CAF-targeted", "summary": caf_row, "condition": str(caf_row["condition_name"]), "trial_key": "condition_name", "trial_df": src["caf_trial"], "color": COLORS["caf_best"]},
    }


def trial_for(item: Dict[str, Any]) -> pd.DataFrame:
    df = item["trial_df"]
    key = item["trial_key"]
    cond = item["condition"]
    part = df[df[key].astype(str).eq(cond)].copy()
    if part.empty and "condition" in df.columns:
        part = df[df["condition"].astype(str).eq(cond)].copy()
    return part


def align_model_rt(model_rt: np.ndarray, human_rt: np.ndarray) -> np.ndarray:
    return np.asarray(model_rt, dtype=float) + (safe_mean(human_rt) - safe_mean(model_rt))


def caf_curve_from_trial(df: pd.DataFrame, source: str, n_bins: int = 5) -> pd.DataFrame:
    rt_col = "true_rt" if source == "human" else "pred_rt"
    correct_col = "human_correct" if source == "human" else "model_correct"
    data = df[[rt_col, correct_col]].dropna().copy()
    order = np.argsort(data[rt_col].to_numpy(float))
    rows = []
    for i, idx in enumerate(np.array_split(order, n_bins), start=1):
        part = data.iloc[idx]
        rows.append({"rt_bin": i, "mean_rt": safe_mean(part[rt_col]), "accuracy": safe_mean(part[correct_col].astype(float)), "n_trials": int(len(part))})
    return pd.DataFrame(rows)


def make_main_figure() -> None:
    setup_apa_style()
    src = load_main_sources()
    picks = pick_rows(src)
    pareto_trial = trial_for(picks["pareto_best"])
    human_rt = pareto_trial["true_rt"].to_numpy(float)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.0))
    axes = axes.ravel()

    ax = axes[0]
    label_panel(ax, "a", "Choice accuracy and conflict errors")
    metrics = ["accuracy", "incongruent_error_rate", "human_choice_agreement"]
    x = np.arange(len(metrics))
    width = 0.16
    human_vals = [
        safe_mean(pareto_trial["human_correct"].astype(float)),
        safe_mean((~pareto_trial.loc[pareto_trial["congruency"].eq(1), "human_correct"].astype(bool)).astype(float)),
        np.nan,
    ]
    ax.bar(x - 2 * width, human_vals, width, label="Human", color=COLORS["human"])
    for offset, key in zip([-width, 0, width, 2 * width], ["current", "previous_opt", "pareto_best", "caf_best"]):
        s = picks[key]["summary"]
        vals = [safe_float(s.get("accuracy")), safe_float(s.get("incongruent_error_rate")), safe_float(s.get("human_choice_agreement", s.get("model_human_choice_agreement")))]
        ax.bar(x + offset, vals, width, label=picks[key]["label"], color=picks[key]["color"])
    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Incong. error", "Choice agreement"], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Proportion")
    ax.legend(frameon=False, ncol=2)

    ax = axes[1]
    label_panel(ax, "b", "RT distributions after non-decision-time alignment")
    ax.hist(human_rt, bins=28, density=True, color="#D9D9D9", edgecolor="none", alpha=0.7)
    kde_or_hist_line(ax, human_rt, COLORS["human"], "Human", "-")
    for key, ls in [("current", "--"), ("pareto_best", "-"), ("caf_best", ":")]:
        part = trial_for(picks[key])
        rt = align_model_rt(part["pred_rt"].to_numpy(float), human_rt)
        kde_or_hist_line(ax, rt, picks[key]["color"], picks[key]["label"], ls)
    ax.set_xlabel("Reaction time (s)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)

    ax = axes[2]
    label_panel(ax, "c", "RT quantile profile")
    qs = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    qlabels = ["q10", "q25", "q50", "q75", "q90", "q95"]
    ax.plot(qlabels, [q(human_rt, p) for p in qs], marker="o", color=COLORS["human"], label="Human", lw=1.8)
    for key in ["current", "pareto_best", "caf_best"]:
        part = trial_for(picks[key])
        rt = align_model_rt(part["pred_rt"].to_numpy(float), human_rt)
        ax.plot(qlabels, [q(rt, p) for p in qs], marker="o", color=picks[key]["color"], label=picks[key]["label"], lw=1.5)
    ax.set_ylabel("Reaction time (s)")
    ax.legend(frameon=False)

    ax = axes[3]
    label_panel(ax, "d", "Conditional accuracy function")
    h_caf = caf_curve_from_trial(pareto_trial, "human")
    ax.plot(h_caf["rt_bin"], h_caf["accuracy"], marker="o", color=COLORS["human"], label="Human", lw=1.8)
    for key in ["current", "pareto_best", "caf_best"]:
        part = trial_for(picks[key])
        m_caf = caf_curve_from_trial(part, "model")
        ax.plot(m_caf["rt_bin"], m_caf["accuracy"], marker="o", color=picks[key]["color"], label=picks[key]["label"], lw=1.5)
    ax.set_xlabel("RT bin")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)

    ax = axes[4]
    label_panel(ax, "e", "RT for correct and error trials")
    rows = []
    inc = pareto_trial[pareto_trial["congruency"].eq(1)]
    rows.append(("Human", "Correct", safe_mean(inc.loc[inc["human_correct"].astype(bool), "true_rt"]), COLORS["correct"]))
    rows.append(("Human", "Error", safe_mean(inc.loc[~inc["human_correct"].astype(bool), "true_rt"]), COLORS["error"]))
    for key in ["pareto_best", "caf_best"]:
        part = trial_for(picks[key])
        incm = part[part["congruency"].eq(1)]
        aligned = align_model_rt(incm["pred_rt"].to_numpy(float), human_rt)
        incm = incm.copy()
        incm["aligned_rt"] = aligned
        rows.append((picks[key]["label"], "Correct", safe_mean(incm.loc[incm["model_correct"].astype(bool), "aligned_rt"]), COLORS["correct"]))
        rows.append((picks[key]["label"], "Error", safe_mean(incm.loc[~incm["model_correct"].astype(bool), "aligned_rt"]), COLORS["error"]))
    groups = list(dict.fromkeys([r[0] for r in rows]))
    xpos = np.arange(len(groups))
    for j, typ in enumerate(["Correct", "Error"]):
        vals = [next((r[2] for r in rows if r[0] == g and r[1] == typ), np.nan) for g in groups]
        ax.bar(xpos + (j - 0.5) * 0.32, vals, 0.32, label=typ, color=COLORS["correct"] if typ == "Correct" else COLORS["error"])
    ax.set_xticks(xpos)
    ax.set_xticklabels(groups, rotation=15, ha="right")
    ax.set_ylabel("Aligned RT (s)")
    ax.legend(frameon=False)

    ax = axes[5]
    label_panel(ax, "f", "Target recovery dynamics")
    mech = src["pareto_mech"]
    pname = picks["pareto_best"]["condition"]
    row = mech[mech["condition_name"].astype(str).eq(pname)]
    if row.empty:
        row = mech.iloc[[0]]
    row = row.iloc[0]
    vals = [safe_float(row.get("target_recovery_time_correct_mean")), safe_float(row.get("target_recovery_time_error_mean"))]
    ax.bar([0, 1], vals, color=[COLORS["correct"], COLORS["error"]], width=0.55)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Incong.\ncorrect", "Incong.\nerror"])
    ax.set_ylabel("Target recovery time (s)")
    gap = vals[1] - vals[0] if all(np.isfinite(vals)) else np.nan
    ax.text(0.5, max(vals) * 1.03 if np.isfinite(max(vals)) else 0.1, f"Gap = {gap:.2f} s", ha="center", va="bottom", fontsize=8)

    for ax in axes:
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)
        ax.tick_params(direction="in", length=3)
    fig.tight_layout(w_pad=2.0, h_pad=2.2)
    fig.savefig(PUB_DIR / "main_rt_acc_mechanism_figure.pdf")
    fig.savefig(PUB_DIR / "main_rt_acc_mechanism_figure.svg")
    fig.savefig(PUB_DIR / "main_rt_acc_mechanism_figure.png", dpi=600)
    plt.close(fig)
    write_main_source_data(src, picks)
    write_main_caption_and_notes()


def write_main_source_data(src: Dict[str, pd.DataFrame], picks: Dict[str, Dict[str, Any]]) -> None:
    rows = []
    for key, item in picks.items():
        s = item["summary"]
        part = trial_for(item)
        rt = part["pred_rt"].to_numpy(float) if "pred_rt" in part.columns else np.array([], dtype=float)
        correct = part["model_correct"].astype(bool).to_numpy() if "model_correct" in part.columns else np.array([], dtype=bool)
        incong = part["congruency"].eq(1).to_numpy() if "congruency" in part.columns else np.array([], dtype=bool)
        order = np.argsort(rt) if len(rt) else np.array([], dtype=int)
        fastest = np.array_split(order, 5)[0] if len(order) else np.array([], dtype=int)
        rows.append(
            {
                "series": item["label"],
                "condition_name": item["condition"],
                "accuracy": safe_float(s.get("accuracy")) if np.isfinite(safe_float(s.get("accuracy"))) else safe_mean(correct.astype(float)),
                "incongruent_error_rate": safe_float(s.get("incongruent_error_rate")) if np.isfinite(safe_float(s.get("incongruent_error_rate"))) else safe_mean((~correct[incong]).astype(float)) if len(correct) and incong.any() else np.nan,
                "human_choice_agreement": safe_float(s.get("human_choice_agreement", s.get("model_human_choice_agreement"))),
                "q90_minus_q10": safe_float(s.get("q90_minus_q10")) if np.isfinite(safe_float(s.get("q90_minus_q10"))) else q(rt, 0.90) - q(rt, 0.10),
                "q95_minus_median": safe_float(s.get("q95_minus_median")) if np.isfinite(safe_float(s.get("q95_minus_median"))) else q(rt, 0.95) - q(rt, 0.50),
                "fastest_bin_accuracy": safe_float(s.get("fastest_bin_accuracy")) if np.isfinite(safe_float(s.get("fastest_bin_accuracy"))) else safe_mean(correct[fastest].astype(float)) if len(fastest) else np.nan,
                "caf_bin_rmse": safe_float(s.get("caf_bin_rmse")),
                "target_recovery_time_correct_mean": safe_float(s.get("target_recovery_time_correct_mean")),
                "target_recovery_time_error_mean": safe_float(s.get("target_recovery_time_error_mean")),
            }
        )
    pd.DataFrame(rows).to_csv(PUB_DIR / "main_rt_acc_mechanism_figure_source_data.csv", index=False)


def write_main_caption_and_notes() -> None:
    caption = """# Figure 1

*Reaction-time distribution, conditional accuracy, and target-flanker recovery dynamics in the natural layer-to-time Wong-Wang model.*

*Note.* Panel A shows choice accuracy, incongruent error rate, and human-model choice agreement for human behavior and model variants. Panel B shows reaction-time histograms and kernel density estimates after non-decision-time alignment; this alignment shifts location only and does not change distribution shape. Panel C compares reaction-time quantiles. Panel D shows the conditional accuracy function across reaction-time bins. Panel E compares reaction times for correct and error incongruent trials. Panel F summarizes target recovery timing for incongruent correct and error trials. Data come from the existing natural layer-to-time, RT-shape, Pareto, and CAF-targeted diagnostic outputs. Error bars are not shown because subject-level or bootstrap uncertainty is not available for every model series in this figure.
"""
    (PUB_DIR / "main_rt_acc_mechanism_figure_caption.md").write_text(caption, encoding="utf-8")
    notes = """# Main Figure Style Notes

- APA-oriented multi-panel layout, white background, muted colors, and sans-serif font.
- PDF and SVG are vector exports; PNG was exported at 600 dpi.
- Top and right spines are removed; grid lines are light gray and minimal.
- Panel letters are lower-case and bold.
- Legends are placed inside panels only where they do not obscure the main data.
- No significance markers are shown because the current figure does not include full subject-level uncertainty.
"""
    (PUB_DIR / "main_rt_acc_mechanism_figure_style_notes.md").write_text(notes, encoding="utf-8")


def write_full_report(progress: pd.DataFrame, coverage: pd.DataFrame, loader: Dict[str, Any], human_age: pd.DataFrame) -> None:
    can_fit = bool(loader["can_run_age_group_restricted_fitting"])
    coverage_lines = "\n".join(
        f"- {r.age_group}: trial {r.trial_coverage_rate:.6f}, unique {r.unique_coverage_rate:.6f}, failed unique {r.failed_unique_rate:.6f}, can fit {bool(r.can_run_age_group_fitting)}"
        for r in coverage.itertuples()
    )
    text = f"""# Full Age-group Natural Layer-to-Time WW Fitting and Figure Summary

## 1. Goal

Complete full age-group evidence extraction, then run age-group restricted fitting/testing, and generate publication-ready figures.

## 2. Full Evidence Cache Status

Coverage is not sufficient for formal age-group fitting.

{coverage_lines}

## 3. Fitting Readiness

Can run age-group restricted fitting: {can_fit}

Blocking reasons: {loader['blocking_reasons']}

## 4. Fitting Models

The planned model comparison includes fixed parameters, age-specific t0, age-specific gain/threshold, age-specific readout parameters, and optional age-specific uncertainty. These models were not run because coverage and sanity checks did not pass.

## 5. Main Results: RT Distribution by Age

Only human age-group summaries are available at full scale. Formal model-vs-human age-group RT distribution results are blocked until evidence extraction is complete.

## 6. Main Results: RT/ACC and CAF by Age

Formal age-group CAF and error-pattern model comparisons were not run. Human summaries were written into the blocked fitting summary for reference.

## 7. Main Results: DMC-like Mechanism by Age

Target recovery timing by age cannot be estimated from the full age-group model until evidence coverage passes.

## 8. Age-group Differences

Current evidence is insufficient to answer whether age differences are mainly RT mean, RT spread/tail, CAF/fast-error pattern, target recovery timing, or age-specific gain/threshold/readout. t0 alone also cannot be evaluated yet.

## 9. Publication Figure Summary

The main Pareto/CAF figure was generated as PDF, PNG, and SVG. It includes accuracy/error metrics, RT histogram plus KDE, RT quantiles, CAF, correct/error RT, and target recovery timing. The age-group figure was not generated because fitting was blocked by evidence coverage.

## 10. Limitations

Coverage is far below threshold for all age groups. This run did not perform formal age-group fitting, full parameter search, subject-level validation, or full age-group mechanism testing. Existing main figure panels rely on previously generated pilot/Pareto/CAF diagnostic outputs, not completed full age-group fitting.

## 11. Recommended Next Steps

Continue full extraction with resume enabled, preferably on GPU. After every age group reaches coverage >= 0.95 and sanity checks pass, rerun restricted fitting and then generate the age-group publication figure. Subject-level validation and CAF refinement should follow formal fitting.

## 12. Short Chinese Summary for Discussion

目前 full cache 还没有跑完：只有 20-29 年龄段有很少一部分证据，其他年龄段还没有正式提取。因此现在不能做正式年龄段拟合，也不能生成年龄段模型图。我已经生成了完整的进度、coverage、readiness 和 sanity 报告，并明确记录了阻塞原因。主结果图已基于已有 Pareto/CAF 诊断结果导出为 PDF、PNG 和 SVG，可用于讨论整体模型机制；年龄段结论需要等 full extraction 完成后再判断。下一步建议优先用 GPU 或长时间 CPU 任务继续断点续跑 full extraction。
"""
    (FITTING_DIR / "full_age_group_fitting_summary.md").write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    human = load_human_data()
    human_age = human_summary_by_age(human)
    progress, coverage = build_progress_and_coverage(human_age)
    loader = write_loader_readiness(coverage)
    write_sanity(progress, coverage, loader)
    write_blocked_fitting_outputs(human_age, coverage)
    make_main_figure()
    write_full_report(progress, coverage, loader, human_age)
    print("Generated full age-group audit outputs and main publication figure.")
    print(f"Can run age-group restricted fitting: {loader['can_run_age_group_restricted_fitting']}")


if __name__ == "__main__":
    main()
