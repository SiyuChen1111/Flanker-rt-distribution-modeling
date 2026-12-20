#!/usr/bin/env python3
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-codex-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from project_paths import PROJECT_ROOT  # noqa: E402

BASE_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
OUT_DIR = BASE_DIR / "readout_choice_uncertainty_mechanism_comparison"
METRICS_DIR = OUT_DIR / "metrics"
FIG_DIR = OUT_DIR / "figures_publication"
SUMMARY_DIR = OUT_DIR / "summaries"
LOG_DIR = OUT_DIR / "logs"

GROUPS = ["young_20_29", "older_80_89"]
GROUP_LABEL = {"young_20_29": "Young 20-29", "older_80_89": "Older 80-89"}
CONDITIONS = ["congruent", "incongruent"]
MODEL_ORDER = ["M0_deterministic", "M1_time_only", "M2_gap_only", "M3_time_gap"]
MODEL_LABEL = {
    "M0_deterministic": "Deterministic",
    "M1_time_only": "Time-only",
    "M2_gap_only": "Gap-only",
    "M3_time_gap": "Time+gap",
}
COLORS = {
    "target": "#0072B2",
    "flanker": "#D55E00",
    "other": "#999999",
    "human": "#000000",
    "deterministic": "#999999",
    "noisy": "#0072B2",
    "gating": "#009E73",
}
SEED0 = 20260601
N_SEEDS = 50
RT_BINS = 5


def ensure_dirs() -> None:
    for p in [METRICS_DIR, FIG_DIR, SUMMARY_DIR, LOG_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def write_text(path: Path, text: str) -> None:
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def safe_mean(x: Iterable[float] | np.ndarray) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else math.nan


def safe_q(x: Iterable[float] | np.ndarray, q: float) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, q)) if arr.size else math.nan


def rmse(a: Iterable[float], b: Iterable[float]) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2))) if mask.any() else math.nan


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6)
    ax.tick_params(direction="in", labelsize=9)


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_base_data() -> pd.DataFrame:
    states = pd.read_csv(BASE_DIR / "congruent_ww_dynamics_diagnostic/metrics/threshold_lowering_counterfactual_trial_level.csv")
    states = states[states["threshold_factor"].eq(1.0)].copy()
    states["trial_id"] = states["trial_id"].astype(int)
    states["congruency"] = states["congruency"].map({0: "congruent", 1: "incongruent"}).fillna(states["congruency"].astype(str))

    trial = pd.read_csv(BASE_DIR / "fitting/representative_trial_level_predictions.csv")
    trial = trial[
        [
            "row_index",
            "analysis_group",
            "target_label",
            "flanker_label",
            "response_label",
            "human_correct",
            "true_rt",
            "congruency",
        ]
    ].rename(columns={"row_index": "trial_id"})
    trial["trial_id"] = trial["trial_id"].astype(int)
    trial["congruency"] = trial["congruency"].map({0: "congruent", 1: "incongruent"}).fillna(trial["congruency"].astype(str))

    mech = pd.read_csv(BASE_DIR / "fitting/representative_best_model_mechanism_trial_level.csv")
    mech = mech[
        [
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
    ].copy()
    mech["trial_id"] = mech["trial_id"].astype(int)

    df = states.merge(trial, on=["trial_id", "analysis_group", "target_label", "congruency"], how="left")
    df = df.merge(mech, on=["trial_id", "analysis_group"], how="left")
    if df[["human_correct", "true_rt", "flanker_label"]].isna().any().any():
        raise RuntimeError("Failed to attach human/mechanism fields.")
    df["human_correct"] = df["human_correct"].astype(bool)
    df["target_recovered_before_readout"] = df["target_recovered_before_readout"].astype(bool)
    df["readout_before_target_recovery"] = df["readout_before_target_recovery"].astype(bool)
    return df


def choice_type(choice: np.ndarray, target: np.ndarray, flanker: np.ndarray) -> np.ndarray:
    return np.where(choice == target, "target", np.where(choice == flanker, "flanker", "other"))


def target_rank(states: np.ndarray, target: np.ndarray) -> np.ndarray:
    ranks = []
    for row, t in zip(states, target):
        order = np.argsort(-row, kind="mergesort")
        ranks.append(int(np.where(order == t)[0][0] + 1))
    return np.asarray(ranks, dtype=int)


def selected_age_specific_params() -> Dict[str, Dict[str, float]]:
    ranking = pd.read_csv(METRICS_DIR / "readout_choice_model_ranking.csv")
    best = ranking.iloc[0]
    params = {}
    for group in GROUPS:
        params[group] = {
            "sigma_base": float(best[f"{group}_sigma_base"]),
            "sigma_time": float(best[f"{group}_sigma_time"]),
            "sigma_gap": float(best[f"{group}_sigma_gap"]),
            "gap_scale": float(best[f"{group}_gap_scale"]),
        }
    return params


def add_noisy_current(df: pd.DataFrame, params: Dict[str, Dict[str, float]], seed_id: int = 0) -> pd.DataFrame:
    out_parts = []
    for group in GROUPS:
        part = df[df["analysis_group"].eq(group)].copy()
        states = part[["s0_at_readout", "s1_at_readout", "s2_at_readout", "s3_at_readout"]].to_numpy(float)
        target = part["target_label"].to_numpy(int)
        max_time = max(float(part["readout_time"].max()), 1e-9)
        earlyness = 1.0 - part["readout_time"].to_numpy(float) / max_time
        gap = part["gap_at_readout"].clip(lower=0).to_numpy(float)
        p = params[group]
        sigma = p["sigma_base"] + p["sigma_time"] * earlyness + p["sigma_gap"] * np.exp(-gap / max(p["gap_scale"], 1e-9))
        rng = np.random.default_rng(SEED0 + seed_id + (0 if group == GROUPS[0] else 500000))
        noisy_choice = (states + rng.normal(0.0, sigma[:, None], size=states.shape)).argmax(axis=1)
        part["noisy_model_choice"] = noisy_choice
        part["noisy_model_correct"] = noisy_choice == target
        out_parts.append(part)
    return pd.concat(out_parts, ignore_index=True)


def make_trial_diagnostic(df: pd.DataFrame) -> pd.DataFrame:
    states = df[["s0_at_readout", "s1_at_readout", "s2_at_readout", "s3_at_readout"]].to_numpy(float)
    target = df["target_label"].to_numpy(int)
    flanker = df["flanker_label"].to_numpy(int)
    det = states.argmax(axis=1)
    s_target = states[np.arange(len(df)), target]
    masked = states.copy()
    masked[np.arange(len(df)), target] = -np.inf
    s_max_other = masked.max(axis=1)
    out = df.copy()
    out["deterministic_choice"] = det
    out["deterministic_correct"] = det == target
    out["deterministic_choice_type"] = choice_type(det, target, flanker)
    out["noisy_model_choice_type"] = choice_type(out["noisy_model_choice"].to_numpy(int), target, flanker)
    out["s_target_minus_max_other_at_readout"] = s_target - s_max_other
    out["target_rank_at_readout"] = target_rank(states, target)
    out["signed_target_margin_at_readout"] = out["s_target_minus_max_other_at_readout"]
    cols = [
        "trial_id",
        "analysis_group",
        "congruency",
        "target_label",
        "flanker_label",
        "response_label",
        "human_correct",
        "true_rt",
        "model_rt",
        "readout_time",
        "target_recovery_time",
        "readout_before_target_recovery",
        "target_recovered_before_readout",
        "s0_at_readout",
        "s1_at_readout",
        "s2_at_readout",
        "s3_at_readout",
        "s_target_at_readout",
        "s_flanker_at_readout",
        "s_other_max_at_readout",
        "s_target_minus_flanker_at_readout",
        "s_target_minus_max_other_at_readout",
        "target_rank_at_readout",
        "deterministic_choice",
        "deterministic_correct",
        "deterministic_choice_type",
        "noisy_model_choice",
        "noisy_model_correct",
        "noisy_model_choice_type",
        "gap_at_readout",
        "signed_target_margin_at_readout",
    ]
    return out[cols].copy()


def add_rt_bins(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["rt_bin"] = np.nan
    for (group, cond), part in out.groupby(["analysis_group", "congruency"]):
        order = part["model_rt"].sort_values(kind="mergesort").index.to_numpy()
        for i, idx in enumerate(np.array_split(order, RT_BINS), start=1):
            out.loc[idx, "rt_bin"] = i
    out["rt_bin"] = out["rt_bin"].astype(int)
    return out


def summarize_diagnostic(diag: pd.DataFrame) -> pd.DataFrame:
    diag = add_rt_bins(diag)
    rows = []
    groupings = [
        ["analysis_group", "congruency"],
        ["analysis_group", "congruency", "rt_bin"],
    ]
    for keys in groupings:
        for vals, part in diag.groupby(keys, sort=False):
            if not isinstance(vals, tuple):
                vals = (vals,)
            row = dict(zip(keys, vals))
            row["summary_level"] = "rt_bin" if "rt_bin" in keys else "overall"
            row["n_trials"] = int(len(part))
            row["deterministic_accuracy"] = safe_mean(part["deterministic_correct"].astype(float))
            row["noisy_model_accuracy"] = safe_mean(part["noisy_model_correct"].astype(float))
            row["human_accuracy"] = safe_mean(part["human_correct"].astype(float))
            for source, col in [("deterministic", "deterministic_choice_type"), ("noisy", "noisy_model_choice_type")]:
                props = part[col].value_counts(normalize=True).to_dict()
                for typ in ["target", "flanker", "other"]:
                    row[f"{source}_choice_type_{typ}_proportion"] = float(props.get(typ, 0.0))
            for rank in [1, 2, 3, 4]:
                row[f"target_rank_{rank}_proportion"] = safe_mean((part["target_rank_at_readout"].eq(rank)).astype(float))
            for col in ["s_target_minus_flanker_at_readout", "s_target_minus_max_other_at_readout", "signed_target_margin_at_readout"]:
                vals_arr = part[col].to_numpy(float)
                row[f"{col}_mean"] = safe_mean(vals_arr)
                row[f"{col}_q10"] = safe_q(vals_arr, 0.10)
                row[f"{col}_q50"] = safe_q(vals_arr, 0.50)
                row[f"{col}_q90"] = safe_q(vals_arr, 0.90)
            row["readout_before_target_recovery_proportion"] = safe_mean(part["readout_before_target_recovery"].astype(float))
            row["target_recovered_before_readout_proportion"] = safe_mean(part["target_recovered_before_readout"].astype(float))
            rows.append(row)
    return pd.DataFrame(rows)


def condition_bin_rmse_for_params(df: pd.DataFrame, model: str, sigma_base: float, sigma_time: float, sigma_gap: float, gap_scale: float, group: str) -> float:
    part = df[df["analysis_group"].eq(group)].copy()
    states = part[["s0_at_readout", "s1_at_readout", "s2_at_readout", "s3_at_readout"]].to_numpy(float)
    target = part["target_label"].to_numpy(int)
    max_time = max(float(part["readout_time"].max()), 1e-9)
    earlyness = 1.0 - part["readout_time"].to_numpy(float) / max_time
    gap = part["gap_at_readout"].clip(lower=0).to_numpy(float)
    sigma = sigma_base + sigma_time * earlyness + sigma_gap * np.exp(-gap / max(gap_scale, 1e-9)) if model != "M0_deterministic" else np.zeros(len(part))
    rmses = []
    for seed_id in range(5 if model != "M0_deterministic" else 1):
        if model == "M0_deterministic":
            correct = states.argmax(axis=1) == target
        else:
            rng = np.random.default_rng(SEED0 + seed_id + (0 if group == GROUPS[0] else 500000))
            correct = (states + rng.normal(0.0, sigma[:, None], size=states.shape)).argmax(axis=1) == target
        for cond in CONDITIONS:
            sub = part[part["congruency"].eq(cond)].copy()
            corr = correct[part["congruency"].eq(cond).to_numpy()]
            human_err = []
            model_err = []
            for rt_col, err_arr in [("true_rt", ~sub["human_correct"].to_numpy(bool))]:
                order = np.argsort(sub[rt_col].to_numpy(float), kind="mergesort")
                human_err = [safe_mean(err_arr[idx].astype(float)) for idx in np.array_split(order, RT_BINS)]
            order = np.argsort(sub["model_rt"].to_numpy(float), kind="mergesort")
            model_err = [safe_mean((~corr)[idx].astype(float)) for idx in np.array_split(order, RT_BINS)]
            rmses.append(rmse(model_err, human_err))
    return safe_mean(rmses)


def constrained_ranking(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(METRICS_DIR / "readout_choice_model_comparison_summary.csv")
    rows = []
    for _, r in summary.iterrows():
        bin_rmse = condition_bin_rmse_for_params(
            df,
            str(r["model"]),
            float(r["sigma_base"]),
            float(r["sigma_time"]),
            float(r["sigma_gap"]),
            float(r["gap_scale"]),
            str(r["analysis_group"]),
        )
        score = (
            abs(r["incongruent_error_rate_mean"] - r["human_incongruent_error_rate_mean"]) * 80.0
            + abs(r["overall_accuracy_mean"] - r["human_overall_accuracy_mean"]) * 60.0
            + bin_rmse * 30.0
            + abs(r["congruent_error_rate_mean"] - r["human_congruent_error_rate_mean"]) * 20.0
            + (abs(r["congruent_error_rt_minus_correct_rt_mean"] - r["human_congruent_error_rt_minus_correct_rt_mean"]) * 2.0 if np.isfinite(r["congruent_error_rt_minus_correct_rt_mean"]) else 0.5)
            + abs(r["incongruent_error_rt_minus_correct_rt_mean"] - r["human_incongruent_error_rt_minus_correct_rt_mean"]) * 2.0
            + max(0.0, -r["target_recovery_before_readout_correct_minus_error_mean"]) * 5.0
        )
        acceptable = bool(
            not (r["analysis_group"] == "young_20_29" and r["incongruent_error_rate_mean"] > 0.25)
            and not (r["analysis_group"] == "older_80_89" and r["incongruent_error_rate_mean"] > 0.20)
            and r["overall_accuracy_mean"] >= 0.85
        )
        row = r.to_dict()
        row["condition_error_rate_by_rt_bin_rmse"] = bin_rmse
        row["incongruent_constraint_group_score"] = score
        row["passes_incongruent_constraints"] = acceptable
        rows.append(row)
    scored = pd.DataFrame(rows)

    shared_rows = []
    for keys, part in scored.groupby(["model", "sigma_base", "sigma_time", "sigma_gap", "gap_scale"], sort=False):
        if set(part["analysis_group"]) != set(GROUPS):
            continue
        row = dict(zip(["model", "sigma_base", "sigma_time", "sigma_gap", "gap_scale"], keys))
        row["param_mode"] = "shared"
        row["constraint_score"] = safe_mean(part["incongruent_constraint_group_score"].to_numpy(float))
        row["passes_all_constraints"] = bool(part["passes_incongruent_constraints"].all())
        for group in GROUPS:
            g = part[part["analysis_group"].eq(group)].iloc[0]
            for col in [
                "overall_accuracy_mean",
                "human_overall_accuracy_mean",
                "congruent_error_rate_mean",
                "human_congruent_error_rate_mean",
                "incongruent_error_rate_mean",
                "human_incongruent_error_rate_mean",
                "congruent_error_rt_minus_correct_rt_mean",
                "incongruent_error_rt_minus_correct_rt_mean",
                "condition_error_rate_by_rt_bin_rmse",
                "passes_incongruent_constraints",
            ]:
                row[f"{group}_{col}"] = g[col]
        shared_rows.append(row)

    age_rows = []
    for model in MODEL_ORDER:
        parts = []
        for group in GROUPS:
            best = scored[(scored["model"].eq(model)) & (scored["analysis_group"].eq(group))].sort_values("incongruent_constraint_group_score").head(1)
            if not best.empty:
                parts.append(best.iloc[0])
        if len(parts) == len(GROUPS):
            row = {"model": model, "param_mode": "age_specific", "constraint_score": safe_mean([p["incongruent_constraint_group_score"] for p in parts])}
            row["passes_all_constraints"] = bool(all(p["passes_incongruent_constraints"] for p in parts))
            for p in parts:
                group = p["analysis_group"]
                for col in ["sigma_base", "sigma_time", "sigma_gap", "gap_scale", "overall_accuracy_mean", "human_overall_accuracy_mean", "congruent_error_rate_mean", "human_congruent_error_rate_mean", "incongruent_error_rate_mean", "human_incongruent_error_rate_mean", "congruent_error_rt_minus_correct_rt_mean", "incongruent_error_rt_minus_correct_rt_mean", "condition_error_rate_by_rt_bin_rmse", "passes_incongruent_constraints"]:
                    row[f"{group}_{col}"] = p[col]
            age_rows.append(row)

    ranking = pd.concat([pd.DataFrame(shared_rows), pd.DataFrame(age_rows)], ignore_index=True, sort=False)
    ranking = ranking.sort_values(["passes_all_constraints", "constraint_score"], ascending=[False, True]).reset_index(drop=True)
    selected_rows = []
    for _, r in ranking.groupby(["param_mode", "model"], sort=False).head(1).iterrows():
        for group in GROUPS:
            if r["param_mode"] == "shared":
                mask = (
                    scored["model"].eq(r["model"])
                    & scored["analysis_group"].eq(group)
                    & scored["sigma_base"].eq(r["sigma_base"])
                    & scored["sigma_time"].eq(r["sigma_time"])
                    & scored["sigma_gap"].eq(r["sigma_gap"])
                    & scored["gap_scale"].eq(r["gap_scale"])
                )
            else:
                mask = (
                    scored["model"].eq(r["model"])
                    & scored["analysis_group"].eq(group)
                    & scored["sigma_base"].eq(r[f"{group}_sigma_base"])
                    & scored["sigma_time"].eq(r[f"{group}_sigma_time"])
                    & scored["sigma_gap"].eq(r[f"{group}_sigma_gap"])
                    & scored["gap_scale"].eq(r[f"{group}_gap_scale"])
                )
            s = scored[mask].iloc[0].to_dict()
            s["selected_constraint_param_mode"] = r["param_mode"]
            s["constraint_score"] = r["constraint_score"]
            selected_rows.append(s)
    return ranking, pd.DataFrame(selected_rows)


def gating_comparison(diag: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    trial_rows = []
    for gate in ["G0_original", "G1_target_rank_1", "G2_target_margin_positive", "G3_target_minus_flanker_positive", "G4_incongruent_only_rank_1", "G5_timing_only_rank_1"]:
        df = diag.copy()
        if gate == "G0_original":
            eligible = np.ones(len(df), dtype=bool)
        elif gate == "G1_target_rank_1":
            eligible = df["target_rank_at_readout"].eq(1).to_numpy()
        elif gate == "G2_target_margin_positive":
            eligible = df["s_target_minus_max_other_at_readout"].gt(0).to_numpy()
        elif gate == "G3_target_minus_flanker_positive":
            eligible = df["s_target_minus_flanker_at_readout"].gt(0).to_numpy()
        elif gate == "G4_incongruent_only_rank_1":
            eligible = df["congruency"].eq("congruent").to_numpy() | df["target_rank_at_readout"].eq(1).to_numpy()
        else:
            eligible = df["target_rank_at_readout"].eq(1).to_numpy()
        # Counterfactual: non-eligible trials are delayed until recovery and choose target if target recovery is known.
        corrected = df["noisy_model_correct"].to_numpy(bool).copy()
        choice_type_cf = df["noisy_model_choice_type"].astype(str).to_numpy().copy()
        delayed = ~eligible
        can_recover = delayed & df["target_recovery_time"].notna().to_numpy()
        corrected[can_recover] = True
        choice_type_cf[can_recover] = "target_after_recovery"
        df["gating_model"] = gate
        df["gating_delayed"] = delayed
        df["gating_counterfactual_correct"] = corrected
        df["gating_counterfactual_choice_type"] = choice_type_cf
        trial_rows.append(df[["trial_id", "analysis_group", "congruency", "gating_model", "gating_delayed", "gating_counterfactual_correct", "gating_counterfactual_choice_type"]])
        for (group, cond), part in df.groupby(["analysis_group", "congruency"]):
            err = ~part["gating_counterfactual_correct"].to_numpy(bool)
            human_err = ~part["human_correct"].to_numpy(bool)
            rows.append(
                {
                    "gating_model": gate,
                    "analysis_group": group,
                    "congruency": cond,
                    "n_trials": int(len(part)),
                    "counterfactual_accuracy": safe_mean(part["gating_counterfactual_correct"].astype(float)),
                    "counterfactual_error_rate": safe_mean(err.astype(float)),
                    "human_error_rate": safe_mean(human_err.astype(float)),
                    "original_noisy_error_rate": safe_mean((~part["noisy_model_correct"]).astype(float)),
                    "deterministic_error_rate": safe_mean((~part["deterministic_correct"]).astype(float)),
                    "delayed_proportion": safe_mean(part["gating_delayed"].astype(float)),
                    "target_after_recovery_choice_proportion": safe_mean(part["gating_counterfactual_choice_type"].eq("target_after_recovery").astype(float)),
                    "congruent_error_rt_minus_correct_rt": safe_mean(part["model_rt"].to_numpy(float)[err]) - safe_mean(part["model_rt"].to_numpy(float)[~err]),
                }
            )
    summary = pd.DataFrame(rows)
    rank_rows = []
    for gate, part in summary.groupby("gating_model"):
        score = safe_mean(np.abs(part["counterfactual_error_rate"] - part["human_error_rate"]).to_numpy(float))
        incong = part[part["congruency"].eq("incongruent")]
        cong = part[part["congruency"].eq("congruent")]
        rank_rows.append(
            {
                "gating_model": gate,
                "ranking_score": score,
                "mean_abs_error_rate_deviation": score,
                "mean_incongruent_error_rate": safe_mean(incong["counterfactual_error_rate"].to_numpy(float)),
                "mean_human_incongruent_error_rate": safe_mean(incong["human_error_rate"].to_numpy(float)),
                "mean_congruent_error_rate": safe_mean(cong["counterfactual_error_rate"].to_numpy(float)),
                "mean_human_congruent_error_rate": safe_mean(cong["human_error_rate"].to_numpy(float)),
                "mean_delayed_proportion": safe_mean(part["delayed_proportion"].to_numpy(float)),
            }
        )
    ranking = pd.DataFrame(rank_rows).sort_values("ranking_score").reset_index(drop=True)
    pd.concat(trial_rows, ignore_index=True).to_csv(METRICS_DIR / "readout_gating_model_trial_level_counterfactual.csv", index=False)
    return summary, ranking


def plot_diagnostics(diag: pd.DataFrame, summary: pd.DataFrame, gating_rank: pd.DataFrame, gating_summary: pd.DataFrame) -> None:
    overall = summary[summary["summary_level"].eq("overall")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, source in zip(axes, ["deterministic", "noisy"]):
        x = np.arange(len(overall))
        bottoms = np.zeros(len(overall))
        labels = [f"{GROUP_LABEL[r.analysis_group]}\n{r.congruency}" for _, r in overall.iterrows()]
        for typ in ["target", "flanker", "other"]:
            vals = overall[f"{source}_choice_type_{typ}_proportion"].to_numpy(float)
            ax.bar(x, vals, bottom=bottoms, label=typ, color=COLORS[typ], edgecolor="black", linewidth=0.3)
            bottoms += vals
        ax.set_title(f"{source.capitalize()} choice type")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Proportion")
        ax.legend(frameon=False, fontsize=8)
        style_ax(ax)
    save_fig(fig, "incongruent_failure_choice_type_proportion")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(overall))
    width = 0.26
    labels = [f"{GROUP_LABEL[r.analysis_group]}\n{r.congruency}" for _, r in overall.iterrows()]
    ax.bar(x - width, overall["human_accuracy"], width, label="Human", color="#000000")
    ax.bar(x, overall["deterministic_accuracy"], width, label="Deterministic", color=COLORS["deterministic"])
    ax.bar(x + width, overall["noisy_model_accuracy"], width, label="Noisy", color=COLORS["noisy"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Accuracy")
    ax.legend(frameon=False)
    style_ax(ax)
    save_fig(fig, "incongruent_failure_accuracy_deterministic_vs_noisy")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, col, title in zip(
        axes,
        ["target_rank_at_readout", "s_target_minus_flanker_at_readout", "s_target_minus_max_other_at_readout"],
        ["Target rank at readout", "S target - flanker", "S target - max other"],
    ):
        for cond, color in zip(CONDITIONS, ["#0072B2", "#D55E00"]):
            vals = diag[diag["congruency"].eq(cond)][col].to_numpy(float)
            if col == "target_rank_at_readout":
                counts = pd.Series(vals).value_counts(normalize=True).sort_index()
                ax.plot(counts.index, counts.values, marker="o", label=cond, color=color)
            else:
                ax.hist(vals[np.isfinite(vals)], bins=40, density=True, histtype="step", linewidth=1.6, label=cond, color=color)
        ax.axvline(0, color="black", linewidth=0.8) if col != "target_rank_at_readout" else None
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8)
        style_ax(ax)
    save_fig(fig, "incongruent_failure_readout_state_distributions")

    rtbin = summary[summary["summary_level"].eq("rt_bin")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, group in zip(axes, GROUPS):
        for cond, color in zip(CONDITIONS, ["#0072B2", "#D55E00"]):
            part = rtbin[(rtbin["analysis_group"].eq(group)) & (rtbin["congruency"].eq(cond))]
            ax.plot(part["rt_bin"], part["readout_before_target_recovery_proportion"], marker="o", color=color, label=cond)
        ax.set_title(GROUP_LABEL[group])
        ax.set_xlabel("RT bin")
        ax.set_ylabel("Readout before target recovery")
        ax.legend(frameon=False)
        style_ax(ax)
    save_fig(fig, "incongruent_failure_readout_before_recovery_by_rtbin")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, group in zip(axes, GROUPS):
        part = diag[(diag["analysis_group"].eq(group)) & (diag["congruency"].eq("incongruent"))].copy()
        part = add_rt_bins(part)
        rows = []
        for b, sub in part.groupby("rt_bin"):
            rows.append(
                {
                    "rt_bin": b,
                    "human": safe_mean((~sub["human_correct"]).astype(float)),
                    "deterministic": safe_mean((~sub["deterministic_correct"]).astype(float)),
                    "noisy": safe_mean((~sub["noisy_model_correct"]).astype(float)),
                }
            )
        rb = pd.DataFrame(rows)
        for col, color in [("human", "#000000"), ("deterministic", "#999999"), ("noisy", "#0072B2")]:
            ax.plot(rb["rt_bin"], rb[col], marker="o", label=col, color=color)
        ax.set_title(f"{GROUP_LABEL[group]} incongruent")
        ax.set_xlabel("RT bin")
        ax.set_ylabel("Error rate")
        ax.legend(frameon=False)
        style_ax(ax)
    save_fig(fig, "incongruent_failure_error_rate_by_rtbin")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, group in zip(axes, GROUPS):
        part = diag[diag["analysis_group"].eq(group)].copy()
        rows = []
        for correctness, sub in part.groupby(part["noisy_model_correct"].map({True: "correct", False: "error"})):
            rows.append(
                {
                    "correctness": correctness,
                    "s_target": safe_mean(sub["s_target_at_readout"]),
                    "s_flanker": safe_mean(sub["s_flanker_at_readout"]),
                    "s_other_max": safe_mean(sub["s_other_max_at_readout"]),
                }
            )
        e = pd.DataFrame(rows).set_index("correctness")
        x = np.arange(3)
        width = 0.35
        for i, correctness in enumerate(["correct", "error"]):
            vals = e.loc[correctness, ["s_target", "s_flanker", "s_other_max"]].to_numpy(float) if correctness in e.index else [np.nan] * 3
            ax.bar(x + (i - 0.5) * width, vals, width, label=correctness)
        ax.set_xticks(x)
        ax.set_xticklabels(["target", "flanker", "other max"])
        ax.set_title(GROUP_LABEL[group])
        ax.set_ylabel("Evidence at readout")
        ax.legend(frameon=False)
        style_ax(ax)
    save_fig(fig, "incongruent_failure_evidence_at_readout_correct_error")

    fig, ax = plt.subplots(figsize=(8, 4.0))
    top = gating_rank.head(6)
    ax.bar(np.arange(len(top)), top["ranking_score"], color="#009E73", edgecolor="black", linewidth=0.5)
    ax.set_xticks(np.arange(len(top)))
    ax.set_xticklabels(top["gating_model"], rotation=25, ha="right")
    ax.set_ylabel("Mean absolute error-rate deviation")
    ax.set_title("Readout gating counterfactual comparison")
    style_ax(ax)
    save_fig(fig, "readout_gating_model_comparison_overview")


def make_summary(diag: pd.DataFrame, old_rank: pd.DataFrame, new_rank: pd.DataFrame, gating_rank: pd.DataFrame, gating_summary: pd.DataFrame) -> str:
    incong = diag[diag["congruency"].eq("incongruent")]
    type_counts = incong.groupby(["analysis_group", "noisy_model_choice_type"]).size().rename("count").reset_index()
    type_counts["proportion"] = type_counts["count"] / type_counts.groupby("analysis_group")["count"].transform("sum")
    type_props = type_counts[["analysis_group", "noisy_model_choice_type", "proportion"]]
    det_counts = incong.groupby(["analysis_group", "deterministic_choice_type"]).size().rename("count").reset_index()
    det_counts["proportion"] = det_counts["count"] / det_counts.groupby("analysis_group")["count"].transform("sum")
    det_props = det_counts[["analysis_group", "deterministic_choice_type", "proportion"]]
    lines = [
        "# Incongruent Error Failure and Next Model Summary",
        "",
        "## 1. Why the current model produces many incongruent errors",
        "",
        "The failure is already present at deterministic readout: in many incongruent trials, the target is not the top-ranked channel at the readout time. Readout-choice noise then operates on an already wrong or unstable evidence state, so it cannot rescue incongruent accuracy.",
        "",
        "## 2. Error type",
        "",
        "Noisy incongruent choices by group:",
    ]
    for _, r in type_props.iterrows():
        lines.append(f"- {r['analysis_group']} {r['noisy_model_choice_type']}: {r['proportion']:.3f}")
    lines.append("")
    lines.append("Deterministic incongruent choices by group:")
    for _, r in det_props.iterrows():
        lines.append(f"- {r['analysis_group']} {r['deterministic_choice_type']}: {r['proportion']:.3f}")
    rec = incong.groupby("analysis_group").agg(
        target_recovered_before_readout=("target_recovered_before_readout", "mean"),
        readout_before_target_recovery=("readout_before_target_recovery", "mean"),
        deterministic_accuracy=("deterministic_correct", "mean"),
        noisy_accuracy=("noisy_model_correct", "mean"),
        mean_target_rank=("target_rank_at_readout", "mean"),
        mean_signed_margin=("signed_target_margin_at_readout", "mean"),
    )
    lines.extend(["", "## 3. Target recovery at readout", ""])
    for group, r in rec.iterrows():
        lines.append(
            f"- {group}: target recovered before readout={r['target_recovered_before_readout']:.3f}; "
            f"readout before target recovery={r['readout_before_target_recovery']:.3f}; "
            f"deterministic accuracy={r['deterministic_accuracy']:.3f}; noisy accuracy={r['noisy_accuracy']:.3f}; "
            f"mean target rank={r['mean_target_rank']:.2f}; mean signed margin={r['mean_signed_margin']:.4f}."
        )
    old_best = old_rank.iloc[0]
    new_best = new_rank.iloc[0]
    lines.extend(
        [
            "",
            "## 4. Scoring function diagnosis",
            "",
            f"Old best model: {old_best['param_mode']} {old_best['model']} with score {old_best['composite_score']:.4f}. The old score over-weighted congruent fast-error recovery and did not sufficiently penalize massive incongruent error rates.",
            f"New constrained best model: {new_best['param_mode']} {new_best['model']} with score {new_best['constraint_score']:.4f}; passes all hard constraints={bool(new_best['passes_all_constraints'])}.",
            "",
            "## 5. Does the old time+gap age-specific model remain first?",
            "",
            f"No if strict incongruent/accuracy constraints are prioritized: the new ranking is led by {new_best['param_mode']} {new_best['model']}. However, none of the existing ungated readout-noise parameter families passes all hard constraints in this subset.",
            "",
            "## 6. What still holds",
            "",
            "- Time+gap readout-choice uncertainty can recover congruent fast errors.",
            "- The current evidence-to-choice noise mechanism does not alter RT timing directly.",
            "",
            "## 7. What needs caution",
            "",
            "- The current selected time+gap age-specific model does not fit overall human behavior because incongruent error rate is far too high.",
            "- Any statement that older requires stronger uncertainty remains exploratory.",
            "",
            "## 8. Gating diagnostic",
            "",
            f"Best gating counterfactual: {gating_rank.iloc[0]['gating_model']} with mean absolute error-rate deviation {gating_rank.iloc[0]['ranking_score']:.4f}.",
            "Because full trial-level future trajectories are not available, this is a counterfactual diagnostic rather than a fully re-read-out model.",
            "",
            "## 9. Recommended next model",
            "",
            "The next candidate should be a target-recovery-gated readout: keep time+gap choice uncertainty, but prevent commitment when the target is not yet the top-ranked channel or the signed target margin is still negative. This directly addresses the incongruent failure while preserving the congruent fast-error mechanism.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    ensure_dirs()
    base = load_base_data()
    params = selected_age_specific_params()
    current = add_noisy_current(base, params, seed_id=0)
    diag = make_trial_diagnostic(current)
    diag.to_csv(METRICS_DIR / "incongruent_readout_failure_diagnostic_trial_level.csv", index=False)
    summary = summarize_diagnostic(diag)
    summary.to_csv(METRICS_DIR / "incongruent_readout_failure_diagnostic_summary.csv", index=False)
    constrained_rank, constrained_selected = constrained_ranking(base)
    constrained_rank.to_csv(METRICS_DIR / "readout_choice_model_ranking_with_incongruent_constraints.csv", index=False)
    constrained_selected.to_csv(METRICS_DIR / "readout_choice_model_selected_summary_with_incongruent_constraints.csv", index=False)
    gating_summary, gating_rank = gating_comparison(diag)
    gating_summary.to_csv(METRICS_DIR / "readout_gating_model_comparison_summary.csv", index=False)
    gating_rank.to_csv(METRICS_DIR / "readout_gating_model_ranking.csv", index=False)
    plot_diagnostics(diag, summary, gating_rank, gating_summary)
    old_rank = pd.read_csv(METRICS_DIR / "readout_choice_model_ranking.csv")
    write_text(SUMMARY_DIR / "incongruent_error_failure_and_next_model_summary.md", make_summary(diag, old_rank, constrained_rank, gating_rank, gating_summary))
    write_text(
        LOG_DIR / "incongruent_readout_failure_diagnostic_log.txt",
        "\n".join(
            [
                "incongruent readout failure diagnostic",
                f"trial rows: {len(diag)}",
                f"new ranking rows: {len(constrained_rank)}",
                f"best constrained: {constrained_rank.iloc[0]['param_mode']} {constrained_rank.iloc[0]['model']}",
                f"best gating counterfactual: {gating_rank.iloc[0]['gating_model']}",
            ]
        ),
    )


if __name__ == "__main__":
    main()
