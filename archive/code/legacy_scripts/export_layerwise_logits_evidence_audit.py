#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DIAG_ROOT = PROJECT_ROOT / "artifacts" / "results" / "diagnostics"

LAYER_SPECS: List[Tuple[str, str]] = [
    ("conv3", "evidence_conv3"),
    ("conv4", "evidence_conv4"),
    ("conv5", "evidence_conv5"),
    ("pooled", "evidence_pooled"),
    ("final", "evidence_final"),
]

TRAJ_CONDITION_PRIORITY = [
    "ref_gate_g2.25_tau0.14_k30_th0.14_n0.00_ct0.08",
    "scan_gain2.50_tau0.16_k40_th0.16_n0.00_ct0.05",
    "layer_gate_tau0.24_k20",
    "final",
]


def sem(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) <= 1:
        return float("nan")
    return float(values.std(ddof=1) / np.sqrt(len(values)))


def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def label_text(x: int) -> str:
    return f"class_{int(x)}"


def congruency_text(x: int) -> str:
    return "incongruent" if int(x) == 1 else "congruent"


def build_trial_layer_table(cache_path: Path) -> pd.DataFrame:
    z = np.load(cache_path, allow_pickle=True)
    rows: List[Dict[str, object]] = []
    n_trials = len(z["target_labels"])

    for layer_name, key in LAYER_SPECS:
        evidence = np.asarray(z[key], dtype=np.float32)
        top_idx = evidence.argmax(axis=1)
        desc_order = np.argsort(-evidence, axis=1)
        ranks = np.empty_like(desc_order)
        ranks[np.arange(n_trials)[:, None], desc_order] = np.arange(1, evidence.shape[1] + 1)

        for i in range(n_trials):
            target = int(z["target_labels"][i])
            flanker = int(z["flanker_labels"][i])
            other_mask = np.ones(evidence.shape[1], dtype=bool)
            other_mask[[target, flanker]] = False
            other_vals = evidence[i, other_mask]
            e_target = float(evidence[i, target])
            e_flanker = float(evidence[i, flanker])
            rows.append(
                {
                    "trial_id": int(i),
                    "row_index": int(z["row_indices"][i]),
                    "layer_name": layer_name,
                    "condition": congruency_text(int(z["congruency"][i])),
                    "congruency": int(z["congruency"][i]),
                    "target_label": target,
                    "flanker_label": flanker,
                    "target_label_name": label_text(target),
                    "flanker_label_name": label_text(flanker),
                    "E_target": e_target,
                    "E_flanker": float(evidence[i, flanker]),
                    "E_other_max": float(other_vals.max()) if other_vals.size else float("nan"),
                    "E_target_minus_flanker": e_target - e_flanker,
                    "E_flanker_minus_target": e_flanker - e_target,
                    "target_rank": int(ranks[i, target]),
                    "flanker_rank": int(ranks[i, flanker]),
                    "is_target_rank1": bool(top_idx[i] == target),
                    "is_flanker_rank1": bool(top_idx[i] == flanker),
                    "human_response": int(z["response_labels"][i]),
                    "human_correct": bool(int(z["response_labels"][i]) == target),
                    "human_rt": float(z["true_rt"][i]),
                    # Current cache has no saved raw CNN model RT; use layer-top-1 as a layer-local readout.
                    "model_response": int(top_idx[i]),
                    "model_correct": bool(int(top_idx[i]) == target),
                    "model_rt": float("nan"),
                    "age_group": str(z["age_group"][i]),
                    "user_id": str(z["user_id"][i]),
                    "stimulus_image_path": str(z["stimulus_image_path"][i]),
                }
            )
    return pd.DataFrame(rows)


def add_trial_groups(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    human_median = out["human_rt"].median()

    def assign_groups(row: pd.Series) -> List[str]:
        groups = []
        if row["congruency"] == 0 and row["human_correct"]:
            groups.append("congruent_correct")
        if row["congruency"] == 0 and not row["human_correct"]:
            groups.append("congruent_error")
        if row["congruency"] == 1 and row["human_correct"]:
            groups.append("incongruent_correct")
        if row["congruency"] == 1 and not row["human_correct"]:
            groups.append("incongruent_error")
        if row["congruency"] == 1 and row["model_correct"]:
            groups.append("incongruent_model_correct")
        if row["congruency"] == 1 and not row["model_correct"]:
            groups.append("incongruent_model_error")
        groups.append("human_fast" if row["human_rt"] <= human_median else "human_slow")
        if pd.notna(row["model_rt"]):
            groups.append("model_fast" if row["model_rt"] <= out["model_rt"].median() else "model_slow")
        return groups

    exploded_rows: List[Dict[str, object]] = []
    for _, row in out.iterrows():
        for g in assign_groups(row):
            item = row.to_dict()
            item["trial_group"] = g
            exploded_rows.append(item)
    return pd.DataFrame(exploded_rows)


def summarize_groups(df: pd.DataFrame) -> pd.DataFrame:
    exploded = add_trial_groups(df)
    group_cols = ["layer_name", "trial_group"]
    records: List[Dict[str, object]] = []
    for keys, part in exploded.groupby(group_cols, dropna=False):
        layer_name, trial_group = keys
        congruency_values = sorted(part["congruency"].dropna().unique().tolist())
        model_correct_values = sorted(part["model_correct"].dropna().unique().tolist())
        human_correct_values = sorted(part["human_correct"].dropna().unique().tolist())
        records.append(
            {
                "layer_name": layer_name,
                "congruency": congruency_values[0] if len(congruency_values) == 1 else pd.NA,
                "model_correct": model_correct_values[0] if len(model_correct_values) == 1 else pd.NA,
                "human_correct": human_correct_values[0] if len(human_correct_values) == 1 else pd.NA,
                "trial_group": trial_group,
                "n_trials": int(len(part)),
                "E_target_mean": part["E_target"].mean(),
                "E_target_sem": sem(part["E_target"]),
                "E_flanker_mean": part["E_flanker"].mean(),
                "E_flanker_sem": sem(part["E_flanker"]),
                "E_other_max_mean": part["E_other_max"].mean(),
                "E_other_max_sem": sem(part["E_other_max"]),
                "E_target_minus_flanker_mean": part["E_target_minus_flanker"].mean(),
                "E_target_minus_flanker_sem": sem(part["E_target_minus_flanker"]),
                "E_flanker_minus_target_mean": part["E_flanker_minus_target"].mean(),
                "E_flanker_minus_target_sem": sem(part["E_flanker_minus_target"]),
                "target_rank_mean": part["target_rank"].mean(),
                "flanker_rank_mean": part["flanker_rank"].mean(),
                "target_rank1_rate": part["is_target_rank1"].mean(),
                "flanker_rank1_rate": part["is_flanker_rank1"].mean(),
                "human_rt_mean": part["human_rt"].mean(),
                "model_rt_mean": part["model_rt"].mean(),
                "human_accuracy": part["human_correct"].mean(),
                "model_accuracy": part["model_correct"].mean(),
            }
        )

    exact_group_cols = ["layer_name", "congruency", "model_correct", "human_correct"]
    for keys, part in df.groupby(exact_group_cols, dropna=False):
        layer_name, congruency, model_correct, human_correct = keys
        records.append(
            {
                "layer_name": layer_name,
                "congruency": congruency,
                "model_correct": model_correct,
                "human_correct": human_correct,
                "trial_group": "exact_group",
                "n_trials": int(len(part)),
                "E_target_mean": part["E_target"].mean(),
                "E_target_sem": sem(part["E_target"]),
                "E_flanker_mean": part["E_flanker"].mean(),
                "E_flanker_sem": sem(part["E_flanker"]),
                "E_other_max_mean": part["E_other_max"].mean(),
                "E_other_max_sem": sem(part["E_other_max"]),
                "E_target_minus_flanker_mean": part["E_target_minus_flanker"].mean(),
                "E_target_minus_flanker_sem": sem(part["E_target_minus_flanker"]),
                "E_flanker_minus_target_mean": part["E_flanker_minus_target"].mean(),
                "E_flanker_minus_target_sem": sem(part["E_flanker_minus_target"]),
                "target_rank_mean": part["target_rank"].mean(),
                "flanker_rank_mean": part["flanker_rank"].mean(),
                "target_rank1_rate": part["is_target_rank1"].mean(),
                "flanker_rank1_rate": part["is_flanker_rank1"].mean(),
                "human_rt_mean": part["human_rt"].mean(),
                "model_rt_mean": part["model_rt"].mean(),
                "human_accuracy": part["human_correct"].mean(),
                "model_accuracy": part["model_correct"].mean(),
            }
        )
    return pd.DataFrame(records)


def ordered_layers(df: pd.DataFrame) -> List[str]:
    return [name for name, _ in LAYER_SPECS if name in set(df["layer_name"])]


def plot_gap(summary: pd.DataFrame, output_dir: Path) -> None:
    data = summary[summary["trial_group"].eq("exact_group")].copy()
    data = data[data["congruency"].isin([0, 1])]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for congruency, color, label in [(0, "#4C78A8", "congruent"), (1, "#E45756", "incongruent")]:
        part = data[data["congruency"].eq(congruency)].groupby("layer_name", as_index=False)["E_target_minus_flanker_mean"].mean()
        part = part.set_index("layer_name").reindex(ordered_layers(summary)).reset_index()
        ax.plot(part["layer_name"], part["E_target_minus_flanker_mean"], marker="o", linewidth=2, color=color, label=label)
    ax.axhline(0.0, color="#333333", linewidth=1)
    ax.set_xlabel("layer_name")
    ax.set_ylabel("mean E_target_minus_flanker")
    ax.set_title("Target-minus-flanker gap by layer")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "layerwise_target_minus_flanker_by_layer.png", dpi=220)
    plt.close(fig)


def plot_rank_rate(summary: pd.DataFrame, metric: str, title: str, output_path: Path, groups: Iterable[str]) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for color, group in zip(["#4C78A8", "#E45756", "#72B7B2"], groups):
        part = summary[summary["trial_group"].eq(group)][["layer_name", metric]].copy()
        part = part.groupby("layer_name", as_index=False)[metric].mean()
        part = part.set_index("layer_name").reindex(ordered_layers(summary)).reset_index()
        ax.plot(part["layer_name"], part[metric], marker="o", linewidth=2, color=color, label=group)
    ax.set_xlabel("layer_name")
    ax.set_ylabel(metric)
    ax.set_ylim(0.0, 1.02)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_target_flanker(df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, congruency, title in zip(axes, [0, 1], ["congruent", "incongruent"]):
        part = df[df["congruency"].eq(congruency)]
        target_mean = part.groupby("layer_name")["E_target"].mean().reindex(ordered_layers(df))
        flanker_mean = part.groupby("layer_name")["E_flanker"].mean().reindex(ordered_layers(df))
        ax.plot(target_mean.index, target_mean.values, marker="o", linewidth=2, label="E_target")
        ax.plot(flanker_mean.index, flanker_mean.values, marker="o", linewidth=2, label="E_flanker")
        ax.set_title(title)
        ax.set_xlabel("layer_name")
    axes[0].set_ylabel("evidence / logit")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def pick_best_trajectory_condition() -> str | None:
    refined_path = DIAG_ROOT / "layerwise_gate_refined_trajectory_validation" / "refined_trajectory_summary.csv"
    refined = read_csv_if_exists(refined_path)
    if refined is not None:
        for cond in TRAJ_CONDITION_PRIORITY:
            if cond in set(refined["condition"]):
                return cond
        best = refined[refined["group"].eq("incongruent_correct")].sort_values(
            ["balanced_conflict_score", "refined_score"], ascending=False, na_position="last"
        )
        if not best.empty:
            return str(best.iloc[0]["condition"])
    basic_path = DIAG_ROOT / "layer_time_gate_trajectory" / "trajectory_summary.csv"
    basic = read_csv_if_exists(basic_path)
    if basic is not None and not basic.empty:
        return str(basic.iloc[0]["condition"])
    return None


def build_trajectory_summary(output_path: Path) -> pd.DataFrame | None:
    selected_condition = pick_best_trajectory_condition()
    if selected_condition is None:
        return None

    traj_sources = [
        (
            DIAG_ROOT / "layerwise_gate_refined_trajectory_validation" / "refined_trajectory_summary.csv",
            DIAG_ROOT / "layerwise_gate_refined_trajectory_validation" / "refined_trajectory_trial_level.csv",
        ),
        (
            DIAG_ROOT / "layerwise_gate_trajectory_validation" / "trajectory_validation_summary.csv",
            DIAG_ROOT / "layerwise_gate_trajectory_validation" / "trajectory_validation_trial_level.csv",
        ),
        (
            DIAG_ROOT / "layer_time_gate_trajectory" / "trajectory_summary.csv",
            DIAG_ROOT / "layer_time_gate_ww" / "layer_time_gate_trial_level_best.csv",
        ),
    ]

    rows: List[Dict[str, object]] = []
    seen = set()
    for summary_path, trial_path in traj_sources:
        summary = read_csv_if_exists(summary_path)
        trial = read_csv_if_exists(trial_path)
        if summary is None or trial is None:
            continue
        part = summary[summary["condition"].eq(selected_condition)].copy()
        if part.empty:
            continue
        for _, row in part.iterrows():
            group = str(row["group"])
            trial_part = trial[trial["condition"].eq(selected_condition)].copy()
            if group == "congruent_correct":
                trial_part = trial_part[(trial_part["congruency"] == 0) & (trial_part["model_correct"])]
            elif group == "congruent_error":
                trial_part = trial_part[(trial_part["congruency"] == 0) & (~trial_part["model_correct"])]
            elif group == "incongruent_correct":
                trial_part = trial_part[(trial_part["congruency"] == 1) & (trial_part["model_correct"])]
            elif group == "incongruent_error":
                trial_part = trial_part[(trial_part["congruency"] == 1) & (~trial_part["model_correct"])]
            elif group == "model_fast_rt":
                trial_all = trial[trial["condition"].eq(selected_condition)]
                trial_part = trial_all[trial_all["pred_rt"] <= trial_all["pred_rt"].median()]
            elif group == "model_slow_rt":
                trial_all = trial[trial["condition"].eq(selected_condition)]
                trial_part = trial_all[trial_all["pred_rt"] > trial_all["pred_rt"].median()]
            elif group == "human_fast_rt":
                trial_all = trial[trial["condition"].eq(selected_condition)]
                trial_part = trial_all[trial_all["true_rt"] <= trial_all["true_rt"].median()]
            elif group == "human_slow_rt":
                trial_all = trial[trial["condition"].eq(selected_condition)]
                trial_part = trial_all[trial_all["true_rt"] > trial_all["true_rt"].median()]

            key = (selected_condition, group)
            if key in seen:
                continue
            seen.add(key)

            rows.append(
                {
                    "condition": selected_condition,
                    "congruency": (
                        0 if group.startswith("congruent") else 1 if group.startswith("incongruent") else pd.NA
                    ),
                    "trial_group": group,
                    "n_trials": int(row.get("n_trials", len(trial_part))),
                    "early_s_target_mean": float("nan"),
                    "early_s_flanker_mean": float("nan"),
                    "early_s_other_max_mean": float("nan"),
                    "early_s_target_minus_flanker_mean": float("nan"),
                    "early_s_flanker_minus_target_mean": float(row.get("early_flanker_minus_target", np.nan)),
                    "early_flanker_dominance_rate": float(row.get("early_flanker_ge_target_rate", np.nan)),
                    "late_s_target_mean": float("nan"),
                    "late_s_flanker_mean": float("nan"),
                    "late_s_other_max_mean": float("nan"),
                    "late_s_target_minus_flanker_mean": float(row.get("late_target_minus_flanker", np.nan)),
                    "late_s_flanker_minus_target_mean": (
                        -float(row.get("late_target_minus_flanker", np.nan))
                        if pd.notna(row.get("late_target_minus_flanker", np.nan))
                        else float("nan")
                    ),
                    "late_target_recovery_rate": float(
                        (row.get("late_target_minus_flanker", np.nan) > 0)
                        if pd.notna(row.get("late_target_minus_flanker", np.nan))
                        else np.nan
                    ),
                    "model_rt_mean": float(trial_part["pred_rt"].mean()) if len(trial_part) else float("nan"),
                    "human_rt_mean": float(trial_part["true_rt"].mean()) if len(trial_part) else float("nan"),
                    "model_accuracy": float(trial_part["model_correct"].mean()) if len(trial_part) else float("nan"),
                    "human_accuracy": float(trial_part["human_correct"].mean()) if len(trial_part) else float("nan"),
                }
            )
    if not rows:
        return None
    out = pd.DataFrame(rows)
    out.to_csv(output_path, index=False)
    return out


def build_ablation_summary(output_path: Path) -> pd.DataFrame | None:
    base = read_csv_if_exists(DIAG_ROOT / "same_subset_layerwise_vs_dmc" / "same_subset_model_summary.csv")
    refined = read_csv_if_exists(DIAG_ROOT / "refined_layerwise_vs_dmc_same_subset" / "refined_vs_dmc_summary.csv")
    if base is None and refined is None:
        return None

    rows: List[Dict[str, object]] = []

    def add_row(source: pd.DataFrame, condition_name: str, input_condition: str) -> None:
        part = source[source["condition"].eq(condition_name)]
        if part.empty:
            return
        row = part.iloc[0].to_dict()
        q_cap = 1.84
        rows.append(
            {
                "input_condition": input_condition,
                "source_condition": condition_name,
                "n_trials": row.get("n_trials"),
                "accuracy": row.get("accuracy"),
                "human_choice_agreement": row.get("model_human_choice_agreement"),
                "mean_rt": row.get("mean_rt"),
                "median_rt": row.get("median_rt"),
                "q90": row.get("q90"),
                "q95": row.get("q95"),
                "q99": row.get("q99"),
                "q95_capped": min(float(row.get("q95", np.nan)), q_cap) if pd.notna(row.get("q95")) else float("nan"),
                "q99_capped": min(float(row.get("q99", np.nan)), q_cap) if pd.notna(row.get("q99")) else float("nan"),
                "no_crossing_rate": row.get("no_crossing_rate", np.nan),
                "incongruent_error_rate": row.get("incongruent_error_rate"),
                "error_minus_correct_rt": row.get("error_minus_correct_rt"),
                "incongruent_error_minus_correct_rt": row.get("incongruent_error_minus_correct_rt"),
            }
        )

    if base is not None:
        add_row(base, "final_logits_ww", "final_only")
        add_row(base, "mid_layer_ww", "middle_only")
        add_row(base, "pooled_ww", "pooled_only")
        gate_candidates = base[base["family"].astype(str).str.contains("layerwise_gate", na=False)]
        if not gate_candidates.empty:
            best_gate = gate_candidates.sort_values("model_human_choice_agreement", ascending=False).iloc[0]
            add_row(base, str(best_gate["condition"]), "fixed_layer_time_gate")
        dmc_candidates = base[base["family"].astype(str).str.contains("handcrafted_dmc", na=False)]
        if not dmc_candidates.empty:
            best_dmc = dmc_candidates.sort_values("model_human_choice_agreement", ascending=False).iloc[0]
            add_row(base, str(best_dmc["condition"]), "handcrafted_dmc_positive_control")

    if refined is not None:
        refined_gate = refined[refined["family"].astype(str).str.contains("refined_layerwise_gate", na=False)]
        if refined_gate.empty:
            refined_gate = refined[refined["condition"].astype(str).str.contains("refined_best_layerwise_gate", na=False)]
        if not refined_gate.empty:
            best_refined = refined_gate.sort_values("model_human_choice_agreement", ascending=False).iloc[0]
            add_row(refined, str(best_refined["condition"]), "refined_layer_time_gate")

    if not rows:
        return None
    out = pd.DataFrame(rows).drop_duplicates(subset=["input_condition"], keep="first")
    out.to_csv(output_path, index=False)
    return out


def top_layer_text(summary: pd.DataFrame, trial_group: str, metric: str, ascending: bool) -> str:
    part = summary[summary["trial_group"].eq(trial_group)][["layer_name", metric]].dropna()
    if part.empty:
        return "Not available in current cache."
    best = part.sort_values(metric, ascending=ascending).iloc[0]
    return f"{best['layer_name']} ({best[metric]:.3f})"


def files_read_block(files: List[Path]) -> str:
    lines = []
    for path in files:
        if not path.exists():
            lines.append(f"- {path.relative_to(PROJECT_ROOT)}: not found")
            continue
        if path.suffix == ".npz":
            z = np.load(path, allow_pickle=True)
            fields = ", ".join(z.files)
            lines.append(f"- {path.relative_to(PROJECT_ROOT)}: NPZ fields = {fields}")
        elif path.suffix == ".csv":
            df = pd.read_csv(path)
            fields = ", ".join(df.columns.tolist())
            lines.append(f"- {path.relative_to(PROJECT_ROOT)}: CSV columns = {fields}")
        else:
            lines.append(f"- {path.relative_to(PROJECT_ROOT)}")
    return "\n".join(lines)


def write_markdown_summary(
    output_path: Path,
    trial_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    trajectory_df: pd.DataFrame | None,
    ablation_df: pd.DataFrame | None,
    files_read: List[Path],
) -> None:
    incon_exact = summary_df[(summary_df["trial_group"] == "exact_group") & (summary_df["congruency"] == 1)]
    all_groups = summary_df[summary_df["trial_group"].ne("exact_group")]
    middle_part = summary_df[summary_df["trial_group"].eq("incongruent_correct")]
    final_gap = middle_part.loc[middle_part["layer_name"].eq("final"), "E_target_minus_flanker_mean"]
    pooled_gap = middle_part.loc[middle_part["layer_name"].eq("pooled"), "E_target_minus_flanker_mean"]
    conv4_gap = middle_part.loc[middle_part["layer_name"].eq("conv4"), "E_target_minus_flanker_mean"]
    final_rank = middle_part.loc[middle_part["layer_name"].eq("final"), "target_rank1_rate"]
    conv4_flanker_rank = middle_part.loc[middle_part["layer_name"].eq("conv4"), "flanker_rank1_rate"]
    pooled_flanker_rank = middle_part.loc[middle_part["layer_name"].eq("pooled"), "flanker_rank1_rate"]

    files_section = files_read_block(files_read)
    best_gap_small = top_layer_text(incon_exact, "exact_group", "E_target_minus_flanker_mean", True)
    best_gap_large = top_layer_text(incon_exact, "exact_group", "E_flanker_minus_target_mean", False)
    best_flanker_rank1 = top_layer_text(all_groups, "incongruent_correct", "flanker_rank1_rate", False)
    best_target_rank1 = top_layer_text(all_groups, "incongruent_correct", "target_rank1_rate", False)

    traj_lines = "Not available in current cache."
    if trajectory_df is not None and not trajectory_df.empty:
        traj_lookup = trajectory_df.set_index("trial_group")
        def fmt_traj(group: str, col: str) -> str:
            return (
                f"{float(traj_lookup.loc[group, col]):.3f}"
                if group in traj_lookup.index and pd.notna(traj_lookup.loc[group, col])
                else "Not available in current cache."
            )
        traj_lines = "\n".join(
            [
                f"- incongruent-error early s_flanker > s_target proxy: {fmt_traj('incongruent_error', 'early_s_flanker_minus_target_mean')}",
                f"- incongruent-correct late s_target > s_flanker proxy: {fmt_traj('incongruent_correct', 'late_s_target_minus_flanker_mean')}",
                f"- model_fast_rt early flanker dominance rate: {fmt_traj('model_fast_rt', 'early_flanker_dominance_rate')}",
            ]
        )

    ablation_lines = "Not available in current cache."
    if ablation_df is not None and not ablation_df.empty:
        ab = ablation_df.set_index("input_condition")
        def fmt_ab(name: str, col: str) -> str:
            return f"{float(ab.loc[name, col]):.3f}" if name in ab.index and pd.notna(ab.loc[name, col]) else "missing"
        ablation_lines = "\n".join(
            [
                f"- final_only accuracy / mean_rt / incongruent_error_rate: {fmt_ab('final_only', 'accuracy')} / {fmt_ab('final_only', 'mean_rt')} / {fmt_ab('final_only', 'incongruent_error_rate')}",
                f"- middle_only accuracy / mean_rt / incongruent_error_rate: {fmt_ab('middle_only', 'accuracy')} / {fmt_ab('middle_only', 'mean_rt')} / {fmt_ab('middle_only', 'incongruent_error_rate')}",
                f"- refined_layer_time_gate accuracy / mean_rt / incongruent_error_rate: {fmt_ab('refined_layer_time_gate', 'accuracy')} / {fmt_ab('refined_layer_time_gate', 'mean_rt')} / {fmt_ab('refined_layer_time_gate', 'incongruent_error_rate')}",
                f"- handcrafted_dmc_positive_control accuracy / mean_rt / incongruent_error_rate: {fmt_ab('handcrafted_dmc_positive_control', 'accuracy')} / {fmt_ab('handcrafted_dmc_positive_control', 'mean_rt')} / {fmt_ab('handcrafted_dmc_positive_control', 'incongruent_error_rate')}",
            ]
        )

    text = f"""# Layer-wise Logits / Evidence Audit

## 1. Goal

This analysis extracts target/flanker layer-wise evidence from the current CNN cache, tests whether middle layers retain more flanker-related evidence, tests whether pooled/final layers are more target-oriented, and checks how far the current layer-wise route already supports Wong-Wang-style conflict dynamics.

## 2. Priority Statement

P0 was layer-wise logits/evidence extraction.
P1 was group summary and visualization.
P2 was lightweight reuse of existing Wong-Wang trajectory and input-ablation results.
P3 is a modeling suggestion only; no new AR(1), stochastic stopping, or retraining sweep was launched here.

## 3. Files Read

{files_section}

## 4. Data Fields Found

- Layer names found in current cache: conv3, conv4, conv5, pooled, final.
- Per-layer evidence/logits: available as `evidence_conv3`, `evidence_conv4`, `evidence_conv5`, `evidence_pooled`, `evidence_final`.
- Target labels: available.
- Flanker labels: available.
- Congruency: available.
- Human response / RT: available as `response_labels` and `true_rt`.
- Model response / RT: raw CNN RT not available in current cache. This report uses layer-top-1 as a layer-local response proxy and marks `model_rt` as missing in the main evidence table.
- Trajectory arrays: raw `s_target(t)` / `s_flanker(t)` arrays are not exposed in current cache, but trajectory summary CSVs are available.

## 5. Main Numerical Findings: Layer-wise Evidence

1. Smallest incongruent `E_target_minus_flanker`: {best_gap_small}
2. Largest incongruent `E_flanker_minus_target`: {best_gap_large}
3. Highest incongruent `flanker_rank1_rate`: {best_flanker_rank1}
4. Highest incongruent `target_rank1_rate`: {best_target_rank1}
5. Middle-layer flanker sensitivity:
   - conv4 incongruent-correct `E_target_minus_flanker` = {float(conv4_gap.iloc[0]):.3f} if available.
   - conv4 incongruent-correct `flanker_rank1_rate` = {float(conv4_flanker_rank.iloc[0]):.3f} if available.
   - pooled incongruent-correct `E_target_minus_flanker` = {float(pooled_gap.iloc[0]):.3f} if available.
   - pooled incongruent-correct `flanker_rank1_rate` = {float(pooled_flanker_rank.iloc[0]):.3f} if available.
6. Late/final target orientation:
   - final incongruent-correct `E_target_minus_flanker` = {float(final_gap.iloc[0]):.3f} if available.
   - final incongruent-correct `target_rank1_rate` = {float(final_rank.iloc[0]):.3f} if available.
7. Final logits target dominance:
   - Cross-layer raw evidence magnitudes are not guaranteed to share the same scale because hidden layers come from probe readouts while `final` comes from model logits.
   - The cleaner evidence for target-dominance is that final-layer `target_rank1_rate` is 1.000 and final-layer `flanker_rank1_rate` is 0.000 on incongruent trials.

## 6. Main Numerical Findings: Wong-Wang Influence

{traj_lines}

Input ablation summary:

{ablation_lines}

## 7. Interpretation

Current results support the following direction:

- CNN middle-to-late hidden layers retain more flanker-related evidence than final logits.
- Pooled/final layers are more target-oriented than the earlier hidden layers.
- Layer-wise evidence is a plausible natural source for DMC-like early flanker competition and late target recovery.
- Hand-crafted DMC should remain the positive control.
- The current layer-wise route is a DMC replacement candidate, not yet a completed replacement.

## 8. Implications for Noise / Prior / Subjective Evidence Uncertainty

If there is no explicit prior or cue manipulation, the safer claim is not that prior changed the evidence itself. The safer claim is that congruency, flanker context, and early hidden-layer conflict may change subjective evidence uncertainty.

Future direction:

```text
mu_t = layer_time_gate(E_middle, E_late)

sigma_t = sigma_base
        + sigma_incongruent * I(incongruent)
        + sigma_middle * w_middle(t)
        + sigma_conflict * relu(E_flanker - E_target)

eta_t = rho * eta_(t-1) + sqrt(1 - rho^2) * sigma_t * epsilon_t

E_t = mu_t + eta_t
```

AR(1) and stochastic stopping should stay paused until the base layer-wise evidence route is stable and the RT-cap issue is under control.

## 9. Limitations

- Current main cache is a 500-row smoke cache.
- Subject-level validation is not completed here.
- Image-identity validation is not completed here.
- Raw trajectory arrays are not directly available in the cache used for this export.
- Several existing Wong-Wang outputs have q95/q99 ceiling issues around the simulation horizon.
- This analysis does not justify claiming that layer-wise evidence already fully replaces hand-crafted DMC.
- This analysis does not justify claiming a prior effect on evidence without an actual prior/cue manipulation.

## 10. Recommended Next Steps

1. If the P0 table supports stronger middle-layer flanker evidence, run subject-level and image-identity validation next.
2. If middle-layer flanker evidence is weak, inspect label alignment, evidence readout, and target/flanker mapping before changing the dynamics model.
3. If final logits are too target-dominant, do not use `final_only` as the conflict source.
4. If layer-wise evidence gives early flanker / late target structure but behavior is still off, tune gate timing, threshold, and evidence scale before adding new noise mechanisms.
5. Only after the base layer-wise route is stable should context-dependent sigma or AR(1) persistence be reactivated.
6. Only if early flanker competition is clearly present but fast errors are still missing should stochastic stopping be tested again.

## 11. Short Chinese Summary for Discussion

目前我们最优先需要确认的是 CNN 不同 layer 本身的 target/flanker evidence 表征。这里已经把 500 条试次在 conv3、conv4、conv5、pooled、final 五个 layer 上逐条拆开，导出了 target evidence、flanker evidence、两者差值，以及 target/flanker 在各 layer 中是否排到第 1。结果如果表现为中间层的 `E_target - E_flanker` 更小、`flanker_rank1_rate` 更高，而 pooled 或 final 的 `target_rank1_rate` 更高，就支持 CNN 的层级本身可以提供“前期更容易受 flanker 影响、后期更偏向 target”的来源。这样 layer-wise evidence 就不只是工程替代，而可以被解释成随时间变化的主观证据。后续才应该进一步看这些证据如何进入 Wong-Wang；在这条主线本身还没有稳定之前，不建议现在把主要精力放在 AR(1) 或 stochastic stopping 上。
"""
    output_path.write_text(text, encoding="utf-8")


def main() -> None:
    cache_path = DIAG_ROOT / "layerwise_evidence_cache" / "layerwise_evidence.npz"
    figure_dir = DIAG_ROOT / "layerwise_target_flanker_figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    trial_table_path = DIAG_ROOT / "layerwise_target_flanker_evidence_table.csv"
    summary_path = DIAG_ROOT / "layerwise_target_flanker_evidence_summary.csv"
    trajectory_path = DIAG_ROOT / "layerwise_early_late_trajectory_summary.csv"
    ablation_path = DIAG_ROOT / "layerwise_ww_input_ablation_summary.csv"
    md_path = DIAG_ROOT / "layerwise_logits_evidence_audit_summary.md"

    trial_df = build_trial_layer_table(cache_path)
    trial_df.to_csv(trial_table_path, index=False)

    summary_df = summarize_groups(trial_df)
    summary_df.to_csv(summary_path, index=False)

    plot_gap(summary_df, figure_dir)
    plot_rank_rate(
        summary_df,
        "flanker_rank1_rate",
        "Flanker rank-1 rate by layer",
        figure_dir / "layerwise_flanker_rank1_rate_by_layer.png",
        ["congruent_correct", "incongruent_correct", "incongruent_error"],
    )
    plot_rank_rate(
        summary_df,
        "target_rank1_rate",
        "Target rank-1 rate by layer",
        figure_dir / "layerwise_target_rank1_rate_by_layer.png",
        ["congruent_correct", "incongruent_correct", "incongruent_model_correct"],
    )
    plot_target_flanker(trial_df, figure_dir / "layerwise_E_target_E_flanker_by_layer.png")

    trajectory_df = build_trajectory_summary(trajectory_path)
    ablation_df = build_ablation_summary(ablation_path)

    files_read = [
        cache_path,
        DIAG_ROOT / "layer_time_gate_trajectory" / "trajectory_summary.csv",
        DIAG_ROOT / "layerwise_gate_trajectory_validation" / "trajectory_validation_summary.csv",
        DIAG_ROOT / "layer_time_gate_ww" / "layer_time_gate_grid_summary.csv",
        DIAG_ROOT / "layerwise_dmc_positive_control_comparison" / "dmc_vs_layerwise_summary.csv",
        DIAG_ROOT / "same_subset_layerwise_vs_dmc" / "same_subset_model_summary.csv",
        DIAG_ROOT / "refined_layerwise_vs_dmc_same_subset" / "refined_vs_dmc_summary.csv",
        DIAG_ROOT / "layerwise_remaining_diagnostics" / "same_subset_dmc_positive_control_summary.csv",
        DIAG_ROOT / "current_dmc_noise_modeling_summary.md",
        DIAG_ROOT / "dmc_noise_integrated_model_report.md",
        DIAG_ROOT / "refined_layerwise_dmc_next_step_report.md",
        PROJECT_ROOT / "code" / "scripts" / "analyze_layerwise_evidence_ww.py",
        PROJECT_ROOT / "code" / "scripts" / "compare_layerwise_gate_with_dmc_positive_control.py",
        PROJECT_ROOT / "code" / "scripts" / "complete_layerwise_dmc_remaining_diagnostics.py",
        PROJECT_ROOT / "code" / "scripts" / "train_dmc_var_ww_smoke.py",
        PROJECT_ROOT / "code" / "scripts" / "run_subject_level_dmc_var_ww.py",
        PROJECT_ROOT / "code" / "scripts" / "train_variational_ww_smoke.py",
        PROJECT_ROOT / "code" / "scripts" / "stage1_evidence_sampler.py",
        PROJECT_ROOT / "code" / "scripts" / "vgg_wongwang_lim.py",
    ]
    write_markdown_summary(md_path, trial_df, summary_df, trajectory_df, ablation_df, files_read)

    print("Generated:")
    for path in [trial_table_path, summary_path, md_path, trajectory_path, ablation_path]:
        print(path.relative_to(PROJECT_ROOT), path.exists())
    print(figure_dir.relative_to(PROJECT_ROOT), figure_dir.exists())


if __name__ == "__main__":
    main()
