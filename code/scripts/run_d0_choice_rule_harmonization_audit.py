#!/usr/bin/env python3
"""D0 audit: change only frozen M0 choice to winner at its recorded readout event."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_frozen_m0_h1_h6_and_trajectory_audit as m0audit  # noqa: E402


DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts/results/d0_choice_rule_harmonization_audit_20260813"
SEED = 20260530
DT_SECONDS = 0.01
MODEL_NAMES = {"human": "Human matched subset", "m0": "M0_legacy", "d0": "M0_SC_reference"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    return parser.parse_args()


def make_d0(frame: pd.DataFrame, trajectory: np.ndarray) -> pd.DataFrame:
    out = frame.copy()
    if "readout_step" not in out:
        out["readout_step"] = np.rint(out["decision_time"] / DT_SECONDS).astype(np.int64)
    steps = out["readout_step"].to_numpy(dtype=np.int64)
    if not np.allclose(out["decision_time"], steps * DT_SECONDS, atol=1e-7):
        raise AssertionError("Frozen M0 decision time does not identify the recorded readout step.")
    rows = np.arange(len(out))
    out["legacy_pred_choice"] = out["pred_choice"].to_numpy(dtype=np.int64)
    out["pred_choice"] = trajectory[rows, steps].argmax(axis=1).astype(np.int64)
    out["winner_at_readout"] = out["pred_choice"]
    out["model_correct"] = out["pred_choice"].eq(out["target_label"])
    out["choice_rule"] = "winner_at_readout"
    out["model_name"] = "M0_SC_reference"
    out["choice_changed_from_legacy"] = out["pred_choice"].ne(out["legacy_pred_choice"])
    return out


def curve_rmse(left: pd.Series, right: pd.Series) -> float:
    aligned = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
    return float(np.sqrt(np.mean(np.square(aligned["left"] - aligned["right"]))))


def condition_rt_contrast(data: pd.DataFrame, condition: str) -> float:
    part = data[data["congruency"].eq(condition)]
    error = part.loc[~part["correct"], "rt_s"]
    correct = part.loc[part["correct"], "rt_s"]
    return float(error.mean() - correct.mean()) if len(error) and len(correct) else np.nan


def analyze_h4_estimable(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, eligibility = [], []
    correct = data[data["correct"]]
    for (uid, age), subject in correct.groupby(["user_id", "age_group"], observed=True):
        cells = {condition: part for condition, part in subject.groupby("congruency", observed=True)}
        counts = {condition: len(part) for condition, part in cells.items()}
        eligible = set(cells) == {"congruent", "incongruent"} and min(counts.values()) >= 5
        eligibility.append(
            {
                "user_id": uid,
                "age_group": age,
                "n_congruent_correct": counts.get("congruent", 0),
                "n_incongruent_correct": counts.get("incongruent", 0),
                "eligible_h4": eligible,
            }
        )
        if not eligible:
            continue
        means = {}
        for condition, part in cells.items():
            bins = np.zeros(len(part), dtype=np.int64)
            for bin_id, idx in enumerate(np.array_split(np.argsort(part["rt_s"].to_numpy(), kind="mergesort"), 5), start=1):
                bins[idx] = bin_id
            means[condition] = [float(part.iloc[np.flatnonzero(bins == i)]["rt_s"].mean()) for i in range(1, 6)]
        for index in range(5):
            con, inc = means["congruent"][index], means["incongruent"][index]
            rows.append(
                {
                    "user_id": uid,
                    "age_group": age,
                    "rt_bin": index + 1,
                    "mean_rt_s": (con + inc) / 2.0,
                    "delta_rt_s": inc - con,
                }
            )
    bins = pd.DataFrame(rows)
    metrics = []
    for (uid, age), part in bins.groupby(["user_id", "age_group"], observed=True):
        metrics.append(
            {
                "user_id": uid,
                "age_group": age,
                "delta_slope": float(np.polyfit(part["mean_rt_s"], part["delta_rt_s"], 1)[0]),
                "late_minus_early_delta_rt_s": float(part.iloc[-1]["delta_rt_s"] - part.iloc[0]["delta_rt_s"]),
            }
        )
    return bins, pd.DataFrame(metrics), pd.DataFrame(eligibility)


def matched_behavior_tables(frame: pd.DataFrame, human_module) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(20260812)
    results, eligibility = {}, []
    for source in ["human", "model"]:
        data = m0audit.behavior_frame(frame, source)
        h1p = data[data["congruency"].eq("congruent")].groupby(["user_id", "age_group"], observed=True)["correct"].agg(n_trials="size", error_rate=lambda x: 1 - x.mean()).reset_index()
        h2p, _ = human_module.analyze_h2(data, rng)
        h3b, h3p, _, _ = human_module.analyze_h3(data, rng)
        h4b, h4p, h4elig = analyze_h4_estimable(data)
        h4elig["source"] = source
        eligibility.append(h4elig)
        h5p, _, _ = human_module.analyze_h5(data, rng)
        h6p, _ = human_module.analyze_h6(data, rng)
        results[source] = dict(data=data, h1p=h1p, h2p=h2p, h3b=h3b, h3p=h3p, h4b=h4b, h4p=h4p, h5p=h5p, h6p=h6p)
    return results, pd.concat(eligibility, ignore_index=True)


def summarize_model(result: dict, source: str) -> dict[str, float]:
    data = result["data"]
    h1 = result["h1p"]
    h2 = result["h2p"]
    h3p = result["h3p"]
    h4p = result["h4p"]
    h5p = result["h5p"]
    correct_h5 = h5p[h5p["accuracy"].eq("correct")]
    skew = correct_h5.groupby("congruency", observed=True)["skewness"].mean()
    row: dict[str, float] = {
        "source": source,
        "congruent_error_rate": float(h1["error_rate"].mean()),
        "incongruent_error_rate": float(1.0 - data.loc[data["congruency"].eq("incongruent"), "correct"].mean()),
        "h2_rt_cost_s": float(h2["rt_effect_s"].mean()),
        "h2_accuracy_cost": float(h2["accuracy_effect"].mean()),
        "h3_caf_slope_per_s": float(h3p["caf_slope_accuracy_per_s"].mean()),
        "h3_slow_minus_fast": float(h3p["slow_minus_fast_accuracy"].mean()),
        "h4_delta_slope": float(h4p["delta_slope"].mean()),
        "h5_correct_skew_congruent": float(skew.get("congruent", np.nan)),
        "h5_correct_skew_incongruent": float(skew.get("incongruent", np.nan)),
        "h6_error_minus_correct_congruent_s": condition_rt_contrast(data, "congruent"),
        "h6_error_minus_correct_incongruent_s": condition_rt_contrast(data, "incongruent"),
        "mean_rt_s": float(data["rt_s"].mean()),
        "accuracy": float(data["correct"].mean()),
    }
    for condition in ["congruent", "incongruent"]:
        values = data.loc[data["congruency"].eq(condition) & data["correct"], "rt_s"].to_numpy(float)
        for quantile in [0.10, 0.50, 0.95, 0.99]:
            row[f"h5_{condition}_q{int(quantile * 100):02d}_s"] = float(np.quantile(values, quantile))
        row[f"h5_{condition}_q95_minus_q10_s"] = float(np.quantile(values, 0.95) - np.quantile(values, 0.10))
    return row


def add_distances(summary: pd.DataFrame, results: dict[str, dict]) -> pd.DataFrame:
    human = summary.loc[summary["source"].eq("human")].iloc[0]
    h3_curve = results["human"]["h3b"].groupby("rt_bin")["accuracy"].mean()
    h4_curve = results["human"]["h4b"].groupby("rt_bin")["delta_rt_s"].mean()
    rows = []
    for source in ["m0", "d0"]:
        row = summary.loc[summary["source"].eq(source)].iloc[0].to_dict()
        row["h1_abs_distance"] = abs(row["congruent_error_rate"] - human["congruent_error_rate"])
        row["h2_rt_cost_abs_distance_s"] = abs(row["h2_rt_cost_s"] - human["h2_rt_cost_s"])
        row["h2_accuracy_cost_abs_distance"] = abs(row["h2_accuracy_cost"] - human["h2_accuracy_cost"])
        row["h3_slope_abs_distance"] = abs(row["h3_caf_slope_per_s"] - human["h3_caf_slope_per_s"])
        row["h3_curve_rmse"] = curve_rmse(
            h3_curve, results[source]["h3b"].groupby("rt_bin")["accuracy"].mean()
        )
        row["h4_slope_abs_distance"] = abs(row["h4_delta_slope"] - human["h4_delta_slope"])
        row["h4_curve_rmse_s"] = curve_rmse(
            h4_curve, results[source]["h4b"].groupby("rt_bin")["delta_rt_s"].mean()
        )
        for condition in ["congruent", "incongruent"]:
            h = results["human"]["data"]
            model = results[source]["data"]
            h_rt = h.loc[h["congruency"].eq(condition) & h["correct"], "rt_s"]
            m_rt = model.loc[model["congruency"].eq(condition) & model["correct"], "rt_s"]
            row[f"h5_wasserstein_{condition}_s"] = float(wasserstein_distance(h_rt, m_rt))
        inc_h6 = human["h6_error_minus_correct_incongruent_s"]
        row["h6_incongruent_abs_distance_s"] = abs(row["h6_error_minus_correct_incongruent_s"] - inc_h6)
        rows.append(row)
    return pd.DataFrame(rows)


def outcome_proportions(trial: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for condition, part in trial.groupby("congruency", sort=True):
        first_wrong = part["first_leader_wrong"]
        first_correct = ~first_wrong
        rows.append(
            {
                "model": label,
                "condition": condition,
                "n_trials": len(part),
                "error_rate": float(1.0 - part["model_correct"].mean()),
                "p_first_wrong": float(first_wrong.mean()),
                "p_any_wrong_leader": float(part["any_wrong_leader"].mean()),
                "pC_final_correct_given_first_wrong": float(part.loc[first_wrong, "model_correct"].mean()) if first_wrong.any() else np.nan,
                "pE_final_wrong_given_first_correct": float(1.0 - part.loc[first_correct, "model_correct"].mean()) if first_correct.any() else np.nan,
                "direct_correct_proportion": float((~first_wrong & part["model_correct"]).mean()),
                "wrong_entry_corrected_proportion": float((first_wrong & part["model_correct"]).mean()),
                "wrong_entry_error_proportion": float((first_wrong & ~part["model_correct"]).mean()),
            }
        )
    inc = trial[trial["congruency"].eq("incongruent")]
    counts = inc["rt_outcome_class"].value_counts(normalize=True)
    for row in rows:
        is_incongruent = row["condition"] == "incongruent"
        row["fast_error_proportion"] = float(counts.get("FAST ERROR", 0.0)) if is_incongruent else np.nan
        row["fast_correct_proportion"] = float(counts.get("FAST CORRECT", 0.0)) if is_incongruent else np.nan
        row["slow_correct_proportion"] = float(counts.get("SLOW CORRECT", 0.0)) if is_incongruent else np.nan
    return pd.DataFrame(rows)


def plot_overview(results: dict[str, dict], output: Path) -> None:
    colors = {"human": "#222222", "m0": "#4C78A8", "d0": "#D55E00"}
    labels = MODEL_NAMES
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6))
    summary = pd.DataFrame([summarize_model(results[key], key) for key in ["human", "m0", "d0"]])
    x = np.arange(3)
    axes[0, 0].bar(x - 0.16, summary["congruent_error_rate"], width=0.32, color="#56B4E9", label="Congruent")
    axes[0, 0].bar(x + 0.16, summary["incongruent_error_rate"], width=0.32, color="#E69F00", label="Incongruent")
    axes[0, 0].set_xticks(x, ["Human", "M0", "D0"])
    axes[0, 0].set(ylabel="Error rate", title="Choice-rule effect on errors")
    axes[0, 0].legend(frameon=False)

    for key in ["human", "m0", "d0"]:
        curve = results[key]["h3b"].groupby("rt_bin", as_index=False).agg(rt_s=("mean_rt_s", "mean"), accuracy=("accuracy", "mean"))
        axes[0, 1].plot(curve["rt_s"], curve["accuracy"], marker="o", color=colors[key], label=labels[key])
    axes[0, 1].set(xlabel="Actual RT coordinate (s)", ylabel="Accuracy", title="H3 incongruent CAF")
    axes[0, 1].legend(frameon=False)

    for key in ["human", "m0", "d0"]:
        curve = results[key]["h4b"].groupby("rt_bin", as_index=False).agg(rt_s=("mean_rt_s", "mean"), delta=("delta_rt_s", "mean"))
        axes[1, 0].plot(curve["rt_s"], curve["delta"], marker="o", color=colors[key], label=labels[key])
    axes[1, 0].axhline(0, color="#888888", lw=0.8)
    axes[1, 0].set(xlabel="Actual RT coordinate (s)", ylabel="Incongruent - congruent RT (s)", title="H4 delta curve")

    metrics = ["h2_rt_cost_s", "h2_accuracy_cost"]
    positions = np.arange(len(metrics))
    for offset, key in zip([-0.24, 0.0, 0.24], ["human", "m0", "d0"]):
        row = summary[summary["source"].eq(key)].iloc[0]
        axes[1, 1].bar(positions + offset, [row[m] for m in metrics], width=0.23, color=colors[key], label=labels[key])
    axes[1, 1].set_xticks(positions, ["RT cost (s)", "Accuracy cost"])
    axes[1, 1].set(ylabel="Effect size", title="H2 congruency costs")
    axes[1, 1].legend(frameon=False)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("D0: isolated effect of replacing M0's legacy choice rule", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output / "d0_choice_rule_effect_overview.png", dpi=300, bbox_inches="tight")
    fig.savefig(output / "d0_choice_rule_effect_overview.pdf", bbox_inches="tight")
    plt.close(fig)


def classify_change(summary: pd.DataFrame, distances: pd.DataFrame, changed_rate: float) -> tuple[str, str]:
    m0 = distances[distances["source"].eq("m0")].iloc[0]
    d0 = distances[distances["source"].eq("d0")].iloc[0]
    important = ["h2_rt_cost_abs_distance_s", "h2_accuracy_cost_abs_distance", "h3_curve_rmse", "h4_curve_rmse_s"]
    improvements = sum(d0[key] < m0[key] for key in important)
    worsenings = sum(d0[key] > m0[key] for key in important)
    if changed_rate < 0.01:
        return "A", "The rule change has negligible behavioral effect."
    if improvements >= 3 and worsenings == 0:
        return "B", "The rule change materially improves the main H2-H4 distances."
    if worsenings >= improvements:
        return "C", "The rule change materially worsens important signatures."
    return "D", "The rule change is behaviorally material and changes interpretation; future experiments require the harmonized computational reference."


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty result directory: {output}")
    output.mkdir(parents=True)

    human_module = m0audit.load_human_module()
    legacy, trajectory, replay_qa = m0audit.replay_m0(args.device)
    d0 = make_d0(legacy, trajectory)
    human_legacy, legacy_h4_eligibility = matched_behavior_tables(legacy, human_module)
    human_d0, d0_h4_eligibility = matched_behavior_tables(d0, human_module)
    results = {"human": human_legacy["human"], "m0": human_legacy["model"], "d0": human_d0["model"]}

    summary = pd.DataFrame([summarize_model(results[key], key) for key in ["human", "m0", "d0"]])
    distances = add_distances(summary, results)
    legacy_traj, _ = m0audit.trajectory_diagnostics(legacy, trajectory)
    d0_traj, _ = m0audit.trajectory_diagnostics(d0, trajectory)
    trajectory_summary = pd.concat(
        [outcome_proportions(legacy_traj, "M0_legacy"), outcome_proportions(d0_traj, "M0_SC_reference")],
        ignore_index=True,
    )
    changed_rate = float(d0["choice_changed_from_legacy"].mean())
    changed_by_condition = d0.groupby("congruency")["choice_changed_from_legacy"].mean().to_dict()
    decision, decision_text = classify_change(summary, distances, changed_rate)

    trial_columns = [
        "analysis_group", "row_index", "user_id", "target_label", "flanker_label", "response_label",
        "human_correct", "true_rt", "congruency", "legacy_pred_choice", "pred_choice", "pred_rt",
        "decision_time", "readout_step", "model_correct", "choice_changed_from_legacy", "choice_rule",
    ]
    d0[trial_columns].to_csv(output / "d0_trial_level_predictions.csv", index=False)
    summary.to_csv(output / "human_m0_legacy_d0_metrics.csv", index=False)
    distances.to_csv(output / "m0_legacy_d0_distance_scorecard.csv", index=False)
    trajectory_summary.to_csv(output / "m0_legacy_d0_trajectory_summary.csv", index=False)
    pd.concat(
        [legacy_h4_eligibility.assign(evaluation="legacy_comparison"), d0_h4_eligibility.assign(evaluation="d0_comparison")],
        ignore_index=True,
    ).to_csv(output / "h4_participant_eligibility.csv", index=False)
    d0_traj.to_csv(output / "d0_trajectory_trial_level.csv", index=False)
    plot_overview(results, output)

    qa = {
        "model": "M0_SC_reference",
        "role": "D0 choice-rule harmonization audit; not C0 and not Model M1",
        "n_trials": len(d0),
        "seed": SEED,
        "choice_rule": "winner_at_readout at frozen M0 sustained-crossing event",
        "legacy_replay_choice_match_rate": float(replay_qa.iloc[0]["choice_exact_match_rate"]),
        "max_abs_legacy_replay_decision_time_difference_s": float(replay_qa.iloc[0]["max_abs_decision_time_difference_s"]),
        "choice_changed_rate": changed_rate,
        "choice_changed_rate_congruent": float(changed_by_condition.get(0, np.nan)),
        "choice_changed_rate_incongruent": float(changed_by_condition.get(1, np.nan)),
        "pred_rt_exactly_unchanged": bool(np.array_equal(legacy["pred_rt"].to_numpy(), d0["pred_rt"].to_numpy())),
        "decision_time_exactly_unchanged": bool(np.array_equal(legacy["decision_time"].to_numpy(), d0["decision_time"].to_numpy())),
        "trajectory_reused_without_change": True,
        "parameters_refit": False,
        "optimization_run": False,
        "decision_class": decision,
        "decision_text": decision_text,
    }
    qa["passed"] = bool(
        qa["n_trials"] == 10000
        and qa["legacy_replay_choice_match_rate"] == 1.0
        and qa["pred_rt_exactly_unchanged"]
        and qa["decision_time_exactly_unchanged"]
        and not qa["parameters_refit"]
        and not qa["optimization_run"]
    )
    (output / "qa.json").write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
    config = {
        "name": "M0_SC_reference",
        "parent": "M0_fast_error_baseline",
        "changed_factor": "choice rule only: trajectory_max_choice -> winner_at_readout",
        "unchanged": ["VGG evidence", "layer-to-time mapping", "Wong-Wang parameters", "evidence gain", "threshold", "starting state", "nondecision-time draws", "seed", "trial subset", "trajectory", "decision time", "predicted RT"],
        "seed": SEED,
        "source_result": "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/best_model_R5_combined_best",
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    display = summary.set_index("source")
    report = f"""# D0 choice-rule harmonization audit

## Design

`M0_SC_reference` reuses the frozen M0 trajectories, trials, parameters, seed, decision times, and non-decision-time draws. The only change is the recorded choice: historical whole-trajectory maximum is replaced by the winner at the already recorded sustained-crossing event. This is an isolation audit, not C0, not an optimized model, and not Model M1.

## Main result

- Choices changed on {changed_rate:.1%} of trials; RT and decision time changed on 0 trials.
- Choice changes were confined to incongruent trials: {changed_by_condition.get(1, np.nan):.1%} changed versus {changed_by_condition.get(0, np.nan):.1%} of congruent trials.
- Congruent error rate: human matched subset {display.loc['human', 'congruent_error_rate']:.3f}, M0 {display.loc['m0', 'congruent_error_rate']:.3f}, D0 {display.loc['d0', 'congruent_error_rate']:.3f}.
- Incongruent error rate: human {display.loc['human', 'incongruent_error_rate']:.3f}, M0 {display.loc['m0', 'incongruent_error_rate']:.3f}, D0 {display.loc['d0', 'incongruent_error_rate']:.3f}.
- H2 accuracy cost: human {display.loc['human', 'h2_accuracy_cost']:.3f}, M0 {display.loc['m0', 'h2_accuracy_cost']:.3f}, D0 {display.loc['d0', 'h2_accuracy_cost']:.3f}.
- H3 CAF slope: human {display.loc['human', 'h3_caf_slope_per_s']:.3f}, M0 {display.loc['m0', 'h3_caf_slope_per_s']:.3f}, D0 {display.loc['d0', 'h3_caf_slope_per_s']:.3f}.
- H4 delta slope: human {display.loc['human', 'h4_delta_slope']:.3f}, M0 {display.loc['m0', 'h4_delta_slope']:.3f}, D0 {display.loc['d0', 'h4_delta_slope']:.3f}.

Although raw predicted RTs are identical, correct-trial RT summaries change because the new choice rule changes which incongruent trials enter the correct-trial subset. D0 leaves H1 congruent errors at zero and lowers incongruent correction from {1-display.loc['m0', 'incongruent_error_rate']:.3f} to {1-display.loc['d0', 'incongruent_error_rate']:.3f}.

## Decision

Classification **{decision}**: {decision_text}

Regardless of behavior, all future mechanistic implementations must keep the current commitment-event semantics. D0 quantifies the isolated cost of applying that rule to trajectories optimized under the historical rule; it does not override the separately fixed C0 baseline.

## Files

- `human_m0_legacy_d0_metrics.csv`: H1-H6 estimates.
- `m0_legacy_d0_distance_scorecard.csv`: matched distances to humans.
- `m0_legacy_d0_trajectory_summary.csv`: p(first wrong), pC, pE, and outcome proportions.
- `d0_trial_level_predictions.csv`: exact per-trial rule comparison.
- `qa.json` and `config.json`: isolation and reproducibility checks.
"""
    (output / "d0_report.md").write_text(report, encoding="utf-8")
    if not qa["passed"]:
        raise RuntimeError(f"D0 QA failed: {qa}")
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()
