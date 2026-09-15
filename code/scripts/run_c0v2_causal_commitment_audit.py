#!/usr/bin/env python3
"""Establish C0v2 by changing only the sustained-window timestamp semantics."""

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
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from canonical_choice_rt import CANONICAL_CHOICE_RULE, apply_canonical_readout  # noqa: E402
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig  # noqa: E402
from run_c0_canonical_h1_h6_audit import (  # noqa: E402
    BASE,
    SAVED_PATH,
    normalize_layers,
    raw_layer_arrays,
    simulate_group,
)
from run_representative_extreme_age_subset_fitting import load_trial_cache  # noqa: E402

OUT = ROOT / "artifacts/results/c0v2_causal_commitment_baseline_20260813_v2"
ALL_AGE_OLD = ROOT / "artifacts/results/all_age_groups_20260806/all_age_model_update_20260807/results/updated_model_trial_level_predictions.csv"
AGE_ORDER = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    return parser.parse_args()


def replay_core(device: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict]:
    manifest = json.loads((ROOT / "configs/canonical_baseline_manifest.json").read_text())
    assert manifest["model_id"] == "C0v2_causal_commitment_baseline"
    cache = load_trial_cache(BASE)
    normalized = normalize_layers(raw_layer_arrays(cache), "per_layer_gap_scale")
    frames, trajectories = [], []
    for group in ["young_20_29", "older_80_89"]:
        frame, outputs = simulate_group(group, cache, normalized, manifest, device)
        frames.append(frame)
        trajectories.append(np.asarray(outputs["trajectory"], dtype=np.float32))
    new = pd.concat(frames, ignore_index=True)
    trajectory = np.concatenate(trajectories)
    old = pd.read_csv(SAVED_PATH)
    old["user_id"] = old["user_id"].astype(str)
    new["user_id"] = new["user_id"].astype(str)
    stable = ["analysis_group", "row_index", "user_id", "target_label", "flanker_label", "response_label", "congruency"]
    assert len(old) == len(new) == 10_000
    assert all(np.array_equal(old[c].to_numpy(), new[c].to_numpy()) for c in stable)
    identity = identity_gate(new, trajectory, manifest)
    return old, new, trajectory, identity


def identity_gate(frame: pd.DataFrame, trajectory: np.ndarray, manifest: dict) -> dict:
    n = len(frame)
    event = np.zeros(n, bool)
    mutation = np.zeros(n, bool)
    prefix = np.zeros(n, bool)
    window = np.zeros(n, bool)
    event_choice = np.zeros(n, bool)
    event_time = np.zeros(n, bool)
    dt = float(manifest["time_grid"]["dt_seconds"])
    for group, indices in frame.groupby("analysis_group", sort=False).groups.items():
        idx = np.asarray(indices, int)
        states = trajectory[idx]
        cfg_data = manifest["group_parameters"][str(group)]
        k = int(cfg_data["sustained_k"])
        threshold = float(cfg_data["threshold"])
        margin = float(cfg_data["margin"])
        cfg = ReadoutConfig("sustained_crossing", min_decision_time=float(cfg_data["min_decision_time_seconds"]), sustained_k=k, margin=margin)
        start = frame.loc[idx, "window_start_step"].to_numpy(int)
        commit = frame.loc[idx, "commitment_step"].to_numpy(int)
        choice = frame.loc[idx, "pred_choice"].to_numpy(int)
        rows = np.arange(len(idx))
        event[idx] = commit == start + k - 1
        event_choice[idx] = choice == states[rows, commit].argmax(axis=1)
        event_time[idx] = np.isclose(frame.loc[idx, "decision_time"].to_numpy(float), commit * dt, atol=1e-7)
        top2 = np.sort(states, axis=2)[:, :, -2:]
        leaders = states.argmax(axis=2)
        for local, (s, c, winner) in enumerate(zip(start, commit, choice)):
            win = slice(s, c + 1)
            window[idx[local]] = (
                c - s + 1 == k
                and np.all(leaders[local, win] == winner)
                and np.all(top2[local, win, 1] > threshold)
                and np.all(top2[local, win, 1] - top2[local, win, 0] >= margin)
            )
        mutated = states.copy()
        for local, (c, winner) in enumerate(zip(commit, choice)):
            alternative = (winner + 1) % states.shape[2]
            mutated[local, c + 1 :, :] = -10.0
            mutated[local, c + 1 :, alternative] = 10.0
        base = frame.loc[idx, ["target_label"]].reset_index(drop=True)
        reread = apply_canonical_readout(base, {"trajectory": mutated, "evidence_traj": mutated}, cfg=cfg, threshold=threshold, dt_ms=int(round(dt * 1000)), t0_seconds=0.0)
        mutation[idx] = (reread["commitment_step"].to_numpy(int) == commit) & (reread["pred_choice"].to_numpy(int) == choice)
        for local, c in enumerate(commit):
            state_prefix = states[local : local + 1, : c + 1]
            one = apply_canonical_readout(base.iloc[[local]].reset_index(drop=True), {"trajectory": state_prefix, "evidence_traj": state_prefix}, cfg=cfg, threshold=threshold, dt_ms=int(round(dt * 1000)), t0_seconds=0.0)
            prefix[idx[local]] = (
                int(one.loc[0, "commitment_step"]) == c
                and int(one.loc[0, "pred_choice"]) == choice[local]
                and np.isclose(float(one.loc[0, "decision_time"]), c * dt)
            )
    qa = {
        "model_id": "C0v2_causal_commitment_baseline",
        "n_trials": n,
        "zero_based_indexing": True,
        "event_consistency_all_trials": bool(event.all() and event_choice.all() and event_time.all()),
        "choice_is_winner_at_commitment_all_trials": bool(event_choice.all()),
        "decision_time_equals_commitment_step_times_dt_all_trials": bool(event_time.all()),
        "postcommitment_mutation_invariant_all_trials": bool(mutation.all()),
        "postcommitment_mutation_agreement_rate": float(mutation.mean()),
        "prefix_sufficiency_all_trials": bool(prefix.all()),
        "prefix_sufficiency_agreement_rate": float(prefix.mean()),
        "sustained_window_valid_all_trials": bool(window.all()),
        "whole_trajectory_choice_used": False,
        "parameters_refit": False,
        "optimization_run": False,
    }
    qa["passed"] = all(qa[key] for key in ["event_consistency_all_trials", "postcommitment_mutation_invariant_all_trials", "prefix_sufficiency_all_trials", "sustained_window_valid_all_trials"]) and not qa["whole_trajectory_choice_used"]
    return qa


def add_condition(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["condition"] = np.where(out["congruency"].astype(int).eq(0), "congruent", "incongruent")
    return out


def caf(frame: pd.DataFrame, model: str, age_col: str = "analysis_group") -> pd.DataFrame:
    rows = []
    inc = frame[frame["condition"].eq("incongruent")].copy()
    for age, part in inc.groupby(age_col, sort=False):
        order = np.argsort(part["pred_rt"].to_numpy(float), kind="mergesort")
        for bin_id, positions in enumerate(np.array_split(order, 5), 1):
            cell = part.iloc[positions]
            rows.append({"model": model, "age_group": age, "rt_bin": bin_id, "n": len(cell), "mean_rt_s": cell["pred_rt"].mean(), "accuracy": cell["model_correct"].mean()})
    return pd.DataFrame(rows)


def summary(frame: pd.DataFrame, model: str, age_col: str = "analysis_group") -> pd.DataFrame:
    return frame.groupby([age_col, "condition"], sort=False).agg(n=("model_correct", "size"), mean_rt_s=("pred_rt", "mean"), accuracy=("model_correct", "mean")).reset_index().rename(columns={age_col: "age_group"}).assign(model=model)


def human_summary(frame: pd.DataFrame, age_col: str, rt_col: str, correct_col: str) -> pd.DataFrame:
    return frame.groupby([age_col, "condition"], sort=False).agg(n=(correct_col, "size"), mean_rt_s=(rt_col, "mean"), accuracy=(correct_col, "mean")).reset_index().rename(columns={age_col: "age_group"}).assign(model="Human")


def h2_h4_h5(frame: pd.DataFrame, model: str, age_col: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    h2_rows, h4_rows, h5_rows = [], [], []
    for age, age_part in frame.groupby(age_col, sort=False):
        con = age_part[age_part.condition.eq("congruent")]
        inc = age_part[age_part.condition.eq("incongruent")]
        h2_rows.append({"model": model, "age_group": age, "h2_rt_cost_s": inc.pred_rt.mean() - con.pred_rt.mean(), "h2_accuracy_cost": con.model_correct.mean() - inc.model_correct.mean()})
        for condition, part in age_part.groupby("condition", sort=False):
            correct = part.loc[part.model_correct, "pred_rt"].dropna().to_numpy(float)
            h5_rows.append({"model": model, "age_group": age, "condition": condition, "n_correct": len(correct), "mean_rt_s": np.mean(correct), "sd_rt_s": np.std(correct, ddof=1), "q10_s": np.quantile(correct, .1), "q50_s": np.quantile(correct, .5), "q90_s": np.quantile(correct, .9), "q95_s": np.quantile(correct, .95)})
        participant_curves = []
        for uid, person in age_part[age_part.model_correct].groupby("user_id", sort=False):
            cells = {}
            for condition, cell in person.groupby("condition", sort=False):
                if len(cell) < 5:
                    continue
                cells[condition] = [chunk.pred_rt.mean() for chunk in np.array_split(cell.sort_values("pred_rt", kind="mergesort"), 5)]
            if set(cells) == {"congruent", "incongruent"}:
                participant_curves.append(np.asarray(cells["incongruent"]) - np.asarray(cells["congruent"]))
        if participant_curves:
            curve = np.mean(participant_curves, axis=0)
            h4_rows.extend({"model": model, "age_group": age, "rt_bin": i + 1, "delta_rt_s": value, "n_participants": len(participant_curves)} for i, value in enumerate(curve))
    return pd.DataFrame(h2_rows), pd.DataFrame(h4_rows), pd.DataFrame(h5_rows)


def make_all_age_v2() -> tuple[pd.DataFrame, pd.DataFrame]:
    old = pd.read_csv(ALL_AGE_OLD)
    new = old.copy()
    crossed = new["crossed"].astype(bool)
    k = new["sustained_k"].astype(int)
    shift_steps = np.where(crossed, k - 1, 0)
    new["window_start_step"] = new["readout_step"].astype(int)
    new["commitment_step"] = new["readout_step"].astype(int) + shift_steps
    new["readout_step"] = new["commitment_step"]
    raw_shift = shift_steps * 0.01
    scaled_shift = raw_shift * new["decision_time_scale"].astype(float)
    new["raw_decision_time"] = new["raw_decision_time"].astype(float) + raw_shift
    new["decision_time"] = new["decision_time"].astype(float) + scaled_shift
    new.loc[crossed, "pred_rt"] = new.loc[crossed, "pred_rt"].astype(float) + scaled_shift[crossed]
    new["choice_rule"] = CANONICAL_CHOICE_RULE
    new["commitment_timestamp_semantics"] = "sustained_window_completion"
    new["model_name"] = "C0v2_causal_commitment_all_age_extension"
    return old, new


def compare(old: pd.DataFrame, new: pd.DataFrame, age_col: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    old, new = add_condition(old), add_condition(new)
    summaries = pd.concat([summary(old, "C0", age_col), summary(new, "C0v2", age_col)], ignore_index=True)
    curves = pd.concat([caf(old, "C0", age_col), caf(new, "C0v2", age_col)], ignore_index=True)
    shift = new["pred_rt"].to_numpy(float) - old["pred_rt"].to_numpy(float)
    report = {
        "n_trials": len(old),
        "choice_preservation_rate": float(np.mean(old["pred_choice"].to_numpy() == new["pred_choice"].to_numpy())),
        "choices_changed_rate": float(np.mean(old["pred_choice"].to_numpy() != new["pred_choice"].to_numpy())),
        "commitment_steps_changed_rate": float(np.mean(old["readout_step"].to_numpy() != new["readout_step"].to_numpy())),
        "mean_pred_rt_shift_s": float(np.nanmean(shift)),
        "pred_rt_shift_distribution_s": {str(k): int(v) for k, v in pd.Series(np.round(shift, 8)).value_counts().sort_index().items()},
        "accuracy_preserved_exactly": bool(np.array_equal(old["model_correct"].to_numpy(), new["model_correct"].to_numpy())),
        "congruent_error_rate_old": float(1 - old.loc[old["condition"].eq("congruent"), "model_correct"].mean()),
        "congruent_error_rate_c0v2": float(1 - new.loc[new["condition"].eq("congruent"), "model_correct"].mean()),
    }
    old_caf = curves[curves.model.eq("C0")].sort_values(["age_group", "rt_bin"])
    new_caf = curves[curves.model.eq("C0v2")].sort_values(["age_group", "rt_bin"])
    report["h3_caf_accuracy_exact_match"] = bool(np.array_equal(old_caf.accuracy.to_numpy(), new_caf.accuracy.to_numpy()))
    report["h3_caf_max_abs_accuracy_change"] = float(np.max(np.abs(old_caf.accuracy.to_numpy() - new_caf.accuracy.to_numpy())))
    report["rt_wasserstein_shift_s"] = float(wasserstein_distance(old["pred_rt"].dropna(), new["pred_rt"].dropna()))
    return summaries, curves, report


def plot_age(summaries: pd.DataFrame, curves: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    styles = {"Human": ("#222222", ":"), "C0": ("#4C78A8", "--"), "C0v2": ("#D55E00", "-")}
    for model, part in summaries[summaries.model.ne("Human")].groupby("model"):
        age = part.groupby("age_group", sort=False).agg(mean_rt_s=("mean_rt_s", "mean"), accuracy=("accuracy", "mean")).reindex(AGE_ORDER).reset_index()
        color, ls = styles[model]
        axes[0, 0].plot(age.age_group, age.mean_rt_s, marker="o", color=color, ls=ls, label=model)
        axes[0, 1].plot(age.age_group, age.accuracy, marker="o", color=color, ls=ls, label=model)
    for model, part in curves.groupby("model"):
        color, ls = styles[model]
        mean = part.groupby("rt_bin").agg(rt=("mean_rt_s", "mean"), accuracy=("accuracy", "mean"))
        axes[1, 0].plot(mean.rt, mean.accuracy, marker="o", color=color, ls=ls, label=model)
    for model, part in summaries.groupby("model"):
        color, ls = styles[model]
        inc = part[part.condition.eq("incongruent")].set_index("age_group").reindex(AGE_ORDER)
        axes[1, 1].plot(inc.index, inc.mean_rt_s, marker="o", color=color, ls=ls, label=model)
    axes[0, 0].set(title="Mean RT by age", ylabel="RT (s)")
    axes[0, 1].set(title="Accuracy by age", ylabel="Accuracy")
    axes[1, 0].set(title="Incongruent CAF", xlabel="Actual RT (s)", ylabel="Accuracy")
    axes[1, 1].set(title="Incongruent mean RT by age", ylabel="RT (s)")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    old, new, _, identity = replay_core(args.device)
    if not identity["passed"]:
        (args.output_dir / "qa.json").write_text(json.dumps(identity, indent=2) + "\n")
        raise SystemExit("FAIL — CANONICAL IDENTITY STILL UNSATISFIED")
    core_summary, core_caf, core_report = compare(old, new, "analysis_group")
    old_all, new_all = make_all_age_v2()
    all_summary, all_caf, all_report = compare(old_all, new_all, "age_group")
    old = add_condition(old)
    new = add_condition(new)
    old_all = add_condition(old_all)
    new_all = add_condition(new_all)
    core_h2, core_h4, core_h5 = [], [], []
    all_h2, all_h4, all_h5 = [], [], []
    for model, frame in [("C0", old), ("C0v2", new)]:
        a, b, c = h2_h4_h5(frame, model, "analysis_group"); core_h2.append(a); core_h4.append(b); core_h5.append(c)
    for model, frame in [("C0", old_all), ("C0v2", new_all)]:
        a, b, c = h2_h4_h5(frame, model, "age_group"); all_h2.append(a); all_h4.append(b); all_h5.append(c)
    human_age = human_summary(old_all, "age_group", "human_rt", "human_correct")
    all_summary = pd.concat([human_age, all_summary], ignore_index=True)
    new.to_csv(args.output_dir / "c0v2_core_trial_level_predictions.csv", index=False)
    new_all.to_csv(args.output_dir / "c0v2_all_age_trial_level_predictions.csv", index=False)
    core_summary.to_csv(args.output_dir / "c0_vs_c0v2_core_condition_summary.csv", index=False)
    core_caf.to_csv(args.output_dir / "c0_vs_c0v2_core_caf.csv", index=False)
    all_summary.to_csv(args.output_dir / "c0_vs_c0v2_all_age_condition_summary.csv", index=False)
    all_caf.to_csv(args.output_dir / "c0_vs_c0v2_all_age_caf.csv", index=False)
    pd.concat(core_h2).to_csv(args.output_dir / "c0_vs_c0v2_core_h2.csv", index=False)
    pd.concat(core_h4).to_csv(args.output_dir / "c0_vs_c0v2_core_h4_delta.csv", index=False)
    pd.concat(core_h5).to_csv(args.output_dir / "c0_vs_c0v2_core_h5_distributions.csv", index=False)
    pd.concat(all_h2).to_csv(args.output_dir / "c0_vs_c0v2_all_age_h2.csv", index=False)
    pd.concat(all_h4).to_csv(args.output_dir / "c0_vs_c0v2_all_age_h4_delta.csv", index=False)
    pd.concat(all_h5).to_csv(args.output_dir / "c0_vs_c0v2_all_age_h5_distributions.csv", index=False)
    qa = {**identity, "core_preservation": core_report, "all_age_preservation": all_report, "final_decision": "PASS — CAUSAL CANONICAL BASELINE ESTABLISHED"}
    (args.output_dir / "qa.json").write_text(json.dumps(qa, indent=2) + "\n")
    plot_age(all_summary, all_caf, args.output_dir / "c0_vs_c0v2_age_preservation.png")
    report = f"""# C0v2 causal commitment baseline\n\n## Decision\n\n**PASS — CAUSAL CANONICAL BASELINE ESTABLISHED**\n\nOld C0 recorded the zero-based start of a qualifying `sustained_k=2` window. C0v2 records its inclusive completion: `commitment_step = window_start_step + sustained_k - 1`. Choice is the winner at that same completion event and decision time is `commitment_step × 0.01 s`. `sustained_k` and every model parameter remain unchanged.\n\nAll {identity['n_trials']:,} fixed core trials passed event consistency, post-commitment mutation invariance ({identity['postcommitment_mutation_agreement_rate']:.1%}), prefix sufficiency ({identity['prefix_sufficiency_agreement_rate']:.1%}), and full sustained-window validity. No whole-trajectory choice entered the C0v2 path.\n\nCore choice preservation was {core_report['choice_preservation_rate']:.1%}; the mean RT shift was {core_report['mean_pred_rt_shift_s']*1000:.1f} ms. H3 CAF accuracy was exactly preserved: {core_report['h3_caf_accuracy_exact_match']}. Congruent error rate remained {core_report['congruent_error_rate_c0v2']:.1%}.\n\nThe seven-age descriptive extension preserved choices and accuracy at {all_report['choice_preservation_rate']:.1%}; its calibrated mean RT shift was {all_report['mean_pred_rt_shift_s']*1000:.1f} ms. The only RT-distribution change is the fixed semantic translation induced by completing the existing sustained window; Wasserstein shift was {all_report['rt_wasserstein_shift_s']*1000:.1f} ms.\n\nNo evidence, accumulator setting, threshold, gain, starting state, non-decision-time draw, seed, or age parameter was changed or fitted. The next separate task is **C0v2 Human H1-H6 Audit and Commitment-Consistent Trajectory Audit**. Model M1 was not created.\n"""
    (args.output_dir / "REPORT.md").write_text(report)
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()
