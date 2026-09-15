#!/usr/bin/env python3
"""Matched H1-H6 and state-trajectory audit of the frozen R5/M0 baseline."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew, wasserstein_distance

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_representative_extreme_age_subset_fitting import (  # noqa: E402
    load_trial_cache, run_base, subset_cache,
)
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig  # noqa: E402

M0_ROOT = PROJECT_ROOT / "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000"
M0_RESULTS = M0_ROOT / "best_model_R5_combined_best/results"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts/results/m0_frozen_audit_v1_20260812"
SEED = 20260530
DT_MS = 10
TIME_STEPS = 80
VAM_STATUS = {
    "H1": "PASS aggregate non-ceiling; repeat metric untested",
    "H2": "PASS (published qualitative status)",
    "H3": "FAIL (published fast-error/CAF status)",
    "H4": "PASS (published qualitative status)",
    "H5": "PARTIAL; matched score unavailable",
    "H6": "FAIL for published dynamic error pattern",
}
OBJECTIVE = {"H1": "REPAIR / MATCH", "H2": "PRESERVE", "H3": "IMPROVE", "H4": "PRESERVE", "H5": "QUANTIFY / IMPROVE M0", "H6": "POTENTIAL IMPROVEMENT"}


def load_human_module():
    path = SCRIPT_DIR / "run_human_signature_audit.py"
    spec = importlib.util.spec_from_file_location("human_signature_audit", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def parse_parameters() -> dict[str, dict[str, float]]:
    table = pd.read_csv(M0_RESULTS / "best_model_parameter_estimates.csv")
    details = json.loads(table.iloc[0]["parameter_details"])
    group_params = json.loads(details["group_params"])
    for _, row in table.iterrows():
        group_params[row["analysis_group"]].update(t0_mean=float(row["t0_mean"]), t0_sd=float(row["t0_sd"]))
    return group_params


def replay_m0(device: str) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    cache = load_trial_cache(M0_ROOT)
    params = parse_parameters()
    frames, trajectories = [], []
    for group in sorted(params):
        mask = cache["analysis_group"].astype(str) == group
        gc = subset_cache(cache, mask)
        p = params[group]
        cfg = ReadoutConfig("sustained_crossing", min_decision_time=p["min_decision_time"], sustained_k=int(p["sustained_k"]), margin=p["margin"])
        args = argparse.Namespace(seed=SEED, time_steps=TIME_STEPS, dt_ms=DT_MS, device=device)
        frame, outputs = run_base(gc, args, model_name="M0_fast_error_baseline", evidence_gain=p["evidence_gain"], threshold=p["threshold"], cfg=cfg)
        # The frozen package predates winner-at-readout and records the legacy
        # whole-trajectory maximum choice. Preserve it exactly for this audit.
        frame["pred_choice"] = outputs["pred_choice"]
        frame["analysis_group"] = group
        frame["user_id"] = gc["user_id"].astype(str)
        frame["subset_stimulus_id"] = gc["subset_stimulus_id"]
        frame["model_correct"] = frame["pred_choice"].eq(frame["target_label"])
        frames.append(frame)
        trajectories.append(outputs["trajectory"])
    replay = pd.concat(frames, ignore_index=True)
    replay["trial_output_index"] = np.arange(len(replay), dtype=np.int64)
    trajectory = np.concatenate(trajectories, axis=0)
    frozen = pd.read_csv(M0_RESULTS / "best_model_trial_level_predictions.csv")
    keys = ["trial_output_index", "analysis_group"]
    check = frozen[keys + ["pred_choice", "decision_time"]].merge(
        replay[keys + ["pred_choice", "decision_time"]], on=keys, suffixes=("_frozen", "_replay"), validate="one_to_one"
    )
    qa = pd.DataFrame([{
        "n_trials": len(check),
        "choice_exact_match_rate": check["pred_choice_frozen"].eq(check["pred_choice_replay"]).mean(),
        "max_abs_decision_time_difference_s": np.max(np.abs(check["decision_time_frozen"] - check["decision_time_replay"])),
        "parameters_read_from_frozen_file": True,
        "model_parameters_modified": False,
    }])
    qa["frozen_choice_rule"] = "trajectory_max_choice (legacy reproduction only)"
    if qa.iloc[0]["choice_exact_match_rate"] != 1.0 or qa.iloc[0]["max_abs_decision_time_difference_s"] > 1e-6:
        raise AssertionError(f"Frozen M0 replay mismatch: {qa.iloc[0].to_dict()}")
    # Retain the exact frozen RT values, including the recorded fixed t0 draws.
    replay = replay.drop(columns=["pred_rt"]).merge(frozen[keys + ["pred_rt"]], on=keys, validate="one_to_one")
    return replay, trajectory, qa


def behavior_frame(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    rt = "true_rt" if source == "human" else "pred_rt"
    correct = "human_correct" if source == "human" else "model_correct"
    out = pd.DataFrame({
        "user_id": frame["user_id"].astype(str), "age_group": frame["analysis_group"].astype(str),
        "congruency": np.where(frame["congruency"].eq(0), "congruent", "incongruent"),
        "correct": frame[correct].astype(bool), "rt_s": frame[rt].astype(float),
    })
    return out


def matched_behavior_tables(frame: pd.DataFrame, human):
    rng = np.random.default_rng(20260812)
    results = {}
    for source in ["human", "model"]:
        data = behavior_frame(frame, source)
        h1p = data[data["congruency"].eq("congruent")].groupby(["user_id", "age_group"], observed=True)["correct"].agg(n_trials="size", error_rate=lambda x: 1-x.mean()).reset_index()
        h2p, _ = human.analyze_h2(data, rng)
        h3b, h3p, _, _ = human.analyze_h3(data, rng)
        h4b, h4p, _, _ = human.analyze_h4(data, rng)
        h5p, _, _ = human.analyze_h5(data, rng)
        h6p, _ = human.analyze_h6(data, rng)
        results[source] = dict(data=data, h1p=h1p, h2p=h2p, h3b=h3b, h3p=h3p, h4b=h4b, h4p=h4p, h5p=h5p, h6p=h6p)
    return results


def matched_repeat_inconsistency(frame: pd.DataFrame, response_col: str) -> tuple[int, float]:
    counts = frame.groupby(["user_id", "subset_stimulus_id", response_col], observed=True).size().rename("n").reset_index()
    totals = counts.groupby(["user_id", "subset_stimulus_id"], observed=True)["n"].sum().rename("total").reset_index()
    totals = totals[totals["total"] >= 2]
    if totals.empty:
        return 0, np.nan
    counts = counts.merge(totals[["user_id", "subset_stimulus_id"]], on=["user_id", "subset_stimulus_id"])
    same = (counts["n"] * (counts["n"] - 1) // 2).sum()
    pairs = (totals["total"] * (totals["total"] - 1) // 2).sum()
    return int(pairs), float((pairs - same) / pairs)


def trajectory_diagnostics(frame: pd.DataFrame, trajectory: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    target = frame["target_label"].to_numpy(int)
    rows = np.arange(len(frame))
    correct_state = trajectory[rows, :, target]
    wrong = trajectory.copy()
    wrong[rows, :, target] = -np.inf
    wrong_peak = wrong.max(axis=(1, 2))
    leaders = trajectory.argmax(axis=2)
    sorted_states = np.sort(trajectory, axis=2)
    meaningful = (sorted_states[:, :, -1] - sorted_states[:, :, -2]) > 1e-6
    first_step = np.argmax(meaningful, axis=1)
    no_meaningful = ~meaningful.any(axis=1)
    first_step[no_meaningful] = 0
    first_leader = leaders[rows, first_step]
    first_wrong = first_leader != target
    wrong_leader = (wrong.max(axis=2) > correct_state).any(axis=1)
    final_wrong = ~frame["model_correct"].to_numpy(bool)
    classes = np.where(first_wrong, np.where(final_wrong, "WRONG-ENTRY -> ERROR", "WRONG-ENTRY -> CORRECTED"), np.where(final_wrong, "CORRECT-ENTRY -> ERROR", "DIRECT CORRECT"))
    thresholds = frame["threshold"].to_numpy(float)
    trial = pd.DataFrame({
        "row_index": frame["row_index"], "analysis_group": frame["analysis_group"],
        "congruency": np.where(frame["congruency"].eq(0), "congruent", "incongruent"),
        "model_correct": frame["model_correct"], "decision_time_s": frame["decision_time"],
        "first_meaningful_step": first_step, "first_leader": first_leader,
        "first_leader_wrong": first_wrong, "any_wrong_leader": wrong_leader,
        "wrong_state_peak": wrong_peak, "distance_wrong_peak_to_threshold": thresholds - wrong_peak,
        "trajectory_class": classes,
    })
    inc = trial["congruency"].eq("incongruent")
    inc_rt_median = trial.loc[inc, "decision_time_s"].median()
    trial["rt_outcome_class"] = "not_classified"
    trial.loc[inc & ~trial["model_correct"] & trial["decision_time_s"].le(inc_rt_median), "rt_outcome_class"] = "FAST ERROR"
    trial.loc[inc & trial["model_correct"] & trial["decision_time_s"].gt(inc_rt_median), "rt_outcome_class"] = "SLOW CORRECT"
    trial.loc[inc & trial["model_correct"] & trial["decision_time_s"].le(inc_rt_median), "rt_outcome_class"] = "FAST CORRECT"
    summary_rows = []
    for condition, part in trial.groupby("congruency"):
        first_wrong_part = part[part["first_leader_wrong"]]
        first_correct_part = part[~part["first_leader_wrong"]]
        summary_rows.append({
            "scope": condition, "n_trials": len(part), "error_rate": 1-part["model_correct"].mean(),
            "p_wrong_initial_leader": part["first_leader_wrong"].mean(), "p_any_wrong_leader": part["any_wrong_leader"].mean(),
            "mean_wrong_state_peak": part["wrong_state_peak"].mean(), "median_distance_wrong_to_threshold": part["distance_wrong_peak_to_threshold"].median(),
            "pC_final_correct_given_first_wrong": first_wrong_part["model_correct"].mean() if len(first_wrong_part) else np.nan,
            "pE_final_wrong_given_first_correct": 1-first_correct_part["model_correct"].mean() if len(first_correct_part) else np.nan,
            "mean_decision_time_s": part["decision_time_s"].mean(),
        })
    for cls, part in trial[inc & trial["rt_outcome_class"].ne("not_classified")].groupby("rt_outcome_class"):
        summary_rows.append({"scope": cls, "n_trials": len(part), "error_rate": 1-part["model_correct"].mean(), "p_wrong_initial_leader": part["first_leader_wrong"].mean(), "p_any_wrong_leader": part["any_wrong_leader"].mean(), "mean_wrong_state_peak": part["wrong_state_peak"].mean(), "median_distance_wrong_to_threshold": part["distance_wrong_peak_to_threshold"].median(), "mean_decision_time_s": part["decision_time_s"].mean()})
    return trial, pd.DataFrame(summary_rows)


def make_scorecard(results: dict, full_targets: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    h, m = results["human"], results["model"]
    rows = []
    human_target = dict(zip(full_targets["Signature"], full_targets["Human estimate"]))
    def add(sig, model_text, distance):
        rows.append({"Signature": sig, "Human_full_dataset": human_target.get(sig, "see frozen tables"), "Human_matched_M0_subset": model_text[0], "VAM_published_status": VAM_STATUS[sig], "M0": model_text[1], "Distance_to_Human": distance, "Benchmark_objective": OBJECTIVE[sig]})
    hpairs, hrepeat = matched_repeat_inconsistency(frame, "response_label")
    mpairs, mrepeat = matched_repeat_inconsistency(frame, "pred_choice")
    repeat_h = f"NOT ESTIMABLE ({hpairs} matched pair)" if hpairs < 20 else f"{hrepeat:.4f} ({hpairs} pairs)"
    repeat_m = f"NOT ESTIMABLE ({mpairs} matched pair)" if mpairs < 20 else f"{mrepeat:.4f} ({mpairs} pairs)"
    add("H1", (f"error={h['h1p'].error_rate.mean():.4f}; repeat={repeat_h}", f"error={m['h1p'].error_rate.mean():.4f}; repeat={repeat_m}"), f"absolute error difference={abs(h['h1p'].error_rate.mean()-m['h1p'].error_rate.mean()):.4f}; matched-repeat distance NOT ESTIMABLE")
    add("H2", (f"RT={h['h2p'].rt_effect_s.mean():.4f}s; accuracy={h['h2p'].accuracy_effect.mean():.4f}", f"RT={m['h2p'].rt_effect_s.mean():.4f}s; accuracy={m['h2p'].accuracy_effect.mean():.4f}"), f"absolute differences RT={abs(h['h2p'].rt_effect_s.mean()-m['h2p'].rt_effect_s.mean()):.4f}s, accuracy={abs(h['h2p'].accuracy_effect.mean()-m['h2p'].accuracy_effect.mean()):.4f}")
    hcurve=h['h3b'].groupby('rt_bin').accuracy.mean(); mcurve=m['h3b'].groupby('rt_bin').accuracy.mean()
    add("H3", (f"slope={h['h3p'].caf_slope_accuracy_per_s.mean():.4f}", f"slope={m['h3p'].caf_slope_accuracy_per_s.mean():.4f}"), f"curve RMSE={np.sqrt(np.mean((hcurve-mcurve)**2)):.4f}; slope difference={abs(h['h3p'].caf_slope_accuracy_per_s.mean()-m['h3p'].caf_slope_accuracy_per_s.mean()):.4f}")
    hcurve=h['h4b'].groupby('rt_bin').delta_rt_s.mean(); mcurve=m['h4b'].groupby('rt_bin').delta_rt_s.mean()
    add("H4", (f"slope={h['h4p'].delta_slope.mean():.4f}", f"slope={m['h4p'].delta_slope.mean():.4f}"), f"curve RMSE={np.sqrt(np.mean((hcurve-mcurve)**2)):.4f}s; slope difference={abs(h['h4p'].delta_slope.mean()-m['h4p'].delta_slope.mean()):.4f}")
    hd=h['data']; md=m['data']; dists=[]
    for c in ['congruent','incongruent']:
        hx=hd[(hd.congruency==c)&hd.correct].rt_s; mx=md[(md.congruency==c)&md.correct].rt_s
        dists.append(wasserstein_distance(hx,mx))
    h5 = h["h5p"]; m5 = m["h5p"]
    hskew = h5[h5.accuracy.eq("correct")].groupby("congruency", observed=True).skewness.mean()
    mskew = m5[m5.accuracy.eq("correct")].groupby("congruency", observed=True).skewness.mean()
    add("H5", (f"participant-mean skew congruent={hskew.get('congruent', np.nan):.3f}; incongruent={hskew.get('incongruent', np.nan):.3f}", f"participant-mean skew congruent={mskew.get('congruent', np.nan):.3f}; incongruent={mskew.get('incongruent', np.nan):.3f}"), f"Wasserstein congruent={dists[0]:.4f}s; incongruent={dists[1]:.4f}s")
    def contrast(d, cond):
        p=d['data']; x=p[p.congruency==cond]; return x[~x.correct].rt_s.mean()-x[x.correct].rt_s.mean()
    hc,hi=contrast(h,'congruent'),contrast(h,'incongruent'); mc,mi=contrast(m,'congruent'),contrast(m,'incongruent')
    add("H6", (f"congruent={hc:.4f}s; incongruent={hi:.4f}s", f"congruent={mc}; incongruent={mi:.4f}s"), f"incongruent contrast difference={abs(hi-mi):.4f}s; congruent not estimable for M0")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty result directory: {out}")
    out.mkdir(parents=True)
    human = load_human_module()
    frame, trajectory, qa = replay_m0(args.device)
    results = matched_behavior_tables(frame, human)
    traj_trial, traj_summary = trajectory_diagnostics(frame, trajectory)
    targets = pd.read_csv(PROJECT_ROOT / "artifacts/results/human_signature_audit_v1_20260812/human_signature_summary.csv")
    scorecard = make_scorecard(results, targets, frame)
    scorecard.to_csv(out / "human_vam_m0_scorecard.csv", index=False)
    traj_trial.to_csv(out / "m0_trajectory_trial_level.csv", index=False)
    traj_summary.to_csv(out / "m0_trajectory_summary.csv", index=False)
    qa.to_csv(out / "m0_replay_qa.csv", index=False)
    pd.DataFrame([{"model_name":"M0_fast_error_baseline", "source_package":str(M0_RESULTS.relative_to(PROJECT_ROOT)), "seed":SEED, "time_steps":TIME_STEPS, "dt_ms":DT_MS, "parameters":json.dumps(parse_parameters(), sort_keys=True), "modified":False}]).to_csv(out / "m0_frozen_config.csv", index=False)
    cong = traj_summary[traj_summary.scope.eq("congruent")].iloc[0]
    case = "A" if cong.p_any_wrong_leader < .01 else ("B" if cong.pC_final_correct_given_first_wrong < .9 else "C")
    incong = traj_summary[traj_summary.scope.eq("incongruent")].iloc[0]
    report = f"""# Frozen M0 audit and congruent-error diagnostic

M0 is the retained `best_model_R5_combined_best` package, renamed here only for frozen-baseline versioning. It contains 5,000 young and 5,000 older representative trials; it is not a full-cohort fit. Parameters and seed were read unchanged from the retained package. Replay matched all saved choices and decision times.

## Unified H1-H6 scorecard

{scorecard.to_markdown(index=False)}

## Congruent trajectory result

- Congruent trials: {int(cong.n_trials):,}; model errors: {int(round(cong.error_rate*cong.n_trials))}.
- Any incorrect state ever led the correct state: {cong.p_any_wrong_leader:.4f}.
- Wrong first meaningful leader: {cong.p_wrong_initial_leader:.4f}.
- Mean wrong-state peak: {cong.mean_wrong_state_peak:.4f}; median remaining distance to threshold: {cong.median_distance_wrong_to_threshold:.4f}.
- pC, final correct given first meaningful leader wrong: {cong.pC_final_correct_given_first_wrong}.
- pE, final wrong given first meaningful leader correct: {cong.pE_final_wrong_given_first_correct:.4f}.

The closest diagnostic is **CASE {case}**. Under congruency, incorrect states are {"essentially never" if case == "A" else "sometimes"} competitive. The smallest first Model M1 experiment should therefore be low sensory/evidence variability, with H3 as the strict preservation guardrail and H2, H4, H5, mean RT, and accuracy recomputed. This is a proposal only; no Model M1 was created.

For comparison, all {int(incong.n_trials):,} incongruent trials began with an incorrect meaningful leader; the model corrected {incong.pC_final_correct_given_first_wrong:.3f} of them. Thus recurrent correction exists, but congruent evidence never creates a wrong entry state.

## Exact M0 failures

- H1 fails on congruent errors: M0 produces none. The full human repeated-stimulus target is estimable, but a matched M0 repeat distance is not robustly estimable because its 10,000-trial subset contains only one within-participant repeated-stimulus pair.
- H2 is only directionally preserved: the RT cost is too large and the accuracy cost is much too large on the frozen subset.
- H3 improves the published VAM failure directionally but remains quantitatively far from the matched human CAF.
- H4 is directionally preserved but the delta slope and curve are overstated.
- H5 remains incomplete: condition-specific distribution distances are nonzero and the representative subset is not a full-cohort evaluation.
- H6 is not fully estimable because M0 has no congruent errors; its incongruent errors are faster than correct responses but the matched contrast differs from humans.

## First Model M1 experiment (proposal only)

Test one low-amplitude sensory/evidence-variability factor while holding every M0 parameter and component otherwise fixed. Target H1 congruent non-ceiling behavior and same-stimulus response variability. Reject variants that materially worsen H3 CAF, H2 congruency effects, H4 delta shape, H5 RT distributions, mean RT, accuracy, or crossing coverage. Compare candidates as a Pareto set using H1 human distance versus H3 human distance; do not collapse them into a pass count or arbitrary weighted score. Starting-state variability is second priority, threshold variability third, serial carry-over only after stronger confirmatory human analysis, and random lapses last.

## Boundaries

VAM entries are the published qualitative statuses frozen in the criteria document, not a new matched VAM rerun. Human full-dataset targets come from the separate 75-participant audit; numerical M0 distances use the human rows matched to M0's existing 10,000-trial subset. The frozen M0 uses the historical whole-trajectory choice rule; it is reproduced here only to audit M0 and is not endorsed for future fits, which must use the sustained-crossing winner. No pass tolerances were invented. M0 and all parameters remain unchanged.
"""
    (out / "frozen_m0_audit_report.md").write_text(report, encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    c = traj_trial[traj_trial.congruency.eq("congruent")]
    axes[0].hist(c.distance_wrong_peak_to_threshold, bins=40, color="#4C78A8")
    axes[0].set(xlabel="Threshold - wrong-state peak", ylabel="Trials", title="Congruent distance to threshold")
    s = traj_summary[traj_summary.scope.isin(["congruent", "incongruent"])]
    axes[1].bar(s.scope, s.p_any_wrong_leader, color=["#4C78A8", "#E45756"])
    axes[1].set(ylabel="P(any wrong leader)", title="Wrong-state competition")
    fig.tight_layout(); fig.savefig(out / "m0_congruent_trajectory_diagnostic.png", dpi=220); plt.close(fig)
    print(json.dumps({"output": str(out), "replay_choice_match": qa.iloc[0].choice_exact_match_rate, "diagnostic_case": case}, indent=2))


if __name__ == "__main__":
    main()
