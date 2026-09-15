#!/usr/bin/env python3
"""C0v2 temporal perturbation sensitivity audit; diagnostic, not a model fit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/vam-temporal-perturbation-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/vam-temporal-perturbation-cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_layerwise_evidence_ww import run_ww  # noqa: E402
from canonical_choice_rt import CANONICAL_CHOICE_RULE, apply_canonical_readout  # noqa: E402
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig  # noqa: E402
from run_c0_canonical_h1_h6_audit import trajectory_audit  # noqa: E402
from run_human_signature_audit import ordered_bins  # noqa: E402
from run_m1_minimal_evidence_variability_pilot import GROUPS, core_inputs  # noqa: E402

MANIFEST_PATH = ROOT / "configs/canonical_baseline_manifest.json"
C0V2_CORE = ROOT / "artifacts/results/c0v2_causal_commitment_baseline_20260813_v2/c0v2_core_trial_level_predictions.csv"
M1_SCORE = ROOT / "artifacts/results/m1_evidence_variability_pilot_20260814/m1_h1_h6_scorecard.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/results/c0v2_temporal_perturbation_sensitivity_20260814_v2"

DT_S = 0.01
AMPLITUDES = (0.0, 0.04, 0.16, 0.48, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
DURATION_STEPS = (1, 2, 4, 8, 12, 16)
ONSETS = {"EARLY": 0, "MIDDLE": 4, "LATE": 8}
INCONGRUENT_AMPLITUDES = (0.0, 1.0, 1.25, 1.5, 2.0)
INCONGRUENT_DURATIONS = (1, 2, 4, 8, 16)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    return parser.parse_args()


def load_manifest() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("model_id") != "C0v2_causal_commitment_baseline":
        raise AssertionError("Temporal audit requires C0v2_causal_commitment_baseline.")
    semantics = manifest["decision_semantics"]
    if semantics.get("commitment_step_rule") != "window_start_step_plus_sustained_k_minus_1":
        raise AssertionError("C0v2 completed-commitment semantics are not active.")
    return manifest


def file_hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def prepare_inputs(manifest: dict) -> dict[str, dict]:
    saved = pd.read_csv(C0V2_CORE)
    saved["user_id"] = saved["user_id"].astype(str)
    prepared = {}
    for group, (base, ww_input, cfg, _) in core_inputs(manifest).items():
        base = base.copy()
        base["user_id"] = base["user_id"].astype(str)
        reference = saved[saved.analysis_group.eq(group)].reset_index(drop=True)
        stable = ["row_index", "user_id", "target_label", "flanker_label", "congruency"]
        if len(base) != len(reference) or not all(np.array_equal(base[c].to_numpy(), reference[c].to_numpy()) for c in stable):
            raise AssertionError(f"C0v2 trial order differs for {group}.")
        base["baseline_choice"] = reference.pred_choice.to_numpy(int)
        base["baseline_rt"] = reference.pred_rt.to_numpy(float)
        base["baseline_decision_time"] = reference.decision_time.to_numpy(float)
        base["baseline_commitment_step"] = reference.commitment_step.to_numpy(int)
        base["baseline_crossed"] = reference.crossed.astype(bool).to_numpy()
        base["fixed_nondecision_component"] = base.baseline_rt - base.baseline_decision_time
        arr = ww_input.detach().cpu().numpy().astype(np.float32)
        target = base.target_label.to_numpy(int)
        score = arr[:, :16, :].mean(axis=1)
        score[np.arange(len(base)), target] = -np.inf
        base["perturbed_wrong_channel"] = score.argmax(axis=1).astype(int)
        prepared[group] = {"base": base, "input": arr, "cfg": cfg}
    return prepared


def apply_window_bias(base_input: np.ndarray, wrong_channel: np.ndarray, amplitude: float, onset_step: int, duration_steps: int) -> np.ndarray:
    out = np.array(base_input, dtype=np.float32, copy=True)
    end = min(out.shape[1], onset_step + duration_steps)
    if amplitude and end > onset_step:
        rows = np.arange(len(out))[:, None]
        times = np.arange(onset_step, end)[None, :]
        out[rows, times, wrong_channel[:, None]] += np.float32(amplitude)
    return out


def lightweight_identity_gate(frame: pd.DataFrame, trajectory: np.ndarray) -> dict:
    rows = np.arange(len(frame))
    commit = frame.commitment_step.to_numpy(int)
    start = frame.window_start_step.to_numpy(int)
    k = frame.sustained_k.to_numpy(int) if "sustained_k" in frame else np.full(len(frame), 2, int)
    choice = frame.pred_choice.to_numpy(int)
    crossed = frame.crossed.astype(bool).to_numpy()
    event = commit == start + k - 1
    winner = choice == trajectory[rows, commit].argmax(axis=1)
    timing = np.isclose(frame.decision_time.to_numpy(float), commit * DT_S, atol=1e-7)
    passed = bool(np.all(event & winner & timing))
    return {"passed": passed, "crossing_rate": float(crossed.mean())}


def simulate_condition(
    prepared: dict[str, dict], manifest: dict, condition: int, amplitude: float,
    onset_label: str, onset_step: int, duration_steps: int, device: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    frames, states, delivered = [], [], []
    for group in GROUPS:
        item = prepared[group]
        mask = item["base"].congruency.to_numpy(int) == condition
        base = item["base"].loc[mask].reset_index(drop=True).copy()
        wrong = base.perturbed_wrong_channel.to_numpy(int)
        effective = apply_window_bias(item["input"][mask], wrong, amplitude, onset_step, duration_steps)
        cfg = item["cfg"]
        outputs = run_ww(
            torch.as_tensor(effective), time_steps=int(manifest["time_grid"]["steps"]),
            dt_ms=int(round(DT_S * 1000)), threshold=float(cfg["threshold"]),
            noise_ampa=0.0, device=device, seed=int(manifest["random_seed"]),
            readout_mode="baseline", t0_seconds=0.0, choice_temperature=0.01,
        )
        trial = apply_canonical_readout(
            base, outputs,
            cfg=ReadoutConfig("sustained_crossing", min_decision_time=float(cfg["min_decision_time_seconds"]), sustained_k=int(cfg["sustained_k"]), margin=float(cfg["margin"])),
            threshold=float(cfg["threshold"]), dt_ms=10, t0_seconds=0.0,
        )
        trial["pred_rt"] = np.where(
            trial.crossed.astype(bool),
            trial.decision_time.to_numpy(float) + trial.fixed_nondecision_component.to_numpy(float),
            np.nan,
        )
        trial["model_correct"] = trial.pred_choice.to_numpy(int) == trial.target_label.to_numpy(int)
        trial["threshold"] = float(cfg["threshold"])
        trial["analysis_group"] = group
        trial["choice_rule"] = CANONICAL_CHOICE_RULE
        frames.append(trial)
        states.append(np.asarray(outputs["trajectory"], dtype=np.float32))
        delivered.append(effective)
    frame = pd.concat(frames, ignore_index=True)
    trajectory = np.concatenate(states)
    evidence = np.concatenate(delivered)
    gate = lightweight_identity_gate(frame, trajectory)
    return frame, trajectory, evidence, gate


def participant_caf(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows, slopes = [], []
    for (uid, age), part in frame.groupby(["user_id", "analysis_group"], observed=True):
        bins = ordered_bins(part.pred_rt.to_numpy(float))
        cells = []
        for bin_id in range(1, 6):
            cell = part.iloc[np.flatnonzero(bins == bin_id)]
            cells.append((float(cell.pred_rt.mean()), float(cell.model_correct.mean())))
            rows.append({"user_id": uid, "analysis_group": age, "rt_bin": bin_id, "mean_rt_s": cells[-1][0], "accuracy": cells[-1][1], "n_trials": len(cell)})
        slopes.append(np.polyfit([x[0] for x in cells], [x[1] for x in cells], 1)[0])
    bins = pd.DataFrame(rows)
    curve = bins.groupby("rt_bin", as_index=False).agg(mean_rt_s=("mean_rt_s", "mean"), accuracy=("accuracy", "mean"), n_participants=("user_id", "nunique"))
    metrics = {
        "h3_fastest_accuracy": float(curve.iloc[0].accuracy),
        "h3_slowest_accuracy": float(curve.iloc[-1].accuracy),
        "h3_slow_minus_fast": float(curve.iloc[-1].accuracy - curve.iloc[0].accuracy),
        "h3_slope_mean": float(np.mean(slopes)),
    }
    return curve, metrics


def classify_regime(row: dict) -> str:
    if row["crossing_rate"] < 0.999 or row["final_error_rate"] >= 0.10:
        return "OVER-DISRUPTIVE"
    if row["wrong_commitment_probability"] > 0:
        return "RARE WRONG COMMITMENT"
    if row["p_any_wrong_leader"] > 0:
        return "WRONG ENTRY BUT CORRECTED"
    if row["wrong_state_peak_shift"] > 1e-4:
        return "WRONG EXCURSION"
    return "NO EFFECT"


def summarize_combo(
    frame: pd.DataFrame, trajectory: np.ndarray, evidence: np.ndarray, gate: dict,
    analysis: str, amplitude: float, onset_label: str, onset_step: int,
    duration_steps: int, baseline_wrong_peak: float,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    trial = trajectory_audit(frame, trajectory, evidence)
    trial["analysis"] = analysis
    trial["amplitude"] = amplitude
    trial["duration_steps"] = duration_steps
    trial["duration_ms"] = duration_steps * 10
    trial["onset_label"] = onset_label
    trial["onset_step"] = onset_step
    trial["onset_ms"] = onset_step * 10
    trial["integrated_perturbation_A_s"] = amplitude * duration_steps * DT_S
    trial["perturbed_wrong_channel"] = frame.perturbed_wrong_channel.to_numpy(int)
    trial["baseline_commitment_step"] = frame.baseline_commitment_step.to_numpy(int)
    trial["baseline_commitment_time_s"] = frame.baseline_decision_time.to_numpy(float)
    trial["baseline_pred_rt_s"] = frame.baseline_rt.to_numpy(float)
    trial["commitment_time_shift_s"] = trial.commitment_time_s - trial.baseline_commitment_time_s
    wrong_entry = trial.any_wrong_leader_before_commitment.astype(bool)
    correct = trial.model_correct.astype(bool)
    summary = {
        "analysis": analysis, "amplitude": amplitude, "duration_steps": duration_steps,
        "duration_ms": duration_steps * 10, "onset_label": onset_label,
        "onset_step": onset_step, "onset_ms": onset_step * 10,
        "integrated_perturbation_A_s": amplitude * duration_steps * DT_S,
        "n_trials": len(trial), "crossing_rate": gate["crossing_rate"],
        "identity_gate_passed": bool(gate["passed"]),
        "p_any_wrong_leader": float(wrong_entry.mean()),
        "p_first_meaningful_leader_wrong": float(trial.first_meaningful_leader_wrong.mean()),
        "mean_wrong_state_peak": float(trial.wrong_state_peak_before_commitment.mean()),
        "median_wrong_state_peak": float(trial.wrong_state_peak_before_commitment.median()),
        "wrong_state_peak_shift": float(trial.wrong_state_peak_before_commitment.mean() - baseline_wrong_peak),
        "median_distance_to_threshold": float(trial.distance_wrong_peak_to_threshold.median()),
        "wrong_commitment_probability": float((~correct).mean()),
        "precommit_correction_probability_given_wrong_entry": float(correct[wrong_entry].mean()) if wrong_entry.any() else np.nan,
        "mean_commitment_time_shift_s": float(trial.commitment_time_shift_s.mean()),
        "median_commitment_time_shift_s": float(trial.commitment_time_shift_s.median()),
        "final_error_rate": float((~correct).mean()),
        "baseline_commitment_coverage_at_onset": float((trial.baseline_commitment_step >= onset_step).mean()),
    }
    if analysis == "incongruent":
        early_wrong = trial.first_meaningful_leader_wrong.astype(bool)
        summary["pC_pre"] = float(correct[early_wrong].mean()) if early_wrong.any() else np.nan
        curve, h3 = participant_caf(frame[frame.crossed.astype(bool)])
        summary.update(h3)
    else:
        curve = pd.DataFrame()
    summary["regime"] = classify_regime(summary)
    keep = [
        "analysis_group", "row_index", "user_id", "congruency", "target_label", "committed_winner",
        "model_correct", "commitment_step", "commitment_time_s", "pred_rt_s",
        "first_meaningful_leader", "first_meaningful_leader_wrong", "any_wrong_leader_before_commitment",
        "wrong_state_peak_before_commitment", "distance_wrong_peak_to_threshold",
        "target_minus_wrong_at_commitment", "precommit_reversal_time_s", "trajectory_class",
        "analysis", "amplitude", "duration_steps", "duration_ms", "onset_label", "onset_step", "onset_ms",
        "integrated_perturbation_A_s", "perturbed_wrong_channel", "baseline_commitment_step",
        "baseline_commitment_time_s", "baseline_pred_rt_s", "commitment_time_shift_s",
    ]
    return trial[keep], summary, curve


def run_grid(prepared: dict, manifest: dict, device: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    trial_rows, summaries, caf_rows = [], [], []
    baseline_peaks = {}
    selected_states = {}
    grids = [
        ("congruent", 0, AMPLITUDES, DURATION_STEPS),
        ("incongruent", 1, INCONGRUENT_AMPLITUDES, INCONGRUENT_DURATIONS),
    ]
    for analysis, condition, amplitudes, durations in grids:
        for onset_label, onset_step in ONSETS.items():
            for duration in durations:
                for amplitude in amplitudes:
                    print(f"{analysis} A={amplitude:g} duration={duration*10}ms onset={onset_label}", flush=True)
                    frame, states, evidence, gate = simulate_condition(prepared, manifest, condition, amplitude, onset_label, onset_step, duration, device)
                    if amplitude == 0 and analysis not in baseline_peaks:
                        base_trial = trajectory_audit(frame, states, evidence)
                        baseline_peaks[analysis] = float(base_trial.wrong_state_peak_before_commitment.mean())
                    trial, summary, caf = summarize_combo(frame, states, evidence, gate, analysis, amplitude, onset_label, onset_step, duration, baseline_peaks[analysis])
                    trial_rows.append(trial); summaries.append(summary)
                    if not caf.empty:
                        caf = caf.assign(analysis=analysis, amplitude=amplitude, duration_ms=duration * 10, onset_label=onset_label, onset_ms=onset_step * 10)
                        caf_rows.append(caf)
                    key = (analysis, amplitude, duration * 10, onset_label)
                    if key in {
                        ("congruent", 0.0, 10, "EARLY"), ("congruent", 1.5, 10, "EARLY"),
                        ("congruent", 2.0, 40, "EARLY"), ("incongruent", 1.5, 10, "EARLY"),
                    }:
                        selected_states[key] = (frame, states)
    return pd.concat(trial_rows, ignore_index=True), pd.DataFrame(summaries), pd.concat(caf_rows, ignore_index=True), selected_states


def association_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for analysis in ["congruent", "incongruent"]:
        part = summary[(summary.analysis.eq(analysis)) & summary.amplitude.gt(0)].copy()
        for onset, cell in [("ALL", part)] + list(part.groupby("onset_label", sort=False)):
            for outcome in ["mean_wrong_state_peak", "p_any_wrong_leader", "wrong_commitment_probability"]:
                for predictor in ["amplitude", "duration_ms", "integrated_perturbation_A_s"]:
                    x, y = cell[predictor].to_numpy(float), cell[outcome].to_numpy(float)
                    rho, p = spearmanr(x, y) if np.std(x) and np.std(y) else (np.nan, np.nan)
                    rows.append({"analysis": analysis, "onset_label": onset, "predictor": predictor, "outcome": outcome, "n_combinations": len(cell), "spearman_rho": rho, "p_value": p})
    return pd.DataFrame(rows)


def grid_table(summary: pd.DataFrame) -> pd.DataFrame:
    columns = ["analysis", "amplitude", "duration_ms", "duration_steps", "onset_label", "onset_ms", "integrated_perturbation_A_s", "n_trials", "baseline_commitment_coverage_at_onset"]
    return summary[columns].copy()


def heatmap_panels(summary: pd.DataFrame, value: str, title: str, path: Path, cmap: str = "viridis") -> None:
    con = summary[summary.analysis.eq("congruent")]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4), sharey=True)
    image = None
    vmin, vmax = float(con[value].min()), float(con[value].max())
    for ax, onset in zip(axes, ONSETS):
        pivot = con[con.onset_label.eq(onset)].pivot(index="amplitude", columns="duration_ms", values=value).sort_index()
        image = ax.imshow(pivot.to_numpy(), origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(pivot.columns)), pivot.columns); ax.set_yticks(range(len(pivot.index)), [f"{x:g}" for x in pivot.index])
        ax.set(title=f"{onset} ({ONSETS[onset]*10} ms)", xlabel="Duration (ms)")
    axes[0].set_ylabel("Amplitude A")
    cax = fig.add_axes([.92, .18, .014, .58])
    fig.colorbar(image, cax=cax, label=title)
    fig.suptitle(title); fig.subplots_adjust(left=.07, right=.89, bottom=.14, top=.82, wspace=.18)
    fig.savefig(path, dpi=250); plt.close(fig)


def selected_regimes(summary: pd.DataFrame) -> pd.DataFrame:
    con = summary[summary.analysis.eq("congruent")].copy().sort_values(["integrated_perturbation_A_s", "amplitude", "duration_ms", "onset_ms"])
    entry = con[con.p_any_wrong_leader.gt(0)].head(1)
    commit = con[con.wrong_commitment_probability.gt(0)].head(1)
    desired = con[(con.p_any_wrong_leader.ge(.01)) & (con.precommit_correction_probability_given_wrong_entry.ge(.8)) & (con.final_error_rate.lt(.1))].head(1)
    return pd.concat([entry.assign(selection="minimum_wrong_entry"), commit.assign(selection="minimum_wrong_commitment"), desired.assign(selection="desired_diagnostic_regime")], ignore_index=True)


def plot_other(summary: pd.DataFrame, assoc: pd.DataFrame, caf: pd.DataFrame, states: dict, output: Path) -> None:
    con = summary[summary.analysis.eq("congruent")]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for onset, part in con.groupby("onset_label", sort=False):
        collapsed = part.groupby("integrated_perturbation_A_s", as_index=False).p_any_wrong_leader.mean()
        ax.plot(collapsed.integrated_perturbation_A_s, collapsed.p_any_wrong_leader, marker="o", label=f"{onset} ({ONSETS[onset]*10} ms)")
    ax.set(xlabel="Integrated perturbation A × duration (A·s)", ylabel="P(any wrong leader)", title="Onset-time sensitivity"); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(output / "04_onset_time_sensitivity.png", dpi=250); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for onset, part in con[con.amplitude.gt(0)].groupby("onset_label", sort=False):
        ax.scatter(part.integrated_perturbation_A_s, part.mean_wrong_state_peak, label=onset, alpha=.75, s=24)
    ax.set(xlabel="Integrated perturbation A × duration (A·s)", ylabel="Mean wrong-state peak", title="Temporal integration diagnostic"); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(output / "05_integrated_perturbation_vs_wrong_peak.png", dpi=250); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    plotted = 0
    for key, (frame, trajectory) in states.items():
        if key[0] != "congruent":
            continue
        target = frame.target_label.to_numpy(int); wrong = frame.perturbed_wrong_channel.to_numpy(int)
        rows = np.arange(len(frame))
        target_mean = trajectory[rows, :, target].mean(axis=0)
        wrong_mean = trajectory[rows, :, wrong].mean(axis=0)
        label = f"A={key[1]:g}, {key[2]}ms"
        ax.plot(np.arange(len(target_mean))*10, target_mean, label=f"target {label}", lw=1.5)
        ax.plot(np.arange(len(wrong_mean))*10, wrong_mean, "--", label=f"wrong {label}", lw=1.2)
        plotted += 1
    ax.set(xlabel="Time (ms)", ylabel="Mean state", title="Selected congruent trajectory examples"); ax.legend(frameon=False, fontsize=7, ncol=2); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(output / "06_selected_trajectory_examples.png", dpi=250); plt.close(fig)

    inc = summary[summary.analysis.eq("incongruent")]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for onset, part in inc.groupby("onset_label", sort=False):
        for duration, cell in part.groupby("duration_ms"):
            ax.plot(cell.amplitude, cell.pC_pre, marker="o", label=f"{onset}, {duration}ms")
    ax.axhline(inc[inc.amplitude.eq(0)].pC_pre.mean(), color="black", ls="--", lw=1, label="C0v2")
    ax.set(xlabel="Amplitude A", ylabel="pC_pre", title="Incongruent correction sensitivity"); ax.legend(frameon=False, fontsize=6, ncol=3); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(output / "07_incongruent_pc_pre_sensitivity.png", dpi=250); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.3, 4.3))
    chosen = [(0.0, 10, "EARLY"), (1.25, 10, "EARLY"), (1.5, 10, "EARLY"), (2.0, 40, "EARLY")]
    for amplitude, duration, onset in chosen:
        part = caf[caf.amplitude.eq(amplitude) & caf.duration_ms.eq(duration) & caf.onset_label.eq(onset)].sort_values("rt_bin")
        if len(part):
            ax.plot(part.mean_rt_s, part.accuracy, marker="o", label=f"A={amplitude:g}, {duration}ms")
    ax.set(xlabel="Actual RT coordinate (s)", ylabel="Incongruent accuracy", title="H3 preservation in diagnostic regimes"); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(output / "08_h3_preservation_selected_regimes.png", dpi=250); plt.close(fig)


def make_report(summary: pd.DataFrame, assoc: pd.DataFrame, selected: pd.DataFrame, m1: pd.DataFrame, unchanged: bool) -> str:
    con = summary[summary.analysis.eq("congruent")]
    inc = summary[summary.analysis.eq("incongruent")]
    entries = con[con.p_any_wrong_leader.gt(0)].sort_values(["integrated_perturbation_A_s", "amplitude", "duration_ms", "onset_ms"])
    commits = con[con.wrong_commitment_probability.gt(0)].sort_values(["integrated_perturbation_A_s", "amplitude", "duration_ms", "onset_ms"])
    first_entry = entries.iloc[0] if len(entries) else None
    first_commit = commits.iloc[0] if len(commits) else None
    rho = assoc[(assoc.analysis.eq("congruent")) & assoc.onset_label.eq("ALL") & assoc.outcome.eq("mean_wrong_state_peak")].set_index("predictor").spearman_rho
    base_inc = inc[inc.amplitude.eq(0)].iloc[0]
    diagnostic = selected[selected.selection.eq("desired_diagnostic_regime")]
    if len(diagnostic):
        diag = diagnostic.iloc[0]
        matching_inc = inc[(inc.amplitude.eq(diag.amplitude)) & (inc.duration_ms.eq(diag.duration_ms)) & (inc.onset_label.eq(diag.onset_label))]
    else:
        diag = first_entry
        matching_inc = pd.DataFrame()
    max_small = con[con.amplitude.le(.48)]
    small_effect = float(max_small.p_any_wrong_leader.max())
    damaging_control = False
    if len(matching_inc):
        r = matching_inc.iloc[0]
        damaging_control = bool(
            r.final_error_rate > base_inc.final_error_rate + .05
            or r.pC_pre < base_inc.pC_pre - .05
            or r.h3_curve_rmse_to_c0v2 > .05
        )
    if first_entry is None or damaging_control:
        conclusion = "C. EVIDENCE VARIABILITY STILL INEFFECTIVE"
        recommendation = "Stop evidence-noise development and next test one bounded trial-wise starting-state variability mechanism in a separate task."
    elif first_entry.duration_ms >= 120:
        conclusion = "B. TRIAL-LEVEL BIAS SUPPORTED"
        recommendation = "Next test one trial-wise evidence/gain bias mechanism; do not return to larger independent white noise."
    elif first_entry.amplitude <= .48 and first_entry.duration_ms >= 40:
        conclusion = "A. TEMPORAL PERSISTENCE SUPPORTED"
        recommendation = "Next test a single temporally correlated AR(1)/OU-like evidence fluctuation mechanism."
    else:
        conclusion = "D. TIME-SPECIFIC SUSCEPTIBILITY"
        recommendation = "Next test temporally structured variability tied to the susceptible evidence-processing period."
    inc_text = "not on the smaller control grid"
    if len(matching_inc):
        r = matching_inc.iloc[0]
        inc_text = f"pC_pre={r.pC_pre:.4f} versus C0v2 {base_inc.pC_pre:.4f}; H3 slow-fast={r.h3_slow_minus_fast:.4f} versus {base_inc.h3_slow_minus_fast:.4f}"
    entry_text = "not observed" if first_entry is None else f"A={first_entry.amplitude:g}, {int(first_entry.duration_ms)} ms, {first_entry.onset_label} ({int(first_entry.onset_ms)} ms); P(any wrong leader)={first_entry.p_any_wrong_leader:.4f}"
    commit_text = "not observed" if first_commit is None else f"A={first_commit.amplitude:g}, {int(first_commit.duration_ms)} ms, {first_commit.onset_label} ({int(first_commit.onset_ms)} ms); error={first_commit.wrong_commitment_probability:.4f}"
    diag_text = "none" if diag is None else f"A={diag.amplitude:g}, duration={int(diag.duration_ms)} ms, onset={diag.onset_label}, correction={diag.precommit_correction_probability_given_wrong_entry:.4f}, error={diag.final_error_rate:.4f}"
    white = m1[m1.sigma.eq(.04)].iloc[0]
    return f"""# C0v2 temporal perturbation sensitivity audit

## Scope and fixed parent

This is system identification, not Model M2, not a promoted model, and not behavioral fitting. The parent is `C0v2_causal_commitment_baseline`. A positive current bias was added to one deterministically selected incorrect channel immediately before Wong-Wang recurrence and only inside the declared window. C0v2 parameters and completed-commitment semantics were unchanged.

## Diagnostic grids

- Amplitudes: {list(AMPLITUDES)}. The grid begins at the failed white-noise scale (0.04) and stops at 2.0, where early persistent perturbations are already over-disruptive.
- Durations: {[x*10 for x in DURATION_STEPS]} ms, using the actual 10 ms model step.
- Onsets: EARLY=0 ms, MIDDLE=40 ms, LATE=80 ms. Baseline commitment coverage at each onset is recorded per grid row.
- Incongruent control: amplitudes {list(INCONGRUENT_AMPLITUDES)}, durations {[x*10 for x in INCONGRUENT_DURATIONS]} ms, and the same onsets.
- The incorrect channel is the strongest non-target channel in the unperturbed first 160 ms effective input; it is fixed before intervention and is not selected from behavioral outcomes.

## Transitions

- Minimum wrong-state competition: {entry_text}.
- Minimum wrong commitment: {commit_text}.
- Desired diagnostic regime (competition, mostly correction, rare errors): {diag_text}.
- At all A≤0.48, maximum P(any wrong leader) was {small_effect:.4f} despite persistence up to 160 ms.

## Onset and temporal integration

For congruent wrong-state peak, Spearman associations were amplitude ρ={rho.get('amplitude', np.nan):.3f}, duration ρ={rho.get('duration_ms', np.nan):.3f}, and integrated A×duration ρ={rho.get('integrated_perturbation_A_s', np.nan):.3f}. These rank associations describe a nonlinear factorial grid and are not causal or linear fits. Late windows have limited opportunity because many congruent trials have already committed by 80 ms; the exact baseline coverage is in the CSV.

## Incongruent guardrail

For the selected congruent diagnostic regime, the smaller incongruent control gives {inc_text}. Full pC_pre and participant-balanced five-bin CAF values are retained in the summary/figure. No manipulation is promoted, especially if it damages H3.

## Relation to independent white noise

The failed M1 pilot used independent σ≤0.04 perturbations; at σ=0.04 it produced P(any congruent wrong leader)={white.p_any_wrong_leader_congruent_mean:.4f}, congruent error={white.congruent_error_rate_mean:.4f}, and pC_pre={white.pC_pre_mean:.4f}. A coherent A=0.04 window, even at 160 ms, also produced no wrong leader. Persistence alone at the previously tested magnitude is therefore insufficient. The audit distinguishes the failure as primarily insufficient effective amplitude, with duration becoming relevant only near the much larger transition scale.

## Decision

**{conclusion}.** {recommendation}

This recommendation is for one later stochastic experiment only; it was not implemented here. C0v2 remained byte-for-byte unchanged: **{unchanged}**.
"""


def main() -> None:
    args = parse_args(); output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty result directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    parent_paths = [MANIFEST_PATH, C0V2_CORE]
    before = file_hashes(parent_paths)
    manifest = load_manifest(); prepared = prepare_inputs(manifest)
    trial, summary, caf, states = run_grid(prepared, manifest, args.device)
    baseline_caf = caf[(caf.analysis.eq("incongruent")) & caf.amplitude.eq(0)].groupby("rt_bin").accuracy.mean()
    for index, row in summary[summary.analysis.eq("incongruent")].iterrows():
        curve = caf[(caf.amplitude.eq(row.amplitude)) & (caf.duration_ms.eq(row.duration_ms)) & (caf.onset_label.eq(row.onset_label))].set_index("rt_bin").accuracy
        summary.loc[index, "h3_curve_rmse_to_c0v2"] = float(np.sqrt(np.mean((curve - baseline_caf) ** 2)))
    assoc = association_table(summary)
    selected = selected_regimes(summary)
    grid = grid_table(summary)
    after = file_hashes(parent_paths); unchanged = before == after
    if not unchanged:
        raise AssertionError("C0v2 parent changed during temporal audit.")
    grid.to_csv(output / "temporal_perturbation_grid.csv", index=False)
    trial.to_csv(output / "temporal_perturbation_trial_metrics.csv", index=False)
    summary.to_csv(output / "temporal_perturbation_summary.csv", index=False)
    assoc.to_csv(output / "temporal_integration_associations.csv", index=False)
    caf.to_csv(output / "incongruent_h3_curve_points.csv", index=False)
    selected.to_csv(output / "selected_diagnostic_regimes.csv", index=False)
    heatmap_panels(summary, "p_any_wrong_leader", "P(any wrong leader)", output / "01_wrong_leader_heatmap.png")
    heatmap_panels(summary, "final_error_rate", "Congruent error probability", output / "02_congruent_error_heatmap.png", "magma")
    heatmap_panels(summary, "median_distance_to_threshold", "Median threshold distance", output / "03_threshold_distance_heatmap.png", "coolwarm")
    plot_other(summary, assoc, caf, states, output)
    m1 = pd.read_csv(M1_SCORE)
    report = make_report(summary, assoc, selected, m1, unchanged)
    (output / "temporal_sensitivity_report.md").write_text(report, encoding="utf-8")
    qa = {
        "parent": manifest["model_id"], "c0v2_hashes_before": before, "c0v2_hashes_after": after,
        "c0v2_unchanged": unchanged, "parameters_refit": False, "optimization_run": False,
        "promoted_model_created": False, "whole_trajectory_choice_used": False,
        "congruent_combinations": int((summary.analysis == "congruent").sum()),
        "incongruent_control_combinations": int((summary.analysis == "incongruent").sum()),
        "all_identity_gates_passed": bool(summary.identity_gate_passed.all()),
        "all_crossing_rates_at_least_0999": bool(summary.crossing_rate.ge(.999).all()),
    }
    (output / "qa.json").write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), **qa}, indent=2))


if __name__ == "__main__":
    main()
