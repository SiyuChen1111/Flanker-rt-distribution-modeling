#!/usr/bin/env python3
"""SD1: predeclared late target-channel attenuation, branching from frozen C0v2.

Stage 1 uses the exact 10,000 core rows, never as a chronological sequence.
No historical candidate or canonical implementation is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/vam-sd1-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import skew

from analyze_layerwise_evidence_ww import make_ww
from canonical_choice_rt import apply_canonical_readout
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig
from run_c0v2_temporal_perturbation_sensitivity import prepare_inputs, load_manifest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/results/candidate_SD1_persistent_target_recovery"
AMPLITUDES = (0.05, 0.10, 0.20, 0.30)
QS = (0.0, 0.5, 1.0)
RHOS = (0.0, 0.50, 0.75, 0.90)
SEEDS = (2026090901, 2026090902, 2026090903, 2026090904, 2026090905)
ARMS = ("LATE_RECOVERY_GATE", "EARLY_GATE", "LATE_MATCHED_50MS")
DT = .01


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_hashes():
    base = ROOT / "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000"
    paths = [ROOT / "configs/canonical_baseline_manifest.json",
             base / "evidence_cache/representative_subset_layerwise_evidence.npz",
             base / "manifests/representative_subset_trial_to_stimulus_mapping.csv"]
    # Hash all pre-existing script dependencies, including visual generation code.
    paths += [p for p in (ROOT / "code/scripts").glob("*.py") if "SD1" not in p.name]
    for folder in ["c0v2_causal_commitment_baseline_20260813_v2",
                   "r5_choice_coupled_schedule_optimization_20260803",
                   "candidate_B_directional_initial_state_20260816",
                   "candidate_C_L0_locus_screen_20260816",
                   "candidate_C_L1_persistent_execution_20260816",
                   "candidate_C_L2_shared_vulnerability_20260816"]:
        paths += [p for p in (ROOT / "artifacts/results" / folder).rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))}


def predeclare(out):
    protocol = {
        "A": AMPLITUDES, "q": QS, "rho": RHOS, "seeds": SEEDS,
        "arms": ARMS, "classification": "SD1-A1",
        "locus": "late target-channel modulation; not target-derived evidence modulation",
        "static_scope": "exact canonical 10000 core rows; two groups; in-sample mechanistic diagnostic",
        "serial_scope_if_reached": "existing exact 3072 chronological pilot; participant/session/order/gap resets",
        "recovery_onset": "per canonical age group, mean D_state across ALL incongruent rows; first positive run of 3 samples following any negative mean sample; use run start",
        "gate": "signed stimulus-dependent target-channel input multiplied by 1-A*q*f; no baseline or recurrent current scaling",
        "signed_input_caveat": "multiplication attenuates negative currents toward zero too; quantify sign and do not call this source-selective sensory suppression",
        "late_gate": "f=clip((step-t_rec)/5,0,1); onset sample zero; 50ms ramp; held until commitment",
        "temporal_control_resolution": "A sustained late gate cannot match a 50ms early duration. Keep requested primary sustained late arm, add a fixed 50ms late pulse paired with the early pulse. Both pulses have identical 5-sample ramp weights .2,.4,.6,.8,1; report actual delivered dose through commitment. No sustained-versus-early temporal-specificity claim.",
        "early_pulse": "five samples immediately before t_rec; fail rather than truncate if fewer than 5 available",
        "late_pulse": "five samples immediately after t_rec; t_rec sample remains unmodified",
        "early_lead": "first meaningful global winner (top-runner gap>1e-6) before commitment; distinguish flanker from any wrong winner",
        "recovery": "first 3-sample positive target-minus-flanker run following flanker global leadership; completion must be <=commitment for causal recovery",
        "fast_cutoff": "frozen baseline incongruent RT 20th percentile per participant; same cutoff across A/q; also report median split for baseline trajectory classes",
        "recovery_delay_primary": "paired recovery onset shift among trials recovered before commitment in BOTH baseline and candidate; record non-recovery separately",
        "correct_RT_primary": "paired shift on trials committed correctly in BOTH conditions; also require positive surviving-correct distribution mean shift",
        "static_pass": "q=1 SAME A: more I errors, more I fast errors, slower correct RT (distribution and paired), later paired precommit recovery, lower correction after early flanker; conjunction pooled and no opposite directional reversal in either age group; valid and qualitative capture-correction retained",
        "architecture_preserved": "pC_pre and late-minus-fast CAF remain positive; corrected early-flanker trials remain >50% of early-flanker trials",
        "invalid": "nonfinite state; no-commitment increase >.05; >.05 of commitments in samples 0/1; canonical event invalid",
        "selection": "smallest passing A, no human fitting, no grid expansion; stop before persistence unless S1E",
        "stage1_classification_priority": "S1E pass; S1D invalid or architecture destroyed; S1A no measurable changes; S1B errors increase without full conjunction; otherwise S1C",
    }
    dump(out / "predeclared_protocol.json", protocol)
    return protocol


def recovery_start(signal, leadership=None, run=3):
    """Return first sustained recovery start after an earlier capture; NaN if none."""
    signal = np.atleast_2d(signal)
    capture = signal < 0 if leadership is None else np.atleast_2d(leadership)
    seen = np.maximum.accumulate(capture, axis=1)
    valid = np.zeros_like(capture, dtype=bool)
    for t in range(1, signal.shape[1] - run + 1):
        valid[:, t] = seen[:, t - 1] & np.all(signal[:, t:t + run] > 0, axis=1)
    return np.where(valid.any(axis=1), valid.argmax(axis=1).astype(float), np.nan)


def gate_weights(steps, onset, arm):
    t = np.arange(steps)
    if arm == "LATE_RECOVERY_GATE":
        return np.clip((t - onset) / 5, 0, 1).astype(np.float32)
    if onset < 5:
        raise ValueError("Five-sample early control is unavailable; do not truncate it")
    gate = np.zeros(steps, np.float32)
    start = onset - 5 if arm == "EARLY_GATE" else onset + 1
    if start + 5 > steps:
        raise ValueError("Matched pulse does not fit")
    gate[start:start + 5] = np.arange(1, 6, dtype=np.float32) / 5
    return gate


def modulate(x, target, a, q, weights):
    effective = x.copy()
    rows = np.arange(len(x))
    q = np.broadcast_to(np.asarray(q), (len(x),))
    factor = (1 - a * q[:, None] * weights[None, :]).astype(np.float32)
    effective[rows, :, target] *= factor
    return effective


def readout(base, states, cfg):
    return apply_canonical_readout(base, {"trajectory": states, "evidence_traj": states - cfg["threshold"]},
        cfg=ReadoutConfig("sustained_crossing", sustained_k=cfg["sustained_k"], margin=cfg["margin"],
                         min_decision_time=cfg["min_decision_time_seconds"]),
        threshold=cfg["threshold"], dt_ms=10, t0_seconds=0.)


def causal_check(frame, states, cfg):
    """Audit completion, valid same-winner window, suffix mutation, and prefixes."""
    crossed = frame.crossed.to_numpy(bool)
    commit = frame.commitment_step.to_numpy(int)
    choice = frame.pred_choice.to_numpy(int)
    start = frame.window_start_step.to_numpy(int)
    k = int(cfg["sustained_k"])
    assert np.isfinite(states).all()
    assert np.all(commit[crossed] == start[crossed] + k - 1)
    assert np.all(commit[~crossed] == states.shape[1] - 1)
    assert np.allclose(frame.decision_time, commit * DT)
    top = np.sort(states, axis=2)[:, :, -2:]
    leaders = states.argmax(axis=2)
    for offset in range(k):
        rows = np.flatnonzero(crossed); times = start[rows] + offset
        assert np.all(leaders[rows, times] == choice[rows])
        assert np.all(top[rows, times, 1] > cfg["threshold"])
        assert np.all(top[rows, times, 1] - top[rows, times, 0] >= cfg["margin"])
    modified = states.copy()
    for i in np.flatnonzero(crossed):
        modified[i, commit[i] + 1:] = 0
        modified[i, commit[i] + 1:, (choice[i] + 1) % 4] = 10
    again = readout(frame, modified, cfg)
    assert np.array_equal(again.pred_choice, choice)
    assert np.array_equal(again.commitment_step, commit)
    # Group equal-length prefixes for an all-row audit, without 10,000 calls.
    for step in np.unique(commit[crossed]):
        ix = np.flatnonzero(crossed & (commit == step))
        prefix = readout(frame.iloc[ix].reset_index(drop=True), states[ix, :step + 1], cfg)
        assert prefix.crossed.all()
        assert np.array_equal(prefix.pred_choice, choice[ix])
        assert np.all(prefix.commitment_step == step)
    return True


def simulate(item, effective):
    cfg, base = item["cfg"], item["base"]
    torch.manual_seed(20260530)
    ww = make_ww(80, 10, cfg["threshold"], 0., "cpu")
    with torch.no_grad():
        _, states, _ = ww.inference(torch.as_tensor(effective))
    states = states.numpy()
    frame = readout(base, states, cfg)
    frame["pred_rt"] = np.where(frame.crossed, frame.decision_time + base.fixed_nondecision_component, np.nan)
    frame["model_correct"] = frame.model_correct & frame.crossed
    causal_check(frame, states, cfg)
    return frame, states


def dynamics(frame, states, onset):
    f = frame.copy()
    n, steps, _ = states.shape
    rows = np.arange(n); time = np.arange(steps)[None, :]
    target, flanker = f.target_label.to_numpy(int), f.flanker_label.to_numpy(int)
    d = states[rows, :, target] - states[rows, :, flanker]
    top = np.sort(states, axis=2)
    meaningful = top[:, :, -1] - top[:, :, -2] > 1e-6
    pre = time < f.commitment_step.to_numpy()[:, None]
    first_valid = meaningful & pre
    first = first_valid.argmax(axis=1)
    leader = states.argmax(axis=2)
    f["early_wrong"] = first_valid.any(axis=1) & (leader[rows, first] != target)
    f["early_flanker"] = first_valid.any(axis=1) & (leader[rows, first] == flanker) & (target != flanker)
    flank_lead = (leader == flanker[:, None]) & (d < 0) & meaningful
    rec = recovery_start(d, flank_lead)
    crossover = recovery_start(d, flank_lead, run=1)
    crossed = f.crossed.to_numpy(bool)
    causal_rec = crossed & np.isfinite(rec) & (rec + 2 <= f.commitment_step.to_numpy())
    f["recovery_step_full_counterfactual"] = rec
    f["recovery_before_commitment"] = causal_rec
    f["recovery_time_s"] = np.where(causal_rec, rec * DT, np.nan)
    f["crossover_time_s"] = np.where(crossed & (crossover <= f.commitment_step.to_numpy()), crossover * DT, np.nan)
    f["recovery_confirmation_time_s"] = f.recovery_time_s + 2 * DT
    f["commitment_minus_recovery_s"] = f.decision_time - f.recovery_time_s
    f["D_state_at_commitment"] = d[rows, f.commitment_step.to_numpy(int)]
    f["commitment_before_gate"] = crossed & (f.commitment_step <= onset)
    return f, d


def caf_table(f, arm, a, q):
    rows = []
    f = f[f.crossed & f.pred_rt.notna()]
    for (age, uid, condition), part in f.groupby(["analysis_group", "user_id", "congruency"]):
        order = part.sort_values(["pred_rt", "row_index"], kind="stable")
        for b, ix in enumerate(np.array_split(np.arange(len(order)), 5), 1):
            cell = order.iloc[ix]
            if len(cell):
                rows.append(dict(arm=arm, A=a, q=q, analysis_group=age, user_id=uid, congruency=condition,
                                 bin=b, n=len(cell), n_correct=int(cell.model_correct.sum()),
                                 rt_s=cell.pred_rt.mean(), accuracy=cell.model_correct.mean()))
    return pd.DataFrame(rows)


def summary(f, baseline, caf, arm, a, q, age):
    crossed = f.crossed.to_numpy(bool); correct = f.model_correct.to_numpy(bool)
    inc = f.congruency.to_numpy(int) == 1
    obs_i = inc & crossed
    early = inc & f.early_flanker.to_numpy(bool)
    both_c = obs_i & correct & baseline.model_correct.to_numpy(bool) & baseline.crossed.to_numpy(bool)
    both_r = inc & f.recovery_before_commitment.to_numpy(bool) & baseline.recovery_before_commitment.to_numpy(bool)
    bcaf = caf[caf.congruency.eq(1)].groupby("bin").accuracy.mean()
    fast = f.pred_rt.to_numpy() <= baseline.fast_cutoff_s.to_numpy()
    def mean(col, mask):
        return float(f.loc[mask, col].mean()) if np.any(mask) else np.nan
    return dict(arm=arm, A=a, q=q, analysis_group=age, n=len(f), n_incongruent=int(inc.sum()),
        accuracy=float(correct[crossed].mean()), n_error=int((crossed & ~correct).sum()),
        rt_s=mean("pred_rt", crossed), correct_rt_s=mean("pred_rt", crossed & correct),
        error_rt_s=mean("pred_rt", crossed & ~correct), commitment_time_s=mean("decision_time", crossed),
        no_commitment_rate=float((~crossed).mean()),
        pathological_early_fraction=float((f.commitment_step.to_numpy()[crossed] <= 1).mean()),
        I_error_probability=float((crossed & ~correct & inc).sum() / inc.sum()),
        I_error_rate_among_committed=float((~correct[obs_i]).mean()),
        I_fast_error_probability=float((obs_i & ~correct & fast).sum() / inc.sum()),
        I_correct_rt_s=mean("pred_rt", obs_i & correct), I_error_rt_s=mean("pred_rt", obs_i & ~correct),
        surviving_correct_paired_rt_shift_s=float((f.loc[both_c, "pred_rt"] - baseline.loc[both_c, "pred_rt"]).mean()),
        surviving_correct_n=int(both_c.sum()),
        recovery_paired_shift_s=float((f.loc[both_r, "recovery_time_s"] - baseline.loc[both_r, "recovery_time_s"]).mean()),
        recovery_paired_n=int(both_r.sum()), recovery_time_s=mean("recovery_time_s", inc),
        recovery_before_commitment_probability=float(f.loc[inc, "recovery_before_commitment"].mean()),
        crossover_time_s=mean("crossover_time_s", inc),
        early_flanker_probability=float(f.loc[inc, "early_flanker"].mean()),
        early_wrong_probability=float(f.loc[inc, "early_wrong"].mean()),
        correction_probability=float(correct[early].mean()) if early.any() else np.nan,
        pC_pre=float(f.loc[inc & f.early_wrong, "model_correct"].mean()),
        commitment_minus_recovery_s=mean("commitment_minus_recovery_s", inc),
        I_commitment_before_gate_probability=float(f.loc[inc, "commitment_before_gate"].mean()),
        I_fastest_accuracy=float(bcaf.loc[1]), I_slowest_accuracy=float(bcaf.loc[5]),
        congruent_error_rate=float((crossed & ~correct & ~inc).sum() / (~inc).sum()),
        rt_sd_s=float(f.loc[crossed, "pred_rt"].std()), rt_skew=float(skew(f.loc[crossed, "pred_rt"])),
        canonical_identity_pass=True, finite_states=True)


def classify(screen):
    screen = screen.copy()
    for age, indexes in screen.groupby("analysis_group").groups.items():
        base = screen.loc[indexes].query("q == 0").iloc[0]
        for col in ["I_error_probability", "I_fast_error_probability", "I_correct_rt_s", "correction_probability", "no_commitment_rate"]:
            screen.loc[indexes, "delta_" + col] = screen.loc[indexes, col] - base[col]
    screen["dynamically_valid"] = (screen.delta_no_commitment_rate <= .05) & (screen.pathological_early_fraction <= .05) & screen.canonical_identity_pass & screen.finite_states
    screen["architecture_preserved"] = (screen.correction_probability > .5) & (screen.pC_pre > 0) & (screen.I_slowest_accuracy > screen.I_fastest_accuracy)
    cols = ["delta_I_error_probability", "delta_I_fast_error_probability", "delta_I_correct_rt_s", "surviving_correct_paired_rt_shift_s", "recovery_paired_shift_s"]
    screen["conjunction"] = (screen[cols] > 1e-10).all(axis=1) & (screen.delta_correction_probability < -1e-10)
    screen["row_pass"] = screen.conjunction & screen.dynamically_valid & screen.architecture_preserved
    passing = []
    for a in AMPLITUDES:
        candidate = screen[(screen.arm == ARMS[0]) & (screen.A == a) & (screen.q == 1)]
        pooled = candidate[candidate.analysis_group.eq("ALL")].iloc[0]
        ages = candidate[~candidate.analysis_group.eq("ALL")]
        direction = (ages[cols] >= -1e-10).all().all() and (ages.delta_correction_probability <= 1e-10).all()
        if pooled.row_pass and direction and candidate.dynamically_valid.all() and candidate.architecture_preserved.all():
            passing.append(a)
    primary = screen[(screen.arm == ARMS[0]) & (screen.q == 1) & screen.analysis_group.eq("ALL")]
    if passing:
        cls = "SD1-S1E"
    elif not (primary.dynamically_valid & primary.architecture_preserved).any():
        cls = "SD1-S1D"
    elif not (np.abs(primary[cols]).fillna(0) > 1e-10).any().any() and not (abs(primary.delta_correction_probability) > 1e-10).any():
        cls = "SD1-S1A"
    elif (primary.delta_I_error_probability > 1e-10).any():
        cls = "SD1-S1B"
    else:
        cls = "SD1-S1C"
    return screen, cls, min(passing) if passing else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--output-dir", type=Path, default=OUT)
    args = ap.parse_args(); out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / "predeclared_protocol.json").exists():
        raise FileExistsError("Refusing to overwrite an existing SD1 run")
    torch.set_num_threads(1)
    protocol = predeclare(out)
    before = frozen_hashes()
    dump(out / "canonical_integrity_manifest.json", {"before": before, "after": None, "unchanged": None})
    manifest = load_manifest(); inputs = prepare_inputs(manifest)
    baseline, states0, onsets = {}, {}, {}
    base_rows, curve_rows = [], []
    for age, item in inputs.items():
        frame, states = simulate(item, item["input"])
        assert np.array_equal(frame.pred_choice, item["base"].baseline_choice)
        assert np.array_equal(frame.commitment_step, item["base"].baseline_commitment_step)
        assert np.array_equal(frame.crossed, item["base"].baseline_crossed)
        assert np.allclose(frame.pred_rt, item["base"].baseline_rt, atol=1e-12, rtol=0)
        target, flank = frame.target_label.to_numpy(int), frame.flanker_label.to_numpy(int)
        d = states[np.arange(len(frame)), :, target] - states[np.arange(len(frame)), :, flank]
        inc = frame.congruency.eq(1)
        rec = recovery_start(d[inc].mean(axis=0))[0]
        if not np.isfinite(rec):
            raise RuntimeError("SD1-F0: no mean state recovery onset; do not invent a gate")
        onsets[age] = int(rec)
        frame, _ = dynamics(frame, states, int(rec))
        fast_cut = frame[inc].groupby("user_id").pred_rt.quantile(.2)
        median_cut = frame[inc].groupby("user_id").pred_rt.median()
        frame["fast_cutoff_s"] = frame.user_id.map(fast_cut)
        frame["baseline_class"] = "OTHER"
        fast = frame.pred_rt <= frame.user_id.map(median_cut)
        frame.loc[inc & ~frame.model_correct & fast, "baseline_class"] = "FAST ERROR"
        frame.loc[inc & frame.model_correct & fast, "baseline_class"] = "FAST CORRECT"
        frame.loc[inc & frame.model_correct & ~fast, "baseline_class"] = "SLOW CORRECT"
        baseline[age], states0[age] = frame, states
        base_rows.append(frame)
        for label, ix in frame.groupby("baseline_class").groups.items():
            for t, v in enumerate(d[np.asarray(ix)].mean(axis=0)):
                curve_rows.append(dict(analysis_group=age, baseline_class=label, time_s=t * DT, D_state=v, n=len(ix)))
        print(f"baseline {age}: identity passed, t_rec={int(rec)*10}ms", flush=True)
    dump(out / "recovery_onset.json", {"onset_step_by_group": onsets, "onset_seconds_by_group": {a: t * DT for a,t in onsets.items()}, "signal": "D_state", "definition": protocol["recovery_onset"], "human_data_used": False})
    pd.concat(base_rows).to_csv(out / "baseline_capture_recovery.csv", index=False)
    curves = pd.DataFrame(curve_rows); curves.to_csv(out / "baseline_mean_state_curves.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, age in zip(axes, inputs):
        for label in ["FAST ERROR", "FAST CORRECT", "SLOW CORRECT"]:
            cell = curves[(curves.analysis_group == age) & (curves.baseline_class == label)]
            ax.plot(cell.time_s * 1000, cell.D_state, label=label)
        ax.axhline(0, color=".5", lw=.7); ax.axvline(onsets[age]*10, color=".3", ls=":")
        ax.set(title=age, xlabel="Simulation time (ms)", xlim=(0, 350))
    axes[0].set_ylabel("Target minus flanker state"); axes[1].legend(fontsize=8)
    fig.suptitle("Full state trajectories; post-commitment recovery cannot revise choices")
    fig.tight_layout(); fig.savefig(out / "fig_baseline_capture_recovery.png", dpi=180); plt.close(fig)
    rows, cafs, dose_rows = [], [], []
    trial_path = out / "static_trial_level.csv.gz"
    import gzip
    with gzip.open(trial_path, "wt") as trial_stream:
        first_write = True
        for arm in ARMS:
            for a in AMPLITUDES:
                for q in QS:
                    frames, refs, local_cafs = [], [], []
                    for age, item in inputs.items():
                        b = baseline[age]
                        w = gate_weights(80, onsets[age], arm)
                        target = b.target_label.to_numpy(int)
                        effective = modulate(item["input"], target, a, q, w)
                        if q == 0:
                            f = b.copy(); states = states0[age]
                            assert np.array_equal(effective, item["input"])
                        else:
                            f, states = simulate(item, effective)
                            f, _ = dynamics(f, states, onsets[age])
                            if arm != "EARLY_GATE":
                                assert np.array_equal(states[:, :onsets[age]+1], states0[age][:, :onsets[age]+1])
                        f["fast_cutoff_s"] = b.fast_cutoff_s
                        f["baseline_class"] = b.baseline_class
                        f["arm"], f["A"], f["q"] = arm, a, q
                        f.to_csv(trial_stream, index=False, header=first_write); first_write = False
                        c = caf_table(f, arm, a, q); local_cafs.append(c)
                        rows.append(summary(f, b, c, arm, a, q, age))
                        frames.append(f); refs.append(b)
                        active = np.arange(80)[None,:] <= f.commitment_step.to_numpy()[:,None]
                        signed = item["input"][np.arange(len(b)), :, target]
                        attenuation = (signed - effective[np.arange(len(b)), :, target]) * .0156
                        dose_rows.append(dict(arm=arm, A=a, q=q, analysis_group=age,
                            scheduled_gate_area_s=float(w.sum() * DT),
                            delivered_gate_area_s=float((active * w).sum(axis=1).mean() * DT),
                            delivered_signed_current_area=float((attenuation * active).sum(axis=1).mean() * DT),
                            negative_target_input_fraction_in_gate=float((signed[:, w>0] < 0).mean())))
                    c = pd.concat(local_cafs, ignore_index=True); cafs.append(c)
                    rows.append(summary(pd.concat(frames, ignore_index=True), pd.concat(refs, ignore_index=True), c, arm, a, q, "ALL"))
                print(f"completed {arm} A={a}", flush=True)
    screen, cls, representative = classify(pd.DataFrame(rows))
    screen.to_csv(out / "static_vulnerability_screen.csv", index=False)
    pd.concat(cafs, ignore_index=True).to_csv(out / "static_caf_by_participant.csv", index=False)
    pd.DataFrame(dose_rows).to_csv(out / "temporal_control_dose_audit.csv", index=False)
    dump(out / "static_vulnerability_classification.json", {"classification": cls, "representative_A": representative, "stage2_authorized_by_gate": cls == "SD1-S1E", "no_grid_expansion": True})
    dump(out / "representative_A.json", {"A": representative, "selection": "smallest A satisfying the predeclared conjunction" if representative is not None else "none passed; persistence must not run"})
    after = frozen_hashes()
    dump(out / "canonical_integrity_manifest.json", {"before": before, "after": after, "unchanged": before == after, "baseline_identity": "10000/10000 choices, commitments, crossings and fixed RTs reproduced", "canonical_readout_used_for_every_condition": True, "protocol_sha256": digest(out / "predeclared_protocol.json"), "script_sha256": digest(Path(__file__)), "versions": {"torch":torch.__version__, "numpy":np.__version__, "pandas":pd.__version__}})
    assert before == after
    print(json.dumps({"classification": cls, "representative_A": representative}), flush=True)


if __name__ == "__main__":
    main()
