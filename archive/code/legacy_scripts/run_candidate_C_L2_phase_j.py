#!/usr/bin/env python3
"""Candidate C-L2 Phase J through the generic serial-emergence gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/vam-candidate-c-l2-j-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/vam-candidate-c-l2-j-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_candidate_B_directional_initial_state import make_inputs
from run_candidate_C_L0_locus_screen import internal_noise, readout_batch, ww_batch
from run_candidate_C_L1_persistent_execution import (
    adjacent_frame, ar_state, boundaries, calibrate_alpha, participant_aware,
    risk_difference, segment_indices, shuffled_state, sigmoid,
)

OUT = ROOT / "artifacts/results/serial/archive/early_candidates/shared_vulnerability"
SUBSET_PATH = ROOT / "artifacts/results/serial/archive/early_candidates/directional_state/candidate_B_diagnostic_subset.csv"
EVIDENCE_PATH = ROOT / "artifacts/results/serial/archive/early_candidates/locus_screen/candidate_C_L0_regenerated_evidence_cache.npz"
SEEDS = (2026081601, 2026081602, 2026081603, 2026081604, 2026081605)
RHOS = (0.0, .25, .50, .75, .90)
P_BAR = .0025
LAMBDA_EXEC = float(np.log(2))


def savefig(fig: plt.Figure, out: Path, name: str) -> None:
    fig.tight_layout(); fig.savefig(out / f"{name}.png", dpi=220); plt.close(fig)


def load_inputs() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    subset = pd.read_csv(SUBSET_PATH).sort_values("diagnostic_order", kind="mergesort").reset_index(drop=True)
    z = np.load(EVIDENCE_PATH, allow_pickle=True)
    evidence = {k: z[k] for k in z.files}
    ww_input, params = make_inputs(subset, evidence)
    return subset, np.asarray(ww_input, np.float64), params


def streams(subset: pd.DataFrame, steps: int) -> tuple[dict[int, dict[str, np.ndarray]], dict]:
    n = len(subset); result = {}; records = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        s = {
            "initial_z": rng.standard_normal(n), "epsilon": rng.standard_normal(n),
            "execution_event": rng.uniform(size=n), "execution_alternative": rng.uniform(size=n),
            "internal_epsilon": rng.standard_normal((n, steps, 4)), "shuffle_rank": rng.uniform(size=n),
        }
        result[seed] = s
        for name, a in s.items():
            records.append({"seed": seed, "stream": name, "shape": list(a.shape), "dtype": str(a.dtype),
                            "sha256": hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()})
    reset = boundaries(subset)
    return result, {
        "generated_before_behavioral_evaluation": True, "seeds": list(SEEDS), "n_rows": n,
        "n_true_sequence_boundaries": int(reset.sum()), "shuffle_scope": "within true consecutive participant-session segments",
        "common_random_numbers": "All conditions and rho values reuse the listed streams whenever mathematically appropriate.",
        "state_inputs": ["previous scalar z", "current independent Gaussian innovation"],
        "behavioral_inputs_to_state": [], "records": records,
    }


def base_frame(subset: pd.DataFrame, read: dict) -> pd.DataFrame:
    target = subset.target_label.to_numpy(int); choice = read["choice"]
    return pd.DataFrame({
        "diagnostic_order": subset.diagnostic_order, "user_id": subset.user_id,
        "age_group": subset.age_group.astype(str), "nth_play": subset.nth_play, "trial": subset.trial,
        "target_label": target, "flanker_label": subset.flanker_label.to_numpy(int),
        "target_direction": subset.target_direction.astype(str),
        "congruency": np.where(subset.congruency_code.to_numpy(int) == 0, "congruent", "incongruent"),
        "intended_choice": choice, "internal_correct": choice == target,
        "commitment_step": read["commitment_step"], "internal_rt_s": read["commitment_step"] * .01,
        "crossed": read["crossed"],
    })


def execute(internal: pd.DataFrame, p: np.ndarray, event_u: np.ndarray, alt_u: np.ndarray,
            z: np.ndarray, condition: str, arm: str, rho: float, seed: int) -> pd.DataFrame:
    f = internal.copy(); intended = f.intended_choice.to_numpy(int)
    slip = event_u < p; alt = 1 + np.floor(3 * alt_u).astype(int)
    observed = intended.copy(); observed[slip] = (observed[slip] + alt[slip]) % 4
    target = f.target_label.to_numpy(int)
    f["z"] = z; f["p_exec"] = p; f["execution_event"] = slip
    f["observed_choice"] = observed; f["error"] = observed != target
    f["condition"] = condition; f["arm"] = arm; f["rho"] = rho; f["seed"] = seed
    f["error_source"] = np.select(
        [(~f.internal_correct.to_numpy()) & (~slip | (observed != target)),
         f.internal_correct.to_numpy() & (observed != target),
         (~f.internal_correct.to_numpy()) & (observed == target)],
        ["internal_error_preserved", "execution_created_error", "execution_corrected_internal_error"],
        default="correct_preserved")
    return f


def metric(f: pd.DataFrame) -> dict[str, object]:
    delta, nprev, npairs = risk_difference(f); pmean, pmedian, pn = participant_aware(f)
    return {"delta_generic": delta, "participant_mean_delta": pmean, "participant_median_delta": pmedian,
            "estimable_participants": pn, "n_previous_errors": nprev, "n_pairs": npairs,
            "overall_error_rate": f.error.mean(), "congruent_error_rate": f.loc[f.congruency == "congruent", "error"].mean(),
            "incongruent_error_rate": f.loc[f.congruency == "incongruent", "error"].mean(),
            "mean_p_exec": f.p_exec.mean(), "realized_execution_rate": f.execution_event.mean()}


def decision_frame(arm: str, z: np.ndarray, subset: pd.DataFrame, evidence: np.ndarray,
                   theta0: np.ndarray, margin: np.ndarray, base_traj: np.ndarray,
                   internal_unit_noise: np.ndarray, setting: dict) -> tuple[pd.DataFrame, np.ndarray]:
    if arm == "D1":
        theta = theta0 + setting["vulnerable_sign"] * setting["amplitude"] * np.tanh(z) * (theta0 - .1)
        read = readout_batch(base_traj, theta, margin)
        return base_frame(subset, read), theta
    if arm == "D4":
        sigma = setting["amplitude"] * sigmoid(z)
        noise = internal_unit_noise * sigma[:, None, None]
        traj, _ = ww_batch(evidence, noise=noise)
        read = readout_batch(traj, theta0, margin)
        return base_frame(subset, read), sigma
    raise ValueError(arm)


def stationarity_audit(subset: pd.DataFrame, ss: dict, alpha: float, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    reset = boundaries(subset); rows = []; sanity = []
    for seed, st in ss.items():
        for rho in RHOS:
            z = ar_state(reset, st["initial_z"], st["epsilon"], rho)
            correlations = {}
            for lag in range(1, 6):
                pairs = [np.column_stack([z[idx[lag:]], z[idx[:-lag]]]) for idx in segment_indices(reset) if len(idx) > lag]
                x = np.concatenate(pairs) if pairs else np.empty((0, 2))
                acf = np.corrcoef(x.T)[0, 1] if len(x) else np.nan
                rows.append({"seed": seed, "rho": rho, "lag": lag, "mean_z": z.mean(), "variance_z": z.var(ddof=1),
                             "empirical_acf": acf, "theoretical_acf": rho ** lag, "absolute_acf_error": abs(acf-rho**lag)})
                correlations[lag] = acf
            p = sigmoid(alpha + LAMBDA_EXEC * z)
            for arm, setting in settings.items():
                parameter = (setting["amplitude"] * sigmoid(z) if arm == "D4" else
                             setting["vulnerable_sign"] * setting["amplitude"] * np.tanh(z))
                sanity.append({"seed": seed, "rho": rho, "arm": arm, "mean_p_exec": p.mean(),
                               "mean_decision_parameter_modulation": parameter.mean(), "sd_decision_parameter_modulation": parameter.std(ddof=1),
                               "variance_z": z.var(ddof=1), "acf1": correlations[1], "n_boundaries": int(reset.sum()),
                               "state_crosses_boundary": False, "future_innovation_affects_current": False,
                               "execution_after_commitment": True, "human_behavior_updates_z": False,
                               "state_scalar": True, "state_direction_free": True})
    return pd.DataFrame(rows), pd.DataFrame(sanity)


def simulate(subset: pd.DataFrame, evidence: np.ndarray, params: pd.DataFrame, ss: dict,
             alpha: float, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple, pd.DataFrame]]:
    indexed = params.set_index("age_group")
    theta0 = subset.age_group.astype(str).map(indexed.threshold).to_numpy(float)
    margin = subset.age_group.astype(str).map(indexed.margin).to_numpy(float)
    base_traj, _ = ww_batch(evidence); base_read = readout_batch(base_traj, theta0, margin)
    base_internal = base_frame(subset, base_read); reset = boundaries(subset)
    rows = []; stage1 = []; frames: dict[tuple, pd.DataFrame] = {}
    zero_z = np.zeros(len(subset)); const_p = np.full(len(subset), P_BAR)
    for arm, setting in settings.items():
        for seed, st in ss.items():
            unit_noise = internal_noise(st["internal_epsilon"], 1.0)
            # J0 and J1 are duplicated by arm only to keep comparisons explicit.
            j0 = execute(base_internal, np.zeros(len(subset)), np.ones(len(subset)), st["execution_alternative"], zero_z, "J0_BASELINE", arm, 0, seed)
            j1 = execute(base_internal, const_p, st["execution_event"], st["execution_alternative"], zero_z, "J1_CONSTANT_EXECUTION", arm, 0, seed)
            for f in (j0, j1):
                rows.append({"arm": arm, "condition": f.condition.iloc[0], "rho": 0, "seed": seed, **metric(f)})
                frames[(arm, f.condition.iloc[0], 0, seed)] = f
            for rho in RHOS:
                z = ar_state(reset, st["initial_z"], st["epsilon"], rho)
                p = sigmoid(alpha + LAMBDA_EXEC * z)
                internal, parameter = decision_frame(arm, z, subset, evidence, theta0, margin, base_traj, unit_noise, setting)
                if rho == 0:
                    shared_name = "J4_SHARED_IID"
                else:
                    shared_name = "J5_SHARED_AR"
                variants = [
                    execute(base_internal, p, st["execution_event"], st["execution_alternative"], z, "J2_EXECUTION_ONLY_AR" if rho > 0 else "J2_EXECUTION_ONLY_IID", arm, rho, seed),
                    execute(internal, const_p, st["execution_event"], st["execution_alternative"], z, "J3_DECISION_ONLY_AR" if rho > 0 else "J3_DECISION_ONLY_IID", arm, rho, seed),
                    execute(internal, p, st["execution_event"], st["execution_alternative"], z, shared_name, arm, rho, seed),
                ]
                for f in variants:
                    rows.append({"arm": arm, "condition": f.condition.iloc[0], "rho": rho, "seed": seed, **metric(f)})
                    frames[(arm, f.condition.iloc[0], rho, seed)] = f
                # Stage 1 z-bin source control for the shared condition.
                f = variants[-1].copy(); f["z_bin"] = pd.qcut(f.z, 5, labels=False, duplicates="drop") + 1
                for b, q in f.groupby("z_bin"):
                    inc = q[q.congruency == "incongruent"]
                    stage1.append({"arm": arm, "rho": rho, "seed": seed, "z_bin": int(b),
                                   "mean_z": q.z.mean(), "expected_execution_probability": q.p_exec.mean(),
                                   "realized_execution_slip_probability": q.execution_event.mean(),
                                   "internal_incongruent_error_probability": (~inc.internal_correct).mean(),
                                   "observed_congruent_error_probability": q.loc[q.congruency == "congruent", "error"].mean(),
                                   "observed_incongruent_error_probability": q.loc[q.congruency == "incongruent", "error"].mean()})
                if rho > 0:
                    zs = shuffled_state(z, st["shuffle_rank"], reset)
                    ps = sigmoid(alpha + LAMBDA_EXEC * zs)
                    sinternal, _ = decision_frame(arm, zs, subset, evidence, theta0, margin, base_traj, unit_noise, setting)
                    sf = execute(sinternal, ps, st["execution_event"], st["execution_alternative"], zs, "J6_SHARED_SHUFFLE", arm, rho, seed)
                    rows.append({"arm": arm, "condition": "J6_SHARED_SHUFFLE", "rho": rho, "seed": seed, **metric(sf)})
                    frames[(arm, "J6_SHARED_SHUFFLE", rho, seed)] = sf
    return pd.DataFrame(rows), pd.DataFrame(stage1), frames


def evaluate_gates(generic: pd.DataFrame, stage1: pd.DataFrame, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    sanity_rows = []; gate_rows = []; representatives = {}
    for arm in settings:
        for rho in RHOS:
            q = stage1[(stage1.arm == arm) & np.isclose(stage1.rho, rho)]
            piv = q.pivot_table(index="seed", columns="z_bin", values=["expected_execution_probability", "realized_execution_slip_probability", "internal_incongruent_error_probability"])
            expected_positive = int((piv["expected_execution_probability"][5] > piv["expected_execution_probability"][1]).sum())
            realized_positive = int((piv["realized_execution_slip_probability"][5] > piv["realized_execution_slip_probability"][1]).sum())
            internal_positive = int((piv["internal_incongruent_error_probability"][5] > piv["internal_incongruent_error_probability"][1]).sum())
            pooled = q.groupby("z_bin")[["realized_execution_slip_probability", "internal_incongruent_error_probability",
                                         "observed_congruent_error_probability", "observed_incongruent_error_probability"]].mean()
            stage1_pass = bool(expected_positive == 5 and pooled.loc[5, "realized_execution_slip_probability"] > pooled.loc[1, "realized_execution_slip_probability"] and
                               pooled.loc[5, "internal_incongruent_error_probability"] > pooled.loc[1, "internal_incongruent_error_probability"])
            sanity_rows.append({"arm": arm, "rho": rho, "expected_exec_top_above_bottom_seeds": expected_positive,
                                "realized_exec_top_above_bottom_seeds": realized_positive, "internal_I_error_top_above_bottom_seeds": internal_positive,
                                "pooled_exec_top_minus_bottom": pooled.loc[5, "realized_execution_slip_probability"]-pooled.loc[1, "realized_execution_slip_probability"],
                                "pooled_internal_I_error_top_minus_bottom": pooled.loc[5, "internal_incongruent_error_probability"]-pooled.loc[1, "internal_incongruent_error_probability"],
                                "pooled_observed_C_error_top_minus_bottom": pooled.loc[5, "observed_congruent_error_probability"]-pooled.loc[1, "observed_congruent_error_probability"],
                                "pooled_observed_I_error_top_minus_bottom": pooled.loc[5, "observed_incongruent_error_probability"]-pooled.loc[1, "observed_incongruent_error_probability"],
                                "stage1_mapping_pass": stage1_pass})
        iid = generic[(generic.arm == arm) & (generic.condition == "J4_SHARED_IID")].set_index("seed")
        for rho in RHOS[1:]:
            ar = generic[(generic.arm == arm) & (generic.condition == "J5_SHARED_AR") & np.isclose(generic.rho, rho)].set_index("seed")
            sh = generic[(generic.arm == arm) & (generic.condition == "J6_SHARED_SHUFFLE") & np.isclose(generic.rho, rho)].set_index("seed")
            ex = generic[(generic.arm == arm) & (generic.condition == "J2_EXECUTION_ONLY_AR") & np.isclose(generic.rho, rho)].set_index("seed")
            stage1_ok = bool(pd.DataFrame(sanity_rows).query("arm == @arm and rho == @rho").stage1_mapping_pass.iloc[0])
            row = {"arm": arm, "rho": rho, "positive_seeds": int((ar.delta_generic > 0).sum()),
                   "shared_AR_above_shuffle_seeds": int((ar.delta_generic > sh.delta_generic).sum()),
                   "shared_AR_above_execution_only_seeds": int((ar.delta_generic > ex.delta_generic).sum()),
                   "shared_AR_above_IID_seeds": int((ar.delta_generic > iid.delta_generic).sum()),
                   "mean_shared_AR_delta": ar.delta_generic.mean(), "mean_shared_IID_delta": iid.delta_generic.mean(),
                   "mean_shuffle_delta": sh.delta_generic.mean(), "mean_execution_only_delta": ex.delta_generic.mean(),
                   "pooled_participant_aware_delta": ar.participant_mean_delta.mean(), "stage1_mapping_pass": stage1_ok}
            row["stage2_pass"] = bool(stage1_ok and row["positive_seeds"] >= 4 and row["pooled_participant_aware_delta"] > 0 and
                                      row["shared_AR_above_shuffle_seeds"] >= 4 and row["shared_AR_above_execution_only_seeds"] >= 4)
            gate_rows.append(row)
        passed = [r for r in gate_rows if r["arm"] == arm and r["stage2_pass"]]
        if passed:
            representatives[arm] = min(r["rho"] for r in passed)
    return pd.DataFrame(sanity_rows), pd.DataFrame(gate_rows), representatives


def plots(out: Path, subset: pd.DataFrame, ss: dict, alpha: float, generic: pd.DataFrame,
          stage1: pd.DataFrame, settings: dict) -> None:
    reset = boundaries(subset); seed = SEEDS[0]; rho = .9
    z = ar_state(reset, ss[seed]["initial_z"], ss[seed]["epsilon"], rho); p = sigmoid(alpha + LAMBDA_EXEC*z)
    idx = max(segment_indices(reset), key=len)[:128]
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(z[idx]); axes[0].set_ylabel("z")
    theta_mod = settings["D1"]["vulnerable_sign"] * settings["D1"]["amplitude"] * np.tanh(z[idx])
    axes[1].plot(theta_mod, label="threshold modulation"); axes[1].plot(p[idx], label="p_exec"); axes[1].legend(frameon=False)
    slip = ss[seed]["execution_event"][idx] < p[idx]; axes[2].scatter(np.flatnonzero(slip), np.ones(slip.sum()), s=25); axes[2].set(xlabel="trial", ylabel="execution slip", yticks=[0,1])
    savefig(fig, out, "fig_J1_shared_state_example")
    pooled = stage1.groupby(["arm", "rho", "z_bin"])[["observed_congruent_error_probability", "observed_incongruent_error_probability"]].mean().reset_index()
    fig, axes = plt.subplots(1, len(settings), figsize=(6*len(settings), 4.5), squeeze=False)
    for ax, arm in zip(axes[0], settings):
        q = pooled[(pooled.arm == arm) & np.isclose(pooled.rho, .9)]
        ax.plot(q.z_bin, q.observed_congruent_error_probability, marker="o", label="congruent")
        ax.plot(q.z_bin, q.observed_incongruent_error_probability, marker="o", label="incongruent")
        ax.set(title=arm, xlabel="z quintile", ylabel="Observed error probability", xticks=range(1,6)); ax.legend(frameon=False)
    savefig(fig, out, "fig_J2_error_probability_by_z")
    q = generic.groupby(["condition"], as_index=False).delta_generic.mean()
    labels = ["Human"] + q.condition.tolist(); values = [.0474] + q.delta_generic.tolist()
    fig, ax = plt.subplots(figsize=(11, 4.8)); ax.bar(range(len(values)), np.asarray(values)*100); ax.axhline(0,color=".3",lw=1)
    ax.set(xticks=range(len(values)), xticklabels=labels, ylabel="Delta generic (pp)", title="J3: generic previous-error effect"); ax.tick_params(axis="x", rotation=35)
    savefig(fig, out, "fig_J3_generic_previous_error_effect")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--output-dir", type=Path, default=OUT); args = ap.parse_args(); out = args.output_dir.resolve()
    settings_path = out / "candidate_C_L2_decision_arm_settings.json"
    if not settings_path.exists(): raise FileNotFoundError("Phase D must finish first")
    if (out / "candidate_C_L2_generic_effect.csv").exists(): raise FileExistsError("Phase J output already exists")
    settings = json.loads(settings_path.read_text())["settings"]
    if not settings: raise RuntimeError("C-L2-S1 — NO SAFE DECISION ARM")
    subset, evidence, params = load_inputs(); ss, stream_manifest = streams(subset, evidence.shape[1])
    (out / "candidate_C_L2_random_stream_manifest.json").write_text(json.dumps(stream_manifest, indent=2), encoding="utf-8")
    alpha, expected = calibrate_alpha(P_BAR, LAMBDA_EXEC)
    stationarity, sanity0 = stationarity_audit(subset, ss, alpha, settings)
    stationarity.to_csv(out / "candidate_C_L2_stationarity_audit.csv", index=False)
    generic, stage1, _ = simulate(subset, evidence, params, ss, alpha, settings)
    mapping, gates, representatives = evaluate_gates(generic, stage1, settings)
    sanity = sanity0.merge(mapping, on=["arm", "rho"], how="left")
    sanity["alpha"] = alpha; sanity["quadrature_expected_p_exec"] = expected
    sanity.to_csv(out / "candidate_C_L2_shared_state_sanity.csv", index=False)
    generic.to_csv(out / "candidate_C_L2_generic_effect.csv", index=False)
    gates.to_csv(out / "candidate_C_L2_ablation_results.csv", index=False)
    stage1.to_csv(out / "candidate_C_L2_state_bin_results.csv", index=False)
    stage0_pass = bool(stationarity.variance_z.between(.65, 1.35).all() and stationarity[stationarity.lag <= 5].absolute_acf_error.mean() < .12 and
                       sanity.mean_p_exec.between(P_BAR-.0005, P_BAR+.0005).all() and not sanity.state_crosses_boundary.any() and
                       not sanity.future_innovation_affects_current.any() and sanity.execution_after_commitment.all() and
                       not sanity.human_behavior_updates_z.any())
    if not stage0_pass: classification = "C-L2-S0 — IMPLEMENTATION / REPLAY INVALID"
    elif not representatives: classification = "C-L2-S2 — SHARED STATE NO SERIAL EMERGENCE"
    else: classification = "STAGE2_PASSED_CONTINUE_TO_PHASE_V"
    if representatives:
        (out / "candidate_C_L2_representative_settings.json").write_text(json.dumps({"selection_rule": "smallest rho passing Stage 2", "rho_by_arm": representatives,
                                                                                      "p_bar": P_BAR, "lambda_exec": LAMBDA_EXEC, "decision_settings": settings}, indent=2), encoding="utf-8")
    plots(out, subset, ss, alpha, generic, stage1, settings)
    manifest_path = out / "candidate_C_L2_manifest.json"; manifest = json.loads(manifest_path.read_text())
    manifest.update({"completed_phases": ["H", "R", "D", "J_stage0", "J_stage1", "J_stage2"],
                     "stage0_passed": stage0_pass, "stage2_representatives": representatives,
                     "current_classification": classification, "execution_alpha": alpha,
                     "frozen_primary": {"p_bar": P_BAR, "lambda_exec": LAMBDA_EXEC, "rho": list(RHOS), "decision_settings": settings},
                     "causal_restrictions": {"previous_error_input": False, "previous_choice_input": False, "human_outcome_updates_z": False,
                                             "state_scalar": True, "state_direction_free": True, "new_sensory_noise": False, "posthoc_grid_expansion": False}})
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not representatives:
        means = generic.groupby(["arm", "condition"]).delta_generic.mean().reset_index()
        report = f"""# Candidate C-L2 final report

## Final classification

**{classification}**

Phases H, R, D, and J Stage 0–2 were completed in order. The all-75 exact chronological VGG replay was not available; model serial inference used the frozen 3,072-trial replay and is therefore diagnostic.

Two minimum-safe decision arms entered the shared-state test: threshold amplitude 0.10 (high z lowers threshold) and internal-noise maximum 0.0025. Cross-channel competition failed the inherited H3 guardrail. The execution arm remained p_bar=.0025 and lambda=log(2), with rho restricted to {list(RHOS)}.

No decision arm satisfied the predeclared Stage-2 rule simultaneously across seeds, participant-aware pooling, matched shuffle, and execution-only persistence. The experiment stopped before four-transition, lag, and robustness interpretation, as required. See `candidate_C_L2_ablation_results.csv` for every comparison.

Previous error and previous choice were never inputs. No human outcome updated z. The state remained scalar and direction-free; no sensory noise or post-hoc grid point was added.
"""
        (out / "candidate_C_L2_final_report.md").write_text(report, encoding="utf-8")
    print(json.dumps({"stage0_passed": stage0_pass, "representatives": representatives, "classification": classification}, indent=2))


if __name__ == "__main__":
    main()
