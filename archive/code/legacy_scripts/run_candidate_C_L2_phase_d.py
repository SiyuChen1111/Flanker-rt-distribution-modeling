#!/usr/bin/env python3
"""Candidate C-L2 Phase D: paired decision-arm susceptibility screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/vam-candidate-c-l2-d-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/vam-candidate-c-l2-d-cache")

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
from run_candidate_C_L0_locus_screen import (
    dynamic_validity, internal_noise, readout_batch, summarize_setting,
    trial_frame, ww_batch,
)

OUT = ROOT / "artifacts/results/serial/archive/early_candidates/shared_vulnerability"
SUBSET = ROOT / "artifacts/results/serial/archive/early_candidates/directional_state/candidate_B_diagnostic_subset.csv"
EVIDENCE = ROOT / "artifacts/results/serial/archive/early_candidates/locus_screen/candidate_C_L0_regenerated_evidence_cache.npz"
GRID = {"D1": (.10, .25, .50), "D3": (.10, .25, .50), "D4": (.0025, .005, .010)}
SEEDS = (2026081601, 2026081602, 2026081603, 2026081604, 2026081605)
FAST_FLOOR = -.05
PC_PRE_FLOOR = -.10


def savefig(fig: plt.Figure, out: Path, name: str) -> None:
    fig.tight_layout(); fig.savefig(out / f"{name}.png", dpi=220); plt.close(fig)


def load() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    subset = pd.read_csv(SUBSET)
    z = np.load(EVIDENCE, allow_pickle=True)
    evidence = {k: z[k] for k in z.files}
    ww_input, params = make_inputs(subset, evidence)
    return subset, np.asarray(ww_input, np.float64), params


def summarize(subset: pd.DataFrame, read: dict, condition: str, locus: str, amp: float,
              seed: int, dyn: dict) -> dict:
    f = trial_frame(subset, read, condition, locus, amp, seed)
    row = summarize_setting(f, dyn)
    return row


def run_screen() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    subset, evidence, params = load()
    indexed = params.set_index("age_group")
    theta0 = subset.age_group.astype(str).map(indexed.threshold).to_numpy(float)
    margin = subset.age_group.astype(str).map(indexed.margin).to_numpy(float)
    base_traj, base_diag = ww_batch(evidence)
    base_read = readout_batch(base_traj, theta0, margin)
    base_dyn = {**base_diag, "minimum_threshold": theta0.min(), "maximum_threshold": theta0.max(),
                "saturation_fraction": float((base_traj > .98).mean()), "current_sd": 0.0}
    base = summarize(subset, base_read, "D0", "D0", 0, 20260816, base_dyn)
    base["dynamically_valid"] = True; base["validity_reason"] = "frozen baseline"
    rows = [base]

    # D1 paired signed threshold counterfactuals on identical trajectories.
    for amp in GRID["D1"]:
        for sign in (-1, 1):
            theta = theta0 + sign * amp * (theta0 - .1)
            read = readout_batch(base_traj, theta, margin)
            dyn = {**base_dyn, "minimum_threshold": theta.min(), "maximum_threshold": theta.max()}
            row = summarize(subset, read, f"D1_a{amp:g}_sign{sign:+d}", "D1", amp, 20260816, dyn)
            row["sign"] = sign; row["dynamically_valid"], row["validity_reason"] = dynamic_validity({**row, "locus": "L1"}, base)
            rows.append(row)

    # D3 paired recurrent counterfactuals on identical evidence.
    for amp in GRID["D3"]:
        for sign in (-1, 1):
            cross = np.full(len(subset), -.0497 * (1 + sign * amp))
            traj, diag = ww_batch(evidence, cross=cross)
            read = readout_batch(traj, theta0, margin)
            dyn = {**diag, "minimum_threshold": theta0.min(), "maximum_threshold": theta0.max(),
                   "minimum_cross_inhibition": cross.min(), "maximum_cross_inhibition": cross.max(),
                   "saturation_fraction": float((traj > .98).mean()), "current_sd": 0.0}
            row = summarize(subset, read, f"D3_a{amp:g}_sign{sign:+d}", "D3", amp, 20260816, dyn)
            row["sign"] = sign; row["dynamically_valid"], row["validity_reason"] = dynamic_validity({**row, "locus": "L3"}, base)
            rows.append(row)

    # D4 sigma=0 versus positive amplitudes with common innovations per seed.
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        epsilon = rng.standard_normal((len(subset), evidence.shape[1], 4))
        for amp in GRID["D4"]:
            noise = internal_noise(epsilon, amp)
            traj, diag = ww_batch(evidence, noise=noise)
            read = readout_batch(traj, theta0, margin)
            dyn = {**diag, "minimum_threshold": theta0.min(), "maximum_threshold": theta0.max(),
                   "saturation_fraction": float((traj > .98).mean()), "current_sd": float(noise.std()),
                   "current_to_I0_ratio": float(noise.std() / .3255), "channel_sum_max_abs": float(np.abs(noise.sum(axis=2)).max())}
            row = summarize(subset, read, f"D4_a{amp:g}_s{seed}", "D4", amp, seed, dyn)
            row["sign"] = 1; row["dynamically_valid"], row["validity_reason"] = dynamic_validity({**row, "locus": "L4"}, base)
            rows.append(row)

    raw = pd.DataFrame(rows)
    raw["h3_fast_accuracy_change"] = raw.fastest_bin_incongruent_accuracy - base["fastest_bin_incongruent_accuracy"]
    raw["h3_pC_pre_change"] = raw.pC_pre - base["pC_pre"]
    raw["h3_preserved"] = (raw.h3_fast_accuracy_change >= FAST_FLOOR) & (raw.h3_pC_pre_change >= PC_PRE_FLOOR)

    contrasts = []
    settings: dict[str, dict] = {}
    for locus in ("D1", "D3"):
        q = raw[raw.locus.eq(locus)]
        for amp, a in q.groupby("amplitude"):
            signed = a.set_index("sign")
            # Vulnerability direction is defined only from model incongruent errors.
            vulnerable_sign = int(signed.incongruent_error_rate.idxmax())
            protected_sign = -vulnerable_sign
            v, p = signed.loc[vulnerable_sign], signed.loc[protected_sign]
            contrasts.append({
                "locus": locus, "amplitude": amp, "vulnerable_sign": vulnerable_sign,
                "vulnerable_error_rate": v.incongruent_error_rate, "protected_error_rate": p.incongruent_error_rate,
                "baseline_error_rate": base["incongruent_error_rate"],
                "delta_I_state": v.incongruent_error_rate - p.incongruent_error_rate,
                "delta_I_vulnerable_vs_baseline": v.incongruent_error_rate - base["incongruent_error_rate"],
                "vulnerable_fast_accuracy": v.fastest_bin_incongruent_accuracy,
                "vulnerable_pC_pre": v.pC_pre, "fast_change": v.h3_fast_accuracy_change,
                "pC_pre_change": v.h3_pC_pre_change, "h3_preserved": bool(v.h3_preserved),
                "dynamically_valid": bool(v.dynamically_valid and p.dynamically_valid),
                "no_decision_rate": 1 - v.crossing_rate, "pathological_early_commitment_rate": v.immediate_commitment_fraction,
                "error_minus_correct_commitment_s": v.error_minus_correct_decision_time_s,
                **{f"caf_accuracy_bin{i}": v[f"caf_accuracy_bin{i}"] for i in range(1, 6)},
            })
    q = raw[raw.locus.eq("D4")]
    for amp, a in q.groupby("amplitude"):
        contrasts.append({
            "locus": "D4", "amplitude": amp, "vulnerable_sign": 1,
            "vulnerable_error_rate": a.incongruent_error_rate.mean(), "protected_error_rate": base["incongruent_error_rate"],
            "baseline_error_rate": base["incongruent_error_rate"],
            "delta_I_state": a.incongruent_error_rate.mean() - base["incongruent_error_rate"],
            "delta_I_vulnerable_vs_baseline": a.incongruent_error_rate.mean() - base["incongruent_error_rate"],
            "positive_seeds": int((a.incongruent_error_rate > base["incongruent_error_rate"]).sum()),
            "vulnerable_fast_accuracy": a.fastest_bin_incongruent_accuracy.mean(), "vulnerable_pC_pre": a.pC_pre.mean(),
            "fast_change": a.h3_fast_accuracy_change.mean(), "pC_pre_change": a.h3_pC_pre_change.mean(),
            "h3_preserved": bool(a.h3_preserved.all()), "dynamically_valid": bool(a.dynamically_valid.all()),
            "no_decision_rate": 1 - a.crossing_rate.mean(), "pathological_early_commitment_rate": a.immediate_commitment_fraction.mean(),
            "error_minus_correct_commitment_s": a.error_minus_correct_decision_time_s.mean(),
            **{f"caf_accuracy_bin{i}": a[f"caf_accuracy_bin{i}"].mean() for i in range(1, 6)},
        })
    screen = pd.DataFrame(contrasts).sort_values(["locus", "amplitude"])

    classes = []
    for locus, q in screen.groupby("locus"):
        stable = (q.delta_I_state > 0)
        if locus == "D4":
            stable &= q.positive_seeds.fillna(0).ge(4)
        safe = stable & q.h3_preserved & q.dynamically_valid
        monotonic = bool(np.all(np.diff(q.delta_I_state.to_numpy()) >= -1e-12))
        if not q.dynamically_valid.any():
            cls = "D-S4 — DYNAMICALLY PATHOLOGICAL"
        elif not stable.any():
            cls = "D-S1 — NO ERROR-SUSCEPTIBILITY CONTROL"
        elif not safe.any():
            cls = "D-S2 — H3 TRADE-OFF"
        else:
            cls = "D-S3 — SAFE SUSCEPTIBILITY ARM"
            chosen = q[safe].sort_values("amplitude").iloc[0]
            settings[locus] = {"amplitude": float(chosen.amplitude), "vulnerable_sign": int(chosen.vulnerable_sign),
                               "selection_rule": "smallest predeclared stable-positive magnitude preserving inherited H3"}
        classes.append({"locus": locus, "classification": cls, "monotonic_delta_I": monotonic,
                        "safe_amplitudes": json.dumps(q.loc[safe, "amplitude"].tolist()),
                        "representative_amplitude": settings.get(locus, {}).get("amplitude", np.nan),
                        "vulnerable_sign": settings.get(locus, {}).get("vulnerable_sign", np.nan)})
    return raw, screen, {"settings": settings, "classification": pd.DataFrame(classes)}


def plots(out: Path, screen: pd.DataFrame, classes: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for locus, q in screen.groupby("locus"):
        ax.plot(q.amplitude, q.delta_I_state * 100, marker="o", label=locus)
    ax.axhline(0, color=".3", lw=1); ax.set(xlabel="Predeclared amplitude", ylabel="Vulnerable minus protected I-error rate (pp)", title="D1: decision-state error susceptibility"); ax.legend(frameon=False)
    savefig(fig, out, "fig_D1_incongruent_error_sensitivity")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for locus, q in screen.groupby("locus"):
        ax.scatter(q.delta_I_state * 100, q.fast_change * 100, label=locus, s=55)
    ax.axhline(FAST_FLOOR * 100, color="red", ls="--"); ax.set(xlabel="I-error susceptibility (pp)", ylabel="Fast-bin accuracy change (pp)", title="D2: H3 preservation versus susceptibility"); ax.legend(frameon=False)
    savefig(fig, out, "fig_D2_H3_tradeoff")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for row in classes.itertuples():
        if not np.isfinite(row.representative_amplitude): continue
        q = screen[(screen.locus == row.locus) & np.isclose(screen.amplitude, row.representative_amplitude)].iloc[0]
        ax.plot(range(1, 6), [q[f"caf_accuracy_bin{i}"] for i in range(1, 6)], marker="o", label=row.locus)
    ax.set(xlabel="Incongruent RT quintile", ylabel="Accuracy", title="D3: state-conditioned CAF at minimum-safe amplitudes", xticks=range(1, 6)); ax.legend(frameon=False)
    savefig(fig, out, "fig_D3_state_conditioned_CAF")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--output-dir", type=Path, default=OUT); args = ap.parse_args()
    out = args.output_dir.resolve()
    if not (out / "candidate_C_L2_predeclared_shared_grid.json").exists():
        raise FileNotFoundError("Phase H/R and the frozen C-L2 grid must exist first")
    target = out / "candidate_C_L2_decision_arm_screen.csv"
    if target.exists(): raise FileExistsError(f"Refusing to overwrite {target}")
    before = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [SUBSET, EVIDENCE]}
    raw, screen, result = run_screen()
    screen.to_csv(target, index=False)
    classes = result["classification"]; classes.to_csv(out / "candidate_C_L2_decision_arm_classification.csv", index=False)
    settings = {"declared_grid_path": "candidate_C_L2_predeclared_shared_grid.json", "settings": result["settings"],
                "all_D_S3_arms_carried_forward": True, "human_values_used_for_direction_or_amplitude": False}
    (out / "candidate_C_L2_decision_arm_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    raw.to_csv(out / "candidate_C_L2_decision_arm_raw_conditions.csv", index=False)
    plots(out, screen, classes)
    after = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [SUBSET, EVIDENCE]}
    if before != after: raise AssertionError("Frozen replay inputs changed")
    manifest_path = out / "candidate_C_L2_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["completed_phases"] = ["H", "R", "D"]
    manifest["decision_arm_settings"] = settings
    manifest["decision_arm_input_integrity"] = before == after
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(classes.to_string(index=False)); print(json.dumps(settings, indent=2))


if __name__ == "__main__":
    main()
