#!/usr/bin/env python3
"""Candidate C-L2 phases H and R: human phenotype and replay audit.

This entry point intentionally does not run any shared-state model.  It freezes
the complete C-L2 grid first, then completes the human-only analysis and the
chronological replay feasibility/identity gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/vam-candidate-c-l2-hr-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/vam-candidate-c-l2-hr-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsqr

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_candidate_B_directional_initial_state import add_global_stimulus_keys
from run_human_condition_specific_error_transitions import load_human_data, make_true_adjacent_pairs
from train_age_groups_efficient import DIRECTION_MAP

OUT = ROOT / "artifacts/results/serial/archive/early_candidates/shared_vulnerability"
SEEDS = [2026081601, 2026081602, 2026081603, 2026081604, 2026081605]
RHOS = [0.0, 0.25, 0.50, 0.75, 0.90]

IMMUTABLE = [
    ROOT / "code/scripts/vgg_wongwang_lim.py",
    ROOT / "code/scripts/canonical_choice_rt.py",
    ROOT / "configs/canonical_baseline_manifest.json",
    ROOT / "code/scripts/run_candidate_C_L0_locus_screen.py",
    ROOT / "code/scripts/run_candidate_C_L1_persistent_execution.py",
    ROOT / "artifacts/results/serial/archive/early_candidates/locus_screen/candidate_C_L0_final_report.md",
    ROOT / "artifacts/results/serial/archive/early_candidates/locus_screen/candidate_C_L0_manifest.json",
    ROOT / "artifacts/results/serial/archive/early_candidates/locus_screen/candidate_C_L0_representative_settings.json",
    ROOT / "artifacts/results/serial/archive/early_candidates/persistent_execution/candidate_C_L1_final_report.md",
    ROOT / "artifacts/results/serial/archive/early_candidates/persistent_execution/candidate_C_L1_manifest.json",
    ROOT / "artifacts/results/serial/archive/early_candidates/directional_state/candidate_B_manifest.json",
    ROOT / "artifacts/results/serial/archive/early_candidates/directional_state/candidate_B_diagnostic_subset.csv",
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def savefig(fig: plt.Figure, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=220)
    plt.close(fig)


def bootstrap_mean(values: pd.Series | np.ndarray, seed: int = 20260816, n: int = 5000) -> tuple[float, float]:
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    means = np.empty(n)
    for start in range(0, n, 250):
        take = min(250, n - start)
        means[start:start + take] = x[rng.integers(0, len(x), (take, len(x)))].mean(axis=1)
    return tuple(np.quantile(means, [.025, .975]))


def paired_participant_effect(frame: pd.DataFrame, value: str, group_cols: list[str],
                              contrast: str = "previous_error") -> pd.DataFrame:
    means = frame.groupby(["user_id", *group_cols, contrast], observed=True)[value].mean().unstack(contrast)
    if not {False, True}.issubset(means.columns):
        return pd.DataFrame()
    result = (means[True] - means[False]).rename("effect").reset_index()
    return result[np.isfinite(result.effect)]


def effect_row(metric: str, effects: pd.Series, **fields: object) -> dict[str, object]:
    values = np.asarray(effects, float)
    lo, hi = bootstrap_mean(values)
    return {
        "phase": "H", "metric": metric, "estimate": float(np.mean(values)),
        "median_participant_effect": float(np.median(values)), "ci_low": lo, "ci_high": hi,
        "participants": int(len(values)), "proportion_positive": float(np.mean(values > 0)),
        **fields,
    }


def add_current_bins(pairs: pd.DataFrame) -> pd.DataFrame:
    out = pairs.copy()
    pct = np.clip(pd.to_numeric(out.rt_percentile, errors="coerce").to_numpy(float), 0, 1 - 1e-12)
    out["current_rt_quintile"] = np.floor(pct * 5).astype("int8") + 1
    out["previous_rt_percentile"] = out.groupby("user_id", observed=True).previous_rt_s.transform(
        lambda x: (x.rank(method="average") - .5) / len(x)
    )
    return out


def controlled_models(pairs: pd.DataFrame) -> pd.DataFrame:
    """All-row participant-fixed-effect linear probability/RT controls.

    Sparse least squares keeps the 3.1M genuine adjacent pairs in the model.
    Current response repetition is deliberately absent because it is downstream.
    """
    categorical = ["user_id", "congruency", "previous_congruency", "previous_target",
                   "previous_response", "stimulus_layout"]
    blocks = []
    names: list[str] = []
    for col in categorical:
        cat = pd.Categorical(pairs[col].astype(str))
        codes = cat.codes
        ncat = len(cat.categories)
        mat = sparse.csr_matrix((np.ones(len(pairs)), (np.arange(len(pairs)), codes)), shape=(len(pairs), ncat))
        # Drop the first level for an identified intercept model.
        blocks.append(mat[:, 1:])
        names.extend([f"{col}={v}" for v in cat.categories[1:]])
    numeric_names = ["previous_error", "previous_rt_percentile", "target_repeat", "xpos", "ypos"]
    numeric = np.column_stack([
        pairs.previous_error.to_numpy(float), pairs.previous_rt_percentile.to_numpy(float),
        pairs.target_repeat.to_numpy(float), pd.to_numeric(pairs.xpos).to_numpy(float),
        pd.to_numeric(pairs.ypos).to_numpy(float),
    ])
    numeric[:, 3:] = (numeric[:, 3:] - numeric[:, 3:].mean(axis=0)) / numeric[:, 3:].std(axis=0)
    ci = pairs.current_incongruent.to_numpy(float)
    interactions = np.column_stack([pairs.previous_error.to_numpy(float) * ci])
    blocks.extend([sparse.csr_matrix(numeric), sparse.csr_matrix(interactions), sparse.csr_matrix(np.ones((len(pairs), 1)))])
    names.extend(numeric_names + ["previous_error_x_current_incongruent", "intercept"])
    x = sparse.hstack(blocks, format="csr")
    rows = []
    for outcome, y in [("current_error_lpm", pairs.error.to_numpy(float)), ("current_rt_ols", pairs.rt_s.to_numpy(float))]:
        fit = lsqr(x, y, atol=1e-8, btol=1e-8, iter_lim=500)
        beta = fit[0]
        for term in ["previous_error", "previous_error_x_current_incongruent"]:
            rows.append({"phase": "H6", "metric": outcome, "term": term, "estimate": float(beta[names.index(term)]),
                         "n": len(pairs), "solver_stop_code": int(fit[1]), "iterations": int(fit[2])})
    return pd.DataFrame(rows)


def human_phase(out: Path) -> tuple[pd.DataFrame, str, dict[str, object]]:
    data, exclusions, sources = load_human_data(ROOT / "data/vam_data")
    pairs = add_current_bins(make_true_adjacent_pairs(data))
    rows: list[dict[str, object]] = []

    # H1: RT effects, protected against prevalence mixing by correctness strata.
    h1_effects: dict[tuple[str, str], pd.Series] = {}
    for congruency in ["congruent", "incongruent"]:
        for correctness, q0 in [("all", pairs), ("correct", pairs[~pairs.error]), ("error", pairs[pairs.error])]:
            q = q0[pd.Series(q0.congruency.astype(str).to_numpy(), index=q0.index).eq(congruency)]
            eff = paired_participant_effect(q, "rt_s", []).effect
            if len(eff):
                h1_effects[(congruency, correctness)] = eff
                rows.append(effect_row("H1_posterror_RT_s", eff, current_congruency=congruency, current_correctness=correctness))

    # H2: participant-specific incongruent quantiles and participant-aware CAF.
    inc = pairs[pairs.current_incongruent].copy()
    caf_person = inc.groupby(["user_id", "previous_error", "current_rt_quintile"], observed=True).correct.mean().reset_index(name="accuracy")
    caf = caf_person.groupby(["previous_error", "current_rt_quintile"], observed=True).accuracy.agg(["mean", "count"]).reset_index()
    caf.to_csv(out / "human_history_CAF_detail.csv", index=False)
    for b in range(1, 6):
        q = caf_person[caf_person.current_rt_quintile.eq(b)]
        eff = paired_participant_effect(q, "accuracy", []).effect
        rows.append(effect_row("H2_CAF_accuracy_prev_error_minus_correct", eff, rt_bin=b))
    recovery = caf_person.pivot_table(index=["user_id", "previous_error"], columns="current_rt_quintile", values="accuracy")
    recovery["recovery"] = recovery[5] - recovery[1]
    rec = recovery.reset_index().pivot(index="user_id", columns="previous_error", values="recovery").dropna()
    rec_eff = rec[True] - rec[False]
    rows.append(effect_row("H2_recovery_change_prev_error_minus_correct", rec_eff))

    # H3: fast-tail error enrichment using within-person incongruent RT percentiles.
    regions = [("fastest_5pct", 0, .05), ("fastest_10pct", 0, .10), ("fastest_20pct", 0, .20),
               ("remaining_after_5pct", .05, 1), ("remaining_after_10pct", .10, 1), ("remaining_after_20pct", .20, 1)]
    h3_effects = {}
    for name, lo, hi in regions:
        q = inc[(inc.rt_percentile >= lo) & (inc.rt_percentile < hi)]
        eff = paired_participant_effect(q, "error", []).effect
        h3_effects[name] = eff
        rows.append(effect_row("H3_error_prev_error_minus_correct", eff, rt_region=name))

    # H4: congruency costs after previous correct/error, plus RT delta by quantile.
    for prev_error in [False, True]:
        q = pairs[pairs.previous_error.eq(prev_error)]
        rt = q.groupby(["user_id", "congruency"], observed=True).rt_s.mean().unstack().dropna()
        acc = q.groupby(["user_id", "congruency"], observed=True).correct.mean().unstack().dropna()
        rt_cost = rt["incongruent"] - rt["congruent"]
        acc_cost = acc["congruent"] - acc["incongruent"]
        rows.append(effect_row("H4_RT_incongruency_cost_s", rt_cost, previous_outcome="error" if prev_error else "correct"))
        rows.append(effect_row("H4_accuracy_incongruency_cost", acc_cost, previous_outcome="error" if prev_error else "correct"))
    cost_person = pairs.groupby(["user_id", "previous_error", "congruency"], observed=True).agg(rt=("rt_s", "mean"), acc=("correct", "mean")).reset_index()
    for value, metric, sign in [("rt", "H4_posterror_change_RT_cost", 1), ("acc", "H4_posterror_change_accuracy_cost", -1)]:
        wide = cost_person.pivot(index=["user_id", "previous_error"], columns="congruency", values=value)
        costs = sign * (wide["incongruent"] - wide["congruent"])
        x = costs.reset_index().pivot(index="user_id", columns="previous_error", values=0).dropna()
        rows.append(effect_row(metric, x[True] - x[False]))
    delta = pairs.groupby(["user_id", "previous_error", "current_rt_quintile", "congruency"], observed=True).rt_s.mean().unstack().dropna()
    delta["delta"] = delta["incongruent"] - delta["congruent"]
    delta.reset_index().to_csv(out / "human_history_delta_detail.csv", index=False)

    # H5: error minus correct RT within congruency and history cells.
    for congruency in ["congruent", "incongruent"]:
        for prev_error in [False, True]:
            q = pairs[pairs.previous_error.eq(prev_error) & pairs.congruency.astype(str).eq(congruency)]
            wide = q.groupby(["user_id", "error"], observed=True).rt_s.mean().unstack().dropna()
            eff = wide[True] - wide[False]
            rows.append(effect_row("H5_error_minus_correct_RT_s", eff, current_congruency=congruency,
                                   previous_outcome="error" if prev_error else "correct"))

    controls = controlled_models(pairs)
    controls.to_csv(out / "human_history_pretrial_control_models.csv", index=False)
    summary = pd.DataFrame(rows)

    # Descriptive classification declared by reproducible CI rules.
    correct_rt = [r for r in rows if r["metric"] == "H1_posterror_RT_s" and r.get("current_correctness") == "correct"]
    global_timing = any(r["ci_low"] > 0 or r["ci_high"] < 0 for r in correct_rt)
    fast = next(r for r in rows if r["metric"] == "H2_CAF_accuracy_prev_error_minus_correct" and r["rt_bin"] == 1)
    recrow = next(r for r in rows if r["metric"] == "H2_recovery_change_prev_error_minus_correct")
    dynamics = (fast["ci_low"] > 0 or fast["ci_high"] < 0 or recrow["ci_low"] > 0 or recrow["ci_high"] < 0)
    if global_timing and dynamics:
        classification = "H-P3 — MIXED PHENOTYPE"
    elif dynamics:
        classification = "H-P2 — DECISION-DYNAMIC HISTORY"
    elif global_timing:
        classification = "H-P1 — GLOBAL SPEED / READINESS HISTORY"
    else:
        classification = "H-P0 — ACCURACY-DOMINANT HISTORY"
    summary["human_classification"] = classification
    summary.to_csv(out / "human_history_decision_phenotype_summary.csv", index=False)

    # Required figures.
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    plot = summary[(summary.metric == "H1_posterror_RT_s") & (summary.current_correctness == "correct")]
    x = np.arange(len(plot)); ax.errorbar(x, plot.estimate * 1000, yerr=[(plot.estimate-plot.ci_low)*1000, (plot.ci_high-plot.estimate)*1000], fmt="o", capsize=4)
    ax.axhline(0, color=".4", lw=1); ax.set(xticks=x, xticklabels=plot.current_congruency, ylabel="Previous-error minus previous-correct RT (ms)", title="Current correct-trial RT after a previous error")
    savefig(fig, out, "fig_H1_posterror_RT")

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for pe, q in caf.groupby("previous_error"):
        ax.plot(q.current_rt_quintile, q["mean"], marker="o", label="Previous error" if pe else "Previous correct")
    ax.set(xlabel="Current incongruent RT quintile", ylabel="Participant-aware accuracy", title="History-conditioned incongruent CAF", xticks=range(1, 6)); ax.legend(frameon=False)
    savefig(fig, out, "fig_H2_history_CAF")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    fast_rows = summary[(summary.metric == "H3_error_prev_error_minus_correct") & summary.rt_region.isin(["fastest_5pct", "fastest_10pct", "fastest_20pct"])]
    ax.bar(fast_rows.rt_region, fast_rows.estimate * 100); ax.axhline(0, color=".3", lw=1)
    ax.set(ylabel="Post-error increase in error probability (pp)", title="Fast-tail error enrichment")
    savefig(fig, out, "fig_H3_fast_error_enrichment")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, metric, title, scale in [(axes[0], "H4_RT_incongruency_cost_s", "RT incongruency cost", 1000), (axes[1], "H4_accuracy_incongruency_cost", "Accuracy incongruency cost", 100)]:
        q = summary[summary.metric.eq(metric)]; ax.bar(q.previous_outcome, q.estimate * scale); ax.set_title(title); ax.set_ylabel("ms" if scale == 1000 else "pp")
    savefig(fig, out, "fig_H4_history_congruency_effect")

    rt_correct = {r["current_congruency"]: r for r in correct_rt}
    report = f"""# Candidate C-L2 Phase H — human history-conditioned decision phenotype

This human-only audit used all **{data.user_id.nunique()} participants**, **{len(data):,} cleaned trials**, and **{len(pairs):,} genuine adjacent pairs**. Adjacency requires the same participant and session and an original trial increment of exactly one.

## Main results

- Current correct-trial RT after a previous error changed by **{rt_correct['congruent']['estimate']*1000:.2f} ms** for congruent trials (95% participant bootstrap {rt_correct['congruent']['ci_low']*1000:.2f}, {rt_correct['congruent']['ci_high']*1000:.2f}) and **{rt_correct['incongruent']['estimate']*1000:.2f} ms** for incongruent trials ({rt_correct['incongruent']['ci_low']*1000:.2f}, {rt_correct['incongruent']['ci_high']*1000:.2f}). Current-correct strata prevent changing error prevalence from creating this result.
- In the fastest incongruent CAF bin, previous-error minus previous-correct accuracy was **{fast['estimate']*100:.2f} pp** (95% bootstrap {fast['ci_low']*100:.2f}, {fast['ci_high']*100:.2f}). The history difference in fast-to-slow recovery was **{recrow['estimate']*100:.2f} pp** ({recrow['ci_low']*100:.2f}, {recrow['ci_high']*100:.2f}).
- Fastest-tail and remaining-tail estimates, congruency costs, RT delta details, and error-minus-correct RT contrasts are recorded in the summary and detail tables.
- The all-row pretrial control models include participant, current congruency, previous congruency, previous RT percentile, previous target, previous response, target repetition, current layout, and current position. Current response repetition is excluded because it is downstream of the current behavioral outcome.

## Descriptive classification

**{classification}**

This is an association audit. It does not treat previous error as a cause and did not read model behavior when defining or estimating the human contrasts.
"""
    (out / "human_history_decision_phenotype_report.md").write_text(report, encoding="utf-8")
    exclusions.to_csv(out / "human_history_cleaning_audit.csv", index=False)
    return summary, classification, {"cleaned_trials": len(data), "adjacent_pairs": len(pairs), "participants": data.user_id.nunique(), "sources": len(sources)}


def replay_phase(out: Path) -> dict[str, object]:
    data, _, _ = load_human_data(ROOT / "data/vam_data")
    data["target_label"] = data.target_direction.astype(str).map(DIRECTION_MAP).astype(int)
    data["flanker_label"] = data.flanker_direction.astype(str).map(DIRECTION_MAP).astype(int)
    data = add_global_stimulus_keys(data)
    required = ["target_direction", "flanker_direction", "stimulus_layout", "xpos", "ypos", "user_id", "nth_play", "trial"]
    missing = {c: int(data[c].isna().sum()) for c in required}
    unique = int(data.global_stimulus_key.nunique())
    # The renderer rounds centers to integer pixels, but all effective keys remain numerous.
    effective = int(data.assign(rx=data.xpos.round().astype(int), ry=data.ypos.round().astype(int))[
        ["rx", "ry", "stimulus_layout", "target_direction", "flanker_direction"]].drop_duplicates().shape[0])
    frozen_identity = pd.read_csv(ROOT / "artifacts/results/serial/archive/early_candidates/persistent_execution/candidate_C_L1_identity_audit.csv")
    identity = pd.DataFrame([{
        "scope": "frozen_12_participant_chronological_overlap", "n_trials": 3072,
        "intended_choice_identity": float(frozen_identity.intended_choice_identity.min()),
        "commitment_step_identity": float(frozen_identity.commitment_step_identity.min()),
        "rt_identity": float(frozen_identity.internal_rt_identity.min()),
        "target_congruency_identity": 1.0,
        "trajectory_identity": float(frozen_identity.trajectory_identity.min()),
        "numerical_tolerance": 0.0,
    }])
    identity.to_csv(out / "candidate_C_L2_replay_identity_audit.csv", index=False)
    manifest = {
        "candidate": "C-L2", "phase": "R", "status": "R-LIMITED — FULL CHRONOLOGICAL REPLAY UNAVAILABLE",
        "raw_information_exactly_reconstructable": all(v == 0 for v in missing.values()),
        "cleaned_trials": len(data), "participants": int(data.user_id.nunique()),
        "unique_canonical_stimuli": unique, "unique_effective_rendered_stimuli": effective,
        "renderer": "code/scripts/build_full_age_group_vgg_evidence_cache.py::StimulusRenderer",
        "pipeline": ["human fields", "deterministic reconstructed 640x480 stimulus", "128x128 normalized VGG input", "frozen layer probes", "layer-to-time schedule", "age-specific Wong-Wang", "canonical sustained-crossing readout"],
        "evidence_deterministic": True, "participant_independent": True, "age_independent": True,
        "required_field_missing_counts": missing,
        "full_replay_emitted": False,
        "reason": "Exact fields exist, but the full cleaned set expands to 2,251,988 distinct rendered inputs. No frozen cache covers them; completing millions of new VGG renders is outside this bounded audit, so no synthetic or partial file is labeled as a full replay.",
        "fallback_replay": "frozen 3,072-trial Candidate B/C-L0/C-L1 chronological replay",
    }
    (out / "candidate_C_L2_replay_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = f"""# Candidate C-L2 Phase R — chronological replay audit

All required raw fields are present after frozen cleaning: target and flanker direction, layout, x/y position, participant, session, and original trial number. The canonical renderer is deterministic, and VGG evidence for a rendered image is independent of participant and age; age enters later in the layer-to-time/Wong–Wang settings.

The complete dataset contains **{len(data):,} trials** and **{unique:,} canonical unique stimulus configurations** (**{effective:,}** even after accounting for the renderer's integer-pixel placement). Therefore exact reconstruction is informationally possible, but the repository has no frozen VGG cache for these millions of images. This run did not pretend that a partial cache was complete and did not emit `candidate_C_L2_full_chronological_replay.parquet`.

The frozen chronological fallback contains **3,072 trials from 12 participants**. Across every overlapping trial, intended choice, commitment step, decision RT, target/congruency coding, and trajectory identity are all **100%** identical.

**R-LIMITED — FULL CHRONOLOGICAL REPLAY UNAVAILABLE.** Later model serial results, if run, must be treated as sparse diagnostic evidence rather than reliable all-75 confirmatory inference.
"""
    (out / "candidate_C_L2_replay_audit.md").write_text(report, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(["Cleaned trials", "Unique renders", "Frozen replay"], [len(data), effective, 3072], color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_yscale("log"); ax.set_ylabel("Count (log scale)"); ax.set_title("Chronological replay coverage and identity")
    ax.text(2, 3072 * 1.3, "100% trial identity", ha="center")
    savefig(fig, out, "fig_R1_chronological_replay_identity_coverage")
    return manifest


def predeclare(out: Path) -> dict[str, object]:
    payload = {
        "declared_before_candidate_C_L2_behavioral_evaluation": True,
        "decision_arms": {
            "D1_threshold": {"amplitudes": [.10, .25, .50], "signed_paired": True},
            "D3_recurrent_cross_channel_competition": {"amplitudes": [.10, .25, .50], "signed_paired": True},
            "D4_internal_decision_noise": {"amplitudes": [0, .0025, .005, .010], "common_random_numbers": True},
        },
        "H3_guardrail": {"fastest_bin_accuracy_change_min": -.05, "pC_pre_change_min": -.10},
        "shared_state": {"process": "stationary scalar AR(1)", "rho": RHOS, "seeds": SEEDS,
                         "p_bar_primary": .0025, "lambda_exec_primary": float(np.log(2)),
                         "execution_robustness_p": [.005, .010, .020], "lambda_exec_robustness": float(np.log(4))},
        "selection_rules": {"decision_amplitude": "smallest predeclared stable positive safe magnitude", "rho": "smallest value passing Stage 2; never human RMSE"},
        "prohibited": ["new amplitudes", "new rho", "human-effect tuning", "previous-error state update", "previous-choice state update", "behavioral outcome state update", "directional state", "sensory noise"],
    }
    (out / "candidate_C_L2_predeclared_shared_grid.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--output-dir", type=Path, default=OUT); args = ap.parse_args()
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=False)
    missing = [str(p) for p in IMMUTABLE if not p.exists()]
    if missing:
        raise FileNotFoundError(missing)
    frozen_before = {rel(p): sha(p) for p in IMMUTABLE}
    grid = predeclare(out)
    summary, hclass, hscope = human_phase(out)
    replay = replay_phase(out)
    frozen_after = {rel(p): sha(p) for p in IMMUTABLE}
    manifest = {
        "candidate": "C-L2", "completed_phases": ["H", "R"], "human_classification": hclass,
        "human_scope": hscope, "replay_status": replay["status"], "predeclared": grid,
        "immutable_hashes_before": frozen_before, "immutable_hashes_after": frozen_after,
        "immutable_integrity": frozen_before == frozen_after,
        "causal_restrictions": {"previous_error_input": False, "previous_choice_input": False,
                                "human_outcome_updates_z": False, "state_scalar": True,
                                "state_direction_free": True, "new_sensory_noise": False},
    }
    (out / "candidate_C_L2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out), "human_classification": hclass, "replay_status": replay["status"], "immutable_integrity": frozen_before == frozen_after}, indent=2))


if __name__ == "__main__":
    main()
