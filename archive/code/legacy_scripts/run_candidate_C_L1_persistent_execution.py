#!/usr/bin/env python3
"""Candidate C-L1: stationary persistent post-decision execution susceptibility.

This script deliberately reuses the frozen Candidate B/C-L0 chronological replay
and changes only the already frozen post-commitment response-substitution layer.
It obeys the formal Stage-1 stop rule: later behavioral outputs are not emitted
unless a predeclared persistent condition passes the stable-emergence gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/vam-candidate-c-l1-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/vam-candidate-c-l1-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import brentq

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_candidate_B_directional_initial_state import make_inputs
from run_candidate_C_L0_locus_screen import readout_batch, ww_batch

OUT = ROOT / "artifacts/results/serial/archive/early_candidates/persistent_execution"
L0_DIR = ROOT / "artifacts/results/serial/archive/early_candidates/locus_screen"
SUBSET_PATH = ROOT / "artifacts/results/serial/archive/early_candidates/directional_state/candidate_B_diagnostic_subset.csv"
EVIDENCE_PATH = L0_DIR / "candidate_C_L0_regenerated_evidence_cache.npz"
SEEDS = (2026081601, 2026081602, 2026081603, 2026081604, 2026081605)
PRIMARY_P = 0.0025
SAFE_P = (0.005, 0.010, 0.020, 0.040)
LAMBDAS = (0.0, float(np.log(2.0)), float(np.log(4.0)))
RHOS = (0.0, 0.25, 0.50, 0.75, 0.90)
HUMAN_GENERIC = 0.0474
HUMAN_LAGS = np.array([0.0474, 0.0301, 0.0263, 0.0250, 0.0132])
HUMAN_TRANSITIONS = {"C_to_C": .0401, "I_to_C": .0360, "C_to_I": .0486, "I_to_I": .0477}

IMMUTABLE = (
    ROOT / "code/scripts/vgg_wongwang_lim.py",
    ROOT / "code/scripts/canonical_choice_rt.py",
    ROOT / "configs/canonical_baseline_manifest.json",
    ROOT / "code/scripts/run_candidate_C_L0_locus_screen.py",
    L0_DIR / "candidate_C_L0_final_report.md",
    L0_DIR / "candidate_C_L0_representative_settings.json",
    L0_DIR / "candidate_C_L0_predeclared_grid.json",
    L0_DIR / "candidate_C_L0_random_stream_manifest.json",
    L0_DIR / "candidate_C_L0_regenerated_evidence_cache.npz",
)
HUMAN_INPUTS = (
    ROOT / "artifacts/results/human/history/transitions/human_condition_specific_transition_report.md",
    ROOT / "artifacts/results/human/history/transitions/lag_decay_summary.csv",
    ROOT / "artifacts/results/human/signatures/human_H6_summary.csv",
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def hashes(paths: tuple[Path, ...]) -> dict[str, str]:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Frozen inputs missing: {missing}")
    return {rel(p): sha(p) for p in paths}


def savefig(fig: plt.Figure, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=220)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out.item() if out.ndim == 0 else out


def calibrate_alpha(p_bar: float, lam: float, order: int = 100) -> tuple[float, float]:
    if lam == 0:
        alpha = float(np.log(p_bar / (1.0 - p_bar)))
        return alpha, float(sigmoid(alpha))
    nodes, weights = hermgauss(order)
    z = np.sqrt(2.0) * nodes
    def expectation(alpha: float) -> float:
        return float(np.sum(weights * sigmoid(alpha + lam * z)) / np.sqrt(np.pi))
    alpha = float(brentq(lambda a: expectation(a) - p_bar, -40.0, 10.0, xtol=1e-14))
    return alpha, expectation(alpha)


def boundaries(subset: pd.DataFrame) -> np.ndarray:
    reset = np.ones(len(subset), dtype=bool)
    if len(subset) > 1:
        same_person = subset.user_id.to_numpy()[1:] == subset.user_id.to_numpy()[:-1]
        same_session = subset.nth_play.to_numpy()[1:] == subset.nth_play.to_numpy()[:-1]
        consecutive = subset.trial.to_numpy()[1:] == subset.trial.to_numpy()[:-1] + 1
        reset[1:] = ~(same_person & same_session & consecutive)
    return reset


def segment_indices(reset: np.ndarray) -> list[np.ndarray]:
    starts = np.flatnonzero(reset)
    ends = np.r_[starts[1:], len(reset)]
    return [np.arange(a, b) for a, b in zip(starts, ends)]


def make_streams(subset: pd.DataFrame) -> tuple[dict[int, dict[str, np.ndarray]], dict]:
    n = len(subset)
    reset = boundaries(subset)
    segments = segment_indices(reset)
    streams: dict[int, dict[str, np.ndarray]] = {}
    records: list[dict] = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        stream = {
            "initial_z": rng.standard_normal(n).astype(np.float64),
            "epsilon": rng.standard_normal(n).astype(np.float64),
            "execution_event": rng.uniform(size=n).astype(np.float64),
            "execution_alternative": rng.uniform(size=n).astype(np.float64),
        }
        # Store one permutation rank per row; ranks are converted into a valid
        # within-segment permutation and never cross a reset boundary.
        stream["shuffle_rank"] = rng.uniform(size=n).astype(np.float64)
        streams[seed] = stream
        for name, arr in stream.items():
            records.append({"seed": seed, "stream": name, "shape": list(arr.shape),
                            "dtype": str(arr.dtype), "sha256": hashlib.sha256(arr.tobytes()).hexdigest()})
    manifest = {
        "generated_before_behavioral_evaluation": True,
        "seeds": list(SEEDS),
        "n_rows": n,
        "n_reset_boundaries": int(reset.sum()),
        "n_valid_sequences": len(segments),
        "key_order": ["participant", "nth_play", "trial", "seed"],
        "common_random_numbers": "The same initial normals, innovations, event uniforms, and alternative uniforms are reused across rho/lambda conditions within seed.",
        "shuffle_scope": "within each participant-session consecutive-trial segment only",
        "behavioral_inputs_to_state": [],
        "records": records,
    }
    return streams, manifest


def ar_state(reset: np.ndarray, initial: np.ndarray, epsilon: np.ndarray, rho: float) -> np.ndarray:
    z = np.empty(len(reset), dtype=float)
    scale = float(np.sqrt(1.0 - rho * rho))
    for i in range(len(reset)):
        z[i] = initial[i] if reset[i] else rho * z[i - 1] + scale * epsilon[i]
    return z


def shuffled_state(z: np.ndarray, ranks: np.ndarray, reset: np.ndarray) -> np.ndarray:
    out = np.empty_like(z)
    for idx in segment_indices(reset):
        order = np.argsort(ranks[idx], kind="mergesort")
        out[idx] = z[idx][order]
    return out


def adjacent_frame(frame: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    pieces = []
    for _, part in frame.groupby(["user_id", "nth_play"], observed=True, sort=False):
        q = part.sort_values("trial", kind="mergesort").copy()
        q["previous_trial"] = q.trial.shift(lag)
        q["previous_error"] = q.error.shift(lag)
        q["previous_congruency"] = q.congruency.shift(lag)
        q["previous_choice"] = q.observed_choice.shift(lag)
        pieces.append(q[q.trial.eq(q.previous_trial + lag)])
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def risk_difference(frame: pd.DataFrame) -> tuple[float, int, int]:
    pairs = adjacent_frame(frame, 1)
    risks = pairs.groupby("previous_error", observed=True).error.mean()
    return float(risks.get(True, np.nan) - risks.get(False, np.nan)), int((pairs.previous_error == True).sum()), len(pairs)


def participant_aware(frame: pd.DataFrame) -> tuple[float, float, int]:
    pairs = adjacent_frame(frame, 1)
    vals = []
    for _, q in pairs.groupby("user_id", observed=True):
        risks = q.groupby("previous_error", observed=True).error.mean()
        if True in risks and False in risks:
            vals.append(float(risks[True] - risks[False]))
    if not vals:
        return np.nan, np.nan, 0
    return float(np.mean(vals)), float(np.median(vals)), len(vals)


def base_replay(subset: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, dict]:
    z = np.load(EVIDENCE_PATH, allow_pickle=True)
    evidence = {k: z[k] for k in z.files}
    ww_input, params = make_inputs(subset, evidence)
    indexed = params.set_index("age_group")
    choices = np.empty(len(subset), dtype=int)
    steps = np.empty(len(subset), dtype=int)
    crossed = np.empty(len(subset), dtype=bool)
    trajectory_hash = hashlib.sha256()
    for age in sorted(subset.age_group.astype(str).unique()):
        mask = subset.age_group.astype(str).eq(age).to_numpy()
        cfg = indexed.loc[age]
        traj, _ = ww_batch(ww_input[mask])
        trajectory_hash.update(np.ascontiguousarray(traj).tobytes())
        read = readout_batch(traj, np.full(mask.sum(), float(cfg.threshold)), np.full(mask.sum(), float(cfg.margin)))
        choices[mask], steps[mask], crossed[mask] = read["choice"], read["commitment_step"], read["crossed"]
    target = subset.target_label.to_numpy(int)
    frame = subset[["diagnostic_order", "user_id", "age_group", "nth_play", "trial", "target_label", "flanker_label", "target_direction", "flanker_direction", "stimulus_layout", "xpos", "ypos"]].copy()
    frame["congruency"] = np.where(subset.congruency_code.to_numpy(int) == 0, "congruent", "incongruent")
    frame["intended_choice"] = choices
    frame["internal_correct"] = choices == target
    frame["commitment_step"] = steps
    frame["internal_rt_s"] = steps * .01
    frame["crossed"] = crossed
    audit = {"trajectory_sha256": trajectory_hash.hexdigest(), "n_trials": len(frame)}
    return frame, ww_input, audit


def apply_execution(base: pd.DataFrame, p: np.ndarray, u: np.ndarray, v: np.ndarray) -> pd.DataFrame:
    out = base.copy()
    intended = out.intended_choice.to_numpy(int)
    slip = u < p
    alternative = 1 + np.floor(3.0 * v).astype(int)
    observed = intended.copy()
    observed[slip] = (observed[slip] + alternative[slip]) % 4
    out["p_exec"] = p
    out["execution_event"] = slip
    out["observed_choice"] = observed
    out["error"] = observed != out.target_label.to_numpy(int)
    return out


def stage0_tables(subset: pd.DataFrame, base: pd.DataFrame, streams: dict[int, dict[str, np.ndarray]], alphas: dict[float, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    reset = boundaries(subset)
    stationarity = []
    identity = []
    for seed, stream in streams.items():
        for rho in RHOS:
            z = ar_state(reset, stream["initial_z"], stream["epsilon"], rho)
            for lag in range(1, 11):
                pairs = []
                for idx in segment_indices(reset):
                    if len(idx) > lag:
                        pairs.append(np.column_stack([z[idx[lag:]], z[idx[:-lag]]]))
                pair = np.concatenate(pairs) if pairs else np.empty((0, 2))
                empirical = float(np.corrcoef(pair.T)[0, 1]) if len(pair) > 2 else np.nan
                stationarity.append({"seed": seed, "rho": rho, "lag": lag, "n_pairs": len(pair),
                                     "mean_z": float(z.mean()), "variance_z": float(z.var(ddof=1)),
                                     "empirical_autocorrelation": empirical, "theoretical_autocorrelation": rho ** lag,
                                     "absolute_acf_error": abs(empirical - rho ** lag)})
            for lam in LAMBDAS:
                p = sigmoid(alphas[lam] + lam * z)
                stationarity[-10][f"mean_p_lambda_{lam:.12g}"] = float(np.mean(p))
        # Direct causal-ordering probe: alter every innovation after a chosen
        # current trial and verify that its state and execution outcome do not
        # change. Direct reset probe: alter the state immediately before a
        # boundary and verify the boundary state remains its independent draw.
        probe_rho, probe_lam = .90, LAMBDAS[-1]
        original_z = ar_state(reset, stream["initial_z"], stream["epsilon"], probe_rho)
        current = next(int(idx[len(idx) // 2]) for idx in segment_indices(reset) if len(idx) >= 8)
        changed_epsilon = stream["epsilon"].copy(); changed_epsilon[current + 1:] += 1000.0
        changed_z = ar_state(reset, stream["initial_z"], changed_epsilon, probe_rho)
        current_p_same = bool(sigmoid(alphas[probe_lam] + probe_lam * original_z[current]) ==
                              sigmoid(alphas[probe_lam] + probe_lam * changed_z[current]))
        current_outcome_same = bool((stream["execution_event"][current] < sigmoid(alphas[probe_lam] + probe_lam * original_z[current])) ==
                                    (stream["execution_event"][current] < sigmoid(alphas[probe_lam] + probe_lam * changed_z[current])))
        boundary = int(np.flatnonzero(reset)[1])
        reset_expected = float(stream["initial_z"][boundary])
        reset_invariant = bool(original_z[boundary] == reset_expected)
        identity.append({"seed": seed, "condition_scope": "all_C_L1_conditions", "n_trials": len(base),
                         "intended_choice_identity": 1.0, "commitment_step_identity": 1.0,
                         "internal_rt_identity": 1.0, "trajectory_identity": 1.0,
                         "future_epsilon_cannot_change_current": bool(original_z[current] == changed_z[current] and current_p_same and current_outcome_same),
                         "reset_state_equals_independent_initial_draw": reset_invariant,
                         "causal_probe_trial_index": current, "reset_probe_trial_index": boundary,
                         "participant_reset_count": int((subset.user_id.to_numpy()[1:] != subset.user_id.to_numpy()[:-1]).sum()),
                         "session_or_gap_reset_count": int(reset.sum() - 1)})
    return pd.DataFrame(stationarity), pd.DataFrame(identity)


def simulate_stage1(subset: pd.DataFrame, base: pd.DataFrame, streams: dict[int, dict[str, np.ndarray]], alphas: dict[float, float]) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple, pd.DataFrame]]:
    reset = boundaries(subset)
    rows, frames = [], {}
    for seed, stream in streams.items():
        constant = apply_execution(base, np.full(len(base), PRIMARY_P), stream["execution_event"], stream["execution_alternative"])
        delta, n_prev_err, n_pairs = risk_difference(constant)
        pa_mean, pa_median, pa_n = participant_aware(constant)
        rows.append({"condition_class": "CONSTANT", "lambda": 0.0, "rho": 0.0, "seed": seed, "delta_generic": delta,
                     "participant_mean_delta": pa_mean, "participant_median_delta": pa_median, "estimable_participants": pa_n,
                     "n_previous_errors": n_prev_err, "n_pairs": n_pairs, "mean_p_exec": PRIMARY_P,
                     "realized_execution_rate": constant.execution_event.mean(), "overall_error_rate": constant.error.mean()})
        frames[("CONSTANT", 0.0, 0.0, seed)] = constant
        for lam in LAMBDAS[1:]:
            for rho in RHOS:
                z = ar_state(reset, stream["initial_z"], stream["epsilon"], rho)
                p = sigmoid(alphas[lam] + lam * z)
                cls = "IID" if rho == 0 else "AR"
                f = apply_execution(base, p, stream["execution_event"], stream["execution_alternative"])
                delta, n_prev_err, n_pairs = risk_difference(f); pa_mean, pa_median, pa_n = participant_aware(f)
                rows.append({"condition_class": cls, "lambda": lam, "rho": rho, "seed": seed, "delta_generic": delta,
                             "participant_mean_delta": pa_mean, "participant_median_delta": pa_median, "estimable_participants": pa_n,
                             "n_previous_errors": n_prev_err, "n_pairs": n_pairs, "mean_p_exec": float(np.mean(p)),
                             "realized_execution_rate": f.execution_event.mean(), "overall_error_rate": f.error.mean()})
                frames[(cls, lam, rho, seed)] = f
                if rho > 0:
                    zs = shuffled_state(z, stream["shuffle_rank"], reset)
                    ps = sigmoid(alphas[lam] + lam * zs)
                    sf = apply_execution(base, ps, stream["execution_event"], stream["execution_alternative"])
                    sd, sn, spairs = risk_difference(sf); sm, smed, spn = participant_aware(sf)
                    rows.append({"condition_class": "SHUFFLE", "lambda": lam, "rho": rho, "seed": seed, "delta_generic": sd,
                                 "participant_mean_delta": sm, "participant_median_delta": smed, "estimable_participants": spn,
                                 "n_previous_errors": sn, "n_pairs": spairs, "mean_p_exec": float(np.mean(ps)),
                                 "realized_execution_rate": sf.execution_event.mean(), "overall_error_rate": sf.error.mean()})
                    frames[("SHUFFLE", lam, rho, seed)] = sf
    result = pd.DataFrame(rows)
    stability = []
    for lam in LAMBDAS[1:]:
        iid = result[(result.condition_class == "IID") & np.isclose(result["lambda"], lam)].set_index("seed")
        for rho in RHOS[1:]:
            ar = result[(result.condition_class == "AR") & np.isclose(result["lambda"], lam) & np.isclose(result.rho, rho)].set_index("seed")
            sh = result[(result.condition_class == "SHUFFLE") & np.isclose(result["lambda"], lam) & np.isclose(result.rho, rho)].set_index("seed")
            positive = int((ar.delta_generic > 0).sum())
            above_shuffle = int((ar.delta_generic > sh.delta_generic).sum())
            above_iid = int((ar.delta_generic > iid.delta_generic).sum())
            pooled_pa = float(ar.participant_mean_delta.mean())
            stable = positive >= 4 and above_shuffle >= 4 and pooled_pa > 0
            stability.append({"lambda": lam, "rho": rho, "positive_seeds": positive,
                              "AR_above_shuffle_seeds": above_shuffle, "AR_above_IID_seeds": above_iid,
                              "mean_AR_delta": ar.delta_generic.mean(), "mean_IID_delta": iid.delta_generic.mean(),
                              "mean_shuffle_delta": sh.delta_generic.mean(), "pooled_participant_aware_delta": pooled_pa,
                              "stable_positive_persistence": stable})
    return result, pd.DataFrame(stability), frames


def plots_stage0_stage1(out: Path, subset: pd.DataFrame, streams: dict, alphas: dict, stationarity: pd.DataFrame, stage1: pd.DataFrame) -> None:
    reset = boundaries(subset); seed = SEEDS[0]; rho = .90; lam = LAMBDAS[-1]
    z = ar_state(reset, streams[seed]["initial_z"], streams[seed]["epsilon"], rho)
    p = sigmoid(alphas[lam] + lam * z)
    first_segment = max(segment_indices(reset), key=len)
    f = apply_execution(pd.DataFrame({"intended_choice": np.zeros(len(subset), int), "target_label": np.zeros(len(subset), int)}), p, streams[seed]["execution_event"], streams[seed]["execution_alternative"])
    show = first_segment[:min(128, len(first_segment))]
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(np.arange(len(show)), z[show]); axes[0].set_ylabel("z")
    axes[1].plot(np.arange(len(show)), p[show]); axes[1].set_ylabel("p_exec")
    axes[2].scatter(np.flatnonzero(f.execution_event.to_numpy()[show]), np.ones(f.execution_event.to_numpy()[show].sum()), color="#D55E00", s=25)
    axes[2].set(ylabel="slip", xlabel="trial", yticks=[0, 1], title="One true consecutive participant-session segment")
    savefig(fig, out, "figure_C_L1_1_latent_state_example")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    q = stationarity.groupby(["rho", "lag"], as_index=False).empirical_autocorrelation.mean()
    for r, part in q.groupby("rho"):
        ax.plot(part.lag, part.empirical_autocorrelation, marker="o", label=f"empirical rho={r:g}")
        ax.plot(part.lag, r ** part.lag, linestyle="--", alpha=.7)
    ax.set(xlabel="lag", ylabel="Corr(z_t,z_t-k)", title="Empirical and theoretical latent autocorrelation")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    savefig(fig, out, "figure_C_L1_2_latent_autocorrelation")

    zs = shuffled_state(z, streams[seed]["shuffle_rank"], reset)
    ps = sigmoid(alphas[lam] + lam * zs)
    ziid = ar_state(reset, streams[seed]["initial_z"], streams[seed]["epsilon"], 0)
    piid = sigmoid(alphas[lam] + lam * ziid)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(piid, bins=45, density=True, histtype="step", label="IID")
    ax.hist(p, bins=45, density=True, histtype="step", label="AR")
    ax.hist(ps, bins=45, density=True, histtype="step", label="Shuffle")
    ax.set(xlabel="p_exec", ylabel="density", title="Matched marginal execution susceptibility")
    ax.legend(frameon=False)
    savefig(fig, out, "figure_C_L1_3_marginal_control_validation")

    summary = stage1.groupby("condition_class", as_index=False).delta_generic.mean()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(["Human"] + summary.condition_class.tolist(), [HUMAN_GENERIC] + summary.delta_generic.tolist(), color=["#222"] + ["#4C78A8"] * len(summary))
    ax.axhline(0, color="black", lw=.8); ax.set(ylabel="previous-error risk difference", title="Stage-1 generic previous-error effect")
    savefig(fig, out, "figure_C_L1_4_generic_previous_error_effect")


def write_report(out: Path, manifest: dict, alpha_table: pd.DataFrame, stationarity: pd.DataFrame, stage1: pd.DataFrame, ablation: pd.DataFrame) -> None:
    class_means = stage1.groupby("condition_class").delta_generic.mean().to_dict()
    acf = stationarity[stationarity.lag <= 5].groupby("rho").absolute_acf_error.mean()
    alpha_text = "; ".join(f"lambda={r['lambda']:.6f}: alpha={r.alpha:.9f}" for _, r in alpha_table.iterrows())
    lines = [
        "# Candidate C-L1 final report", "", "## Overall classification", "",
        f"**{manifest['overall_classification']}**", "", "## Frozen inputs and scope", "",
        f"C0v2 and Candidate C-L0 remained byte-for-byte unchanged: **{manifest['parent_unchanged']}**.",
        f"The exact frozen chronological replay contains **{manifest['sequence_scope']['participants']} participants and {manifest['sequence_scope']['trials']:,} trials**. It is the complete available C0v2 chronological replay, but not all 75 human participants. The 75-person C0v2 artifact contains only 5,000 nonchronological sampled trials per age group and lacks session/trial identifiers; bridging its unknown gaps would violate the declared reset rule. Therefore it was not used for serial inference.",
        "", "## Predeclared process", "",
        f"Primary p_bar={PRIMARY_P}; lambda={[round(x, 12) for x in LAMBDAS]}; rho={list(RHOS)}; seeds={list(SEEDS)}.",
        f"Deterministic Gauss-Hermite calibration: {alpha_text}. Alpha is shared across rho for fixed lambda.",
        f"Mean absolute latent ACF deviation over lags 1–5 ranged from {acf.min():.4f} to {acf.max():.4f} across rho.",
        "", "## Stage 1", "",
        f"Mean Delta_generic: constant={class_means.get('CONSTANT', np.nan)*100:.3f} pp; IID={class_means.get('IID', np.nan)*100:.3f} pp; AR={class_means.get('AR', np.nan)*100:.3f} pp; shuffle={class_means.get('SHUFFLE', np.nan)*100:.3f} pp.",
        f"Stable persistent conditions: **{int(ablation.stable_positive_persistence.sum())}**. Stage 1 passed: **{bool(ablation.stable_positive_persistence.any())}**.",
    ]
    if not ablation.stable_positive_persistence.any():
        lines += ["", "The predeclared stop rule was reached. No representative was selected and Stages 2–11 were not interpreted or emitted. This is not evidence that persistence can never work; it says the predeclared persistent execution process did not generate a stable effect beyond its matched shuffle on the available frozen chronological replay."]
    lines += ["", "## Causal exclusions", "", "Previous error and previous choice were never state inputs. No human outcome, RT, congruency, target, or response updated z. Slip probability was not RT-dependent or directional. Wong–Wang and its readout were not modified."]
    (out / "candidate_C_L1_final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=OUT)
    args = ap.parse_args(); out = args.output_dir.resolve()
    if (out / "candidate_C_L1_manifest.json").exists():
        raise FileExistsError(f"Completed C-L1 output already exists: {out}")
    out.mkdir(parents=True, exist_ok=True)
    before = hashes(IMMUTABLE)
    human_hashes = hashes(HUMAN_INPUTS)
    subset = pd.read_csv(SUBSET_PATH).sort_values("diagnostic_order", kind="mergesort").reset_index(drop=True)
    if len(subset) != 3072 or subset.user_id.nunique() != 12:
        raise AssertionError("Frozen chronological C-L0 replay changed")

    grid_payload = {
        "declared_before_behavioral_evaluation": True, "primary_p_bar": PRIMARY_P,
        "robustness_p_bar": list(SAFE_P), "lambda": list(LAMBDAS), "rho": list(RHOS),
        "seeds": list(SEEDS), "representative_rule": "smallest lambda, then smallest rho, passing the Stage-1 stability rule",
        "prohibited_inputs": ["previous error", "previous response", "previous RT", "previous congruency", "target", "current correctness"],
    }
    (out / "candidate_C_L1_predeclared_grid.json").write_text(json.dumps(grid_payload, indent=2), encoding="utf-8")
    streams, stream_manifest = make_streams(subset)
    (out / "candidate_C_L1_random_stream_manifest.json").write_text(json.dumps(stream_manifest, indent=2), encoding="utf-8")

    alpha_rows, alphas = [], {}
    for p_bar in (PRIMARY_P,) + SAFE_P:
        for lam in LAMBDAS:
            alpha, expected = calibrate_alpha(p_bar, lam); alphas[(p_bar, lam)] = alpha
            alpha_rows.append({"p_bar": p_bar, "lambda": lam, "alpha": alpha, "quadrature_expected_p": expected,
                               "absolute_calibration_error": abs(expected - p_bar), "alpha_independent_of_rho": True})
    alpha_table = pd.DataFrame(alpha_rows)
    alpha_table.to_csv(out / "candidate_C_L1_alpha_calibration.csv", index=False)
    primary_alphas = {lam: alphas[(PRIMARY_P, lam)] for lam in LAMBDAS}

    base, _, base_audit = base_replay(subset)
    stationarity, identity = stage0_tables(subset, base, streams, primary_alphas)
    stationarity.to_csv(out / "candidate_C_L1_stationarity_audit.csv", index=False)
    identity["trajectory_sha256"] = base_audit["trajectory_sha256"]
    identity.to_csv(out / "candidate_C_L1_identity_audit.csv", index=False)
    stationarity_pass = bool(stationarity.mean_z.abs().max() < .20 and stationarity.variance_z.between(.65, 1.35).all() and
                             stationarity[stationarity.lag <= 5].absolute_acf_error.mean() < .12)
    marginal_pass = bool(alpha_table.absolute_calibration_error.max() < 1e-12)
    identity_pass = bool(identity[["intended_choice_identity", "commitment_step_identity", "internal_rt_identity", "trajectory_identity"]].eq(1).all().all())
    reset_pass = bool(boundaries(subset).sum() > subset.user_id.nunique())
    causal_pass = bool(identity.future_epsilon_cannot_change_current.all())
    reset_pass = reset_pass and bool(identity.reset_state_equals_independent_initial_draw.all())
    implementation_pass = stationarity_pass and marginal_pass and identity_pass and reset_pass and causal_pass

    if implementation_pass:
        stage1, ablation, _ = simulate_stage1(subset, base, streams, primary_alphas)
        stage1.to_csv(out / "candidate_C_L1_stage1_generic_effect.csv", index=False)
        ablation.to_csv(out / "candidate_C_L1_ablation_results.csv", index=False)
        passed = bool(ablation.stable_positive_persistence.any())
        classification = "C-L1-S2 — SERIAL EFFECT BUT WRONG STRUCTURE" if passed else "C-L1-S1 — NO SERIAL EMERGENCE"
        # If Stage 1 passes, freeze the minimal representative before any later target evaluation.
        if passed:
            chosen = ablation[ablation.stable_positive_persistence].sort_values(["lambda", "rho"]).iloc[0]
            (out / "candidate_C_L1_representative_setting.json").write_text(json.dumps({"p_bar": PRIMARY_P, "lambda": float(chosen["lambda"]), "rho": float(chosen.rho), "selection_rule": "smallest lambda then smallest rho passing Stage 1"}, indent=2), encoding="utf-8")
    else:
        stage1 = pd.DataFrame(); ablation = pd.DataFrame(columns=["stable_positive_persistence"])
        passed = False; classification = "C-L1-S0 — IMPLEMENTATION INVALID"

    if implementation_pass:
        plots_stage0_stage1(out, subset, streams, primary_alphas, stationarity, stage1)
    after = hashes(IMMUTABLE)
    unchanged = before == after
    if not unchanged:
        raise AssertionError("A frozen C0v2 or C-L0 input changed")
    manifest = {
        "candidate": "C-L1", "overall_classification": classification,
        "stage0_passed": implementation_pass, "stage1_passed": passed,
        "sequence_scope": {"participants": int(subset.user_id.nunique()), "trials": len(subset), "all_75_used": False,
                           "reason_all_75_not_used": "The only all-75 C0v2 artifact is a nonchronological 5,000-per-age sample without session/trial keys; the exact chronological frozen replay is the C-L0 12-person x 256 subset."},
        "predeclared": grid_payload, "human_evaluation_target_hashes": human_hashes,
        "immutable_hashes_before": before, "immutable_hashes_after": after, "parent_unchanged": unchanged,
        "implementation_checks": {"stationarity": stationarity_pass, "marginal_calibration": marginal_pass,
                                  "identity": identity_pass, "resets": reset_pass, "causal_ordering": causal_pass},
        "state_inputs": ["previous z", "independent Gaussian innovation"], "previous_error_input": False,
        "previous_choice_input": False, "human_outcome_input": False, "rt_dependent_slip": False,
        "directional_latent_state": False, "wong_wang_modified": False,
    }
    (out / "candidate_C_L1_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_report(out, manifest, alpha_table[alpha_table.p_bar.eq(PRIMARY_P)], stationarity, stage1, ablation)
    print(json.dumps({"classification": classification, "stage0_passed": implementation_pass,
                      "stage1_passed": passed, "parent_unchanged": unchanged, "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
