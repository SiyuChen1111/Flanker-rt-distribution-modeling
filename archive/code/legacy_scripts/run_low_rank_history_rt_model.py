#!/usr/bin/env python3
"""Constrained low-rank history state replay on the frozen C0v2 chronology.

This is an exploratory mechanism diagnostic.  It never changes the Wong-Wang
implementation or canonical readout.  History enters only as a bounded,
zero-sum modification of the external evidence before each trial.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "code/scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_layerwise_evidence_ww import make_ww  # noqa: E402
from canonical_choice_rt import apply_canonical_readout  # noqa: E402
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig  # noqa: E402
from run_candidate_B_directional_initial_state import make_inputs  # noqa: E402
from run_candidate_SD1_persistence import boundaries  # noqa: E402
from nondecision_tail import sample_delay  # noqa: E402

SOURCE_DIR = ROOT / "artifacts/results/serial/recovery"
PILOT = ROOT / "artifacts/results/serial/archive/early_candidates/directional_state/candidate_B_diagnostic_subset.csv"
CACHE = ROOT / "artifacts/results/serial/archive/early_candidates/locus_screen/candidate_C_L0_regenerated_evidence_cache.npz"
PARAMS = ROOT / "artifacts/results/current/all_age/data/all_age_group_parameters.csv"
TIMING = ROOT / "artifacts/results/current/all_age/model/data/updated_model_parameters_by_age.csv"
OUT_DEFAULT = ROOT / "artifacts/results/serial/archive/low_rank/v1"
RHO_GRID = (0.0, 0.60, 0.75, 0.90)
AMP_GRID = (0.0, 0.05, 0.10)
SEEDS = (2026091101, 2026091102, 2026091103)
DT_S = 0.01
DECISION_TIME_SCALE = 0.27


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def load_pilot(out: Path) -> tuple[pd.DataFrame, dict[str, dict], pd.DataFrame]:
    """Reuse the exact chronological subset and frozen evidence construction."""
    from run_candidate_SD1_persistence import make_pilot

    recovery = SOURCE_DIR / "recovery_onset.json"
    if not recovery.exists():
        raise FileNotFoundError(recovery)
    shutil.copyfile(recovery, out / "recovery_onset.json")
    subset, prepared, baseline = make_pilot(out)
    age_params = pd.read_csv(PARAMS).set_index("age_group")
    timing_params = pd.read_csv(TIMING).set_index("age_group")
    # Human RT is retained only as an evaluation target for the individual
    # intercept; it never enters the history state.
    human = subset[["diagnostic_order", "user_id", "nth_play", "trial", "rt_s"]].copy()
    baseline = baseline.merge(human, on=["diagnostic_order", "user_id", "nth_play", "trial"], how="left", validate="one_to_one")
    if baseline.rt_s.isna().any():
        raise AssertionError("human RT alignment failed")
    for age, item in prepared.items():
        b = item["baseline"]
        ix = b.index
        b = b.merge(human, on=["diagnostic_order", "user_id", "nth_play", "trial"], how="left", validate="one_to_one")
        item["baseline"] = b
        # The all-age timing extension supplies the common behavioural RT
        # calibration.  It is deliberately kept separate from the raw WW
        # commitment time used by the history state below.
        b["t0_mean"] = float(timing_params.loc[str(age), "t0_mean"])
        b["t0_sd"] = float(timing_params.loc[str(age), "t0_sd"])
        item["global_index"] = b.diagnostic_order.to_numpy(int)
        item["input"] = np.asarray(item["item"]["input"], dtype=np.float32)
        item["cfg"] = dict(item["item"]["cfg"])
        item["cfg"]["decision_time_scale"] = float(timing_params.loc[str(age), "decision_time_scale"])
    return subset, prepared, baseline.sort_values("diagnostic_order").reset_index(drop=True)


def fit_subject_shifts(base: pd.DataFrame) -> pd.Series:
    """HLA1-style shrinkage shifts from the first half of each subject sequence."""
    shifts: dict[str, float] = {}
    for uid, part in base.sort_values(["user_id", "nth_play", "trial"]).groupby("user_id", sort=False):
        n_train = max(1, len(part) // 2)
        z = part.iloc[:n_train]
        residual = z.rt_s.to_numpy(float) - z.pred_rt.to_numpy(float)
        shifts[str(uid)] = float(np.mean(residual) * len(residual) / (len(residual) + 50.0))
    return base.user_id.astype(str).map(shifts)


def calibrate_trial_times(frame: pd.DataFrame, nondecision: np.ndarray | pd.Series,
                          scale: float = DECISION_TIME_SCALE) -> pd.DataFrame:
    """Map raw WW commitment time to behavioural RT without changing events."""
    out = frame.copy()
    crossed = out.crossed.astype(bool).to_numpy()
    raw = out["raw_decision_time"].to_numpy(float) if "raw_decision_time" in out else out.decision_time.to_numpy(float)
    nd = np.asarray(nondecision, dtype=float)
    if len(nd) != len(out):
        raise ValueError("nondecision vector must align with trial rows")
    out["raw_decision_time"] = raw
    out["decision_time_scale"] = float(scale)
    out["decision_time"] = raw * float(scale)
    out["nondecision_time"] = nd
    out["pred_rt"] = np.where(crossed, out.decision_time.to_numpy(float) + nd, np.nan)
    if "model_correct" in out:
        out["model_correct"] = out["model_correct"].astype("boolean")
        out.loc[~crossed, "model_correct"] = pd.NA
    return out


def t0_profiles(base: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {"C0v2": base.fixed_nondecision_component.to_numpy(float)}
    rng_seed = int(seed)
    for age_idx, (age, part) in enumerate(base.groupby("analysis_group", sort=False)):
        # M3 uses a common age-level shape; HLA1 adds only a participant
        # intercept estimated from the early half of each sequence.
        mean = float(part.t0_mean.iloc[0]); sd = float(part.t0_sd.iloc[0])
        delay, _ = sample_delay(len(part), mean, sd, fraction=0.5, seed=rng_seed + 101 * age_idx)
        values = out.setdefault("M3", out["C0v2"].copy())
        values[part.index.to_numpy()] = delay
    out["M3+HLA1"] = out["M3"] + base.subject_shift.to_numpy(float)
    return out


def evidence_with_history(x: np.ndarray, row: pd.Series, e: float, c: np.ndarray, rank: int, amp_e: float, amp_c: float) -> np.ndarray:
    """Apply only bounded target/flanker and zero-sum directional evidence changes."""
    out = np.array(x, dtype=np.float32, copy=True)
    target = int(row.target_label); flanker = int(row.flanker_label)
    if rank >= 1 and e and int(row.congruency) == 1:
        gap = np.abs(out[:, target] - out[:, flanker])
        # Positive e is vulnerability: target input is reduced and flanker
        # input is increased.  Dose is at most amp_e of the instantaneous gap.
        dose = (amp_e * e * gap).astype(np.float32)
        out[:, target] -= dose
        out[:, flanker] += dose
    if rank >= 2 and amp_c and np.any(c):
        scale = np.maximum(np.abs(out).max(axis=1), 1e-3).astype(np.float32)
        out += (amp_c * scale[:, None] * c[None, :]).astype(np.float32)
    return out


def run_segment(item: dict, ordered: pd.DataFrame, t0: np.ndarray, rho: float, rank: int, amp_e: float, amp_c: float, seed: int, shuffled: bool = False, continuous_driver: bool = False) -> pd.DataFrame:
    cfg = item["cfg"]
    inputs = item["input"]
    rows = ordered.reset_index(drop=True)
    original_reset = boundaries(rows)
    original_segment = np.cumsum(original_reset)
    order = np.arange(len(rows), dtype=int)
    if shuffled:
        rng = np.random.default_rng(seed + 991)
        for seg in np.unique(original_segment):
            ix = np.flatnonzero(original_segment == seg)
            shuffled_ix = order[ix].copy()
            rng.shuffle(shuffled_ix)
            order[ix] = shuffled_ix
        inputs = inputs[order]
        rows = rows.iloc[order].reset_index(drop=True)
        t0 = t0[order]
    simulated_segment = original_segment[order]
    reset = np.r_[True, simulated_segment[1:] != simulated_segment[:-1]]
    sequence_position = np.zeros(len(rows), dtype=int)
    for seg in np.unique(simulated_segment):
        ix = np.flatnonzero(simulated_segment == seg)
        sequence_position[ix] = np.arange(len(ix), dtype=int)
    sequence_group = (
        rows["user_id"].astype(str).to_numpy()
        + "|" + rows["nth_play"].astype(str).to_numpy()
        + "|" + simulated_segment.astype(str)
    )
    ww = make_ww(80, 10, cfg["threshold"], 0.0, "cpu")
    prev_e = 0.0
    prev_c = np.zeros(4, dtype=np.float32)
    output: list[pd.DataFrame] = []
    for i, row in rows.iterrows():
        if reset[i]:
            prev_e = 0.0
            prev_c[:] = 0.0
        effective = evidence_with_history(inputs[i], row, prev_e, prev_c, rank, amp_e, amp_c)
        with torch.no_grad():
            _, states, _ = ww.inference(torch.as_tensor(effective[None, ...]))
        states_np = states.detach().cpu().numpy()
        frame = apply_canonical_readout(
            row.to_frame().T.reset_index(drop=True),
            {"trajectory": states_np, "evidence_traj": states_np - float(cfg["threshold"])},
            cfg=ReadoutConfig("sustained_crossing", sustained_k=int(cfg["sustained_k"]), margin=float(cfg["margin"]), min_decision_time=0.0),
            threshold=float(cfg["threshold"]), dt_ms=10, t0_seconds=0.0,
        )
        crossed = frame.crossed.astype(bool).to_numpy()
        raw_decision_time = frame.decision_time.astype(float).to_numpy()
        decision_time_scale = float(cfg.get("decision_time_scale", 0.27))
        frame["raw_decision_time"] = raw_decision_time
        frame["decision_time_scale"] = decision_time_scale
        frame["decision_time"] = raw_decision_time * decision_time_scale
        frame["pred_rt"] = np.where(crossed, frame.decision_time + float(t0[i]), np.nan)
        frame["model_correct"] = pd.array(frame.pred_choice.to_numpy(int) == frame.target_label.to_numpy(int), dtype="boolean")
        frame.loc[~crossed, "model_correct"] = pd.NA
        frame["state_e"] = prev_e
        frame["state_c_norm"] = float(np.linalg.norm(prev_c))
        frame["history_rank"] = rank
        frame["rho"] = rho
        frame["amplitude_e"] = amp_e
        frame["amplitude_c"] = amp_c
        frame["seed"] = seed
        frame["shuffled"] = shuffled
        frame["sequence_group"] = sequence_group[i]
        frame["sequence_position"] = sequence_position[i]
        output.append(frame)
        # The state uses model-only current-trial output: winner, margin,
        # conflict and recovery timing. Human correctness/RT never enters.
        winner = int(frame.pred_choice.iloc[0])
        model_error = bool(not frame.model_correct.iloc[0]) if bool(frame.crossed.iloc[0]) else False
        margin = float(cfg["margin"])
        conflict = int(row.congruency) == 1
        if continuous_driver:
            # A graded model-only vulnerability signal: errors contribute most,
            # while slower/low-confidence conflict trials contribute partially.
            # History reads the internal WW clock.  Behavioural RT scaling is
            # an output mapping and must not alter the cross-trial state.
            decision_s = float(raw_decision_time[0])
            slow_score = float(np.clip((decision_s - 0.20) / 0.50, 0.0, 1.0))
            driver = float(np.clip(0.75 * float(model_error) + 0.25 * float(conflict) * slow_score, 0.0, 1.0))
        else:
            driver = float(model_error or (conflict and margin < 0.02))
        prev_e = rho * prev_e + (1.0 - rho) * driver
        prev_c = rho * prev_c + (1.0 - rho) * (np.eye(4, dtype=np.float32)[winner] - 0.25)
    return pd.concat(output, ignore_index=True)


def metrics(frame: pd.DataFrame) -> dict[str, float]:
    crossed = frame.crossed.astype(bool)
    inc = frame.congruency.astype(int).eq(1) & crossed
    correct_flag = frame.model_correct.fillna(False).astype(bool)
    err = crossed & ~correct_flag
    correct = crossed & correct_flag
    return {
        "n": int(len(frame)), "crossing_rate": float(crossed.mean()),
        "error_rate": float(err.mean()), "incongruent_error_rate": float(err[inc].mean()) if inc.any() else np.nan,
        "correct_rt_s": float(frame.loc[correct, "pred_rt"].mean()) if correct.any() else np.nan,
        "error_minus_correct_ms": float((frame.loc[err, "pred_rt"].mean() - frame.loc[correct, "pred_rt"].mean()) * 1000) if err.any() and correct.any() else np.nan,
    }


def lag_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    if {"sequence_group", "sequence_position"}.issubset(frame.columns):
        f = frame.sort_values(["sequence_group", "sequence_position"], kind="stable").reset_index(drop=True)
        segment = pd.factorize(f.sequence_group, sort=False)[0]
    else:
        f = frame.sort_values(["user_id", "nth_play", "trial"], kind="stable").reset_index(drop=True)
        reset = boundaries(f)
        segment = np.cumsum(reset)
    rows = []
    error = (~f.model_correct.fillna(False).astype(bool)) & f.crossed.astype(bool)
    for lag in range(1, 6):
        now = np.arange(lag, len(f)); prior = now - lag
        keep = segment[now] == segment[prior]
        now, prior = now[keep], prior[keep]
        prev_err = error.to_numpy()[prior]; curr_err = error.to_numpy()[now]
        if prev_err.sum() >= 5 and (~prev_err).sum() >= 5:
            delta = float(curr_err[prev_err].mean() - curr_err[~prev_err].mean())
        else:
            delta = np.nan
        rows.append({"lag": lag, "error_risk_delta_after_previous_error": delta, "n_pairs": len(now), "n_previous_errors": int(prev_err.sum())})
    return pd.DataFrame(rows)


def participant_metrics(frame: pd.DataFrame, profile: str) -> pd.DataFrame:
    rows = []
    for (age, uid), g in frame.groupby(["age_group", "user_id"], sort=False):
        g = g[g.crossed.astype(bool)].copy()
        if len(g) < 10:
            continue
        q = np.linspace(0.1, 0.9, 9)
        human_q = np.quantile(g.rt_s.to_numpy(float), q)
        model_q = np.quantile(g.pred_rt.to_numpy(float), q)
        inc = g.congruency.astype(int).eq(1)
        err = ~g.model_correct.astype(bool)
        correct = g.model_correct.astype(bool)
        inc_err = inc & err
        rows.append({"profile": profile, "age_group": age, "user_id": uid,
                     "n_trials": len(g), "rt_quantile_rmse_ms": float(np.sqrt(np.mean((model_q-human_q)**2))*1000),
                     "rt_skew_model": float(g.pred_rt.skew()), "rt_skew_human": float(g.rt_s.skew()),
                     "incongruent_error_rate": float(err[inc].mean()) if inc.any() else np.nan,
                     "fastest_incongruent_accuracy": float(g.loc[inc].sort_values("pred_rt").iloc[:max(1, int(inc.sum()/5))]["model_correct"].mean()) if inc.any() else np.nan,
                     "error_minus_correct_ms": float((g.loc[err, "pred_rt"].mean()-g.loc[correct, "pred_rt"].mean())*1000) if err.any() and correct.any() else np.nan})
    return pd.DataFrame(rows)


def make_figures(out: Path, all_trials: list[pd.DataFrame], lag: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial Unicode MS", "axes.unicode_minus": False, "figure.dpi": 140, "savefig.dpi": 220, "pdf.fonttype": 42, "svg.fonttype": "none"})
    colors = {"human": "#20252b", "C0v2": "#8b9198", "M3+HLA1": "#138a8a", "rank1": "#c46a2b", "rank2": "#6b4c9a"}
    # Global RT density uses each participant's mean density weight equally.
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    grid = np.linspace(0, 2.5, 450)
    from scipy.stats import gaussian_kde
    for label, col in [("Human", "human"), ("C0v2", "C0v2"), ("M3+HLA1", "M3+HLA1")]:
        src = next((x for x in all_trials if x["profile"].iloc[0] == label), None)
        if src is None: continue
        vals = src.rt_s.to_numpy(float) if label == "Human" else src.pred_rt.to_numpy(float)
        vals = vals[np.isfinite(vals)]
        ax.plot(grid*1000, gaussian_kde(vals)(grid), color=colors[col], lw=2, label=label)
    ax.set(xlabel="反应时（ms）", ylabel="密度", title="冻结顺序试次的 RT 分布")
    ax.grid(alpha=.2); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out/"fig_rt_density.png", bbox_inches="tight"); fig.savefig(out/"fig_rt_density.pdf", bbox_inches="tight"); plt.close(fig)
    # Ordered versus within-segment shuffle lag curves at the reference rho.
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for profile, col in [("rank1_history", "rank1"), ("rank2_history", "rank2")]:
        q = lag[(lag.profile == profile) & (lag.rho == .75) & (lag.seed == 2026091101)]
        if q.empty: continue
        for sh, ls, lab in [(False, "-", "真实顺序"), (True, "--", "顺序打乱")]:
            z=q[q.shuffled.astype(bool)==sh]
            ax.plot(z.lag, z.error_risk_delta_after_previous_error, "o"+ls, color=colors[col], label=f"{profile.replace('_history','')} {lab}")
    ax.axhline(0, color="k", lw=.8); ax.set(xticks=[1,2,3,4,5], xlabel="lag（试次）", ylabel="前一错误后的当前错误风险差", title="历史错误效应：模型与顺序打乱对照")
    ax.grid(alpha=.2); ax.legend(frameon=False, fontsize=9); fig.tight_layout(); fig.savefig(out/"fig_lag_decay.png", bbox_inches="tight"); fig.savefig(out/"fig_lag_decay.pdf", bbox_inches="tight"); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--quick", action="store_true", help="Run one seed and rho=0.75 for fast smoke verification.")
    args = ap.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {out}")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    subset, prepared, baseline = load_pilot(out)
    baseline["subject_shift"] = fit_subject_shifts(baseline)
    before = {str(p.relative_to(ROOT)): sha(p) for p in [PILOT, CACHE, PARAMS, SOURCE_DIR / "recovery_onset.json"]}
    dump(out / "protocol.json", {
        "candidate": "constrained_low_rank_history_rt",
        "parent": "C0v2_causal_commitment_baseline",
        "rank1": "STD-like conflict/recovery vulnerability; target-flanker evidence contrast only",
        "rank2": "rank1 plus STF-like previous model winner zero-sum evidence bias",
        "history_inputs": ["model winner", "model margin", "model crossing/recovery", "current congruency"],
        "human_history_inputs": False, "ww_implementation_modified": False,
        "rho_grid": list(RHO_GRID), "amplitude_grid": list(AMP_GRID), "seeds": list(SEEDS),
        "reset": "participant/session/nonconsecutive trial; no physical ITI available, lag units only",
        "m3": "mean/variance matched ex-Gaussian nondecision delay, fraction=.5",
        "hla1": "participant residual intercept, prior effective n=50, first half fit only",
        "source_sha256": before,
    })
    # Build a globally ordered per-age lookup.  The pilot cache is the exact
    # chronological 12-person diagnostic, not a pseudo-sequence made from the
    # 35k representative CSV.
    records = []
    for age, item in prepared.items():
        b = item["baseline"].copy()
        b["_age"] = age
        b["_local"] = np.arange(len(b))
        records.append(b)
    full = pd.concat(records, ignore_index=True).sort_values("diagnostic_order").reset_index(drop=True)
    full_for_shift = calibrate_trial_times(full, full.fixed_nondecision_component.to_numpy(float))
    full["subject_shift"] = fit_subject_shifts(full_for_shift)
    t0s = t0_profiles(full, 2026091101)
    calibrated_full = calibrate_trial_times(full, t0s["C0v2"])
    identity_rows = []
    for age, item in prepared.items():
        b = item["baseline"].copy().sort_values(["user_id", "nth_play", "trial"], kind="stable")
        t0 = t0s["C0v2"][b.diagnostic_order.to_numpy(int)]
        null = run_segment(item, b, t0, 0.75, 1, 0.0, 0.0, SEEDS[0], False)
        ref = b.reset_index(drop=True)
        identity_rows.append({"age_group": age, "n": len(ref),
                              "choice_identity": bool(np.array_equal(null.pred_choice.to_numpy(int), ref.pred_choice.to_numpy(int))),
                              "commitment_identity": bool(np.array_equal(null.commitment_step.to_numpy(int), ref.commitment_step.to_numpy(int))),
                              "crossing_identity": bool(np.array_equal(null.crossed.to_numpy(bool), ref.crossed.to_numpy(bool)))})
    if not all(r["choice_identity"] and r["commitment_identity"] and r["crossing_identity"] for r in identity_rows):
        raise AssertionError("zero-amplitude history path does not reproduce C0v2")
    pd.DataFrame(identity_rows).to_csv(out / "identity_audit.csv", index=False)
    configs = [("C0v2", 0, 0.0, 0.0), ("M3", 0, 0.0, 0.0), ("M3+HLA1", 0, 0.0, 0.0)]
    selected_rhos = (0.75,) if args.quick else RHO_GRID
    selected_seeds = (SEEDS[0],) if args.quick else SEEDS
    metrics_rows: list[dict] = []
    lag_rows: list[pd.DataFrame] = []
    all_trials: list[pd.DataFrame] = []
    # Baseline/readout controls use saved C0v2 predictions; candidate rows are
    # generated below with the same frozen chronological evidence and configs.
    for profile, rank, amp_e, amp_c in configs:
        if profile == "C0v2":
            f = calibrated_full.copy(); f["profile"] = profile; f["seed"] = 0; f["rho"] = 0.0; f["shuffled"] = False
            metrics_rows.append({"profile": profile, **metrics(f)}); lag = lag_metrics(f); lag["profile"] = profile; all_trials.append(f); lag_rows.append(lag); continue
        if profile == "M3":
            f = calibrate_trial_times(full, t0s["M3"]); f["profile"] = profile; f["seed"] = 2026091101; f["rho"] = 0.0; f["shuffled"] = False
            metrics_rows.append({"profile": profile, **metrics(f)}); lag = lag_metrics(f); lag["profile"] = profile; all_trials.append(f); lag_rows.append(lag); continue
        f = calibrate_trial_times(full, t0s["M3+HLA1"]); f["profile"] = profile; f["seed"] = 2026091101; f["rho"] = 0.0; f["shuffled"] = False
        metrics_rows.append({"profile": profile, **metrics(f)}); lag = lag_metrics(f); lag["profile"] = profile; all_trials.append(f); lag_rows.append(lag)
    # Rank-1/rank-2 and a within-segment shuffle.  For the first runnable
    # version, the same small amp=0.05 is used for both semantic channels;
    # amp=0 is the exact null and verifies the injection path.
    for rank in (1, 2):
        for rho in selected_rhos:
            for seed in selected_seeds:
                for shuffled in (False, True):
                    parts = []
                    for age, item in prepared.items():
                        b = item["baseline"].copy().sort_values(["user_id", "nth_play", "trial"], kind="stable")
                        t0 = t0s["M3+HLA1"][b.diagnostic_order.to_numpy(int)]
                        z = run_segment(item, b, t0, rho, rank, 0.05, 0.05 if rank == 2 else 0.0, seed, shuffled)
                        parts.append(z)
                    f = pd.concat(parts, ignore_index=True)
                    f["profile"] = f"rank{rank}_history"
                    name = f"rank{rank}_rho{rho:.2f}_seed{seed}_shuffle{int(shuffled)}"
                    f.to_csv(out / f"{name}_trial_level.csv.gz", index=False, compression="gzip")
                    if not shuffled and seed == selected_seeds[0] and rho == 0.75:
                        all_trials.append(f)
                    metrics_rows.append({"profile": f["profile"].iloc[0], "rho": rho, "seed": seed, "shuffled": shuffled, **metrics(f)})
                    lag = lag_metrics(f); lag["profile"] = f["profile"].iloc[0]; lag["rho"] = rho; lag["seed"] = seed; lag["shuffled"] = shuffled; lag_rows.append(lag)
    pd.DataFrame(metrics_rows).to_csv(out / "model_metrics.csv", index=False)
    lag_table = pd.concat(lag_rows, ignore_index=True)
    lag_table.to_csv(out / "lag_metrics.csv", index=False)
    # Participant-level tables are the primary unit for evaluating individual
    # simulations; pooled rows are retained only as a descriptive supplement.
    parts = []
    for f in all_trials:
        parts.append(participant_metrics(f, str(f["profile"].iloc[0])))
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(out / "participant_metrics.csv", index=False)
    calibrated_full.to_csv(out / "c0v2_chronological_trial_level.csv.gz", index=False, compression="gzip")
    for profile, nd in [("M3", t0s["M3"]), ("M3+HLA1", t0s["M3+HLA1"] )]:
        z = calibrate_trial_times(full, nd)
        z["profile"] = profile
        z.to_csv(out / f"{profile.lower().replace('+', '_')}_trial_level.csv.gz", index=False, compression="gzip")
    make_figures(out, all_trials, lag_table)
    # Required evidence trail for individual calibration and source integrity.
    calibrated_full[["diagnostic_order", "user_id", "age_group", "nth_play", "trial", "rt_s", "pred_rt", "subject_shift"]].to_csv(out / "individual_calibration_rows.csv", index=False)
    after = {str(p.relative_to(ROOT)): sha(p) for p in [PILOT, CACHE, PARAMS, SOURCE_DIR / "recovery_onset.json"]}
    if before != after:
        raise AssertionError("source input changed during experiment")
    dump(out / "qa.json", {
        "source_unchanged": before == after,
        "n_trials": int(len(full)), "n_participants": int(full.user_id.nunique()),
        "n_segments": int(boundaries(full.sort_values(["user_id", "nth_play", "trial"], kind="stable")).sum()),
        "c0v2_choice_source": "frozen chronological replay",
        "history_uses_human_outcomes": False,
        "no_physical_iti_claim": True,
        "censoring": "no-crossing rows retain NaN RT and are excluded from RT summaries",
        "ww_and_readout_files_modified": False,
    })
    print(json.dumps({"output": str(out), "metrics": len(metrics_rows), "lag_rows": len(pd.concat(lag_rows)), "source_unchanged": before == after}, ensure_ascii=False))


if __name__ == "__main__":
    main()
