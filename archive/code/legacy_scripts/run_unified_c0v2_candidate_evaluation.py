#!/usr/bin/env python3
"""Evaluate the retained serial-dependence candidates under one C0v2 RT map.

This consumes saved trial-level outputs.  It never reruns VGG or Wong--Wang,
and it never changes a candidate's choice, crossing, commitment, or history
state.  Raw WW time is retained separately from calibrated behavioural RT.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TIMING = ROOT / "artifacts/results/current/all_age/model/data/updated_model_parameters_by_age.csv"
DEFAULT_OUT = ROOT / "artifacts/results/serial/unified_c0v2_comparison_20260916"
SCALE = 0.27
AGES = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    if s.dropna().isin([0, 1]).all():
        return s.eq(1)
    out = s.astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if out.isna().any():
        raise ValueError("invalid boolean column")
    return out.astype(bool)


def timing_table() -> pd.DataFrame:
    t = pd.read_csv(TIMING).set_index("age_group")
    if not np.allclose(t.decision_time_scale.to_numpy(float), SCALE):
        raise AssertionError("全年龄 timing table does not use the frozen 0.27 scale")
    return t


def source_frame(path: Path, candidate: str, timing: pd.DataFrame) -> pd.DataFrame:
    d = pd.read_csv(path, low_memory=False, dtype={"user_id": str})
    if candidate == "SD1" and {"condition", "rho", "seed"}.issubset(d.columns):
        # The retained SD1 serial diagnostic contains all predeclared arms.
        # The formal representative is the primary AR arm, rho=.75, seed 1.
        d = d[d.condition.eq("AR") & np.isclose(d.rho.astype(float), .75) & d.seed.eq(2026090901)].copy()
        if len(d) == 0:
            raise ValueError("SD1 primary AR rho=.75 seed=2026090901 rows not found")
    if "age_group" not in d:
        if "analysis_group" in d:
            d["age_group"] = d.analysis_group.astype(str)
        else:
            raise ValueError(f"{candidate}: missing age_group")
    d["age_group"] = d.age_group.astype(str)
    if "crossed" not in d:
        raise ValueError(f"{candidate}: missing crossed")
    d["crossed"] = as_bool(d.crossed)
    if "model_correct" not in d:
        if "pred_choice" in d and "target_label" in d:
            d["model_correct"] = d.pred_choice == d.target_label
        else:
            raise ValueError(f"{candidate}: missing model_correct")
    d["model_correct"] = d.model_correct.astype("boolean")
    d.loc[~d.crossed, "model_correct"] = pd.NA
    if "human_rt" not in d:
        for col in ("rt_s", "true_rt"):
            if col in d:
                d["human_rt"] = pd.to_numeric(d[col], errors="coerce")
                break
    if "human_rt" not in d:
        raise ValueError(f"{candidate}: missing human RT")
    if "human_correct" not in d:
        d["human_correct"] = pd.to_numeric(d.human_rt, errors="coerce").notna()

    if "raw_decision_time" in d:
        raw = pd.to_numeric(d.raw_decision_time, errors="coerce")
    elif "decision_time_scale" in d and d.decision_time_scale.notna().any():
        raw = pd.to_numeric(d.decision_time, errors="coerce") / pd.to_numeric(d.decision_time_scale, errors="coerce")
    else:
        raw = pd.to_numeric(d.decision_time, errors="coerce")
    d["raw_decision_time"] = raw

    if "nondecision_time" in d:
        nd = pd.to_numeric(d.nondecision_time, errors="coerce")
        nd_source = "saved_nondecision_time"
    elif "fixed_nondecision_component" in d and candidate.startswith("low_rank"):
        # Low-rank replay stores the calibrated M3/HLA1 delay explicitly only
        # after the repaired run.  Older rows are mapped to the frozen age
        # mean so they cannot import an unscaled historical RT.
        nd = d.age_group.map(timing.t0_mean).astype(float)
        nd_source = "frozen_age_mean_fallback"
    else:
        nd = d.age_group.map(timing.t0_mean).astype(float)
        nd_source = "frozen_age_mean"
    if nd.isna().any():
        raise ValueError(f"{candidate}: missing nondecision time")
    d["nondecision_time"] = nd
    d["decision_time_scale"] = SCALE
    d["decision_time"] = d.raw_decision_time * SCALE
    d["pred_rt"] = np.where(d.crossed, d.decision_time + d.nondecision_time, np.nan)
    d.loc[~d.crossed, "pred_rt"] = np.nan
    d["candidate"] = candidate
    d["nondecision_source"] = nd_source
    # Some representative C0v2 tables have no session/trial columns.  They
    # remain valid for RT/CAF comparison; synthesize a per-participant order so
    # their lag table is explicitly descriptive rather than misaligned.
    if "nth_play" not in d:
        d["nth_play"] = 0
    if "trial" not in d:
        d["trial"] = d.groupby("user_id", sort=False).cumcount() + 1
    return d.sort_values(["user_id", "nth_play", "trial"], kind="stable").reset_index(drop=True)


def segments(d: pd.DataFrame) -> pd.Series:
    reset = d.user_id.ne(d.user_id.shift()) | d.nth_play.ne(d.nth_play.shift()) | d.trial.diff().ne(1)
    return reset.cumsum()


def caf(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (uid, age, cong), g in d.groupby(["user_id", "age_group", "congruency"], sort=False):
        g = g[g.crossed & g.pred_rt.notna() & g.model_correct.notna()].sort_values("pred_rt", kind="stable")
        if len(g) < 5:
            continue
        for b, ix in enumerate(np.array_split(np.arange(len(g)), 5), 1):
            q = g.iloc[ix]
            rows.append({"candidate": d.candidate.iloc[0], "user_id": str(uid), "age_group": age,
                         "congruency": int(cong), "bin": b, "rt_s": float(q.pred_rt.mean()),
                         "accuracy": float(q.model_correct.astype(bool).mean()), "n": len(q),
                         "errors": int((~q.model_correct.astype(bool)).sum())})
    return pd.DataFrame(rows)


def participant_metrics(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (uid, age), g in d.groupby(["user_id", "age_group"], sort=False):
        valid = g[g.crossed & g.pred_rt.notna() & g.model_correct.notna()].copy()
        if len(valid) < 5:
            continue
        inc = valid.congruency.eq(1)
        err = ~valid.model_correct.astype(bool)
        correct = valid.model_correct.astype(bool)
        inc_valid = valid[inc]
        fast = inc_valid.sort_values("pred_rt", kind="stable").iloc[:max(1, len(inc_valid) // 5)] if len(inc_valid) else inc_valid
        q = np.linspace(.1, .9, 9)
        human_q = np.quantile(valid.human_rt.to_numpy(float), q)
        model_q = np.quantile(valid.pred_rt.to_numpy(float), q)
        rows.append({"candidate": d.candidate.iloc[0], "user_id": str(uid), "age_group": age,
                     "n_trials": len(valid), "crossing_rate": float(g.crossed.mean()),
                     "rt_quantile_rmse_ms": float(np.sqrt(np.mean((human_q - model_q) ** 2)) * 1000),
                     "rt_skew_model": float(valid.pred_rt.skew()), "rt_skew_human": float(valid.human_rt.skew()),
                     "incongruent_error_rate": float(err[inc].mean()) if inc.any() else np.nan,
                     "fastest_incongruent_accuracy": float(fast.model_correct.astype(bool).mean()) if len(fast) else np.nan,
                     "error_minus_correct_ms": float((valid.loc[err, "pred_rt"].mean() - valid.loc[correct, "pred_rt"].mean()) * 1000) if err.any() and correct.any() else np.nan})
    return pd.DataFrame(rows)


def lag_table(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["_segment"] = segments(d)
    error = (d.crossed & d.model_correct.fillna(False).eq(False)).to_numpy(bool)
    rows = []
    for lag in range(1, 6):
        now = np.arange(lag, len(d)); prior = now - lag
        keep = d._segment.to_numpy()[now] == d._segment.to_numpy()[prior]
        now, prior = now[keep], prior[keep]
        prev = error[prior]; cur = error[now]
        delta = float(cur[prev].mean() - cur[~prev].mean()) if prev.sum() and (~prev).sum() else np.nan
        rows.append({"candidate": d.candidate.iloc[0], "lag": lag, "effect": delta,
                     "n_pairs": len(now), "n_previous_errors": int(prev.sum())})
    return pd.DataFrame(rows)


def evaluate(specs: dict[str, Path], output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=False)
    timing = timing_table()
    frames = {name: source_frame(path, name, timing) for name, path in specs.items()}
    all_caf, all_part, all_lag, audits = [], [], [], []
    for name, d in frames.items():
        all_caf.append(caf(d)); all_part.append(participant_metrics(d)); all_lag.append(lag_table(d))
        audits.append({"candidate": name, "source": str(specs[name]), "n_trials": len(d),
                       "n_participants": int(d.user_id.nunique()), "crossing_rate": float(d.crossed.mean()),
                       "scale": SCALE, "raw_time_preserved": True,
                       "choice_missing_on_uncrossed": bool(d.loc[~d.crossed, "model_correct"].isna().all()),
                       "rt_missing_on_uncrossed": bool(d.loc[~d.crossed, "pred_rt"].isna().all()),
                       "nondecision_source": str(d.nondecision_source.iloc[0])})
        d.to_csv(output / f"{name}_trial_level.csv.gz", index=False, compression="gzip")
    pd.concat(all_caf, ignore_index=True).to_csv(output / "caf_table.csv", index=False)
    pd.concat(all_part, ignore_index=True).to_csv(output / "participant_metrics.csv", index=False)
    pd.concat(all_lag, ignore_index=True).to_csv(output / "lag_metrics.csv", index=False)
    audit = pd.DataFrame(audits); audit.to_csv(output / "time_mapping_audit.csv", index=False)
    summary = pd.concat(all_part, ignore_index=True).groupby("candidate", as_index=False).mean(numeric_only=True)
    summary.to_csv(output / "candidate_summary.csv", index=False)
    decisions = summary[["candidate", "rt_quantile_rmse_ms", "incongruent_error_rate", "fastest_incongruent_accuracy", "error_minus_correct_ms"]].copy()
    decisions["serial_lag_source"] = "lag_metrics.csv; model-only errors; segment-safe lags 1-5"
    decisions.to_csv(output / "candidate_decisions.csv", index=False)
    manifest = {"parent": "C0v2_causal_commitment_baseline", "decision_time_scale": SCALE,
                "time_mapping": "raw_decision_time * 0.27 + frozen age-specific nondecision time",
                "censoring": "uncrossed rows have missing model RT and model correctness",
                "candidates": {k: str(v) for k, v in specs.items()},
                "rt_scope": "existing candidate trial sets; no new dynamics rerun",
                "serial_scope": "lag metrics are within participant/session/consecutive-trial segments"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "README.md").write_text("""# 统一 C0v2 候选评价\n\n所有候选保留原始 Wong–Wang 决定时间，同时用全年龄固定的 `0.27` 映射到行为决定时间，再加年龄组非决策时间。未完成决定的试次没有模型 RT。CAF 使用真实 RT，lag 1–5 只在参与者、session 和连续 trial 段内计算。\n\n这是对已保存候选的统一重评，不覆盖旧结果，也不代表独立人群验证。\n""", encoding="utf-8")


def default_specs(low_rank_dir: Path) -> dict[str, Path]:
    rank1 = low_rank_dir / "data/rank1_rho0.75_seed2026091101_shuffle0_trial_level.csv.gz"
    rank2 = low_rank_dir / "data/rank2_rho0.75_seed2026091101_shuffle0_trial_level.csv.gz"
    if not rank1.exists():
        rank1 = low_rank_dir / "rank1_rho0.75_seed2026091101_shuffle0_trial_level.csv.gz"
    if not rank2.exists():
        rank2 = low_rank_dir / "rank2_rho0.75_seed2026091101_shuffle0_trial_level.csv.gz"
    return {
        "C0v2": ROOT / "artifacts/results/current/c0v2/baseline/data/c0v2_all_age_trial_level_predictions.csv",
        "SD1": ROOT / "artifacts/results/serial/recovery/data/persistent_trial_level.csv.gz",
        "SA1_slow": ROOT / "artifacts/results/serial/spatial_attention/runs/core_assessment/slow_trial_level.csv.gz",
        "low_rank_rank1": rank1,
        "low_rank_rank2": rank2,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--low-rank-dir", type=Path, default=ROOT / "artifacts/results/serial/low_rank")
    args = ap.parse_args()
    specs = default_specs(args.low_rank_dir)
    missing = [f"{k}: {v}" for k, v in specs.items() if not v.exists()]
    if missing:
        raise FileNotFoundError("missing candidate inputs\n" + "\n".join(missing))
    evaluate(specs, args.output_dir.resolve())


if __name__ == "__main__":
    main()
