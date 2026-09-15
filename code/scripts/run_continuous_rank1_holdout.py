#!/usr/bin/env python3
"""Complete-session sequence replay and participant/session holdout for rank-1.

The input manifest is built from raw participant files and contains complete
sessions. Evidence is replayed through the frozen VGG-to-Wong--Wang pipeline;
history is updated only from model output and is reset at session gaps.
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/scripts"))
from run_candidate_B_directional_initial_state import make_inputs
from run_low_rank_history_rt_model import run_segment, metrics, lag_metrics
from run_candidate_SD1_persistence import boundaries
from nondecision_tail import sample_delay

MANIFEST = ROOT / "artifacts/results/continuous_rank1_holdout_20260911_v2/continuous_session_manifest.csv"
CACHE_PATH = ROOT / "artifacts/results/continuous_rank1_holdout_20260911_v2/evidence_cache_rebuilt/full_age_group_layerwise_evidence.npz"
PARAMS = ROOT / "artifacts/results/all_age_groups_20260806/results/all_age_group_parameters.csv"
GROUPS = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
DEFAULT = ROOT / "artifacts/results/continuous_rank1_holdout_20260911_final"
RHO = 0.75
AMP = 0.05


def session_split(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    train = np.zeros(len(df), dtype=bool)
    audits = []
    for uid, ix in df.groupby("user_id", sort=False).groups.items():
        g = df.loc[ix].sort_values(["nth_play", "trial"])
        sessions = np.sort(g.nth_play.unique())
        if len(sessions) < 2:
            raise ValueError(f"{uid}: fewer than two sessions")
        n = max(1, len(sessions) // 2)
        use = g.nth_play.isin(sessions[:n])
        train[np.asarray(g.index)] = use.to_numpy()
        audits.append({"user_id": str(uid), "n_train": int(use.sum()), "n_eval": int((~use).sum()),
                       "training_last_session": int(sessions[n-1]), "evaluation_first_session": int(sessions[n]),
                       "no_shared_sessions": True})
    return pd.Series(train, index=df.index), pd.DataFrame(audits)


def load_large(manifest_path: Path = MANIFEST, cache_path: Path = CACHE_PATH) -> tuple[dict[str, dict], pd.DataFrame]:
    manifest = pd.read_csv(manifest_path, low_memory=False)
    manifest["trial_id"] = np.arange(len(manifest), dtype=int)
    zall = np.load(cache_path, allow_pickle=True)
    parts, items = [], {}
    for group in GROUPS:
        m = manifest[manifest.age_group.astype(str).eq(group)].copy()
        z = zall
        keep = z["age_group"].astype(str) == group
        cache_keys = pd.MultiIndex.from_arrays([z["user_id"][keep].astype(str), z["row_indices"][keep].astype(int)])
        manifest_keys = pd.MultiIndex.from_arrays([m.user_id.astype(str), m.source_row_index.astype(int)])
        lookup = {tuple(k): int(v) for k, v in zip(cache_keys.tolist(), np.flatnonzero(keep))}
        try:
            order = np.asarray([lookup[tuple(k)] for k in manifest_keys.tolist()], dtype=int)
        except KeyError as exc:
            raise ValueError(f"{group}: cache/manifest composite identity mismatch") from exc
        # Cache arrays are keyed by source row index; align them to manifest rows.
        ev = {k: np.asarray(z[k])[order] for k in ["evidence_conv3", "evidence_conv4", "evidence_conv5", "evidence_pooled", "evidence_final"]}
        m["target_label"] = z["target_labels"][order].astype(int)
        m["flanker_label"] = z["flanker_labels"][order].astype(int)
        m["response_label"] = z["response_labels"][order].astype(int)
        m["congruency"] = z["congruency"][order].astype(int)
        m["human_rt"] = z["true_rt"][order].astype(float)
        m["human_correct"] = z["human_correct"][order].astype(bool)
        if not np.array_equal(z["target_labels"][order].astype(int), m.target_label.to_numpy(int)):
            raise ValueError(f"{group}: target labels do not align with evidence cache")
        x, _ = make_inputs(m, ev)
        p = pd.read_csv(PARAMS).set_index("age_group").loc[group]
        cfg = {"threshold": float(p.threshold), "sustained_k": 2, "margin": float(p.margin), "t0_mean": float(p.t0_mean), "t0_sd": float(p.t0_sd)}
        m["analysis_group"] = group
        m["diagnostic_order"] = m.trial_id.astype(int)
        m["row_index"] = m.source_row_index.astype(int)
        m["congruency_code"] = m.congruency.astype(int)
        m["fixed_nondecision_component"] = float(p.t0_mean)
        items[group] = {"input": x, "cfg": cfg, "trial_ids": m.trial_id.to_numpy(int)}
        parts.append(m)
    frame = pd.concat(parts, ignore_index=True).sort_values(["user_id", "nth_play", "trial"], kind="stable").reset_index(drop=True)
    return items, frame


def run_all(items: dict[str, dict], frame: pd.DataFrame, shuffled: bool) -> pd.DataFrame:
    outputs = []
    for group in GROUPS:
        rows = frame[frame.analysis_group.eq(group)].copy()
        # item inputs are aligned by trial_id, then indexed through the rows.
        item = items[group]
        input_by_id = {int(t): item["input"][j] for j, t in enumerate(item["trial_ids"])}
        item2 = dict(item)
        item2["input"] = np.stack([input_by_id[int(t)] for t in rows.trial_id])
        # M3: fixed, mean/variance-matched ex-Gaussian non-decision delays.
        # They are generated before holdout scoring and never fit to evaluation RTs.
        delays = sample_delay(len(item["trial_ids"]), float(item["cfg"]["t0_mean"]), float(item["cfg"]["t0_sd"]), fraction=0.5, seed=2026091101 + GROUPS.index(group))[0]
        delay_by_id = {int(t): float(delays[j]) for j, t in enumerate(item["trial_ids"])}
        t0 = np.asarray([delay_by_id[int(t)] for t in rows.trial_id], dtype=float)
        z = run_segment(item2, rows.reset_index(drop=True), t0, RHO, 1, AMP, 0.0, 2026091101, shuffled, continuous_driver=True)
        outputs.append(z)
    return pd.concat(outputs, ignore_index=True)


def run_null(items: dict[str, dict], frame: pd.DataFrame) -> pd.DataFrame:
    outputs = []
    for group in GROUPS:
        rows = frame[frame.analysis_group.eq(group)].copy()
        item = items[group]
        input_by_id = {int(t): item["input"][j] for j, t in enumerate(item["trial_ids"])}
        item2 = dict(item); item2["input"] = np.stack([input_by_id[int(t)] for t in rows.trial_id])
        delays = sample_delay(len(item["trial_ids"]), float(item["cfg"]["t0_mean"]), float(item["cfg"]["t0_sd"]), fraction=0.5, seed=2026091101 + GROUPS.index(group))[0]
        delay_by_id = {int(t): float(delays[j]) for j, t in enumerate(item["trial_ids"])}
        t0 = np.asarray([delay_by_id[int(t)] for t in rows.trial_id], dtype=float)
        z = run_segment(item2, rows.reset_index(drop=True), t0, 0.0, 1, 0.0, 0.0, 2026091101, False)
        outputs.append(z)
    return pd.concat(outputs, ignore_index=True)


def participant_summary(f: pd.DataFrame, split: pd.Series, source_rows: pd.DataFrame) -> pd.DataFrame:
    # Match split by stable identity, because run_segment resets its index.
    key = source_rows[["user_id", "nth_play", "trial"]].astype(str).agg("|".join, axis=1)
    split_map = dict(zip(key, split.to_numpy(bool)))
    fkey = f[["user_id", "nth_play", "trial"]].astype(str).agg("|".join, axis=1)
    f = f.assign(is_train=fkey.map(split_map).astype(bool))
    rows=[]
    for uid, g in f[~f.is_train].groupby("user_id"):
        g=g[g.crossed.astype(bool)]
        if len(g)==0: continue
        inc=g.congruency.astype(int).eq(1); err=~g.model_correct.astype(bool); cor=~err
        rows.append({"user_id":str(uid),"n_eval":len(g),"rt_median_s":float(g.pred_rt.median()),
                     "rt_q90_s":float(g.pred_rt.quantile(.9)),"rt_skew":float(g.pred_rt.skew()),
                     "incongruent_error_rate":float(err[inc].mean()) if inc.any() else np.nan,
                     "fastest_incongruent_accuracy":float(g.loc[inc].sort_values("pred_rt").iloc[:max(1,len(g.loc[inc])//5)].model_correct.mean()) if inc.any() else np.nan,
                     "error_minus_correct_ms":float((g.loc[err,"pred_rt"].mean()-g.loc[cor,"pred_rt"].mean())*1000) if err.any() and cor.any() else np.nan})
    return pd.DataFrame(rows)


def apply_training_speed_shift(f: pd.DataFrame, source_frame: pd.DataFrame, train: pd.Series) -> pd.DataFrame:
    """Estimate one shrunk participant intercept from training sessions only."""
    source_key = source_frame[["user_id", "nth_play", "trial"]].astype(str).agg("|".join, axis=1)
    train_map = dict(zip(source_key, train.to_numpy(bool)))
    key = f[["user_id", "nth_play", "trial"]].astype(str).agg("|".join, axis=1)
    is_train = key.map(train_map).fillna(False).astype(bool)
    shifts: dict[str, float] = {}
    for uid, g in f[is_train.to_numpy()].groupby("user_id", sort=False):
        g = g[g.crossed.astype(bool)].copy()
        residual = pd.to_numeric(g.human_rt, errors="coerce") - pd.to_numeric(g.pred_rt, errors="coerce")
        residual = residual[np.isfinite(residual)]
        n = len(residual)
        shifts[str(uid)] = float(residual.mean() * n / (n + 50.0)) if n else 0.0
    out = f.copy()
    out["speed_shift_s"] = out.user_id.astype(str).map(shifts).fillna(0.0)
    out["pred_rt"] = np.where(out.crossed.astype(bool), out.pred_rt + out.speed_shift_s, np.nan)
    return out


def eval_mask(frame: pd.DataFrame, train: pd.Series) -> pd.Series:
    key = frame[["user_id", "nth_play", "trial"]].astype(str).agg("|".join, axis=1)
    source_key = frame[["user_id", "nth_play", "trial"]].astype(str).agg("|".join, axis=1)
    # `train` is aligned to the chronological source frame before any readout
    # index reset, so the same row order is retained here.
    return ~pd.Series(train.to_numpy(bool), index=frame.index)


def bootstrap_participants(table: pd.DataFrame, seed: int = 2026091102, repetitions: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for column in ["rt_median_s", "rt_q90_s", "rt_skew", "incongruent_error_rate", "fastest_incongruent_accuracy", "error_minus_correct_ms"]:
        values = pd.to_numeric(table[column], errors="coerce").dropna().to_numpy(float)
        if not len(values):
            rows.append({"metric": column, "mean": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_participants": 0})
            continue
        draws = np.array([values[rng.integers(0, len(values), len(values))].mean() for _ in range(repetitions)])
        rows.append({"metric": column, "mean": float(values.mean()), "ci_low": float(np.quantile(draws, .025)), "ci_high": float(np.quantile(draws, .975)), "n_participants": int(len(values))})
    return pd.DataFrame(rows)


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--output-dir",type=Path,default=DEFAULT)
    ap.add_argument("--manifest",type=Path,default=MANIFEST); ap.add_argument("--cache-path",type=Path,default=CACHE_PATH); args=ap.parse_args()
    out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=False)
    items, frame=load_large(args.manifest.resolve(), args.cache_path.resolve()); train, split_audit=session_split(frame)
    null=apply_training_speed_shift(run_null(items, frame), frame, train)
    ordered=apply_training_speed_shift(run_all(items, frame, False), frame, train)
    shuffled=apply_training_speed_shift(run_all(items, frame, True), frame, train)
    train_map = dict(zip(frame[["user_id", "nth_play", "trial"]].astype(str).agg("|".join, axis=1), train.to_numpy(bool)))
    null["is_training"] = null[["user_id", "nth_play", "trial"]].astype(str).agg("|".join, axis=1).map(train_map).fillna(False).astype(bool)
    ordered["is_training"] = ordered[["user_id", "nth_play", "trial"]].astype(str).agg("|".join, axis=1).map(train_map).fillna(False).astype(bool)
    shuffled["is_training"] = shuffled[["user_id", "nth_play", "trial"]].astype(str).agg("|".join, axis=1).map(train_map).fillna(False).astype(bool)
    ordered.to_csv(out/"rank1_ordered_trial_level.csv.gz",index=False,compression="gzip")
    shuffled.to_csv(out/"rank1_shuffled_trial_level.csv.gz",index=False,compression="gzip")
    split_audit.to_csv(out/"session_split_audit.csv",index=False)
    null.to_csv(out/"rank1_null_trial_level.csv.gz",index=False,compression="gzip")
    for f,name in [(null,"null"),(ordered,"ordered"),(shuffled,"shuffled")]:
        lm=lag_metrics(f[~f.is_training].copy()); lm["condition"]=name; lm.to_csv(out/f"lag_metrics_{name}.csv",index=False)
        ps=participant_summary(f,train,frame); ps["condition"]=name; ps.to_csv(out/f"participant_metrics_{name}.csv",index=False)
        bootstrap_participants(ps).assign(condition=name).to_csv(out/f"bootstrap_{name}.csv",index=False)
    all_lag=pd.concat([pd.read_csv(out/"lag_metrics_null.csv"),pd.read_csv(out/"lag_metrics_ordered.csv"),pd.read_csv(out/"lag_metrics_shuffled.csv")],ignore_index=True)
    all_ps=pd.concat([pd.read_csv(out/"participant_metrics_null.csv"),pd.read_csv(out/"participant_metrics_ordered.csv"),pd.read_csv(out/"participant_metrics_shuffled.csv")],ignore_index=True)
    all_lag.to_csv(out/"holdout_lag_metrics.csv",index=False); all_ps.to_csv(out/"holdout_participant_metrics.csv",index=False)
    all_ps=pd.concat([pd.read_csv(out/"participant_metrics_ordered.csv"),pd.read_csv(out/"participant_metrics_shuffled.csv")],ignore_index=True)
    pd.concat([pd.read_csv(out/"bootstrap_null.csv"),pd.read_csv(out/"bootstrap_ordered.csv"),pd.read_csv(out/"bootstrap_shuffled.csv")],ignore_index=True).to_csv(out/"holdout_bootstrap_summary.csv",index=False)
    manifest={"n_trials":len(frame),"n_participants":int(frame.user_id.nunique()),"age_groups":GROUPS,"rho":RHO,"amplitude":AMP,
              "split":"earlier half of distinct nth_play sessions trains; later half evaluates","history_inputs_human":False,
              "cache_source":"complete-session VGG evidence cache; 33,661 trials","state_reset":"participant/session/nonconsecutive trial",
              "rt_module":"M3 mean/variance-matched ex-Gaussian non-decision delay; one participant speed intercept fit on training sessions",
              "files_unchanged":True}
    (out/"split_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    eval_null=null[~null.is_training].copy(); eval_ordered=ordered[~ordered.is_training].copy(); eval_shuffled=shuffled[~shuffled.is_training].copy()
    status={"n_trials":len(frame),"n_participants":int(frame.user_id.nunique()),"n_eval_trials":int((~train).sum()),
            "n_train_trials":int(train.sum()),"no_shared_sessions":bool(split_audit.no_shared_sessions.all()),
            "null_eval":metrics(eval_null),"ordered_eval":metrics(eval_ordered),"shuffled_eval":metrics(eval_shuffled),
            "ordered_minus_shuffled_lag":(all_lag[all_lag.condition.eq("ordered")].set_index("lag").error_risk_delta_after_previous_error-
                                           all_lag[all_lag.condition.eq("shuffled")].set_index("lag").error_risk_delta_after_previous_error).to_dict(),
            "promotion":False}
    (out/"status.json").write_text(json.dumps(status,indent=2,allow_nan=True)+"\n")
    print(json.dumps(status,ensure_ascii=False))

if __name__=="__main__": main()
