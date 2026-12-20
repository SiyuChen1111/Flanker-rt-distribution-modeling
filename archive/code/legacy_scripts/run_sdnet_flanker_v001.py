#!/usr/bin/env python3
"""Run the first SDNet-inspired Flanker diagnostic (P0-P2 plus GH)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from models.sdnet_flanker.evidence import load_cache, probabilities
from models.sdnet_flanker.evaluate_joint import joint_score, summaries
from models.sdnet_flanker.behavior_metrics import caf, delta, history_metrics, lag_metrics, trial_repeat_inconsistency
from models.sdnet_flanker.p0_audit import run as run_p0
from models.sdnet_flanker.simulate_sequences import simulate
from models.sdnet_flanker.stopping import CausalStopRule
from models.sdnet_flanker.train_task import load_model, save_model, train_model

AGES = ("20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89")
CACHE = ROOT / "artifacts/results/serial/archive/continuous_rank1/v02/evidence_cache_rebuilt/full_age_group_layerwise_evidence.npz"
OUT = ROOT / "artifacts/results/serial/sdnet_flanker_v001"


def args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--source", choices=("final", "multilayer"), default="final")
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seed-start", type=int, default=2026091601)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-trials", type=int, default=0, help="pilot cap; 0 keeps all cached trials")
    p.add_argument("--pilot-participants", type=int, default=0, help="retain this many complete participants, stratified by age")
    p.add_argument("--k-max", type=int, default=60)
    return p.parse_args()


def make_meta(cache: dict[str, np.ndarray]) -> pd.DataFrame:
    raw_cache = cache
    rows = raw_cache["row_indices"].astype(int)
    users = raw_cache["user_id"].astype(str)
    sessions = []
    raw_by_user = {}
    for uid, row in zip(users, rows):
        if uid not in raw_by_user:
            raw_by_user[uid] = pd.read_csv(ROOT / "data/vam_data" / f"user{int(uid)}df.csv", usecols=["nth_play"])
        sessions.append(str(raw_by_user[uid].iloc[row, 0]))
    return pd.DataFrame({"user_id": users, "row_index": rows, "age_group": raw_cache["age_group"].astype(str),
                         "target_label": raw_cache["target_labels"].astype(int), "flanker_label": raw_cache["flanker_labels"].astype(int),
                         "human_correct": raw_cache["human_correct"].astype(bool), "human_rt": raw_cache["true_rt"].astype(float),
                         "congruency": raw_cache["congruency"].astype(int), "session": sessions,
                         "image_id": raw_cache["image_id"].astype(str),
                         "segment_key": users + ":" + np.asarray(sessions, dtype=str)})


def fit_tnd(human: pd.DataFrame, sim: pd.DataFrame) -> dict[str, float]:
    out = {}
    for age, h in human.groupby("age_group"):
        hm = float(np.nanmedian(h.human_rt))
        dm = float(np.nanmedian(sim.loc[(sim.age_group == age) & sim.committed, "decision_time"]))
        out[str(age)] = max(0.05, hm - dm) if np.isfinite(dm) else 0.2
    return out


def behavior_summary(frame: pd.DataFrame, source: str, rt_col: str, correct_col: str) -> pd.DataFrame:
    rows = []
    for (age, c), part in frame.groupby(["age_group", "congruency"]):
        rt = pd.to_numeric(part[rt_col], errors="coerce")
        committed = part["committed"].astype(bool) if "committed" in part else rt.notna()
        observed = committed & rt.notna()
        med = float(rt[observed].median()) if observed.any() else np.nan
        err = ~part[correct_col].astype(bool)
        rows.append({"source": source, "age_group": str(age), "congruency": int(c), "n": len(part),
                     "commit_rate": float(committed.mean()), "accuracy_all": float(part[correct_col].astype(bool).mean()),
                     "error_rate_all": float(err.mean()), "mean_rt_observed": float(rt[observed].mean()) if observed.any() else np.nan,
                     "q10_rt": float(rt[observed].quantile(.1)) if observed.any() else np.nan,
                     "q50_rt": med, "q90_rt": float(rt[observed].quantile(.9)) if observed.any() else np.nan,
                     "fast_error_rate": float(err[observed & (rt <= med)].mean()) if observed.any() else np.nan,
                     "n_observed": int(observed.sum())})
    return pd.DataFrame(rows)


def subset_cache(cache: dict[str, np.ndarray], meta: pd.DataFrame, n_participants: int) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    if not n_participants:
        return cache, meta
    chosen = []
    for _, group in meta.groupby("age_group", sort=True):
        chosen.extend(group.user_id.drop_duplicates().tolist()[: max(1, n_participants // len(AGES))])
    for uid in meta.user_id.drop_duplicates().tolist():
        if len(chosen) >= n_participants: break
        if uid not in chosen: chosen.append(uid)
    keep = meta.user_id.isin(chosen).to_numpy()
    n_all = len(meta)
    return ({k: (v[keep] if hasattr(v, "shape") and len(v) == n_all else v) for k, v in cache.items()}, meta.loc[keep].reset_index(drop=True))


def add_split(meta: pd.DataFrame, discovery_fraction: float = 0.70) -> pd.DataFrame:
    out = meta.copy()
    out["split"] = "validation"
    for _, idx in out.groupby("segment_key", sort=False).groups.items():
        ordered = out.loc[idx].sort_values("row_index", kind="mergesort").index.to_numpy()
        n_discovery = max(1, int(np.floor(len(ordered) * discovery_fraction)))
        out.loc[ordered[:n_discovery], "split"] = "discovery"
    return out


def main() -> None:
    a = args(); out = a.output / a.source; out.mkdir(parents=True, exist_ok=True)
    cache = load_cache(a.cache)
    if a.smoke or a.max_trials:
        n_keep = min(a.max_trials or 2000, len(cache["row_indices"]))
        cache = {k: (v[:n_keep] if hasattr(v, "shape") and len(v) == len(cache["row_indices"]) else v) for k, v in cache.items()}
    report = run_p0(a.cache, ROOT / "data/vam_data", out / "p0")
    meta = make_meta(cache)
    cache, meta = subset_cache(cache, meta, a.pilot_participants)
    meta = add_split(meta)
    q = probabilities(cache, a.source)
    q_for_train = q.mean(axis=1) if q.ndim == 3 else q
    labels = meta.target_label.to_numpy(int)
    discovery_mask = meta.split.eq("discovery").to_numpy()
    train_rows = []
    for seed in (a.seed_start, a.seed_start + 1, a.seed_start + 2):
        model, info = train_model(q_for_train[discovery_mask], labels[discovery_mask], seed=seed, epochs=a.epochs)
        path = out / "models" / f"task_seed_{seed}.pt"; save_model(model, info, path)
        train_rows.append(info)
    # Select the first seed by declaration; all seed results are retained.
    model = load_model(out / "models" / f"task_seed_{a.seed_start}.pt")
    rule = CausalStopRule(threshold=0.05, k_min=4, k_max=a.k_max, sustained=2, dt=0.01)
    discovery_meta = meta.loc[discovery_mask].reset_index(drop=True)
    discovery_q = q[discovery_mask]
    provisional = simulate(discovery_q, discovery_meta, model, rule, seed=a.seed_start + 100, repeats=max(1, min(2, a.repeats)), lam=0.0, t_nd=0.2, source=a.source)
    tnd = fit_tnd(discovery_meta, provisional)
    frames = []
    for name, lam in (("G0", 0.0), ("GH", 0.75)):
        frame = simulate(q, meta, model, rule, seed=a.seed_start + (101 if name == "G0" else 102), repeats=a.repeats, lam=lam, t_nd=tnd, source=a.source)
        frame = frame.merge(meta[["user_id", "row_index", "split"]], on=["user_id", "row_index"], how="left")
        frame["model"] = name; frames.append(frame); frame.to_csv(out / f"{name.lower()}_trial_level.csv.gz", index=False)
        caf(frame, "pred_rt", "model_correct", name).to_csv(out / f"{name.lower()}_caf.csv", index=False)
        delta(frame, "pred_rt", "model_correct", name).to_csv(out / f"{name.lower()}_delta.csv", index=False)
        history_metrics(frame).to_csv(out / f"{name.lower()}_history.csv", index=False)
        lag_metrics(frame, eval_split="validation").to_csv(out / f"{name.lower()}_lag1_5.csv", index=False)
        trial_repeat_inconsistency(frame).to_csv(out / f"{name.lower()}_repeat_inconsistency.csv", index=False)
    sim = pd.concat(frames, ignore_index=True)
    human = meta.copy(); human["user_id"] = human.user_id.astype(str)
    behavior_frames = [behavior_summary(human.assign(committed=True), "human", "human_rt", "human_correct")]
    for name in ("G0", "GH"):
        behavior_frames.append(behavior_summary(sim[sim.model == name], name, "pred_rt", "model_correct"))
    pd.concat(behavior_frames, ignore_index=True).to_csv(out / "behavior_summary.csv", index=False)
    scores = []
    for name in ("G0", "GH"):
        part = sim[sim.model == name]
        s = joint_score(human[human.split.eq("validation")], part[part.split.eq("validation")])
        s["model"] = name; scores.append(s)
        summaries(part, name, "pred_rt", "model_correct").to_csv(out / f"{name.lower()}_summaries.csv", index=False)
    score = pd.concat(scores, ignore_index=True); score.to_csv(out / "joint_scores_validation.csv", index=False)
    # Matched C0v2 replay on the same cached rows is a fixed external comparator.
    c0_path = ROOT / "artifacts/results/current/c0v2/baseline/data/c0v2_all_age_trial_level_predictions.csv"
    if c0_path.exists():
        c0 = pd.read_csv(c0_path, low_memory=False)
        c0["user_id"] = c0.user_id.astype(str); c0["row_index"] = c0.row_index.astype(int)
        hm = human.copy(); hm["user_id"] = hm.user_id.astype(str)
        joined = hm[hm.split.eq("validation")].merge(c0[["user_id", "row_index", "pred_rt", "model_correct", "crossed"]], on=["user_id", "row_index"], how="inner")
        if len(joined):
            summaries(joined, "C0v2", "pred_rt", "model_correct").to_csv(out / "c0v2_summaries.csv", index=False)
            caf(joined, "pred_rt", "model_correct", "C0v2").to_csv(out / "c0v2_caf.csv", index=False)
            delta(joined, "pred_rt", "model_correct", "C0v2").to_csv(out / "c0v2_delta.csv", index=False)
            c0_human = joined[["user_id", "row_index", "age_group", "target_label", "flanker_label", "human_correct", "human_rt", "congruency", "segment_key"]].copy()
            c0_score = joint_score(c0_human, joined.assign(committed=joined.crossed.astype(bool), pred_choice=-1), smoothing=1e-4)
            c0_score["model"] = "C0v2"; c0_score.to_csv(out / "c0v2_joint_scores.csv", index=False)
            (out / "c0v2_match_summary.json").write_text(json.dumps({"matched_rows": len(joined), "matched_participants": int(joined.user_id.nunique())}, indent=2), encoding="utf8")
            # Re-score G0/GH on exactly the same C0v2-overlap rows.
            common = joined[["user_id", "row_index"]].drop_duplicates()
            for name in ("G0", "GH"):
                mm = sim[sim.model == name].merge(common, on=["user_id", "row_index"], how="inner")
                ss = joint_score(c0_human, mm)
                ss["model"] = name; ss.to_csv(out / f"{name.lower()}_common_c0v2_joint_scores.csv", index=False)
    (out / "training_summary.json").write_text(json.dumps(train_rows, indent=2), encoding="utf-8")
    manifest = {"version": "sdnet_flanker_v001", "source": a.source, "cache": str(a.cache), "n_trials": len(meta),
                "n_participants": int(meta.user_id.nunique()), "repeats": a.repeats, "models": ["G0", "GH"],
                "training_seeds": [a.seed_start, a.seed_start + 1, a.seed_start + 2],
                "rule": {"threshold": rule.threshold, "k_min": rule.k_min, "k_max": rule.k_max, "sustained": rule.sustained, "dt": rule.dt},
                "t_nd_by_age": tnd, "p0_status": report["status"], "human_forward_inputs": "stimulus metadata only; no human choice/RT"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    manifest.update({"discovery_fraction": 0.70, "n_discovery": int((meta.split == "discovery").sum()), "n_validation": int((meta.split == "validation").sum()), "scored_split": "validation"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"output": str(out), "p0": report["status"], "n_trials": len(meta), "n_discovery": int(discovery_mask.sum()), "n_validation": int((~discovery_mask).sum()), "score_rows": len(score)}, indent=2))


if __name__ == "__main__":
    main()
