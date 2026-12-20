#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from build_global_vgg_evidence_cache import add_global_stimulus_keys  # noqa: E402
from project_paths import PROJECT_ROOT  # noqa: E402
from train_age_groups_efficient import DIRECTION_MAP  # noqa: E402

ANALYSIS_NAME = "representative_extreme_age_subset_5000"
OUT_DIR = PROJECT_ROOT / "artifacts/results/model/diagnostics/natural_layer_to_time_var_ww" / ANALYSIS_NAME
HUMAN_META = PROJECT_ROOT / "data/vam_data/metadata.csv"
HUMAN_GLOB = "data/vam_data/user*df.csv"
RT_BINS = ["q0-q10", "q10-q25", "q25-q50", "q50-q75", "q75-q90", "q90-q100"]
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build representative extreme-age 5000-trial subset with audit gate.")
    p.add_argument("--output-dir", default=str(OUT_DIR))
    p.add_argument("--n-trials-per-group", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260530)
    p.add_argument("--max-seeds", type=int, default=5)
    p.add_argument("--min-older-80-subjects", type=int, default=4)
    return p.parse_args()


def ensure_dirs(root: Path) -> None:
    for name in ["manifests", "audits", "evidence_cache", "fitting", "figures", "figures_publication", "summaries"]:
        (root / name).mkdir(parents=True, exist_ok=True)


def load_trials() -> pd.DataFrame:
    meta = pd.read_csv(HUMAN_META)
    meta["user_id"] = meta["user_id"].astype(str)
    frames: List[pd.DataFrame] = []
    gid = 0
    for path in sorted(PROJECT_ROOT.glob(HUMAN_GLOB)):
        df = pd.read_csv(path)
        if df.empty:
            continue
        df["subject_id"] = df["anon_id"].astype(str)
        df = df.merge(meta[["user_id", "binned_age"]], left_on="subject_id", right_on="user_id", how="left")
        df = df[df["binned_age"].isin(["20-29", "70-79", "80-89"])].copy()
        if df.empty:
            continue
        df["source_file"] = str(path)
        df["row_index"] = np.arange(len(df), dtype=np.int64)
        df["trial_id"] = np.arange(gid, gid + len(df), dtype=np.int64)
        gid += len(df)
        frames.append(df)
    if not frames:
        raise RuntimeError("No 20-29/70-89/80-89 human trials found.")
    df = pd.concat(frames, ignore_index=True)
    df["original_age_group"] = df["binned_age"].astype(str)
    df["human_rt"] = pd.to_numeric(df["response_time"], errors="coerce") / 1000.0
    df["human_response"] = df["response_direction"].astype(str)
    df["human_correct"] = df["response_direction"].astype(str).eq(df["target_direction"].astype(str))
    df["target_label"] = df["target_direction"].map(DIRECTION_MAP).astype("Int64")
    df["flanker_label"] = df["flanker_direction"].map(DIRECTION_MAP).astype("Int64")
    df = df.dropna(subset=["human_rt", "target_label", "flanker_label", "xpos", "ypos", "stimulus_layout"]).copy()
    df = df[df["human_rt"].between(0.15, 10.0)].copy()
    df["target_label"] = df["target_label"].astype(np.int64)
    df["flanker_label"] = df["flanker_label"].astype(np.int64)
    df["response_label"] = df["human_response"].map(DIRECTION_MAP).fillna(-1).astype(np.int64)
    df["congruency"] = (df["target_label"] != df["flanker_label"]).astype(np.int64)
    df = add_global_stimulus_keys(df)
    return df.reset_index(drop=True)


def choose_groups(df: pd.DataFrame, n_target: int, min_older_80_subjects: int) -> Tuple[pd.DataFrame, str, str]:
    n80 = int(df["original_age_group"].eq("80-89").sum())
    s80 = int(df.loc[df["original_age_group"].eq("80-89"), "subject_id"].nunique())
    out = df[df["original_age_group"].isin(["20-29", "80-89"])].copy()
    older_label = "older_80_89"
    note = "Used preferred older group 80-89."
    if n80 < n_target or s80 < min_older_80_subjects:
        out = df[df["original_age_group"].isin(["20-29", "70-79", "80-89"])].copy()
        older_label = "older_70_89"
        note = f"Fell back to older group 70-89 because 80-89 had {n80} trials and {s80} subjects."
    out["analysis_group"] = np.where(out["original_age_group"].eq("20-29"), "young_20_29", older_label)
    return out, older_label, note


def add_rt_bins(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["rt_bin"] = ""
    probs = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]
    for group, idx in out.groupby("analysis_group").groups.items():
        vals = out.loc[idx, "human_rt"].astype(float)
        edges = np.quantile(vals, probs)
        edges = np.maximum.accumulate(edges)
        if len(np.unique(edges)) < 3:
            out.loc[idx, "rt_bin"] = pd.cut(vals.rank(method="first"), len(RT_BINS), labels=RT_BINS).astype(str)
        else:
            edges[0] -= 1e-9
            edges[-1] += 1e-9
            out.loc[idx, "rt_bin"] = pd.cut(vals, bins=edges, labels=RT_BINS, include_lowest=True, duplicates="drop").astype(str)
    return out


def summary_rows(df: pd.DataFrame, source: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for group, part in df.groupby("analysis_group", sort=True):
        rt = part["human_rt"].to_numpy(float)
        row: Dict[str, Any] = {
            "source": source,
            "analysis_group": group,
            "n_trials": int(len(part)),
            "n_subjects": int(part["subject_id"].nunique()),
            "n_unique_stimuli": int(part["global_stimulus_key"].nunique()),
            "accuracy": float(part["human_correct"].mean()),
            "error_rate": float((~part["human_correct"].astype(bool)).mean()),
            "congruent_prop": float((part["congruency"] == 0).mean()),
            "incongruent_prop": float((part["congruency"] == 1).mean()),
            "mean_rt": float(np.mean(rt)),
            "median_rt": float(np.median(rt)),
            "q90_minus_q10": float(np.quantile(rt, 0.90) - np.quantile(rt, 0.10)),
            "q95_minus_median": float(np.quantile(rt, 0.95) - np.median(rt)),
            "original_age_group_breakdown": json.dumps(part["original_age_group"].value_counts().sort_index().to_dict(), ensure_ascii=False),
        }
        for qv in QUANTILES:
            row[f"q{int(qv * 100):02d}"] = float(np.quantile(rt, qv))
        rows.append(row)
    return pd.DataFrame(rows)


def allocate_counts(counts: pd.Series, n_target: int) -> pd.Series:
    raw = counts / counts.sum() * n_target
    base = np.floor(raw).astype(int)
    remainder = int(n_target - base.sum())
    if remainder > 0:
        order = (raw - base).sort_values(ascending=False).index[:remainder]
        base.loc[order] += 1
    return base.clip(upper=counts).astype(int)


def sample_group(part: pd.DataFrame, n_target: int, seed: int) -> Tuple[pd.DataFrame, List[str]]:
    rng = np.random.default_rng(seed)
    warnings: List[str] = []
    strata_cols = ["subject_id", "congruency", "human_correct", "rt_bin"]
    counts = part.groupby(strata_cols, dropna=False).size()
    alloc = allocate_counts(counts, min(n_target, len(part)))
    pieces: List[pd.DataFrame] = []
    for key, take in alloc.items():
        if take <= 0:
            continue
        if not isinstance(key, tuple):
            key = (key,)
        mask = np.ones(len(part), dtype=bool)
        for col, value in zip(strata_cols, key):
            mask &= part[col].eq(value).to_numpy()
        pool = part.loc[mask]
        if len(pool) < take:
            warnings.append(f"short_stratum:{key}:available={len(pool)}<requested={take}")
            take = len(pool)
        chosen_idx = rng.choice(pool.index.to_numpy(), size=take, replace=False)
        pieces.append(part.loc[chosen_idx])
    chosen = pd.concat(pieces, ignore_index=False) if pieces else part.iloc[[]].copy()
    if len(chosen) < n_target:
        remaining = part.drop(index=chosen.index, errors="ignore").copy()
        need = min(n_target - len(chosen), len(remaining))
        if need:
            subj_selected = chosen["subject_id"].value_counts()
            remaining["_selected_subject_count"] = remaining["subject_id"].map(subj_selected).fillna(0)
            remaining = remaining.sort_values(["_selected_subject_count", "subject_id", "human_rt"])
            fill_idx = remaining.head(need).index
            chosen = pd.concat([chosen, part.loc[fill_idx]], ignore_index=False)
        if len(chosen) < n_target:
            warnings.append(f"group_capacity_reached:{len(chosen)}<{n_target}")
    chosen = chosen.copy()
    chosen["sampling_stratum"] = (
        chosen["subject_id"].astype(str)
        + "|cong="
        + chosen["congruency"].astype(str)
        + "|correct="
        + chosen["human_correct"].astype(str)
        + "|rt="
        + chosen["rt_bin"].astype(str)
    )
    return chosen.sample(frac=1.0, random_state=seed), warnings


def distribution_distance(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    try:
        from scipy.stats import ks_2samp, wasserstein_distance

        return float(ks_2samp(a, b).statistic), float(wasserstein_distance(a, b))
    except Exception:
        grid = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 200)
        ca = np.searchsorted(np.sort(a), grid, side="right") / len(a)
        cb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
        return float(np.max(np.abs(ca - cb))), float(np.mean(np.abs(ca - cb)))


def audit_subset(full: pd.DataFrame, subset: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    full_s = summary_rows(full, "full").set_index("analysis_group")
    sub_s = summary_rows(subset, "subset").set_index("analysis_group")
    for group in sub_s.index:
        f = full_s.loc[group]
        s = sub_s.loc[group]
        rt_full = full.loc[full["analysis_group"].eq(group), "human_rt"].to_numpy(float)
        rt_sub = subset.loc[subset["analysis_group"].eq(group), "human_rt"].to_numpy(float)
        ks, wass = distribution_distance(rt_full, rt_sub)
        subject_cov = float(subset.loc[subset["analysis_group"].eq(group), "subject_id"].nunique() / max(full.loc[full["analysis_group"].eq(group), "subject_id"].nunique(), 1))
        row = {
            "analysis_group": group,
            "accuracy_diff": abs(float(s["accuracy"]) - float(f["accuracy"])),
            "mean_rt_diff": abs(float(s["mean_rt"]) - float(f["mean_rt"])),
            "median_rt_diff": abs(float(s["median_rt"]) - float(f["median_rt"])),
            "q90_q10_diff": abs(float(s["q90_minus_q10"]) - float(f["q90_minus_q10"])),
            "q95_median_diff": abs(float(s["q95_minus_median"]) - float(f["q95_minus_median"])),
            "congruent_prop_diff": abs(float(s["congruent_prop"]) - float(f["congruent_prop"])),
            "incongruent_prop_diff": abs(float(s["incongruent_prop"]) - float(f["incongruent_prop"])),
            "error_prop_diff": abs(float(s["error_rate"]) - float(f["error_rate"])),
            "subject_coverage": subject_cov,
            "subject_coverage_reasonable": bool(subject_cov >= 0.80 or subset.loc[subset["analysis_group"].eq(group), "subject_id"].nunique() >= 4),
            "rt_ks_distance": ks,
            "rt_wasserstein_distance": wass,
        }
        for qv in QUANTILES:
            name = f"q{int(qv * 100):02d}"
            row[f"{name}_diff"] = abs(float(s[name]) - float(f[name]))
        rows.append(row)
    return pd.DataFrame(rows)


def gate_from_audit(audit: pd.DataFrame) -> Tuple[bool, List[str], float]:
    limits = {
        "accuracy_diff": 0.03,
        "mean_rt_diff": 0.05,
        "median_rt_diff": 0.05,
        "q90_q10_diff": 0.07,
        "q95_median_diff": 0.07,
        "congruent_prop_diff": 0.05,
        "incongruent_prop_diff": 0.05,
        "error_prop_diff": 0.05,
    }
    reasons: List[str] = []
    score = 0.0
    for _, row in audit.iterrows():
        group = row["analysis_group"]
        for col, lim in limits.items():
            val = float(row[col])
            score += val / lim
            if val > lim:
                reasons.append(f"{group}:{col}={val:.4f}>{lim:.4f}")
        if not bool(row["subject_coverage_reasonable"]):
            reasons.append(f"{group}:subject_coverage_not_reasonable")
            score += 10.0
        score += float(row["rt_ks_distance"]) + float(row["rt_wasserstein_distance"])
    return not reasons, reasons, score


def write_manifests(root: Path, subset: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    subset = subset.reset_index(drop=True).copy()
    trial_cols = [
        "trial_id", "row_index", "subject_id", "original_age_group", "age_group", "analysis_group",
        "human_rt", "human_response", "response_label", "human_correct", "target_label", "flanker_label",
        "congruency", "rt_bin", "global_stimulus_key", "sampling_stratum", "canonical_stimulus_parameters",
        "xpos", "ypos", "stimulus_layout", "target_direction", "flanker_direction",
    ]
    subset[trial_cols].to_csv(root / "manifests/representative_subset_trial_manifest.csv", index=False)
    unique_keys = pd.Series(pd.unique(subset["global_stimulus_key"]), name="global_stimulus_key").reset_index()
    unique_keys = unique_keys.rename(columns={"index": "subset_stimulus_id"})
    mapped = subset.merge(unique_keys, on="global_stimulus_key", how="left")
    mapped[[
        "trial_id", "row_index", "subject_id", "original_age_group", "age_group", "analysis_group",
        "subset_stimulus_id", "global_stimulus_key", "human_rt", "human_response", "response_label",
        "human_correct", "target_label", "flanker_label", "congruency", "rt_bin", "sampling_stratum",
    ]].to_csv(root / "manifests/representative_subset_trial_to_stimulus_mapping.csv", index=False)
    first = mapped.groupby("subset_stimulus_id", sort=True).first().reset_index()
    counts = mapped.groupby("subset_stimulus_id").size().rename("n_trials_using_this_stimulus")
    groups = mapped.groupby("subset_stimulus_id")["analysis_group"].agg(lambda x: ",".join(sorted(set(map(str, x))))).rename("analysis_groups_using_this_stimulus")
    unique = first[[
        "subset_stimulus_id", "global_stimulus_key", "canonical_stimulus_parameters", "target_direction",
        "flanker_direction", "xpos", "ypos", "stimulus_layout", "target_label", "flanker_label", "congruency",
    ]].copy()
    unique = unique.rename(columns={"stimulus_layout": "layout"})
    unique["target_position"] = unique["xpos"].astype(str) + "," + unique["ypos"].astype(str)
    unique["stimulus_reconstruction_fields"] = unique["canonical_stimulus_parameters"]
    unique = unique.merge(counts, left_on="subset_stimulus_id", right_index=True, how="left")
    unique = unique.merge(groups, left_on="subset_stimulus_id", right_index=True, how="left")
    unique.to_csv(root / "manifests/representative_subset_unique_stimuli.csv", index=False)
    return unique, mapped


def main() -> None:
    args = parse_args()
    root = Path(args.output_dir)
    ensure_dirs(root)
    trials0 = load_trials()
    trials, older_label, group_note = choose_groups(trials0, args.n_trials_per_group, args.min_older_80_subjects)
    trials["age_group"] = trials["original_age_group"]
    trials = add_rt_bins(trials)

    best: Dict[str, Any] | None = None
    for i in range(args.max_seeds):
        seed = args.seed + i
        pieces: List[pd.DataFrame] = []
        warnings: List[str] = []
        for j, (group, part) in enumerate(trials.groupby("analysis_group", sort=True)):
            sampled, ww = sample_group(part, args.n_trials_per_group, seed + j)
            pieces.append(sampled)
            warnings.extend([f"{group}:{w}" for w in ww])
        subset = pd.concat(pieces, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        audit = audit_subset(trials, subset)
        passed, reasons, score = gate_from_audit(audit)
        record = {"seed": seed, "subset": subset, "audit": audit, "passed": passed, "reasons": reasons, "score": score, "warnings": warnings}
        if best is None or score < best["score"]:
            best = record
        if passed:
            best = record
            break
    assert best is not None

    subset = best["subset"]
    unique, mapped = write_manifests(root, subset)
    summary_rows(trials, "full").to_csv(root / "audits/full_group_behavior_summary.csv", index=False)
    summary_rows(subset, "subset").to_csv(root / "audits/subset_behavior_summary.csv", index=False)
    best["audit"].to_csv(root / "audits/subset_vs_full_representativeness_audit.csv", index=False)

    gate = {
        "analysis_name": ANALYSIS_NAME,
        "gate_passed": bool(best["passed"]),
        "best_seed": int(best["seed"]),
        "blocking_reasons": best["reasons"],
        "sampling_warnings": best["warnings"][:50],
        "older_group_used": older_label,
        "group_selection_note": group_note,
        "recommended_next_action": "Proceed to stimulus-level VGG evidence extraction." if best["passed"] else "Do not proceed; consider increasing n_trials or relaxing audit thresholds.",
    }
    (root / "audits/representativeness_gate.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False), encoding="utf-8")
    text = f"""# Representative Sampling Summary

Analysis name: `{ANALYSIS_NAME}`

This stage built a representative diagnostic subset. It preserves the observed human behavior distribution instead of forcing correct and error trials to be equal.

- young group: young_20_29
- older group used: {older_label}
- older group note: {group_note}
- requested trials per group: {args.n_trials_per_group}
- selected trials by group: {json.dumps(subset['analysis_group'].value_counts().sort_index().to_dict(), ensure_ascii=False)}
- selected unique stimuli: {len(unique)}
- best seed: {best['seed']}
- representativeness gate passed: {bool(best['passed'])}
- blocking reasons: {json.dumps(best['reasons'], ensure_ascii=False)}

All outputs are labeled as representative subset diagnostic / exploratory, not a full age-group conclusion.
"""
    (root / "summaries/representative_sampling_summary.md").write_text(text, encoding="utf-8")
    print(json.dumps({"gate_passed": bool(best["passed"]), "best_seed": int(best["seed"]), "older_group_used": older_label, "n_trials": subset["analysis_group"].value_counts().to_dict(), "n_unique_stimuli": int(len(unique))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
