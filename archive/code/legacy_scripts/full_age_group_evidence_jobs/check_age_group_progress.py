#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/full_age_group_vgg_evidence_cache/full_runs_by_age"
OUT_DIR = ROOT / "artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/full_age_group_vgg_evidence_cache"
AGE_GROUPS = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
REQUIRED_KEYS = ["evidence_conv3", "evidence_conv4", "evidence_conv5", "evidence_pooled", "evidence_final"]


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _rate(value: object) -> float:
    try:
        out = float(value)
    except Exception:
        return 0.0
    if math.isnan(out):
        return 0.0
    return out


def _status(row: dict) -> str:
    unique_cov = _rate(row["unique_coverage_rate"])
    trial_cov = _rate(row["trial_coverage_rate"])
    failed = int(row["failed_unique_stimuli"])
    if bool(row["can_run_age_group_restricted_fitting"]) or (unique_cov >= 0.95 and trial_cov >= 0.95 and failed <= max(1, int(row["n_completed_unique_stimuli"]) * 0.01)):
        return "coverage_passed"
    if row["exists"] and (int(row["n_shards"]) > 0 or int(row["n_completed_unique_stimuli"]) > 0):
        return "in_progress"
    if failed > 0 and unique_cov == 0 and trial_cov == 0:
        return "failed"
    return "not_started"


def _next_command(age: str, device: str = "cpu") -> str:
    return f"code/scripts/full_age_group_evidence_jobs/run_age_group_full_extraction.sh {age} {device}"


def _blocking(row: dict) -> str:
    reasons = []
    if _rate(row["trial_coverage_rate"]) < 0.95:
        reasons.append("trial coverage < 0.95")
    if _rate(row["unique_coverage_rate"]) < 0.95:
        reasons.append("unique coverage < 0.95")
    if int(row["failed_unique_stimuli"]) > max(1, int(row["n_completed_unique_stimuli"]) * 0.01):
        reasons.append("failed unique rate > 0.01")
    if not bool(row["required_evidence_keys_exist"]):
        reasons.append("required evidence keys not confirmed")
    if not bool(row["required_metadata_fields_exist"]):
        reasons.append("required metadata fields not confirmed")
    return "; ".join(reasons) if reasons else ""


def _check_cache_schema(cache_path: Path, metadata_path: Path) -> tuple[bool, bool]:
    keys_ok = False
    meta_ok = False
    if cache_path.exists():
        try:
            import numpy as np

            with np.load(cache_path, allow_pickle=True) as z:
                keys_ok = all(k in z.files for k in REQUIRED_KEYS)
        except Exception:
            keys_ok = False
    if metadata_path.exists():
        try:
            cols = set(pd.read_csv(metadata_path, nrows=5).columns)
            required = {
                "human_rt",
                "human_correct",
                "age_group",
                "target_label",
                "flanker_label",
                "human_response",
                "user_id",
                "global_trial_id",
            }
            meta_ok = required.issubset(cols)
        except Exception:
            meta_ok = False
    return keys_ok, meta_ok


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for age in AGE_GROUPS:
        out_dir = BASE / age
        progress_path = out_dir / "extraction_progress.json"
        coverage_path = out_dir / "full_age_group_evidence_coverage_by_age.csv"
        readiness_path = out_dir / "age_group_fitting_readiness.json"
        cache_path = out_dir / "full_age_group_layerwise_evidence.npz"
        metadata_path = out_dir / "full_age_group_layerwise_evidence_metadata.csv"
        shard_dir = out_dir / "shards"
        progress = _read_json(progress_path)
        readiness = _read_json(readiness_path)
        keys_ok, meta_ok = _check_cache_schema(cache_path, metadata_path)
        row = {
            "age_group": age,
            "output_dir": str(out_dir),
            "exists": out_dir.exists(),
            "n_completed_shards": len(list(shard_dir.glob("unique_layerwise_features_shard_*.npz"))) if shard_dir.exists() else 0,
            "n_completed_unique_stimuli": int(progress.get("completed_unique_stimuli", 0)),
            "n_total_unique_stimuli": int(progress.get("total_unique_stimuli", 0)),
            "failed_unique_stimuli": int(progress.get("failed_unique_stimuli", 0)),
            "trial_coverage_rate": float("nan"),
            "unique_coverage_rate": float("nan"),
            "n_trials_total": 0,
            "n_trials_with_evidence": 0,
            "failed_shards": 0,
            "required_evidence_keys_exist": keys_ok,
            "required_metadata_fields_exist": meta_ok,
            "can_use_for_age_group_fitting": False,
            "can_run_age_group_restricted_fitting": bool(readiness.get("can_run_age_group_restricted_fitting", False)),
        }
        if coverage_path.exists():
            cov = pd.read_csv(coverage_path)
            if len(cov):
                first = cov.iloc[0]
                row["trial_coverage_rate"] = float(cov["trial_coverage_rate"].iloc[0])
                row["unique_coverage_rate"] = float(cov["unique_coverage_rate"].iloc[0])
                row["n_trials_total"] = int(first.get("n_trials", first.get("n_trials_total", 0)))
                row["n_trials_with_evidence"] = int(first.get("n_trials_with_evidence", 0))
                row["can_use_for_age_group_fitting"] = bool(cov["can_use_for_age_group_fitting"].iloc[0])
        row["n_shards"] = row["n_completed_shards"]
        row["completed_unique_stimuli"] = row["n_completed_unique_stimuli"]
        row["total_unique_stimuli_in_last_run"] = row["n_total_unique_stimuli"]
        row["current_status"] = _status(row)
        row["next_required_action"] = "none" if row["current_status"] == "coverage_passed" else _next_command(age)
        row["can_run_fitting_for_this_age_group"] = bool(row["can_run_age_group_restricted_fitting"])
        row["blocking_reasons"] = _blocking(row)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "current_age_group_progress.csv", index=False)
    snap_dir = OUT_DIR / "progress_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    df.to_csv(snap_dir / f"progress_{stamp}.csv", index=False)

    coverage = df.rename(
        columns={
            "n_completed_unique_stimuli": "n_unique_stimuli_with_evidence",
            "n_total_unique_stimuli": "n_unique_stimuli_total",
        }
    ).copy()
    coverage["failed_unique_rate"] = coverage.apply(
        lambda r: float(r["failed_unique_stimuli"]) / max(1, float(r["n_unique_stimuli_total"])),
        axis=1,
    )
    coverage["n_failed_unique_stimuli"] = coverage["failed_unique_stimuli"]
    coverage["n_failed_shards"] = coverage["failed_shards"]
    coverage["can_run_age_group_fitting"] = coverage["can_run_fitting_for_this_age_group"]
    coverage[[
        "age_group",
        "n_trials_total",
        "n_trials_with_evidence",
        "trial_coverage_rate",
        "n_unique_stimuli_total",
        "n_unique_stimuli_with_evidence",
        "unique_coverage_rate",
        "n_failed_unique_stimuli",
        "failed_unique_rate",
        "n_failed_shards",
        "can_run_age_group_fitting",
        "blocking_reasons",
    ]].to_csv(OUT_DIR / "coverage_by_age_group.csv", index=False)

    all_ready = bool(df["can_run_fitting_for_this_age_group"].all())
    readiness = {
        "loader_ready": all_ready,
        "trial_level_npz_available": all_ready,
        "sharded_unique_feature_loader_available": bool((BASE / "20-29" / "shards").exists()),
        "metadata_path": str(OUT_DIR / "full_age_group_layerwise_evidence_metadata.csv"),
        "feature_path_or_shard_dir": str(BASE),
        "can_run_age_group_restricted_fitting": all_ready,
        "blocking_reasons": [] if all_ready else ["coverage gates are not met for every age group"],
    }
    (OUT_DIR / "full_cache_loader_readiness.json").write_text(json.dumps(readiness, indent=2), encoding="utf-8")

    sanity = df[[
        "age_group",
        "n_trials_total",
        "n_trials_with_evidence",
        "n_total_unique_stimuli",
        "n_completed_unique_stimuli",
        "required_evidence_keys_exist",
        "required_metadata_fields_exist",
        "current_status",
        "blocking_reasons",
    ]].copy()
    sanity["nan_or_inf_in_evidence"] = "not_checked_until_full_cache_ready"
    sanity["congruency_consistency"] = "not_checked_until_full_cache_ready"
    sanity["loader_compatibility"] = sanity["required_evidence_keys_exist"] & sanity["required_metadata_fields_exist"]
    sanity.to_csv(OUT_DIR / "full_age_group_evidence_sanity_check.csv", index=False)

    completed = df.loc[df["current_status"].eq("coverage_passed"), "age_group"].tolist()
    in_progress = df.loc[df["current_status"].eq("in_progress"), "age_group"].tolist()
    not_started = df.loc[df["current_status"].eq("not_started"), "age_group"].tolist()
    failed = df.loc[df["current_status"].eq("failed"), "age_group"].tolist()
    next_rows = df[~df["current_status"].eq("coverage_passed")]
    next_cmd = str(next_rows["next_required_action"].iloc[0]) if len(next_rows) else "none"
    summary_lines = [
        "# Current Age-group Progress",
        "",
        "| age_group | n_completed_shards | n_completed_unique_stimuli | n_total_unique_stimuli | unique_coverage_rate | n_trials_total | n_trials_with_evidence | trial_coverage_rate | failed_shards | failed_unique_stimuli | current_status | next_required_action | can_run_fitting_for_this_age_group | blocking_reasons |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        summary_lines.append(
            f"| {r['age_group']} | {int(r['n_completed_shards'])} | {int(r['n_completed_unique_stimuli'])} | {int(r['n_total_unique_stimuli'])} | {_rate(r['unique_coverage_rate']):.6f} | {int(r['n_trials_total'])} | {int(r['n_trials_with_evidence'])} | {_rate(r['trial_coverage_rate']):.6f} | {int(r['failed_shards'])} | {int(r['failed_unique_stimuli'])} | {r['current_status']} | `{r['next_required_action']}` | {bool(r['can_run_fitting_for_this_age_group'])} | {r['blocking_reasons']} |"
        )
    summary_lines.extend(
        [
            "",
            f"completed_age_groups: {completed}",
            f"in_progress_age_groups: {in_progress}",
            f"not_started_age_groups: {not_started}",
            f"failed_age_groups: {failed}",
            "coverage_by_age_group: "
            + ", ".join(f"{r.age_group}=trial {_rate(r.trial_coverage_rate):.6f}, unique {_rate(r.unique_coverage_rate):.6f}" for r in df.itertuples()),
            "estimated_remaining_runtime: not estimated; full extraction is running or pending as a long background job",
            f"next_command_to_run: `{next_cmd}`",
        ]
    )
    (OUT_DIR / "current_age_group_progress_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    (OUT_DIR / "coverage_by_age_group_summary.md").write_text(
        "# Coverage By Age Group\n\n"
        + "\n".join(
            f"- {r.age_group}: trial {_rate(r.trial_coverage_rate):.6f}, unique {_rate(r.unique_coverage_rate):.6f}, failed unique {int(r.failed_unique_stimuli)}, can fit {bool(r.can_run_fitting_for_this_age_group)}, blocking: {r.blocking_reasons}"
            for r in df.itertuples()
        )
        + f"\n\nCan run age-group restricted fitting: {all_ready}\nNext command: `{next_cmd}`\n",
        encoding="utf-8",
    )
    (OUT_DIR / "full_age_group_evidence_sanity_summary.md").write_text(
        "# Full Age-group Evidence Sanity Summary\n\n"
        f"Can run age-group restricted fitting: {all_ready}\n\n"
        "Full cache sanity checks are blocked until coverage reaches threshold for every age group. Current checks confirm only file/schema presence where caches exist.\n",
        encoding="utf-8",
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
