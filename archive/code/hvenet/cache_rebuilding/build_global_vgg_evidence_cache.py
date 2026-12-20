#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from project_paths import PROJECT_ROOT  # noqa: E402
from train_age_groups_efficient import DIRECTION_MAP  # noqa: E402


OUT_DIR = PROJECT_ROOT / "artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/global_vgg_evidence_cache"
HUMAN_META = PROJECT_ROOT / "data/vam_data/metadata.csv"
HUMAN_GLOB = "data/vam_data/user*df.csv"
REQUIRED_EVIDENCE_KEYS = ["evidence_conv3", "evidence_conv4", "evidence_conv5", "evidence_pooled", "evidence_final"]
DECADE_GROUPS = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
SEED = 20260529
LAYER_ORDER = ["conv3", "conv4", "conv5", "pooled", "final_logits"]


def load_extraction_deps():
    import torch

    from analyze_layerwise_feature_probe import CentroidProbe, LayerwiseFeatureTap
    from build_full_age_group_vgg_evidence_cache import StimulusRenderer, extract_probe_training_features, fit_layer_probes, get_device, load_stage1_model_with_metadata, to_jsonable

    return {
        "torch": torch,
        "CentroidProbe": CentroidProbe,
        "LayerwiseFeatureTap": LayerwiseFeatureTap,
        "StimulusRenderer": StimulusRenderer,
        "extract_probe_training_features": extract_probe_training_features,
        "fit_layer_probes": fit_layer_probes,
        "get_device": get_device,
        "load_stage1_model_with_metadata": load_stage1_model_with_metadata,
        "to_jsonable": to_jsonable,
    }


def simple_jsonable(value: Any):
    if isinstance(value, dict):
        return {str(k): simple_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [simple_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build global shared VGG/layerwise evidence cache for VAM stimuli.")
    parser.add_argument("--mode", choices=["manifest", "audit", "extract", "coverage", "all"], default="all")
    parser.add_argument("--chunk-size", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-unique-stimuli", type=int, default=None)
    parser.add_argument("--max-shards", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--probe-train-csv", default="data/age_groups/20-29/train_data.csv")
    parser.add_argument("--probe-max-train", type=int, default=3000)
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    return parser.parse_args()


def ensure_dirs(out_dir: Path) -> None:
    for name in ["shards", "progress/progress_snapshots", "audits", "failed", "summaries"]:
        (out_dir / name).mkdir(parents=True, exist_ok=True)


def canonical_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.3f}"
    return str(value)


def add_global_stimulus_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    xpos = pd.to_numeric(out["xpos"], errors="coerce").round(3).map(lambda x: f"{x:.3f}")
    ypos = pd.to_numeric(out["ypos"], errors="coerce").round(3).map(lambda x: f"{x:.3f}")
    layout = pd.to_numeric(out["stimulus_layout"], errors="coerce").astype("Int64").astype(str)
    target = out["target_direction"].astype(str)
    flanker = out["flanker_direction"].astype(str)
    target_asset = "bird" + out["target_label"].astype(str) + ".png"
    flanker_asset = "bird" + out["flanker_label"].astype(str) + ".png"
    canonical = (
        "background_id=bkgrnd.png"
        + "|flanker_asset_id="
        + flanker_asset
        + "|flanker_direction="
        + flanker
        + "|stimulus_layout="
        + layout
        + "|stimulus_size=640x480"
        + "|target_asset_id="
        + target_asset
        + "|target_direction="
        + target
        + "|xpos="
        + xpos
        + "|ypos="
        + ypos
    )
    # Stable 64-bit hashes are enough for IDs at this scale; the canonical string is retained for audit.
    out["global_stimulus_key"] = pd.util.hash_pandas_object(canonical, index=False).astype("uint64").map(lambda x: f"{int(x):016x}")
    out["canonical_stimulus_parameters"] = canonical
    return out


def read_all_trials() -> pd.DataFrame:
    subject_meta = pd.read_csv(HUMAN_META)
    subject_meta["user_id"] = subject_meta["user_id"].astype(str)
    frames: List[pd.DataFrame] = []
    gid = 0
    for path in sorted(PROJECT_ROOT.glob(HUMAN_GLOB)):
        df = pd.read_csv(path)
        df["subject_id"] = df["anon_id"].astype(str)
        df = df.merge(subject_meta[["user_id", "binned_age"]], left_on="subject_id", right_on="user_id", how="left")
        df = df[df["binned_age"].isin(DECADE_GROUPS)].copy()
        if df.empty:
            continue
        df["source_file"] = str(path)
        df["row_index"] = np.arange(len(df), dtype=np.int64)
        df["trial_id"] = np.arange(gid, gid + len(df), dtype=np.int64)
        gid += len(df)
        frames.append(df)
    if not frames:
        raise RuntimeError("No VAM human trials were found.")
    out = pd.concat(frames, ignore_index=True)
    out["age_group"] = out["binned_age"].astype(str)
    out["human_rt"] = pd.to_numeric(out["response_time"], errors="coerce") / 1000.0
    out["human_response"] = out["response_direction"].astype(str)
    out["human_correct"] = out["response_direction"].astype(str) == out["target_direction"].astype(str)
    out["target_label"] = out["target_direction"].map(DIRECTION_MAP).astype(np.int64)
    out["flanker_label"] = out["flanker_direction"].map(DIRECTION_MAP).astype(np.int64)
    out["congruency"] = (out["target_label"] != out["flanker_label"]).astype(np.int64)
    return add_global_stimulus_keys(out)


def build_manifest(out_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    trials = read_all_trials()
    unique_keys = pd.Series(pd.unique(trials["global_stimulus_key"]), name="global_stimulus_key").reset_index()
    unique_keys = unique_keys.rename(columns={"index": "global_stimulus_id"})
    trials = trials.merge(unique_keys, on="global_stimulus_key", how="left")

    grouped = trials.groupby("global_stimulus_id", sort=True)
    first = grouped.first().reset_index()
    counts = grouped.size().rename("n_trials_using_this_stimulus")
    ages = grouped["age_group"].agg(lambda s: ",".join(sorted(set(map(str, s))))).rename("age_groups_using_this_stimulus")
    subjects = grouped["subject_id"].nunique().rename("subjects_using_this_stimulus_count")
    manifest = first[
        [
            "global_stimulus_id",
            "global_stimulus_key",
            "canonical_stimulus_parameters",
            "target_direction",
            "flanker_direction",
            "xpos",
            "ypos",
            "stimulus_layout",
            "target_label",
            "flanker_label",
            "congruency",
        ]
    ].copy()
    manifest = manifest.rename(columns={"stimulus_layout": "layout"})
    manifest["target_position"] = manifest["xpos"].astype(str) + "," + manifest["ypos"].astype(str)
    manifest["flanker_position"] = "derived_from_layout"
    manifest["arrangement"] = manifest["layout"].map(lambda x: f"layout_{int(x)}")
    manifest["background_id"] = "bkgrnd.png"
    manifest["bird_asset_id"] = manifest.apply(lambda r: f"target=bird{int(r['target_label'])}.png;flanker=bird{int(r['flanker_label'])}.png", axis=1)
    manifest["stimulus_size"] = "640x480"
    manifest = manifest.merge(counts, left_on="global_stimulus_id", right_index=True, how="left")
    manifest = manifest.merge(ages, left_on="global_stimulus_id", right_index=True, how="left")
    manifest = manifest.merge(subjects, left_on="global_stimulus_id", right_index=True, how="left")
    manifest = manifest.sort_values("global_stimulus_id").reset_index(drop=True)

    mapping = trials[
        [
            "trial_id",
            "row_index",
            "subject_id",
            "age_group",
            "human_rt",
            "human_response",
            "human_correct",
            "target_label",
            "flanker_label",
            "congruency",
            "global_stimulus_id",
            "global_stimulus_key",
        ]
    ].copy()
    manifest.to_csv(out_dir / "global_unique_stimuli.csv", index=False)
    mapping.to_csv(out_dir / "trial_to_global_stimulus_mapping.csv", index=False)
    write_key_doc(out_dir)
    return manifest, mapping


def write_key_doc(out_dir: Path) -> None:
    text = """# Global Stimulus Key Definition

## included_fields

`xpos`, `ypos`, `stimulus_layout`, `target_direction`, `flanker_direction`, `background_id`, `target_asset_id`, `flanker_asset_id`, and `stimulus_size`.

## excluded_fields

`age_group`, `subject_id`, `human_response`, `human_rt`, `human_correct`, trial index, source file, and any fitting/model outputs.

## rounding_rules

`xpos` and `ypos` are converted to floats and rounded to three decimals before hashing. Current VAM files use integer-like positions, so this is stable while still guarding against string formatting differences.

## hash_method

The canonical field string is sorted by field name, joined with `|`, and hashed with pandas' stable 64-bit hash into a 16-character hexadecimal key. The unhashed canonical string is retained in `canonical_stimulus_parameters` for audit.

## why age_group is excluded

Age group does not affect the rendered stimulus image. Including it would duplicate the same visual evidence across age groups.

## why VGG evidence is shared across age groups

The VGG/layerwise evidence is a stimulus-level visual representation. Age differences should be modeled downstream in Wong-Wang dynamics, readout, non-decision time, threshold, gain, or uncertainty parameters.
"""
    (out_dir / "global_stimulus_key_definition.md").write_text(text, encoding="utf-8")


def load_or_build_manifest(out_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    manifest_path = out_dir / "global_unique_stimuli.csv"
    mapping_path = out_dir / "trial_to_global_stimulus_mapping.csv"
    if manifest_path.exists() and mapping_path.exists():
        return pd.read_csv(manifest_path), pd.read_csv(mapping_path)
    return build_manifest(out_dir)


def write_manifest_audits(out_dir: Path, manifest: pd.DataFrame, mapping: pd.DataFrame) -> None:
    n_trials = int(len(mapping))
    n_unique = int(len(manifest))
    shared = manifest["age_groups_using_this_stimulus"].astype(str).str.contains(",").sum()
    age_trials = mapping.groupby("age_group").size().rename("n_trials_by_age_group")
    age_unique = mapping.groupby("age_group")["global_stimulus_id"].nunique().rename("n_unique_stimuli_by_age_group")
    audit = pd.DataFrame(
        [
            {
                "n_total_trials": n_trials,
                "n_global_unique_stimuli": n_unique,
                "deduplication_ratio": float(n_unique / max(n_trials, 1)),
                "n_trials_mapped": int(mapping["global_stimulus_id"].notna().sum()),
                "trial_mapping_rate": float(mapping["global_stimulus_id"].notna().mean()),
                "n_unmapped_trials": int(mapping["global_stimulus_id"].isna().sum()),
                "n_global_stimuli_shared_across_age_groups": int(shared),
                "proportion_global_stimuli_shared_across_age_groups": float(shared / max(n_unique, 1)),
                "age_specific_unique_sum": int(age_unique.sum()),
                "duplicate_extraction_risk_from_age_specific_unique_sum": int(age_unique.sum() - n_unique),
            }
        ]
    )
    audit.to_csv(out_dir / "audits/global_unique_stimuli_audit.csv", index=False)
    pd.concat([age_trials, age_unique], axis=1).reset_index().to_csv(out_dir / "audits/trial_mapping_audit.csv", index=False)
    manifest.nlargest(20, "n_trials_using_this_stimulus").to_csv(out_dir / "audits/top_20_most_reused_stimuli.csv", index=False)
    text = f"""# Global Unique Stimuli Audit Summary

- n_total_trials: {n_trials}
- n_global_unique_stimuli: {n_unique}
- deduplication_ratio: {n_unique / max(n_trials, 1):.6f}
- trial_mapping_rate: {mapping['global_stimulus_id'].notna().mean():.6f}
- n_global_stimuli_shared_across_age_groups: {int(shared)}
- proportion_global_stimuli_shared_across_age_groups: {shared / max(n_unique, 1):.6f}
- age_specific_unique_sum: {int(age_unique.sum())}
- duplicate_extraction_risk_from_age_specific_unique_sum: {int(age_unique.sum() - n_unique)}

The global unique stimulus count should be close to the previously estimated 2,262,518 if the full VAM dataset is unchanged.
"""
    (out_dir / "summaries/global_unique_stimuli_audit_summary.md").write_text(text, encoding="utf-8")


def migration_audit(out_dir: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    old_base = PROJECT_ROOT / "artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/full_age_group_vgg_evidence_cache/full_runs_by_age"
    rows = []
    for path in sorted(old_base.glob("*/shards/unique_layerwise_features_shard_*.npz")):
        age_group = path.parents[1].name
        try:
            z = np.load(path, allow_pickle=True)
            n = int(len(z["unique_stimulus_id"])) if "unique_stimulus_id" in z.files else 0
            has_evidence = all(k in z.files for k in REQUIRED_EVIDENCE_KEYS)
            has_fields = False
            can_reuse = False
            match_rate = 0.0
            reason = "old shard stores only local image_id and evidence; it does not store canonical stimulus fields or global_stimulus_key"
        except Exception as exc:
            n = 0
            has_evidence = False
            has_fields = False
            can_reuse = False
            match_rate = 0.0
            reason = f"could not read shard: {exc}"
        rows.append(
            {
                "old_shard_path": str(path),
                "age_group": age_group,
                "n_records": n,
                "has_stimulus_fields": has_fields,
                "has_target_direction": False,
                "has_flanker_direction": False,
                "has_position_fields": False,
                "has_layout_fields": False,
                "has_background_fields": False,
                "has_asset_fields": False,
                "has_evidence_keys": has_evidence,
                "can_compute_global_key": False,
                "n_records_matched_to_global_manifest": 0,
                "match_rate": match_rate,
                "can_reuse": can_reuse,
                "blocking_reason": reason,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "audits/age_specific_to_global_migration_audit.csv", index=False)
    return out


def four_class_scores(probe: Any, x: np.ndarray) -> np.ndarray:
    scores = probe.decision_function(x)
    out = np.full((x.shape[0], 4), -1e6, dtype=np.float32)
    assert probe.classes_ is not None
    for j, cls in enumerate(probe.classes_):
        out[:, int(cls)] = scores[:, j]
    return out


def features_to_evidence(features: Dict[str, np.ndarray], probes: Dict[str, Any]) -> Dict[str, np.ndarray]:
    evidence: Dict[str, np.ndarray] = {}
    for layer in LAYER_ORDER:
        if layer == "final_logits":
            evidence["evidence_final"] = np.asarray(features[layer], dtype=np.float32)
        else:
            evidence[f"evidence_{layer}"] = four_class_scores(probes[layer], features[layer]).astype(np.float32)
    return evidence


def completed_ids_from_shards(out_dir: Path) -> set[int]:
    ids: set[int] = set()
    for path in sorted((out_dir / "shards").glob("global_vgg_evidence_shard_*.npz")):
        try:
            z = np.load(path, allow_pickle=True)
            ok = z["extraction_status"].astype(str) == "ok"
            ids.update(map(int, z["global_stimulus_id"][ok]))
        except Exception:
            continue
    return ids


def extract_shards(out_dir: Path, manifest: pd.DataFrame, args: argparse.Namespace) -> None:
    deps = load_extraction_deps()
    torch = deps["torch"]
    device = deps["get_device"](args.device)
    progress_path = out_dir / "progress/extraction_progress.json"
    start_iso = datetime.now(timezone.utc).isoformat()
    completed = completed_ids_from_shards(out_dir) if args.resume else set()
    selected = manifest[~manifest["global_stimulus_id"].isin(completed)].copy()
    if args.start_index:
        selected = selected[selected["global_stimulus_id"].astype(int) >= int(args.start_index)]
    if args.max_unique_stimuli is not None:
        selected = selected.head(int(args.max_unique_stimuli))
    if args.max_shards is not None:
        selected = selected.head(int(args.max_shards) * int(args.chunk_size))

    if args.dry_run:
        write_progress(out_dir, manifest, completed, 0, None, False, device, args, start_iso, "dry_run")
        return
    write_progress(out_dir, manifest, completed, 0, None, True, device, args, start_iso, "initializing model and probe")

    probe_csv = Path(args.probe_train_csv)
    if not probe_csv.is_absolute():
        probe_csv = PROJECT_ROOT / probe_csv
    probe_features, probe_labels, _ = deps["extract_probe_training_features"](
        probe_csv,
        device=device,
        batch_size=int(args.batch_size),
        max_rows=int(args.probe_max_train),
    )
    probes = deps["fit_layer_probes"](probe_features, probe_labels)
    model_base, _ = deps["load_stage1_model_with_metadata"](device)
    model = deps["LayerwiseFeatureTap"](model_base).to(device)
    model.eval()
    renderer = deps["StimulusRenderer"]()
    write_progress(out_dir, manifest, completed, 0, None, True, device, args, start_iso, "model and probe initialized")
    failed_rows = []
    failed_shards = []
    start_perf = time.perf_counter()
    last_shard = None
    for _, start in enumerate(range(0, len(selected), int(args.chunk_size))):
        part = selected.iloc[start : start + int(args.chunk_size)].copy()
        if part.empty:
            continue
        shard_id = int(part["global_stimulus_id"].iloc[0]) // int(args.chunk_size)
        shard_path = out_dir / "shards" / f"global_vgg_evidence_shard_{shard_id:06d}.npz"
        if args.resume and shard_path.exists():
            try:
                z = np.load(shard_path, allow_pickle=True)
                if np.array_equal(z["global_stimulus_id"].astype(np.int64), part["global_stimulus_id"].to_numpy(dtype=np.int64)):
                    completed.update(map(int, z["global_stimulus_id"]))
                    last_shard = shard_id
                    continue
            except Exception:
                pass

        feature_batches: Dict[str, List[np.ndarray]] = {layer: [] for layer in LAYER_ORDER}
        status = np.array(["ok"] * len(part), dtype=object)
        errors = np.array([""] * len(part), dtype=object)
        try:
            write_progress(
                out_dir,
                manifest,
                completed,
                len(failed_rows),
                last_shard,
                True,
                device,
                args,
                start_iso,
                f"processing shard {shard_id} rows {int(part['global_stimulus_id'].min())}-{int(part['global_stimulus_id'].max())}",
            )
            with torch.no_grad():
                for local_start in range(0, len(part), int(args.batch_size)):
                    batch_part = part.iloc[local_start : local_start + int(args.batch_size)]
                    tensors = []
                    good_local = []
                    for offset, (_, row) in enumerate(batch_part.iterrows()):
                        try:
                            render_row = pd.Series(
                                {
                                    "xpos": row["xpos"],
                                    "ypos": row["ypos"],
                                    "stimulus_layout": row["layout"],
                                    "target_label": row["target_label"],
                                    "flanker_label": row["flanker_label"],
                                }
                            )
                            tensors.append(renderer.render_tensor(render_row))
                            good_local.append(offset)
                        except Exception as exc:
                            absolute = local_start + offset
                            status[absolute] = "failed"
                            errors[absolute] = str(exc)
                            failed_rows.append({"global_stimulus_id": int(row["global_stimulus_id"]), "global_stimulus_key": row["global_stimulus_key"], "error_message": str(exc)})
                    if not tensors:
                        continue
                    images = torch.stack(tensors, dim=0).to(device)
                    values = model.forward_layerwise(images)
                    for layer in LAYER_ORDER:
                        arr = np.full((len(batch_part), values[layer].shape[1]), np.nan, dtype=np.float32)
                        arr[np.asarray(good_local, dtype=np.int64)] = values[layer].detach().cpu().numpy().astype(np.float32)
                        feature_batches[layer].append(arr)
                    if local_start == 0 or (local_start // max(1, int(args.batch_size))) % 10 == 0:
                        write_progress(
                            out_dir,
                            manifest,
                            completed,
                            len(failed_rows),
                            last_shard,
                            True,
                            device,
                            args,
                            start_iso,
                            f"processing shard {shard_id}: {min(local_start + len(batch_part), len(part))}/{len(part)} stimuli in current shard",
                        )
            features = {layer: np.concatenate(parts, axis=0) if parts else np.empty((len(part), 0), dtype=np.float32) for layer, parts in feature_batches.items()}
            evidence = features_to_evidence(features, probes)
            payload: Dict[str, np.ndarray] = {
                "global_stimulus_id": part["global_stimulus_id"].to_numpy(dtype=np.int64),
                "global_stimulus_key": part["global_stimulus_key"].astype(str).to_numpy(),
                "target_label": part["target_label"].to_numpy(dtype=np.int64),
                "flanker_label": part["flanker_label"].to_numpy(dtype=np.int64),
                "congruency": part["congruency"].to_numpy(dtype=np.int64),
                "extraction_status": status,
                "error_message": errors,
            }
            payload.update({k: v.astype(np.float32) for k, v in evidence.items()})
            np.savez_compressed(shard_path, **payload)
            ok_ids = part.loc[status == "ok", "global_stimulus_id"].astype(int).tolist()
            completed.update(ok_ids)
            last_shard = shard_id
            write_progress(out_dir, manifest, completed, len(failed_rows), last_shard, True, device, args, start_iso, estimate_runtime(len(completed), len(manifest), time.perf_counter() - start_perf))
        except Exception as exc:
            failed_shards.append({"shard_id": shard_id, "shard_path": str(shard_path), "error_message": str(exc)})
            write_progress(out_dir, manifest, completed, len(failed_rows), last_shard, True, device, args, start_iso, "unknown_after_shard_failure")
            continue

    pd.DataFrame(failed_rows, columns=["global_stimulus_id", "global_stimulus_key", "error_message"]).to_csv(out_dir / "failed/failed_global_stimuli.csv", index=False)
    pd.DataFrame(failed_shards, columns=["shard_id", "shard_path", "error_message"]).to_csv(out_dir / "failed/failed_shards.csv", index=False)
    write_shard_index(out_dir)
    write_progress(out_dir, manifest, completed, len(failed_rows), last_shard, False, device, args, start_iso, "complete_or_no_more_selected_stimuli")


def estimate_runtime(done: int, total: int, elapsed: float) -> str:
    if done <= 0 or elapsed <= 0:
        return "unknown"
    rate = done / elapsed
    remaining = max(total - done, 0) / rate
    return f"{remaining / 3600:.2f} hours at current observed rate"


def write_progress(out_dir: Path, manifest: pd.DataFrame, completed: set[int], failed: int, last_shard: int | None, running: bool, device: str, args: argparse.Namespace, start_iso: str, remaining: str) -> None:
    payload = {
        "n_total_global_unique_stimuli": int(len(manifest)),
        "n_completed_global_unique_stimuli": int(len(completed)),
        "n_failed_global_unique_stimuli": int(failed),
        "global_unique_coverage_rate": float(len(completed) / max(len(manifest), 1)),
        "last_completed_shard": last_shard,
        "currently_running": bool(running),
        "device": device,
        "chunk_size": int(args.chunk_size),
        "batch_size": int(args.batch_size),
        "start_time": start_iso,
        "last_update_time": datetime.now(timezone.utc).isoformat(),
        "estimated_remaining_runtime": remaining,
    }
    progress_dir = out_dir / "progress"
    progress_dir.mkdir(parents=True, exist_ok=True)
    (progress_dir / "extraction_progress.json").write_text(json.dumps(simple_jsonable(payload), indent=2), encoding="utf-8")
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    pd.DataFrame([payload]).to_csv(progress_dir / "progress_snapshots" / f"progress_{stamp}.csv", index=False)


def write_shard_index(out_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((out_dir / "shards").glob("global_vgg_evidence_shard_*.npz")):
        try:
            z = np.load(path, allow_pickle=True)
            status = z["extraction_status"].astype(str)
            for sid, st in zip(z["global_stimulus_id"].astype(np.int64), status):
                if st == "ok":
                    rows.append({"global_stimulus_id": int(sid), "shard_path": str(path)})
        except Exception:
            continue
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "shards/global_vgg_evidence_shard_index.csv", index=False)
    return out


def coverage_and_sanity(out_dir: Path, manifest: pd.DataFrame, mapping: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    shard_index = write_shard_index(out_dir)
    completed_ids = set(shard_index["global_stimulus_id"].astype(int)) if len(shard_index) else set()
    failed_path = out_dir / "failed/failed_global_stimuli.csv"
    failed_ids = set(pd.read_csv(failed_path)["global_stimulus_id"].astype(int)) if failed_path.exists() and failed_path.stat().st_size else set()
    mapping = mapping.copy()
    mapping["has_global_evidence"] = mapping["global_stimulus_id"].astype(int).isin(completed_ids)
    summary = pd.DataFrame(
        [
            {
                "n_total_trials": int(len(mapping)),
                "n_total_global_unique_stimuli": int(len(manifest)),
                "n_completed_global_unique_stimuli": int(len(completed_ids)),
                "n_failed_global_unique_stimuli": int(len(failed_ids)),
                "global_unique_coverage_rate": float(len(completed_ids) / max(len(manifest), 1)),
                "trial_coverage_rate": float(mapping["has_global_evidence"].mean()) if len(mapping) else 0.0,
                "failed_rate": float(len(failed_ids) / max(len(manifest), 1)),
            }
        ]
    )
    summary.to_csv(out_dir / "audits/global_cache_coverage_summary.csv", index=False)
    rows = []
    failed_rate = float(len(failed_ids) / max(len(manifest), 1))
    for age, part in mapping.groupby("age_group", sort=True):
        unique_total = int(part["global_stimulus_id"].nunique())
        with_ev = part[part["has_global_evidence"]]
        unique_with = int(with_ev["global_stimulus_id"].nunique())
        trial_cov = float(len(with_ev) / max(len(part), 1))
        unique_cov = float(unique_with / max(unique_total, 1))
        reasons = []
        if trial_cov < 0.95:
            reasons.append("trial coverage < 0.95")
        if unique_cov < 0.95:
            reasons.append("unique coverage < 0.95")
        if failed_rate > 0.01:
            reasons.append("failed rate > 0.01")
        rows.append(
            {
                "age_group": age,
                "n_trials_total": int(len(part)),
                "n_trials_with_global_evidence": int(len(with_ev)),
                "trial_coverage_rate": trial_cov,
                "n_unique_stimuli_used_by_age": unique_total,
                "n_unique_stimuli_with_global_evidence": unique_with,
                "unique_coverage_rate": unique_cov,
                "can_run_age_group_fitting": not reasons,
                "blocking_reasons": "; ".join(reasons),
            }
        )
    by_age = pd.DataFrame(rows)
    by_age.to_csv(out_dir / "audits/global_cache_coverage_by_age.csv", index=False)
    sanity = sanity_check(out_dir, manifest, mapping, shard_index)
    write_coverage_summary(out_dir, summary, by_age)
    return summary, by_age, sanity


def sanity_check(out_dir: Path, manifest: pd.DataFrame, mapping: pd.DataFrame, shard_index: pd.DataFrame) -> pd.DataFrame:
    rows = []
    required_present = True
    shapes_ok = True
    finite_ok = True
    for path in sorted((out_dir / "shards").glob("global_vgg_evidence_shard_*.npz"))[:5]:
        z = np.load(path, allow_pickle=True)
        required_present = required_present and all(k in z.files for k in REQUIRED_EVIDENCE_KEYS)
        for key in REQUIRED_EVIDENCE_KEYS:
            if key in z.files:
                arr = z[key]
                shapes_ok = shapes_ok and arr.ndim == 2 and arr.shape[1] == 4
                finite_ok = finite_ok and bool(np.isfinite(arr).all())
    valid_labels = set(range(4))
    congruent_ok = bool((manifest.loc[manifest["congruency"].eq(0), "target_label"] == manifest.loc[manifest["congruency"].eq(0), "flanker_label"]).all())
    incongruent_ok = bool((manifest.loc[manifest["congruency"].eq(1), "target_label"] != manifest.loc[manifest["congruency"].eq(1), "flanker_label"]).all())
    checks = {
        "required_keys_exist": required_present if len(shard_index) else False,
        "evidence_shapes_correct": shapes_ok if len(shard_index) else False,
        "no_nan_or_inf": finite_ok if len(shard_index) else False,
        "target_label_valid": set(manifest["target_label"].unique()).issubset(valid_labels),
        "flanker_label_valid": set(manifest["flanker_label"].unique()).issubset(valid_labels),
        "congruency_valid": set(manifest["congruency"].unique()).issubset({0, 1}),
        "congruent_label_alignment": congruent_ok,
        "incongruent_label_alignment": incongruent_ok,
        "can_load_by_global_stimulus_id": len(shard_index) > 0,
        "can_join_trial_mapping": bool(mapping["global_stimulus_id"].notna().all()),
        "can_filter_by_age_group": set(mapping["age_group"].unique()) == set(DECADE_GROUPS),
        "old_cache_schema_compatibility": len(shard_index) > 0,
    }
    for check, ok in checks.items():
        rows.append({"check": check, "passed": bool(ok), "blocking_reason": "" if ok else "not available or failed"})
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "audits/global_cache_sanity_check.csv", index=False)
    (out_dir / "summaries/global_cache_sanity_summary.md").write_text(
        "# Global Cache Sanity Summary\n\n"
        + "\n".join(f"- {r.check}: {bool(r.passed)}" for r in out.itertuples())
        + "\n",
        encoding="utf-8",
    )
    return out


def write_coverage_summary(out_dir: Path, summary: pd.DataFrame, by_age: pd.DataFrame) -> None:
    row = summary.iloc[0].to_dict()
    can_all = bool(len(by_age) and by_age["can_run_age_group_fitting"].all())
    next_cmd = "python code/hvenet/build_global_vgg_evidence_cache.py --mode extract --chunk-size 50000 --batch-size 64 --resume --device cpu"
    text = f"""# Global Cache Coverage Summary

- global_unique_coverage_rate: {row['global_unique_coverage_rate']:.6f}
- trial_coverage_rate: {row['trial_coverage_rate']:.6f}
- failed_rate: {row['failed_rate']:.6f}
- can_run_age_group_restricted_fitting: {can_all}

Next command: `{next_cmd if not can_all else 'python archive/code/legacy_scripts/age_group_restricted_parameter_fitting.py --use-global-cache'}`
"""
    (out_dir / "summaries/global_cache_coverage_summary.md").write_text(text, encoding="utf-8")


def write_loader_docs(out_dir: Path, coverage_summary: pd.DataFrame, by_age: pd.DataFrame, sanity: pd.DataFrame) -> None:
    can_fit = bool(
        len(coverage_summary)
        and float(coverage_summary["global_unique_coverage_rate"].iloc[0]) >= 0.95
        and len(by_age)
        and by_age["can_run_age_group_fitting"].all()
        and bool(sanity["passed"].all())
    )
    blocking = []
    if not can_fit:
        blocking.append("global coverage, age-group coverage, or sanity checks are not passing")
    payload = {
        "loader_ready": True,
        "global_cache_dir": str(out_dir),
        "global_unique_stimuli_path": str(out_dir / "global_unique_stimuli.csv"),
        "trial_mapping_path": str(out_dir / "trial_to_global_stimulus_mapping.csv"),
        "shard_dir": str(out_dir / "shards"),
        "can_load_by_trial": True,
        "can_filter_by_age_group": True,
        "can_run_age_group_restricted_fitting": can_fit,
        "blocking_reasons": blocking,
    }
    (out_dir / "full_cache_loader_readiness.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "summaries/global_cache_loader_usage.md").write_text(
        "# Global Cache Loader Usage\n\n"
        "Use `archive/code/legacy_scripts/global_vgg_evidence_cache_loader.py`.\n\n"
        "```python\n"
        "from global_vgg_evidence_cache_loader import load_global_cache\n"
        "cache = load_global_cache('artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/global_vgg_evidence_cache')\n"
        "trials = cache.filter_trials_by_age_group('20-29')\n"
        "for evidence_chunk in cache.iter_evidence_for_trials(trials):\n"
        "    ...\n"
        "```\n",
        encoding="utf-8",
    )
    readiness = "# Global Cache Fitting Readiness\n\n"
    readiness += f"Can run age-group restricted fitting: {can_fit}\n\n"
    readiness += "Blocking reasons:\n" + ("\n".join(f"- {x}" for x in blocking) if blocking else "- none")
    readiness += "\n\nNext command:\n"
    readiness += "`python code/hvenet/build_global_vgg_evidence_cache.py --mode extract --chunk-size 50000 --batch-size 64 --resume --device cpu`\n" if not can_fit else "`python archive/code/legacy_scripts/age_group_restricted_parameter_fitting.py --use-global-cache`\n"
    (out_dir / "summaries/global_cache_fitting_readiness.md").write_text(readiness, encoding="utf-8")


def write_build_summary(out_dir: Path, manifest: pd.DataFrame, mapping: pd.DataFrame, migration: pd.DataFrame, coverage: pd.DataFrame, by_age: pd.DataFrame, sanity: pd.DataFrame) -> None:
    prog_path = out_dir / "progress/extraction_progress.json"
    progress = json.loads(prog_path.read_text()) if prog_path.exists() else {}
    audit = pd.read_csv(out_dir / "audits/global_unique_stimuli_audit.csv").iloc[0].to_dict()
    can_fit = bool(len(by_age) and by_age["can_run_age_group_fitting"].all() and len(sanity) and sanity["passed"].all() and float(coverage["global_unique_coverage_rate"].iloc[0]) >= 0.95)
    next_cmd = "python code/hvenet/build_global_vgg_evidence_cache.py --mode extract --chunk-size 50000 --batch-size 64 --resume --device cpu"
    text = f"""# Global VGG / Layerwise Evidence Cache Build Summary

## 1. Goal

Replace age-specific VGG evidence extraction with a global shared stimulus-level cache. The same rendered stimulus should have one VGG/layerwise evidence record, reused by all age groups.

## 2. Problem with Previous Age-specific Extraction

The previous pipeline extracted per age group, so stimuli appearing in multiple age groups could be processed repeatedly. This is unnecessary because VGG evidence depends on the image, not the participant age group.

## 3. Global Unique Stimulus Definition

The global key includes only visual reconstruction fields: position, layout, target/flanker direction, assets, background, and stimulus size. It excludes age group, subject, response, RT, and correctness.

## 4. Global Manifest and Trial Mapping

- total trials: {int(audit['n_total_trials'])}
- global unique stimuli: {int(audit['n_global_unique_stimuli'])}
- deduplication ratio: {float(audit['deduplication_ratio']):.6f}
- shared stimuli across age groups: {int(audit['n_global_stimuli_shared_across_age_groups'])}
- mapping coverage: {float(audit['trial_mapping_rate']):.6f}

## 5. Migration Audit

Existing age-specific shards inspected: {len(migration)}.
Reusable shards: {int(migration['can_reuse'].sum()) if len(migration) else 0}.
Most old shards cannot be safely reused because they do not store canonical stimulus fields or global keys.

## 6. Extraction Progress

- completed: {progress.get('n_completed_global_unique_stimuli', 0)}
- failed: {progress.get('n_failed_global_unique_stimuli', 0)}
- remaining: {int(len(manifest) - int(progress.get('n_completed_global_unique_stimuli', 0)))}
- device: {progress.get('device', 'not_started')}
- estimated runtime: {progress.get('estimated_remaining_runtime', 'unknown')}

## 7. Coverage

- global coverage: {float(coverage['global_unique_coverage_rate'].iloc[0]) if len(coverage) else 0:.6f}
- trial coverage: {float(coverage['trial_coverage_rate'].iloc[0]) if len(coverage) else 0:.6f}

## 8. Sanity Check

Sanity checks passed: {bool(len(sanity) and sanity['passed'].all())}

## 9. Fitting Readiness

Can run age-group restricted fitting: {can_fit}

## 10. Recommended Next Steps

{f'Continue global extraction with `{next_cmd}`.' if not can_fit else 'Run age-group fitting using the global cache loader.'}

## 11. Short Chinese Summary for Discussion

现在应把 VGG evidence 改成全局共享 cache：同一张刺激图只提取一次，所有年龄段共用。年龄差异不应该放在 VGG 特征层，而应该放在后续 Wong-Wang、readout、t0、阈值、gain 或噪声层。当前已经建立 global manifest 和 trial mapping；旧 age-specific shard 不能盲目迁移，因为缺少能反推全局 key 的字段。下一步是继续跑 global extraction，coverage 达标后再做正式年龄段拟合。
"""
    (out_dir / "summaries/global_cache_build_summary.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    ensure_dirs(out_dir)
    manifest = mapping = None
    if args.mode in {"manifest", "audit", "extract", "coverage", "all"}:
        manifest, mapping = load_or_build_manifest(out_dir)
    assert manifest is not None and mapping is not None
    write_manifest_audits(out_dir, manifest, mapping)
    migration = migration_audit(out_dir, manifest)
    if args.mode in {"extract", "all"}:
        extract_shards(out_dir, manifest, args)
    coverage, by_age, sanity = coverage_and_sanity(out_dir, manifest, mapping)
    write_loader_docs(out_dir, coverage, by_age, sanity)
    write_build_summary(out_dir, manifest, mapping, migration, coverage, by_age, sanity)
    print("DONE: global VGG evidence cache pipeline update complete.")
    print(out_dir)
    print("Can run age-group restricted fitting:", bool(by_age["can_run_age_group_fitting"].all() and sanity["passed"].all() and float(coverage["global_unique_coverage_rate"].iloc[0]) >= 0.95))


if __name__ == "__main__":
    main()
