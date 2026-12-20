#!/usr/bin/env python3
"""Move legacy result bundles into the human-facing results layout.

The migration is deliberately explicit: every legacy top-level directory has one
destination, and a file-level manifest is written after the move.  Run without
``--apply`` to validate the mapping without changing the filesystem.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = PROJECT_ROOT / "artifacts" / "results"
ALLOWED_TOP_DIRS = {"archive", "catalog", "current", "human", "model", "serial"}


TOP_DIR_MAP = {
    "age_groups": "archive/legacy/age_groups/raw",
    "age_groups_full_matched_compare": "archive/legacy/age_groups/full_matched",
    "age_groups_interim": "archive/legacy/age_groups/interim",
    "age_groups_response_supervision_frozen": "archive/legacy/response_supervision/frozen",
    "age_groups_response_supervision_interim": "archive/legacy/response_supervision/interim",
    "all_age_groups_20260806": "current/all_age",
    "c0_canonical_h1_h6_audit_20260813": "archive/baselines/c0_h1_h6",
    "c0_canonical_identity_gate_20260813": "archive/baselines/c0_identity_gate_v1",
    "c0_canonical_identity_gate_20260813_v2": "archive/baselines/c0_identity_gate_v2",
    "c0v2_canonical_h1_h6_audit_20260814": "archive/baselines/c0v2_h1_h6_v1",
    "c0v2_canonical_h1_h6_audit_20260814_v2": "archive/baselines/c0v2_h1_h6_v2",
    "c0v2_canonical_h1_h6_audit_20260814_v3": "current/c0v2/audits/h1_h6",
    "c0v2_causal_commitment_baseline_20260813": "archive/baselines/c0v2_v1",
    "c0v2_causal_commitment_baseline_20260813_v2": "current/c0v2/baseline",
    "c0v2_temporal_perturbation_sensitivity_20260814": "archive/baselines/c0v2_temporal_v1",
    "c0v2_temporal_perturbation_sensitivity_20260814_v2": "current/c0v2/audits/temporal",
    "candidate_A_continuous_WW_carryover_20260816": "serial/archive/early_candidates/carryover",
    "candidate_B_directional_initial_state_20260816": "serial/archive/early_candidates/directional_state",
    "candidate_C_L0_locus_screen_20260816": "serial/archive/early_candidates/locus_screen",
    "candidate_C_L1_persistent_execution_20260816": "serial/archive/early_candidates/persistent_execution",
    "candidate_C_L2_shared_vulnerability_20260816": "serial/archive/early_candidates/shared_vulnerability",
    "candidate_CR1_all_age_holdout_20260910": "model/evidence/cr1/runs/all_age",
    "candidate_CR1_competitive_recovery_20260910": "model/evidence/cr1/runs/pilot",
    "candidate_CR1_persistent_recovery_20260910": "model/evidence/cr1/runs/persistent",
    "candidate_LVA1_all_age_holdout_20260910": "model/evidence/lva/runs/all_age",
    "candidate_LVA1_late_visual_acceleration_20260910": "model/evidence/lva/main",
    "candidate_LVA2_age_adaptive_20260910": "model/evidence/lva/runs/age_adaptive",
    "candidate_M2_temporal_evidence_variability_20260910": "model/evidence/variability/m2",
    "candidate_M3_all_age_validation_20260910": "model/rt/nondecision/m3/runs/all_age",
    "candidate_M3_exgaussian_nondecision_20260910": "model/rt/nondecision/m3/main",
    "candidate_M3b_all_age_validation_20260910": "model/rt/nondecision/m3b/runs/all_age",
    "candidate_M3b_exgaussian_nondecision_20260910": "model/rt/nondecision/m3b/main",
    "candidate_M3b_participant_validation_20260910": "model/rt/nondecision/m3b/runs/participant",
    "candidate_SA1_spatial_persistent_attention_20260909": "serial/spatial_attention",
    "candidate_SA2_pure_spatial_suppression_20260910": "model/attention/spatial/sa2_v1",
    "candidate_SA2_pure_spatial_suppression_20260910_v2": "model/attention/spatial/sa2",
    "candidate_SA3_strong_spatial_suppression_20260910": "model/attention/spatial/sa3",
    "candidate_SD1_persistent_target_recovery": "serial/recovery",
    "choice_condition_history_comparison_20260911_v1": "serial/archive/choice_condition/v1",
    "choice_condition_history_comparison_20260911_v2": "serial/choice_condition",
    "choice_history_gain_inhibition_comparison_20260912_v1": "serial/gain_inhibition",
    "choice_history_gain_inhibition_comparison_20260912_v1_uncapped": "serial/archive/gain_inhibition/uncapped",
    "continuous_rank1_holdout_20260911_v2": "serial/archive/continuous_rank1/v02",
    "continuous_rank1_holdout_20260911_v3": "serial/archive/continuous_rank1/v03",
    "continuous_rank1_holdout_20260911_v4": "serial/archive/continuous_rank1/v04",
    "continuous_rank1_holdout_20260911_v5": "serial/archive/continuous_rank1/v05",
    "continuous_rank1_holdout_20260911_v6": "serial/archive/continuous_rank1/v06",
    "continuous_rank1_holdout_20260911_v7": "serial/archive/continuous_rank1/v07",
    "continuous_rank1_holdout_20260911_v8": "serial/archive/continuous_rank1/v08",
    "continuous_rank1_holdout_20260911_v9": "serial/archive/continuous_rank1/v09",
    "continuous_rank1_holdout_20260911_v10": "serial/archive/continuous_rank1/v10",
    "continuous_rank1_holdout_20260911_v11": "serial/archive/continuous_rank1/v11",
    "continuous_rank1_holdout_20260911_v12": "serial/archive/continuous_rank1/v12",
    "continuous_rank1_holdout_20260911_v13": "serial/archive/continuous_rank1/v13",
    "continuous_rank1_holdout_final2": "serial/low_rank/holdout",
    "continuous_rank1_holdout_final3": "serial/archive/continuous_rank1/final3",
    "continuous_rank1_holdout_final4": "serial/archive/continuous_rank1/final4",
    "cr1_canonical_identity_audit_20260910_v1": "model/evidence/cr1/audits/identity",
    "cr1_true_sequence_audit_20260910_v1": "model/evidence/cr1/audits/sequence",
    "d0_choice_rule_harmonization_audit_20260813": "model/readout/choice_rule/d0",
    "diagnostics": "model/diagnostics",
    "dual_state_outcome_history_20260914_v1": "serial/outcome_history",
    "evidence_mechanism_screen_20260911": "serial/archive/evidence_screen/initial",
    "evidence_mechanism_screen_20260911_final": "serial/archive/evidence_screen/final1",
    "evidence_mechanism_screen_20260911_final_v2": "serial/archive/evidence_screen/final2",
    "evidence_mechanism_screen_20260911_final_v3": "serial/history_analysis/evidence_screen",
    "evidence_mechanism_screen_20260911_v2": "serial/archive/evidence_screen/v02",
    "evidence_mechanism_screen_20260911_v3": "serial/archive/evidence_screen/v03",
    "evidence_mechanism_screen_20260911_v4": "serial/archive/evidence_screen/v04",
    "flanker_suppression_full_ww_validation": "model/attention/flanker_suppression",
    "history_evaluation_reassessment_20260911": "serial/history_analysis/main",
    "hla1_c0v2_visual_comparison_202609_v1": "model/rt/latency/visual",
    "hla1_complementary_validation_20260910_v1": "model/rt/latency/cross_validation",
    "hla1_hierarchical_session_validation_20260910_v1": "model/rt/latency/hierarchical",
    "hla1_participant_latency_20260910_v1": "model/rt/latency/main",
    "hla1_raw_session_validation_20260910_v1": "model/rt/latency/raw_session",
    "hla1_reliable_session_validation_20260910_v1": "model/rt/latency/reliable_session",
    "hla1_temporal_validation_20260910_v1": "model/rt/latency/temporal",
    "human_condition_specific_error_transitions_20260815": "human/history/transitions",
    "human_congruent_error_diagnostic_20260814": "human/errors/congruent",
    "human_participant_level_congruent_error_structure_20260814": "human/errors/participants",
    "human_participant_level_congruent_error_structure_20260814_visuals": "human/errors/participant_figures",
    "human_signature_audit": "archive/human/signatures_legacy",
    "human_signature_audit_v1_20260812": "human/signatures",
    "low_rank_history_rt_model_20260911_smoke": "serial/archive/low_rank/smoke1",
    "low_rank_history_rt_model_20260911_smoke2": "serial/archive/low_rank/smoke2",
    "low_rank_history_rt_model_20260911_smoke3": "serial/archive/low_rank/smoke3",
    "low_rank_history_rt_model_20260911_smoke4": "serial/archive/low_rank/smoke4",
    "low_rank_history_rt_model_20260911_v1": "serial/archive/low_rank/v1",
    "low_rank_history_rt_model_20260911_v2": "serial/low_rank/main",
    "m0_frozen_audit_v1_20260812": "archive/baselines/m0",
    "m1_evidence_variability_pilot_20260814": "model/evidence/variability/m1",
    "model_aligned_20_29": "archive/legacy/model_aligned_20_29",
    "natural_layer_to_time_var_ww": "model/r5/pipeline",
    "organized": "archive/legacy_organized",
    "persistent_choice_trace_comparison_20260911_v1": "serial/choice_trace",
    "premature_readout_evidence_schedule_optimization": "model/readout/premature",
    "probe_directional_visual_persistence_20260910": "serial/archive/probes/directional_visual",
    "proposal_aligned_behavior": "human/overview",
    "r5_caf_delta_curves_20260803": "model/r5/evaluation/caf",
    "r5_choice_coupled_refit_20260803": "model/r5/readout/refit",
    "r5_choice_coupled_schedule_optimization_20260803": "model/r5/schedule",
    "r5_choice_rule_alignment_audit_20260803": "model/r5/readout/choice_audit",
    "r5_real_vgg_target_flanker_audit_20260803": "model/r5/evidence",
    "r5_rt_distribution_kde_20260803": "model/r5/evaluation/rt",
    "r5_supervisor_followup": "model/r5/audits/supervisor_followup",
    "r5_supervisor_round2_20260802": "model/r5/audits/supervisor_round2",
    "repro_legacy_interim": "archive/legacy/reproduction",
    "rt_model_dmc_var_ww": "model/alternatives/dmc_var_ww",
    "rt_model_variational_ww_synthesis": "model/alternatives/variational_ww",
    "rtshape_experiment": "archive/legacy/rtshape",
    "serial_dependence_mechanism_schematics_20260910": "serial/overview/mechanism_schematics",
    "serial_dependence_program_20260915": "serial/overview/program",
    "two_channel_relative_evidence_diagnostic_20260913_v1": "serial/relative_evidence",
    "ww_diffdecision_core_audit_20260802": "model/r5/audits/ww_core",
}


TOP_FILE_MAP = {
    "ARTIFACT_DOCS_INDEX.md": "archive/legacy/artifact_docs_index.md",
    "artifact_docs_inventory.csv": "catalog/docs.csv",
    "analysis_results.md": "archive/legacy/standalone/analysis_results.md",
    "congruency_effect.png": "archive/legacy/standalone/congruency_effect.png",
    "error_slower_effect.png": "archive/legacy/standalone/error_slower_effect.png",
    "rt_distribution_by_age.png": "archive/legacy/standalone/rt_distribution_by_age.png",
}


STANDARD_ROOTS = {
    "current/c0v2/baseline": ["REPORT.md"],
    "serial/recovery": ["final_report.md"],
    "serial/spatial_attention": ["final_report.md"],
    "serial/history_analysis/main": ["reassessment_report.md"],
    "serial/choice_condition": [],
    "serial/low_rank/main": [],
    "serial/low_rank/holdout": [],
    "serial/gain_inhibition": ["report.md"],
    "serial/choice_trace": ["report.md"],
    "serial/relative_evidence": ["report.md"],
    "serial/outcome_history": ["interrupted_run_note_zh.md"],
}


INTERNAL_PATH_MAP = {
    "current/all_age/all_age_model_update_20260807": "current/all_age/model",
    "current/all_age/figures_publication": "current/all_age/figures",
    "current/all_age/results": "current/all_age/data",
    "current/all_age/configs": "current/all_age/config",
    "current/all_age/manifests": "current/all_age/config/manifests",
    "current/all_age/summaries": "current/all_age/notes",
    "current/all_age/model/configs": "current/all_age/model/config",
    "current/all_age/model/figures_publication": "current/all_age/model/figures",
    "current/all_age/model/results": "current/all_age/model/data",
    "current/all_age/model/summaries": "current/all_age/model/notes",
    "serial/overview/mechanism_schematics": "serial/figures/mechanisms",
    "serial/low_rank/holdout": "serial/low_rank/runs/holdout",
    "serial/history_analysis/evidence_screen": "serial/history_analysis/runs/evidence_screen",
    "serial/spatial_attention/core_assessment": "serial/spatial_attention/runs/core_assessment",
    "serial/spatial_attention/core_causal": "serial/spatial_attention/runs/core_causal",
    "serial/spatial_attention/core_profiles": "serial/spatial_attention/runs/core_profiles",
    "serial/spatial_attention/execution_attempts": "serial/spatial_attention/runs/execution_attempts",
    "serial/spatial_attention/posthoc_error_trace": "serial/spatial_attention/runs/posthoc_error_trace",
    "serial/spatial_attention/source_spatial_audit": "serial/spatial_attention/runs/source_spatial_audit",
    "serial/spatial_attention/source_snapshot": "serial/spatial_attention/data/source_snapshot",
    "serial/recovery/execution_attempts": "serial/recovery/runs/execution_attempts",
}


FINAL_DIRECTORY_MAP = {
    "continuous_rank1_holdout_final2": "serial/low_rank/runs/holdout",
    "evidence_mechanism_screen_20260911_final_v3": "serial/history_analysis/runs/evidence_screen",
    "history_evaluation_reassessment_20260911": "serial/history_analysis",
    "low_rank_history_rt_model_20260911_v2": "serial/low_rank",
    "serial_dependence_mechanism_schematics_20260910": "serial/figures/mechanisms",
    "serial_dependence_program_20260915": "serial",
}


# These files have byte-identical copies in several experiment bundles. Keep the
# catalog anchored to the shortest active location instead of whichever duplicate
# happens to sort first during recovery.
CANONICAL_FILE_OVERRIDES = {
    "continuous_rank1_holdout_final2/evidence_cache/full_age_group_evidence_coverage_summary.md": "serial/low_rank/runs/holdout/evidence_cache/full_age_group_evidence_coverage_summary.md",
    "continuous_rank1_holdout_final2/evidence_cache/full_age_group_layerwise_evidence_loader_notes.md": "serial/low_rank/runs/holdout/evidence_cache/full_age_group_layerwise_evidence_loader_notes.md",
    "continuous_rank1_holdout_final2/evidence_cache/resume_integrity_summary.md": "serial/low_rank/runs/holdout/evidence_cache/resume_integrity_summary.md",
    "continuous_rank1_holdout_final2/model_run/holdout_lag_metrics.csv": "serial/low_rank/runs/holdout/model_run/holdout_lag_metrics.csv",
    "continuous_rank1_holdout_final2/model_run/session_split_audit.csv": "serial/low_rank/runs/holdout/model_run/session_split_audit.csv",
    "history_evaluation_reassessment_20260911/parent_replay_qa.json": "serial/history_analysis/config/parent_replay_qa.json",
    "low_rank_history_rt_model_20260911_v2/identity_audit.csv": "serial/low_rank/tables/identity_audit.csv",
    "low_rank_history_rt_model_20260911_v2/protocol.json": "serial/archive/low_rank/smoke1/protocol.json",
    "low_rank_history_rt_model_20260911_v2/qa.json": "serial/low_rank/config/qa.json",
    "organized/archive/standalone_figures/congruency_effect.png": "archive/legacy/standalone/congruency_effect.png",
    "organized/archive/standalone_figures/error_slower_effect.png": "archive/legacy/standalone/error_slower_effect.png",
    "organized/archive/standalone_figures/rt_distribution_by_age.png": "archive/legacy/standalone/rt_distribution_by_age.png",
}


@dataclass
class OriginalFile:
    path: str
    sha256: str
    size: int
    tracked: bool
    current: str
    status: str = "moved"
    note: str = ""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tracked_paths(root: Path) -> set[str]:
    output = subprocess.check_output(
        ["git", "ls-files", "-z", "artifacts/results"], cwd=PROJECT_ROOT
    )
    prefix = root.relative_to(PROJECT_ROOT).as_posix() + "/"
    return {
        item.decode("utf-8").removeprefix(prefix)
        for item in output.split(b"\0")
        if item
    }


def load_original_files(root: Path, inventory: Path | None) -> dict[str, OriginalFile]:
    tracked = tracked_paths(root)
    rows: dict[str, OriginalFile] = {}
    if inventory:
        with inventory.open(encoding="utf-8") as handle:
            for line in handle:
                digest, size, full_path = line.rstrip("\n").split("\t", 2)
                inventory_path = Path(full_path)
                if not inventory_path.is_absolute():
                    inventory_path = PROJECT_ROOT / inventory_path
                relative = inventory_path.relative_to(root).as_posix()
                rows[relative] = OriginalFile(
                    relative, digest, int(size), relative in tracked, relative
                )
        return rows
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        rows[relative] = OriginalFile(
            relative, sha256(path), path.stat().st_size, relative in tracked, relative
        )
    return rows


def load_catalog_files(root: Path) -> dict[str, OriginalFile]:
    rows: dict[str, OriginalFile] = {}
    with (root / "catalog" / "paths.csv").open(newline="", encoding="utf-8") as handle:
        for item in csv.DictReader(handle):
            if item["kind"] != "file":
                continue
            old = item["old_path"]
            rows[old] = OriginalFile(
                path=old,
                sha256=item["sha256"],
                size=int(item["bytes"]),
                tracked=item["tracked_before"] == "1",
                current=item["new_path"],
                status=item["status"],
                note=item["note"],
            )
    return rows


def update_prefix(files: dict[str, OriginalFile], source: str, destination: str) -> None:
    prefix = source.rstrip("/") + "/"
    for row in files.values():
        if row.current == source or row.current.startswith(prefix):
            suffix = row.current[len(source) :].lstrip("/")
            row.current = "/".join(part for part in [destination, suffix] if part)


def move_path(
    root: Path,
    source: str,
    destination: str,
    files: dict[str, OriginalFile],
    apply: bool,
) -> None:
    source_path = root / source
    destination_path = root / destination
    if not source_path.exists():
        return
    if destination_path.exists():
        raise FileExistsError(f"Destination already exists: {destination_path}")
    if apply:
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source_path), str(destination_path))
    update_prefix(files, source, destination)


def internal_destination(path: Path) -> str | None:
    name = path.name
    lower = name.lower()
    if path.suffix.lower() in {".png", ".pdf", ".svg", ".tiff", ".tif", ".html"}:
        return f"figures/{name}"
    if lower.endswith((".csv.gz", ".npz", ".npy", ".pkl", ".parquet")):
        return f"data/{name}"
    if path.suffix.lower() == ".csv":
        folder = "data" if any(token in lower for token in ("trial", "prediction")) else "tables"
        return f"{folder}/{name}"
    if path.suffix.lower() == ".json":
        return f"config/{name}"
    if path.suffix.lower() in {".txt", ".log"}:
        return f"logs/{name}"
    if path.suffix.lower() == ".md" and name != "README.md":
        return f"notes/{name}"
    return None


def standardize_root(
    root: Path,
    relative_root: str,
    report_candidates: list[str],
    files: dict[str, OriginalFile],
    apply: bool,
) -> None:
    package = root / relative_root
    if not package.exists():
        return
    if not (package / "README.md").exists():
        for candidate in report_candidates:
            if (package / candidate).exists():
                move_path(
                    root,
                    f"{relative_root}/{candidate}",
                    f"{relative_root}/README.md",
                    files,
                    apply,
                )
                break
    for dirname in ("models", "discovery_grid"):
        if (package / dirname).exists():
            move_path(
                root,
                f"{relative_root}/{dirname}",
                f"{relative_root}/runs/{dirname}",
                files,
                apply,
            )
    for path in sorted(item for item in package.iterdir() if item.is_file()):
        if path.name == "README.md":
            continue
        destination = internal_destination(path)
        if destination:
            move_path(
                root,
                f"{relative_root}/{path.name}",
                f"{relative_root}/{destination}",
                files,
                apply,
            )


def promote_serial_readme(
    root: Path, files: dict[str, OriginalFile], apply: bool
) -> None:
    source = "serial/overview/program/README.md"
    if (root / source).exists():
        move_path(root, source, "serial/README.md", files, apply)


def merge_package_contents(
    root: Path,
    source: str,
    destination: str,
    files: dict[str, OriginalFile],
    apply: bool,
) -> None:
    source_path = root / source
    destination_path = root / destination
    if not source_path.exists():
        return
    if apply:
        destination_path.mkdir(parents=True, exist_ok=True)
    for child in sorted(source_path.iterdir()):
        child_source = f"{source}/{child.name}"
        child_destination = f"{destination}/{child.name}"
        target = root / child_destination
        if child.is_dir() and target.is_dir():
            merge_package_contents(root, child_source, child_destination, files, apply)
        else:
            if target.exists():
                raise FileExistsError(f"Cannot merge package; target exists: {target}")
            move_path(root, child_source, child_destination, files, apply)
    if apply:
        source_path.rmdir()


def normalize_current_and_serial(
    root: Path, files: dict[str, OriginalFile], apply: bool
) -> None:
    for source, destination in INTERNAL_PATH_MAP.items():
        move_path(root, source, destination, files, apply)

    merge_package_contents(root, "serial/low_rank/main", "serial/low_rank", files, apply)
    merge_package_contents(
        root, "serial/history_analysis/main", "serial/history_analysis", files, apply
    )

    followup_moves = {
        "serial/history_analysis/c0v2_figures": "serial/history_analysis/figures/c0v2",
        "serial/history_analysis/c0v2_standard": "serial/history_analysis/runs/c0v2_standard",
        "serial/history_analysis/human_history": "serial/history_analysis/data/human_history",
        "serial/history_analysis/human_recomputed": "serial/history_analysis/data/human_recomputed",
    }
    for source, destination in followup_moves.items():
        move_path(root, source, destination, files, apply)


def remove_junk_and_duplicates(
    root: Path, files: dict[str, OriginalFile], apply: bool
) -> tuple[int, int]:
    junk = [path for path in root.rglob(".DS_Store") if path.is_file()]
    for path in junk:
        relative = path.relative_to(root).as_posix()
        for row in files.values():
            if row.current == relative:
                row.status = "removed_junk"
                row.note = "macOS metadata"
        if apply:
            path.unlink()

    legacy = root / "archive" / "legacy_organized"
    outside_by_hash: dict[tuple[str, int], str] = {}
    if legacy.exists():
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            if legacy in path.parents or path.name == ".DS_Store":
                continue
            key = (sha256(path), path.stat().st_size)
            outside_by_hash.setdefault(key, path.relative_to(root).as_posix())
    duplicates: list[tuple[Path, str]] = []
    if legacy.exists():
        for path in sorted(item for item in legacy.rglob("*") if item.is_file()):
            key = (sha256(path), path.stat().st_size)
            canonical = outside_by_hash.get(key)
            if canonical:
                duplicates.append((path, canonical))
    for path, canonical in duplicates:
        relative = path.relative_to(root).as_posix()
        for row in files.values():
            if row.current == relative:
                row.current = canonical
                row.status = "duplicate_removed"
                row.note = f"identical to {canonical}"
        if apply:
            path.unlink()

    if apply:
        empty_dirs = sorted(
            (path for path in root.rglob("*") if path.is_dir()),
            key=lambda path: len(path.parts),
            reverse=True,
        )
        for path in empty_dirs:
            try:
                path.rmdir()
            except OSError:
                pass
    return len(junk), len(duplicates)


def validate_top_level(root: Path) -> None:
    directories = {path.name for path in root.iterdir() if path.is_dir()}
    unexpected = directories - ALLOWED_TOP_DIRS
    if unexpected:
        raise RuntimeError(f"Unexpected result directories after migration: {sorted(unexpected)}")
    files = {path.name for path in root.iterdir() if path.is_file()}
    unexpected_files = files - {"README.md"}
    if unexpected_files:
        raise RuntimeError(f"Unexpected result files after migration: {sorted(unexpected_files)}")


def write_catalog(
    root: Path,
    files: dict[str, OriginalFile],
    junk_count: int,
    duplicate_count: int,
) -> None:
    catalog = root / "catalog"
    catalog.mkdir(parents=True, exist_ok=True)
    paths_path = catalog / "paths.csv"
    with paths_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "kind",
                "old_path",
                "new_path",
                "status",
                "tracked_before",
                "bytes",
                "sha256",
                "note",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        for old, new in sorted(TOP_DIR_MAP.items()):
            final = FINAL_DIRECTORY_MAP.get(old, new)
            exists = (root / final).exists()
            writer.writerow(
                {
                    "kind": "directory",
                    "old_path": old,
                    "new_path": final,
                    "status": "moved" if exists else "removed_empty",
                    "tracked_before": "",
                    "bytes": "",
                    "sha256": "",
                    "note": "" if exists else "source contained no retained files",
                }
            )
        for old, row in sorted(files.items()):
            writer.writerow(
                {
                    "kind": "file",
                    "old_path": old,
                    "new_path": row.current,
                    "status": row.status,
                    "tracked_before": int(row.tracked),
                    "bytes": row.size,
                    "sha256": row.sha256,
                    "note": row.note,
                }
            )

    content_changes = []
    for old, row in sorted(files.items()):
        if row.status not in {"moved", "unchanged", "duplicate_removed"}:
            continue
        current = root / row.current
        if not current.is_file():
            continue
        current_sha = sha256(current)
        if current_sha != row.sha256:
            content_changes.append(
                {
                    "old_path": old,
                    "new_path": row.current,
                    "original_sha256": row.sha256,
                    "current_sha256": current_sha,
                    "reason": "migration path or navigation text updated",
                }
            )
    changes_path = catalog / "content_changes.csv"
    with changes_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "old_path",
                "new_path",
                "original_sha256",
                "current_sha256",
                "reason",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(content_changes)

    rows = []
    excluded = {
        paths_path,
        catalog / "files.csv",
        catalog / "migration_report.md",
        changes_path,
    }
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item not in excluded):
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    with (catalog / "files.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["path", "bytes", "sha256"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    preserved = sum(row.status in {"moved", "unchanged"} for row in files.values())
    report = f"""# Results Migration Check\n\n- Pre-migration files: {len(files):,}\n- Preserved unique files: {preserved:,}\n- Removed system files: {junk_count:,}\n- Removed exact duplicates: {duplicate_count:,}\n- Text files updated for paths or navigation: {len(content_changes):,}\n- Files in the post-migration manifest: {len(rows):,}\n- Top-level directories: `archive`, `catalog`, `current`, `human`, `model`, `serial`\n\nSee `paths.csv` for the old-to-new path mapping, `files.csv` for post-migration hashes, and `content_changes.csv` for text updates.\n"""
    (catalog / "migration_report.md").write_text(report, encoding="utf-8")


def verify_files(root: Path, files: dict[str, OriginalFile]) -> None:
    errors = []
    for old, row in files.items():
        if row.status == "removed_junk":
            continue
        current = root / row.current
        if not current.is_file():
            errors.append(f"missing: {old} -> {row.current}")
            continue
        if current.stat().st_size != row.size or sha256(current) != row.sha256:
            errors.append(f"content changed: {old} -> {row.current}")
    if errors:
        raise RuntimeError("Migration verification failed:\n" + "\n".join(errors[:20]))


def reconcile_catalog_paths(root: Path, files: dict[str, OriginalFile]) -> int:
    """Recover paths moved or replaced after the initial catalog was written."""
    unresolved = [
        row
        for row in files.values()
        if row.status not in {"removed_junk", "duplicate_removed"}
        and (
            not (root / row.current).is_file()
            or (root / row.current).stat().st_size != row.size
            or sha256(root / row.current) != row.sha256
        )
    ]
    if not unresolved:
        return 0
    needed = {(row.sha256, row.size) for row in unresolved}
    candidates: dict[tuple[str, int], list[str]] = {}
    catalog = root / "catalog"
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if catalog in path.parents and path.name in {
            "paths.csv",
            "files.csv",
            "migration_report.md",
            "content_changes.csv",
        }:
            continue
        size = path.stat().st_size
        possible = [key for key in needed if key[1] == size]
        if not possible:
            continue
        digest = sha256(path)
        key = (digest, size)
        if key in needed:
            candidates.setdefault(key, []).append(path.relative_to(root).as_posix())
    recovered = 0
    for row in unresolved:
        matches = candidates.get((row.sha256, row.size), [])
        if not matches:
            continue
        same_name = [path for path in matches if Path(path).name == Path(row.current).name]
        row.current = sorted(same_name or matches)[0]
        recovered += 1
    return recovered


def apply_canonical_file_overrides(
    root: Path, files: dict[str, OriginalFile]
) -> int:
    """Pin duplicate source rows to a stable retained copy when it is present."""
    applied = 0
    for old, destination in CANONICAL_FILE_OVERRIDES.items():
        row = files.get(old)
        candidate = root / destination
        if (
            row is not None
            and candidate.is_file()
            and candidate.stat().st_size == row.size
            and sha256(candidate) == row.sha256
        ):
            row.current = destination
            applied += 1
    return applied


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--inventory-before", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--refresh-catalog",
        action="store_true",
        help="Refresh manifests after documentation/path-reference updates without moving files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.results_root.resolve()
    existing_dirs = {path.name for path in root.iterdir() if path.is_dir()}
    legacy_dirs = existing_dirs - ALLOWED_TOP_DIRS
    unmapped = legacy_dirs - TOP_DIR_MAP.keys()
    missing = TOP_DIR_MAP.keys() - existing_dirs
    if unmapped:
        raise RuntimeError(f"Top-level directories lack mappings: {sorted(unmapped)}")
    if not legacy_dirs and ALLOWED_TOP_DIRS.issuperset(existing_dirs):
        if not args.apply:
            print("Results layout is already migrated; normalization is available with --apply.")
            return
        original_files = load_catalog_files(root)
        if args.refresh_catalog:
            for old, destination in TOP_FILE_MAP.items():
                if old in original_files and (root / destination).is_file():
                    original_files[old].current = destination
            pinned = apply_canonical_file_overrides(root, original_files)
            recovered = reconcile_catalog_paths(root, original_files)
            validate_top_level(root)
            junk_total = sum(row.status == "removed_junk" for row in original_files.values())
            duplicate_total = sum(
                row.status == "duplicate_removed" for row in original_files.values()
            )
            write_catalog(root, original_files, junk_total, duplicate_total)
            print(
                f"Results catalog refreshed; pinned paths={pinned}, "
                f"recovered paths={recovered}."
            )
            return
        for relative_root, report_candidates in STANDARD_ROOTS.items():
            standardize_root(root, relative_root, report_candidates, original_files, True)
        normalize_current_and_serial(root, original_files, True)
        new_junk, new_duplicates = remove_junk_and_duplicates(root, original_files, True)
        pinned = apply_canonical_file_overrides(root, original_files)
        recovered = reconcile_catalog_paths(root, original_files)
        verify_files(root, original_files)
        validate_top_level(root)
        junk_total = sum(row.status == "removed_junk" for row in original_files.values())
        duplicate_total = sum(
            row.status == "duplicate_removed" for row in original_files.values()
        )
        write_catalog(
            root,
            original_files,
            max(junk_total, new_junk),
            max(duplicate_total, new_duplicates),
        )
        print(
            f"Results layout normalization complete; pinned paths={pinned}, "
            f"recovered paths={recovered}."
        )
        return
    if missing:
        print(f"Mappings with no source directory: {len(missing)}")

    destinations = list(TOP_DIR_MAP.values()) + list(TOP_FILE_MAP.values())
    if len(destinations) != len(set(destinations)):
        raise RuntimeError("Migration destinations are not unique")
    for destination in destinations:
        if (root / destination).exists():
            raise FileExistsError(f"Destination already exists: {destination}")

    original_files = load_original_files(root, args.inventory_before)
    print(
        f"Validated {len(legacy_dirs)} top-level directories and "
        f"{len(original_files)} files; apply={args.apply}."
    )
    if not args.apply:
        return

    for source, destination in TOP_DIR_MAP.items():
        move_path(root, source, destination, original_files, True)
    for source, destination in TOP_FILE_MAP.items():
        move_path(root, source, destination, original_files, True)
    promote_serial_readme(root, original_files, True)
    for relative_root, report_candidates in STANDARD_ROOTS.items():
        standardize_root(root, relative_root, report_candidates, original_files, True)
    normalize_current_and_serial(root, original_files, True)
    junk_count, duplicate_count = remove_junk_and_duplicates(root, original_files, True)
    apply_canonical_file_overrides(root, original_files)
    verify_files(root, original_files)
    validate_top_level(root)
    write_catalog(root, original_files, junk_count, duplicate_count)
    print(
        f"Migration complete: {len(original_files)} original files, "
        f"{junk_count} junk files removed, {duplicate_count} duplicates removed."
    )


if __name__ == "__main__":
    main()
