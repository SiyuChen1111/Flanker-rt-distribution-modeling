#!/usr/bin/env python3
"""Export packaged thesis assets or replay HVENet from frozen local inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "artifacts/results/hvenet"
DEFAULT_OUTPUT = ROOT / "data/local_runs"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_assets(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    output.mkdir(parents=True)
    manifest = {
        "model": "HVENet",
        "thesis": "视觉冲突抑制的动态计算机制",
        "export_type": "copy of packaged figures and tables; no figures or tables recalculated",
        "assets": [],
    }

    for source in sorted(path for path in ASSETS.rglob("*") if path.is_file()):
        relative = source.relative_to(ASSETS)
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        if relative.name.startswith("Figure_1_") or relative.name.startswith("Figure_A1_"):
            provenance = "Image extracted from thesis v7."
        elif relative.name.startswith("Figure_4_"):
            provenance = "Image extracted from thesis v7. The VAM panel is attributed in the thesis to Jaffe et al. (2025), Figure 2G, CC BY 4.0."
        elif relative.name in {"Figure_2_caf.png", "Figure_3_rt_distributions.png"}:
            provenance = "Image extracted from thesis v7. Aggregate plotting data are included in the tables directory."
        elif relative.name in {"table_A7.csv", "table_A8.csv"}:
            provenance = "Transcribed from thesis v7. No independently verifiable source result table was located."
        elif relative.name.startswith("table_"):
            provenance = "Transcribed from thesis v7. Related aggregate source tables are included where available."
        else:
            provenance = "Aggregate source or supplementary summary table retained for the thesis results."
        manifest["assets"].append({
            "file": relative.as_posix(),
            "sha256": sha256(destination),
            "provenance": provenance,
        })

    (output / "source_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def required_inputs() -> list[Path]:
    required = [
        ROOT / "data/vam_data/metadata.csv",
        ROOT / "archive/results/current/c0v2/baseline/data/c0v2_all_age_trial_level_predictions.csv",
        ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000/evidence_cache/representative_subset_layerwise_evidence.npz",
        ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000/manifests/representative_subset_trial_to_stimulus_mapping.csv",
        ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000/manifests/representative_subset_unique_stimuli.csv",
    ]
    age_root = ROOT / "artifacts/results/current/all_age/evidence_cache"
    for age in ["30-39", "40-49", "50-59", "60-69", "70-79"]:
        required.extend([
            age_root / age / "full_age_group_layerwise_evidence.npz",
            age_root / age / "full_age_group_layerwise_evidence_metadata.csv",
        ])
    return required


def replay_model(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    missing = [path for path in required_inputs() if not path.is_file()]
    participant_files = sorted((ROOT / "data/vam_data").glob("user*df.csv"))
    if not participant_files:
        missing.append(ROOT / "data/vam_data/user*df.csv")
    if missing:
        listing = "\n".join(f"- {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}" for path in missing)
        raise FileNotFoundError(
            "Full replay inputs are missing. See data/README.md for their sources and expected paths.\n"
            + listing
        )

    output.mkdir(parents=True)
    baseline = output / "01_output_lapse_baseline"
    simulation = output / "02_hvenet_simulation"
    validation = output / "03_component_validation"
    commands = [
        [sys.executable, "code/hvenet/01_baseline.py", "--output-dir", str(baseline)],
        [sys.executable, "code/hvenet/02_simulate.py", "--output-dir", str(simulation), "--global-results-dir", str(baseline)],
        [sys.executable, "code/hvenet/03_validate.py", "--output-dir", str(validation)],
        [sys.executable, "code/hvenet/04_verify.py", "--output-dir", str(validation)],
    ]
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["figures", "full"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    if args.mode == "figures":
        export_assets(output)
    else:
        replay_model(output)


if __name__ == "__main__":
    main()
