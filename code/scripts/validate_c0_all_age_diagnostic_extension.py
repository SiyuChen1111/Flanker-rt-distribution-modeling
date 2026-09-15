#!/usr/bin/env python3
"""Validate the fixed seven-age-group C0 diagnostic extension without refitting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from project_paths import PROJECT_ROOT


MANIFEST = PROJECT_ROOT / "configs/c0_all_age_diagnostic_extension.json"


def validate(manifest_path: Path = MANIFEST) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    predictions = PROJECT_ROOT / manifest["outputs"]["trial_predictions"]
    qa_path = PROJECT_ROOT / manifest["outputs"]["qa"]
    frame = pd.read_csv(predictions, low_memory=False)
    qa = json.loads(qa_path.read_text(encoding="utf-8"))

    groups = manifest["age_groups"]
    expected_n = len(groups) * int(manifest["trials_per_group"])
    qa_n = int(qa.get("all_age_preservation", qa).get("n_trials", -1))
    if len(frame) != expected_n or qa_n != expected_n:
        raise RuntimeError(f"Expected {expected_n} trials, found {len(frame)}")
    counts = frame.groupby("age_group").size()
    if counts.reindex(groups).isna().any() or not counts.reindex(groups).eq(manifest["trials_per_group"]).all():
        raise RuntimeError(f"Unexpected age-group trial counts: {counts.to_dict()}")
    if not frame["choice_rule"].eq("winner_at_commitment_completion").all():
        raise RuntimeError("Non-canonical choice rule found in the C0 all-age extension.")
    if not frame["pred_choice"].eq(frame["winner_at_readout"]).all():
        raise RuntimeError("Choice differs from the saved winner of the sustained event.")
    expected_commitment = frame["window_start_step"].to_numpy(int) + np.where(
        frame["crossed"].astype(bool), frame["sustained_k"].to_numpy(int) - 1, 0
    )
    if not np.array_equal(frame["commitment_step"].to_numpy(int), expected_commitment):
        raise RuntimeError("Commitment is not the inclusive completion of the sustained window.")

    crossed = frame["crossed"].astype(bool)
    if frame.loc[~crossed, "pred_rt"].notna().any():
        raise RuntimeError("A no-crossing censoring sentinel was treated as an observed RT.")
    raw_expected = frame["readout_step"].to_numpy(float) * 0.01
    if not np.allclose(frame["raw_decision_time"], raw_expected):
        raise RuntimeError("Raw decision time does not match the sustained-crossing step.")
    scale = float(manifest["timing_calibration"]["shared_decision_time_scale"])
    if not np.allclose(frame["decision_time"], frame["raw_decision_time"] * scale):
        raise RuntimeError("Reported decision time does not match the documented calibration.")

    result = {
        "result_id": manifest["result_id"],
        "parent_model": manifest["parent_model"],
        "n_trials": len(frame),
        "n_age_groups": len(groups),
        "choice_readout_consistency": float(frame["pred_choice"].eq(frame["winner_at_readout"]).mean()),
        "crossing_rate": float(crossed.mean()),
        "n_censored": int((~crossed).sum()),
        "shared_decision_time_scale": scale,
        "passed": True,
    }
    return result


if __name__ == "__main__":
    print(json.dumps(validate(), ensure_ascii=False, indent=2))
