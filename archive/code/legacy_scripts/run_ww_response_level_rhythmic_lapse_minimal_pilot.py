#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".matplotlib-cache"))

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import run_ww_response_level_rhythmic_lapse as base  # noqa: E402
from project_paths import PROJECT_ROOT  # noqa: E402


OUT_PARENT = PROJECT_ROOT / "artifacts/results/model/diagnostics"
T_MIN_S = 0.050
TARGETS = [0.02, 0.05, 0.10]
FREQUENCIES_HZ = [4.0, 8.0, 12.0]
MOD_DEPTHS = [0.5, 1.0]
T_PEAKS_S = [0.100, 0.200]
SEEDS = [2026061201, 2026061202, 2026061203, 2026061204, 2026061205]


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def write_manifest(manifest: pd.DataFrame, path: Path) -> None:
    manifest.to_csv(path, index=False)


def planned_runs(trials: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    run_id = 0
    rows.append(
        {
            "run_id": run_id,
            "model_family": "no_lapse",
            "target_lapse_proportion": 0.0,
            "h_mean_per_s": 0.0,
            "modulation_depth": 0.0,
            "frequency_hz": 0.0,
            "t_peak_s": 0.0,
            "t_min_s": T_MIN_S,
            "t_max_s": np.nan,
            "seed": 0,
            "status": "pending",
            "started_at": "",
            "completed_at": "",
            "error": "",
        }
    )
    run_id += 1

    for target in TARGETS:
        h_fixed = base.h_mean_from_target(trials, "fixed_hazard", target, 0.0, 0.0, 0.0, T_MIN_S, None)
        for seed in SEEDS:
            rows.append(
                {
                    "run_id": run_id,
                    "model_family": "fixed_hazard",
                    "target_lapse_proportion": target,
                    "h_mean_per_s": h_fixed,
                    "modulation_depth": 0.0,
                    "frequency_hz": 0.0,
                    "t_peak_s": 0.0,
                    "t_min_s": T_MIN_S,
                    "t_max_s": np.nan,
                    "seed": seed,
                    "status": "pending",
                    "started_at": "",
                    "completed_at": "",
                    "error": "",
                }
            )
            run_id += 1

    for target in TARGETS:
        for freq in FREQUENCIES_HZ:
            for m in MOD_DEPTHS:
                for t_peak in T_PEAKS_S:
                    h = base.h_mean_from_target(trials, "phase_locked", target, m, freq, t_peak, T_MIN_S, None)
                    for family in ["phase_locked", "phase_random"]:
                        for seed in SEEDS:
                            rows.append(
                                {
                                    "run_id": run_id,
                                    "model_family": family,
                                    "target_lapse_proportion": target,
                                    "h_mean_per_s": h,
                                    "modulation_depth": m,
                                    "frequency_hz": freq,
                                    "t_peak_s": t_peak,
                                    "t_min_s": T_MIN_S,
                                    "t_max_s": np.nan,
                                    "seed": seed,
                                    "status": "pending",
                                    "started_at": "",
                                    "completed_at": "",
                                    "error": "",
                                }
                            )
                            run_id += 1
    return pd.DataFrame(rows)


def params_from_row(row: pd.Series) -> Dict[str, object]:
    return {
        "model_family": row["model_family"],
        "target_lapse_proportion": float(row["target_lapse_proportion"]),
        "h_mean_per_s": float(row["h_mean_per_s"]),
        "modulation_depth": float(row["modulation_depth"]),
        "frequency_hz": float(row["frequency_hz"]),
        "t_peak_s": float(row["t_peak_s"]),
        "t_min_s": float(row["t_min_s"]),
        "t_max_s": None if pd.isna(row["t_max_s"]) else float(row["t_max_s"]),
    }


def lapse_by_rt_bin(df: pd.DataFrame, params: Dict[str, object], seed: int, run_id: int) -> pd.DataFrame:
    rows = []
    for rt_bin, part in df.groupby("rt_bin", sort=True):
        rows.append(
            {
                "run_id": run_id,
                **params,
                "seed": seed,
                "rt_bin": int(rt_bin),
                "n_trials": int(len(part)),
                "lapse_proportion": base.safe_mean(part["trial_type"].eq("lapse").astype(float).to_numpy()),
                "accuracy": base.safe_mean(part["correct"].astype(float).to_numpy()),
                "normal_accuracy": base.safe_mean(part[part["trial_type"].eq("normal")]["correct"].astype(float).to_numpy()),
                "lapse_accuracy": base.safe_mean(part[part["trial_type"].eq("lapse")]["correct"].astype(float).to_numpy()),
            }
        )
    return pd.DataFrame(rows)


def aggregate_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = ["model_family", "target_lapse_proportion", "h_mean_per_s", "modulation_depth", "frequency_hz", "t_peak_s", "t_min_s", "t_max_s"]
    numeric = [c for c in metrics.columns if c not in keys + ["run_id", "seed", "stage"] and pd.api.types.is_numeric_dtype(metrics[c])]
    rows = []
    for vals, part in metrics.groupby(keys, dropna=False, sort=True):
        row = dict(zip(keys, vals if isinstance(vals, tuple) else (vals,)))
        row["n_runs"] = int(len(part))
        for col in numeric:
            arr = part[col].to_numpy(float)
            row[f"{col}_mean"] = base.safe_mean(arr)
            row[f"{col}_sd"] = base.safe_sd(arr)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_phase_summary(agg: pd.DataFrame) -> pd.DataFrame:
    pair_cols = ["target_lapse_proportion", "h_mean_per_s", "modulation_depth", "frequency_hz", "t_peak_s", "t_min_s"]
    locked = agg[agg["model_family"].eq("phase_locked")]
    random = agg[agg["model_family"].eq("phase_random")]
    paired = locked.merge(random, on=pair_cols, suffixes=("_locked", "_random"))
    rows = []
    for _, row in paired.iterrows():
        rows.append(
            {
                **{c: row[c] for c in pair_cols},
                "fast_bin_lapse_locked": row["fast_bin_lapse_proportion_mean_locked"],
                "fast_bin_lapse_random": row["fast_bin_lapse_proportion_mean_random"],
                "fast_bin_lapse_locked_minus_random": row["fast_bin_lapse_proportion_mean_locked"] - row["fast_bin_lapse_proportion_mean_random"],
                "slow_bin_lapse_locked": row["slow_bin_lapse_proportion_mean_locked"],
                "slow_bin_lapse_random": row["slow_bin_lapse_proportion_mean_random"],
                "slow_bin_lapse_locked_minus_random": row["slow_bin_lapse_proportion_mean_locked"] - row["slow_bin_lapse_proportion_mean_random"],
                "fast_selectivity_locked": row["fast_bin_lapse_proportion_mean_locked"] - row["slow_bin_lapse_proportion_mean_locked"],
                "fast_selectivity_random": row["fast_bin_lapse_proportion_mean_random"] - row["slow_bin_lapse_proportion_mean_random"],
                "fast_selectivity_locked_minus_random": (
                    row["fast_bin_lapse_proportion_mean_locked"]
                    - row["slow_bin_lapse_proportion_mean_locked"]
                    - row["fast_bin_lapse_proportion_mean_random"]
                    + row["slow_bin_lapse_proportion_mean_random"]
                ),
                "congruent_fast_error_rate_locked": row["congruent_fast_error_rate_mean_locked"],
                "congruent_fast_error_rate_random": row["congruent_fast_error_rate_mean_random"],
                "congruent_fast_error_rate_locked_minus_random": row["congruent_fast_error_rate_mean_locked"] - row["congruent_fast_error_rate_mean_random"],
                "caf_rmse_locked": row["caf_rmse_mean_locked"],
                "caf_rmse_random": row["caf_rmse_mean_random"],
                "caf_rmse_locked_minus_random": row["caf_rmse_mean_locked"] - row["caf_rmse_mean_random"],
                "overall_accuracy_locked": row["overall_accuracy_mean_locked"],
                "overall_accuracy_random": row["overall_accuracy_mean_random"],
            }
        )
    return pd.DataFrame(rows)


def write_summary(out_root: Path, manifest: pd.DataFrame, metrics: pd.DataFrame, agg: pd.DataFrame, paired: pd.DataFrame) -> None:
    completed = int(manifest["status"].eq("completed").sum())
    failed = int(manifest["status"].eq("failed").sum())
    skipped = int(manifest["status"].eq("skipped").sum()) if "skipped" in set(manifest["status"]) else 0
    no_lapse = metrics[metrics["model_family"].eq("no_lapse")].iloc[0]
    fixed = agg[agg["model_family"].eq("fixed_hazard")].sort_values("target_lapse_proportion")
    locked_mean = paired["fast_bin_lapse_locked_minus_random"].mean() if not paired.empty else math.nan
    err_mean = paired["congruent_fast_error_rate_locked_minus_random"].mean() if not paired.empty else math.nan
    selectivity_mean = paired["fast_selectivity_locked_minus_random"].mean() if not paired.empty else math.nan
    best = paired.sort_values(
        ["fast_selectivity_locked_minus_random", "congruent_fast_error_rate_locked_minus_random"],
        ascending=[False, False],
    ).head(5)

    if paired.empty:
        recommendation = "stop: no matched phase-locked versus phase-random pairs were available."
    elif locked_mean <= 0.002 and err_mean <= 0.001:
        recommendation = "stop: phase-locked and phase-random are essentially similar on the primary pilot criteria."
    else:
        plausible = best[best["target_lapse_proportion"] <= 0.10]
        recommendation = (
            "consider confirmatory 20-seed run for the top paired settings."
            if not plausible.empty
            else "stop: any apparent effect requires an implausibly high lapse rate."
        )

    lines = [
        "# Minimal rhythmic lapse pilot summary",
        "",
        "## 1. Completion",
        f"The current minimal pilot completed from start to finish: {'yes' if failed == 0 and completed == len(manifest) else 'no'}.",
        f"Valid output directory: `{out_root}`.",
        "",
        "## 2. Run Status",
        f"Planned runs: {len(manifest)}.",
        f"Completed: {completed}.",
        f"Failed: {failed}.",
        f"Skipped: {skipped}.",
        "",
        "## 3. Baseline Reference",
        f"No-lapse congruent fast error rate: {no_lapse['congruent_fast_error_rate']:.4f}.",
        f"No-lapse overall accuracy: {no_lapse['overall_accuracy']:.4f}.",
        "",
        "Fixed-hazard lapse levels:",
    ]
    for _, row in fixed.iterrows():
        lines.append(
            f"- target {row['target_lapse_proportion']:.2%}: fast-bin lapse {row['fast_bin_lapse_proportion_mean']:.4f}, "
            f"slow-bin lapse {row['slow_bin_lapse_proportion_mean']:.4f}, congruent fast error {row['congruent_fast_error_rate_mean']:.4f}."
        )
    lines.extend(
        [
            "",
            "## 4. Phase-Locked vs Phase-Random",
            f"Mean locked-minus-random fast-bin lapse proportion: {locked_mean:.4f}.",
            f"Mean locked-minus-random fast selectivity: {selectivity_mean:.4f}.",
            f"Mean locked-minus-random congruent fast error rate: {err_mean:.4f}.",
            "",
            "Top paired settings by fast selectivity:",
        ]
    )
    for _, row in best.iterrows():
        lines.append(
            f"- target {row['target_lapse_proportion']:.2%}, f={row['frequency_hz']:.0f} Hz, "
            f"m={row['modulation_depth']:.1f}, t_peak={row['t_peak_s']:.3f}s: "
            f"fast selectivity diff {row['fast_selectivity_locked_minus_random']:.4f}, "
            f"congruent fast error diff {row['congruent_fast_error_rate_locked_minus_random']:.4f}."
        )
    lines.extend(
        [
            "",
            "## 5. Interpretation",
            "CAF RMSE is treated here only as a protective diagnostic, not as the pilot selection target.",
            f"Recommendation: {recommendation}",
        ]
    )
    (out_root / "pilot_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = OUT_PARENT / f"ww_response_level_rhythmic_lapse_minimal_pilot_{timestamp}"
    table_dir = out_root / "tables"
    out_root.mkdir(parents=True, exist_ok=False)
    table_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "run_manifest.csv"

    trials, _ = base.load_inputs()
    human_df = base.make_source_df(trials, "human", "true_rt", "human_choice", "human_correct")
    no_lapse_df = base.make_source_df(trials, "no_lapse", "pred_rt", "normal_choice", "model_correct")
    human_caf = base.model_caf(human_df, "human")
    no_lapse_caf = base.model_caf(no_lapse_df, "no_lapse")

    manifest = planned_runs(trials)
    write_manifest(manifest, manifest_path)
    (out_root / "run_config.json").write_text(
        json.dumps(
            {
                "analysis": "minimal WW response-level rhythmic lapse pilot",
                "created_at": timestamp,
                "dt_s": base.DT_S,
                "time_unit": "seconds",
                "model_families": ["no_lapse", "fixed_hazard", "phase_locked", "phase_random"],
                "excluded_model_families": ["early_window"],
                "targets": TARGETS,
                "frequency_hz": FREQUENCIES_HZ,
                "modulation_depth": MOD_DEPTHS,
                "t_peak_s": T_PEAKS_S,
                "t_min_s": T_MIN_S,
                "seeds": SEEDS,
                "n_planned_runs": int(len(manifest)),
                "validity_rule": "pilot_summary.md is written only after all planned runs complete successfully.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    metric_rows = []
    bin_rows = []
    partial_metrics = table_dir / "pilot_metrics_partial_completed.csv"
    partial_bins = table_dir / "lapse_by_rt_bin_partial_completed.csv"

    for idx, run in manifest.iterrows():
        run_id = int(run["run_id"])
        manifest.loc[idx, "status"] = "running"
        manifest.loc[idx, "started_at"] = now()
        write_manifest(manifest, manifest_path)
        try:
            params = params_from_row(run)
            seed = int(run["seed"])
            if params["model_family"] == "no_lapse":
                df = no_lapse_df.copy()
                caf = no_lapse_caf
            else:
                df = base.simulate_lapse(trials, params, seed)
                caf = base.model_caf(df, str(params["model_family"]))
            metric = base.metric_row(df, human_df, caf, human_caf, params, seed, "minimal_pilot")
            metric["run_id"] = run_id
            metric_rows.append(metric)
            bin_rows.append(lapse_by_rt_bin(df, params, seed, run_id))
            pd.DataFrame(metric_rows).to_csv(partial_metrics, index=False)
            pd.concat(bin_rows, ignore_index=True).to_csv(partial_bins, index=False)
            manifest.loc[idx, "status"] = "completed"
            manifest.loc[idx, "completed_at"] = now()
        except Exception as exc:  # pragma: no cover - audit path
            manifest.loc[idx, "status"] = "failed"
            manifest.loc[idx, "completed_at"] = now()
            manifest.loc[idx, "error"] = f"{exc}\n{traceback.format_exc()}"
        write_manifest(manifest, manifest_path)

    if not manifest["status"].eq("completed").all():
        (out_root / "RUN_FAILED.md").write_text(
            "Minimal pilot did not complete cleanly. See run_manifest.csv and partial result files.\n",
            encoding="utf-8",
        )
        print(out_root)
        sys.exit(1)

    metrics = pd.DataFrame(metric_rows).sort_values("run_id")
    bins = pd.concat(bin_rows, ignore_index=True).sort_values(["run_id", "rt_bin"])
    agg = aggregate_metrics(metrics)
    paired = paired_phase_summary(agg)

    metrics.to_csv(table_dir / "pilot_metrics.csv", index=False)
    bins.to_csv(table_dir / "lapse_by_rt_bin.csv", index=False)
    agg.to_csv(table_dir / "pilot_metrics_aggregated.csv", index=False)
    paired.to_csv(table_dir / "phase_locked_vs_random_paired_differences.csv", index=False)

    write_summary(out_root, manifest, metrics, agg, paired)
    print(out_root)


if __name__ == "__main__":
    main()
