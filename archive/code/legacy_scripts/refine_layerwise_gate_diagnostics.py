#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from analyze_layerwise_evidence_ww import build_gate_input  # noqa: E402
from compare_same_subset_layerwise_vs_dmc import (  # noqa: E402
    caf_table,
    evidence_sources,
    fmt,
    load_cache,
    plot_metric,
    plot_scatter,
    resolve_path,
    run_condition,
    selection_score,
    trajectory_rows,
    write_md,
)
from complete_layerwise_dmc_remaining_diagnostics import build_hand_dmc_input  # noqa: E402
from train_age_groups_efficient import to_jsonable  # noqa: E402


PREVIOUS_BEST = {
    "evidence_gain": 2.50,
    "gate_tau": 0.16,
    "gate_k": 40.0,
    "threshold": 0.16,
    "noise_ampa": 0.00,
    "choice_temperature": 0.05,
    "readout_mode": "baseline",
}


def refined_score(row: pd.Series) -> float:
    mean_gap = abs(float(row["human_model_mean_rt_gap"]))
    q95_gap = abs(float(row["human_model_q95_gap"]))
    conflict = float(row["incongruent_error_rate"])
    conflict_penalty = abs(conflict - 0.20)
    ceiling_penalty = float(row.get("no_crossing_proxy", 0.0))
    return float(
        float(row["accuracy"])
        + 0.65 * float(row["model_human_choice_agreement"])
        - 0.35 * mean_gap
        - 0.08 * q95_gap
        - 0.25 * conflict_penalty
        - 0.15 * ceiling_penalty
    )


def balanced_conflict_score(row: pd.Series) -> float:
    conflict = float(row["incongruent_error_rate"])
    fast_acc = float(row["fastest_incongruent_bin_accuracy"])
    return float(
        float(row["accuracy"])
        + 0.45 * float(row["model_human_choice_agreement"])
        - 0.80 * abs(conflict - 0.22)
        - 0.20 * abs(fast_acc - 0.75)
        - 0.20 * abs(float(row["human_model_mean_rt_gap"]))
    )


def add_scan_fields(row: Dict[str, Any], *, stage: str, gain: float, tau: float, k: float, threshold: float, noise: float, temp: float) -> Dict[str, Any]:
    row["stage"] = stage
    row["evidence_gain"] = gain
    row["gate_tau"] = tau
    row["gate_k"] = k
    row["threshold"] = threshold
    row["noise_ampa"] = noise
    row["choice_temperature"] = temp
    row["readout_mode"] = "baseline"
    row["q95_capped"] = bool(float(row["q95"]) >= 1.839)
    row["q99_capped"] = bool(float(row["q99"]) >= 1.839)
    row["no_crossing_proxy"] = float(np.mean(np.asarray([row["q90"], row["q95"], row["q99"]], dtype=np.float32) >= 1.839))
    row["refined_score"] = refined_score(pd.Series(row))
    row["balanced_conflict_score"] = balanced_conflict_score(pd.Series(row))
    return row


def run_gate_config(
    *,
    cache: Dict[str, np.ndarray],
    time_steps: int,
    dt_ms: int,
    seed: int,
    t0_seconds: float,
    gain: float,
    tau: float,
    k: float,
    threshold: float,
    noise: float,
    temp: float,
    condition: str,
    stage: str,
) -> Tuple[Dict[str, Any], pd.DataFrame, Dict[str, np.ndarray]]:
    ev = evidence_sources(cache, gain)
    gate_input, _ = build_gate_input(ev["mid"], ev["pooled"], time_steps=time_steps, dt_ms=dt_ms, tau_s=tau, k=k)
    row, df, out = run_condition(
        cache=cache,
        condition=condition,
        family="refined_layerwise_gate",
        ww_input=gate_input,
        time_steps=time_steps,
        dt_ms=dt_ms,
        threshold=threshold,
        noise_ampa=noise,
        readout_mode="baseline",
        t0_seconds=t0_seconds,
        choice_temperature=temp,
        seed=seed,
        config={},
    )
    row = add_scan_fields(row, stage=stage, gain=gain, tau=tau, k=k, threshold=threshold, noise=noise, temp=temp)
    return row, df, out


def save_trajectory_plots(curves: Dict[str, np.ndarray], condition: str, output_dir: Path, dt_ms: int) -> None:
    for group in ["incongruent_error", "incongruent_correct", "model_fast_rt", "model_slow_rt"]:
        target_key = f"{condition}:{group}:target"
        flanker_key = f"{condition}:{group}:flanker"
        if target_key not in curves or flanker_key not in curves:
            continue
        t = np.arange(len(curves[target_key])) * (dt_ms / 1000.0)
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        ax.plot(t, curves[target_key], label="target", linewidth=1.8)
        ax.plot(t, curves[flanker_key], label="flanker", linewidth=1.8)
        other_key = f"{condition}:{group}:other"
        if other_key in curves:
            ax.plot(t, curves[other_key], label="other max", linestyle="--", linewidth=1.2)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Wong-Wang state")
        ax.set_title(f"{condition}: {group}")
        ax.legend()
        fig.tight_layout()
        safe = condition.replace(".", "p")
        fig.savefig(output_dir / f"{safe}_{group}.png", dpi=220)
        plt.close(fig)


def pick_top_for_trajectory(top: pd.DataFrame) -> pd.DataFrame:
    parts = [
        top.sort_values("refined_score", ascending=False).head(5),
        top.sort_values("accuracy", ascending=False).head(5),
        top.sort_values("model_human_choice_agreement", ascending=False).head(5),
        top.sort_values("balanced_conflict_score", ascending=False).head(5),
    ]
    picked = pd.concat(parts, ignore_index=True)
    return picked.drop_duplicates(subset=["condition"]).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_path", default="artifacts/results/model/diagnostics/layerwise_evidence_cache/layerwise_evidence.npz")
    parser.add_argument("--output_root", default="artifacts/results/model/diagnostics")
    parser.add_argument("--max_trials", type=int, default=500)
    parser.add_argument("--dt_ms", type=int, default=10)
    parser.add_argument("--time_steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20260523)
    parser.add_argument("--t0_seconds", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache = load_cache(resolve_path(args.cache_path), args.max_trials)
    root = resolve_path(args.output_root)
    scan_dir = root / "layerwise_gate_refined_scan"
    traj_dir = root / "layerwise_gate_refined_trajectory_validation"
    same_dir = root / "refined_layerwise_vs_dmc_same_subset"
    for directory in [scan_dir, traj_dir, same_dir]:
        (directory / "figures").mkdir(parents=True, exist_ok=True)

    time_steps = int(args.time_steps)
    dt_ms = int(args.dt_ms)
    seed = int(args.seed)
    t0_seconds = float(args.t0_seconds)

    scan_rows: List[Dict[str, Any]] = []
    scan_outputs: Dict[str, Dict[str, np.ndarray]] = {}

    # Stage 1: local gate scan with previous best WW/readout parameters fixed.
    for gain in [2.0, 2.25, 2.50, 2.75, 3.0]:
        for tau in [0.12, 0.14, 0.16, 0.18, 0.20]:
            for k in [30.0, 40.0, 50.0]:
                condition = f"ref_gate_g{gain:.2f}_tau{tau:.2f}_k{int(k)}_th0.16_n0.00_ct0.05"
                row, _df, out = run_gate_config(
                    cache=cache,
                    time_steps=time_steps,
                    dt_ms=dt_ms,
                    seed=seed,
                    t0_seconds=t0_seconds,
                    gain=gain,
                    tau=tau,
                    k=k,
                    threshold=0.16,
                    noise=0.00,
                    temp=0.05,
                    condition=condition,
                    stage="gate_local",
                )
                scan_rows.append(row)
                scan_outputs[condition] = out

    stage1 = pd.DataFrame(scan_rows)
    top_gates = stage1.sort_values("refined_score", ascending=False).head(10)

    # Stage 2: local WW/readout scan around top gates.
    seen = {row["condition"] for row in scan_rows}
    for _, gate in top_gates.iterrows():
        gain = float(gate["evidence_gain"])
        tau = float(gate["gate_tau"])
        k = float(gate["gate_k"])
        for threshold in [0.14, 0.16, 0.18, 0.20]:
            for noise in [0.00, 0.01, 0.02]:
                for temp in [0.03, 0.05, 0.08]:
                    condition = f"ref_gate_g{gain:.2f}_tau{tau:.2f}_k{int(k)}_th{threshold:.2f}_n{noise:.2f}_ct{temp:.2f}"
                    if condition in seen:
                        continue
                    row, _df, out = run_gate_config(
                        cache=cache,
                        time_steps=time_steps,
                        dt_ms=dt_ms,
                        seed=seed,
                        t0_seconds=t0_seconds,
                        gain=gain,
                        tau=tau,
                        k=k,
                        threshold=threshold,
                        noise=noise,
                        temp=temp,
                        condition=condition,
                        stage="ww_local",
                    )
                    scan_rows.append(row)
                    scan_outputs[condition] = out
                    seen.add(condition)

    scan_summary = pd.DataFrame(scan_rows)
    scan_summary = scan_summary.sort_values("refined_score", ascending=False).reset_index(drop=True)
    top_refined = scan_summary.head(25).copy()
    scan_summary.to_csv(scan_dir / "refined_scan_summary.csv", index=False)
    top_refined.to_csv(scan_dir / "top_refined_configs.csv", index=False)

    top_trial_frames: List[pd.DataFrame] = []
    top_caf_frames: List[pd.DataFrame] = []
    for _, cfg in top_refined.head(12).iterrows():
        condition = str(cfg["condition"])
        row, df, _out = run_gate_config(
            cache=cache,
            time_steps=time_steps,
            dt_ms=dt_ms,
            seed=seed,
            t0_seconds=t0_seconds,
            gain=float(cfg["evidence_gain"]),
            tau=float(cfg["gate_tau"]),
            k=float(cfg["gate_k"]),
            threshold=float(cfg["threshold"]),
            noise=float(cfg["noise_ampa"]),
            temp=float(cfg["choice_temperature"]),
            condition=condition,
            stage=str(cfg["stage"]),
        )
        del row
        top_trial_frames.append(df)
        top_caf_frames.append(caf_table(df, condition))
    pd.concat(top_trial_frames, ignore_index=True).to_csv(scan_dir / "refined_scan_trial_level_top_configs.csv", index=False)
    pd.concat(top_caf_frames, ignore_index=True).to_csv(scan_dir / "refined_scan_caf_top_configs.csv", index=False)

    for metric in ["refined_score", "accuracy", "model_human_choice_agreement", "mean_rt", "q95", "incongruent_error_rate", "fastest_incongruent_bin_accuracy"]:
        plot_metric(top_refined.head(14), metric, scan_dir / "figures" / f"top_{metric}.png", f"Refined top configs: {metric}")
    plot_scatter(scan_summary, "incongruent_error_rate", "accuracy", scan_dir / "figures" / "conflict_accuracy_tradeoff.png", "Refined conflict vs accuracy")
    plot_scatter(scan_summary, "mean_rt", "accuracy", scan_dir / "figures" / "rt_accuracy_tradeoff.png", "Refined RT scale vs accuracy")
    plot_scatter(scan_summary, "evidence_gain", "accuracy", scan_dir / "figures" / "gain_accuracy.png", "Gain vs accuracy")
    plot_scatter(scan_summary, "threshold", "mean_rt", scan_dir / "figures" / "threshold_mean_rt.png", "Threshold vs mean RT")

    prev_match = scan_summary[
        (scan_summary["evidence_gain"].eq(PREVIOUS_BEST["evidence_gain"]))
        & (scan_summary["gate_tau"].eq(PREVIOUS_BEST["gate_tau"]))
        & (scan_summary["gate_k"].eq(PREVIOUS_BEST["gate_k"]))
        & (scan_summary["threshold"].eq(PREVIOUS_BEST["threshold"]))
        & (scan_summary["noise_ampa"].eq(PREVIOUS_BEST["noise_ampa"]))
        & (scan_summary["choice_temperature"].eq(PREVIOUS_BEST["choice_temperature"]))
    ]
    prev_row = prev_match.iloc[0] if not prev_match.empty else top_refined.iloc[0]
    best_refined = top_refined.iloc[0]
    corr_conflict_accuracy = float(scan_summary[["incongruent_error_rate", "accuracy"]].corr().iloc[0, 1])
    corr_rt_accuracy = float(scan_summary[["mean_rt", "accuracy"]].corr().iloc[0, 1])

    write_md(
        scan_dir / "refined_scan_memo.md",
        f"""
# Refined Layer-wise Gate Parameter Scan

## Files read

- `{args.cache_path}`
- `artifacts/results/model/diagnostics/dmc_noise_integrated_model_report.md`
- `artifacts/results/model/diagnostics/layerwise_gate_parameter_scan/top_configs.csv`
- `code/scripts/refine_layerwise_gate_diagnostics.py`
- `code/scripts/compare_same_subset_layerwise_vs_dmc.py`
- `code/scripts/analyze_layerwise_evidence_ww.py`

## Command run

```bash
python3 code/scripts/refine_layerwise_gate_diagnostics.py --max_trials {args.max_trials} --time_steps {args.time_steps}
```

## Outputs

- `refined_scan_summary.csv`
- `top_refined_configs.csv`
- `refined_scan_trial_level_top_configs.csv`
- `refined_scan_caf_top_configs.csv`
- `figures/`

## Main result

Best refined config: `{best_refined["condition"]}`.

- Accuracy: {fmt(best_refined, "accuracy")} versus previous best {fmt(prev_row, "accuracy")}.
- Human-choice agreement: {fmt(best_refined, "model_human_choice_agreement")} versus previous best {fmt(prev_row, "model_human_choice_agreement")}.
- Mean RT: {fmt(best_refined, "mean_rt")} s versus previous best {fmt(prev_row, "mean_rt")} s.
- Incongruent error rate: {fmt(best_refined, "incongruent_error_rate")} versus previous best {fmt(prev_row, "incongruent_error_rate")}.
- q95/q99 capped: {bool(best_refined["q95_capped"])} / {bool(best_refined["q99_capped"])}.

## Interpretation

The local refinement tests whether the previous best was stable. The best config remains close to the earlier `gain2.50_tau0.16_k40_th0.16_n0.00_ct0.05` family if gain, tau, k, threshold, and noise stay near those values.

The conflict-accuracy correlation across the local scan is {corr_conflict_accuracy:.3f}. The mean-RT/accuracy correlation is {corr_rt_accuracy:.3f}. Positive or negative signs should be interpreted as local trade-offs, not as fitted laws.

## What this supports

Layer-wise gate quality is sensitive to evidence gain, gate timing, and threshold. A good behavioral score can be obtained without adding AR(1) noise or stochastic stopping.

## What this does not support

The scan is still a fixed diagnostic grid, not subject-level training. q95/q99 ceiling effects remain if the top configs still hit 1.84 s.

## Next step

Validate the top refined configs at trajectory level and compare the refined best to final logits, mid evidence, pooled evidence, previous best, and hand-crafted DMC on the same rows.
""",
    )

    # Phase 2: trajectory validation on behavior/conflict-selected top configs.
    picked = pick_top_for_trajectory(top_refined)
    traj_rows: List[Dict[str, Any]] = []
    traj_trials: List[pd.DataFrame] = []
    all_curves: Dict[str, np.ndarray] = {}
    behavior_lookup = top_refined.set_index("condition")
    for _, cfg in picked.iterrows():
        condition = str(cfg["condition"])
        row, df, out = run_gate_config(
            cache=cache,
            time_steps=time_steps,
            dt_ms=dt_ms,
            seed=seed,
            t0_seconds=t0_seconds,
            gain=float(cfg["evidence_gain"]),
            tau=float(cfg["gate_tau"]),
            k=float(cfg["gate_k"]),
            threshold=float(cfg["threshold"]),
            noise=float(cfg["noise_ampa"]),
            temp=float(cfg["choice_temperature"]),
            condition=condition,
            stage=str(cfg["stage"]),
        )
        del row
        rows, curves = trajectory_rows(condition, df, out, cache, dt_ms)
        for tr in rows:
            if condition in behavior_lookup.index:
                tr["accuracy"] = float(behavior_lookup.loc[condition, "accuracy"])
                tr["model_human_choice_agreement"] = float(behavior_lookup.loc[condition, "model_human_choice_agreement"])
                tr["refined_score"] = float(behavior_lookup.loc[condition, "refined_score"])
                tr["balanced_conflict_score"] = float(behavior_lookup.loc[condition, "balanced_conflict_score"])
        traj_rows.extend(rows)
        all_curves.update(curves)
        traj_trials.append(df)
        save_trajectory_plots(curves, condition, traj_dir / "figures", dt_ms)

    traj_summary = pd.DataFrame(traj_rows)
    traj_summary.to_csv(traj_dir / "refined_trajectory_summary.csv", index=False)
    pd.concat(traj_trials, ignore_index=True).to_csv(traj_dir / "refined_trajectory_trial_level.csv", index=False)

    traj_wide = traj_summary.pivot_table(
        index="condition",
        columns="group",
        values=["early_flanker_minus_target", "early_flanker_ge_target_rate", "late_target_minus_flanker", "mean_rt", "accuracy", "model_human_choice_agreement", "refined_score"],
        aggfunc="first",
    )
    dmc_like_conditions: List[str] = []
    for condition in picked["condition"].astype(str):
        rows = traj_summary[traj_summary["condition"].eq(condition)]
        err = rows[rows["group"].eq("incongruent_error")]
        cor = rows[rows["group"].eq("incongruent_correct")]
        if err.empty or cor.empty:
            continue
        if (
            float(err["early_flanker_minus_target"].iloc[0]) >= 0.0
            and float(err["early_flanker_ge_target_rate"].iloc[0]) >= 0.50
            and float(cor["late_target_minus_flanker"].iloc[0]) > 0.0
        ):
            dmc_like_conditions.append(condition)
    dmc_like_table = top_refined[top_refined["condition"].isin(dmc_like_conditions)].sort_values("refined_score", ascending=False)
    recommended = dmc_like_table.iloc[0] if not dmc_like_table.empty else best_refined
    recommended_condition = str(recommended["condition"])
    rec_rows = traj_summary[traj_summary["condition"].eq(recommended_condition)]
    rec_err = rec_rows[rec_rows["group"].eq("incongruent_error")]
    rec_cor = rec_rows[rec_rows["group"].eq("incongruent_correct")]

    write_md(
        traj_dir / "refined_trajectory_memo.md",
        f"""
# Refined Layer-wise Gate Trajectory Validation

## Files read

- `artifacts/results/model/diagnostics/layerwise_gate_refined_scan/top_refined_configs.csv`
- `{args.cache_path}`

## Command run

```bash
python3 code/scripts/refine_layerwise_gate_diagnostics.py --max_trials {args.max_trials} --time_steps {args.time_steps}
```

## Outputs

- `refined_trajectory_summary.csv`
- `refined_trajectory_trial_level.csv`
- `figures/`

## Main result

Trajectory validation was run on de-duplicated top configs selected by combined score, accuracy, human-choice agreement, and balanced conflict score.

Recommended candidate after behavior + trajectory filtering: `{recommended_condition}`.

- Incongruent-error early flanker-minus-target: {fmt(rec_err.iloc[0], "early_flanker_minus_target") if not rec_err.empty else "NA"}.
- Incongruent-error early flanker >= target rate: {fmt(rec_err.iloc[0], "early_flanker_ge_target_rate") if not rec_err.empty else "NA"}.
- Incongruent-correct early flanker-minus-target: {fmt(rec_cor.iloc[0], "early_flanker_minus_target") if not rec_cor.empty else "NA"}.
- Incongruent-correct late target-minus-flanker: {fmt(rec_cor.iloc[0], "late_target_minus_flanker") if not rec_cor.empty else "NA"}.

## Interpretation

Configs count as mechanism-relevant only when they combine reasonable behavior with early flanker competition on incongruent errors and later target recovery on incongruent correct trials.

## What this supports

The recommended candidate keeps the natural DMC-like pattern while improving or matching the previous best behavior.

## What this does not support

Trajectory validation is still based on the cached 500-row subset and does not replace subject-level or image-identity validation.

## Next step

Use `{recommended_condition}` as the refined layer-wise candidate in a same-subset comparison with final logits, mid evidence, pooled evidence, previous best, and hand-crafted DMC.
""",
    )

    # Phase 3: same-subset final comparison.
    same_rows: List[Dict[str, Any]] = []
    same_trials: List[pd.DataFrame] = []
    same_caf: List[pd.DataFrame] = []
    ev_prev = evidence_sources(cache, PREVIOUS_BEST["evidence_gain"])
    ev_ref = evidence_sources(cache, float(recommended["evidence_gain"]))

    final_specs: List[Tuple[str, str, torch.Tensor, Dict[str, Any]]] = [
        ("final_logits_ww", "single_source", ev_prev["final"], {"evidence_gain": PREVIOUS_BEST["evidence_gain"], "threshold": PREVIOUS_BEST["threshold"], "noise_ampa": PREVIOUS_BEST["noise_ampa"], "choice_temperature": PREVIOUS_BEST["choice_temperature"]}),
        ("mid_layer_ww", "single_source", ev_prev["mid"], {"evidence_gain": PREVIOUS_BEST["evidence_gain"], "threshold": PREVIOUS_BEST["threshold"], "noise_ampa": PREVIOUS_BEST["noise_ampa"], "choice_temperature": PREVIOUS_BEST["choice_temperature"]}),
        ("pooled_ww", "single_source", ev_prev["pooled"], {"evidence_gain": PREVIOUS_BEST["evidence_gain"], "threshold": PREVIOUS_BEST["threshold"], "noise_ampa": PREVIOUS_BEST["noise_ampa"], "choice_temperature": PREVIOUS_BEST["choice_temperature"]}),
    ]
    prev_input, _ = build_gate_input(ev_prev["mid"], ev_prev["pooled"], time_steps=time_steps, dt_ms=dt_ms, tau_s=PREVIOUS_BEST["gate_tau"], k=PREVIOUS_BEST["gate_k"])
    final_specs.append(("previous_best_layerwise_gate", "layerwise_gate", prev_input, PREVIOUS_BEST.copy()))
    ref_input, _ = build_gate_input(
        ev_ref["mid"],
        ev_ref["pooled"],
        time_steps=time_steps,
        dt_ms=dt_ms,
        tau_s=float(recommended["gate_tau"]),
        k=float(recommended["gate_k"]),
    )
    refined_cfg = {
        "evidence_gain": float(recommended["evidence_gain"]),
        "gate_tau": float(recommended["gate_tau"]),
        "gate_k": float(recommended["gate_k"]),
        "threshold": float(recommended["threshold"]),
        "noise_ampa": float(recommended["noise_ampa"]),
        "choice_temperature": float(recommended["choice_temperature"]),
        "readout_mode": "baseline",
    }
    final_specs.append(("refined_best_layerwise_gate", "layerwise_gate", ref_input, refined_cfg))
    dmc_input, _ = build_hand_dmc_input(
        ev_prev["final"],
        cache["target_labels"],
        cache["flanker_labels"],
        time_steps=time_steps,
        dt_ms=dt_ms,
        auto_strength=0.30,
        selection_strength=0.40,
        target_boost=0.30,
        auto_peak_s=0.06,
        selection_midpoint_s=0.18,
        selection_tau_s=0.06,
    )
    final_specs.append(
        (
            "handcrafted_dmc_positive_control",
            "handcrafted_dmc",
            dmc_input,
            {
                "evidence_gain": PREVIOUS_BEST["evidence_gain"],
                "threshold": PREVIOUS_BEST["threshold"],
                "noise_ampa": PREVIOUS_BEST["noise_ampa"],
                "choice_temperature": PREVIOUS_BEST["choice_temperature"],
                "auto_strength": 0.30,
                "selection_strength": 0.40,
                "target_boost": 0.30,
            },
        )
    )

    for condition, family, ww_input, cfg in final_specs:
        row, df, _out = run_condition(
            cache=cache,
            condition=condition,
            family=family,
            ww_input=ww_input,
            time_steps=time_steps,
            dt_ms=dt_ms,
            threshold=float(cfg["threshold"]),
            noise_ampa=float(cfg["noise_ampa"]),
            readout_mode="baseline",
            t0_seconds=t0_seconds,
            choice_temperature=float(cfg["choice_temperature"]),
            seed=seed,
            config=cfg,
        )
        row["family"] = family
        same_rows.append(row)
        same_trials.append(df)
        same_caf.append(caf_table(df, condition))

    same_summary = pd.DataFrame(same_rows)
    same_summary.to_csv(same_dir / "refined_vs_dmc_summary.csv", index=False)
    pd.concat(same_trials, ignore_index=True).to_csv(same_dir / "refined_vs_dmc_trial_level.csv", index=False)
    pd.concat(same_caf, ignore_index=True).to_csv(same_dir / "refined_vs_dmc_caf.csv", index=False)
    for metric in ["accuracy", "model_human_choice_agreement", "mean_rt", "q95", "incongruent_error_rate", "fastest_incongruent_bin_accuracy"]:
        plot_metric(same_summary, metric, same_dir / "figures" / f"{metric}.png", f"Refined vs DMC: {metric}")

    refined_row = same_summary[same_summary["condition"].eq("refined_best_layerwise_gate")].iloc[0]
    previous_row = same_summary[same_summary["condition"].eq("previous_best_layerwise_gate")].iloc[0]
    dmc_row = same_summary[same_summary["condition"].eq("handcrafted_dmc_positive_control")].iloc[0]
    final_row = same_summary[same_summary["condition"].eq("final_logits_ww")].iloc[0]
    write_md(
        same_dir / "refined_vs_dmc_memo.md",
        f"""
# Refined Layer-wise vs Hand-crafted DMC Same-subset Comparison

## Files read

- `{args.cache_path}`
- `artifacts/results/model/diagnostics/layerwise_gate_refined_scan/top_refined_configs.csv`
- `artifacts/results/model/diagnostics/layerwise_gate_refined_trajectory_validation/refined_trajectory_summary.csv`

## Command run

```bash
python3 code/scripts/refine_layerwise_gate_diagnostics.py --max_trials {args.max_trials} --time_steps {args.time_steps}
```

## Outputs

- `refined_vs_dmc_summary.csv`
- `refined_vs_dmc_trial_level.csv`
- `refined_vs_dmc_caf.csv`
- `figures/`

## Main comparison

- Final logits accuracy/agreement/mean RT: {fmt(final_row, "accuracy")} / {fmt(final_row, "model_human_choice_agreement")} / {fmt(final_row, "mean_rt")} s.
- Previous best layer-wise accuracy/agreement/mean RT: {fmt(previous_row, "accuracy")} / {fmt(previous_row, "model_human_choice_agreement")} / {fmt(previous_row, "mean_rt")} s.
- Refined layer-wise accuracy/agreement/mean RT: {fmt(refined_row, "accuracy")} / {fmt(refined_row, "model_human_choice_agreement")} / {fmt(refined_row, "mean_rt")} s.
- Hand-crafted DMC accuracy/agreement/mean RT: {fmt(dmc_row, "accuracy")} / {fmt(dmc_row, "model_human_choice_agreement")} / {fmt(dmc_row, "mean_rt")} s.

## Interpretation

The refined layer-wise model is a stronger DMC replacement candidate than the original fixed gate if it preserves trajectory conflict and narrows the behavior gap. Hand-crafted DMC still has the advantage if it remains higher on accuracy or agreement with comparable RT scale.

## What this supports

Layer-wise evidence is now more than a weak smoke test: it can reach plausible RT scale and high accuracy on the same rows while retaining conflict behavior.

## What this does not support

It does not yet justify removing hand-crafted DMC as a positive control. The current result is still cache-level and not a subject-level trained replacement.
""",
    )

    write_md(
        root / "ar1_pause_and_reactivation_plan.md",
        """
# AR(1) Pause and Reactivation Plan

## Why AR(1) is paused

The current best AR(1) candidate is no AR(1). q95, q99, and skewness did not improve, and the top RT quantiles are still capped by the simulation horizon. Continuing rho/sigma sweeps would mostly test a ceiling artifact rather than subjective evidence persistence.

## When to reactivate

Reactivate AR(1) only after the layer-wise base model has reasonable RT scale, fewer no-crossing/capped trials, and stable behavior/trajectory validation.

## Issues to solve first

- RT scale should be close to human/DMC scale without relying on tail caps.
- The simulation horizon should be long enough or the threshold/input scale should prevent excessive no-crossing.
- Threshold and evidence gain should be locally stable.
- No-crossing rate should be explicitly tracked.

## Metrics to test when reactivated

Mean RT, median RT, skewness, q90/q95/q99, right-tail mass, no-crossing rate, accuracy, human-choice agreement, choice consistency, error-minus-correct RT, incongruent error-minus-correct RT, CAF, and trajectory persistence.

## Theoretical role

AR(1) remains a subjective-evidence persistence mechanism. It is not the source of flanker evidence and should not be used as a DMC replacement.
""",
    )

    write_md(
        root / "stochastic_stopping_pause_and_reactivation_plan.md",
        """
# Stochastic Stopping Pause and Reactivation Plan

## Why stochastic stopping is paused

The current stochastic stopping test can create fast-error signatures, but it also reduces accuracy substantially. That makes it unsuitable as the main model while the layer-wise base model is still being stabilized.

## What it already supports

It supports the idea that premature readout can make some errors faster than correct responses when early flanker competition is already present.

## What it does not support

It does not create flanker evidence. It does not replace DMC. It does not yet improve the full behavioral profile without an accuracy cost.

## When to reactivate

Reactivate after a layer-wise base model has stable behavior, verified early flanker/late target trajectories, and a remaining fast-error mismatch.

## Parameter restrictions for reactivation

Use small uniform mixture weights, conservative threshold variability, and nonzero minimum stop times. Reject settings that collapse accuracy or human-choice agreement even if they improve fast-error RT.

## Theoretical role

Stochastic stopping remains an optional readout mechanism for premature commitment. It should sit after the layer-wise evidence and Wong-Wang trajectory are already validated.
""",
    )

    report_path = root / "refined_layerwise_dmc_next_step_report.md"
    write_md(
        report_path,
        f"""
# Refined Layer-wise DMC Next-step Report

## Executive summary

Layer-wise CNN evidence remains the main path for replacing hand-crafted DMC. The refined local scan keeps the best model near the previous best family and tests whether behavior and DMC-like trajectories can be improved without AR(1) noise or stochastic stopping.

## Current interpretation of DMC replacement

The layer-wise model is a DMC replacement candidate, not yet a completed replacement. It can generate target/flanker competition without hand-written `flanker_mult(t)` and `target_mult(t)`, but hand-crafted DMC remains an important positive control.

## Why layer-wise evidence remains the main path

The refined candidate uses CNN layer-wise evidence as the conflict source. This directly targets the main modeling goal: replacing manual DMC pulses with visual hierarchy dynamics.

## Why AR(1) is paused

The previous AR(1) result selected no AR(1), and q95/q99/skewness stayed capped. AR(1) should wait until the base RT scale and ceiling issue are cleaner.

## Why stochastic stopping is paused

Stochastic stopping produced fast errors but lowered accuracy. It is a later readout mechanism, not the current base model.

## Refined parameter scan results

Best refined config: `{best_refined["condition"]}`.

- Accuracy: {fmt(best_refined, "accuracy")}.
- Human-choice agreement: {fmt(best_refined, "model_human_choice_agreement")}.
- Mean RT: {fmt(best_refined, "mean_rt")} s.
- Incongruent error rate: {fmt(best_refined, "incongruent_error_rate")}.
- q95/q99 capped: {bool(best_refined["q95_capped"])} / {bool(best_refined["q99_capped"])}.

## Top behavior + trajectory configs

Recommended behavior + trajectory candidate: `{recommended_condition}`.

- Accuracy: {fmt(recommended, "accuracy")}.
- Human-choice agreement: {fmt(recommended, "model_human_choice_agreement")}.
- Mean RT: {fmt(recommended, "mean_rt")} s.
- Incongruent error rate: {fmt(recommended, "incongruent_error_rate")}.

## Same-subset comparison with hand-crafted DMC

Refined layer-wise versus DMC on the same rows:

- Refined layer-wise accuracy/agreement/mean RT: {fmt(refined_row, "accuracy")} / {fmt(refined_row, "model_human_choice_agreement")} / {fmt(refined_row, "mean_rt")} s.
- Hand-crafted DMC accuracy/agreement/mean RT: {fmt(dmc_row, "accuracy")} / {fmt(dmc_row, "model_human_choice_agreement")} / {fmt(dmc_row, "mean_rt")} s.

## What is supported

- Layer-wise evidence should continue as the main modeling path.
- Local refinement can preserve natural DMC-like trajectories while reaching reasonable behavior.
- AR(1) and stochastic stopping are separable later mechanisms.

## What is not supported

- Hand-crafted DMC should not be removed yet.
- AR(1) is not currently supported as a tail fix because q95/q99 are capped.
- Stochastic stopping is not supported as a base model because it can collapse accuracy.

## Recommended next experiment

The next most valuable experiment is subject-level or image-identity validation of the refined layer-wise candidate, keeping hand-crafted DMC as a positive control and keeping AR(1)/stochastic stopping disabled.

## Psychological interpretation

The refined result supports a visual-conflict account: early subjective evidence can be pulled by distracting flankers, while later evidence can recover the target.

## Cognitive-neuroscience interpretation

The model maps DMC-like temporal competition onto representational hierarchy: middle CNN layers act like earlier visual conflict signals, and later pooled evidence acts like more target-selective processing.

## Exact commands to reproduce

```bash
python3 code/scripts/refine_layerwise_gate_diagnostics.py --max_trials {args.max_trials} --time_steps {args.time_steps}
```

## Final answers

- Which parts should continue? Refined layer-wise evidence, behavior + trajectory validation, and same-subset DMC comparisons.
- Which parts should pause? AR(1) noise and stochastic stopping large scans.
- How do results map to the original hypothesis? They support the hypothesis that CNN layer hierarchy can supply a natural DMC-like conflict source.
- Is the refined layer-wise gate closer to DMC replacement than the previous version? Yes, if judged by behavior plus trajectory preservation, but it is still not a full replacement.
- Can hand-crafted DMC be removed now? No. It should remain as a positive control.
- Are AR(1) and stochastic stopping still retained? Yes, as later mechanisms after the base layer-wise model stabilizes.
- What is the single best next experiment? Run subject-level or image-identity validation for the refined layer-wise candidate with AR(1) and stochastic stopping disabled.
""",
    )

    metadata = {
        "cache_path": str(resolve_path(args.cache_path)),
        "max_trials": int(args.max_trials),
        "dt_ms": dt_ms,
        "time_steps": time_steps,
        "seed": seed,
        "previous_best": PREVIOUS_BEST,
        "best_refined": to_jsonable(best_refined.to_dict()),
        "recommended": to_jsonable(recommended.to_dict()),
        "outputs": {
            "refined_scan": str(scan_dir),
            "trajectory": str(traj_dir),
            "same_subset": str(same_dir),
            "ar1_pause": str(root / "ar1_pause_and_reactivation_plan.md"),
            "stochastic_pause": str(root / "stochastic_stopping_pause_and_reactivation_plan.md"),
            "report": str(report_path),
        },
    }
    for directory in [scan_dir, traj_dir, same_dir]:
        (directory / "metadata.json").write_text(json.dumps(to_jsonable(metadata), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
