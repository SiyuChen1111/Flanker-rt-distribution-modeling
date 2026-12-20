#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def resolve_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return Path.cwd() / path


def safe_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if len(values) else float("nan")


def summarize_prediction_frame(name: str, family: str, df: pd.DataFrame, source_path: str) -> Dict[str, Any]:
    pred_rt = df["pred_rt"].to_numpy(dtype=np.float32)
    true_rt = df["true_rt"].to_numpy(dtype=np.float32)
    target = df["target_label"].to_numpy(dtype=np.int64)
    response = df["response_label"].to_numpy(dtype=np.int64)
    pred_choice = df["pred_choice"].to_numpy(dtype=np.int64)
    congruency = df["congruency"].to_numpy(dtype=np.int64)
    correct = pred_choice == target
    human_correct = response == target
    incong = congruency == 1
    return {
        "condition": name,
        "family": family,
        "source_path": source_path,
        "n_trials": int(len(df)),
        "accuracy": float(correct.mean()),
        "human_accuracy": float(human_correct.mean()),
        "model_human_choice_agreement": float((pred_choice == response).mean()),
        "mean_rt": float(pred_rt.mean()),
        "median_rt": float(np.median(pred_rt)),
        "skewness": float(stats.skew(pred_rt)) if len(pred_rt) > 2 else float("nan"),
        "q90": float(np.quantile(pred_rt, 0.90)),
        "q95": float(np.quantile(pred_rt, 0.95)),
        "q99": float(np.quantile(pred_rt, 0.99)),
        "human_mean_rt": float(true_rt.mean()),
        "human_q95": float(np.quantile(true_rt, 0.95)),
        "human_model_mean_rt_gap": float(pred_rt.mean() - true_rt.mean()),
        "human_model_q95_gap": float(np.quantile(pred_rt, 0.95) - np.quantile(true_rt, 0.95)),
        "congruency_rt_gap": safe_mean(pred_rt[incong]) - safe_mean(pred_rt[~incong]),
        "human_congruency_rt_gap": safe_mean(true_rt[incong]) - safe_mean(true_rt[~incong]),
        "error_minus_correct_rt": safe_mean(pred_rt[~correct]) - safe_mean(pred_rt[correct]),
        "human_error_minus_correct_rt": safe_mean(true_rt[~human_correct]) - safe_mean(true_rt[human_correct]),
        "incongruent_error_rate": float((incong & ~correct).sum() / max(incong.sum(), 1)),
        "is_same_eval_subset_as_layerwise": False,
    }


def load_layerwise_conditions(single_path: Path) -> pd.DataFrame:
    single = pd.read_csv(single_path)
    keep = ["final", "pooled", "mid", "conv3", "conv4", "conv5"]
    single = single[single["condition"].isin(keep)].copy()
    single["family"] = "layerwise_single_source"
    single["source_path"] = str(single_path)
    single["is_same_eval_subset_as_layerwise"] = True
    return single


def load_dmc_predictions(dmc_root: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for predictions_path in sorted(dmc_root.glob("smoke_*/predictions*.npz")):
        data = np.load(predictions_path, allow_pickle=True)
        name = predictions_path.parent.name
        if predictions_path.name != "predictions_smoke.npz":
            name = f"{name}:{predictions_path.stem}"
        df = pd.DataFrame(
            {
                "pred_rt": data["pred_rt"],
                "pred_choice": data["pred_choice"],
                "target_label": data["target_labels"],
                "response_label": data["response_labels"],
                "congruency": data["congruency"],
                "true_rt": data["true_rt"],
            }
        )
        row = summarize_prediction_frame(name, "existing_dmc_positive_control", df, str(predictions_path))
        metrics_path = predictions_path.with_name(
            "metrics_neg_drt.json" if "neg_drt" in predictions_path.stem else "metrics_smoke.json"
        )
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            row["behavior_optimal_score"] = metrics.get("behavior_optimal_score")
            row["total_score"] = metrics.get("total_score")
        rows.append(row)
    return pd.DataFrame(rows)


def plot_comparison(summary: pd.DataFrame, output_dir: Path) -> None:
    plot_rows = summary[
        summary["condition"].isin(
            [
                "final",
                "mid",
                "pooled",
                "layer_gate_best",
                "smoke_a3_s4",
                "smoke_a3_s4_delayed",
                "smoke_a5_s3_neg_drt",
                "smoke_a5_s3_gated",
            ]
        )
    ].copy()
    plot_rows = plot_rows.sort_values(["family", "condition"])
    metrics = [
        ("accuracy", "Accuracy"),
        ("model_human_choice_agreement", "Human Choice Agreement"),
        ("mean_rt", "Mean RT (s)"),
        ("q95", "Q95 RT (s)"),
        ("incongruent_error_rate", "Incongruent Error Rate"),
        ("error_minus_correct_rt", "Error - Correct RT (s)"),
    ]
    for metric, ylabel in metrics:
        fig, ax = plt.subplots(figsize=(8.4, 4.4))
        colors = ["#4C78A8" if family.startswith("layerwise") else "#F58518" for family in plot_rows["family"]]
        ax.bar(plot_rows["condition"], plot_rows[metric], color=colors)
        ax.axhline(0.0, color="#333333", linewidth=1)
        ax.set_ylabel(ylabel)
        ax.set_title(f"DMC positive control vs layer-wise gate: {ylabel}")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(output_dir / f"comparison_{metric}.png", dpi=220)
        plt.close(fig)


def write_memo(output_path: Path, summary: pd.DataFrame, command: str) -> None:
    layer_gate = summary[summary["condition"].eq("layer_gate_best")].iloc[0]
    dmc = summary[summary["family"].eq("existing_dmc_positive_control")].copy()
    best_dmc = dmc.sort_values("behavior_optimal_score", ascending=False, na_position="last").iloc[0]
    memo = f"""# Layer-wise Gate vs DMC Positive Control

## Commands run

```bash
{command}
```

## Outputs

- `dmc_vs_layerwise_summary.csv`
- figures in `figures/`

## Important scope note

This is an existing-result positive-control comparison, not a same-subject same-row rerun. The layer-wise results use the 500-row layer-wise evidence cache; the DMC smoke predictions use their saved 1024-row evaluation subset. The comparison is useful for scale and behavioral signatures, but not a strict paired statistical test.

## Main comparison

- Best existing DMC positive control by saved behavior score: `{best_dmc['condition']}`.
- Best DMC accuracy: {best_dmc['accuracy']:.3f}; layer-wise gate accuracy: {layer_gate['accuracy']:.3f}.
- Best DMC human-choice agreement: {best_dmc['model_human_choice_agreement']:.3f}; layer-wise gate agreement: {layer_gate['model_human_choice_agreement']:.3f}.
- Best DMC mean RT: {best_dmc['mean_rt']:.3f}; layer-wise gate mean RT: {layer_gate['mean_rt']:.3f}.
- Best DMC incongruent error rate: {best_dmc['incongruent_error_rate']:.3f}; layer-wise gate incongruent error rate: {layer_gate['incongruent_error_rate']:.3f}.

## Interpretation

The current layer-wise gate produces conflict and incongruent errors without hand-written DMC pulses, but it is not yet competitive with the existing DMC smoke runs on RT scale or human-choice agreement. It should be treated as a mechanistic smoke success, not a behavioral replacement.

## What this supports

- CNN layer-wise evidence can supply a natural conflict source.
- A fixed layer-time gate is worth refining.

## What this does not support

- It does not yet replace DMC.
- It does not prove the layer-wise mechanism generalizes across subject-level or image-identity splits.
- It does not resolve RT-tail shape.

## Next recommended experiment

Run a same-subset comparison: evaluate final logits, middle-layer evidence, best fixed layer gate, and the current DMC positive control on the same rows with the same Wong-Wang/readout settings. If the layer gate still produces conflict but poor RT scale, test AR(1) noise and stochastic stopping as separate additions.
"""
    output_path.write_text(memo, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single_summary", default="artifacts/results/model/diagnostics/layerwise_evidence_ww_single_layer/single_layer_ww_summary.csv")
    parser.add_argument("--gate_best_trial", default="artifacts/results/model/diagnostics/layer_time_gate_ww/layer_time_gate_trial_level_best.csv")
    parser.add_argument("--dmc_root", default="artifacts/results/model/alternatives/dmc_var_ww")
    parser.add_argument("--output_dir", default="artifacts/results/model/diagnostics/layerwise_dmc_positive_control_comparison")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = resolve_path(args.output_dir)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    gate_trial = pd.read_csv(resolve_path(args.gate_best_trial))
    gate_summary = pd.DataFrame(
        [
            summarize_prediction_frame(
                "layer_gate_best",
                "layerwise_fixed_gate",
                gate_trial.rename(
                    columns={
                        "target_label": "target_label",
                        "response_label": "response_label",
                    }
                ),
                str(resolve_path(args.gate_best_trial)),
            )
        ]
    )
    gate_summary["is_same_eval_subset_as_layerwise"] = True
    layerwise = load_layerwise_conditions(resolve_path(args.single_summary))
    layerwise = pd.concat([layerwise, gate_summary], ignore_index=True, sort=False)
    dmc = load_dmc_predictions(resolve_path(args.dmc_root))
    summary = pd.concat([layerwise, dmc], ignore_index=True, sort=False)
    summary.to_csv(output_dir / "dmc_vs_layerwise_summary.csv", index=False)
    plot_comparison(summary, figure_dir)
    command = (
        "python3 code/scripts/compare_layerwise_gate_with_dmc_positive_control.py "
        f"--single_summary {args.single_summary} --gate_best_trial {args.gate_best_trial} --dmc_root {args.dmc_root}"
    )
    write_memo(output_dir / "dmc_vs_layerwise_memo.md", summary, command)


if __name__ == "__main__":
    main()
