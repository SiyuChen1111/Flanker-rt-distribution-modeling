import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


T0_GRID = [0.00, 0.10, 0.15, 0.20, 0.25, 0.30]
ALPHA_GRID = [1.0, 1.2, 1.4, 1.6]
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]


def find_prediction_files(results_root: Path) -> List[Path]:
    return sorted(
        p
        for p in results_root.glob("*/predictions*.npz")
        if p.name in {"predictions_smoke.npz", "predictions_neg_drt.npz"}
    )


def load_config(prediction_path: Path) -> Dict:
    config_path = prediction_path.parent / "config.json"
    if not config_path.exists():
        return {}
    with open(config_path, "r") as f:
        return json.load(f)


def describe(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    row = {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "skewness": float(stats.skew(values, bias=False)) if len(values) > 2 else np.nan,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }
    for q in QUANTILES:
        row[f"q{int(q * 100):02d}"] = float(np.quantile(values, q))
    return row


def condition_name(code: int) -> str:
    return "congruent" if int(code) == 0 else "incongruent"


def safe_hist(ax, values: np.ndarray, label: str, color: str, bins: np.ndarray) -> None:
    if len(values) == 0:
        return
    ax.hist(values, bins=bins, density=True, alpha=0.42, label=label, color=color)


def plot_overall_hist(true_rt: np.ndarray, model_rt: np.ndarray, title: str, output_path: Path) -> None:
    lo = float(min(np.quantile(true_rt, 0.005), np.quantile(model_rt, 0.005)))
    hi = float(max(np.quantile(true_rt, 0.995), np.quantile(model_rt, 0.995)))
    bins = np.linspace(lo, hi, 45)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    safe_hist(ax, true_rt, "human true_rt", "#222222", bins)
    safe_hist(ax, model_rt, "model RT", "#4C78A8", bins)
    ax.set_title(title)
    ax.set_xlabel("RT (seconds)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_grouped_hist(
    true_rt: np.ndarray,
    model_rt: np.ndarray,
    group: np.ndarray,
    groups: Iterable[Tuple[int, str]],
    title: str,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    lo = float(min(np.quantile(true_rt, 0.005), np.quantile(model_rt, 0.005)))
    hi = float(max(np.quantile(true_rt, 0.995), np.quantile(model_rt, 0.995)))
    bins = np.linspace(lo, hi, 40)
    for ax, (code, label) in zip(axes, groups):
        mask = group == code
        safe_hist(ax, true_rt[mask], "human", "#222222", bins)
        safe_hist(ax, model_rt[mask], "model", "#F58518", bins)
        ax.set_title(label)
        ax.set_xlabel("RT (seconds)")
    axes[0].set_ylabel("Density")
    axes[-1].legend(frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def score_config(model_rt: np.ndarray, true_rt: np.ndarray) -> Dict[str, float]:
    model_desc = describe(model_rt)
    human_desc = describe(true_rt)
    return {
        "human_model_mean_gap": model_desc["mean"] - human_desc["mean"],
        "human_model_q95_gap": model_desc["q95"] - human_desc["q95"],
        "human_model_skewness_gap": model_desc["skewness"] - human_desc["skewness"],
        "abs_mean_gap": abs(model_desc["mean"] - human_desc["mean"]),
        "abs_q95_gap": abs(model_desc["q95"] - human_desc["q95"]),
        "abs_skewness_gap": abs(model_desc["skewness"] - human_desc["skewness"]),
    }


def analyze_file(prediction_path: Path, output_root: Path) -> Tuple[List[Dict], List[Dict]]:
    data = np.load(prediction_path, allow_pickle=False)
    pred_rt = data["pred_rt"].astype(np.float64)
    true_rt = data["true_rt"].astype(np.float64)
    congruency = data["congruency"].astype(np.int64)
    pred_choice = data["pred_choice"].astype(np.int64)
    target_labels = data["target_labels"].astype(np.int64)

    config = load_config(prediction_path)
    readout_config = config.get("readout_config", {})
    config_t0 = float(readout_config.get("t0_seconds", 0.0))
    t0_mode = str(readout_config.get("t0_mode", "unknown"))
    t0_applied_in_readout = bool(t0_mode != "disabled" and config_t0 > 0.0)

    run_name = prediction_path.parent.name
    source = prediction_path.stem
    figure_dir = output_root / "figures" / f"{run_name}__{source}"
    figure_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict] = []
    best_rows: List[Dict] = []
    human_desc = describe(true_rt)

    transformed_configs = []
    for t0 in T0_GRID:
        for alpha in ALPHA_GRID:
            label = f"t0_{t0:.2f}_alpha_{alpha:.1f}"
            transformed_configs.append((label, t0, alpha, t0 + alpha * pred_rt))
    transformed_configs.insert(0, ("raw_pred_rt", 0.0, 1.0, pred_rt))
    transformed_configs.insert(1, ("configured_minus_t0_if_present", -config_t0, 1.0, np.maximum(pred_rt - config_t0, 0.0)))

    for label, t0, alpha, model_rt in transformed_configs:
        model_desc = describe(model_rt)
        row = {
            "run_name": run_name,
            "prediction_file": str(prediction_path),
            "source": source,
            "rt_variant": label,
            "added_t0_seconds": float(t0),
            "alpha": float(alpha),
            "config_t0_seconds": config_t0,
            "config_t0_mode": t0_mode,
            "pred_rt_likely_already_contains_t0": t0_applied_in_readout,
            "n_trials": int(len(pred_rt)),
        }
        for prefix, desc in [("model", model_desc), ("human", human_desc)]:
            for key, value in desc.items():
                row[f"{prefix}_{key}"] = value
        row.update(score_config(model_rt, true_rt))
        row["fit_score_abs_mean_q95_skew"] = (
            row["abs_mean_gap"] + row["abs_q95_gap"] + 0.10 * row["abs_skewness_gap"]
        )
        summary_rows.append(row)

    candidates = [r for r in summary_rows if r["prediction_file"] == str(prediction_path)]
    best_rows.extend(sorted(candidates, key=lambda r: r["fit_score_abs_mean_q95_skew"])[:10])

    raw_rt = pred_rt
    shifted_rt = pred_rt + config_t0 if config_t0 > 0 else pred_rt + 0.25
    best = min(candidates, key=lambda r: r["fit_score_abs_mean_q95_skew"])
    best_rt = best["added_t0_seconds"] + best["alpha"] * pred_rt

    plot_overall_hist(true_rt, raw_rt, f"{run_name} {source}: human vs raw pred_rt", figure_dir / "human_vs_raw_model_rt.png")
    plot_overall_hist(true_rt, shifted_rt, f"{run_name} {source}: human vs T0-shifted model", figure_dir / "human_vs_t0_shifted_model_rt.png")
    plot_overall_hist(true_rt, best_rt, f"{run_name} {source}: human vs best T0+scale model", figure_dir / "human_vs_best_t0_scale_model_rt.png")
    plot_grouped_hist(
        true_rt,
        best_rt,
        congruency,
        [(0, "congruent"), (1, "incongruent")],
        f"{run_name} {source}: RT by congruency",
        figure_dir / "rt_by_congruency_best_t0_scale.png",
    )
    correctness = (pred_choice == target_labels).astype(np.int64)
    plot_grouped_hist(
        true_rt,
        best_rt,
        correctness,
        [(1, "model correct"), (0, "model error")],
        f"{run_name} {source}: RT by model correct/error",
        figure_dir / "rt_by_correct_error_best_t0_scale.png",
    )
    return summary_rows, best_rows


def write_memo(summary: pd.DataFrame, best: pd.DataFrame, output_root: Path) -> None:
    available = summary[summary["rt_variant"] == "raw_pred_rt"].copy()
    already_t0 = bool(available["pred_rt_likely_already_contains_t0"].any())
    best_one = best.iloc[0]
    raw_best_run = available.sort_values("fit_score_abs_mean_q95_skew").iloc[0]
    memo = f"""# RT T0 / Scale Diagnostic

## Inputs read

- Prediction files under `artifacts/results/model/alternatives/dmc_var_ww/*/predictions_smoke.npz`.
- Prediction files under `artifacts/results/model/alternatives/dmc_var_ww/*/predictions_neg_drt.npz` when present.
- Matching `config.json` files for readout settings.

## Main finding

The saved `pred_rt` values are likely already post-T0 for the current DMC smoke runs. The configs use `t0_mode={raw_best_run['config_t0_mode']}` with `t0_seconds={raw_best_run['config_t0_seconds']:.2f}`, and the readout code applies T0 before saving predictions.

Best grid row by mean/q95/skewness score:

- run: `{best_one['run_name']}`
- source: `{best_one['source']}`
- variant: `{best_one['rt_variant']}`
- added T0: {best_one['added_t0_seconds']:.2f} s
- alpha: {best_one['alpha']:.2f}
- model mean gap: {best_one['human_model_mean_gap']:.4f} s
- model q95 gap: {best_one['human_model_q95_gap']:.4f} s
- model skewness gap: {best_one['human_model_skewness_gap']:.4f}

## Interpretation

- T0 is an additive shift. It moves the whole model RT distribution later by the same number of seconds, so it can improve mean RT but cannot create a larger right tail by itself.
- Alpha is a multiplicative scale. It stretches distances from zero and can enlarge upper quantiles, but it is still a global rescaling rather than a change in the decision process.
- If the model still has lower skewness or a weak q95 after the best T0/scale adjustment, the right-tail problem remains a dynamics/readout issue rather than only a display issue.
- The next mechanism-level candidates are accumulation noise, competition strength, threshold/stopping rules, and stochastic premature stopping.

## Outputs

- `rt_t0_scale_summary.csv`
- `rt_t0_scale_best_configs.csv`
- figures in `figures/`

## Reproduce

```bash
python code/scripts/analyze_rt_t0_scale_diagnostic.py
```
"""
    if not already_t0:
        memo += "\nNote: no positive fixed T0 was detected in at least some configs; inspect those runs separately.\n"
    (output_root / "rt_t0_scale_diagnostic.md").write_text(memo)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", default="artifacts/results/model/alternatives/dmc_var_ww")
    parser.add_argument("--output_dir", default="artifacts/results/model/diagnostics/rt_t0_scale")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_root = Path(args.results_root)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    all_summary: List[Dict] = []
    all_best: List[Dict] = []
    for prediction_path in find_prediction_files(results_root):
        summary_rows, best_rows = analyze_file(prediction_path, output_root)
        all_summary.extend(summary_rows)
        all_best.extend(best_rows)

    if not all_summary:
        raise FileNotFoundError(f"No prediction files found under {results_root}")

    summary_df = pd.DataFrame(all_summary)
    best_df = pd.DataFrame(all_best).sort_values(["fit_score_abs_mean_q95_skew", "run_name", "source"])
    summary_df.to_csv(output_root / "rt_t0_scale_summary.csv", index=False)
    best_df.to_csv(output_root / "rt_t0_scale_best_configs.csv", index=False)
    write_memo(summary_df, best_df, output_root)


if __name__ == "__main__":
    main()
