#!/usr/bin/env python3
"""Plot held-out RT, CAF, fast-error, and lag diagnostics for continuous rank-1."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def equal_subject_hist(df: pd.DataFrame, rt_col: str, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    densities, centers = [], (bins[:-1] + bins[1:]) / 2
    for _, g in df.groupby("user_id", sort=False):
        x = pd.to_numeric(g[rt_col], errors="coerce").dropna().to_numpy(float)
        if len(x):
            h, _ = np.histogram(x, bins=bins, density=True)
            densities.append(h)
    return centers, np.nanmean(np.asarray(densities), axis=0)


def caf_table(df: pd.DataFrame, rt_col: str, correct_col: str, edges: np.ndarray) -> pd.DataFrame:
    rows = []
    for uid, g in df.groupby("user_id", sort=False):
        g = g[np.isfinite(pd.to_numeric(g[rt_col], errors="coerce"))].copy()
        g["bin"] = pd.cut(g[rt_col], bins=edges, labels=False, include_lowest=True)
        for b, z in g.groupby("bin", observed=True):
            if len(z):
                rows.append({"user_id": uid, "bin": int(b), "rt_ms": float(z[rt_col].median() * 1000), "accuracy": float(z[correct_col].mean())})
    return pd.DataFrame(rows).groupby("bin", as_index=False).agg(rt_ms=("rt_ms", "mean"), accuracy=("accuracy", "mean"), n_subjects=("user_id", "nunique"))


def lag_plot(ax: plt.Axes, root: Path) -> None:
    lag = pd.read_csv(root / "holdout_lag_metrics.csv")
    colors = {"ordered": "#c46a2b", "shuffled": "#6b4c9a", "null": "#777777"}
    labels = {"ordered": "rank-1: real order", "shuffled": "rank-1: shuffled", "null": "no history"}
    for condition in ["null", "ordered", "shuffled"]:
        p = lag[lag.condition.eq(condition)].sort_values("lag")
        if len(p): ax.plot(p.lag, p.error_risk_delta_after_previous_error, "o-", color=colors[condition], label=labels[condition])
    human = np.array([.0474, .0301, .0263, .0250, .0132])
    ax.plot(np.arange(1, 6), human, "k--", lw=1.8, label="human target")
    ax.axhline(0, color="#999999", lw=.8); ax.set(xticks=[1,2,3,4,5], xlabel="Lag (trials)", ylabel="Current error risk difference")
    ax.set_title("Serial error effect in held-out sessions"); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=.2)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--result-dir", type=Path, required=True); args = ap.parse_args()
    root = args.result_dir.resolve()
    ordered = pd.read_csv(root / "rank1_ordered_trial_level.csv.gz", low_memory=False)
    null = pd.read_csv(root / "rank1_null_trial_level.csv.gz", low_memory=False)
    shuffled = pd.read_csv(root / "rank1_shuffled_trial_level.csv.gz", low_memory=False)
    ordered = ordered[~ordered.is_training.astype(bool) & ordered.crossed.astype(bool)].copy()
    null = null[~null.is_training.astype(bool) & null.crossed.astype(bool)].copy()
    shuffled = shuffled[~shuffled.is_training.astype(bool) & shuffled.crossed.astype(bool)].copy()
    human = ordered.copy(); human["human_rt_model"] = human.human_rt; human["human_correct_model"] = human.human_correct
    # Common physical RT boundaries are defined by held-out human RTs.
    edges = np.quantile(human.human_rt.to_numpy(float), np.linspace(0, 1, 6)); edges[0] = 0.0; edges[-1] = max(edges[-1], 2.5)
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 260, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    # RT distribution, equal weight per participant.
    bins = np.linspace(0, 2.2, 45)
    for df, col, label, rt in [(human, "#20252b", "Human", "human_rt"), (null, "#777777", "No history", "pred_rt"), (ordered, "#c46a2b", "Rank-1 real order", "pred_rt"), (shuffled, "#6b4c9a", "Rank-1 shuffled", "pred_rt")]:
        x, y = equal_subject_hist(df, rt, bins); axes[0,0].plot(x*1000, y, color=col, lw=2, label=label)
    axes[0,0].set(xlabel="RT (ms)", ylabel="Density", title="Held-out RT distribution"); axes[0,0].legend(frameon=False, fontsize=8); axes[0,0].grid(alpha=.2)
    # CAF: model and human correctness with common human RT coordinates.
    for df, rt, correct, col, label in [(human, "human_rt", "human_correct", "#20252b", "Human"), (null, "pred_rt", "model_correct", "#777777", "No history"), (ordered, "pred_rt", "model_correct", "#c46a2b", "Rank-1"), (shuffled, "pred_rt", "model_correct", "#6b4c9a", "Shuffled")]:
        t = caf_table(df, rt, correct, edges); axes[0,1].plot(t.rt_ms, t.accuracy, "o-", color=col, label=label)
    axes[0,1].set(xlabel="Actual RT coordinate (ms)", ylabel="Accuracy", title="CAF on held-out trials"); axes[0,1].set_ylim(0.45, 1.02); axes[0,1].legend(frameon=False, fontsize=8); axes[0,1].grid(alpha=.2)
    # Fast-error pattern: incongruent error probability by physical RT bin.
    for df, rt, correct, col, label in [(human, "human_rt", "human_correct", "#20252b", "Human"), (null, "pred_rt", "model_correct", "#777777", "No history"), (ordered, "pred_rt", "model_correct", "#c46a2b", "Rank-1"), (shuffled, "pred_rt", "model_correct", "#6b4c9a", "Shuffled")]:
        scoped = df[df.congruency.astype(int).eq(1)].copy(); scoped["error"] = ~scoped[correct].astype(bool)
        t = caf_table(scoped, rt, "error", edges); axes[1,0].plot(t.rt_ms, t.accuracy, "o-", color=col, label=label)
    axes[1,0].set(xlabel="Actual RT coordinate (ms)", ylabel="Incongruent error probability", title="Fast-error pattern"); axes[1,0].set_ylim(0, .35); axes[1,0].legend(frameon=False, fontsize=8); axes[1,0].grid(alpha=.2)
    lag_plot(axes[1,1], root)
    fig.suptitle("Continuous rank-1: participant/session held-out diagnostics", fontsize=14, y=.995); fig.tight_layout()
    fig.savefig(root / "fig_continuous_rank1_holdout_overview.png", bbox_inches="tight"); fig.savefig(root / "fig_continuous_rank1_holdout_overview.pdf", bbox_inches="tight"); fig.savefig(root / "fig_continuous_rank1_holdout_overview.svg", bbox_inches="tight"); plt.close(fig)
    print(root / "fig_continuous_rank1_holdout_overview.png")


if __name__ == "__main__": main()
