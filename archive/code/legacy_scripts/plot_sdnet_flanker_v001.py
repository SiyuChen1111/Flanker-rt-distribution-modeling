#!/usr/bin/env python3
"""Create diagnostic visualizations for the verified SDNet Flanker pilot."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts/results/serial/sdnet_flanker_v001_verified"


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext, kwargs in (("png", {"dpi": 220}), ("pdf", {}), ("svg", {})):
        fig.savefig(path.with_suffix("." + ext), bbox_inches="tight", **kwargs)
    plt.close(fig)


def load_source(source: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    p = RUN / source
    g0 = pd.read_csv(p / "g0_trial_level.csv.gz", low_memory=False); g0["model"] = "G0"
    gh = pd.read_csv(p / "gh_trial_level.csv.gz", low_memory=False); gh["model"] = "GH"
    model = pd.concat([g0, gh], ignore_index=True)
    human = g0.drop_duplicates(["user_id", "row_index"])[["user_id", "row_index", "age_group", "segment_key", "human_rt", "human_correct", "congruency", "split"]].copy()
    human = human[human.split.eq("validation")].copy()
    model = model[model.split.eq("validation")].copy()
    return human, model, p


def rt_distribution(human: pd.DataFrame, model: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharex=False, sharey=False, constrained_layout=True)
    colors = {"Human": "#20252b", "G0": "#2f6f9f", "GH": "#c46a2b"}
    for ax, c in zip(axes, (0, 1)):
        for label, x in [("Human", human.loc[human.congruency.eq(c), "human_rt"]),
                         ("G0", model.loc[(model.model.eq("G0")) & (model.congruency.eq(c)) & model.committed.astype(bool), "pred_rt"]),
                         ("GH", model.loc[(model.model.eq("GH")) & (model.congruency.eq(c)) & model.committed.astype(bool), "pred_rt"])]:
            x = pd.to_numeric(x, errors="coerce").dropna().to_numpy()
            if not len(x): continue
            ax.hist(x, bins=35, density=True, histtype="step", linewidth=1.8, color=colors[label], label=label)
        ax.set_title("Congruent" if c == 0 else "Incongruent")
        ax.set_xlabel("RT (s)"); ax.set_ylabel("Density")
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    save(fig, out / "rt_distribution_by_congruency")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, c in zip(axes, (0, 1)):
        for label, x in [("Human", human.loc[human.congruency.eq(c), "human_rt"]),
                         ("G0", model.loc[(model.model.eq("G0")) & model.congruency.eq(c) & model.committed, "pred_rt"]),
                         ("GH", model.loc[(model.model.eq("GH")) & model.congruency.eq(c) & model.committed, "pred_rt"])]:
            x = pd.to_numeric(x, errors="coerce").dropna().to_numpy()
            if not len(x): continue
            x = np.sort(x); y = np.arange(1, len(x) + 1) / len(x)
            ax.plot(x, y, color=colors[label], linewidth=1.8, label=label)
        ax.set_title("Congruent" if c == 0 else "Incongruent"); ax.set_xlabel("RT (s)"); ax.set_ylabel("CDF"); ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    save(fig, out / "rt_cdf_by_congruency")


def caf_plot(model: pd.DataFrame, human: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    palette = {"Human": "#20252b", "G0": "#2f6f9f", "GH": "#c46a2b"}
    for ax, c in zip(axes, (0, 1)):
        for label, frame, rt, correct in [("Human", human, "human_rt", "human_correct"), ("G0", model[model.model.eq("G0")], "pred_rt", "model_correct"), ("GH", model[model.model.eq("GH")], "pred_rt", "model_correct")]:
            part = frame[frame.congruency.eq(c)].copy(); x = pd.to_numeric(part[rt], errors="coerce"); part = part.loc[x.notna()].copy(); part["_rt"] = x.loc[part.index]
            if part.empty: continue
            cells = np.array_split(part.sort_values("_rt").index.to_numpy(), 5)
            xs = [part.loc[idx, "_rt"].median() for idx in cells if len(idx)]
            ys = [part.loc[idx, correct].astype(bool).mean() for idx in cells if len(idx)]
            ax.plot(xs, ys, "o-", color=palette[label], linewidth=1.6, markersize=4, label=label)
        ax.set_title("Congruent" if c == 0 else "Incongruent"); ax.set_xlabel("Actual RT coordinate (s)"); ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.03); ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    save(fig, out / "caf_actual_rt_coordinates")


def delta_plot(model: pd.DataFrame, human: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.2), constrained_layout=True)
    for label, frame, rt, correct, color in [("Human", human, "human_rt", "human_correct", "#20252b"), ("G0", model[model.model.eq("G0")], "pred_rt", "model_correct", "#2f6f9f"), ("GH", model[model.model.eq("GH")], "pred_rt", "model_correct", "#c46a2b")]:
        rows = []
        for _, p in frame.groupby(frame.user_id.astype(str)):
            cells = {}
            for c in (0, 1):
                x = pd.to_numeric(p.loc[p.congruency.eq(c) & p[correct].astype(bool), rt], errors="coerce").dropna().sort_values().to_numpy()
                cells[c] = np.array_split(x, 5)
            for b, (cv, iv) in enumerate(zip(cells[0], cells[1]), 1):
                if len(cv) and len(iv): rows.append((b, np.median(iv) - np.median(cv), np.median(cv), np.median(iv)))
        d = pd.DataFrame(rows, columns=["bin", "delta", "c_rt", "i_rt"])
        if d.empty: continue
        agg = d.groupby("bin").agg(delta=("delta", "mean"), c_rt=("c_rt", "mean"), i_rt=("i_rt", "mean")).reset_index()
        x = (agg.c_rt + agg.i_rt) / 2
        ax.plot(x, agg.delta, "o-", color=color, label=label)
    ax.axhline(0, color="#888", linewidth=.8); ax.set_xlabel("Mean actual RT coordinate (s)"); ax.set_ylabel("Incongruent - congruent RT (s)"); ax.grid(alpha=.2); ax.legend(frameon=False)
    save(fig, out / "delta_plot_actual_rt")


def error_rt(model: pd.DataFrame, human: pd.DataFrame, out: Path) -> None:
    rows = []
    for label, frame, rt, correct in [("Human", human, "human_rt", "human_correct"), ("G0", model[model.model.eq("G0")], "pred_rt", "model_correct"), ("GH", model[model.model.eq("GH")], "pred_rt", "model_correct")]:
        for c in (0, 1):
            p = frame[frame.congruency.eq(c)].copy(); x = pd.to_numeric(p[rt], errors="coerce"); p = p.loc[x.notna()].copy(); p["_rt"] = x.loc[p.index]
            rows.append({"label": label, "condition": "Congruent" if c == 0 else "Incongruent", "correct": "Correct", "rt": p.loc[p[correct].astype(bool), "_rt"].mean()})
            rows.append({"label": label, "condition": "Congruent" if c == 0 else "Incongruent", "correct": "Error", "rt": p.loc[~p[correct].astype(bool), "_rt"].mean()})
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    width = .12; labels = ["Congruent / Correct", "Congruent / Error", "Incongruent / Correct", "Incongruent / Error"]
    for j, source in enumerate(("Human", "G0", "GH")):
        vals = []
        for c, e in (("Congruent", "Correct"), ("Congruent", "Error"), ("Incongruent", "Correct"), ("Incongruent", "Error")):
            vals.append(float(d.loc[(d.label == source) & (d.condition == c) & (d.correct == e), "rt"].iloc[0]) if not d.loc[(d.label == source) & (d.condition == c) & (d.correct == e), "rt"].isna().all() else np.nan)
        ax.bar(np.arange(4) + (j - 1) * width, vals, width, label=source)
    ax.set_xticks(np.arange(4), labels, rotation=15); ax.set_ylabel("Mean RT (s)"); ax.grid(axis="y", alpha=.2); ax.legend(frameon=False)
    save(fig, out / "correct_error_rt")


def history_plot(model: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    for ax, metric, ylabel in [(axes[0], "error_rate_delta_after_previous_error", "Current error rate: previous error - previous correct"), (axes[1], "repeat_inconsistency", "Repeated-trial response inconsistency")]:
        for label, color in (("G0", "#2f6f9f"), ("GH", "#c46a2b")):
            if metric.startswith("error"):
                d = pd.read_csv(RUN / model.source.iloc[0] / f"{label.lower()}_lag1_5.csv")
                ax.plot(d.lag, d[metric], "o-", color=color, label=label)
            else:
                d = pd.read_csv(RUN / model.source.iloc[0] / f"{label.lower()}_repeat_inconsistency.csv")
                by = d.groupby("n_repeats").repeat_inconsistency.mean().reset_index()
                ax.plot(by.n_repeats, by.repeat_inconsistency, "o-", color=color, label=label)
        ax.axhline(0, color="#888", linewidth=.8); ax.set_ylabel(ylabel); ax.grid(alpha=.2); ax.legend(frameon=False)
    axes[0].set_xlabel("Lag"); axes[1].set_xlabel("Number of repeated simulations")
    save(fig, out / "history_lag_and_repeat_inconsistency")


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--source", choices=("final", "multilayer", "both"), default="both"); args = parser.parse_args()
    sources = ("final", "multilayer") if args.source == "both" else (args.source,)
    for source in sources:
        human, model, path = load_source(source)
        out = path / "figures"
        rt_distribution(human, model, out); caf_plot(model, human, out); delta_plot(model, human, out); error_rt(model, human, out)
        history_plot(model, out)
        print(out)


if __name__ == "__main__":
    main()
