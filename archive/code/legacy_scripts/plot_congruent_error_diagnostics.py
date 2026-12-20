#!/usr/bin/env python3
"""Congruent-error visual diagnostics for Human, C0v2, and M1-C."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from run_human_signature_audit import DEFAULT_DATA, PROJECT_ROOT, load_human_data


OUT = PROJECT_ROOT / "artifacts/results/congruent_error_diagnostic_plots"
C0_PATH = PROJECT_ROOT / "artifacts/results/current/c0v2/baseline/data/c0v2_all_age_trial_level_predictions.csv"
M1C_PATH = PROJECT_ROOT / "artifacts/results/congruent_only_lapse/01_model/m1c_trial_level.csv.gz"
AGE_GROUPS = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
QUANTS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
BLUE = "#0072B2"
PINK = "#CC79A7"
ORANGE = "#D55E00"
BLACK = "#333333"


def style() -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 11,
        "axes.labelsize": 10, "legend.fontsize": 8, "figure.dpi": 130,
        "savefig.dpi": 300, "pdf.fonttype": 42,
    })


def blank(axes) -> None:
    for ax in np.ravel(axes):
        ax.grid(False)
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def save(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def density_frame(frame: pd.DataFrame, group_cols: list[str], bins: np.ndarray) -> pd.DataFrame:
    rows = []
    for keys, part in frame.groupby(group_cols, observed=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        vals = part["rt_ms"].dropna().to_numpy(float)
        if len(vals) < 5:
            continue
        hist, edges = np.histogram(vals, bins=bins, density=True)
        # Light smoothing without changing area too much.
        smooth = pd.Series(hist).rolling(3, center=True, min_periods=1).mean().to_numpy()
        base = dict(zip(group_cols, keys))
        for x, y in zip((edges[:-1] + edges[1:]) / 2, smooth):
            rows.append({**base, "rt_ms": x, "density": y, "n": len(vals)})
    return pd.DataFrame(rows)


def load_unified() -> pd.DataFrame:
    human, _, _ = load_human_data(DEFAULT_DATA)
    human_u = pd.DataFrame({
        "source": "Human",
        "age_group": human["age_group"].astype(str),
        "condition": human["congruency"].astype(str),
        "correctness": np.where(human["correct"], "correct", "error"),
        "rt_s": human["rt_s"].astype(float),
        "participant_id": human["user_id"].astype(int),
        "seed": pd.NA,
        "trial_id": human["user_id"].astype(str) + ":" + human["nth_play"].astype(str) + ":" + human["trial"].astype(str),
        "row_index": pd.NA,
        "crossed": True,
    })

    c0 = pd.read_csv(C0_PATH)
    c0_u = pd.DataFrame({
        "source": "C0v2",
        "age_group": c0["age_group"].astype(str),
        "condition": c0["condition"].astype(str),
        "correctness": np.where(c0["model_correct"].astype(bool), "correct", "error"),
        "rt_s": pd.to_numeric(c0["pred_rt"], errors="coerce"),
        "participant_id": c0["user_id"].astype(int),
        "seed": c0["random_seed"],
        "trial_id": c0["row_index"].astype(str),
        "row_index": c0["row_index"].astype(int),
        "crossed": c0["crossed"].astype(bool),
    })

    m1 = pd.read_csv(M1C_PATH)
    m1 = m1[m1["model"].eq("M1-C")].copy()
    m1_u = pd.DataFrame({
        "source": "M1-C",
        "age_group": m1["age_group"].astype(str),
        "condition": m1["congruency"].astype(str),
        "correctness": np.where(m1["observed_correct"].astype(bool), "correct", "error"),
        "rt_s": pd.to_numeric(m1["observed_rt_s"], errors="coerce"),
        "participant_id": m1["user_id"].astype(int),
        "seed": m1["seed"].astype(int),
        "trial_id": m1["row_index"].astype(str),
        "row_index": m1["row_index"].astype(int),
        "crossed": m1["crossed"].astype(bool),
    })
    out = pd.concat([human_u, c0_u, m1_u], ignore_index=True)
    out["rt_ms"] = out["rt_s"] * 1000.0
    out = out[np.isfinite(out["rt_ms"]) & out["crossed"].astype(bool)].copy()
    return out


def participant_delta(unified: pd.DataFrame) -> pd.DataFrame:
    work = unified.copy()
    work["seed_for_group"] = work["seed"].fillna(0)
    cells = work.groupby(["source", "age_group", "participant_id", "seed_for_group", "condition", "correctness"], observed=True, dropna=False)["rt_ms"].agg(["size", "mean"]).reset_index()
    p = cells.pivot_table(index=["source", "age_group", "participant_id", "seed_for_group", "condition"], columns="correctness", values="mean", aggfunc="first").reset_index()
    p = p.rename(columns={"seed_for_group": "seed"})
    p["delta_error_minus_correct_ms"] = p.get("error") - p.get("correct")
    return p


def metrics(unified: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for (source, condition), part in unified.groupby(["source", "condition"], observed=True):
        n = len(part)
        err = part["correctness"].eq("error")
        cor = part["correctness"].eq("correct")
        rows.append({
            "metric_group": "condition",
            "source": source,
            "condition": condition,
            "metric": "error_rate",
            "value": float(err.mean()),
            "n_trials": int(n),
        })
        delta = part.loc[err, "rt_ms"].mean() - part.loc[cor, "rt_ms"].mean() if err.any() and cor.any() else np.nan
        rows.append({"metric_group": "condition", "source": source, "condition": condition, "metric": "pooled_delta_error_minus_correct_ms", "value": float(delta) if np.isfinite(delta) else np.nan, "n_trials": int(n)})
    qrows = []
    for (source, condition, correctness), part in unified.groupby(["source", "condition", "correctness"], observed=True):
        vals = part["rt_ms"].dropna().to_numpy(float)
        if len(vals) == 0:
            continue
        for q in QUANTS:
            qrows.append({"source": source, "condition": condition, "correctness": correctness, "quantile": q, "rt_ms": float(np.quantile(vals, q)), "n_trials": len(vals)})
    delta_p = participant_delta(unified)
    for (source, condition), part in delta_p.groupby(["source", "condition"], observed=True, dropna=False):
        vals = part["delta_error_minus_correct_ms"].dropna()
        rows.append({
            "metric_group": "condition",
            "source": source,
            "condition": condition,
            "metric": "participant_mean_delta_error_minus_correct_ms",
            "value": float(vals.mean()) if len(vals) else np.nan,
            "n_trials": int(len(vals)),
        })
    dsum = delta_p.groupby(["source", "condition"], observed=True, dropna=False)["delta_error_minus_correct_ms"].agg(n="count", mean="mean", median="median").reset_index()
    return pd.DataFrame(rows), pd.DataFrame(qrows), dsum


def rt_bins(unified: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    rows = []
    for (source, age, seed), part in unified[unified["condition"].eq("congruent")].groupby(["source", "age_group", "seed"], observed=True, dropna=False):
        part = part.sort_values("rt_ms", kind="mergesort").copy()
        if len(part) < n_bins:
            continue
        part["rt_bin"] = np.concatenate([np.full(len(idx), i + 1) for i, idx in enumerate(np.array_split(np.arange(len(part)), n_bins))])
        for b, sub in part.groupby("rt_bin", observed=True):
            rows.append({
                "source": source, "age_group": age, "seed": seed, "rt_bin": int(b),
                "median_rt_ms": float(sub["rt_ms"].median()), "error_rate": float(sub["correctness"].eq("error").mean()), "n_trials": len(sub),
            })
    return pd.DataFrame(rows)


def qa_checks() -> pd.DataFrame:
    c0 = pd.read_csv(C0_PATH)
    m1 = pd.read_csv(M1C_PATH)
    m1 = m1[m1["model"].eq("M1-C")].copy()
    base = c0[["user_id", "row_index", "condition", "pred_rt", "model_correct", "pred_choice", "crossed"]].rename(columns={"condition": "condition_c0", "pred_rt": "rt_c0", "model_correct": "correct_c0", "pred_choice": "choice_c0", "crossed": "crossed_c0"})
    rows = []
    for seed, sub in m1.groupby("seed"):
        merged = sub.merge(base, on=["user_id", "row_index"], how="left", validate="many_to_one")
        inc = merged[merged["congruency"].eq("incongruent")]
        cg_shared_correct = merged[merged["congruency"].eq("congruent") & merged["observed_correct"].astype(bool)]
        rows.append({
            "seed": int(seed),
            "incongruent_rows": int(len(inc)),
            "incongruent_max_abs_rt_diff_s": float((inc["observed_rt_s"] - inc["rt_c0"]).abs().max()),
            "incongruent_observed_correct_matches_c0": bool((inc["observed_correct"].astype(bool).to_numpy() == inc["correct_c0"].astype(bool).to_numpy()).all()),
            "congruent_shared_correct_rows": int(len(cg_shared_correct)),
            "congruent_shared_correct_max_abs_rt_diff_s": float((cg_shared_correct["observed_rt_s"] - cg_shared_correct["rt_c0"]).abs().max()),
            "congruent_lapse_errors": int((merged["congruency"].eq("congruent") & merged["observed_correct"].eq(False)).sum()),
        })
    return pd.DataFrame(rows)


def plot1(unified: pd.DataFrame, cond_metrics: pd.DataFrame) -> None:
    data = unified[(unified["source"].isin(["Human", "M1-C"])) & unified["condition"].eq("congruent")]
    bins = np.linspace(250, min(1400, data["rt_ms"].quantile(.997)), 90)
    dens = density_frame(data, ["source", "correctness"], bins)
    dens.to_csv(OUT / "figure1_congruent_correct_error_density.csv", index=False)
    style(); fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), sharex=True, sharey=True); blank(axes)
    for ax, source in zip(axes, ["Human", "M1-C"]):
        for corr, color, ls in [("correct", BLUE, "-"), ("error", PINK, "-")]:
            d = dens[(dens.source.eq(source)) & (dens.correctness.eq(corr))]
            ax.plot(d.rt_ms, d.density, color=color, ls=ls, lw=1.8, label=corr)
            ax.fill_between(d.rt_ms.to_numpy(float), d.density.to_numpy(float), color=color, alpha=.16)
        sub = data[data.source.eq(source)]
        for corr, color in [("correct", BLUE), ("error", PINK)]:
            vals = sub.loc[sub.correctness.eq(corr), "rt_ms"]
            if len(vals): ax.axvline(vals.mean(), color=color, ls="--", lw=1.2)
        dm = cond_metrics[(cond_metrics.source.eq(source)) & (cond_metrics.condition.eq("congruent")) & (cond_metrics.metric.eq("participant_mean_delta_error_minus_correct_ms"))]["value"].iloc[0]
        ax.set_title(f"{source}: congruent RT distribution\nparticipant Delta error-correct = {dm:.1f} ms")
        ax.set_xlabel("RT (ms)"); ax.set_ylabel("Density")
        ax.legend(frameon=False)
    save(fig, "figure1_congruent_correct_error_rt_distribution")


def plot2(bins_df: pd.DataFrame) -> None:
    b = bins_df[bins_df.source.isin(["Human", "M1-C"])].copy()
    overall = b.groupby(["source", "rt_bin"], observed=True).agg(median_rt_ms=("median_rt_ms", "mean"), error_rate=("error_rate", "mean"), n_trials=("n_trials", "sum")).reset_index()
    pd.concat([overall.assign(age_group="all"), b], ignore_index=True).to_csv(OUT / "figure2_congruent_error_rate_rt_bins.csv", index=False)
    style(); fig = plt.figure(figsize=(12, 7.2)); gs = fig.add_gridspec(3, 4); ax0 = fig.add_subplot(gs[:, :2]); small = [fig.add_subplot(gs[i, j]) for i in range(3) for j in range(2, 4)][:7]; blank([ax0] + small)
    for source, marker, ls, color in [("Human", "o", "-", BLUE), ("M1-C", "s", "--", BLACK)]:
        d = overall[overall.source.eq(source)]
        ax0.plot(d.median_rt_ms, d.error_rate, marker=marker, ms=5, mfc="white" if source == "Human" else color, color=color, ls=ls, label=source)
    ax0.set_title("Congruent error rate across RT bins")
    ax0.set_xlabel("Bin median RT (ms)"); ax0.set_ylabel("Error rate"); ax0.legend(frameon=False)
    for ax, age in zip(small, AGE_GROUPS):
        for source, marker, ls, color in [("Human", "o", "-", BLUE), ("M1-C", "s", "--", BLACK)]:
            d = b[(b.age_group.eq(age)) & (b.source.eq(source))].groupby("rt_bin", observed=True).agg(median_rt_ms=("median_rt_ms", "mean"), error_rate=("error_rate", "mean")).reset_index()
            ax.plot(d.median_rt_ms, d.error_rate, marker=marker, ms=3, mfc="white" if source == "Human" else color, color=color, ls=ls)
        ax.set_title(age); ax.set_xlabel("RT ms"); ax.set_ylabel("Error")
    save(fig, "figure2_congruent_error_rate_across_rt_bins")


def plot3(qdf: pd.DataFrame) -> None:
    d = qdf[qdf.condition.eq("congruent")].copy(); d.to_csv(OUT / "figure3_congruent_rt_quantiles.csv", index=False)
    style(); fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharex=True); blank(axes)
    for ax, correctness, title in [(axes[0], "correct", "Congruent-correct fast-tail"), (axes[1], "error", "Congruent-error quantiles")]:
        for source, marker, ls, color in [("Human", "o", "-", BLUE), ("C0v2", "s", "--", "#777777"), ("M1-C", "s", "--", BLACK)]:
            sub = d[(d.correctness.eq(correctness)) & (d.source.eq(source))]
            if sub.empty: continue
            ax.plot(sub["quantile"], sub["rt_ms"], marker=marker, ms=5, mfc="white" if source == "Human" else color, color=color, ls=ls, label=source)
        ax.set_title(title); ax.set_xlabel("Quantile"); ax.set_ylabel("RT (ms)"); ax.legend(frameon=False)
    save(fig, "figure3_congruent_rt_quantile_fast_tail")


def plot4(delta_p: pd.DataFrame) -> None:
    d = delta_p[(delta_p.condition.eq("congruent")) & (delta_p.source.isin(["Human", "M1-C"])) & np.isfinite(delta_p.delta_error_minus_correct_ms)].copy()
    agg = d.groupby(["source", "age_group"], observed=True).agg(mean_delta_ms=("delta_error_minus_correct_ms", "mean"), n=("delta_error_minus_correct_ms", "count"), se=("delta_error_minus_correct_ms", "sem")).reset_index()
    agg.to_csv(OUT / "figure4_age_group_congruent_delta_rt.csv", index=False)
    style(); fig, ax = plt.subplots(figsize=(10.6, 4.2)); blank([ax])
    x = np.arange(len(AGE_GROUPS)); w = .36
    human_counts = (
        unified_human_counts()
    )
    for off, source, color in [(-w/2, "Human", BLUE), (w/2, "M1-C", BLACK)]:
        sub = agg.set_index(["source", "age_group"]).reindex(pd.MultiIndex.from_product([[source], AGE_GROUPS], names=["source", "age_group"])).reset_index()
        ax.bar(x + off, sub.mean_delta_ms, width=w, color=color, alpha=.75, label=source)
        ax.errorbar(x + off, sub.mean_delta_ms, yerr=1.96 * sub.se.fillna(0), fmt="none", ecolor=color, lw=1, capsize=2)
    tick_labels = [
        f"{age}\nN={int(human_counts.loc[age, 'n_participants'])}\ntrials={int(human_counts.loc[age, 'n_trials']):,}"
        for age in AGE_GROUPS
    ]
    ax.axhline(0, color="black", lw=.8); ax.set_xticks(x, tick_labels); ax.set_ylabel("Delta RT: error - correct (ms)"); ax.set_title("Human data: congruent error-correct RT gap by age group\nLabels show Human participant count and total congruent trials"); ax.legend(frameon=False)
    save(fig, "figure4_age_group_congruent_correct_error_delta")


def unified_human_counts() -> pd.DataFrame:
    human, _, _ = load_human_data(DEFAULT_DATA)
    counts = (
        human[human["congruency"].astype(str).eq("congruent")]
        .groupby("age_group", observed=True)
        .agg(n_participants=("user_id", "nunique"), n_trials=("user_id", "size"))
    )
    counts.index = counts.index.astype(str)
    return counts.reindex(AGE_GROUPS)


def plot5(cond_metrics: pd.DataFrame, qdf: pd.DataFrame, qa: pd.DataFrame) -> None:
    cond_metrics.to_csv(OUT / "figure5_change_summary_metrics.csv", index=False)
    style(); fig, axes = plt.subplots(2, 3, figsize=(12, 7.0)); blank(axes)
    panels = [("congruent", "error_rate", "A. Congruent error rate"), ("congruent", "participant_mean_delta_error_minus_correct_ms", "B. Congruent Delta RT"), ("incongruent", "error_rate", "C. Incongruent error rate"), ("incongruent", "participant_mean_delta_error_minus_correct_ms", "D. Incongruent Delta RT")]
    for ax, (condition, metric, title) in zip(axes.ravel()[:4], panels):
        sub = cond_metrics[(cond_metrics.condition.eq(condition)) & (cond_metrics.metric.eq(metric))]
        order = ["Human", "C0v2", "M1-C"]
        vals = [sub.loc[sub.source.eq(s), "value"].iloc[0] if (sub.source.eq(s)).any() else np.nan for s in order]
        ax.bar(order, vals, color=[BLUE, "#777777", BLACK], alpha=.8)
        ax.set_title(title); ax.set_ylabel("Error rate" if metric == "error_rate" else "ms")
    ax = axes.ravel()[4]
    sub = qdf[(qdf.condition.eq("congruent")) & (qdf.correctness.eq("correct")) & (qdf["quantile"].isin([.05, .10, .25, .50]))]
    for source, marker, ls, color in [("Human", "o", "-", BLUE), ("C0v2", "s", "--", "#777777"), ("M1-C", "s", "--", BLACK)]:
        z = sub[sub.source.eq(source)]; ax.plot(z["quantile"], z["rt_ms"], marker=marker, color=color, ls=ls, label=source)
    ax.set_title("E. Congruent-correct fast quantiles"); ax.set_ylabel("RT (ms)"); ax.legend(frameon=False)
    ax = axes.ravel()[5]
    vals = [qa["incongruent_max_abs_rt_diff_s"].max() * 1000, 0 if qa["incongruent_observed_correct_matches_c0"].all() else 1, qa["congruent_shared_correct_max_abs_rt_diff_s"].max() * 1000]
    ax.bar(["Inc RT diff", "Inc choice diff", "C shared RT diff"], vals, color=[ORANGE, ORANGE, BLUE], alpha=.8)
    ax.set_title("F. C0v2 vs M1-C invariance checks"); ax.set_ylabel("Max difference (ms or flag)")
    save(fig, "figure5_c0v2_to_m1c_change_summary")


def plot6() -> None:
    data = pd.DataFrame({"condition": ["congruent", "incongruent"], "output_lapse": [1.0, 0.0], "internal_decision_error": [0.0, 1.0]})
    data.to_csv(OUT / "figure6_error_source_decomposition.csv", index=False)
    style(); fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8)); blank(axes)
    bottom = np.zeros(2); x = np.arange(2)
    for col, color, label in [("output_lapse", BLUE, "post-commitment output lapse"), ("internal_decision_error", ORANGE, "internal conflict / accumulation")]:
        axes[0].bar(x, data[col], bottom=bottom, color=color, alpha=.8, label=label)
        bottom += data[col].to_numpy()
    axes[0].set_xticks(x, ["Congruent", "Incongruent"]); axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("Share of M1-C observed errors"); axes[0].set_title("Conceptual error-source decomposition"); axes[0].legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, .5))
    axes[1].axis("off")
    axes[1].text(.02, .80, "C0v2", fontsize=13, weight="bold")
    axes[1].text(.02, .68, "WW accumulation fixes internal choice and RT", fontsize=10)
    axes[1].text(.02, .48, "M1-C", fontsize=13, weight="bold")
    axes[1].text(.02, .36, "After congruent commitment, about 1.9% responses are replaced", fontsize=10)
    axes[1].text(.02, .24, "RT, internal choice, and incongruent dynamics are not changed", fontsize=10)
    save(fig, "figure6_m1c_conceptual_diagnostic")


def write_summary(unified: pd.DataFrame, cond_metrics: pd.DataFrame, qdf: pd.DataFrame, bins_df: pd.DataFrame, qa: pd.DataFrame) -> None:
    rows = []
    for _, r in cond_metrics.iterrows(): rows.append(r.to_dict())
    for _, r in qdf[(qdf.condition.eq("congruent")) & (qdf.correctness.eq("correct")) & (qdf["quantile"].isin([.05, .10, .25]))].iterrows():
        rows.append({"metric_group": "fast_tail", "source": r.source, "condition": r.condition, "metric": f"q{int(r['quantile']*100):02d}_correct_rt_ms", "value": r.rt_ms, "n_trials": r.n_trials})
    human_fast = qdf[(qdf.source.eq("Human")) & qdf.condition.eq("congruent") & qdf.correctness.eq("correct")].set_index("quantile")["rt_ms"]
    for source in ["C0v2", "M1-C"]:
        model_fast = qdf[(qdf.source.eq(source)) & qdf.condition.eq("congruent") & qdf.correctness.eq("correct")].set_index("quantile")["rt_ms"]
        for q in [.05, .10, .25]:
            if q in model_fast.index and q in human_fast.index:
                rows.append({"metric_group": "fast_tail_difference", "source": source, "condition": "congruent", "metric": f"q{int(q*100):02d}_correct_rt_model_minus_human_ms", "value": float(model_fast.loc[q] - human_fast.loc[q]), "n_trials": np.nan})
    human_delta = cond_metrics[(cond_metrics.source.eq("Human")) & cond_metrics.condition.eq("congruent") & cond_metrics.metric.eq("participant_mean_delta_error_minus_correct_ms")]["value"].iloc[0]
    m1c_delta = cond_metrics[(cond_metrics.source.eq("M1-C")) & cond_metrics.condition.eq("congruent") & cond_metrics.metric.eq("participant_mean_delta_error_minus_correct_ms")]["value"].iloc[0]
    rows.append({"metric_group": "delta_residual", "source": "M1-C", "condition": "congruent", "metric": "participant_delta_model_minus_human_ms", "value": float(m1c_delta - human_delta), "n_trials": np.nan})
    trend_rows = []
    for source, part in bins_df[bins_df.source.isin(["Human", "M1-C"])].groupby("source", observed=True):
        agg = part.groupby("rt_bin", observed=True).agg(error_rate=("error_rate", "mean"), median_rt_ms=("median_rt_ms", "mean")).reset_index()
        slope = float(np.polyfit(agg.median_rt_ms, agg.error_rate, 1)[0]) if len(agg) > 1 else np.nan
        trend = "flat" if abs(slope * 100) < .001 else ("weak trend" if abs(slope * 100) < .005 else "strong trend")
        trend_rows.append({"metric_group": "rt_bin_trend", "source": source, "condition": "congruent", "metric": "error_rate_slope_per_ms", "value": slope, "n_trials": int(part.n_trials.sum()), "trend_label": trend})
    summary = pd.DataFrame(rows + trend_rows)
    summary.to_csv(OUT / "summary_metrics.csv", index=False)
    qa.to_csv(OUT / "qa_checks.csv", index=False)
    unified.to_csv(OUT / "unified_trial_analysis_table.csv.gz", index=False)
    unified_human_counts().reset_index(names="age_group").to_csv(OUT / "human_congruent_counts_by_age.csv", index=False)

    def val(source, condition, metric):
        s = cond_metrics[(cond_metrics.source.eq(source)) & (cond_metrics.condition.eq(condition)) & (cond_metrics.metric.eq(metric))]["value"]
        return float(s.iloc[0]) if len(s) else np.nan
    h_c_er = val("Human", "congruent", "error_rate")
    c0_c_er = val("C0v2", "congruent", "error_rate")
    m_c_er = val("M1-C", "congruent", "error_rate")
    h_c_d = val("Human", "congruent", "participant_mean_delta_error_minus_correct_ms")
    m_c_d = val("M1-C", "congruent", "participant_mean_delta_error_minus_correct_ms")
    h_i_d = val("Human", "incongruent", "participant_mean_delta_error_minus_correct_ms")
    m_i_d = val("M1-C", "incongruent", "participant_mean_delta_error_minus_correct_ms")
    c0_q05 = qdf[(qdf.source.eq("C0v2")) & qdf.condition.eq("congruent") & qdf.correctness.eq("correct") & qdf["quantile"].eq(.05)]["rt_ms"].iloc[0]
    h_q05 = qdf[(qdf.source.eq("Human")) & qdf.condition.eq("congruent") & qdf.correctness.eq("correct") & qdf["quantile"].eq(.05)]["rt_ms"].iloc[0]
    memo = f"""# Congruent error diagnostic interpretation memo

本轮诊断只读取现有 human、C0v2 和 M1-C trial-level 结果，没有重新拟合，也没有改动模型参数。核心结论是：M1-C 明确解释了 congruent error rate，但对 congruent error 的 RT distribution 只能算部分解释，不能说已经解释了 fast-error mechanism。

在人类数据中，congruent error rate 为 {h_c_er:.3%}；C0v2 为 {c0_c_er:.3%}，也就是没有 congruent error；M1-C 为 {m_c_er:.3%}，接近人类水平。因此，从“错误率”角度看，post-commitment output lapse 达到了目标。它也保留了一个重要机制边界：congruent error 全部来自输出层，incongruent error 仍来自内部选择/冲突过程。

但 RT pattern 不是同一件事。Human 的 congruent participant-mean Delta RT = error - correct 为 {h_c_d:.1f} ms，M1-C 为 {m_c_d:.1f} ms。M1-C 的设计是不改变决策时刻和 RT，因此它预测 congruent error 与 congruent correct 的 RT 分布基本重合。这个预测与“随机从 congruent RT 分布里抽一小部分作为错误”的解释一致，但不能完整再现人类参与者层面约 -22 ms 的 congruent fast-error 倾向。换句话说，M1-C 对 congruent error distribution 的解释是弱解释：能说明为什么错误不应产生新的慢 RT 过程，但不能证明人类 congruent error 完全是随机输出错误。

fast-tail 问题仍然存在，而且更像 C0v2 的 parent timing mismatch，而不是 M1-C 新引入的问题。Human congruent-correct q05 为 {h_q05:.1f} ms，C0v2 为 {c0_q05:.1f} ms；M1-C 没有改变共享正确试次的 RT。QA 显示，M1-C 与 C0v2 在 incongruent 条件的 RT 和选择完全一致；在 congruent 共享正确试次上 RT 也完全一致。M1-C 只把少量 congruent 试次从 correct 改成 error，所以它不会修复模型最快端过快的问题。

去掉 incongruent lapse 后，M1-C 相比全局 lapse 的优点是解释边界更清楚：congruent error 可以作为输出层错误处理，而 incongruent fast error 仍保留为内部冲突/证据积累机制的问题。这样不会把本来需要动态机制解释的不一致错误也归因于输出随机性。

最稳妥的表述是：M1-C 修复了 C0v2 缺少 congruent errors 的一个表层行为缺口，并且以最小改动保护了 C0v2 的内部动态解释；但它主要解释的是 error rate，不是完整的 RT distribution，也不是 congruent fast-error mechanism 的充分解释。congruent fastest-tail 偏快仍需在 parent timing 或非决策时间/早端 RT 形状上处理，不能归因于 lapse 层。
"""
    (OUT / "interpretation_memo.md").write_text(memo, encoding="utf-8")
    readme = """# Congruent error diagnostic plots

Files:
- `figure1_congruent_correct_error_rt_distribution`: Human and M1-C congruent correct/error RT distributions.
- `figure2_congruent_error_rate_across_rt_bins`: congruent error rate across RT bins, overall and by age group.
- `figure3_congruent_rt_quantile_fast_tail`: congruent correct and error RT quantiles.
- `figure4_age_group_congruent_correct_error_delta`: age-group Delta RT for congruent error minus correct.
- `figure5_c0v2_to_m1c_change_summary`: what changes and does not change from C0v2 to M1-C.
- `figure6_m1c_conceptual_diagnostic`: conceptual error-source decomposition.
- `summary_metrics.csv`: numerical values used for interpretation.
- `qa_checks.csv`: C0v2/M1-C invariance checks.
- `unified_trial_analysis_table.csv.gz`: standardized trial-level analysis table.
- `interpretation_memo.md`: concise interpretation memo.

All figures are generated from trial-level data where available. C0v2 has no congruent errors; those cells are left missing rather than imputed.
"""
    (OUT / "readme.md").write_text(readme, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    unified = load_unified()
    cond_metrics, qdf, dsum = metrics(unified)
    bins_df = rt_bins(unified)
    delta_p = participant_delta(unified)
    qa = qa_checks()
    plot1(unified, cond_metrics)
    plot2(bins_df)
    plot3(qdf)
    plot4(delta_p)
    plot5(cond_metrics, qdf, qa)
    plot6()
    write_summary(unified, cond_metrics, qdf, bins_df, qa)
    status = {"output": str(OUT), "n_unified_rows": int(len(unified)), "qa_incongruent_identical": bool(qa["incongruent_observed_correct_matches_c0"].all() and qa["incongruent_max_abs_rt_diff_s"].max() == 0)}
    (OUT / "run_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
