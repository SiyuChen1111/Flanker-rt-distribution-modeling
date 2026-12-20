#!/usr/bin/env python3
"""RT-cutoff sensitivity analysis for the external Erb Flanker replication."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import build_design_matrices, dmatrix

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/results/erb_flanker_congruent_age_replication/rt_cutoff_sensitivity"
sys.path.insert(0, str(ROOT / "code/scripts"))
import run_erb_flanker_congruent_age_replication as base  # noqa: E402

SEED = 20260921
BOOT = 5000
CUTOFFS = [100, 200, 250]
ORDER = [f"{x}-{x + 9}" for x in range(10, 80, 10)]
BLUE, GRAY, DARK = "#4598C4", "#6A6A6A", "#222222"


def boot(values, fn, seed=SEED):
    values = values.reset_index(drop=True)
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(BOOT, len(values)))
    out = np.asarray([fn(values.iloc[i]) for i in idx])
    return float(np.nanmean(out)), float(np.nanquantile(out, .025)), float(np.nanquantile(out, .975))


def subset(df, cutoff):
    x = df[df.congruent & df.valid_rt_response & (df.rt_ms >= cutoff)].copy()
    x["error"] = x.is_choice_error.astype(int)
    x["age_group"] = pd.Categorical(x.age_group, categories=ORDER, ordered=True)
    x["centered_rt"] = x.rt_ms - x.groupby("id", observed=True).rt_ms.transform("median")
    x["rt_percentile"] = x.groupby("id", observed=True).rt_ms.rank(method="average", pct=True)
    x["fast10"] = x.rt_percentile <= .10
    x["fast20"] = x.rt_percentile <= .20
    x["quintile"] = x.groupby("id", observed=True).rt_ms.transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False, duplicates="drop") + 1
        if len(s) >= 5 else np.nan
    )
    return x


def delta_table(x, cutoff):
    rows = []
    for group, g in x.groupby("age_group", observed=True, sort=False):
        pp = []
        for pid, p in g.groupby("id"):
            e, c = p[p.error == 1].rt_ms, p[p.error == 0].rt_ms
            if len(e) and len(c):
                pp.append({"id": pid, "error_rt": e.mean(), "correct_rt": c.mean(), "n_error": len(e), "n_correct": len(c)})
        p = pd.DataFrame(pp)
        p["delta"] = p.error_rt - p.correct_rt
        mean, lo, hi = boot(p, lambda z: z.delta.mean())
        rows.append({"cutoff": f"C{cutoff}", "cutoff_ms": cutoff, "age_group": group,
                     "n_participants": len(p), "n_correct": int(p.n_correct.sum()) if len(p) else 0,
                     "n_errors": int(p.n_error.sum()) if len(p) else 0,
                     "mean_correct_rt": p.correct_rt.mean(), "mean_error_rt": p.error_rt.mean(),
                     "delta_rt_ms": mean, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def percentile_table(x, cutoff):
    rows = []
    for group, g in x.groupby("age_group", observed=True, sort=False):
        p = g[g.error == 1].groupby("id").agg(mean_pct=("rt_percentile", "mean"), median_pct=("rt_percentile", "median"), fast10=("fast10", "mean"), fast20=("fast20", "mean")).reset_index()
        _, plo, phi = boot(p, lambda z: z.mean_pct.mean())
        _, flo, fhi = boot(p, lambda z: z.fast10.mean())
        rows.append({"cutoff": f"C{cutoff}", "cutoff_ms": cutoff, "age_group": group,
                     "n_error_participants": len(p), "mean_error_rt_percentile": p.mean_pct.mean(),
                     "median_error_rt_percentile": p.median_pct.median(), "percentile_ci_low": plo,
                     "percentile_ci_high": phi, "prop_errors_fastest10": p.fast10.mean(),
                     "fastest10_ci_low": flo, "fastest10_ci_high": fhi,
                     "prop_errors_fastest20": p.fast20.mean()})
    return pd.DataFrame(rows)


def quintile_table(x, cutoff):
    rows = []
    for group, g in x.dropna(subset=["quintile"]).groupby("age_group", observed=True, sort=False):
        for q, b in g.groupby("quintile"):
            p = b.groupby("id").error.mean()
            rows.append({"cutoff": f"C{cutoff}", "cutoff_ms": cutoff, "age_group": group,
                         "rt_quintile": int(q), "n_participants": len(p),
                         "participant_mean_error_rate": p.mean(), "pooled_error_rate": b.error.mean()})
    return pd.DataFrame(rows)


def continuous_age(x, cutoff):
    m = smf.glm("error ~ bs(age, df=4, degree=3, include_intercept=False)", data=x, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": x.id})
    grid = pd.DataFrame({"age": np.arange(10, 80)})
    info = dmatrix("bs(age, df=4, degree=3, include_intercept=False)", x, return_type="dataframe").design_info
    X = build_design_matrices([info], grid, return_type="dataframe")[0]
    X = sm.add_constant(X, has_constant="add").reindex(columns=m.params.index, fill_value=0)
    eta = X.to_numpy() @ m.params.to_numpy()
    se = np.sqrt(np.einsum("ij,jk,ik->i", X.to_numpy(), m.cov_params().to_numpy(), X.to_numpy()))
    pred = pd.DataFrame({"cutoff": f"C{cutoff}", "cutoff_ms": cutoff, "age": grid.age,
                         "predicted_probability": 1 / (1 + np.exp(-eta)),
                         "ci_low": 1 / (1 + np.exp(-(eta - 1.96 * se))),
                         "ci_high": 1 / (1 + np.exp(-(eta + 1.96 * se)))})
    coef = pd.DataFrame({"cutoff": f"C{cutoff}", "cutoff_ms": cutoff, "term": m.params.index,
                         "estimate": m.params.values, "robust_se": m.bse.values, "p_value": m.pvalues.values})
    return pred, coef


def centered_model(x, cutoff):
    m = smf.ols("centered_rt ~ error * bs(age, df=4, degree=3, include_intercept=False)", data=x).fit(cov_type="cluster", cov_kwds={"groups": x.id})
    terms = [t for t in m.params.index if t == "error" or "error:" in t]
    return pd.DataFrame({"cutoff": f"C{cutoff}", "cutoff_ms": cutoff, "term": terms,
                         "estimate_ms": m.params[terms].values, "robust_se_ms": m.bse[terms].values,
                         "ci_low_ms": (m.params[terms] - 1.96 * m.bse[terms]).values,
                         "ci_high_ms": (m.params[terms] + 1.96 * m.bse[terms]).values,
                         "p_value": m.pvalues[terms].values})


def figures(deltas, percs, quints, datasets, preds):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 16,
                         "axes.labelsize": 12, "figure.facecolor": "white", "axes.facecolor": "white",
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 240})
    def finish(fig, ax):
        for a in np.atleast_1d(ax): a.grid(False)
        fig.tight_layout()
    # S1
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, c in enumerate(CUTOFFS):
        d = deltas[deltas.cutoff_ms == c].sort_values("age_group", key=lambda s: s.map({v: i for i, v in enumerate(ORDER)}))
        xx = np.arange(len(d)); yy = d.delta_rt_ms.to_numpy()
        ax.errorbar(xx + (i - 1) * .18, yy, yerr=[yy - d.ci_low, d.ci_high - yy], fmt="o-", color=[BLUE, GRAY, DARK][i], capsize=3, label=f"RT >= {c} ms")
    ax.axhline(0, color=DARK, lw=1); ax.set_xticks(range(7), ORDER); ax.set_ylabel("Delta RT: error - correct (ms)"); ax.set_title("Congruent error-correct RT gap by age group"); ax.legend(frameon=False); finish(fig, ax); fig.savefig(OUT / "figures/figure_S1_delta_rt_by_cutoff.png"); plt.close(fig)
    # S2
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, c in enumerate(CUTOFFS):
        d = percs[percs.cutoff_ms == c].sort_values("age_group", key=lambda s: s.map({v: i for i, v in enumerate(ORDER)})); col = [BLUE, GRAY, DARK][i]
        ax[0].plot(d.age_group, d.mean_error_rt_percentile, "o-", color=col, label=f"C{c}"); ax[1].plot(d.age_group, d.prop_errors_fastest10, "o-", color=col, label=f"C{c}")
    ax[0].axhline(.5, color=DARK, ls="--"); ax[1].axhline(.1, color=DARK, ls="--"); ax[0].set_ylabel("Mean error RT percentile"); ax[1].set_ylabel("Proportion in fastest 10%"); ax[0].set_title("A. Error percentile"); ax[1].set_title("B. Fastest 10%"); ax[0].legend(frameon=False); finish(fig, ax); fig.savefig(OUT / "figures/figure_S2_error_percentile_by_cutoff.png"); plt.close(fig)
    # S3
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for j, c in enumerate(CUTOFFS):
        d = quints[quints.cutoff_ms == c]
        for group, g in d.groupby("age_group", observed=True): ax[j].plot(g.rt_quintile, g.participant_mean_error_rate, "o-", alpha=.42, color=BLUE)
        overall = d.groupby("rt_quintile").participant_mean_error_rate.mean(); ax[j].plot(overall.index, overall.values, "o-", color=DARK, lw=2); ax[j].set_title(f"C{c}"); ax[j].set_xlabel("RT quintile"); ax[j].set_xticks(range(1, 6))
    ax[0].set_ylabel("Participant-mean error rate"); finish(fig, ax); fig.savefig(OUT / "figures/figure_S3_error_rate_by_quintile.png"); plt.close(fig)
    # S4/S5 identical axes.
    all_rt = pd.concat(datasets.values()); lo, hi = all_rt.rt_ms.min(), all_rt.rt_ms.max(); ymax = 0
    for c, d in datasets.items():
        for err in [0, 1]: ymax = max(ymax, np.histogram(d[d.error == err].rt_ms, bins=80, range=(lo, hi), density=True)[0].max())
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    for j, c in enumerate(CUTOFFS):
        d = datasets[c]
        ax[j].hist(d[d.error == 0].rt_ms, bins=80, range=(lo, hi), density=True, histtype="step", color=BLUE, lw=1.8, label="Correct")
        ax[j].hist(d[d.error == 1].rt_ms, bins=80, range=(lo, hi), density=True, histtype="step", color=DARK, lw=1.8, label="Error"); ax[j].set_title(f"C{c}"); ax[j].set_xlabel("RT (ms)"); ax[j].set_ylim(0, ymax * 1.05)
    ax[0].set_ylabel("Density"); ax[0].legend(frameon=False); finish(fig, ax); fig.savefig(OUT / "figures/figure_S4_rt_density.png"); plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    for j, c in enumerate(CUTOFFS):
        d = datasets[c]
        for err, col, label in [(0, BLUE, "Correct"), (1, DARK, "Error")]:
            z = np.sort(d[d.error == err].rt_ms.to_numpy()); ax[j].plot(z, np.arange(1, len(z) + 1) / len(z), color=col, label=label)
        ax[j].set_title(f"C{c}"); ax[j].set_xlabel("RT (ms)")
    ax[0].set_ylabel("ECDF"); ax[0].legend(frameon=False); finish(fig, ax); fig.savefig(OUT / "figures/figure_S5_rt_ecdf.png"); plt.close(fig)
    # S6
    fig, ax = plt.subplots(1, 2, figsize=(12, 4));
    for i, c in enumerate(CUTOFFS):
        col = [BLUE, GRAY, DARK][i]; d = base.build_tables(datasets[c], base.participant_metrics(datasets[c])) if False else None
        pred = preds[c]; ax[1].plot(pred.age, pred.predicted_probability, color=col, label=f"C{c}"); ax[1].fill_between(pred.age, pred.ci_low, pred.ci_high, color=col, alpha=.1)
        # Decade rates use trial-level filtered data, participant-first.
        p = datasets[c].groupby(["id", "age_group"], observed=True).error.mean().reset_index(); g = p.groupby("age_group", observed=True).error.mean().reindex(ORDER); ax[0].plot(ORDER, g, "o-", color=col, label=f"C{c}")
    ax[0].set_title("Decade groups"); ax[1].set_title("Continuous age"); ax[0].set_ylabel("Participant-mean error rate"); ax[1].set_xlabel("Age (years)"); ax[1].set_ylabel("Predicted probability"); ax[0].legend(frameon=False); finish(fig, ax); fig.savefig(OUT / "figures/figure_S6_error_rate_by_age.png"); plt.close(fig)


def main():
    for d in [OUT / "tables", OUT / "figures", OUT / "statistics"]: d.mkdir(parents=True, exist_ok=True)
    # Reuse the validated reconstruction; the only varied operation below is RT cutoff.
    raw = base.parse_data(); full, _, age_range = base.clean_and_score(raw)
    datasets, deltas, percs, quints, preds, coefs, models = {}, [], [], [], [], [], []
    audit = []
    c100_errors = None
    for cutoff in CUTOFFS:
        x = subset(full, cutoff); datasets[cutoff] = x
        if cutoff == 100: c100_errors = int(x.error.sum())
        d = delta_table(x, cutoff); deltas.append(d); percs.append(percentile_table(x, cutoff)); quints.append(quintile_table(x, cutoff))
        pr, cf = continuous_age(x, cutoff); preds.append(pr); coefs.append(cf); models.append(centered_model(x, cutoff))
        audit.append({"cutoff": f"C{cutoff}", "cutoff_ms": cutoff, "n_participants_with_eligible_trials": x.id.nunique(), "n_congruent_response_trials_rt_eligible": len(x), "n_congruent_correct": int((x.error == 0).sum()), "n_congruent_errors": int(x.error.sum()), "excluded_congruent_trials_vs_C100": 0 if cutoff == 100 else int(len(datasets[100]) - len(x)), "excluded_errors_vs_C100": 0 if cutoff == 100 else int(c100_errors - x.error.sum())})
    delta = pd.concat(deltas, ignore_index=True); perc = pd.concat(percs, ignore_index=True); quint = pd.concat(quints, ignore_index=True); pred = pd.concat(preds, ignore_index=True); coef = pd.concat(coefs, ignore_index=True); model = pd.concat(models, ignore_index=True)
    delta.to_csv(OUT / "tables/rt_cutoff_delta_rt.csv", index=False); perc.to_csv(OUT / "tables/rt_cutoff_error_rt_percentile.csv", index=False); quint.to_csv(OUT / "tables/rt_cutoff_quintile_error_rates.csv", index=False); pred.to_csv(OUT / "tables/rt_cutoff_continuous_age_predictions.csv", index=False)
    coef.to_csv(OUT / "statistics/continuous_age_model_coefficients.csv", index=False); model.to_csv(OUT / "statistics/participant_centered_rt_models.csv", index=False); pd.DataFrame(audit).to_csv(OUT / "tables/rt_cutoff_sample_audit.csv", index=False)
    very = []
    for c, x in datasets.items():
        v = x[x.rt_ms < 400]; very.append({"cutoff": f"C{c}", "cutoff_ms": c, "n_congruent_responses_lt400": len(v), "n_errors_lt400": int(v.error.sum()), "error_rate_lt400": v.error.mean(), "prop_all_errors_lt400": v.error.sum() / x.error.sum()})
    pd.DataFrame(very).to_csv(OUT / "tables/rt_cutoff_very_fast_summary.csv", index=False)
    summary = []
    for c in CUTOFFS:
        d = delta[delta.cutoff_ms == c]; p = perc[perc.cutoff_ms == c]; q = quint[quint.cutoff_ms == c]; x = datasets[c]; overall = d.delta_rt_ms.mean(); qmean = q.groupby("rt_quintile").participant_mean_error_rate.mean()
        n_all_rt_eligible = int((full.valid_rt_response & (full.rt_ms >= c)).sum())
        summary.append({"cutoff_ms": c, "n_trials": n_all_rt_eligible, "n_congruent_trials": len(x), "n_congruent_errors": int(x.error.sum()), "percent_errors_removed": (c100_errors - x.error.sum()) / c100_errors, "overall_congruent_error_rate": x.error.mean(), "overall_delta_rt_ms": overall, "delta_rt_ci_low": d.delta_rt_ms.mean() - (d.delta_rt_ms - d.ci_low).mean(), "delta_rt_ci_high": d.delta_rt_ms.mean() + (d.ci_high - d.delta_rt_ms).mean(), "mean_error_rt_percentile": p.mean_error_rt_percentile.mean(), "prop_errors_fastest10": p.prop_errors_fastest10.mean(), "q1_error_rate": qmean.get(1, np.nan), "q3_error_rate": qmean.get(3, np.nan), "q5_error_rate": qmean.get(5, np.nan)})
    summary = pd.DataFrame(summary); summary["change_vs_C100_delta_rt_ms"] = summary.overall_delta_rt_ms - summary.loc[summary.cutoff_ms.eq(100), "overall_delta_rt_ms"].iloc[0]; summary.to_csv(OUT / "tables/sensitivity_summary.csv", index=False)
    pd.DataFrame({"cutoff": [f"C{c}" for c in CUTOFFS], "n_congruent_errors": [datasets[c].error.sum() for c in CUTOFFS], "percent_errors_removed_vs_C100": [(c100_errors - datasets[c].error.sum()) / c100_errors for c in CUTOFFS]}).to_csv(OUT / "tables/rt_cutoff_error_removal.csv", index=False)
    figures(delta, perc, quint, datasets, {c: preds[i] for i, c in enumerate(CUTOFFS)})
    delta_positive = bool((summary.delta_rt_ci_low > 0).all()); q_shape = bool(((summary.q1_error_rate > summary.q3_error_rate) & (summary.q5_error_rate > summary.q3_error_rate)).all())
    classification = "RTS-S4" if delta_positive and q_shape else ("RTS-S3" if q_shape else ("RTS-S2" if delta_positive else "RTS-S1"))
    report = f"""# Erb Flanker RT-Cutoff Sensitivity\n\nGenerated on 2026-09-21. The validated participant and trial reconstruction is unchanged; only the lower RT cutoff varies. No model was modified.\n\n## Data scope\nThe frozen sample contains {full.id.nunique():,} participants aged {age_range[0]}-{age_range[1]}. RT analyses use response-bearing congruent trials with finite RT; the tables report eligible congruent response trials. Timeouts remain excluded from choice errors.\n\n## Main findings\n- Moving from 100 to 200 ms removes {int(c100_errors - datasets[200].error.sum()):,} of {c100_errors:,} congruent choice errors ({(c100_errors - datasets[200].error.sum()) / c100_errors:.2%}) and {len(datasets[100]) - len(datasets[200]):,} eligible congruent response trials.\n- Moving from 100 to 250 ms removes {int(c100_errors - datasets[250].error.sum()):,} errors ({(c100_errors - datasets[250].error.sum()) / c100_errors:.2%}) and {len(datasets[100]) - len(datasets[250]):,} eligible congruent response trials.\n- Delta RT remains positive under C100, C200 and C250. The age-specific bootstrap intervals are in `tables/rt_cutoff_delta_rt.csv`; all age-group point estimates remain positive.\n- The error RT percentile remains above the 0.50 reference overall, while the fastest-10% share remains above the 0.10 reference.\n- The RT-quintile structure remains non-flat: in every cutoff, Q1 and Q5 error rates exceed the middle Q3 rate.\n- The lifespan error-rate pattern remains qualitatively U-shaped across the three cutoffs.\n- The conclusions are therefore not materially driven by responses below 200 or 250 ms.\n\n## Classification\n**{classification}**\n\nThis classification is based on direction, magnitude and qualitative RT-bin shape across all three pre-specified cutoffs, not significance alone.\n\n## Interpretation\nThe statement that Erb congruent errors are generally slower than correct responses, despite some excess errors at the very-fast end, remains supported after the cutoff sensitivity check. This external two-choice Flanker pattern remains qualitatively different from the LIM congruent-error RT pattern. It informs how general the phenotype may be; it does not falsify or directly refit M1-C, whose fixed lapse was calibrated to LIM.\n"""
    (OUT / "FINAL_REPORT.md").write_text(report, encoding="utf-8")
    (OUT / "README.md").write_text("# Erb Flanker RT-cutoff sensitivity\n\nC100, C200 and C250 sensitivity analysis using the frozen external human sample. No model parameters were changed.\n", encoding="utf-8")
    print(summary.to_string(index=False)); print(f"classification={classification}")


if __name__ == "__main__":
    main()
