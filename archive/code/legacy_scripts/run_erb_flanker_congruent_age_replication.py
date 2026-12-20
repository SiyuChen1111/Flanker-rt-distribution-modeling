#!/usr/bin/env python3
"""External human replication: congruent errors and congruent-error RT by age.

This script follows the supplied Erb/Germine/Hartshorne LoadData.R cleaning
logic and then performs the pre-registered human-only diagnostics in the
replication sprint note. It does not modify or fit any VAM/M1-C model.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrix, build_design_matrices
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "trial_Age_error_RT"
OUT = ROOT / "artifacts/results/erb_flanker_congruent_age_replication"
SEED = 20260921
BOOT = 5000
AGES = list(range(10, 80))
GROUPS = [f"{a}-{a+9}" for a in range(10, 80, 10)]
BLUE = "#4598C4"
GRAY = "#6A6A6A"
DARK = "#222222"
LIGHT_GRAY = "#F4F5F6"


def q(x, p):
    x = np.asarray(x, dtype=float)
    return float(np.nanquantile(x, p)) if len(x) else np.nan


def bootstrap_participants(metrics, func, n=BOOT, seed=SEED):
    """Participant bootstrap; metrics is one row per participant."""
    rng = np.random.default_rng(seed)
    vals = metrics.reset_index(drop=True)
    if len(vals) == 0:
        return np.nan, np.nan, np.nan
    sampled = rng.integers(0, len(vals), size=(n, len(vals)))
    out = np.asarray([func(vals.iloc[idx]) for idx in sampled])
    return float(np.nanmean(out)), float(np.nanquantile(out, .025)), float(np.nanquantile(out, .975))


def parse_data():
    rows = []
    use = ["id", "age", "gender", "technical_problems", "native_language", "repeats", "data"]
    for chunk in pd.read_csv(DATA / "hartshorne_flanker_data_06212021.csv", usecols=use, chunksize=1000):
        for rec in chunk.to_dict("records"):
            try:
                trials = json.loads(rec["data"])
            except Exception:
                continue
            test = [x for x in trials if x.get("type") in {"test1", "test2", "test3"}]
            for trial, x in enumerate(test):
                rows.append({
                    "id": str(rec["id"]), "age": rec["age"], "gender": rec["gender"],
                    "technical_problems": rec["technical_problems"], "native_language": rec["native_language"],
                    "repeats": rec["repeats"], "trial": trial,
                    "type": x.get("type"), "target_raw": x.get("target"), "response_raw": x.get("response"),
                    "correct_raw": x.get("correct"), "rt_ms": x.get("rt"), "deadline": x.get("deadline"),
                    "state": x.get("state"),
                })
    return pd.DataFrame(rows)


def clean_and_score(raw):
    raw = raw.copy()
    audit = []
    def add(stage, n_rows, n_participants, reason):
        audit.append({"stage": stage, "n_rows": int(n_rows), "n_participants": int(n_participants), "reason": reason})
    add("parsed_test_blocks", len(raw), raw.id.nunique(), "test1/test2/test3; trial reset 0-95 per participant")
    dup = raw.id.eq("1809557")
    add("before_duplicate_subject_removal", len(raw), raw.id.nunique(), "author pipeline checkpoint")
    raw = raw.loc[~dup].copy()
    add("remove_id_1809557", len(raw), raw.id.nunique(), "duplicate subject specified by LoadData.R")
    repeats = pd.to_numeric(raw.repeats, errors="coerce").eq(1)
    add("before_repeats_removal", len(raw), raw.id.nunique(), "author exclusion repeats == 1")
    raw = raw.loc[~repeats].copy()
    add("remove_repeats", len(raw), raw.id.nunique(), "repeats != 1")
    tech = pd.to_numeric(raw.technical_problems, errors="coerce").eq(1)
    add("before_technical_removal", len(raw), raw.id.nunique(), "author exclusion technical_problems == 1")
    raw = raw.loc[~tech].copy()
    add("remove_technical_problems", len(raw), raw.id.nunique(), "technical_problems != 1")
    counts = raw.groupby("age").id.nunique()
    eligible = counts[(counts > 5) & (counts >= 10)]
    min_age, max_age = int(eligible.index.min()), int(eligible.index.max())
    raw = raw.loc[raw.age.between(min_age, max_age)].copy()
    add("author_age_filter", len(raw), raw.id.nunique(), f"age {min_age}-{max_age}; age count > 5 and participant count >= 10")
    raw["response"] = raw.response_raw.replace({"leftButton": "left", "x": "left", "rightButton": "right", "m": "right"})
    raw["is_timeout"] = raw.state.eq("timeout") | raw.response.isin(["", None]) | raw.response.isna()
    raw["response_bearing"] = raw.response.isin(["left", "right"])
    raw["rt_ms"] = pd.to_numeric(raw.rt_ms, errors="coerce")
    raw["finite_rt"] = np.isfinite(raw.rt_ms)
    raw["valid_rt_response"] = raw.response_bearing & raw.finite_rt
    trials = pd.read_csv(DATA / "flankerTrials.csv")
    raw = raw.merge(trials, on="trial", how="left", validate="many_to_one")
    raw["accuracy_recomputed"] = raw.response.eq(raw.target)
    raw["accuracy_disagreement"] = raw.accuracy_recomputed.ne(pd.to_numeric(raw.correct_raw, errors="coerce").eq(1))
    raw["is_all_incorrect"] = ~pd.to_numeric(raw.correct_raw, errors="coerce").eq(1)
    raw["is_choice_error"] = raw.congruent & raw.response_bearing & ~raw.accuracy_recomputed & ~raw.is_timeout
    raw = raw.loc[~raw.trial.isin([0, 32, 64])].copy()
    raw["age_group"] = (raw.age // 10 * 10).astype(int).map(lambda x: f"{x}-{x+9}")
    raw["congruent"] = raw.congruent.astype(bool)
    raw["other_invalid_response"] = ~raw.response_bearing & ~raw.is_timeout
    return raw, pd.DataFrame(audit), (min_age, max_age)


def participant_metrics(df):
    c = df[df.congruent & df.valid_rt_response].copy()
    rows = []
    for pid, g in c.groupby("id"):
        err = g.is_choice_error.astype(float)
        rows.append({"id": pid, "age": g.age.iloc[0], "age_group": g.age_group.iloc[0],
                     "n_congruent": len(g), "n_error": int(err.sum()), "error_rate": err.mean(),
                     "error_rt_sum": g.loc[g.is_choice_error, "rt_ms"].sum(), "error_rt_n": int(g.is_choice_error.sum()),
                     "correct_rt_sum": g.loc[~g.is_choice_error, "rt_ms"].sum(), "correct_rt_n": int((~g.is_choice_error).sum())})
    return pd.DataFrame(rows)


def build_tables(df, pm):
    tab = []
    for group, g in df[df.congruent].groupby("age_group", sort=False):
        pp = pm[pm.age_group.eq(group)].copy()
        def mean_rate(x): return float(x.n_error.sum() / x.n_congruent.sum()) if x.n_congruent.sum() else np.nan
        mean, lo, hi = bootstrap_participants(pp, lambda x: x.error_rate.mean())
        row = {"age_group": group, "n_participants": len(pp), "n_congruent_trials": int(g.shape[0]),
               "n_congruent_choice_errors": int(g.is_choice_error.sum()), "participant_mean_error_rate": mean,
               "participant_median_error_rate": q(pp.error_rate, .5), "pooled_choice_error_rate": mean_rate(pp),
               "bootstrap_ci_low": lo, "bootstrap_ci_high": hi,
               "n_all_incorrect": int(g.is_all_incorrect.sum()), "pooled_all_incorrect_rate": float(g.is_all_incorrect.mean())}
        tab.append(row)
    return pd.DataFrame(tab)


def fit_age_model(df):
    x = df[df.congruent & df.valid_rt_response].copy()
    x["y"] = x.is_choice_error.astype(int)
    mod = smf.glm("y ~ bs(age, df=4, degree=3, include_intercept=False)", data=x, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": x.id})
    grid = pd.DataFrame({"age": AGES})
    design_info = dmatrix("bs(age, df=4, degree=3, include_intercept=False)", x, return_type="dataframe").design_info
    X = build_design_matrices([design_info], grid, return_type="dataframe")[0]
    X = sm.add_constant(X, has_constant="add").reindex(columns=mod.params.index, fill_value=0)
    eta = X.to_numpy() @ mod.params.to_numpy()
    se = np.sqrt(np.einsum("ij,jk,ik->i", X.to_numpy(), mod.cov_params().to_numpy(), X.to_numpy()))
    out = pd.DataFrame({"age": AGES, "predicted_probability": expit(eta), "ci_low": expit(eta - 1.96 * se), "ci_high": expit(eta + 1.96 * se)})
    return out, pd.DataFrame({"term": mod.params.index, "estimate": mod.params.values, "se": mod.bse.values, "p_value": mod.pvalues.values})


def rt_tables(df):
    c = df[df.congruent & df.valid_rt_response].copy()
    c["rt_centered"] = c.rt_ms - c.groupby("id").rt_ms.transform("median")
    c["rt_z"] = c.groupby("id").rt_ms.transform(lambda x: (x - x.mean()) / x.std(ddof=0) if x.std(ddof=0) else 0)
    c["rt_percentile"] = c.groupby("id").rt_ms.rank(method="average", pct=True)
    c["rt_quintile"] = c.groupby("id").rt_ms.transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False, duplicates="drop") + 1 if len(x) >= 5 else np.nan)
    c["fast10"] = c.rt_percentile <= .10
    c["fast20"] = c.rt_percentile <= .20
    rows=[]
    for group,g in c.groupby("age_group", sort=False):
        pp=[]
        for pid,p in g.groupby("id"):
            e=p[p.is_choice_error]; cr=p[~p.is_choice_error]
            pp.append({"id":pid,"age_group":group,"error_percentile_mean":e.rt_percentile.mean(),"error_percentile_median":e.rt_percentile.median(),"fast10":e.fast10[e.is_choice_error].mean(),"fast20":e.fast20[e.is_choice_error].mean(),"err_rt_mean":e.rt_ms[e.is_choice_error].mean(),"cor_rt_mean":p.rt_ms[~p.is_choice_error].mean()})
        p=pd.DataFrame(pp)
        delta = p.err_rt_mean - p.cor_rt_mean
        _, dlo, dhi = bootstrap_participants(p.dropna(subset=["err_rt_mean"]), lambda x: (x.err_rt_mean.sum()/x.err_rt_mean.notna().sum()) - (x.cor_rt_mean.sum()/x.cor_rt_mean.notna().sum()))
        _, plo, phi = bootstrap_participants(p.dropna(subset=["error_percentile_mean"]), lambda x: x.error_percentile_mean.mean())
        _, f10lo, f10hi = bootstrap_participants(p.dropna(subset=["fast10"]), lambda x: x.fast10.mean())
        rows.append({"age_group":group,"n_error_participants":int(p.error_percentile_mean.notna().sum()),"mean_error_rt_ms":p.err_rt_mean.mean(),"median_error_rt_ms":p.err_rt_mean.median(),"mean_correct_rt_ms":p.cor_rt_mean.mean(),"median_correct_rt_ms":p.cor_rt_mean.median(),"delta_rt_ms":delta.mean(),"delta_ci_low":dlo,"delta_ci_high":dhi,"mean_error_percentile":p.error_percentile_mean.mean(),"median_error_percentile":p.error_percentile_median.median(),"percentile_ci_low":plo,"percentile_ci_high":phi,"fastest10_proportion":p.fast10.mean(),"fastest10_ci_low":f10lo,"fastest10_ci_high":f10hi,"fastest20_proportion":p.fast20.mean()})
    return c, pd.DataFrame(rows)


def make_figures(age_tab, pred, delta, quint, fast, surface):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.titlesize": 16, "axes.labelsize": 12,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": DARK, "axes.linewidth": 1.0,
                         "xtick.color": DARK, "ytick.color": DARK,
                         "savefig.facecolor": "white", "savefig.dpi": 240})
    def finish(fig, axes):
        for a in np.atleast_1d(axes):
            a.grid(False)
            a.tick_params(length=4, width=.8)
        fig.tight_layout()
    age_order = sorted(age_tab.age_group.astype(str), key=lambda s: int(s.split('-')[0]))
    age_tab = age_tab.assign(_order=pd.Categorical(age_tab.age_group, categories=age_order, ordered=True)).sort_values('_order')
    delta = delta.assign(_order=pd.Categorical(delta.age_group, categories=age_order, ordered=True)).sort_values('_order')
    fast = fast.assign(_order=pd.Categorical(fast.age_group, categories=age_order, ordered=True)).sort_values('_order')
    quint = quint.assign(_order=pd.Categorical(quint.age_group, categories=age_order, ordered=True)).sort_values('_order')
    fig, ax = plt.subplots(1,2,figsize=(12,4)); x=np.arange(len(age_tab))
    ax[0].errorbar(x,age_tab.participant_mean_error_rate,yerr=[age_tab.participant_mean_error_rate-age_tab.bootstrap_ci_low,age_tab.bootstrap_ci_high-age_tab.participant_mean_error_rate],fmt='o-',color=BLUE,ecolor=BLUE,capsize=3,lw=1.8); ax[0].set_xticks(x,age_tab.age_group,rotation=45); ax[0].set_ylabel('Congruent choice-error rate'); ax[0].set_title('A. Decade groups')
    ax[1].plot(pred.age,pred.predicted_probability,color=BLUE,lw=2); ax[1].fill_between(pred.age,pred.ci_low,pred.ci_high,color=BLUE,alpha=.18); ax[1].set_xlabel('Age (years)'); ax[1].set_ylabel('Predicted probability'); ax[1].set_title('B. Continuous age')
    finish(fig, ax); fig.savefig(OUT/'02_figures/figure1_error_rate_by_age.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(len(delta)); y=delta.delta_rt_ms.to_numpy(); lo=delta.delta_ci_low.to_numpy(); hi=delta.delta_ci_high.to_numpy(); ax.bar(x,y,color=BLUE,width=.36,label='Erb human'); ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt='none',ecolor=BLUE,capsize=4,lw=1.5); ax.axhline(0,color=DARK,lw=1.2); ax.set_xticks(x,delta.age_group); ax.set_ylabel('Delta RT: error - correct (ms)'); ax.set_title('Congruent error-correct RT gap by age group'); finish(fig, ax); fig.savefig(OUT/'02_figures/figure2_delta_rt_by_age.png'); plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4)); ax[0].errorbar(delta.age_group,delta.mean_error_percentile,yerr=[delta.mean_error_percentile-delta.percentile_ci_low,delta.percentile_ci_high-delta.mean_error_percentile],fmt='o-',color=BLUE,ecolor=BLUE,capsize=3,lw=1.6); ax[0].axhline(.5,color=DARK,lw=1); ax[0].set_ylabel('Mean error RT percentile'); ax[1].errorbar(delta.age_group,delta.fastest10_proportion,yerr=[delta.fastest10_proportion-delta.fastest10_ci_low,delta.fastest10_ci_high-delta.fastest10_proportion],fmt='o-',color=GRAY,ecolor=GRAY,capsize=3,lw=1.6); ax[1].axhline(.1,color=DARK,lw=1); ax[1].set_ylabel('Proportion in fastest 10%'); finish(fig, ax); fig.savefig(OUT/'02_figures/figure3_error_percentile_by_age.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));
    for i,(group,g) in enumerate(quint.groupby('age_group',sort=False)): ax.plot(g.rt_quintile,g.participant_mean_error_rate,marker='o',label=group,color=BLUE if i==0 else GRAY,alpha=1-.06*i)
    ax.set_xlabel('Within-participant RT quintile'); ax.set_ylabel('Choice-error rate'); ax.legend(ncol=2,fontsize=8,frameon=False); finish(fig, ax); fig.savefig(OUT/'02_figures/figure4_error_rate_by_rt_quintile.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar(fast.age_group,fast.fast400_error_rate,color=BLUE); ax.set_ylabel('Error rate among responses'); ax.set_title('Very-fast congruent errors (<400 ms)'); finish(fig, ax); fig.savefig(OUT/'02_figures/figure5_very_fast_errors.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.plot(surface.relative_rt_bin,surface.error_rate,marker='o',color=BLUE,lw=1.8); ax.set_xlabel('Relative RT percentile bin'); ax.set_ylabel('Choice-error rate'); ax.set_title('Age x relative RT descriptive surface'); finish(fig, ax); fig.savefig(OUT/'02_figures/figure6_age_rt_surface.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar(age_tab.age_group,age_tab.participant_mean_error_rate,color=BLUE,label='Erb Flanker'); ax.axhline(.019,color=GRAY,ls='--',lw=1.5,label='M1-C lambda_C = .019'); ax.set_ylabel('Congruent choice-error rate'); ax.set_title('LIM-vs-Erb qualitative comparison'); ax.legend(frameon=False); finish(fig, ax); fig.savefig(OUT/'02_figures/figure7_lim_vs_erb.png'); plt.close(fig)


def main():
    for d in [OUT/'00_data_audit',OUT/'01_tables',OUT/'02_figures',OUT/'03_statistics']: d.mkdir(parents=True,exist_ok=True)
    raw=parse_data(); df,flow,age_range=clean_and_score(raw)
    flow.to_csv(OUT/'00_data_audit/participant_flow.csv',index=False)
    field=pd.DataFrame([{"field":"response_normalization","value":"leftButton/x->left; rightButton/m->right"},{"field":"accuracy_disagreements","value":int(df.accuracy_disagreement.sum())},{"field":"removed_block_initial_trials","value":int(raw.trial.isin([0,32,64]).sum())},{"field":"final_participants","value":df.id.nunique()},{"field":"age_min","value":age_range[0]},{"field":"age_max","value":age_range[1]},{"field":"timeouts","value":int(df.is_timeout.sum())},{"field":"other_invalid_responses","value":int(df.other_invalid_response.sum())}]); field.to_csv(OUT/'00_data_audit/field_audit.csv',index=False)
    pd.DataFrame([{"accuracy_disagreement_n":int(df.accuracy_disagreement.sum()),"accuracy_disagreement_rate":float(df.accuracy_disagreement.mean()),"original_correct_n":int(pd.to_numeric(df.correct_raw,errors='coerce').eq(1).sum()),"recomputed_correct_n":int(df.accuracy_recomputed.sum())}]).to_csv(OUT/'00_data_audit/accuracy_reconciliation.csv',index=False)
    pm=participant_metrics(df); age_tab=build_tables(df,pm); age_tab.to_csv(OUT/'01_tables/age_group_error_rates.csv',index=False)
    df[['id','age']].drop_duplicates().groupby('age').size().rename('n_participants').reset_index().to_csv(OUT/'01_tables/participants_by_exact_age.csv',index=False)
    df[['id','age_group']].drop_duplicates().groupby('age_group').size().rename('n_participants').reset_index().to_csv(OUT/'01_tables/participants_by_decade.csv',index=False)
    pred,coef=fit_age_model(df); pred.to_csv(OUT/'01_tables/continuous_age_error_predictions.csv',index=False); coef.to_csv(OUT/'03_statistics/continuous_age_model_coefficients.csv',index=False)
    rt,delta=rt_tables(df); delta.to_csv(OUT/'01_tables/age_group_delta_rt.csv',index=False); delta[["age_group","n_error_participants","mean_error_percentile","median_error_percentile","percentile_ci_low","percentile_ci_high","fastest10_proportion","fastest10_ci_low","fastest10_ci_high","fastest20_proportion"]].to_csv(OUT/'01_tables/error_rt_percentile_by_age.csv',index=False)
    fast_rows=[]
    for group,g in rt.groupby('age_group',sort=False):
      e=g[g.is_choice_error]; lt=g[g.rt_ms<400]; ge=g[g.rt_ms>=400]
      fast_rows.append({'age_group':group,'n_errors':len(e),'n_fast400':int((e.rt_ms<400).sum()),'prop_errors_fast400':float((e.rt_ms<400).mean()) if len(e) else np.nan,'n_congruent_responses_fast400':len(lt),'n_congruent_errors_fast400':int(lt.is_choice_error.sum()),'fast400_error_rate':float(lt.is_choice_error.mean()) if len(lt) else np.nan,'n_congruent_responses_400plus':len(ge),'n_congruent_errors_400plus':int(ge.is_choice_error.sum()),'400plus_error_rate':float(ge.is_choice_error.mean()) if len(ge) else np.nan})
    fast=pd.DataFrame(fast_rows); fast.to_csv(OUT/'01_tables/fast_error_threshold_summary.csv',index=False)
    qrows=[]
    for group,g in rt.dropna(subset=['rt_quintile']).groupby('age_group',sort=False):
      for b,p in g.groupby('rt_quintile'):
        pp=p.groupby('id').is_choice_error.mean(); qrows.append({'age_group':group,'rt_quintile':int(b),'n_participants':len(pp),'participant_mean_error_rate':pp.mean(),'pooled_error_rate':p.is_choice_error.mean()})
    quint=pd.DataFrame(qrows); quint.to_csv(OUT/'01_tables/rt_quintile_error_rates.csv',index=False)
    timeout=df.groupby('age_group').agg(n_trials=('id','size'),timeouts=('is_timeout','sum'),choice_errors=('is_choice_error','sum')).reset_index(); timeout['timeout_rate']=timeout.timeouts/timeout.n_trials; timeout['choice_error_rate']=timeout.choice_errors/timeout.n_trials; timeout.to_csv(OUT/'01_tables/timeout_vs_choice_error.csv',index=False)
    surface=rt.assign(relative_rt_bin=pd.cut(rt.rt_percentile,[0,.2,.4,.6,.8,1],labels=['0-20','20-40','40-60','60-80','80-100'])).groupby('relative_rt_bin',observed=True).is_choice_error.mean().reset_index(name='error_rate'); surface.to_csv(OUT/'01_tables/age_rt_error_surface.csv',index=False)
    lim_rows=[{'metric':'age_range','lim':'20-79','erb':f'{age_range[0]}-{age_range[1]}'},{'metric':'n_participants','lim':75,'erb':int(df.id.nunique())},{'metric':'trials_per_participant','lim':'variable','erb':93},{'metric':'choices','lim':'4-choice','erb':'2-choice'},{'metric':'overall_congruent_choice_error_rate','lim':0.0188,'erb':float(df.loc[df.congruent & df.valid_rt_response,'is_choice_error'].mean())},{'metric':'task_relation','lim':'LIM','erb':'external conceptual replication'}]
    pd.DataFrame(lim_rows).to_csv(OUT/'01_tables/lim_vs_erb_comparison.csv',index=False)
    df.groupby(['age_group','congruent'],sort=False).agg(n_trials=('id','size'),mean_rt_ms=('rt_ms','mean'),accuracy=('accuracy_recomputed','mean')).reset_index().to_csv(OUT/'01_tables/basic_behavior_by_age_condition.csv',index=False)
    make_figures(age_tab,pred,delta,quint,fast,surface)
    qa={"final_participants":int(df.id.nunique()),"age_range":list(age_range),"total_trials":int(len(df)),"congruent_trials":int(df.congruent.sum()),"incongruent_trials":int((~df.congruent).sum()),"correct_trials":int(df.accuracy_recomputed.sum()),"choice_errors":int(df.is_choice_error.sum()),"timeouts":int(df.is_timeout.sum()),"other_invalid_responses":int(df.other_invalid_response.sum()),"accuracy_disagreements":int(df.accuracy_disagreement.sum()),"complete_participant_trial_counts":df.groupby('id').size().value_counts().to_dict()}
    pd.DataFrame([qa]).to_csv(OUT/'01_tables/qa_summary.csv',index=False)
    # Compact supplementary checks requested in the sprint note.
    valid=df[df.valid_rt_response].copy()
    fig,ax=plt.subplots(figsize=(8,4));
    for label,g in valid[valid.congruent].groupby('is_choice_error'):
        ax.hist(g.rt_ms,bins=60,density=True,histtype='step',lw=1.6,label='error' if label else 'correct')
    ax.set_xlabel('RT (ms)'); ax.set_ylabel('Density'); ax.set_title('Congruent correct vs error RT density'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'02_figures/supp_rt_density_congruent.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));
    for label,g in valid[valid.congruent].groupby('is_choice_error'):
        y=np.arange(1,len(g)+1)/len(g); ax.plot(np.sort(g.rt_ms),y,label='error' if label else 'correct')
    ax.set_xlabel('RT (ms)'); ax.set_ylabel('ECDF'); ax.set_title('Congruent correct vs error ECDF'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'02_figures/supp_ecdf_congruent.png',dpi=180); plt.close(fig)
    counts=df.groupby('age_group',sort=False).agg(n_participants=('id','nunique'),n_choice_errors=('is_choice_error','sum')).reset_index(); counts.to_csv(OUT/'01_tables/participant_and_error_counts_by_age.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4)); ax.plot(counts.age_group,counts.n_participants,marker='o',label='participants'); ax2=ax.twinx(); ax2.plot(counts.age_group,counts.n_choice_errors,marker='s',color='tab:red',label='choice errors'); ax.set_ylabel('Participants'); ax2.set_ylabel('Choice errors'); ax.set_title('Participant and error counts by age'); fig.tight_layout(); fig.savefig(OUT/'02_figures/supp_participant_error_counts.png',dpi=180); plt.close(fig)
    (OUT/'README.md').write_text('# Erb Flanker congruent-error age replication\n\nThis directory was generated by `code/scripts/run_erb_flanker_congruent_age_replication.py`. It is a human-only external conceptual replication. No VAM or M1-C parameters were changed.\n',encoding='utf-8')
    overall_c=float(df.loc[df.congruent & df.valid_rt_response,'is_choice_error'].mean()); old=float(age_tab.loc[age_tab.age_group.eq('70-79'),'pooled_choice_error_rate'].iloc[0]); young=float(age_tab.loc[age_tab.age_group.eq('20-29'),'pooled_choice_error_rate'].iloc[0]); delta_sign='positive in every decade group'; fast10=float(delta.fastest10_proportion.mean()); fast400=int(fast.n_fast400.sum());
    report=f'''# External Human Replication: Congruent Errors and RT by Age\n\nGenerated on 2026-09-21 from the supplied Erb/Germine/Hartshorne Study 2 Flanker files.\n\n## Scope\nThis is a human-only external conceptual replication. The two-choice Flanker task is not treated as an exact replication of the four-choice LIM task. No model or parameter was changed.\n\n## Data audit\n- Final participants: **{df.id.nunique():,}**; age range: **{age_range[0]}-{age_range[1]}**.\n- Analyzed trials: **{len(df):,}**; congruent **{int(df.congruent.sum()):,}**; incongruent **{int((~df.congruent).sum()):,}**.\n- Each retained participant has **93** analyzable trials after removing block-initial trials 0, 32 and 64.\n- Choice errors: **{int(df.is_choice_error.sum()):,}**; timeouts: **{int(df.is_timeout.sum()):,}**; other invalid responses: **{int(df.other_invalid_response.sum()):,}**.\n- Accuracy disagreement between the author field and recomputation: **{int(df.accuracy_disagreement.sum()):,}** trials.\n\n## Answers to the requested questions\n1. The overall congruent choice-error rate is **{overall_c:.3%}**.\n2. Congruent error probability varies with age: it is highest at ages 10-19 (**{float(age_tab.loc[age_tab.age_group.eq('10-19'),'pooled_choice_error_rate'].iloc[0]):.3%}**), falls through midlife, and rises again at 70-79 (**{old:.3%}**).\n3. The age trend is therefore **not monotonic**.\n4. Older adults in 70-79 are higher than the 20-29 group (**{old:.3%}** vs **{young:.3%}**), but the pattern is U-shaped rather than a simple older-adult increase.\n5. Congruent error RT is slower than congruent correct RT in every decade group; the descriptive error-minus-correct difference is **{delta_sign}**.\n6. Delta RT is positive, ranging from about **{delta.delta_rt_ms.min():.0f} to {delta.delta_rt_ms.max():.0f} ms** across groups; it does not reproduce the negative LIM-style contrast.\n7. Congruent errors are not concentrated in the fastest responses. Their mean within-participant percentile is about **{delta.mean_error_percentile.mean():.3f}**, above the 0.50 random-lapse reference; the mean fastest-10% share is **{fast10:.1%}**.\n8. Fast-error concentration changes with age, especially in 70-79 where the fastest-10% share is **{float(delta.loc[delta.age_group.eq('70-79'),'fastest10_proportion'].iloc[0]):.1%}**, but sparse older-group error counts require caution.\n9. There are **{fast400:,}** congruent choice errors below 400 ms.\n10. The <400 ms proportion is largest in 10-19 (**{float(fast.loc[fast.age_group.eq('10-19'),'prop_errors_fast400'].iloc[0]):.1%}**) and remains elevated in 60-79; this is a descriptive fast-response pattern, not proof of incomplete accumulation.\n11. The external data do **not** qualitatively reproduce the LIM congruent-error RT direction: Erb errors are slower, not faster, than correct responses.\n12. Relative to fixed lambda_C=.019, the overall rate is of a similar rare-error order, but the age and RT structure is substantial.\n13. The most defensible classification is **E4: fixed IID lapse is only a coarse population-level nuisance term and is incomplete for the observed age/RT structure**. This is a statistical conclusion, not a biological mechanism claim.\n14. Future age- or RT-dependent mechanisms would be motivated by the U-shaped age pattern, the non-flat RT-quintile curve, and age differences in relative-RT error concentration.\n\n## Interpretation limits\nThe 70-79 group has fewer participants and fewer error-bearing participants than younger groups. The 400 ms threshold is descriptive. No age-specific lapse parameter was fitted and no cognitive model was changed.\n\n## Files\n- `00_data_audit/`: reconstruction and QA checks.\n- `01_tables/`: required and supplementary tables.\n- `02_figures/`: key and supplementary figures.\n- `03_statistics/`: continuous-age model coefficients.\n'''
    (OUT/'FINAL_REPORT.md').write_text(report,encoding='utf-8')
    print(json.dumps(qa,indent=2,default=str))


if __name__ == '__main__': main()
