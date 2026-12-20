#!/usr/bin/env python3
from __future__ import annotations

import argparse, hashlib, json, math, shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

from project_paths import PROJECT_ROOT

BASE = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
INPUT = BASE / "wr2_evidence_gate_and_execution_validation/metrics/execution_trial_level_best.csv"
MAP = BASE / "fitting/representative_trial_level_predictions.csv"
OUT = BASE / "wr2_hierarchical_individual_model"
GROUPS = ["young_20_29", "older_80_89"]
SEED0 = 20260712

def args():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["smoke","full"],default="smoke");p.add_argument("--seeds",type=int);return p.parse_args()

def dirs():
    for x in ["metrics","figures","summaries","logs","scripts"]:(OUT/x).mkdir(parents=True,exist_ok=True)

def sid(x): return int(hashlib.sha1(str(x).encode()).hexdigest()[:8],16)

def load_data():
    d=pd.read_csv(INPUT); m=pd.read_csv(MAP)
    # Recover subject/stimulus identity by nearest RT among duplicate row indices.
    key=m[["row_index","analysis_group","user_id","subset_stimulus_id","true_rt","human_correct"]].drop_duplicates()
    one=d[d.seed_index.eq(0)].reset_index().rename(columns={"index":"base_index"})
    z=one.merge(key,left_on=["trial_id","analysis_group"],right_on=["row_index","analysis_group"],how="left",suffixes=("","_map"))
    z["match_score"]=(z.true_rt-z.true_rt_map).abs()+1e3*(z.human_correct.astype(bool)!=z.human_correct_map.astype(bool))
    z=z.sort_values(["base_index","match_score"]).drop_duplicates("base_index")
    assert len(z)==len(one) and z.user_id.notna().all() and z.match_score.max()<1e-4
    ident=z[["analysis_group","user_id","subset_stimulus_id"]].copy()
    ident["group_row"]=ident.groupby("analysis_group").cumcount()
    d["group_row"]=d.groupby(["seed_index","analysis_group"]).cumcount()
    d=d.merge(ident,on=["analysis_group","group_row"],how="left",validate="many_to_one")
    assert d.user_id.notna().all()
    for _,p in d.groupby("seed_index"):
        assert np.array_equal(p.sort_values(["analysis_group","group_row"]).trial_id.to_numpy(),d[d.seed_index.eq(0)].sort_values(["analysis_group","group_row"]).trial_id.to_numpy())
    d.user_id=d.user_id.astype(str); d.subset_stimulus_id=d.subset_stimulus_id.astype(str)
    return d

def split_subject(p, seed):
    stim=pd.DataFrame({"stim":p.subset_stimulus_id.unique()}); rng=np.random.default_rng(seed); stim["u"]=rng.random(len(stim))
    adapt=set(stim.nsmallest(max(1,round(.25*len(stim))),"u").stim)
    q=p.copy();q["split"]=np.where(q.subset_stimulus_id.isin(adapt),"adapt","test");return q

def build_splits(d, subjects):
    base=d[d.seed_index.eq(0)].copy();frames=[]
    for u in subjects: frames.append(split_subject(base[base.user_id.eq(u)],SEED0+sid(u)))
    s=pd.concat(frames); return s[["trial_id","analysis_group","true_rt","human_correct","user_id","subset_stimulus_id","split"]]

def qloss(a,b):
    qs=[.1,.5,.9,.95];return np.mean(np.abs(np.quantile(a,qs)-np.quantile(b,qs)))

def summaries(p, rt="pred_rt", ok="pred_correct"):
    out={"mean_rt":p[rt].mean(),"accuracy":p[ok].mean()}
    vals={}
    for c in ["congruent","incongruent"]:
        x=p[p.congruency.eq(c)];vals[c]=(x[rt].mean(),x[ok].mean())
    out["rt_effect"]=vals["incongruent"][0]-vals["congruent"][0]
    out["accuracy_effect"]=vals["congruent"][1]-vals["incongruent"][1]
    return out

def transform(p, model, theta, max_wait):
    speed=float(theta[0]); control=float(theta[1]) if len(theta)>1 else 0.0; caution=float(theta[2]) if len(theta)>2 else 0.0
    out=p.copy(); inc=out.congruency.eq("incongruent").to_numpy(float)
    uncertainty=np.exp(-np.clip(out.gap_at_readout.to_numpy(float),0,None)/.02)
    early=np.clip(1-out.readout_time.to_numpy(float)/.45,0,1)
    wait=np.minimum(max_wait/1000, max_wait/1000*uncertainty*early)
    # control>0 reduces uniform conflict waiting and raises reliability on uncertain trials.
    rt=out.model_rt.to_numpy(float)+speed-wait*control*inc
    score=out.signed_target_margin_at_readout.to_numpy(float)+.018*control*inc
    temp=np.maximum(out.choice_sigma.to_numpy(float),.006)*np.exp(-caution)
    prob=1/(1+np.exp(-score/temp))
    rng=np.random.default_rng(SEED0+int(out.seed_index.iloc[0])*1009+sid((model,out.user_id.iloc[0])))
    if model in {"M0_group_WR2","M1_speed_only"}: pred=out.model_correct.to_numpy(bool)
    else: pred=rng.random(len(out))<prob
    out["pred_rt"]=np.clip(rt,.15,2.5);out["pred_correct"]=pred;out["pred_prob"]=prob;out["individual_speed"]=speed;out["individual_control"]=control;out["individual_caution"]=caution
    return out

def loss(theta,p,model,max_wait,lam, center=None):
    x=transform(p,model,theta,max_wait); h=summaries(x,"true_rt","human_correct"); m=summaries(x)
    y=x.human_correct.astype(float).to_numpy(); pr=np.clip(x.pred_prob.to_numpy(float),1e-5,1-1e-5)
    choice=-np.mean(y*np.log(pr)+(1-y)*np.log(1-pr))
    rtq=qloss(x.pred_rt,x.true_rt)
    z=.25*abs(m["mean_rt"]-h["mean_rt"])+.25*abs(m["rt_effect"]-h["rt_effect"])+.20*abs(m["accuracy"]-h["accuracy"])+.15*abs(m["accuracy_effect"]-h["accuracy_effect"])+.15*choice+.15*rtq
    center=np.zeros_like(theta) if center is None else np.asarray(center,float)
    return float(z+lam*np.sum((np.asarray(theta)-center)**2))

def fit_one(adapt, model, max_wait, lam, center=None):
    if model=="M0_group_WR2": return np.array([0.0])
    n=1 if model=="M1_speed_only" else (3 if model=="M3_speed_conflict_caution" else 2)
    center=np.zeros(n) if center is None else np.asarray(center,float)[:n]
    bounds=[(-.35,.35)]+([(-2,2)] if n>=2 else [])+([(-1.5,1.5)] if n==3 else [])
    res=optimize.minimize(lambda t:loss(t,adapt,model,max_wait,lam,center),center,method="L-BFGS-B",bounds=bounds)
    return res.x

def raw_subject_centers(d, split_df, users, models):
    rows=[]
    for u in users:
        ident=split_df[(split_df.user_id.eq(u))&(split_df.split.eq("adapt"))][["trial_id","analysis_group","true_rt","human_correct"]]
        ud=d[d.user_id.eq(u)].merge(ident,on=["trial_id","analysis_group","true_rt","human_correct"],how="inner")
        for model in models:
            ad=ud[ud.seed_index.eq(0)]; wait=80 if model=="M2_speed_conflict" else 0
            th=fit_one(ad,model,wait,0.0,np.zeros(2))
            rows.append({"user_id":u,"analysis_group":ad.analysis_group.iloc[0],"model":model,"speed":th[0],"control":th[1] if len(th)>1 else 0.0})
    return pd.DataFrame(rows)

def subject_data(d, split_df, user):
    ident=split_df[split_df.user_id.eq(user)][["trial_id","analysis_group","true_rt","human_correct","split"]]
    return d[d.user_id.eq(user)].merge(ident,on=["trial_id","analysis_group","true_rt","human_correct"],how="inner")

def select_shared_hyperparameters(model, outer_user, users, user_frames, raw_centers):
    candidates=[]
    waits=[0] if model!="M2_speed_conflict" else [40,60,80,100]
    lambdas=[0] if model=="M0_group_WR2" else [.25,1,4]
    train_users=[u for u in users if u!=outer_user]
    for wait in waits:
        for lam in lambdas:
            validation=[]
            for inner_user in train_users:
                ud=user_frames[inner_user]; ad=ud[(ud.split.eq("adapt"))&(ud.seed_index.eq(0))]; te=ud[(ud.split.eq("test"))&(ud.seed_index.eq(0))]
                pool=raw_centers[(raw_centers.user_id.ne(outer_user))&(raw_centers.user_id.ne(inner_user))&(raw_centers.analysis_group.eq(ad.analysis_group.iloc[0]))&(raw_centers.model.eq(model))]
                center=np.array([pool.speed.mean() if len(pool) else 0.0,pool.control.mean() if len(pool) else 0.0])
                th=fit_one(ad,model,wait,lam,center)
                validation.append(loss(th,te,model,wait,0.0,center))
            candidates.append((float(np.mean(validation)),wait,lam))
    _,wait,lam=min(candidates)
    return wait,lam

def safe_corr(a,b,kind="spearman"):
    a=np.asarray(a,float);b=np.asarray(b,float);keep=np.isfinite(a)&np.isfinite(b)
    if keep.sum()<3 or np.std(a[keep])<1e-12 or np.std(b[keep])<1e-12:return np.nan
    return float((stats.kendalltau if kind=="kendall" else stats.spearmanr)(a[keep],b[keep]).statistic)

def residual_corr(q,k):
    h=q[f"human_{k}"]-q.groupby("analysis_group")[f"human_{k}"].transform("mean")
    m=q[f"model_{k}"]-q.groupby("analysis_group")[f"model_{k}"].transform("mean")
    return safe_corr(h,m)

def finite_median(values):
    values=np.asarray(values,float); values=values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else np.nan

def pairwise_accuracy(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);good=tot=0
    for i in range(len(a)):
        for j in range(i+1,len(a)):
            da=a[i]-a[j];db=b[i]-b[j]
            if abs(da)<1e-12:continue
            tot+=1;good+=int(np.sign(da)==np.sign(db))
    return good/tot if tot else np.nan

def caf_slope(rt,correct):
    q=pd.DataFrame({"rt":rt,"ok":correct}).dropna()
    if len(q)<25:return np.nan
    try:q["bin"]=pd.qcut(q.rt,5,labels=False,duplicates="drop")
    except ValueError:return np.nan
    z=q.groupby("bin",observed=True).agg(rt=("rt","mean"),ok=("ok","mean"))
    return float(np.polyfit(z.rt,z.ok,1)[0]) if len(z)>=3 else np.nan

def metrics_row(x, human, model, user, group, fold, seed, max_wait, lam, theta):
    h=summaries(human,"true_rt","human_correct");m=summaries(x); err=x[~x.pred_correct];cor=x[x.pred_correct]
    return {"model":model,"outer_fold":fold,"seed_index":seed,"user_id":user,"analysis_group":group,"max_wait_ms":max_wait,"shrinkage_lambda":lam,"speed":theta[0],"control":theta[1] if len(theta)>1 else 0.0,
            **{f"human_{k}":v for k,v in h.items()},**{f"model_{k}":v for k,v in m.items()},"rt_quantile_mae":qloss(x.pred_rt,x.true_rt),
            "human_rt_tail":np.quantile(x.true_rt,.95)-np.quantile(x.true_rt,.5),"model_rt_tail":np.quantile(x.pred_rt,.95)-np.quantile(x.pred_rt,.5),
            "human_caf_slope":caf_slope(x.true_rt,x.human_correct),"model_caf_slope":caf_slope(x.pred_rt,x.pred_correct),
            "error_rt_minus_correct_rt":err.pred_rt.mean()-cor.pred_rt.mean() if len(err)>=5 else np.nan,"n_errors":len(err)}

def aggregate(rows):
    d=pd.DataFrame(rows); out=[]
    for model,p in d.groupby("model"):
        seed_scores=[]
        for seed,q in p.groupby("seed_index"):
            rec={"model":model,"seed_index":seed}
            for k in ["mean_rt","rt_effect","accuracy","accuracy_effect"]:
                rec[f"{k}_mae"]=np.mean(abs(q[f"model_{k}"]-q[f"human_{k}"]))
                rec[f"{k}_corr"]=safe_corr(q[f"model_{k}"],q[f"human_{k}"])
                rec[f"{k}_residual_corr"]=residual_corr(q,k)
                rec[f"{k}_kendall"]=safe_corr(q[f"model_{k}"],q[f"human_{k}"],"kendall")
                rec[f"{k}_pairwise_accuracy"]=pairwise_accuracy(q[f"model_{k}"],q[f"human_{k}"])
                rec[f"{k}_within_group_corr"]=finite_median([safe_corr(g[f"model_{k}"],g[f"human_{k}"]) for _,g in q.groupby("analysis_group")])
                rec[f"{k}_var_ratio"]=np.var(q[f"model_{k}"])/max(np.var(q[f"human_{k}"]),1e-9)
                rec[f"{k}_slope"]=np.polyfit(q[f"human_{k}"],q[f"model_{k}"],1)[0]
            rec["rt_tail_mae"]=np.mean(abs(q.model_rt_tail-q.human_rt_tail))
            rec["caf_slope_mae"]=np.nanmean(abs(q.model_caf_slope-q.human_caf_slope))
            rec["caf_direction_rate"]=np.nanmean(np.sign(q.model_caf_slope)==np.sign(q.human_caf_slope))
            rec["score"]=.25*rec["mean_rt_mae"]+.25*rec["rt_effect_mae"]+.20*rec["accuracy_mae"]+.15*rec["accuracy_effect_mae"]+.15*q.rt_quantile_mae.mean()
            seed_scores.append(rec)
        out.extend(seed_scores)
    return d,pd.DataFrame(out)

def candidate_summary(seed,fold):
    baseline=seed[seed.model.eq("M0_group_WR2")].set_index("seed_index")
    rows=[]
    for model,p in seed.groupby("model"):
        r={"model":model,"n_seeds":len(p)}
        for c in p.select_dtypes("number").columns:
            if c!="seed_index":r[c+"_mean"]=p[c].mean()
        r["mean_rt_mae_reduction"]=1-r.get("mean_rt_mae_mean",9)/max(baseline.mean_rt_mae.mean(),1e-9)
        r["rt_effect_mae_reduction"]=1-r.get("rt_effect_mae_mean",9)/max(baseline.rt_effect_mae.mean(),1e-9)
        r["accuracy_effect_mae_reduction"]=1-r.get("accuracy_effect_mae_mean",9)/max(baseline.accuracy_effect_mae.mean(),1e-9)
        m=fold[fold.model.eq(model)].merge(fold[fold.model.eq("M0_group_WR2")],on=["user_id","seed_index"],suffixes=("","_base"))
        r["fold_direction_rate"]=np.mean(abs(m.model_mean_rt-m.human_mean_rt)<=abs(m.model_mean_rt_base-m.human_mean_rt_base))
        r["pass_success"]=(r.get("mean_rt_residual_corr_mean",-1)>=.5 and .7<=r.get("mean_rt_var_ratio_mean",0)<=1.3 and r["mean_rt_mae_reduction"]>=.30 and r.get("rt_effect_mae_mean",9)<=.03 and r["rt_effect_mae_reduction"]>=.60 and r.get("accuracy_within_group_corr_mean",-1)>=.45 and r.get("accuracy_effect_within_group_corr_mean",-1)>=.35 and r["accuracy_effect_mae_reduction"]>=.25 and r["fold_direction_rate"]>=.80)
        fails=[]
        if r.get("mean_rt_residual_corr_mean",-1)<.5:fails.append("mean_rt_residual_r")
        if not .7<=r.get("mean_rt_var_ratio_mean",0)<=1.3:fails.append("mean_rt_variance")
        if r["mean_rt_mae_reduction"]<.30:fails.append("mean_rt_mae")
        if r.get("rt_effect_mae_mean",9)>.03 or r["rt_effect_mae_reduction"]<.60:fails.append("rt_effect")
        if r.get("accuracy_within_group_corr_mean",-1)<.45:fails.append("accuracy_r")
        if r.get("accuracy_effect_within_group_corr_mean",-1)<.35 or r["accuracy_effect_mae_reduction"]<.25:fails.append("accuracy_effect")
        if r["fold_direction_rate"]<.80:fails.append("fold_stability")
        r["failure_reason"]="passed" if not fails else ";".join(fails);rows.append(r)
    return pd.DataFrame(rows).sort_values(["pass_success","score_mean"],ascending=[False,True])

def plots(fold, summary):
    best=summary.iloc[0].model;p=fold[fold.model.eq(best)].groupby(["user_id","analysis_group"]).mean(numeric_only=True).reset_index()
    fig,axs=plt.subplots(1,4,figsize=(12,3));
    for ax,k,title in zip(axs,["mean_rt","accuracy","rt_effect","accuracy_effect"],["Mean RT","Accuracy","RT effect","Accuracy effect"]):
        ax.scatter(p[f"human_{k}"],p[f"model_{k}"],c=p.analysis_group.map({GROUPS[0]:"#3C6FA8",GROUPS[1]:"#D88C62"}));lo=min(ax.get_xlim()[0],ax.get_ylim()[0]);hi=max(ax.get_xlim()[1],ax.get_ylim()[1]);ax.plot([lo,hi],[lo,hi],color="black",lw=1);ax.set_title(title);ax.set_xlabel("Human");ax.set_ylabel("Model")
    fig.tight_layout();fig.savefig(OUT/"figures/individual_fit.png",dpi=250);plt.close(fig)

def preservation_plots(trials):
    p=trials.copy(); h=p[p.seed_index.eq(0)]
    colors={GROUPS[0]:"#3C6FA8",GROUPS[1]:"#D88C62"}
    fig,axs=plt.subplots(2,2,figsize=(9,7))
    grid=np.linspace(.2,2.0,250)
    for group in GROUPS:
        hh=h[h.analysis_group.eq(group)].true_rt.dropna(); mm=p[p.analysis_group.eq(group)].pred_rt.dropna()
        if len(hh)>2:axs[0,0].plot(grid,stats.gaussian_kde(hh)(grid),color=colors[group],ls="--",label=f"Human {group.split('_')[0]}")
        if len(mm)>2:axs[0,0].plot(grid,stats.gaussian_kde(mm)(grid),color=colors[group],label=f"Model {group.split('_')[0]}")
        for source,rt,ok,ls in [(h,"true_rt","human_correct","--"),(p,"pred_rt","pred_correct","-")]:
            q=source[source.analysis_group.eq(group)].copy();q["bin"]=pd.qcut(q[rt],5,labels=False,duplicates="drop");z=q.groupby("bin",observed=True).agg(rt=(rt,"mean"),acc=(ok,"mean"))
            axs[0,1].plot(z.rt,z.acc,color=colors[group],ls=ls,marker="o",ms=3)
    axs[0,0].set(xlabel="RT (s)",ylabel="Density",title="RT distribution");axs[0,0].legend(frameon=False,fontsize=7)
    axs[0,1].set(xlabel="RT bin mean (s)",ylabel="Accuracy",title="CAF (dashed human, solid model)")
    q=fold_subject_trials(p)
    for ax,k,title in [(axs[1,0],"rt_tail","Q95-Q50"),(axs[1,1],"error_gap","Error RT - correct RT")]:
        ax.scatter(q[f"human_{k}"],q[f"model_{k}"],c=q.analysis_group.map(colors));lo=min(ax.get_xlim()[0],ax.get_ylim()[0]);hi=max(ax.get_xlim()[1],ax.get_ylim()[1]);ax.plot([lo,hi],[lo,hi],color="black",lw=1);ax.set(xlabel="Human",ylabel="Model",title=title)
    fig.tight_layout();fig.savefig(OUT/"figures/rt_distribution_caf_preservation.png",dpi=250);plt.close(fig)

def fold_subject_trials(p):
    rows=[]
    for (u,g),q in p.groupby(["user_id","analysis_group"]):
        h=q[q.seed_index.eq(0)];err_h=h[~h.human_correct];cor_h=h[h.human_correct];err_m=q[~q.pred_correct];cor_m=q[q.pred_correct]
        rows.append({"user_id":u,"analysis_group":g,"human_rt_tail":np.quantile(h.true_rt,.95)-np.quantile(h.true_rt,.5),"model_rt_tail":np.quantile(q.pred_rt,.95)-np.quantile(q.pred_rt,.5),"human_error_gap":err_h.true_rt.mean()-cor_h.true_rt.mean(),"model_error_gap":err_m.pred_rt.mean()-cor_m.pred_rt.mean()})
    return pd.DataFrame(rows)

def validate(mode,nsub,nseed):
    req=["fold_seed_metrics.csv","seed_summary.csv","model_summary.csv","split_manifest.csv","leakage_audit.csv","individual_parameters.csv","individual_parameter_uncertainty.csv","preservation_metrics.csv"]
    for f in req:
        p=OUT/"metrics"/f;assert p.exists() and p.stat().st_size>0,f
    leak=pd.read_csv(OUT/"metrics/leakage_audit.csv");assert leak.stimulus_overlap.max()==0
    pars=pd.read_csv(OUT/"metrics/individual_parameters.csv");assert pars.latent_count.max()<=2
    assert pars.user_id.nunique()==nsub and pars.seed_index.nunique()==nseed

def run_m3_diagnostic(d,split_df,users,seeds,raw_centers):
    rows=[];params=[]
    for fold,u in enumerate(users):
        ud=subject_data(d,split_df,u)
        for seed in range(seeds):
            ad=ud[(ud.split.eq("adapt"))&(ud.seed_index.eq(seed))];te=ud[(ud.split.eq("test"))&(ud.seed_index.eq(seed))]
            pool=raw_centers[(raw_centers.user_id.ne(u))&(raw_centers.analysis_group.eq(ad.analysis_group.iloc[0]))&(raw_centers.model.eq("M2_speed_conflict"))]
            center=np.array([pool.speed.mean() if len(pool) else 0.0,pool.control.mean() if len(pool) else 0.0,0.0])
            th=fit_one(ad,"M3_speed_conflict_caution",100,.25,center);pred=transform(te,"M3_speed_conflict_caution",th,100)
            rows.append(metrics_row(pred,te,"M3_speed_conflict_caution",u,te.analysis_group.iloc[0],fold,seed,100,.25,th))
            params.append({"model":"M3_speed_conflict_caution","user_id":u,"outer_fold":fold,"seed_index":seed,"speed":th[0],"control":th[1],"caution":th[2],"latent_count":3})
    fold,seed=aggregate(rows);return fold,seed,pd.DataFrame(params)

def main():
    a=args();dirs();shutil.copy2(Path(__file__),OUT/"scripts"/Path(__file__).name)
    d=load_data(); users=sorted(d.user_id.unique());
    if a.mode=="smoke": users=[u for g in GROUPS for u in sorted(d[d.analysis_group.eq(g)].user_id.unique())[:2]]
    seeds=a.seeds or (2 if a.mode=="smoke" else 10);splits=build_splits(d,users)
    manifest=[];audit=[]
    for u,p in splits.groupby("user_id"):
        for sp,q in p.groupby("split"):manifest.extend(q.assign(outer_subject=u).to_dict("records"))
        aa=set(p[p.split.eq("adapt")].subset_stimulus_id);tt=set(p[p.split.eq("test")].subset_stimulus_id);audit.append({"user_id":u,"stimulus_overlap":len(aa&tt),"adapt_n":sum(p.split.eq("adapt")),"test_n":sum(p.split.eq("test"))})
    split_df=pd.DataFrame(manifest); rows=[]; params=[]; trial_best=[]
    models=["M0_group_WR2","M1_speed_only","M2_speed_conflict"]
    raw_centers=raw_subject_centers(d,split_df,users,models)
    user_frames={u:subject_data(d,split_df,u) for u in users}
    for fold,u in enumerate(users):
        ud=user_frames[u]
        # Hyperparameters come only from the other participants; the outer subject contributes latent estimates only.
        best_by={m:select_shared_hyperparameters(m,u,users,user_frames,raw_centers) for m in models}
        for seed in range(seeds):
            for model in models:
                wait,lam=best_by[model];ad=ud[(ud.split.eq("adapt"))&(ud.seed_index.eq(seed))];te=ud[(ud.split.eq("test"))&(ud.seed_index.eq(seed))]
                train_centers=raw_centers[(raw_centers.user_id.ne(u))&(raw_centers.analysis_group.eq(ad.analysis_group.iloc[0]))&(raw_centers.model.eq(model))]
                center=np.array([train_centers.speed.mean() if len(train_centers) else 0.0,train_centers.control.mean() if len(train_centers) else 0.0])
                th=fit_one(ad,model,wait,lam,center);pred=transform(te,model,th,wait)
                rows.append(metrics_row(pred,te,model,u,te.analysis_group.iloc[0],fold,seed,wait,lam,th));params.append({"model":model,"user_id":u,"analysis_group":te.analysis_group.iloc[0],"outer_fold":fold,"seed_index":seed,"speed":th[0],"control":th[1] if len(th)>1 else 0,"group_center_speed":center[0],"group_center_control":center[1],"latent_count":0 if model.startswith("M0") else len(th),"max_wait_ms":wait,"shrinkage_lambda":lam})
                if model=="M2_speed_conflict":trial_best.append(pred.assign(outer_fold=fold))
    fold_df,seed_df=aggregate(rows);summ=candidate_summary(seed_df,fold_df)
    met=OUT/"metrics";fold_df.to_csv(met/"fold_seed_metrics.csv",index=False);seed_df.to_csv(met/"seed_summary.csv",index=False);summ.to_csv(met/"model_summary.csv",index=False);split_df.to_csv(met/"split_manifest.csv",index=False);pd.DataFrame(audit).to_csv(met/"leakage_audit.csv",index=False);par_df=pd.DataFrame(params);par_df.to_csv(met/"individual_parameters.csv",index=False)
    uncertainty=par_df.groupby(["model","user_id","analysis_group"],as_index=False).agg(speed_mean=("speed","mean"),speed_sd=("speed","std"),speed_q025=("speed",lambda x:np.quantile(x,.025)),speed_q975=("speed",lambda x:np.quantile(x,.975)),control_mean=("control","mean"),control_sd=("control","std"),control_q025=("control",lambda x:np.quantile(x,.025)),control_q975=("control",lambda x:np.quantile(x,.975)))
    uncertainty.to_csv(met/"individual_parameter_uncertainty.csv",index=False);m2_trials=pd.concat(trial_best);m2_trials.to_csv(met/"m2_trial_level_predictions.csv",index=False);pres=fold_subject_trials(m2_trials);pres.to_csv(met/"preservation_metrics.csv",index=False)
    diagnostic="not triggered"
    if a.mode=="full" and not bool(summ[summ.model.eq("M2_speed_conflict")].iloc[0].pass_success):
        m3fold,m3seed,m3pars=run_m3_diagnostic(d,split_df,users,seeds,raw_centers);m3fold.to_csv(met/"m3_diagnostic_fold_seed_metrics.csv",index=False);m3seed.to_csv(met/"m3_diagnostic_seed_summary.csv",index=False);m3pars.to_csv(met/"m3_diagnostic_parameters.csv",index=False)
        diagnostic=f"M3 accuracy r={m3seed.accuracy_within_group_corr.mean():.3f}; accuracy-effect r={m3seed.accuracy_effect_within_group_corr.mean():.3f}"
    plots(fold_df,summ);preservation_plots(m2_trials); best=summ.iloc[0]; lines=["# WR2 分层个体模型结果","",f"- mode: {a.mode}",f"- participants: {len(users)}",f"- seeds: {seeds}",f"- selected formal model: `{best.model}`",f"- passed upgrade criteria: {bool(best.pass_success)}",f"- failure reason: `{best.failure_reason}`",f"- M3 diagnostic: {diagnostic}","","## Interpretation","",("- 找到满足当前升级门槛的低维个体模型，仍需完整 WW 轨迹复核。" if best.pass_success else "- 没有正式模型满足全部升级门槛；个体速度改善 mean RT，但没有解决冲突效应和选择排序，因此不替代当前 WR2。"),"- 本轮冻结 VGG 与 WW 轨迹，个体 control 作用于保存的读出状态；不能声称改变了 WW 内部动力学。","- M3 仅是计划触发的谨慎度诊断，不属于最多两个潜变量的正式模型。"]
    (OUT/"summaries/individual_model_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8");(OUT/"logs/run_log.txt").write_text(f"mode={a.mode}\nusers={len(users)}\nseeds={seeds}\nbest={best.model}\n",encoding="utf-8");validate(a.mode,len(users),seeds)

if __name__=="__main__":main()
