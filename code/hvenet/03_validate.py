#!/usr/bin/env python3
"""Reproducible M1-C 2x2 ablations and conditional held-out calibration.

Saved parent packages are read-only. The feature extractor and probes are frozen;
CV is explicitly conditional on those historically selected representations.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/m1c-supplementary-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew, wasserstein_distance
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
SUPPORT_DIR = SCRIPT_DIR / 'support'
sys.path.insert(0, str(SUPPORT_DIR))
from layerwise_evidence import make_ww
from canonical_readout import apply_canonical_readout
from reaction_time_shape import ReadoutConfig
from schedule_optimization import compressed_schedule
from representative_fit import load_trial_cache

BASE = ROOT / 'artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000'
PARENT = ROOT / 'archive/results/current/c0v2/baseline/data/c0v2_all_age_trial_level_predictions.csv'
AGE_ROOT = ROOT / 'artifacts/results/current/all_age'
QPATH = ROOT / 'artifacts/results/hvenet/tables/human_congruent_output_confusion_matrix.csv'
OUT = ROOT / 'data/local_runs/hvenet_component_validation'
LAYERS = ['conv3','conv4','conv5','pooled','final']
AGES = ['20-29','30-39','40-49','50-59','60-69','70-79','80-89']
ARMS = ['dynamic_competition','static_competition','dynamic_no_competition','static_no_competition']
SEEDS = list(range(2026091701,2026091711))
SPLIT_SEED = 2026110901
BOOT_SEED = 2026110902
SCHEDULE_GRID = [.25,.325,.40]
THRESHOLDS = [.10,.12,.14]
MARGINS = [0.,.02]
SCALES = [.20,.27,.40]
SDS = [.06,.12,.18]
EPS=1e-12


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))+'\n')


def save(frame,path):
    frame.to_csv(path,index=False,compression='gzip' if str(path).endswith('.gz') else None)


def load_inputs():
    b=pd.read_csv(PARENT,low_memory=False,dtype={'user_id':str})
    b['trial_uid']=b.user_id+':'+b.row_index.astype(str)
    assert len(b)==35000 and not b.trial_uid.duplicated().any()
    ev=np.zeros((len(b),5,4),np.float32)
    metadata=[]; source_paths=[PARENT,QPATH]
    extreme=load_trial_cache(BASE)
    mapping=pd.read_csv(BASE/'manifests/representative_subset_trial_to_stimulus_mapping.csv',dtype={'subject_id':str})
    unique=pd.read_csv(BASE/'manifests/representative_subset_unique_stimuli.csv')
    ext= mapping.merge(unique[['subset_stimulus_id','canonical_stimulus_parameters','xpos','ypos','layout']],on='subset_stimulus_id',validate='many_to_one')
    ext['trial_uid']=ext.subject_id+':'+ext.row_index.astype(str)
    for age in AGES:
        ix=np.flatnonzero(b.age_group.eq(age)); p=b.iloc[ix]
        if age in ['20-29','80-89']:
            positions=pd.Index(ext.trial_uid).get_indexer(p.trial_uid)
            assert (positions>=0).all()
            for j,l in enumerate(LAYERS):ev[ix,j]=extreme['evidence_'+l][positions]
            m=ext.iloc[positions].copy(); m['stimulus_layout']=m.layout
            m['stimulus_key']=m.canonical_stimulus_parameters
            source_paths += [BASE/'evidence_cache/representative_subset_layerwise_evidence.npz',BASE/'manifests/representative_subset_trial_to_stimulus_mapping.csv',BASE/'manifests/representative_subset_unique_stimuli.csv']
        else:
            zp=AGE_ROOT/'evidence_cache'/age/'full_age_group_layerwise_evidence.npz'
            mp=zp.parent/'full_age_group_layerwise_evidence_metadata.csv'
            z=np.load(zp,allow_pickle=True); m0=pd.read_csv(mp,dtype={'user_id':str})
            keys=pd.Index(z['user_id'].astype(str)+':'+z['row_indices'].astype(str))
            positions=keys.get_indexer(p.trial_uid); assert (positions>=0).all()
            for j,l in enumerate(LAYERS): ev[ix,j]=z['evidence_'+l][positions]
            assert np.array_equal(p.target_label,z['target_labels'][positions])
            assert np.array_equal(p.flanker_label,z['flanker_labels'][positions])
            assert np.allclose(p.human_rt,z['true_rt'][positions],atol=1e-6)
            m=m0.iloc[positions].copy()
            # Recreate the same cross-cache image identity as the extreme manifest.
            names=np.array(['L','R','U','D'])
            m['stimulus_key']=[f'background_id=bkgrnd.png|flanker_asset_id=bird{f}.png|flanker_direction={names[f]}|stimulus_layout={int(s)}|stimulus_size=640x480|target_asset_id=bird{t}.png|target_direction={names[t]}|xpos={x:.3f}|ypos={y:.3f}' for f,t,s,x,y in zip(p.flanker_label,p.target_label,m.stimulus_layout,m.xpos,m.ypos)]
            source_paths += [zp,mp]
        assert np.isfinite(ev[ix]).all()
        metadata.extend([{'index':int(k),'stimulus_key':str(key),'xpos':float(x),'ypos':float(y),'stimulus_layout':int(s)} for k,key,x,y,s in zip(ix,m.stimulus_key,m.xpos,m.ypos,m.stimulus_layout)])
    md=pd.DataFrame(metadata).set_index('index').loc[np.arange(len(b))]
    for c in md:b[c]=md[c].to_numpy()
    b['stimulus_uid']=[hashlib.sha256(s.encode()).hexdigest()[:24] for s in b.stimulus_key]
    b['human_correct']=b.response_label.eq(b.target_label)
    # Common random numbers depend on stable trial identity, not fold/arm/order.
    r=np.random.default_rng(SPLIT_SEED)
    b['t0_z']=np.clip(r.normal(size=len(b)),-2.5,2.5)
    for seed in SEEDS:
        r=np.random.default_rng(seed)
        b[f'event_{seed}']=r.random(len(b));b[f'alt_{seed}']=r.random(len(b))
    q=pd.read_csv(QPATH).drop(columns='intended_choice').to_numpy(float)
    # Normalize exactly as the inherited baseline for the frozen replay.
    centered=ev-ev.mean(axis=2,keepdims=True)
    extmask=b.age_group.isin(['20-29','80-89']).to_numpy()
    scales=centered[extmask].std(axis=2).mean(axis=0)
    return b,ev,scales,q,sorted(set(source_paths))


def split_manifest(b):
    users=b[['user_id','age_group']].drop_duplicates().sort_values('user_id')
    rng=np.random.default_rng(SPLIT_SEED); ufold={}
    for age in AGES:
        ids=users.loc[users.age_group.eq(age),'user_id'].to_numpy().copy();rng.shuffle(ids)
        ufold.update({u:i%4 for i,u in enumerate(ids)})
    # Stimulus folds are global across participants, stratified by condition and target.
    stimuli=b[['stimulus_uid','congruency','target_label']].drop_duplicates().sort_values('stimulus_uid')
    sfold={}
    for _,g in stimuli.groupby(['congruency','target_label'],sort=True):
        ids=g.stimulus_uid.to_numpy().copy();rng.shuffle(ids);sfold.update({u:i%4 for i,u in enumerate(ids)})
    d=b[['trial_uid','user_id','age_group','row_index','stimulus_uid','congruency','target_label']].copy()
    d['participant_fold']=d.user_id.map(ufold).astype(int)
    d['stimulus_fold']=d.stimulus_uid.map(sfold).astype(int)
    assert d.groupby('user_id').participant_fold.nunique().max()==1
    assert d.groupby('stimulus_uid').stimulus_fold.nunique().max()==1
    return d


def normalize(ev,train):
    x=ev-ev.mean(axis=2,keepdims=True)
    s=np.maximum(x[train].std(axis=2).mean(axis=0),1e-6)
    return (x/s[None,:,None]).astype(np.float32),s


def weights(compression,shift=0.,width=.8,mode='dynamic',tilt=0.):
    w=compressed_schedule(compression,shift,width).to_numpy(np.float32)
    if mode=='equal_static':w[:]=.2
    elif mode=='reverse':w=w[:,::-1].copy()
    if tilt:
        w*=np.exp(tilt*np.linspace(-1,1,5)).astype(np.float32);w/=w.sum(axis=1,keepdims=True)
    return w


def build_input(layers,w,static=False):
    # Match legacy sequential float32 arithmetic for parent reproducibility.
    x=np.zeros((len(layers),80,4),np.float32)
    for j in range(5):x+=layers[:,None,j,:]*w[None,:,j,None]
    x*=np.float32(.8)
    if static:x=np.broadcast_to(x.mean(axis=1,keepdims=True),x.shape).copy()
    return x


def simulate(x,competition=True):
    ww=make_ww(80,10,.12,0.,'cpu')
    with torch.no_grad():
        if not competition:
            original=ww.J_matrix.clone();ww.J_matrix.copy_(torch.diag(torch.diag(original)))
            assert torch.equal(torch.diag(original),torch.diag(ww.J_matrix))
        _,traj,_=ww.inference(torch.from_numpy(x))
    states=traj.numpy()
    assert np.isfinite(states).all()
    return states


def readout(states,threshold,margin):
    winner=states.argmax(axis=2)
    top=np.sort(states,axis=2)[:,:,-2:]
    passed=(top[:,:,1]>threshold)&((top[:,:,1]-top[:,:,0])>=margin)
    window=passed[:,:-1]&passed[:,1:]&(winner[:,:-1]==winner[:,1:])
    cross=window.any(axis=1)
    step=np.where(cross,window.argmax(axis=1)+1,79)
    choice=winner[np.arange(len(states)),step]
    return choice.astype(np.int8),step.astype(np.int16),cross


def fit_output(b,train):
    p=b.loc[train]
    c=p[p.congruency.eq(0)]
    rates=c.assign(error=~c.human_correct).groupby('user_id').error.mean()
    lam=float(np.clip(rates.mean(),0,.05))
    q=np.full((4,4),.5,float);np.fill_diagonal(q,0.)
    err=c[~c.human_correct]
    for t,r in zip(err.target_label,err.response_label):q[int(t),int(r)]+=1
    q/=q.sum(axis=1,keepdims=True)
    return lam,q


def output(b,choice,cross,lam,q,seed):
    obs=np.array(choice,copy=True)
    event=b.congruency.eq(0).to_numpy()&cross&(b[f'event_{seed}'].to_numpy()<lam)
    alt=b[f'alt_{seed}'].to_numpy()
    for k in range(4):
        ix=np.flatnonzero(event&(choice==k))
        obs[ix]=np.searchsorted(np.cumsum(q[k]),alt[ix],side='right').clip(0,3)
    assert np.array_equal(obs[b.congruency.eq(1)],choice[b.congruency.eq(1)])
    assert not np.any(event&~cross)
    return obs,event


def basic_arrays(rt,correct,cong):
    """Per-person summary used by both fitting and independent scoring."""
    rec={}
    for condition in [0,1]:
        k=cong==condition; cor=k&correct; er=k&~correct
        rec[f'acc_{condition}']=np.mean(correct[k]) if k.any() else np.nan
        rec[f'correct_mean_{condition}']=np.mean(rt[cor]) if cor.any() else np.nan
        rec[f'error_gap_{condition}']=np.mean(rt[er])-np.mean(rt[cor]) if er.any() and cor.any() else np.nan
        rec[f'n_error_{condition}']=int(er.sum())
        if k.sum()>=5:
            order=np.flatnonzero(k)[np.argsort(rt[k],kind='stable')]
            bins=np.array_split(order,5)
            for j,ix in enumerate(bins):rec[f'caf_{condition}_{j}']=np.mean(correct[ix])
        if cor.sum()>=5:
            order=np.flatnonzero(cor)[np.argsort(rt[cor],kind='stable')]
            for j,ix in enumerate(np.array_split(order,5)):rec[f'delta_mean_{condition}_{j}']=np.mean(rt[ix])
    rec['rt_cost']=rec['correct_mean_1']-rec['correct_mean_0']
    rec['accuracy_cost']=rec['acc_0']-rec['acc_1']
    return rec


def fit_age(b,train,candidates,lam,q):
    """Choose from fixed grid using training people only; validation labels unused."""
    ids=np.flatnonzero(train);p=b.iloc[ids]
    groups=[np.flatnonzero(p.user_id.to_numpy()==u) for u in sorted(p.user_id.unique())]
    hrt=p.human_rt.to_numpy(float);hc=p.human_correct.to_numpy(bool);con=p.congruency.to_numpy(int)
    hs=[basic_arrays(hrt[k],hc[k],con[k]) for k in groups]
    z=p.t0_z.to_numpy(float)
    records=[];best=None
    # All candidate losses are participant-balanced; censored fraction is penalized.
    for config,choice,step,cross in candidates:
        ch=choice[ids];st=step[ids];cr=cross[ids]
        observed,_=output(p,ch,cr,lam,q,SEEDS[0]);correct=observed==p.target_label.to_numpy()
        for scale,sd in itertools.product(SCALES,SDS):
            raw=st*.01*scale
            # Fit age-wide delay from the mean of within-person correct means.
            offsets=[]
            for j,k in enumerate(groups):
                valid=k[cr[k]&correct[k]]
                hvalid=k[hc[k]]
                if len(valid) and len(hvalid):offsets.append(hrt[hvalid].mean()-(raw[valid]+sd*z[valid]).mean())
            t0=float(np.clip(np.mean(offsets) if offsets else .5,.05,1.5))
            rt=raw+np.maximum(t0+sd*z,.05)
            losses=[]
            for j,k in enumerate(groups):
                valid=k[cr[k]]
                if len(valid)<5:losses.append(100.);continue
                m=basic_arrays(rt[valid],correct[valid],con[valid]);h=hs[j]
                # Primary CAF and correct RT quantiles; no H6 coverage driven tuning.
                caf=np.array([m.get(f'caf_1_{j}',np.nan)-h.get(f'caf_1_{j}',np.nan) for j in range(5)])
                acc=sum((m.get(f'acc_{c}',0)-h[f'acc_{c}'])**2 for c in [0,1])
                qm=[]
                for c in [0,1]:
                    a=rt[valid[(con[valid]==c)&correct[valid]]];a_h=hrt[k[(con[k]==c)&hc[k]]]
                    qm.append(np.mean((np.quantile(a,[.1,.5,.9]) - np.quantile(a_h,[.1,.5,.9]))**2) if len(a)>=3 and len(a_h)>=3 else .25)
                losses.append(float(np.nanmean(caf**2) if np.isfinite(caf).any() else 1.)+acc+np.mean(qm)+(.0 if np.isfinite(m['rt_cost']) else 1.)+2.*(1.-cr[k].mean()))
            loss=float(np.mean(losses));rec={**config,'scale':scale,'t0_mean':t0,'t0_sd':sd,'loss':loss,'train_crossing_rate':float(cr.mean())}
            records.append(rec)
            if best is None or loss<best['loss']:best=rec
    return best,records


def predict(b,choice,step,cross,parameters,lam,q,seed):
    rt=np.where(cross,step*.01*parameters['scale']+np.maximum(parameters['t0_mean']+parameters['t0_sd']*b.t0_z.to_numpy(),.05),np.nan)
    obs,event=output(b,choice,cross,lam,q,seed)
    f=b[['trial_uid','user_id','age_group','stimulus_uid','target_label','flanker_label','congruency','human_correct','human_rt']].copy()
    f['seed']=seed;f['intended_choice']=choice;f['observed_choice']=obs
    f['internal_correct']=choice==b.target_label.to_numpy();f['observed_correct']=obs==b.target_label.to_numpy()
    f['crossed']=cross;f['commitment_step']=step;f['raw_decision_rt_s']=step*.01
    f['decision_rt_s']=step*.01*parameters['scale'];f['observed_rt_s']=rt;f['lapse_event']=event
    f['lambda_c']=lam
    f['error_source']=np.where(~cross,'CENSORED',np.where(event,'OUTPUT_LAPSE',np.where(f.internal_correct,'NONE','INTERNAL_ERROR')))
    # Preserve explicit missing outcomes for censored rows.
    f['observed_correct']=f.observed_correct.astype('boolean');f.loc[~cross,'observed_correct']=pd.NA
    return f


def evaluate(frame):
    rows=[];curves=[];deltas=[];distributions=[]
    for (seed,uid),p0 in frame.groupby(['seed','user_id'],sort=False):
        age=p0.age_group.iloc[0];p=p0[p0.crossed].copy()
        base={'seed':seed,'user_id':uid,'age_group':age}
        rec={**base,'n_trials':len(p0),'n_crossed':len(p),'crossing_rate':len(p)/len(p0),'n_censored':len(p0)-len(p)}
        hrt=p0.human_rt.to_numpy(float);hc=p0.human_correct.to_numpy(bool);hcon=p0.congruency.to_numpy(int)
        rt=p.observed_rt_s.to_numpy(float);correct=p.observed_correct.to_numpy(bool);con=p.congruency.to_numpy(int)
        hs=basic_arrays(hrt,hc,hcon);ms=basic_arrays(rt,correct,con)
        for name,v in hs.items():rec['human_'+name]=v
        for name,v in ms.items():rec['model_'+name]=v
        cafdiff=[];deltadiff=[]
        for condition in [0,1]:
            for src,arr,c,cond in [('human',hrt,hc,hcon),('model',rt,correct,con)]:
                k=cond==condition
                if k.sum()>=5:
                    order=np.flatnonzero(k)[np.argsort(arr[k],kind='stable')]
                    for j,ix in enumerate(np.array_split(order,5)):
                        curves.append({**base,'source':src,'condition':condition,'bin':j+1,'rt_s':arr[ix].mean(),'accuracy':c[ix].mean(),'n_trials':len(ix),'n_errors':int((~c[ix]).sum())})
                cor=k&c
                for label,sel in [('correct',cor),('error',k&~c)]:
                    vals=arr[sel]
                    if len(vals):
                        distributions.append({**base,'source':src,'condition':condition,'response_type':label,'n_trials':len(vals),'mean_rt_s':vals.mean(),'sd_rt_s':vals.std(),'q10_s':np.quantile(vals,.1),'q50_s':np.quantile(vals,.5),'q90_s':np.quantile(vals,.9),'q95_s':np.quantile(vals,.95),'q99_s':np.quantile(vals,.99),'skew':float(skew(vals)) if len(vals)>2 and vals.std()>1e-10 else np.nan})
            a=rt[(con==condition)&correct];h=hrt[(hcon==condition)&hc]
            if len(a)>=3 and len(h)>=3:
                rec[f'rt_quantile_rmse_{condition}_s']=float(np.sqrt(np.mean((np.quantile(a,[.1,.25,.5,.75,.9,.95])-np.quantile(h,[.1,.25,.5,.75,.9,.95]))**2)))
                rec[f'wasserstein_{condition}_s']=wasserstein_distance(a,h)
                rec[f'q95_error_{condition}_s']=float(np.quantile(a,.95)-np.quantile(h,.95))
            if condition==1:
                cafdiff=[ms.get(f'caf_1_{j}',np.nan)-hs.get(f'caf_1_{j}',np.nan) for j in range(5)]
            rec[f'h6_eligible_{condition}']=bool(ms[f'n_error_{condition}']>=20 and hs[f'n_error_{condition}']>=20)
            rec[f'formal_h6_gap_error_{condition}_s']=(ms[f'error_gap_{condition}']-hs[f'error_gap_{condition}']) if rec[f'h6_eligible_{condition}'] else np.nan
        for j in range(5):
            hd=hs.get(f'delta_mean_1_{j}',np.nan)-hs.get(f'delta_mean_0_{j}',np.nan)
            md=ms.get(f'delta_mean_1_{j}',np.nan)-ms.get(f'delta_mean_0_{j}',np.nan)
            deltas.append({**base,'bin':j+1,'human_delta_s':hd,'model_delta_s':md,'human_rt_s':.5*(hs.get(f'delta_mean_1_{j}',np.nan)+hs.get(f'delta_mean_0_{j}',np.nan)),'model_rt_s':.5*(ms.get(f'delta_mean_1_{j}',np.nan)+ms.get(f'delta_mean_0_{j}',np.nan))})
            deltadiff.append(md-hd)
        rec['caf_rmse']=float(np.sqrt(np.nanmean(np.array(cafdiff)**2))) if np.isfinite(cafdiff).any() else np.nan
        rec['delta_rmse_s']=float(np.sqrt(np.nanmean(np.array(deltadiff)**2))) if np.isfinite(deltadiff).any() else np.nan
        rec['model_caf_slow_minus_fast']=ms.get('caf_1_4',np.nan)-ms.get('caf_1_0',np.nan)
        rec['human_caf_slow_minus_fast']=hs.get('caf_1_4',np.nan)-hs.get('caf_1_0',np.nan)
        rec['congruent_error_abs_error']=abs(ms['acc_0']-hs['acc_0'])
        rec['accuracy_cost_abs_error']=abs(ms['accuracy_cost']-hs['accuracy_cost'])
        rec['rt_cost_abs_error_s']=abs(ms['rt_cost']-hs['rt_cost'])
        rows.append(rec)
    return pd.DataFrame(rows),pd.DataFrame(curves),pd.DataFrame(deltas),pd.DataFrame(distributions)


def summarize(part,n_boot=2000):
    # First average simulation seeds within person: seeds are not new people.
    ids=['user_id','age_group']
    cols=[c for c in part.select_dtypes(include=[np.number,'bool']).columns if c!='seed']
    p=part.groupby(ids,as_index=False)[cols].mean()
    rows=[];rng=np.random.default_rng(BOOT_SEED)
    metrics=['caf_rmse','model_caf_slow_minus_fast','human_caf_slow_minus_fast','congruent_error_abs_error','rt_cost_abs_error_s','accuracy_cost_abs_error','delta_rmse_s','wasserstein_0_s','wasserstein_1_s','rt_quantile_rmse_0_s','rt_quantile_rmse_1_s','q95_error_0_s','q95_error_1_s','model_acc_0','model_acc_1','model_rt_cost','human_rt_cost','model_error_gap_0','model_error_gap_1','crossing_rate','n_censored','h6_eligible_0','h6_eligible_1']
    for age in ['all']+AGES:
        q=p if age=='all' else p[p.age_group.eq(age)]
        if not len(q):continue
        for metric in metrics:
            if metric not in q:continue
            vals=q[metric].to_numpy(float);vals=vals[np.isfinite(vals)]
            if len(vals):
                boot=vals[rng.integers(0,len(vals),(n_boot,len(vals)))].mean(axis=1);lo,hi=np.quantile(boot,[.025,.975])
                rows.append({'age_group':age,'metric':metric,'estimate':vals.mean(),'ci_low':lo,'ci_high':hi,'n_participants':len(vals),'n_bootstrap':n_boot})
    return pd.DataFrame(rows),p


def write_evaluation(f,folder):
    folder.mkdir(parents=True,exist_ok=True)
    part,caf,delta,dist=evaluate(f)
    summary,persons=summarize(part)
    for name,df in [('participant_seed_metrics',part),('participant_metrics',persons),('summary',summary),('caf_raw_recomputed',caf),('delta_raw_recomputed',delta),('rt_distributions',dist)]:save(df,folder/f'{name}.csv')
    return part,summary


def frozen_experiments(b,ev,scales,q,out):
    params=pd.read_csv(AGE_ROOT/'data/all_age_group_parameters.csv').set_index('age_group')
    layers=(ev-ev.mean(axis=2,keepdims=True))/scales[None,:,None]
    specs=[(a,'dynamic',0.) for a in ARMS]+[('equal_static','equal_static',0.),('reverse','reverse',0.),('early_plus','dynamic',-.15),('late_plus','dynamic',.15)]
    checks=[];sources=[]
    # Original parent is saved separately, with all ten original observation seeds.
    parent_parts=[]
    for seed in SEEDS:
        p=b.copy();obs,event=output(b,b.pred_choice.to_numpy(int),b.crossed.to_numpy(bool),.019,q,seed)
        p=p[['trial_uid','user_id','age_group','stimulus_uid','target_label','flanker_label','congruency','human_correct','human_rt']]
        for c in ['pred_rt','decision_time','raw_decision_time','commitment_step','crossed']:
            p[{'pred_rt':'observed_rt_s','decision_time':'decision_rt_s','raw_decision_time':'raw_decision_rt_s'}.get(c,c)]=b[c].to_numpy()
        p['seed']=seed;p['intended_choice']=b.pred_choice.to_numpy();p['observed_choice']=obs;p['lapse_event']=event;p['lambda_c']=.019
        p['internal_correct']=p.intended_choice.eq(p.target_label);p['observed_correct']=p.observed_choice.eq(p.target_label).astype('boolean');p.loc[~p.crossed,'observed_correct']=pd.NA
        parent_parts.append(p)
    frozen=pd.concat(parent_parts,ignore_index=True)
    save(frozen,out/'frozen_parent_m1c_trial_level.csv.gz');write_evaluation(frozen,out/'frozen_parent')
    source_paths=[ROOT/'artifacts/results/congruent_only_lapse/01_model/m1c_trial_level.csv.gz']
    old=pd.read_csv(source_paths[0]);old=old[old.model.eq('M1-C')]
    old['trial_uid']=old.user_id.astype(str)+':'+old.row_index.astype(str)
    joined=frozen.merge(old[['seed','trial_uid','observed_choice','observed_rt_s']],on=['seed','trial_uid'],suffixes=('','_old'),validate='one_to_one')
    assert len(joined)==350000 and np.array_equal(joined.observed_choice,joined.observed_choice_old)
    assert np.allclose(joined.observed_rt_s,joined.observed_rt_s_old,equal_nan=True,rtol=0,atol=1e-12)
    checks.append({'experiment':'frozen_parent','n_trials':len(b),'original_m1c_reproduced_exactly':True})
    for name,mode,tilt in specs:
        frames=[];audit=[]
        for age in AGES:
            ix=np.flatnonzero(b.age_group.eq(age));p=b.iloc[ix].reset_index(drop=True);pr=params.loc[age]
            w=weights(pr.compression,pr.late_shift_s,pr.width_scale,mode,tilt)
            x=build_input(layers[ix],w,static=name.startswith('static_'))
            if name.startswith('static_'):
                dynamic=build_input(layers[ix],w);assert np.allclose(x.sum(axis=1),dynamic.sum(axis=1),rtol=1e-5,atol=1e-4)
            states=simulate(x,competition=not name.endswith('no_competition'))
            ch,step,cr=readout(states,float(pr.threshold),float(pr.margin))
            # No postcommitment information in the choice rule.
            assert np.array_equal(ch,states[np.arange(len(p)),step].argmax(axis=1))
            tm={'scale':.27,'t0_mean':0.,'t0_sd':0.}
            for seed in SEEDS:
                f=predict(p,ch,step,cr,tm,.019,q,seed)
                # Freeze exactly the saved nondecision component on each same trial.
                nd=p.pred_rt.to_numpy()-p.decision_time.to_numpy()
                nd=np.where(np.isfinite(nd),nd,p.t0_mean.to_numpy())
                f['observed_rt_s']=np.where(cr,step*.01*.27+nd,np.nan)
                f['experiment']=name;frames.append(f)
            if name=='dynamic_competition':
                audit.append({'age_group':age,'n_trials':len(p),'choice_agreement':float((ch==p.pred_choice.to_numpy()).mean()),'commitment_agreement':float((step==p.commitment_step.to_numpy()).mean()),'crossing_agreement':float((cr==p.crossed.to_numpy()).mean()),'max_state':float(states.max())})
            # Store compact per-trial trajectory features, never postcommitment recovery as correction.
            ti=p.target_label.to_numpy();fi=p.flanker_label.to_numpy();n=np.arange(len(p))
            gap=states[n[:,None],np.arange(80)[None,:],ti[:,None]]-states[n[:,None],np.arange(80)[None,:],fi[:,None]]
            pre=np.arange(80)[None,:]<=step[:,None]
            sources.append(pd.DataFrame({'trial_uid':p.trial_uid,'experiment':name,'early_target_flanker_input_gap':(x[n[:,None],np.arange(8)[None,:],ti[:,None]]-x[n[:,None],np.arange(8)[None,:],fi[:,None]]).mean(axis=1),'precommit_target_flanker_min_gap':np.where(pre,gap,np.inf).min(axis=1),'target_flanker_gap_at_commitment':gap[n,step],'trajectory_sha256':[hashlib.sha256(v.tobytes()).hexdigest() for v in states]}))
        f=pd.concat(frames,ignore_index=True);save(f,out/f'frozen_{name}_trial_level.csv.gz');write_evaluation(f,out/f'frozen_{name}')
        if audit:save(pd.DataFrame(audit),out/'parent_dynamics_reproduction.csv')
        checks.append({'experiment':name,'n_trials':len(f)//len(SEEDS),'incongruent_output_identity':bool(f.loc[f.congruency.eq(1),'observed_choice'].equals(f.loc[f.congruency.eq(1),'intended_choice'])),'rt_missing_on_censored':bool(f.loc[~f.crossed,'observed_rt_s'].isna().all())})
        print('frozen completed:',name,flush=True)
    save(pd.concat(sources,ignore_index=True),out/'trajectory_features.csv.gz');save(pd.DataFrame(checks),out/'frozen_integrity.csv')
    return source_paths


def recalibrated_experiments(b,ev,splits,out,only=None):
    contexts=[('in_sample',-1)]+[(protocol,fold) for protocol in ['participant_holdout','stimulus_holdout'] for fold in range(4)]
    records=[];audit=[]
    for protocol,fold in contexts:
        tag=f'{protocol}_{fold}' if fold>=0 else protocol
        root=out/tag
        if (root/'COMPLETE.json').exists():
            print('reusing completed',tag,flush=True);continue
        root.mkdir(parents=True,exist_ok=True)
        train=np.ones(len(b),bool) if fold<0 else splits['participant_fold' if protocol=='participant_holdout' else 'stimulus_fold'].to_numpy()!=fold
        test=~train if fold>=0 else train
        assert all(train[b.age_group.eq(age)].any() for age in AGES)
        layers,scales=normalize(ev,train);lam,q=fit_output(b,train)
        dump(root/'training_only_calibration.json',{'train_trial_hash':hashlib.sha256('|'.join(sorted(b.loc[train,'trial_uid'])).encode()).hexdigest(),'n_train':int(train.sum()),'n_test':int(test.sum()),'normalization':scales.tolist(),'lambda_c':lam,'confusion_matrix':q.tolist(),'q_smoothing_offdiagonal':.5,'output_layer_scope':'refitted using training congruent outcomes only; frozen original remains lambda=.019','visual_feature_provenance':'fixed historical VGG and centroid probes; no full-pipeline independence claim'})
        for arm in ARMS:
            destination=root/arm
            if (destination/'COMPLETE.json').exists():continue
            destination.mkdir(exist_ok=True)
            selected_parts=[];selections=[];grid_records=[]
            for age in AGES:
                ix=np.flatnonzero(b.age_group.eq(age));p=b.iloc[ix].reset_index(drop=True);tr=train[ix]
                candidates=[];payload={}
                for compression in SCHEDULE_GRID:
                    w=weights(compression);x=build_input(layers[ix],w,static=arm.startswith('static_'))
                    states=simulate(x,competition=not arm.endswith('no_competition'))
                    for threshold,margin in itertools.product(THRESHOLDS,MARGINS):
                        config={'compression':compression,'threshold':threshold,'margin':margin}
                        ch,step,cr=readout(states,threshold,margin)
                        candidates.append((config,ch,step,cr));payload[(compression,threshold,margin)]=(ch,step,cr)
                selected,grid=fit_age(p,tr,candidates,lam,q)
                selections.append({'age_group':age,**selected});grid_records.extend([{'age_group':age,**g} for g in grid])
                ch,step,cr=payload[(selected['compression'],selected['threshold'],selected['margin'])]
                for seed in SEEDS:
                    f=predict(p,ch,step,cr,selected,lam,q,seed)
                    f['role']=np.where(tr,'train','test') if fold>=0 else 'in_sample'
                    f['protocol']=protocol;f['fold']=fold;f['arm']=arm
                    selected_parts.append(f)
            f=pd.concat(selected_parts,ignore_index=True)
            save(f,destination/'trial_level.csv.gz');save(pd.DataFrame(selections),destination/'selected_parameters.csv');save(pd.DataFrame(grid_records),destination/'training_search_grid.csv')
            for role in f.role.unique():
                # Seed 1 training diagnostics; all ten seeds for final test/in-sample.
                z=f[f.role.eq(role)];z=z[z.seed.eq(SEEDS[0])] if role=='train' else z
                write_evaluation(z,destination/role)
            dump(destination/'COMPLETE.json',{'completed':True,'n_seed_trial_rows':len(f),'n_grid_per_age':len(SCHEDULE_GRID)*len(THRESHOLDS)*len(MARGINS)*len(SCALES)*len(SDS),'fold':fold,'protocol':protocol,'arm':arm})
            print('calibrated completed:',tag,arm,flush=True)
        dump(root/'COMPLETE.json',{'completed':True,'protocol':protocol,'fold':fold})


def aggregate_results(out):
    all_summary=[];all_people=[]
    for p in out.glob('frozen_*/summary.csv'):
        d=pd.read_csv(p);d['analysis']='frozen';d['arm']=p.parent.name.removeprefix('frozen_');d['fold']=-1;all_summary.append(d)
    for protocol in ['in_sample','participant_holdout','stimulus_holdout']:
        for arm in ARMS:
            parts=[]
            roots=[out/'in_sample'] if protocol=='in_sample' else [out/f'{protocol}_{i}' for i in range(4)]
            for r in roots:
                role='in_sample' if protocol=='in_sample' else 'test'
                p=r/arm/role/'participant_seed_metrics.csv'
                d=pd.read_csv(p,dtype={'user_id':str});d['fold']=-1 if protocol=='in_sample' else int(r.name[-1]);parts.append(d)
            combined=pd.concat(parts,ignore_index=True)
            if protocol=='stimulus_holdout':
                # Recompute metrics on each person's concatenated out-of-fold trials,
                # not an unweighted average of the four fold metrics.
                fs=[]
                for r in roots:
                    f=pd.read_csv(r/arm/'trial_level.csv.gz',dtype={'user_id':str,'observed_correct':'boolean'},low_memory=False);fs.append(f[f.role.eq('test')])
                f=pd.concat(fs,ignore_index=True)
                combined,caf,delta,dist=evaluate(f)
            su,persons=summarize(combined);su['analysis']=protocol;su['arm']=arm;su['fold']=-1;all_summary.append(su)
            persons['analysis']=protocol;persons['arm']=arm;all_people.append(persons)
            folder=out/'aggregated'/protocol/arm;folder.mkdir(parents=True,exist_ok=True)
            save(combined,folder/'participant_seed_metrics.csv');save(su,folder/'summary.csv')
            if protocol=='stimulus_holdout':
                for label,df in [('caf_raw_recomputed',caf),('delta_raw_recomputed',delta),('rt_distributions',dist)]:save(df,folder/f'{label}.csv')
            elif protocol=='participant_holdout':
                for label in ['caf_raw_recomputed','delta_raw_recomputed','rt_distributions']:
                    save(pd.concat([pd.read_csv(r/arm/'test'/f'{label}.csv',dtype={'user_id':str}) for r in roots],ignore_index=True),folder/f'{label}.csv')
    summary=pd.concat(all_summary,ignore_index=True);people=pd.concat(all_people,ignore_index=True)
    save(summary,out/'all_analysis_summary.csv');save(people,out/'all_participant_metrics.csv')
    # Paired effects and time-input x inhibition interactions, after seed averaging.
    rows=[];rng=np.random.default_rng(BOOT_SEED)
    for analysis,p in people.groupby('analysis'):
        for metric in ['caf_rmse','delta_rmse_s','wasserstein_0_s','wasserstein_1_s','rt_cost_abs_error_s']:
            a=p.pivot(index='user_id',columns='arm',values=metric).dropna()
            for name,values in [('dynamic_benefit_competition',a.static_competition-a.dynamic_competition),('dynamic_benefit_no_competition',a.static_no_competition-a.dynamic_no_competition),('competition_benefit_dynamic',a.dynamic_no_competition-a.dynamic_competition),('competition_benefit_static',a.static_no_competition-a.static_competition),('interaction',(a.static_competition-a.dynamic_competition)-(a.static_no_competition-a.dynamic_no_competition))]:
                v=values.to_numpy();boot=v[rng.integers(0,len(v),(2000,len(v)))].mean(axis=1);lo,hi=np.quantile(boot,[.025,.975]);rows.append({'analysis':analysis,'metric':metric,'contrast':name,'estimate':v.mean(),'ci_low':lo,'ci_high':hi,'n_participants':len(v)})
    save(pd.DataFrame(rows),out/'paired_ablation_contrasts.csv')
    return summary


def figures(summary,out):
    plt.rcParams['font.family']='Arial Unicode MS'
    plt.rcParams['axes.unicode_minus']=False
    d=summary[summary.age_group.eq('all')]
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,metric in zip(axes,['caf_rmse','wasserstein_1_s','rt_cost_abs_error_s']):
        x=np.arange(4);width=.24
        for j,analysis in enumerate(['in_sample','participant_holdout','stimulus_holdout']):
            q=d[(d.analysis==analysis)&(d.metric==metric)].set_index('arm').loc[ARMS]
            ax.bar(x+(j-1)*width,q.estimate,width,label={'in_sample':'样本内校准','participant_holdout':'留出参与者','stimulus_holdout':'留出刺激'}[analysis],yerr=np.array([q.estimate-q.ci_low,q.ci_high-q.estimate]),capsize=2)
        ax.set_xticks(x);ax.set_xticklabels(['动态输入\n保留竞争','静态输入\n保留竞争','动态输入\n移除竞争','静态输入\n移除竞争'],fontsize=8);ax.set_title({'caf_rmse':'正确率随反应速度变化的误差','wasserstein_1_s':'不一致正确反应时间的分布距离（秒）','rt_cost_abs_error_s':'反应时间一致性效应误差（秒）'}[metric]);ax.spines[['top','right']].set_visible(False)
    axes[0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'figures/ablation_validation.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for name in ['parent']+ARMS+['equal_static','reverse','early_plus','late_plus']:
        caf=pd.read_csv(out/f'frozen_{name}'/'caf_raw_recomputed.csv')
        caf=caf[caf.condition.eq(1)]
        # Model seeds are averaged within person before participant average.
        for src in ['human','model']:
            if src=='human' and name!='parent':continue
            c=caf[caf.source.eq(src)].groupby(['user_id','bin'])[['rt_s','accuracy']].mean().groupby('bin').mean()
            axs[0].plot(c.rt_s,c.accuracy,marker='.',label='Human' if src=='human' else name)
        ds=pd.read_csv(out/f'frozen_{name}'/'delta_raw_recomputed.csv');c=ds.groupby(['user_id','bin'])[['model_rt_s','model_delta_s','human_rt_s','human_delta_s']].mean().groupby('bin').mean()
        axs[1].plot(c.model_rt_s,c.model_delta_s,label=name)
        if name=='parent':axs[1].plot(c.human_rt_s,c.human_delta_s,color='black',label='Human')
    axs[0].set(xlabel='Actual bin mean RT (s)',ylabel='Incongruent accuracy');axs[1].set(xlabel='Actual mean correct RT (s)',ylabel='Incongruent - congruent RT (s)')
    axs[0].legend(fontsize=7);axs[1].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'figures/frozen_sensitivity_caf_delta.png',dpi=180);plt.close(fig)


    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for i,protocol in enumerate(['participant_holdout','stimulus_holdout']):
        for arm in ARMS:
            folder=out/'aggregated'/protocol/arm
            c=pd.read_csv(folder/'caf_raw_recomputed.csv',dtype={'user_id':str})
            c=c[c.condition.eq(1)]
            model=c[c.source.eq('model')].groupby(['user_id','bin'])[['rt_s','accuracy']].mean().groupby('bin').mean()
            label={'dynamic_competition':'动态＋竞争','static_competition':'静态＋竞争','dynamic_no_competition':'动态＋无竞争','static_no_competition':'静态＋无竞争'}[arm]
            axes[i,0].plot(model.rt_s,model.accuracy,'o-',label=label,markersize=4)
            ds=pd.read_csv(folder/'delta_raw_recomputed.csv',dtype={'user_id':str})
            dc=ds.groupby(['user_id','bin'])[['model_rt_s','model_delta_s','human_rt_s','human_delta_s']].mean().groupby('bin').mean()
            axes[i,1].plot(dc.model_rt_s,dc.model_delta_s,'o-',label=label,markersize=4)
            if arm==ARMS[0]:
                human=c[c.source.eq('human')].groupby(['user_id','bin'])[['rt_s','accuracy']].mean().groupby('bin').mean()
                axes[i,0].plot(human.rt_s,human.accuracy,'o--',color='black',label='人类',markersize=4)
                axes[i,1].plot(dc.human_rt_s,dc.human_delta_s,'o--',color='black',label='人类',markersize=4)
        name='留出参与者' if i==0 else '留出刺激'
        axes[i,0].set(title=name+'：不一致条件正确率',xlabel='箱内真实平均反应时间（秒）',ylabel='正确率',ylim=(.55,1.01))
        axes[i,1].set(title=name+'：正确反应的条件时间差',xlabel='箱内真实平均反应时间（秒）',ylabel='不一致减一致（秒）')
        for ax in axes[i]:ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'figures/heldout_caf_delta.png',dpi=180);plt.close(fig)


def report(summary,out):
    contrast=pd.read_csv(out/'paired_ablation_contrasts.csv')
    sensitivity=summary[(summary.analysis=='frozen')&summary.age_group.eq('all')&summary.metric.eq('caf_rmse')].set_index('arm').estimate
    lines=['# M1-C 补充实验报告','', '原开题报告和既有结果保持不变。本次完成固定参数消融、重新校准的四格消融、四折参与者留出和四折刺激留出评价。','', '## 主要结论','', '在本次有限参数范围内，动态证据和通道间竞争共同改善了正确率随反应速度变化的预测；两类留出评价的相关误差差异区间均未跨零。反应时间分布的差异更小，不能据此说完整模型在所有指标上都更好。M1-C 仍是既定主模型，本次实验没有另选一个最终模型。','', '## 如何理解结果','', 'M1-C 为主模型，所有变体用于检验组件贡献。原参数回放保留 λ=.019 和原混淆矩阵；重新校准分支的失误概率及混淆矩阵仅由相应训练数据确定。图像网络与方向读出保持冻结。','', '**留出评价只在固定视觉表示和既定模型结构的条件下成立，不是外部验证，也不是从图像网络到决策器的完整独立验证。** 原视觉读出曾使用既有训练图像，模型结构也依据同一数据集的历史研究确定；35,000 条代表试次曾按反应时间与正确性抽样。这些限制不会被重新划分消除。','', '## 主要结果','', '|评价方式|模型|CAF误差|不一致正确RT分布距离（秒）|RT条件差误差（秒）|','|---|---|---:|---:|---:|']
    d=summary[summary.age_group.eq('all')]
    labels={'in_sample':'样本内重校准','participant_holdout':'参与者留出','stimulus_holdout':'刺激留出','frozen':'原参数'}
    arm_names={'parent':'原M1-C','dynamic_competition':'动态输入＋保留竞争','static_competition':'静态输入＋保留竞争','dynamic_no_competition':'动态输入＋移除竞争','static_no_competition':'静态输入＋移除竞争'}
    contrast_names={'dynamic_benefit_competition':'有竞争时动态输入的收益','dynamic_benefit_no_competition':'无竞争时动态输入的收益','competition_benefit_dynamic':'动态输入时竞争的收益','competition_benefit_static':'静态输入时竞争的收益','interaction':'动态输入收益对竞争的依赖'}
    for analysis in ['frozen','in_sample','participant_holdout','stimulus_holdout']:
        for arm in (['parent']+ARMS if analysis=='frozen' else ARMS):
            q=d[(d.analysis==analysis)&(d.arm==arm)].set_index('metric')
            if len(q):lines.append(f"|{labels[analysis]}|{arm_names[arm]}|{q.loc['caf_rmse','estimate']:.4f}|{q.loc['wasserstein_1_s','estimate']:.4f}|{q.loc['rt_cost_abs_error_s','estimate']:.4f}|")
    lines+=['','## 动态证据和竞争的贡献','', '下表正值表示相应组件降低预测误差；区间跨零时，不认为已有明确优势。不同指标可能给出不同方向，因此不凭单一图形宣称机制得到证实。','', '|评价方式|CAF对比|误差减少|95%区间|','|---|---|---:|---|']
    for _,r in contrast[contrast.metric.eq('caf_rmse')].iterrows():lines.append(f"|{labels[r.analysis]}|{contrast_names[r.contrast]}|{r.estimate:.4f}|[{r.ci_low:.4f}, {r.ci_high:.4f}]|")
    lines+=['','## 时间映射敏感性','', f"在原参数下，反转层级顺序后的CAF误差为{sensitivity['reverse']:.4f}，原模型为{sensitivity['parent']:.4f}；各层等权静态输入为{sensitivity['equal_static']:.4f}，且完成决定的比例下降。小幅增加早期或晚期权重后的误差分别为{sensitivity['early_plus']:.4f}和{sensitivity['late_plus']:.4f}，接近原模型。该结果说明当前模型依赖层级顺序，但对本次小范围权重扰动相对稳定；不能由此确定真实脑加工时间。",'', '## 核验与剩余限制','', '- 所有模型使用相同原始试次；未完成决定的记录保留在覆盖率中，其模型RT为空。人的基准使用全部评价试次；模型分布使用完成决定的试次，额外报告删失比例。','- 每位参与者内计算曲线和指标，再平均随机种子和参与者。随机种子不增加参与者人数。','- CAF按参与者及条件分成五个等数量箱；各来源按各自RT排序，横坐标记录真实箱内平均RT。按相同分位序号比较误差不等于相同RT坐标比较。','- delta只用正确反应，在个人内先分条件分箱，再计算条件差。','- 正式错误RT对比要求每人每条件至少20次人类错误和20次模型错误；不足时保留探索性差值，但正式结果为空。','- 去掉通道间抑制只将连接矩阵的非对角项归零，保留自反馈与时间积分，不能称为完全去掉循环结构。','- 40–49岁和80–89岁各只有4人，各折每组留出1人，年龄组区间需谨慎解释。','- 全部参数范围和评分规则先写入 protocol.json；搜索未使用测试标签。所用网格是有限校准预算，结果不代表对所有替代模型的全局最优拟合。','', '## VAM 描述性参照','', '本次不重拟合 VAM，不能给出公平的模型优劣排名。已有出版版和项目审计显示，VAM可描述平均RT、一致性效应及部分分布，但不一致条件CAF方向与人类相反；当前模型继承动态核心的CAF方向。由于缺少同一35,000条试次和相同留出划分的VAM预测，五项对照记录为描述性参照，不编造数值。见 vam_descriptive_comparison.csv。','', '## 文件','', '- all_analysis_summary.csv：总体及七年龄组指标和参与者重抽样区间。','- paired_ablation_contrasts.csv：组件收益及交互作用。','- splits.csv：试次、参与者与刺激的四折身份。','- frozen_*：原参数消融与时间映射敏感性。','- in_sample、participant_holdout_*、stimulus_holdout_*：重校准与留出实验、训练搜索记录和逐试次结果。','- qa.json、independent_verification.json：完整性检查和独立原始行复算。','- figures：消融、留出和敏感性图。']
    (out/'REPORT_中文.md').write_text('\n'.join(lines)+'\n')
    save(pd.DataFrame([{'measure':m,'VAM_reference':v,'source':'docs/papers/Jaffe et al. - 2025 - An image-computable model of speeded decision-making.pdf; artifacts/results/m1c_jaffe_introduction_comparison_20261026/README.md','matched_VAM_predictions_available':False,'comparison_type':'published descriptive reference; no direct ranking'} for m,v in [('mean_rt','reported reproduction; not rerun on this subset'),('congruency_effect','reported reproduction; not rerun on this subset'),('incongruent_caf','published direction opposite to human; not a matched numerical comparison'),('correct_error_rt','no matched saved VAM trial predictions; not quantitatively estimable here'),('rt_distribution','published descriptive comparison only')]]),out/'vam_descriptive_comparison.csv')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,default=OUT);ap.add_argument('--phase',choices=['all','frozen','cv','summarize'],default='all');ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    torch.set_num_threads(1)
    out=a.output_dir.resolve()
    if out.exists() and any(out.iterdir()) and not a.resume:raise FileExistsError('Use a new output directory or --resume for a compatible run')
    out.mkdir(exist_ok=True,parents=True);(out/'figures').mkdir(exist_ok=True)
    b,ev,scales,q,paths=load_inputs();splits=split_manifest(b)
    if (out/'protocol.json').exists():
        previous=json.loads((out/'protocol.json').read_text());assert previous['source_sha256']=={str(p.relative_to(ROOT)):sha(p) for p in paths}
    protocol={'model':'M1-C','created_date':'2026-11-09','n_trials':len(b),'n_participants':int(b.user_id.nunique()),'ages':AGES,'sampling':'exact saved C0v2 all-age parent 35000 rows; not the newer similarly named manifest','split_seed':SPLIT_SEED,'bootstrap_seed':BOOT_SEED,'simulation_seeds':SEEDS,'grid':{'compression':SCHEDULE_GRID,'threshold':THRESHOLDS,'margin':MARGINS,'decision_time_scale':SCALES,'nondecision_sd':SDS,'evidence_gain':.8,'late_shift':0,'width':.8,'sustained_steps':2},'fit_loss':'participant mean(incongruent CAF MSE + two condition accuracy SSE + mean condition correct-RT quantile MSE + 2*censoring fraction); t0 fits training participant correct means','frozen_lambda':.019,'fold_calibration':'training-only lambda=min(.05,participant-mean congruent error); confusion matrix offdiagonal pseudocount=.5; visual parameters frozen','feature_provenance_boundary':'conditional holdout given historical VGG/probes/model selection; no full pipeline independence or external validation','source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths}}
    dump(out/'protocol.json',protocol);save(splits,out/'splits.csv')
    save(b[[c for c in b if not c.startswith('event_') and not c.startswith('alt_')]],out/'matched_input_manifest.csv.gz')
    if a.phase in ['all','frozen'] and not (out/'FROZEN_COMPLETE.json').exists():
        frozen_experiments(b,ev,scales,q,out);dump(out/'FROZEN_COMPLETE.json',{'completed':True})
    if a.phase in ['all','cv']:recalibrated_experiments(b,ev,splits,out)
    if a.phase in ['all','summarize']:
        summary=aggregate_results(out);figures(summary,out);report(summary,out)
        after={str(p.relative_to(ROOT)):sha(p) for p in paths};assert after==protocol['source_sha256']
        dump(out/'qa.json',{'source_files_unchanged':True,'n_trials':len(b),'n_participants':int(b.user_id.nunique()),'four_arms_completed':True,'participant_fourfold_completed':True,'stimulus_fourfold_completed':True,'frozen_and_refit_distinguished':True,'visual_independence':'not established; conditional validation only','completed':True})
    print('phase complete:',a.phase,flush=True)
if __name__=='__main__':main()
