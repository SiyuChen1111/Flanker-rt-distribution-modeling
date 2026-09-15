#!/usr/bin/env python3
"""Held-out age-group validation of the frozen LVA1 factor-3 schedule."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import skew
from run_late_visual_acceleration import accelerated_schedule,OUT,ROOT
from run_candidate_SD1_persistent_target_recovery import readout
from analyze_layerwise_evidence_ww import make_ww
from run_natural_layer_to_time_var_ww_diagnostic import build_mu_schedule
from run_representative_extreme_age_subset_fitting import load_trial_cache

HOLDOUT=ROOT/'artifacts/results/candidate_LVA1_all_age_holdout_20260910'
PARAMS=ROOT/'artifacts/results/all_age_groups_20260806/results/all_age_group_parameters.csv'
CACHE_ROOT=ROOT/'artifacts/results/all_age_groups_20260806/evidence_cache'
AGES=['30-39','40-49','50-59','60-69']

def score(frame):
    rt=frame.pred_rt[frame.crossed].to_numpy();human=frame.true_rt[frame.crossed].to_numpy()
    q=np.quantile(rt,np.linspace(.1,.9,9));h=np.quantile(human,np.linspace(.1,.9,9))
    inc=frame.congruency.eq(1);correct=frame.model_correct & frame.crossed
    return dict(n=len(frame),rt_quantile_rmse=float(np.sqrt(np.mean((q-h)**2))),
      I_error=float((inc&~correct).mean()),C_error=float(((~inc)&~correct).mean()),
      I_error_rt_gap=float(frame.loc[inc&~correct,'pred_rt'].mean()-frame.loc[inc&correct,'pred_rt'].mean()),
      human_I_error_rt_gap=float(frame.loc[inc&~frame.human_correct,'true_rt'].mean()-frame.loc[inc&frame.human_correct,'true_rt'].mean()),
      rt_skew=float(skew(rt)),no_commit=float((~frame.crossed).mean()))

def main():
    out=HOLDOUT;out.mkdir(exist_ok=True)
    protocol={'candidate':'LVA1','factor':3.,'ages':AGES,'heldout_definition':'30-69 age groups, full 5000-trial frozen evidence caches; none used for factor selection',
      'parameters':'all_age_model_update_20260807 frozen parameters; no refit', 'selection_frozen':True,'no_posthoc_tuning':True}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    params=pd.read_csv(PARAMS).set_index('age_group');rows=[]
    for age in AGES:
      z=np.load(CACHE_ROOT/age/'full_age_group_layerwise_evidence.npz',allow_pickle=True)
      ev={k:z[f'evidence_{k}'].astype(np.float32) for k in ['conv3','conv4','conv5','pooled','final']}
      # Existing cache has layer scores; reconstruct the canonical schedule exactly.
      p=params.loc[age];cfg={'evidence_gain':.8,'schedule':{'compression':float(p.compression),'late_shift_seconds':float(p.late_shift_s),'width_scale':float(p.width_scale)},'threshold':float(p.threshold),'sustained_k':int(p.sustained_k),'margin':float(p.margin),'min_decision_time_seconds':0.}
      layers={k:(x-x.mean(1,keepdims=True)) for k,x in ev.items()}
      schedule=accelerated_schedule(cfg,1,22).to_numpy(np.float32)
      accelerated=accelerated_schedule(cfg,3,22).to_numpy(np.float32)
      base=build_mu_schedule(layers,pd.DataFrame(schedule,columns=list(layers)),cfg['evidence_gain']).numpy();lva=build_mu_schedule(layers,pd.DataFrame(accelerated,columns=list(layers)),cfg['evidence_gain']).numpy()
      # Per-age t0 follows the frozen updated all-age diagnostic table.
      rng=np.random.default_rng(20260530+AGES.index(age));t0=np.maximum(float(p.t0_mean)+float(p.t0_sd)*rng.standard_normal(len(z['true_rt'])),.05)
      base_frame=pd.DataFrame(dict(analysis_group=age,row_index=z['row_indices'],user_id=z['user_id'].astype(str),target_label=z['target_labels'],flanker_label=z['flanker_labels'],response_label=z['response_labels'],human_correct=z['human_correct'],true_rt=z['true_rt'],congruency=z['congruency']))
      for label,mu in [('C0v2',base),('LVA1_factor3',lva)]:
        ww=make_ww(80,10,cfg['threshold'],0.,'cpu');torch.manual_seed(20260530);_,st,_=ww.inference(torch.as_tensor(mu));st=st.detach().numpy();f=readout(base_frame,st,cfg);f['pred_rt']=np.where(f.crossed,f.decision_time+t0,np.nan);f['model_correct']=f.model_correct&f.crossed;f['profile']=label;f['age_group']=age;f.to_csv(out/f'{age}_{label}.csv.gz',index=False);m=score(f);rows.append(dict(age_group=age,profile=label,**m))
      print(age,flush=True)
    table=pd.DataFrame(rows);table.to_csv(out/'holdout_summary.csv',index=False)
    wide=table.pivot(index='age_group',columns='profile');changes=[]
    for age in AGES:
      c=table[(table.age_group==age)&(table.profile=='C0v2')].iloc[0];l=table[(table.age_group==age)&(table.profile=='LVA1_factor3')].iloc[0]
      changes.append(dict(age_group=age,rt_rmse_change=l.rt_quantile_rmse-c.rt_quantile_rmse,rt_rmse_improvement_fraction=1-l.rt_quantile_rmse/c.rt_quantile_rmse,I_error_change=l.I_error-c.I_error,C_error_change=l.C_error-c.C_error,H6_abs_error_change=abs(l.I_error_rt_gap-l.human_I_error_rt_gap)-abs(c.I_error_rt_gap-c.human_I_error_rt_gap),no_commit_change=l.no_commit-c.no_commit))
    ch=pd.DataFrame(changes);ch.to_csv(out/'holdout_changes.csv',index=False)
    status=dict(n_age_groups=len(AGES),n_trials=20000,mean_rt_rmse_improvement_fraction=float(ch.rt_rmse_improvement_fraction.mean()),median_rt_rmse_improvement_fraction=float(ch.rt_rmse_improvement_fraction.median()),
      age_groups_with_RT_improvement=int((ch.rt_rmse_improvement_fraction>0).sum()),accuracy_guard=bool((ch.I_error_change.abs()<.01).all() and (ch.C_error_change.abs()<.01).all()),
      heldout_validation_pass=bool((ch.rt_rmse_improvement_fraction>0).sum()>=3 and (ch.I_error_change.abs()<.01).all() and (ch.C_error_change.abs()<.01).all()),promotion_to_canonical=False)
    (out/'validation_status.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status),flush=True)

if __name__=='__main__':main()
