#!/usr/bin/env python3
"""Predeclared exploratory age-adaptive late visual timing factors on held-out ages."""
import json
from pathlib import Path
import numpy as np,pandas as pd,torch
from run_late_visual_acceleration import ROOT,accelerated_schedule
from validate_lva1_all_age_holdout import AGES,CACHE_ROOT,PARAMS,score
from run_natural_layer_to_time_var_ww_diagnostic import build_mu_schedule
from run_candidate_SD1_persistent_target_recovery import readout
from analyze_layerwise_evidence_ww import make_ww

OUT=ROOT/'artifacts/results/model/evidence/lva/runs/age_adaptive'
FACTORS={'30-39':1.5,'40-49':1.25,'50-59':1.0,'60-69':.75}
OUT.mkdir(parents=True,exist_ok=True)

def main():
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'protocol.json').write_text(json.dumps({'candidate':'LVA2','factors':FACTORS,'data':'held-out age caches 30-69','selection':'fixed age-adaptive factors before computation; no refit'},indent=2))
params=pd.read_csv(PARAMS).set_index('age_group');rows=[]
for age in AGES:
 z=np.load(CACHE_ROOT/age/'full_age_group_layerwise_evidence.npz',allow_pickle=True);ev={k:z[f'evidence_{k}'].astype(np.float32) for k in ['conv3','conv4','conv5','pooled','final']};p=params.loc[age];cfg={'evidence_gain':.8,'schedule':{'compression':float(p.compression),'late_shift_seconds':float(p.late_shift_s),'width_scale':float(p.width_scale)},'threshold':float(p.threshold),'sustained_k':int(p.sustained_k),'margin':float(p.margin),'min_decision_time_seconds':0.};layers={k:x-x.mean(1,keepdims=True) for k,x in ev.items()};rng=np.random.default_rng(20260530+AGES.index(age));t0=np.maximum(float(p.t0_mean)+float(p.t0_sd)*rng.standard_normal(len(z['true_rt'])),.05);base=pd.DataFrame(dict(analysis_group=age,row_index=z['row_indices'],user_id=z['user_id'].astype(str),target_label=z['target_labels'],flanker_label=z['flanker_labels'],response_label=z['response_labels'],human_correct=z['human_correct'],true_rt=z['true_rt'],congruency=z['congruency']))
 for label,factor in [('C0v2',1.),('LVA2',FACTORS[age])]:
  sched=accelerated_schedule(cfg,factor,22).to_numpy(np.float32);mu=build_mu_schedule(layers,pd.DataFrame(sched,columns=list(layers)),.8).numpy();ww=make_ww(80,10,cfg['threshold'],0.,'cpu');torch.manual_seed(20260530);_,st,_=ww.inference(torch.as_tensor(mu));f=readout(base,st.detach().numpy(),cfg);f['pred_rt']=np.where(f.crossed,f.decision_time+t0,np.nan);f['model_correct']=f.model_correct&f.crossed;f['profile']=label;f.to_csv(OUT/f'{age}_{label}.csv.gz',index=False);rows.append(dict(age_group=age,profile=label,**score(f)))
table=pd.DataFrame(rows);table.to_csv(OUT/'summary.csv',index=False);ch=[]
for age in AGES:
 a=table[(table.age_group==age)&(table.profile=='C0v2')].iloc[0];b=table[(table.age_group==age)&(table.profile=='LVA2')].iloc[0];ch.append(dict(age_group=age,rt_rmse_improvement_fraction=1-b.rt_quantile_rmse/a.rt_quantile_rmse,I_error_change=b.I_error-a.I_error,C_error_change=b.C_error-a.C_error))
pd.DataFrame(ch).to_csv(OUT/'changes.csv',index=False);status={'mean_RT_improvement':float(pd.DataFrame(ch).rt_rmse_improvement_fraction.mean()),'age_groups_improved':int((pd.DataFrame(ch).rt_rmse_improvement_fraction>0).sum()),'accuracy_guard':bool((pd.DataFrame(ch).I_error_change.abs()<.01).all() and (pd.DataFrame(ch).C_error_change.abs()<.01).all()),'heldout_pass':bool((pd.DataFrame(ch).rt_rmse_improvement_fraction>0).sum()>=3)};(OUT/'status.json').write_text(json.dumps(status,indent=2));print(status)
if __name__=='__main__':main()
