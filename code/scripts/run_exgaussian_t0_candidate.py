#!/usr/bin/env python3
from pathlib import Path
import json,numpy as np,pandas as pd
from project_paths import PROJECT_ROOT as ROOT
SAVED=ROOT/'artifacts/results/c0v2_causal_commitment_baseline_20260813_v2/c0v2_all_age_trial_level_predictions.csv';OUT=ROOT/'artifacts/results/candidate_M3_exgaussian_nondecision_20260910';AGES=['30-39','40-49','50-59','60-69']
def main():
 OUT.mkdir(exist_ok=False);f=pd.read_csv(SAVED,low_memory=False); rows=[]
 for age in AGES:
  x=f[f.age_group.eq(age)].copy();rng=np.random.default_rng(2026091301+AGES.index(age));sd=float(x.t0_sd.iloc[0]);mean=float(x.t0_mean.iloc[0]);tau=sd/np.sqrt(2);normal_sd=sd/np.sqrt(2);t0=mean-tau+rng.normal(0,normal_sd,len(x))+rng.exponential(tau,len(x));t0=np.maximum(t0,.05);x['pred_rt_m3']=np.where(x.crossed,x.decision_time+t0,np.nan);q=np.linspace(.1,.9,9);rows.append({'age_group':age,'profile':'C0v2','rmse':float(np.sqrt(np.mean((np.quantile(x.pred_rt,q)-np.quantile(x.human_rt,q))**2))),'skew':float(pd.Series(x.pred_rt).skew())});rows.append({'age_group':age,'profile':'M3_exgaussian','rmse':float(np.sqrt(np.mean((np.quantile(x.pred_rt_m3,q)-np.quantile(x.human_rt,q))**2))),'skew':float(pd.Series(x.pred_rt_m3).skew())})
 out=pd.DataFrame(rows);out.to_csv(OUT/'screen.csv',index=False);(OUT/'protocol.json').write_text(json.dumps({'candidate':'M3','tau_rule':'t0_sd/sqrt(2)','normal_sd_rule':'t0_sd/sqrt(2)','mean_preserved':True,'seed_base':2026091301,'ages':AGES,'status':'exploratory'},indent=2)+'\n');print(out.to_string(index=False))
if __name__=='__main__':main()
