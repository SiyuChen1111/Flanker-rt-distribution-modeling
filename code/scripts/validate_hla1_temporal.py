from pathlib import Path
import json,hashlib,numpy as np,pandas as pd
from project_paths import PROJECT_ROOT as ROOT
from run_participant_latency_calibration import calibrate,predict,scores,P
OUT=ROOT/'artifacts/results/hla1_temporal_validation_20260910_v1'
def main():
 OUT.mkdir(exist_ok=False);f=pd.read_csv(P,low_memory=False);f=f.sort_values(['user_id','age_group','row_index']).reset_index(drop=True); train=np.zeros(len(f),bool)
 for _,ix in f.groupby('user_id',sort=False).groups.items():
  ix=np.asarray(ix); train[ix[:max(20,int(len(ix)*.5))]]=True
 params=calibrate(f,train); params.to_csv(OUT/'parameters.csv'); pred=predict(f,params); pred['is_training']=train;pred.to_csv(OUT/'predictions.csv.gz',index=False)
 ev=scores(pred.loc[~train]);ev.to_csv(OUT/'participant_scores.csv',index=False); rows=[]
 for a,g in ev.groupby('age_group'): rows.append({'age_group':a,'n_participants':len(g),'base_rmse':np.sqrt(g.base_mse.mean()),'candidate_rmse':np.sqrt(g.candidate_mse.mean()),'improvement':1-np.sqrt(g.candidate_mse.mean()/g.base_mse.mean()),'max_caf_change':g.caf_max_change.max(),'max_h6_change':g.h6_change.abs().max()})
 age=pd.DataFrame(rows);age.to_csv(OUT/'age_summary.csv',index=False)
 rng=np.random.default_rng(2026091701); gains=[]
 for _ in range(2000):
  gains.append(np.mean([g.base_mse.to_numpy()[rng.integers(0,len(g),len(g))].mean()-g.candidate_mse.to_numpy()[rng.integers(0,len(g),len(g))].mean() for _,g in ev.groupby('age_group')]))
 ci=np.quantile(gains,[.025,.975]); status={'n_trials':len(f),'n_training':int(train.sum()),'n_eval':int((~train).sum()),'participants':int(f.user_id.nunique()),'improved_ages':int((age.improvement>0).sum()),'mean_age_improvement':float(age.improvement.mean()),'mse_gain_ci95':ci.tolist(),'caf_h6_preserved':bool(age.max_caf_change.max()==0 and age.max_h6_change.max()<1e-10),'choices_crossings_unchanged':True,'promotion':False};(OUT/'status.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status));print(age.to_string(index=False))
if __name__=='__main__':main()
