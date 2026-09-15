from pathlib import Path
import json,numpy as np,pandas as pd
from project_paths import PROJECT_ROOT as ROOT
from nondecision_tail import sample_delay
P=ROOT/'artifacts/results/c0v2_causal_commitment_baseline_20260813_v2/c0v2_all_age_trial_level_predictions.csv';OUT=ROOT/'artifacts/results/candidate_M3b_participant_validation_20260910';AGES=['20-29','30-39','40-49','50-59','60-69','70-79','80-89']
def score(x,col):
 rows=[]
 for uid,g in x.groupby('user_id'):
  vals=[]
  for con in [0,1]:
   z=g[(g.congruency==con)&g.crossed];
   if len(z)<10:continue
   q=np.linspace(.1,.9,9);vals.append(np.mean((np.quantile(z[col],q)-np.quantile(z.human_rt,q))**2))
  if vals:rows.append(np.mean(vals))
 return np.sqrt(np.mean(rows))
def main():
 OUT.mkdir(exist_ok=False);f=pd.read_csv(P,low_memory=False); rows=[]
 for seed in range(2026091501,2026091506):
  for ai,a in enumerate(AGES):
   x=f[f.age_group==a].copy();d,_=sample_delay(len(x),float(x.t0_mean.iloc[0]),float(x.t0_sd.iloc[0]),.5,seed+ai);x['m3b']=np.where(x.crossed,x.decision_time+d,np.nan);b=score(x,'pred_rt');m=score(x,'m3b');inc=x[(x.congruency==1)&x.crossed];k=max(1,len(inc)//5);fa=inc.sort_values('pred_rt').iloc[:k].model_correct.mean();fm=inc.sort_values('m3b').iloc[:k].model_correct.mean();rows.append(dict(seed=seed,age_group=a,base_rmse=b,m3b_rmse=m,improvement=1-m/b,fastest_accuracy_change=fm-fa,skew_base=x[x.crossed].pred_rt.skew(),skew_m3b=x[x.crossed].m3b.skew(),I_error_change=0.,C_error_change=0.))
 out=pd.DataFrame(rows);out.to_csv(OUT/'participant_summary.csv',index=False);status={'seeds':5,'ages':7,'cells':len(out),'all_cells_rt_improved':bool((out.improvement>0).all()),'mean_improvement':float(out.improvement.mean()),'fastest_accuracy_guard':bool((out.fastest_accuracy_change.abs()<.05).all()),'promotion':False};(OUT/'status.json').write_text(json.dumps(status,indent=2)+'\n');print(status);print(out.groupby('age_group').improvement.mean())
if __name__=='__main__':main()
