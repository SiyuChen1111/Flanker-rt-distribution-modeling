from pathlib import Path
import json,numpy as np,pandas as pd
from project_paths import PROJECT_ROOT as ROOT
P=ROOT/'artifacts/results/c0v2_causal_commitment_baseline_20260813_v2/c0v2_all_age_trial_level_predictions.csv';OUT=ROOT/'artifacts/results/candidate_M3_all_age_validation_20260910';AGES=['20-29','30-39','40-49','50-59','60-69','70-79','80-89']
def main():
 OUT.mkdir(exist_ok=False); f=pd.read_csv(P,low_memory=False); rows=[]
 for age in AGES:
  x=f[f.age_group.eq(age)].copy(); rng=np.random.default_rng(2026091301+AGES.index(age)); sd=float(x.t0_sd.iloc[0]); mean=float(x.t0_mean.iloc[0]); tau=sd/np.sqrt(2);t0=mean-tau+rng.normal(0,sd/np.sqrt(2),len(x))+rng.exponential(tau,len(x));t0=np.maximum(t0,.05);x['m3']=np.where(x.crossed,x.decision_time+t0,np.nan);q=np.linspace(.1,.9,9)
  for prof,col in [('C0v2','pred_rt'),('M3','m3')]:
   y=x[x.crossed]; inc=y.congruency.eq(1); corr=y.model_correct; err=~corr; rows.append(dict(age_group=age,profile=prof,n=len(y),rt_rmse=float(np.sqrt(np.mean((np.quantile(y[col],q)-np.quantile(y.human_rt,q))**2))),skew=float(pd.Series(y[col]).skew()),I_error=float((inc&err).mean()),C_error=float(((~inc)&err).mean()),I_fastest_accuracy=float(y.loc[inc].sort_values(col).iloc[:max(1,len(y.loc[inc])//5)].model_correct.mean()),I_correct_error_gap=float(y.loc[inc&err,col].mean()-y.loc[inc&corr,col].mean()) if (inc&err).any() else np.nan))
 out=pd.DataFrame(rows);out.to_csv(OUT/'summary.csv',index=False);changes=[]
 for age in AGES:
  b=out[(out.age_group==age)&(out.profile=='C0v2')].iloc[0];m=out[(out.age_group==age)&(out.profile=='M3')].iloc[0];changes.append(dict(age_group=age,rt_improvement=1-m.rt_rmse/b.rt_rmse,skew_change=m['skew']-b['skew'],I_error_change=m.I_error-b.I_error,C_error_change=m.C_error-b.C_error,fastest_accuracy_change=m.I_fastest_accuracy-b.I_fastest_accuracy))
 ch=pd.DataFrame(changes);ch.to_csv(OUT/'changes.csv',index=False);status={'ages':len(AGES),'trials':len(f),'rt_improvement_mean':float(ch.rt_improvement.mean()),'rt_improved_ages':int((ch.rt_improvement>0).sum()),'accuracy_guard':bool((ch.I_error_change.abs()<.01).all() and (ch.C_error_change.abs()<.01).all()),'caf_proxy_guard':bool((ch.fastest_accuracy_change.abs()<.05).all()),'promotion':False};(OUT/'status.json').write_text(json.dumps(status,indent=2)+'\n');print(status);print(ch.to_string(index=False))
if __name__=='__main__':main()
