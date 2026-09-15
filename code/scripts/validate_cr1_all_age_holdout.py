from pathlib import Path
import json,numpy as np,pandas as pd,torch
from run_late_visual_acceleration import ROOT
from run_r5_choice_coupled_schedule_optimization import compressed_schedule
from run_corrected_model_all_age_groups import reference_scales, normalize_with_reference
from run_candidate_SD1_persistent_target_recovery import readout
from competitive_recovery_ww import mixed_evidence
from analyze_layerwise_evidence_ww import make_ww
from run_natural_layer_to_time_var_ww_diagnostic import build_mu_schedule
AGES=['30-39','40-49','50-59','60-69']; CACHE=ROOT/'artifacts/results/all_age_groups_20260806/evidence_cache'; PARAMS=ROOT/'artifacts/results/all_age_groups_20260806/results/all_age_group_parameters.csv'; OUT=ROOT/'artifacts/results/candidate_CR1_all_age_holdout_20260910'
def main():
 OUT.mkdir(exist_ok=False); pms=pd.read_csv(PARAMS).set_index('age_group'); rows=[]
 for age in AGES:
  z=np.load(CACHE/age/'full_age_group_layerwise_evidence.npz',allow_pickle=True); raw={k: z['evidence_'+k] for k in ['conv3','conv4','conv5','pooled','final']}; ev=normalize_with_reference({**{('evidence_'+k):raw[k] for k in raw}, **{k:z[k] for k in ['target_labels','flanker_labels']}}, reference_scales()); p=pms.loc[age]; cfg={'evidence_gain':.8,'schedule':{'compression':float(p.compression),'late_shift_seconds':float(p.late_shift_s),'width_scale':float(p.width_scale)},'threshold':float(p.threshold),'sustained_k':int(p.sustained_k),'margin':float(p.margin),'min_decision_time_seconds':0.}; sched=compressed_schedule(cfg['schedule']['compression'],cfg['schedule']['late_shift_seconds'],cfg['schedule']['width_scale']); mu=build_mu_schedule(ev,sched,cfg['evidence_gain']).numpy(); n=len(z['true_rt']); b=pd.DataFrame(dict(analysis_group=age,row_index=z['row_indices'],user_id=z['user_id'].astype(str),target_label=z['target_labels'],flanker_label=z['flanker_labels'],response_label=z['response_labels'],human_correct=z['human_correct'],true_rt=z['true_rt'],congruency=z['congruency'])); target=b.target_label.to_numpy(int); flank=b.flanker_label.to_numpy(int); reset=np.zeros(n,bool);reset[0]=1; eff,_=mixed_evidence(mu,target,flank,reset,rho=.75,bad_probability=.5,seed=2026091001+sum(map(ord,age)),strength=.08,onset=22,ramp=5); t0=np.maximum(float(p.t0_mean)+float(p.t0_sd)*np.random.default_rng(20260530+AGES.index(age)).standard_normal(n),.05)
  for label,x in [('C0v2',mu),('CR1',eff)]:
   ww=make_ww(80,10,cfg['threshold'],0.,'cpu');torch.manual_seed(20260530);_,st,_=ww.inference(torch.as_tensor(x)); f=readout(b,st.detach().numpy(),cfg);f['pred_rt']=np.where(f.crossed,f.decision_time*.27+t0,np.nan);f['model_correct']=f.model_correct&f.crossed; inc=f.congruency==1; rows.append({'age_group':age,'profile':label,'rt_rmse':float(np.sqrt(np.mean((np.quantile(f.pred_rt[f.crossed],np.linspace(.1,.9,9))-np.quantile(f.true_rt[f.crossed],np.linspace(.1,.9,9)))**2))),'I_error':float((inc&~f.model_correct).mean()),'C_error':float(((~inc)&~f.model_correct).mean())})
 out=pd.DataFrame(rows);out.to_csv(OUT/'summary.csv',index=False);d=[]
 for a in AGES:
  b=out[(out.age_group==a)&(out.profile=='C0v2')].iloc[0];c=out[(out.age_group==a)&(out.profile=='CR1')].iloc[0];d.append({'age_group':a,'improvement':1-c.rt_rmse/b.rt_rmse,'I_error_change':c.I_error-b.I_error,'C_error_change':c.C_error-b.C_error})
 ch=pd.DataFrame(d);ch.to_csv(OUT/'changes.csv',index=False); status={'mean_improvement':float(ch.improvement.mean()),'ages_improved':int((ch.improvement>0).sum()),'heldout_pass':bool((ch.improvement>0).sum()>=3 and (ch.I_error_change.abs()<.01).all() and (ch.C_error_change.abs()<.01).all()),'promotion':False};(OUT/'status.json').write_text(json.dumps(status,indent=2)+'\n');print(status)
if __name__=='__main__':main()
