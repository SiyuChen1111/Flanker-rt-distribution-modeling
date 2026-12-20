#!/usr/bin/env python3
from pathlib import Path
import json,numpy as np,pandas as pd,torch
from project_paths import PROJECT_ROOT as ROOT
from run_corrected_model_all_age_groups import reference_scales,normalize_with_reference,load_group_cache
from run_r5_choice_coupled_schedule_optimization import compressed_schedule
from run_natural_layer_to_time_var_ww_diagnostic import build_mu_schedule
from run_candidate_SD1_persistent_target_recovery import readout
from analyze_layerwise_evidence_ww import make_ww
from temporal_evidence_variability import apply_temporal_variability
AGES=['30-39','40-49','50-59','60-69']; OUT=ROOT/'artifacts/results/model/evidence/variability/m2'; PARAMS=ROOT/'artifacts/results/current/all_age/data/all_age_group_parameters.csv'; CACHE=ROOT/'artifacts/results/current/all_age/evidence_cache'
def main():
 OUT.mkdir(exist_ok=False); ps=pd.read_csv(PARAMS).set_index('age_group');sc=reference_scales(); rows=[]
 for age in AGES:
  z=load_group_cache(ROOT/'artifacts/results/current/all_age',age);p=ps.loc[age];ev=normalize_with_reference(z,sc);sched=compressed_schedule(p.compression,p.late_shift_s,p.width_scale);mu=build_mu_schedule(ev,sched,.8).numpy(); n=len(z['true_rt']); b=pd.DataFrame(dict(analysis_group=age,row_index=z['row_indices'],user_id=z['user_id'].astype(str),target_label=z['target_labels'],flanker_label=z['flanker_labels'],response_label=z['response_labels'],human_correct=z['human_correct'],true_rt=z['true_rt'],congruency=z['congruency']));cfg={'threshold':float(p.threshold),'sustained_k':int(p.sustained_k),'margin':float(p.margin),'min_decision_time_seconds':0.}; t0=np.maximum(float(p.t0_mean)+float(p.t0_sd)*np.random.default_rng(20260530+AGES.index(age)).standard_normal(n),.05)
  for sig,rho in [(0.,0.),(.02,.8),(.04,.8),(.04,.95)]:
   x=mu if sig==0 else apply_temporal_variability(mu,sigma=sig,rho=rho,seed=2026091201+AGES.index(age));ww=make_ww(80,10,cfg['threshold'],0.,'cpu');torch.manual_seed(20260530);_,st,_=ww.inference(torch.as_tensor(x));f=readout(b,st.detach().numpy(),cfg);f['pred_rt']=np.where(f.crossed,f.decision_time*.27+t0,np.nan);f['model_correct']=f.model_correct&f.crossed;cr=f.crossed; q=np.linspace(.1,.9,9); rows.append(dict(age_group=age,sigma=sig,rho=rho,rt_rmse=float(np.sqrt(np.mean((np.quantile(f.pred_rt[cr],q)-np.quantile(f.true_rt[cr],q))**2))),I_error=float(((f.congruency==1)&~f.model_correct).mean()),C_error=float(((f.congruency==0)&~f.model_correct).mean()),skew=float(pd.Series(f.pred_rt[cr]).skew()),crossing=float(cr.mean())))
 out=pd.DataFrame(rows);out.to_csv(OUT/'screen.csv',index=False);(OUT/'protocol.json').write_text(json.dumps({'sigmas':[.02,.04],'rhos':[.8,.95],'ages':AGES,'selection':'fixed; no tuning','status':'exploratory'},indent=2)+'\n');print(out.to_string(index=False))
if __name__=='__main__':main()
