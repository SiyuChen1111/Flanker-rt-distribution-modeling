from pathlib import Path
import sys,numpy as np,pandas as pd,torch
sys.path.insert(0,'code/scripts')
from run_candidate_SD1_persistence import make_pilot,boundaries
from run_candidate_SD1_persistent_target_recovery import simulate
from run_r5_choice_coupled_schedule_optimization import compressed_schedule
from run_natural_layer_to_time_var_ww_diagnostic import build_mu_schedule
from run_corrected_model_all_age_groups import reference_scales,normalize_with_reference,load_group_cache
from project_paths import PROJECT_ROOT as ROOT
# use exact chronological pilot, cached per-age evidence, and saved canonical parameters
out=ROOT/'artifacts/results/serial/archive/probes/directional_visual';out.mkdir(exist_ok=True)
# reuse pilot maker only to obtain exact prepared inputs; it writes identity files
subset,prepared,base=make_pilot(out)
params=pd.read_csv(ROOT/'artifacts/results/current/all_age/data/all_age_group_parameters.csv').set_index('age_group');scales=reference_scales(); rows=[]
for age,p in prepared.items():
 b=p['baseline']; x=p['item']['input'].copy(); n=len(b); target=b.target_label.to_numpy(int)
 # trial-level direction trace, reset at true sequence boundaries
 reset=boundaries(subset[b.diagnostic_order.isin(b.diagnostic_order)].iloc[p['indexes']]) if False else np.ones(n,bool)
 reset[1:]=(b.user_id.to_numpy()[1:]!=b.user_id.to_numpy()[:-1]).astype(bool)
 prev=np.roll(target,1);prev[0]=target[0]
 for strength in [0.002,0.005,0.01]:
  for decay in [0.5,0.8]:
   mu=x.copy();
   for i in range(n):
    if i==0 or reset[i]: continue
    # persistent priming toward prior target; common-mode removed
    delta=np.zeros(4,np.float32);delta[prev[i]]=strength*(decay if i>0 else 0)
    delta-=delta.mean();mu[i]+=delta[None,:]
   f,_=simulate(p['item'],mu);f['pred_rt']=np.where(f.crossed,f.decision_time*.27+b.fixed_nondecision_component,np.nan);f['model_correct']=f.model_correct&f.crossed
   inc=f.congruency.to_numpy(int)==1; cr=f.crossed.to_numpy(bool); human=subset.loc[subset.diagnostic_order.isin(b.diagnostic_order),'rt_s'].to_numpy(float); rt=f.pred_rt.to_numpy(float);q=np.linspace(.1,.9,9)
   rows.append(dict(age_group=age,strength=strength,decay=decay,rt_rmse=float(np.sqrt(np.mean((np.quantile(rt[cr],q)-np.quantile(human[cr],q))**2))),I_error=float((inc&~f.model_correct).mean()),C_error=float(((~inc)&~f.model_correct).mean()),choices_changed=int((f.pred_choice!=b.pred_choice).sum())))
pd.DataFrame(rows).to_csv(out/'screen.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
