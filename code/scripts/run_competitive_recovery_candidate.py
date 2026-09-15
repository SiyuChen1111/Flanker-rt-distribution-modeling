#!/usr/bin/env python3
"""Predeclared CR1 competitive target recovery diagnostic on the frozen C0v2 core."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from run_c0v2_temporal_perturbation_sensitivity import prepare_inputs, load_manifest
from run_candidate_SD1_persistent_target_recovery import simulate
from competitive_recovery_ww import mixed_evidence

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/results/candidate_CR1_competitive_recovery_20260910'
STRENGTH=.08; RHO=.75; BAD=.5; SEED=2026091001; ONSETS={'young_20_29':14,'older_80_89':22}; RAMP=5

def main():
    if OUT.exists(): raise FileExistsError(f'refusing overwrite: {OUT}')
    OUT.mkdir(parents=True)
    (OUT/'protocol.json').write_text(json.dumps({'strength':STRENGTH,'rho':RHO,'bad_probability':BAD,'seed':SEED,'onsets':ONSETS,'ramp':RAMP,'selection':'predeclared; no human outcomes used'},indent=2)+'\n')
    torch.set_num_threads(1); inputs=prepare_inputs(load_manifest()); rows=[]
    for age,item in inputs.items():
        base,mu=item['base'],item['input']; n=len(base); target=base.target_label.to_numpy(int); flank=base.flanker_label.to_numpy(int)
        reset=np.zeros(n,bool); reset[0]=True
        baseline,_=simulate(item,mu)
        effective,state=mixed_evidence(mu,target,flank,reset,rho=RHO,bad_probability=BAD,seed=SEED+sum(map(ord,age)),strength=STRENGTH,onset=ONSETS[age],ramp=RAMP)
        cand,_=simulate(item,effective)
        inc=base.congruency.to_numpy(int)==1; crossed=base.baseline_crossed.to_numpy(bool)
        for label,frame in [('baseline',baseline),('CR1',cand)]:
            ok=frame.model_correct.to_numpy(bool)&frame.crossed.to_numpy(bool)
            rt=frame.pred_rt.to_numpy(float)
            rows.append({'analysis_group':age,'condition':label,'accuracy':float(ok[frame.crossed.to_numpy(bool)].mean()),'rt_s':float(np.nanmean(rt)),'I_error_rate':float(((frame.crossed.to_numpy(bool)&~ok)&inc).sum()/inc.sum()),'no_commitment_rate':float((~frame.crossed.to_numpy(bool)).mean()),'state_bad_rate':float(state.mean()) if label=='CR1' else 0.0})
        assert np.array_equal(base.baseline_choice.to_numpy(int), simulate(item,mu)[0].pred_choice.to_numpy(int))
    out=pd.DataFrame(rows); out.to_csv(OUT/'summary.csv',index=False)
    pivot=out.pivot(index='analysis_group',columns='condition'); delta=[]
    for age in inputs:
        b=out[(out.analysis_group==age)&(out.condition=='baseline')].iloc[0]; c=out[(out.analysis_group==age)&(out.condition=='CR1')].iloc[0]
        delta.append({'analysis_group':age,'delta_accuracy':c.accuracy-b.accuracy,'delta_rt_s':c.rt_s-b.rt_s,'delta_I_error_rate':c.I_error_rate-b.I_error_rate,'delta_no_commitment_rate':c.no_commitment_rate-b.no_commitment_rate})
    pd.DataFrame(delta).to_csv(OUT/'delta.csv',index=False)
    (OUT/'status.json').write_text(json.dumps({'status':'exploratory_complete','heldout_validation_required':True},indent=2)+'\n')
    print(out.to_string(index=False)); print(pd.DataFrame(delta).to_string(index=False))
if __name__=='__main__': main()
