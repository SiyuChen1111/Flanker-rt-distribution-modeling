#!/usr/bin/env python3
"""LVA1: accelerate late layer availability while retaining the exact early prefix."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from prepare_spatial_attention_experiment import ROOT,dump,sha
from run_c0v2_temporal_perturbation_sensitivity import load_manifest,prepare_inputs
from run_candidate_SD1_persistent_target_recovery import simulate,dynamics,caf_table
from run_representative_extreme_age_subset_fitting import load_trial_cache
from run_natural_layer_to_time_var_ww_diagnostic import normalize_layers,raw_layer_arrays,build_mu_schedule
from run_r5_choice_coupled_schedule_optimization import compressed_schedule

OUT=ROOT/'artifacts/results/candidate_LVA1_late_visual_acceleration_20260910'
CORE=ROOT/'artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000'
FACTORS=[1.,1.5,2.,3.]
ONSETS={'young_20_29':14,'older_80_89':22}


def accelerated_schedule(cfg,factor,onset):
    p=cfg['schedule'];baseline=compressed_schedule(p['compression'],p['late_shift_seconds'],p['width_scale'])
    if factor==1:return baseline
    time=np.arange(80,dtype=np.float32)*np.float32(.01)
    warped=np.minimum(time,np.float32(onset*.01))+np.maximum(time-np.float32(onset*.01),0)*np.float32(factor)
    warped=np.minimum(warped,np.float32(.79))
    centers=np.array([.1,.3,.5,.7,.9],np.float32)*np.float32(.8)*np.float32(p['compression'])
    centers[3:]+=np.float32(p['late_shift_seconds']);centers=np.clip(centers,.01,.79)
    sigma=max(.12*.8*p['width_scale'],.01)
    weights=np.exp(-.5*((warped[:,None]-centers[None,:])/sigma)**2)
    weights/=np.maximum(weights.sum(1,keepdims=True),1e-12)
    weights[:onset+1]=baseline.to_numpy()[:onset+1]
    return pd.DataFrame(weights,columns=baseline.columns)


def metrics(f):
    qrows=[];crows=[];h6=[]
    for (age,uid),p in f.groupby(['analysis_group','user_id']):
        for c in [0,1]:
            cell=p[p.congruency.eq(c)];mc=cell[cell.crossed];human=cell.true_rt.to_numpy()
            if len(mc)>=10 and len(human)>=10:
                for q,m,h in zip([.1,.3,.5,.7,.9],np.quantile(mc.pred_rt,[.1,.3,.5,.7,.9]),np.quantile(human,[.1,.3,.5,.7,.9])):
                    qrows.append(dict(age=age,user_id=uid,condition=c,quantile=q,model=m,human=h,squared_error=(m-h)**2))
            crows.append(dict(age=age,user_id=uid,condition=c,model_error=1-mc.model_correct.mean(),human_error=1-cell.human_correct.mean()))
        inc=p[p.congruency.eq(1)];hm=inc.human_correct;mm=inc.model_correct & inc.crossed
        if (inc.crossed & ~inc.model_correct).sum()>=2 and (~hm).sum()>=2:
            m=inc.loc[inc.crossed & ~inc.model_correct,'pred_rt'].mean()-inc.loc[mm,'pred_rt'].mean()
            h=inc.loc[~hm,'true_rt'].mean()-inc.loc[hm,'true_rt'].mean()
            h6.append(abs(m-h))
    q=pd.DataFrame(qrows);c=pd.DataFrame(crows)
    model_caf=caf_table(f,'model',0,0)
    human=f.copy();human['pred_rt']=human.true_rt;human['model_correct']=human.human_correct;human['crossed']=True
    human_caf=caf_table(human,'human',0,0)
    mc=model_caf[model_caf.congruency.eq(1)].set_index(['analysis_group','user_id','bin']).accuracy
    hc=human_caf[human_caf.congruency.eq(1)].set_index(['analysis_group','user_id','bin']).accuracy.reindex(mc.index)
    ci=c[c.condition.eq(1)];cc=c[c.condition.eq(0)]
    return dict(RT_quantile_RMSE_s=float(np.sqrt(q.squared_error.mean())),
        I_error_abs_error=float(abs(ci.model_error-ci.human_error).mean()),
        C_error_abs_error=float(abs(cc.model_error-cc.human_error).mean()),
        I_CAF_RMSE=float(np.sqrt(((mc-hc)**2).mean())),
        H6_abs_error_s=float(np.mean(h6)),no_commit_rate=float((~f.crossed).mean()),
        n_model_I_errors=int((f.congruency.eq(1)&f.crossed&~f.model_correct).sum())),q,c


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,default=OUT);args=ap.parse_args();out=args.output_dir.resolve();out.mkdir(exist_ok=True)
    if (out/'protocol.json').exists():raise FileExistsError('Existing LVA1 result must be retained')
    dump(out/'protocol.json',dict(candidate='LVA1',factors=FACTORS,onset_steps=ONSETS,
        onset_source='frozen C0v2 mean state recovery; SD1 measurement, not human fit',
        hypothesis='earliest visual capture retained; late target-diagnostic visual layers arrive sooner; no direction-answer modulation',
        discovery='exact core 10000 diagnostic rows, previously observed; not held out',
        selection='smallest RT quantile RMSE among safe candidates with >=5% reduction; use smallest factor for ties. This threshold is fixed before reading candidate output.',
        guards='I/C error discrepancy increase <= .01; I CAF RMSE increase <= .02; H6 discrepancy increase <= .03s; censoring <= .005',
        validation='freeze selected factor; new chronological participants/sessions or stimuli excluding core, pilot and calibration overlap; no tuning on validation',
        success='held-out primary RT improvement with no material accuracy/CAF/H6 loss; no serial-dependence claim from timing alone',
        inputs={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'configs/canonical_baseline_manifest.json',CORE/'evidence_cache/representative_subset_layerwise_evidence.npz',ROOT/'code/scripts/vgg_wongwang_lim.py',ROOT/'code/scripts/canonical_choice_rt.py']},
        no_posthoc_factor_expansion=True))
    torch.set_num_threads(1);manifest=load_manifest();prepared=prepare_inputs(manifest)
    cache=load_trial_cache(CORE);norm=normalize_layers(raw_layer_arrays(cache),'per_layer_gap_scale')
    summary=[];references={};prefix_checks=[]
    for factor in FACTORS:
        parts=[]
        for group,item in prepared.items():
            mask=cache['analysis_group'].astype(str)==group;layers={k:v[mask] for k,v in norm.items()}
            schedule=accelerated_schedule(item['cfg'],factor,ONSETS[group]);mu=build_mu_schedule(layers,schedule,item['cfg']['evidence_gain']).numpy()
            onset=ONSETS[group];assert np.array_equal(mu[:,:onset+1],item['input'][:,:onset+1])
            f,s=simulate(item,mu);f,_=dynamics(f,s,onset)
            if factor==1:
                assert np.array_equal(f.pred_choice,item['base'].baseline_choice)
                assert np.array_equal(f.commitment_step,item['base'].baseline_commitment_step)
                references[group]=(f,s)
            else:
                bf,bs=references[group];assert np.array_equal(s[:,:onset+1],bs[:,:onset+1])
                early=bf.crossed & bf.commitment_step.le(onset)
                assert np.array_equal(f.loc[early,'pred_choice'],bf.loc[early,'pred_choice'])
                assert np.array_equal(f.loc[early,'commitment_step'],bf.loc[early,'commitment_step'])
                prefix_checks.append(dict(factor=factor,group=group,exact_prefix=True,n_early_protected=int(early.sum())))
            f['factor']=factor;parts.append(f)
        frame=pd.concat(parts,ignore_index=True);frame.to_csv(out/f'factor_{factor:g}_trials.csv.gz',index=False)
        m,q,c=metrics(frame);q.to_csv(out/f'factor_{factor:g}_quantiles.csv',index=False);c.to_csv(out/f'factor_{factor:g}_condition_errors.csv',index=False)
        summary.append(dict(factor=factor,**m));print(summary[-1],flush=True)
    table=pd.DataFrame(summary);base=table.iloc[0]
    table['safe']=(table.I_error_abs_error<=base.I_error_abs_error+.01)&(table.C_error_abs_error<=base.C_error_abs_error+.01)&(table.I_CAF_RMSE<=base.I_CAF_RMSE+.02)&(table.H6_abs_error_s<=base.H6_abs_error_s+.03)&(table.no_commit_rate<=.005)
    table['RT_improvement_fraction']=1-table.RT_quantile_RMSE_s/base.RT_quantile_RMSE_s
    eligible=table[table.factor.gt(1)&table.safe&table.RT_improvement_fraction.ge(.05)].sort_values(['RT_quantile_RMSE_s','factor'])
    selected=None if eligible.empty else float(eligible.iloc[0].factor)
    table.to_csv(out/'discovery_summary.csv',index=False);pd.DataFrame(prefix_checks).to_csv(out/'early_prefix_identity.csv',index=False)
    dump(out/'discovery_status.json',dict(selected_factor=selected,heldout_required=True,optimized_model_proven=False,
        next='held-out validation' if selected else 'inspect failure before a distinct hypothesis; no factor-grid expansion'))


if __name__=='__main__':main()
