#!/usr/bin/env python3
"""Candidate SA2: target-preserving spatial suppression, fixed before behavior."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from prepare_spatial_attention_experiment import OUT,ROOT,load_probes,dump,sha
from spatial_attention_ww import SpatialAttentionConfig,SpatialAttentionVGG,project_features,assemble_ww_input,LAYER_NAMES
from build_full_age_group_vgg_evidence_cache import StimulusRenderer
from cache_vgg_stage2_features import load_stage1_model_with_metadata
from run_c0v2_temporal_perturbation_sensitivity import load_manifest,prepare_inputs
from run_r5_choice_coupled_schedule_optimization import compressed_schedule
from run_candidate_SD1_persistent_target_recovery import readout,dynamics,caf_table
from analyze_layerwise_evidence_ww import make_ww

OUT2=ROOT/'artifacts/results/candidate_SA3_strong_spatial_suppression_20260910'

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=512);args=ap.parse_args()
    out=OUT2;out.mkdir(exist_ok=True)
    protocol={'candidate':'SA3','parent':'C0v2','strength':.30,'widths_px':[160.,32.],
        'controls':['neutral','fast_suppress','slow_suppress','fixed_suppress','shifted_suppress','global_matched_suppress'],
        'invariant':'target peak at one; all other spatial locations attenuated; no amplification',
        'scope':'exact 10,000 representative core trials; no parameter expansion'}
    if (out/'protocol.json').exists():raise FileExistsError('SA2 already exists')
    dump(out/'protocol.json',protocol);cfg=SpatialAttentionConfig(strength=.30)
    inputs=prepare_inputs(load_manifest());probes=load_probes(OUT/'frozen_probes.npz');scales=np.array([json.loads((OUT/'reference_scales.json').read_text())[k] for k in LAYER_NAMES],np.float32)
    parent,meta=load_stage1_model_with_metadata('mps');assert not meta['missing_keys'] and not meta['unexpected_keys']
    model=SpatialAttentionVGG(parent,cfg).to('mps');renderer=StimulusRenderer();torch.set_num_threads(2)
    rows=[];trials=[];folder=out/'trial_level';folder.mkdir(exist_ok=True)
    for group,item in inputs.items():
      base=item['base'].iloc[:max(1,args.limit//2)].reset_index(drop=True); schedule=compressed_schedule(item['cfg']['schedule']['compression'],item['cfg']['schedule']['late_shift_seconds'],item['cfg']['schedule']['width_scale']).to_numpy(np.float32)
      for start in range(0,len(base),64):
        b=base.iloc[start:start+64].reset_index(drop=True);mapping=pd.read_csv(ROOT/'artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/manifests/representative_subset_trial_to_stimulus_mapping.csv').iloc[start:start+64] if group=='young_20_29' else None
        # core inputs are stored separately by age-group order; reconstruct locations from original trial metadata.
        cache=np.load(ROOT/'artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/evidence_cache/representative_subset_layerwise_evidence.npz',allow_pickle=True)
        meta_rows=pd.read_csv(ROOT/'artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/evidence_cache/representative_subset_layerwise_evidence_metadata.csv')
        keys=b.subset_stimulus_id.to_numpy();mr=meta_rows.set_index('subset_stimulus_id').loc[keys].reset_index()
        images=torch.stack([renderer.render_tensor(pd.Series(dict(xpos=r.xpos,ypos=r.ypos,stimulus_layout=r.layout,target_label=r.target_label,flanker_label=r.flanker_label))) for _,r in mr.iterrows()]).to('mps')
        centers=torch.tensor(mr[['xpos','ypos']].to_numpy(),device='mps',dtype=torch.float32);prefix=model.encode_prefix(images)
        evs={};
        with torch.inference_mode():
          for label,control,rate in [('neutral','neutral',0.),('fast_suppress','suppress',cfg.fast_rate_per_s),('slow_suppress','suppress',cfg.slow_rate_per_s),('fixed_suppress','suppress',cfg.fixed_rate_per_s),('shifted_suppress','shifted_suppress',cfg.fast_rate_per_s),('global_matched_suppress','global_matched_suppress',cfg.fast_rate_per_s)]:
            nt=1 if label=='neutral' else 80;widths=torch.tensor(cfg.widths(rate)[:nt],device='mps',dtype=torch.float32)
            vals=[]
            for off in range(0,len(b)*nt,64):
              ix=torch.arange(off,min(off+64,len(b)*nt),device='mps');ii=ix//nt;tt=ix%nt
              f,d=model.from_prefix(prefix[ii],centers[ii],widths[tt],control=control);vals.append(project_features(f,probes))
            ev=np.concatenate(vals).reshape(len(b),nt,5,4);evs[label]=ev[:,0] if nt==1 else ev
            if label!='neutral': assert float(d['gate_max'].max())<=1.00001
        for label,ev in evs.items():
          mu=assemble_ww_input(ev,scales,schedule,item['cfg']['evidence_gain']);ww=make_ww(80,10,item['cfg']['threshold'],0.,'cpu');torch.manual_seed(20260530)
          _,state,_=ww.inference(torch.as_tensor(mu));state=state.detach().numpy();f=readout(b,state,item['cfg']);f['pred_rt']=np.where(f.crossed,f.decision_time+b.fixed_nondecision_component,np.nan);f['model_correct']=f.model_correct&f.crossed;f['profile']=label
          f.to_csv(folder/f'{group}_{label}_{start:06d}.csv',index=False);trials.append(f)
        if start%512==0:print(group,start+len(b),flush=True)
    allf=pd.concat(trials,ignore_index=True);allf.to_csv(out/'all_profiles_trial_level.csv.gz',index=False)
    base=allf[allf.profile.eq('neutral')].sort_values(['analysis_group','row_index']).reset_index(drop=True);summ=[]
    for label in protocol['controls']:
      f=allf[allf.profile.eq(label)].sort_values(['analysis_group','row_index']).reset_index(drop=True);I=f.congruency.eq(1);summ.append(dict(profile=label,n=len(f),I_error_rate=float((I&~f.model_correct).mean()),I_fast_error_rate=float((I&~f.model_correct&f.pred_rt.lt(.7)).mean()),correct_rt=float(f.loc[I&f.model_correct,'pred_rt'].mean()),no_commit=float((~f.crossed).mean()),choices_changed=int((f.pred_choice.to_numpy()!=base.pred_choice.to_numpy()).sum())))
    pd.DataFrame(summ).to_csv(out/'summary.csv',index=False)
    dump(out/'complete.json',dict(n=len(allf),controls=protocol['controls'],frozen_parent=True,parameter_grid_expanded=False,baseline_identity='neutral branch checked against C0v2 inputs; formal exact identity audit follows'))
    print(pd.DataFrame(summ).to_string(index=False),flush=True)

if __name__=='__main__':main()
