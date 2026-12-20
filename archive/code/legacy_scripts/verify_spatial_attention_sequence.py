#!/usr/bin/env python3
"""End-to-end sequence integration check, not a serial-effect efficacy test."""
import json
import numpy as np
import pandas as pd
import torch
from prepare_spatial_attention_experiment import OUT,load_probes,dump
from run_spatial_attention_causal import prepared_scope,causal_spatial_inference
from spatial_attention_ww import SpatialAttentionConfig,SpatialAttentionVGG,LAYER_NAMES,sequence_boundaries
from spatial_attention_sequence import infer_attention_sequence,select_state_profiles
from cache_vgg_stage2_features import load_stage1_model_with_metadata
from build_full_age_group_vgg_evidence_cache import StimulusRenderer


def main():
    out=OUT;torch.set_num_threads(1)
    config=SpatialAttentionConfig(**json.loads((out/'predeclared_protocol.json').read_text())['spatial_config'])
    parent,_=load_stage1_model_with_metadata('mps');model=SpatialAttentionVGG(parent,config).to('mps')
    probes=load_probes(out/'frozen_probes.npz')
    scales=np.array([json.loads((out/'reference_scales.json').read_text())[k] for k in LAYER_NAMES],np.float32)
    item=prepared_scope('pilot')['20-29'];rows=item['rows'].iloc[:64].copy();base=item['base'].iloc[:64].copy()
    renderer=StimulusRenderer();images=torch.stack([renderer.render_tensor(x) for _,x in rows.iterrows()]).to('mps')
    centers=torch.tensor(rows[['xpos','ypos']].to_numpy(),device='mps',dtype=torch.float32)
    reset=sequence_boundaries(rows.user_id,rows.nth_play,rows.trial)
    args=(model,probes,images,centers,base,item['cfg'],scales,item['schedule'])
    with torch.inference_mode():
        fast,*_=causal_spatial_inference(*args,rate=config.fast_rate_per_s)
        slow,*_=causal_spatial_inference(*args,rate=config.slow_rate_per_s)
        actual,state=infer_attention_sequence(*args,reset,seed=2026091001)
        reused=select_state_profiles(fast,slow,state)
        for key in ['pred_choice','commitment_step','crossed','pred_rt']:
            assert np.array_equal(actual[key],reused[key],equal_nan=True)
        # Human outcomes and correct-answer labels are evaluation metadata only.
        changed=base.copy();changed['target_label']=(changed.target_label+1)%4
        changed['flanker_label']=(changed.flanker_label+2)%4
        changed['correct']=~changed['correct'];changed['rt_s']=changed['rt_s']+9
        changed['response_label']=(changed.response_label+3)%4
        altered,_=infer_attention_sequence(model,probes,images,centers,changed,item['cfg'],scales,item['schedule'],reset,seed=2026091001)
        for key in ['pred_choice','commitment_step','crossed','pred_rt']:
            assert np.array_equal(actual[key],altered[key],equal_nan=True)
        # Entire future image/position/metadata suffix removed: current outputs remain unchanged.
        prefix,prefixstate=infer_attention_sequence(model,probes,images[:32],centers[:32],base.iloc[:32],item['cfg'],scales,item['schedule'],reset[:32],seed=2026091001)
        assert np.array_equal(prefixstate,state[:32])
        for key in ['pred_choice','commitment_step','crossed','pred_rt']:
            assert np.array_equal(actual[key].iloc[:32],prefix[key],equal_nan=True)
    actual['sequence_reset']=reset
    actual.to_csv(out/'sequence_integration_smoke.csv',index=False)
    dump(out/'sequence_integration_verified.json',dict(n=64,real_chronological_rows=True,n_segments=int(reset.sum()),
        n_fast=int((state==0).sum()),n_slow=int((state==1).sum()),seed=2026091001,rho=.9,
        full_image_inference_equals_cached_counterfactual_reuse=True,human_outcome_and_answer_label_independence=True,
        future_image_and_state_prefix_causality=True,purpose='software integration only; not evidence of serial emergence or human-fit superiority'))
    print('Real-image persistent-state inference, counterfactual reuse and no-outcome-leakage checks passed',flush=True)


if __name__=='__main__':main()
