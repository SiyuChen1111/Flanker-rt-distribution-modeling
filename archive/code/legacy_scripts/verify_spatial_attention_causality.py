#!/usr/bin/env python3
"""Independent full-horizon versus stopped-path validation and C0v2 replay."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from prepare_spatial_attention_experiment import OUT,load_probes,dump
from run_spatial_attention_causal import prepared_scope,causal_spatial_inference
from spatial_attention_ww import SpatialAttentionConfig,SpatialAttentionVGG,assemble_ww_input,LAYER_NAMES,project_features
from extract_spatial_attention_profiles import stimulus_rows
from cache_vgg_stage2_features import load_stage1_model_with_metadata
from build_full_age_group_vgg_evidence_cache import StimulusRenderer
from run_candidate_SD1_persistent_target_recovery import simulate


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,default=OUT)
    ap.add_argument('--recompute-full',action='store_true');args=ap.parse_args()
    torch.set_num_threads(1);out=args.output_dir.resolve()
    inputs=prepared_scope('core');baseline_audit=[]
    for group,item in inputs.items():
        f,s=simulate(dict(base=item['base'],cfg=item['cfg']),item['baseline_input'])
        b=item['base']
        assert np.array_equal(f.pred_choice,b.baseline_choice)
        assert np.array_equal(f.commitment_step,b.baseline_commitment_step)
        assert np.array_equal(f.crossed,b.baseline_crossed)
        assert np.allclose(f.pred_rt,b.baseline_rt,equal_nan=True,atol=1e-12,rtol=0)
        baseline_audit.append(dict(group=group,n=len(f),choice_identity=True,commitment_identity=True,RT_identity=True))
    pd.DataFrame(baseline_audit).to_csv(out/'canonical_10000_replay_audit.csv',index=False)
    protocol=json.loads((out/'predeclared_protocol.json').read_text());cfg=SpatialAttentionConfig(**protocol['spatial_config'])
    scales=np.array([json.loads((out/'reference_scales.json').read_text())[k] for k in LAYER_NAMES],np.float32)
    probes=load_probes(out/'frozen_probes.npz');parent,_=load_stage1_model_with_metadata('mps')
    model=SpatialAttentionVGG(parent,cfg).to('mps');renderer=StimulusRenderer()
    full_order=stimulus_rows('core').iloc[:64]
    rates={'neutral':0.,'fast':cfg.fast_rate_per_s,'slow':cfg.slow_rate_per_s,'fixed':cfg.fixed_rate_per_s,'shifted_fast':cfg.fast_rate_per_s,'global_matched_fast':cfg.fast_rate_per_s}
    checks=[]
    with torch.inference_mode():
      for group,item in inputs.items():
        keep=full_order.analysis_group.eq(group).to_numpy()
        if not keep.any():continue
        r=full_order[keep].reset_index(drop=True)
        indexed=item['base'].set_index(['row_index','user_id'])
        b=indexed.loc[list(zip(r.row_index,r.subject_id.astype(str)))].reset_index()
        images=torch.stack([renderer.render_tensor(x) for _,x in r.iterrows()]).to('mps')
        centers=torch.tensor(r[['xpos','ypos']].to_numpy(),device='mps',dtype=torch.float32)
        prefix=model.encode_prefix(images)
        for profile in protocol['profiles']:
            control='shifted' if profile=='shifted_fast' else 'global_matched' if profile=='global_matched_fast' else 'neutral' if profile=='neutral' else 'spatial'
            path=out/f'core_profiles/{profile}_000000.npz'
            if path.exists() and not args.recompute_full:
                z=np.load(path,allow_pickle=True)
                assert np.array_equal(z['global_stimulus_key'][keep].astype(str),r.global_stimulus_key.astype(str))
                ev=z['evidence'][keep];ev=ev[:,0] if ev.shape[1]==1 else ev
            else:
                nt=1 if profile=='neutral' else 80
                widths=torch.tensor(cfg.widths(rates[profile])[:nt],device='mps',dtype=torch.float32)
                values=[]
                for start in range(0,len(r)*nt,64):
                    idx=torch.arange(start,min(start+64,len(r)*nt),device='mps');ii=idx//nt;tt=idx%nt
                    features,_=model.from_prefix(prefix[ii],centers[ii],widths[tt],control=control)
                    values.append(project_features(features,probes))
                ev=np.concatenate(values).reshape(len(r),nt,5,4)
                ev=ev[:,0] if nt==1 else ev
            fullmu=assemble_ww_input(ev,scales,item['schedule'],item['cfg']['evidence_gain'])
            full,fulls=simulate(dict(base=b,cfg=item['cfg']),fullmu)
            short,ss,se,sd=causal_spatial_inference(model,probes,images,centers,b,item['cfg'],scales,item['schedule'],rate=rates[profile],control=control)
            choice=bool(np.array_equal(short.pred_choice,full.pred_choice));commit=bool(np.array_equal(short.commitment_step,full.commitment_step))
            cross=bool(np.array_equal(short.crossed,full.crossed))
            before=np.arange(80)[None,:]<=full.commitment_step.to_numpy()[:,None]
            err=float(abs(ss-fulls)[before].max())
            assert choice and commit and cross and err<2e-5
            checks.append(dict(group=group,profile=profile,n=len(b),choice_identity=choice,commitment_identity=commit,crossing_identity=cross,
                max_precommit_state_error=err,precommit_tolerance=2e-5,mean_computed_steps=short.computed_steps.mean(),full_horizon=80))
    pd.DataFrame(checks).to_csv(out/'full_vs_stopped_audit.csv',index=False)
    dump(out/'causal_verification_complete.json',dict(original_10000_identity=True,full_vs_stopped_n=64,profiles_verified=6,
        all_choices_commitments_crossings_identical=True,causal_readout_prefix_and_suffix_checks=True,
        full_horizon_freshly_recomputed=args.recompute_full))
    print('C0v2 10000 replay and six-profile full/stopped equivalence passed',flush=True)


if __name__=='__main__':main()
