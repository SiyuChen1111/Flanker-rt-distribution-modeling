#!/usr/bin/env python3
"""Exact causal spatial attention + original Wong-Wang, stopping after commitment.

Only post-commitment computation is skipped. The original native WW recurrence
is called on growing prefixes; no alternate recurrence or time approximation.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from prepare_spatial_attention_experiment import OUT, ROOT, load_probes, dump, sha
from extract_spatial_attention_profiles import stimulus_rows
from spatial_attention_ww import SpatialAttentionConfig, SpatialAttentionVGG, project_features, assemble_ww_input, LAYER_NAMES
from build_full_age_group_vgg_evidence_cache import StimulusRenderer
from cache_vgg_stage2_features import load_stage1_model_with_metadata
from run_c0v2_temporal_perturbation_sensitivity import load_manifest, prepare_inputs
from run_r5_choice_coupled_schedule_optimization import compressed_schedule
from run_candidate_SD1_persistent_target_recovery import readout, causal_check
from analyze_layerwise_evidence_ww import make_ww


def causal_spatial_inference(model, probes, images, centers, base, cfg, scales, schedule,
                             *, rate, control='spatial', block=8, tail_batch=64):
    n=len(base);steps=model.config.steps;device=images.device
    ev=np.full((n,steps,5,4),np.nan,np.float32)
    diag=np.full((n,steps,5),np.nan,np.float32)
    states=np.full((n,steps,4),np.nan,np.float32)
    mu=np.zeros((n,steps,4),np.float32)
    computed=np.zeros(n,int);committed=np.zeros(n,bool)
    widths=torch.tensor(model.config.widths(rate),device=device,dtype=torch.float32)
    prefix=torch.cat([model.encode_prefix(x) for x in images.split(32)])
    ww=make_ww(steps,10,cfg['threshold'],0.,'cpu')
    frame_parts=[]
    for start in range(0,steps,block):
        end=min(start+block,steps);active=np.flatnonzero(~committed)
        if not len(active):break
        ids=np.repeat(active,end-start);times=np.tile(np.arange(start,end),len(active))
        for offset in range(0,len(ids),tail_batch):
            ix=ids[offset:offset+tail_batch];tt=times[offset:offset+tail_batch]
            ti=torch.as_tensor(ix,device=device);ts=torch.as_tensor(tt,device=device)
            f,d=model.from_prefix(prefix[ti],centers[ti],widths[ts],control=control)
            ev[ix,tt]=project_features(f,probes)
            diag[ix,tt]=np.stack([d[k].cpu().numpy() for k in ['gate_mean','gate_max','original_mass','spatial_mass','delivered_mass']],axis=1)
        mu[active,start:end]=assemble_ww_input(ev[active,start:end],scales,schedule[start:end],cfg['evidence_gain'])
        # Native parent inference, same equations, fresh initial state, exact accumulated prefix.
        ww.time_steps=end
        torch.manual_seed(20260530)
        _,s,_=ww.inference(torch.as_tensor(mu[active,:end]))
        s=s.numpy();states[active,:end]=s;computed[active]=end
        frame=readout(base.iloc[active].reset_index(drop=True),s,cfg)
        finish=frame.crossed.to_numpy(bool) | (end==steps)
        if finish.any():
            rows=active[finish];chosen=frame.loc[finish].copy()
            chosen['_local_index']=rows
            chosen['computed_steps']=computed[rows]
            frame_parts.append(chosen)
            committed[rows]=True
    result=pd.concat(frame_parts).sort_values('_local_index').drop(columns='_local_index').reset_index(drop=True)
    result['pred_rt']=np.where(result.crossed,result.decision_time+base.fixed_nondecision_component,np.nan)
    result['model_correct']=result.model_correct & result.crossed
    # Audit only genuinely computed prefixes, never padding or a censored deadline as an event.
    for length in np.unique(computed):
        ix=np.flatnonzero(computed==length)
        causal_check(result.iloc[ix].reset_index(drop=True),states[ix,:length],cfg)
    assert all(np.isfinite(states[i,:computed[i]]).all() for i in range(n))
    return result,states,ev,diag


def prepared_scope(scope):
    rows=stimulus_rows(scope)
    if scope=='core':
        inputs=prepare_inputs(load_manifest())
        out={}
        for group,item in inputs.items():
            selected=rows[rows.analysis_group.eq(group)].reset_index(drop=True)
            assert np.array_equal(selected.row_index,item['base'].row_index)
            assert np.array_equal(selected.subject_id.astype(str),item['base'].user_id.astype(str))
            cfg=dict(item['cfg']);sc=cfg['schedule']
            schedule=compressed_schedule(sc['compression'],sc['late_shift_seconds'],sc['width_scale']).to_numpy(np.float32)
            out[group]=dict(rows=selected,base=item['base'],cfg=cfg,schedule=schedule,baseline_input=item['input'])
        return out
    params=pd.read_csv(ROOT/'artifacts/results/all_age_groups_20260806/results/all_age_group_parameters.csv').set_index('age_group')
    draws=np.random.default_rng(20260530).standard_normal(len(rows));out={}
    for age,ix in rows.groupby('age_group',sort=False).groups.items():
        p=params.loc[age];base=rows.loc[ix].copy().reset_index(drop=True)
        base['congruency']=base.congruency_code
        base['analysis_group']=age;base['row_index']=base.diagnostic_order
        base['fixed_nondecision_component']=np.maximum(p.t0_mean+p.t0_sd*draws[np.asarray(ix)],.05)
        cfg=dict(threshold=float(p.threshold),sustained_k=int(p.sustained_k),margin=float(p.margin),
                 min_decision_time_seconds=0.,evidence_gain=float(p.evidence_gain))
        schedule=compressed_schedule(p.compression,p.late_shift_s,p.width_scale).to_numpy(np.float32)
        out[age]=dict(rows=rows.loc[ix].reset_index(drop=True),base=base,cfg=cfg,schedule=schedule)
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scope',choices=['core','pilot'],default='core')
    ap.add_argument('--output-dir',type=Path,default=OUT)
    ap.add_argument('--profiles',nargs='+',default=['neutral','fast','slow','fixed','shifted_fast','global_matched_fast'])
    ap.add_argument('--device',choices=['cpu','mps'],default='mps')
    ap.add_argument('--batch-size',type=int,default=64)
    args=ap.parse_args();out=args.output_dir.resolve()
    protocol=json.loads((out/'predeclared_protocol.json').read_text());cfg=SpatialAttentionConfig(**protocol['spatial_config'])
    assert set(args.profiles)<=set(protocol['profiles'])
    folder=out/f'{args.scope}_causal';folder.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    inputs=prepared_scope(args.scope)
    probes=load_probes(out/'frozen_probes.npz')
    scales=np.array([json.loads((out/'reference_scales.json').read_text())[k] for k in LAYER_NAMES],np.float32)
    parent,meta=load_stage1_model_with_metadata(args.device);assert not meta['missing_keys'] and not meta['unexpected_keys']
    model=SpatialAttentionVGG(parent,cfg).to(args.device);renderer=StimulusRenderer()
    provenance=dict(protocol_sha256=sha(out/'predeclared_protocol.json'),engine_sha256=sha(ROOT/'code/scripts/spatial_attention_ww.py'),
       runner_sha256=sha(Path(__file__)),probes_sha256=sha(out/'frozen_probes.npz'),device=args.device,
       batch_size=args.batch_size,causal_optimization='skip only after completed canonical commitment, 8-step blocks; 80 exact 10ms samples available; no width or score approximation')
    manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==provenance
    else:dump(manifest,provenance)
    rates={'neutral':0.,'fast':cfg.fast_rate_per_s,'slow':cfg.slow_rate_per_s,'fixed':cfg.fixed_rate_per_s,
           'shifted_fast':cfg.fast_rate_per_s,'global_matched_fast':cfg.fast_rate_per_s}
    start_time=time.perf_counter()
    with torch.inference_mode():
        for group,item in inputs.items():
            item['rows'].to_csv(folder/f'{group}_stimuli.csv',index=False)
            for start in range(0,len(item['base']),args.batch_size):
                b=item['base'].iloc[start:start+args.batch_size].reset_index(drop=True)
                pending=[p for p in args.profiles if not (folder/f'{group}_{p}_{start:06d}.csv').exists()]
                if not pending:continue
                rows=item['rows'].iloc[start:start+len(b)]
                images=torch.stack([renderer.render_tensor(row) for _,row in rows.iterrows()]).to(args.device)
                centers=torch.tensor(rows[['xpos','ypos']].to_numpy(),device=args.device,dtype=torch.float32)
                for profile in pending:
                    control='shifted' if profile=='shifted_fast' else 'global_matched' if profile=='global_matched_fast' else 'neutral' if profile=='neutral' else 'spatial'
                    f,s,ev,d=causal_spatial_inference(model,probes,images,centers,b,item['cfg'],scales,item['schedule'],rate=rates[profile],control=control)
                    f['profile']=profile
                    stem=folder/f'{group}_{profile}_{start:06d}'
                    np.savez_compressed(str(stem)+'.npz',states=s,evidence=ev,diagnostics=d,computed_steps=f.computed_steps.to_numpy(),
                                        global_stimulus_key=rows.global_stimulus_key.astype(str).to_numpy())
                    # CSV is the completed-shard marker, written only after its arrays.
                    f.to_csv(str(stem)+'.csv',index=False)
                if start%256==0:print(f'{args.scope} {group}: {start+len(b)}/{len(item["base"])}; {time.perf_counter()-start_time:.1f}s',flush=True)
    dump(folder/'complete.json',dict(n=sum(len(i['base']) for i in inputs.values()),profiles=args.profiles,
        seconds=time.perf_counter()-start_time,readout_prefix_suffix_audits=True,provenance=provenance))


if __name__=='__main__':main()
