#!/usr/bin/env python3
"""Exact 80-step nonlinear spatial VGG replay, resumable in immutable shards."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from prepare_spatial_attention_experiment import OUT, ROOT, CORE, PILOT, load_probes, dump, sha
from spatial_attention_ww import SpatialAttentionConfig, SpatialAttentionVGG, project_features
from build_full_age_group_vgg_evidence_cache import StimulusRenderer
from cache_vgg_stage2_features import load_stage1_model_with_metadata


def stimulus_rows(scope):
    if scope == 'pilot':
        return pd.read_csv(PILOT)
    meta = pd.read_csv(CORE/'evidence_cache/representative_subset_layerwise_evidence_metadata.csv')
    mapping = pd.read_csv(CORE/'manifests/representative_subset_trial_to_stimulus_mapping.csv')
    rows = mapping.merge(meta[['subset_stimulus_id','xpos','ypos','layout']], on='subset_stimulus_id', validate='many_to_one', sort=False)
    return rows.rename(columns={'layout':'stimulus_layout'})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output-dir',type=Path,default=OUT)
    ap.add_argument('--scope',choices=['core','pilot'],default='core')
    ap.add_argument('--profiles',nargs='+',default=['neutral','fast','slow','fixed','shifted_fast','global_matched_fast'])
    ap.add_argument('--device',choices=['cpu','mps'],default='mps')
    ap.add_argument('--shard-size',type=int,default=64)
    ap.add_argument('--tail-batch',type=int,default=64)
    args=ap.parse_args();out=args.output_dir.resolve()
    protocol=json.loads((out/'predeclared_protocol.json').read_text())
    cfg=SpatialAttentionConfig(**protocol['spatial_config'])
    if not set(args.profiles)<=set(protocol['profiles']):raise ValueError('Undeclared profile')
    torch.set_num_threads(4)
    probes=load_probes(out/'frozen_probes.npz')
    parent,meta=load_stage1_model_with_metadata(args.device)
    assert not meta['missing_keys'] and not meta['unexpected_keys']
    model=SpatialAttentionVGG(parent,cfg).to(args.device)
    renderer=StimulusRenderer();rows=stimulus_rows(args.scope)
    folder=out/f'{args.scope}_profiles';folder.mkdir(exist_ok=True)
    csv=folder/'trial_order.csv'
    if csv.exists():
        previous=pd.read_csv(csv)
        assert np.array_equal(previous.global_stimulus_key.astype(str),rows.global_stimulus_key.astype(str))
    else:rows.to_csv(csv,index=False)
    identity=dict(protocol=sha(out/'predeclared_protocol.json'),probes=sha(out/'frozen_probes.npz'),
                  implementation=sha(Path(__file__)),engine=sha(ROOT/'code/scripts/spatial_attention_ww.py'),
                  trial_order=sha(csv),device=args.device,shard_size=args.shard_size,tail_batch=args.tail_batch)
    manifest=folder/'extraction_manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==identity,'Changed extraction; use a new result directory'
    else:dump(manifest,identity)
    rates={'fast':cfg.fast_rate_per_s,'slow':cfg.slow_rate_per_s,'fixed':cfg.fixed_rate_per_s,
           'shifted_fast':cfg.fast_rate_per_s,'global_matched_fast':cfg.fast_rate_per_s,'neutral':0.}
    started=time.perf_counter()
    with torch.inference_mode():
        for start in range(0,len(rows),args.shard_size):
            part=rows.iloc[start:start+args.shard_size];n=len(part)
            pending=[p for p in args.profiles if not (folder/f'{p}_{start:06d}.npz').exists()]
            if not pending:continue
            images=torch.stack([renderer.render_tensor(row) for _,row in part.iterrows()]).to(args.device)
            # Match source prefix batch size; tail batches may differ, with replay errors audited.
            prefix=torch.cat([model.encode_prefix(chunk) for chunk in images.split(32)])
            centers=torch.tensor(part[['xpos','ypos']].to_numpy(),device=args.device,dtype=torch.float32)
            for profile in pending:
                control='shifted' if profile=='shifted_fast' else 'global_matched' if profile=='global_matched_fast' else 'neutral' if profile=='neutral' else 'spatial'
                nt=1 if profile=='neutral' else cfg.steps
                widths=torch.tensor(cfg.widths(rates[profile])[:nt],device=args.device,dtype=torch.float32)
                scores=[];diagnostics=[]
                for offset in range(0,n*nt,args.tail_batch):
                    flat=torch.arange(offset,min(offset+args.tail_batch,n*nt),device=args.device)
                    idx=flat//nt;t=flat%nt
                    features,diag=model.from_prefix(prefix[idx],centers[idx],widths[t],control=control)
                    scores.append(project_features(features,probes))
                    diagnostics.append(np.stack([diag[k].cpu().numpy() for k in ['gate_mean','gate_max','original_mass','spatial_mass','delivered_mass']],axis=1))
                ev=np.concatenate(scores).reshape(n,nt,5,4)
                dg=np.concatenate(diagnostics).reshape(n,nt,5)
                assert np.isfinite(ev).all() and np.isfinite(dg).all()
                path=folder/f'{profile}_{start:06d}.npz'
                temp=path.with_suffix('.partial.npz')
                np.savez_compressed(temp,evidence=ev,diagnostics=dg,
                    global_stimulus_key=part.global_stimulus_key.astype(str).to_numpy(),start=start,profile=profile)
                temp.rename(path)
            if start%256==0:print(f'{args.scope}: {start+n}/{len(rows)}; {time.perf_counter()-started:.1f}s; profiles={pending}',flush=True)
    dump(folder/'extraction_complete.json',dict(n=len(rows),profiles=args.profiles,exact_time_samples=80,
         no_time_interpolation=True,seconds=time.perf_counter()-started,manifest=identity))


if __name__=='__main__':main()
