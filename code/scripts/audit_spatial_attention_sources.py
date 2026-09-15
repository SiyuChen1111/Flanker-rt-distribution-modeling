#!/usr/bin/env python3
"""Factorial full-image counterfactuals distinguish spatial selection from gain."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from prepare_spatial_attention_experiment import OUT, ROOT, load_probes, dump, sha
from spatial_attention_ww import SpatialAttentionConfig,SpatialAttentionVGG,project_features,LAYER_NAMES,spatial_gate
from build_full_age_group_vgg_evidence_cache import StimulusRenderer,distractor_positions,LAYOUT_SPACING
from cache_vgg_stage2_features import load_stage1_model_with_metadata


def factorial_rows():
    return pd.DataFrame([dict(target_label=t,flanker_label=f,stimulus_layout=l,xpos=x,ypos=y,spacing_multiplier=s)
        for s in [.75,1.,1.25] for x,y in [(220,160),(320,240),(420,320)]
        for l in range(7) for t in range(4) for f in range(4)])


def render(renderer,row):
    canvas=renderer.background.copy();target=(row.xpos-320,240-row.ypos)
    renderer.paste_center(canvas,renderer.birds[int(row.target_label)],target)
    spacing=tuple(v*row.spacing_multiplier for v in LAYOUT_SPACING[int(row.stimulus_layout)])
    for point in distractor_positions(target,int(row.stimulus_layout),spacing):
        renderer.paste_center(canvas,renderer.birds[int(row.flanker_label)],point)
    return renderer.transform(canvas.convert('RGB'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,default=OUT)
    ap.add_argument('--device',default='cpu',choices=['cpu','mps']);args=ap.parse_args();out=args.output_dir.resolve()
    folder=out/'source_spatial_audit';folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():raise FileExistsError('Audit already complete')
    cfg=SpatialAttentionConfig(**json.loads((out/'predeclared_protocol.json').read_text())['spatial_config'])
    rows=factorial_rows();rows.to_csv(folder/'factorial_stimuli.csv',index=False)
    dump(folder/'design.json',dict(n=len(rows),positions=[[220,160],[320,240],[420,320]],spacing_multipliers=[.75,1.,1.25],
        direction_pairs=16,layouts=7,widths_px=[160,32],scope='mechanism counterfactuals, not behavioral parameter search',
        direction_information='used only to render full stimuli and measure sensitivity, never as attention-controller input',
        source_separation='vary one source direction while holding the other source and geometry fixed; no additive decomposition assumed'))
    torch.set_num_threads(2)
    parent,meta=load_stage1_model_with_metadata(args.device);assert not meta['missing_keys'] and not meta['unexpected_keys']
    model=SpatialAttentionVGG(parent,cfg).to(args.device);probes=load_probes(out/'frozen_probes.npz');renderer=StimulusRenderer()
    profiles={'neutral':('neutral',160.),'broad':('spatial',160.),'narrow':('spatial',32.),'shifted':('shifted',32.),'global_matched':('global_matched',32.)}
    values={k:[] for k in profiles};mass=[]
    with torch.inference_mode():
        for start in range(0,len(rows),32):
            r=rows.iloc[start:start+32];images=torch.stack([render(renderer,x) for _,x in r.iterrows()]).to(args.device)
            prefix=model.encode_prefix(images);centers=torch.tensor(r[['xpos','ypos']].to_numpy(),device=args.device,dtype=torch.float32)
            batchdiag={}
            for profile,(control,width) in profiles.items():
                f,d=model.from_prefix(prefix,centers,torch.tensor([width],device=args.device),control=control)
                values[profile].append(project_features(f,probes));batchdiag[profile]=d
            err=(batchdiag['narrow']['delivered_mass']-batchdiag['global_matched']['delivered_mass']).abs()/batchdiag['narrow']['delivered_mass'].clamp_min(1e-20)
            assert float(err.max())<3e-6
            mass.append(dict(start=start,n=len(r),max_relative_activation_mass_error=float(err.max())))
            if start%256==0:print(f'spatial source counterfactuals {start+len(r)}/{len(rows)}',flush=True)
    arrays={k:np.concatenate(v) for k,v in values.items()};np.savez_compressed(folder/'full_image_evidence.npz',**arrays)
    scales=np.array([json.loads((out/'reference_scales.json').read_text())[k] for k in LAYER_NAMES],np.float32)
    measurements=[]
    for profile,ev in arrays.items():
        ev=(ev-ev.mean(-1,keepdims=True))/scales[None,:,None]
        for geo,ix in rows.groupby(['spacing_multiplier','xpos','ypos','stimulus_layout'],sort=False).groups.items():
            cell=ev[np.asarray(ix)].reshape(4,4,5,4)
            target=np.sqrt(cell.var(axis=0).mean(axis=(0,2)))
            flanker=np.sqrt(cell.var(axis=1).mean(axis=(0,2)))
            for j,layer in enumerate(LAYER_NAMES):
                margins=[cell[t,f,j,t]-cell[t,f,j,f] for t in range(4) for f in range(4) if t!=f]
                measurements.append(dict(profile=profile,spacing_multiplier=geo[0],xpos=geo[1],ypos=geo[2],layout=geo[3],layer=layer,
                    target_sensitivity=float(target[j]),flanker_sensitivity=float(flanker[j]),
                    target_flanker_sensitivity_ratio=float(target[j]/max(flanker[j],1e-12)),I_target_minus_flanker_score=float(np.mean(margins))))
    m=pd.DataFrame(measurements);m.to_csv(folder/'source_sensitivity_by_geometry.csv',index=False)
    summary=m.groupby(['profile','layer']).mean(numeric_only=True).reset_index()
    summary.to_csv(folder/'source_sensitivity_summary.csv',index=False)
    pd.DataFrame(mass).to_csv(folder/'activation_mass_match_audit.csv',index=False)
    s=summary[summary.layer.eq('final')].set_index('profile')
    checks={k:bool(s.loc['narrow','target_flanker_sensitivity_ratio']>s.loc[k,'target_flanker_sensitivity_ratio'] and
                   s.loc['narrow','I_target_minus_flanker_score']>s.loc[k,'I_target_minus_flanker_score']) for k in ['neutral','shifted','global_matched']}
    dump(folder/'complete.json',dict(n_images=len(rows),all_full_image_recomputations=True,activation_mass_control_pass=True,
        final_layer_relative_spatial_specificity_checks=checks,spatial_specificity_pass=all(checks.values()),
        location='supplied task position, not independently localized; target direction never passed to gate',
        script_sha256=sha(Path(__file__))))
    print(json.dumps(checks),flush=True)


if __name__=='__main__':main()
