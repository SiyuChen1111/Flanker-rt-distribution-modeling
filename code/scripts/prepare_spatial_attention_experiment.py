#!/usr/bin/env python3
"""Freeze SA1, recover original visual projections, and audit neutral replay."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from spatial_attention_ww import SpatialAttentionConfig, SpatialAttentionVGG, LAYER_NAMES, project_features
from build_full_age_group_vgg_evidence_cache import (
    extract_probe_training_features, fit_layer_probes, StimulusRenderer,
)
from cache_vgg_stage2_features import load_stage1_model_with_metadata, resolve_stage1_checkpoint
from analyze_layerwise_feature_probe import CentroidProbe, LayerwiseFeatureTap
from run_candidate_B_directional_initial_state import reference_scales

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/results/candidate_SA1_spatial_persistent_attention_20260909"
CORE = ROOT / "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000"
PILOT = ROOT / "artifacts/results/candidate_B_directional_initial_state_20260816/candidate_B_diagnostic_subset.csv"
PILOT_EVIDENCE = ROOT / "artifacts/results/candidate_C_L0_locus_screen_20260816/candidate_C_L0_regenerated_evidence_cache.npz"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


def save_probes(path, probes):
    np.savez_compressed(path,**{f"{name}_{field}":getattr(p,field+"_")
        for name,p in probes.items() for field in ["classes","mean","scale","coef"]})


def load_probes(path):
    probes={}
    with np.load(path) as z:
        for name in LAYER_NAMES[:-1]:
            p=CentroidProbe()
            for field in ["classes","mean","scale","coef"]:setattr(p,field+"_",z[f"{name}_{field}"])
            probes[name]=p
    return probes


def declare(out):
    cfg=SpatialAttentionConfig()
    immutable=[resolve_stage1_checkpoint(), ROOT/"configs/canonical_baseline_manifest.json",
        ROOT/"data/age_groups/20-29/train_data.csv", PILOT, PILOT_EVIDENCE,
        CORE/"evidence_cache/representative_subset_layerwise_evidence.npz",
        CORE/"manifests/representative_subset_trial_to_stimulus_mapping.csv",
        ROOT/"code/scripts/vgg_wongwang_lim.py", ROOT/"code/scripts/canonical_choice_rt.py",
        ROOT/"code/scripts/analyze_layerwise_feature_probe.py",
        ROOT/"code/scripts/build_full_age_group_vgg_evidence_cache.py",
        ROOT/"artifacts/results/all_age_groups_20260806/results/all_age_group_parameters.csv"]
    immutable += [ROOT/f"code/vam/{name}" for name in ["bkgrnd.png","bird0.png","bird1.png","bird2.png","bird3.png"]]
    dump(out/"frozen_inputs.json",{str(p.relative_to(ROOT)):sha(p) for p in immutable})
    protocol=dict(candidate="SA1",status="predeclared before candidate behavior",
        spatial_config=cfg.to_dict(),insertion="after VGG conv3_3 ReLU at features[15]",
        coordinate_system="original 640x480 display, top-left origin; no target direction in attention API",
        location_assumption="task target position supplied by layout metadata; separately audit image-based geometric localization before making autonomous-position claims",
        visual_weights="strict frozen checkpoint; reconstruct the original 2000-image-row centroid projections; no behavioral training or probe redesign",
        states=["fast_focus","slow_focus"],bad_probability=.5,rhos=[0,.5,.9],seeds=[2026091001,2026091002,2026091003,2026091004,2026091005],
        profiles=["neutral","fast","slow","fixed","shifted_fast","global_matched_fast"],
        controlled_images="all target/flanker directions; seven layouts; three positions and spacing checks; labels only for rendering/measurement",
        core="exact 10000 C0v2 representative trials for identity and discovery; never serially concatenated",
        serial="true chronological pilot first; extend to separate real continuous sessions/participants for validation if within-trial mechanism passes",
        neutral_identity="identical forward operations with unit spatial mask; original archived scores compared separately with numerical error recorded; choices/commitment must agree",
        temporal_grid="80 exact 10ms samples; no quantized-width or class-score interpolation substitute",
        mechanism="spatial specificity versus shifted center and actual-conv3-activation-mass-matched global control; no efficacy claim from overall gain",
        within_trial_gate="same fixed slower-focus condition versus faster focus must increase fast I errors, slow paired surviving-correct RT, delay precommit recovery, and reduce correction; retain positive CAF recovery and >=90% baseline pC_pre; no-commitment increase <=5pp; no first-two-sample pathology >5%",
        event_power="report changed choices and participant counts; fewer than 20 newly-created I errors in discovery is weak/sparse evidence, not robust support",
        serial_gate="both generic and current-I serial differences positive and greater than IID and matched same-segment shuffle in >=4/5 seeds; report participant uncertainty and lag1..5",
        promotion="held-out evaluation must improve preregistered primary mismatches without material loss of H2-H6; no total-score-only promotion; no claim of guaranteed superiority",
        stopping="failure recorded; no posthoc expansion of widths, rates, strength, state number or persistence. Fully implement and test the proposed architecture, but do not label failed mechanisms improved.")
    dump(out/"predeclared_protocol.json",protocol)
    return cfg


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output-dir",type=Path,default=OUT)
    ap.add_argument("--device",choices=["cpu","mps"],default="mps")
    ap.add_argument("--resume",action="store_true")
    args=ap.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    if (out/"preparation_complete.json").exists():raise FileExistsError("Preparation is already complete")
    if (out/"predeclared_protocol.json").exists():
        if not args.resume:raise FileExistsError("Use --resume only for an incomplete same-protocol run")
        cfg=SpatialAttentionConfig(**json.loads((out/"predeclared_protocol.json").read_text())["spatial_config"])
    else:cfg=declare(out)
    if not (out/"frozen_probes.npz").exists():
        print("Reconstructing original centroid projections on CPU (2000 fixed training rows)",flush=True)
        start=time.perf_counter()
        features,labels,meta=extract_probe_training_features(ROOT/"data/age_groups/20-29/train_data.csv",device="cpu",batch_size=32,max_rows=2000)
        assert not meta["missing_keys"] and not meta["unexpected_keys"]
        probes=fit_layer_probes(features,labels)
        save_probes(out/"frozen_probes.npz",probes)
        dump(out/"probe_reconstruction.json",dict(metadata=meta,seconds=time.perf_counter()-start,
             source="exact original stimulus-label centroid reconstruction, not a new trained readout",
             training_rows=2000,probe_hash=sha(out/"frozen_probes.npz")))
        print(f"Projections recovered in {time.perf_counter()-start:.1f}s",flush=True)
    probes=load_probes(out/"frozen_probes.npz")
    scales=reference_scales();dump(out/"reference_scales.json",scales)
    parent,meta=load_stage1_model_with_metadata(args.device)
    assert not meta["missing_keys"] and not meta["unexpected_keys"]
    model=SpatialAttentionVGG(parent,cfg).to(args.device)
    original=LayerwiseFeatureTap(parent).eval()
    renderer=StimulusRenderer()
    pilot=pd.read_csv(PILOT)
    archived=np.load(PILOT_EVIDENCE,allow_pickle=True)
    assert np.array_equal(archived["global_stimulus_key"].astype(str),pilot.global_stimulus_key.astype(str))
    audit=[]
    with torch.inference_mode():
        for start in range(0,len(pilot),32):
            p=pilot.iloc[start:start+32]
            images=torch.stack([renderer.render_tensor(row) for _,row in p.iterrows()]).to(args.device)
            centers=torch.tensor(p[["xpos","ypos"]].to_numpy(),device=args.device,dtype=torch.float32)
            features,_=model(images,centers,torch.tensor([160.],device=args.device),control="neutral")
            old=original.forward_layerwise(images)
            for key,val in features.items():
                old_key="final_logits" if key=="final" else key
                assert torch.equal(val,old[old_key]),f"Nonidentity neutral VGG at {key}"
            scores=project_features(features,probes)
            for j,name in enumerate(LAYER_NAMES):
                expected=archived[f"evidence_{name}"][start:start+len(p)]
                diff=scores[:,j]-expected
                centered_diff=(scores[:,j]-scores[:,j].mean(axis=1,keepdims=True))-(expected-expected.mean(axis=1,keepdims=True))
                audit.append(dict(start=start,n=len(p),layer=name,neutral_forward_bitwise_identity=True,
                                  max_absolute_score_error=float(abs(diff).max()),
                                  max_centered_normalized_error=float(abs(centered_diff/scales[name]).max())))
            if start==0: evidence=[]
            evidence.append(scores)
            if start%256==0:print(f"neutral replay {start+len(p)}/{len(pilot)}",flush=True)
    ev=np.concatenate(evidence)
    np.savez_compressed(out/"neutral_chronological_evidence.npz",evidence=ev,global_stimulus_key=pilot.global_stimulus_key.astype(str).to_numpy())
    pd.DataFrame(audit).to_csv(out/"neutral_visual_identity_audit.csv",index=False)
    # Save the exact manifest snapshot alongside the experiment.
    dump(out/"canonical_baseline_manifest.json",json.loads((ROOT/"configs/canonical_baseline_manifest.json").read_text()))
    frozen=json.loads((out/"frozen_inputs.json").read_text())
    assert all(sha(ROOT/p)==h for p,h in frozen.items())
    dump(out/"preparation_complete.json",dict(neutral_forward_bitwise_identity=True,n_trials=len(pilot),
        checkpoint_metadata=meta,device=args.device,torch_version=torch.__version__,frozen_inputs_unchanged=True,
        behavioral_identity_pending=True,max_normalized_evidence_difference=float(pd.DataFrame(audit).max_centered_normalized_error.max())))
    print("Visual reconstruction and neutral identity complete",flush=True)


if __name__=="__main__":main()
