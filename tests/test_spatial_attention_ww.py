"""Causality, spatial specificity and exact neutral reduction of SA1."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/scripts'))
import numpy as np
import pytest
import torch
from torch import nn
from spatial_attention_ww import (SpatialAttentionConfig, SpatialAttentionVGG, spatial_gate,
    persistent_attention_states, sequence_boundaries, shuffle_states_within_sequences, assemble_ww_input)
from analyze_layerwise_feature_probe import LayerwiseFeatureTap
from run_natural_layer_to_time_var_ww_diagnostic import build_mu_schedule
import pandas as pd


def toy_model():
    torch.manual_seed(12)
    model=nn.Module()
    model.features=nn.Sequential(*[nn.Conv2d(3,3,1) if i in [0,17,24] else nn.ReLU() for i in range(31)])
    model.avgpool=nn.AdaptiveAvgPool2d(1)
    model.classifier=nn.Sequential(nn.Linear(3,8),nn.ReLU(),nn.Dropout(.5),nn.Linear(8,4))
    return model.eval()


def test_neutral_exact_and_weights_frozen():
    parent=toy_model();model=SpatialAttentionVGG(parent)
    x=torch.rand(6,3,16,16)
    with torch.no_grad():
        actual,_=model(x,torch.tensor([[320.,240.]]*6),torch.tensor([32.]),control='neutral')
        expected=LayerwiseFeatureTap(parent).forward_layerwise(x)
    for k,v in actual.items():assert torch.equal(v,expected['final_logits' if k=='final' else k])
    model.train();assert not model.training
    assert all(not m.training for m in model.modules())
    assert all(not p.requires_grad for p in model.parameters())


def test_narrowing_concentrates_weight_at_target_and_shift_preserves_values():
    cfg=SpatialAttentionConfig();xy=torch.tensor([[320.,240.],[180.,180.]])
    broad=spatial_gate(xy,torch.tensor([160.]),32,32,cfg)
    narrow=spatial_gate(xy,torch.tensor([32.]),32,32,cfg)
    shifted=spatial_gate(xy,torch.tensor([32.]),32,32,cfg,control='shifted')
    assert torch.allclose(narrow.mean((1,2,3)),torch.ones(2))
    assert (narrow.amax((1,2,3))>broad.amax((1,2,3))).all()
    assert torch.equal(narrow.flatten(1).sort().values,shifted.flatten(1).sort().values)
    assert np.all(np.diff(cfg.widths(cfg.fast_rate_per_s))<0)
    assert np.all(cfg.widths(cfg.fast_rate_per_s)[1:]<cfg.widths(cfg.slow_rate_per_s)[1:])


def test_activation_mass_control_does_not_change_spatial_pattern():
    model=SpatialAttentionVGG(toy_model());prefix=torch.rand(3,3,16,16)
    xy=torch.tensor([[320.,240.],[180.,150.],[450.,300.]])
    with torch.no_grad():
        _,sp=model.from_prefix(prefix,xy,torch.tensor([32.]))
        _,gl=model.from_prefix(prefix,xy,torch.tensor([32.]),control='global_matched')
    assert torch.allclose(sp['delivered_mass'],gl['delivered_mass'],rtol=2e-6)
    assert torch.equal(sp['spatial_mass'],gl['spatial_mass'])


def test_zero_strength_reduces_to_unit_mask():
    mask=spatial_gate(torch.tensor([[300.,200.]]),torch.tensor([1.]),16,16,SpatialAttentionConfig(strength=0))
    assert torch.equal(mask,torch.ones_like(mask))


def test_boundaries_reset_at_session_person_or_gap():
    actual=sequence_boundaries(['a','a','a','a','b','b'],[0,0,0,1,1,1],[0,1,3,4,5,6])
    assert actual.tolist()==[True,False,True,True,True,False]


def test_future_rows_do_not_change_latent_prefix_and_resets_ignore_past():
    reset=np.zeros(100,bool);reset[[0,40]]=True
    for rho in [0,.5,.9]:
        s=persistent_attention_states(reset,rho=rho,bad_probability=.5,seed=5)
        short=persistent_attention_states(reset[:60],rho=rho,bad_probability=.5,seed=5)
        assert np.array_equal(s[:60],short)
        changed=reset.copy();changed[:40]=True
        other=persistent_attention_states(changed,rho=rho,bad_probability=.5,seed=5)
        assert np.array_equal(s[40:],other[40:])


def test_stationary_occupancy_and_theoretical_autocorrelation():
    reset=np.zeros(100000,bool);reset[0]=True
    for rho in [0,.5,.9]:
        s=persistent_attention_states(reset,rho=rho,bad_probability=.5,seed=5)
        assert abs(s.mean()-.5)<.015
        for lag in [1,2,5]:assert abs(np.corrcoef(s[lag:],s[:-lag])[0,1]-rho**lag)<.025


def test_shuffle_exact_within_each_true_segment():
    reset=np.zeros(90,bool);reset[[0,30,60]]=True
    s=persistent_attention_states(reset,rho=.9,bad_probability=.5,seed=5)
    shuffled=shuffle_states_within_sequences(s,reset,seed=6)
    for a,b in [(0,30),(30,60),(60,90)]:assert np.array_equal(np.sort(s[a:b]),np.sort(shuffled[a:b]))
    assert not np.array_equal(s,shuffled)


def test_frozen_evidence_assembly_matches_parent_bitwise():
    rng=np.random.default_rng(4);ev=rng.normal(size=(13,5,4)).astype('float32')
    scales=np.array([.7,2,3,4,.4],dtype='float32');schedule=rng.uniform(size=(80,5)).astype('float32')
    names=['conv3','conv4','conv5','pooled','final']
    normalized={k:(ev[:,i]-ev[:,i].mean(1,keepdims=True))/scales[i] for i,k in enumerate(names)}
    expected=build_mu_schedule(normalized,pd.DataFrame(schedule,columns=names),.8).numpy()
    assert np.array_equal(assemble_ww_input(ev,scales,schedule,.8),expected)
    dynamic=np.repeat(ev[:,None],80,axis=1)
    assert np.array_equal(assemble_ww_input(dynamic,scales,schedule,.8),expected)


@pytest.mark.parametrize('kwargs',[{'strength':-1},{'final_width_px':0},{'fast_rate_per_s':1},{'steps':1}])
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):SpatialAttentionConfig(**kwargs)
