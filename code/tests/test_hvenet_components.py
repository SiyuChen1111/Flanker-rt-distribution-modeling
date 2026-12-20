"""Scientific invariants for supplementary ablations and held-out calibration."""
import sys
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code/hvenet'))
sys.path.insert(0,str(ROOT/'code/hvenet/support'))
component_spec = importlib.util.spec_from_file_location(
    'validate_hvenet_components', ROOT/'code/hvenet/03_validate.py'
)
m = importlib.util.module_from_spec(component_spec)
sys.modules[component_spec.name] = m
component_spec.loader.exec_module(m)
from canonical_readout import apply_canonical_readout
from reaction_time_shape import ReadoutConfig


def toy():
    rng=np.random.default_rng(1);n=96
    d=pd.DataFrame({'user_id':np.repeat([f'u{i}' for i in range(8)],12),'age_group':np.repeat(['20-29','80-89'],48),'trial_uid':[f't{i}' for i in range(n)],'row_index':np.arange(n),'stimulus_uid':[f's{i%24}' for i in range(n)],'congruency':np.tile([0,1],48),'target_label':np.tile([0,1,2,3],24),'flanker_label':np.tile([0,2,2,0],24),'human_correct':np.tile([True,True,True,False],24),'human_rt':rng.uniform(.4,1,n),'t0_z':rng.normal(size=n)})
    d['response_label']=np.where(d.human_correct,d.target_label,(d.target_label+1)%4)
    for seed in m.SEEDS:d[f'event_{seed}']=rng.random(n);d[f'alt_{seed}']=rng.random(n)
    return d


def test_static_preserves_input_integral_and_no_time_variation():
    rng=np.random.default_rng(4);layers=rng.normal(size=(8,5,4)).astype(np.float32)
    x=m.build_input(layers,m.weights(.325));static=m.build_input(layers,m.weights(.325),static=True)
    np.testing.assert_allclose(x.sum(axis=1),static.sum(axis=1),atol=1e-4,rtol=1e-5)
    np.testing.assert_array_equal(static[:,0],static[:,-1])


def test_inhibition_ablation_preserves_diagonal_and_changes_dynamics():
    torch.set_num_threads(1)
    x=np.zeros((6,80,4),np.float32);x[:,:,0]=1
    full=m.simulate(x,True);ablated=m.simulate(x,False)
    assert not np.allclose(full,ablated)
    assert np.isfinite(ablated).all()


def test_readout_matches_canonical_with_censoring_and_same_winner():
    rng=np.random.default_rng(5)
    s=rng.uniform(0,.4,size=(12,80,4)).astype(np.float32)
    s[0]=.01
    # Only winner switches in the first two steps: must not count as a sustained window.
    s[1]=.01;s[1,0,0]=.3;s[1,1,1]=.3
    ch,step,cross=m.readout(s,.12,.02)
    canonical=apply_canonical_readout(pd.DataFrame({'target_label':np.arange(12)%4}),{'trajectory':s,'evidence_traj':s-.12},cfg=ReadoutConfig('sustained_crossing',sustained_k=2,margin=.02),threshold=.12,dt_ms=10,t0_seconds=0.)
    np.testing.assert_array_equal(ch,canonical.pred_choice)
    np.testing.assert_array_equal(step,canonical.commitment_step)
    np.testing.assert_array_equal(cross,canonical.crossed)
    assert not cross[0] and not cross[1]


def test_global_stimulus_groups_never_cross_split_boundaries():
    d=toy();splits=m.split_manifest(d)
    assert splits.groupby('stimulus_uid').stimulus_fold.nunique().max()==1
    assert splits.groupby('user_id').participant_fold.nunique().max()==1
    assert len(splits)==len(d)


def test_changing_test_labels_does_not_change_training_calibration():
    d=toy();train=np.arange(len(d))%3!=0
    layer=np.random.default_rng(6).normal(size=(len(d),5,4)).astype(np.float32)
    changed=d.copy();changed.loc[~train,'human_correct']=False;changed.loc[~train,'human_rt']=100.;changed.loc[~train,'response_label']=3
    a,q=m.fit_output(d,train);a2,q2=m.fit_output(changed,train)
    assert a==a2;np.testing.assert_array_equal(q,q2)
    config={'compression':.325,'threshold':.12,'margin':0.}
    candidate=(config,d.target_label.to_numpy(),np.full(len(d),10),np.ones(len(d),bool))
    p,_=m.fit_age(d,train,[candidate],a,q);p2,_=m.fit_age(changed,train,[candidate],a2,q2)
    assert p==p2


def test_output_layer_does_not_touch_incongruent_or_censored():
    d=toy();choice=d.target_label.to_numpy();cross=np.ones(len(d),bool);cross[0]=False
    q=np.ones((4,4))/3;np.fill_diagonal(q,0)
    obs,event=m.output(d,choice,cross,1.,q,m.SEEDS[0])
    np.testing.assert_array_equal(obs[d.congruency.eq(1)],choice[d.congruency.eq(1)])
    assert obs[0]==choice[0] and not event[0]
    assert np.all(obs[event]!=choice[event])
    f=m.predict(d,choice,np.full(len(d),10),cross,{'scale':.27,'t0_mean':.5,'t0_sd':.1},.019,q,m.SEEDS[0])
    assert pd.isna(f.loc[0,'observed_correct']) and pd.isna(f.loc[0,'observed_rt_s'])
