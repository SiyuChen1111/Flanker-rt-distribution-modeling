import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/scripts'))
import numpy as np
import pytest
from competitive_recovery_ww import recovery_gate,apply_competitive_recovery,state_transition,mixed_evidence


def test_recovery_preserves_mean_and_leaves_congruent_trials():
    rng=np.random.default_rng(2);mu=rng.normal(size=(8,80,4)).astype('float32');t=np.array([0,1,2,3,0,1,2,3]);f=np.array([0,0,1,2,1,2,3,0]);s=np.ones(8)
    out=apply_competitive_recovery(mu,t,f,strength=.2,state=s,onset=20)
    assert np.allclose(out.mean(2),mu.mean(2),atol=2e-6)
    assert np.array_equal(out[0],mu[0])
    assert np.array_equal(out[3],mu[3]) is False
    assert np.array_equal(out[:,:20],mu[:,:20])


def test_gate_ramps_only_after_model_onset():
    g=recovery_gate(20,5,5);assert np.array_equal(g[:5],np.zeros(5));assert g[5]<g[6]<g[7]<g[8]<g[9];assert np.array_equal(g[10:],np.ones(10))


def test_state_is_stationary_and_prefix_causal():
    reset=np.zeros(1000,bool);reset[0]=True;s=state_transition(reset,rho=.9,bad_probability=.5,seed=4)
    short=state_transition(reset[:500],rho=.9,bad_probability=.5,seed=4);assert np.array_equal(s[:500],short);assert abs(s.mean()-.5)<.06
    alt=reset.copy();alt[500]=True;other=state_transition(alt,rho=.9,bad_probability=.5,seed=4);assert np.array_equal(s[:500],other[:500])


def test_mixed_evidence_does_not_accept_outcomes():
    mu=np.ones((4,20,4),np.float32);t=np.array([0,1,2,3]);f=np.array([1,2,3,0]);reset=np.array([True,False,False,False]);out,state=mixed_evidence(mu,t,f,reset,rho=.5,bad_probability=.5,seed=1,strength=.1,onset=4)
    assert out.shape==mu.shape and state.shape==(4,)


@pytest.mark.parametrize('bad',[-1,1.2])
def test_invalid_strength_rejected(bad):
    mu=np.zeros((1,10,4),np.float32)
    with pytest.raises(ValueError):apply_competitive_recovery(mu,np.array([0]),np.array([1]),strength=bad,state=np.ones(1),onset=2)
