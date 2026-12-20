import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/scripts"))
from run_candidate_SD1_persistent_target_recovery import (
    gate_weights, modulate, recovery_start, dynamics, readout, causal_check,
)


CFG = dict(threshold=.12, sustained_k=2, margin=0., min_decision_time_seconds=0.)


def test_only_target_stimulus_channel_changes_and_no_future_gate_effect():
    x = np.random.default_rng(42).normal(size=(3, 20, 4)).astype(np.float32)
    target = np.array([0, 2, 3])
    w = gate_weights(20, 8, "LATE_RECOVERY_GATE")
    assert np.array_equal(modulate(x, target, .3, 0., w), x)
    changed = modulate(x, target, .3, 1., w)
    assert np.array_equal(changed[:, :9], x[:, :9])
    for i, t in enumerate(target):
        assert np.array_equal(changed[i, :, np.arange(4) != t], x[i, :, np.arange(4) != t])
    assert np.allclose(changed[np.arange(3), -1, target], .7*x[np.arange(3), -1, target])


def test_matched_pulses_equal_area_and_duration_and_straddle_onset():
    early = gate_weights(30, 10, "EARLY_GATE")
    late = gate_weights(30, 10, "LATE_MATCHED_50MS")
    assert np.array_equal(early[early > 0], late[late > 0])
    assert np.count_nonzero(early) == np.count_nonzero(late) == 5
    assert early.sum() == late.sum()
    assert np.flatnonzero(early)[-1] < 10 < np.flatnonzero(late)[0]


def test_recovery_requires_prior_capture_and_three_positive_samples():
    signal = np.array([[1,1,1,1,1,1], [-1,1,-1,1,1,1], [-1,1,1,-1,1,1]])
    result = recovery_start(signal)
    assert np.isnan(result[0])
    assert result[1] == 3
    assert np.isnan(result[2])


def test_postcommit_recovery_cannot_count_as_correction():
    states = np.array([[[.1,.13,.08,.08],[.11,.14,.08,.08],
                        [.16,.12,.08,.08],[.17,.11,.08,.08],[.18,.10,.08,.08]]], np.float32)
    base = pd.DataFrame(dict(target_label=[0], flanker_label=[1], congruency=[1]))
    f = readout(base, states, CFG)
    f["pred_rt"] = f.decision_time + .4
    audited, _ = dynamics(f, states, 2)
    assert f.pred_choice.iloc[0] == 1 and f.commitment_step.iloc[0] == 1
    assert audited.recovery_step_full_counterfactual.iloc[0] == 2
    assert not audited.recovery_before_commitment.iloc[0]
    assert np.isnan(audited.recovery_time_s.iloc[0])
    assert causal_check(f, states, CFG)


def test_no_commitment_is_censored_not_observed_recovery():
    states = np.array([[[.08,.09,.06,.06],[.09,.08,.06,.06],
                        [.10,.07,.06,.06],[.11,.06,.06,.06]]], np.float32)
    base = pd.DataFrame(dict(target_label=[0], flanker_label=[1], congruency=[1]))
    f = readout(base, states, CFG)
    f["pred_rt"] = np.nan
    assert not f.crossed.iloc[0]
    assert causal_check(f, states, CFG)
    audited, _ = dynamics(f, states, 1)
    assert not audited.recovery_before_commitment.iloc[0]
    assert np.isnan(audited.recovery_time_s.iloc[0])


def test_latent_reset_and_lags_respect_sessions_and_missing_trials():
    from run_candidate_SD1_persistence import boundaries, ar_state, lag_pairs
    f = pd.DataFrame(dict(user_id=[1,1,1,1,2,2],nth_play=[0,0,0,1,1,1],trial=[1,2,4,1,1,2]))
    reset=boundaries(f)
    assert reset.tolist()==[True,False,True,True,True,False]
    z=ar_state(reset,np.arange(6,dtype=float),np.ones(6),.9)
    assert np.array_equal(z[reset],np.arange(6)[reset])
    now,prior=lag_pairs(reset,1)
    assert list(zip(now,prior))==[(1,0),(5,4)]
    assert len(lag_pairs(reset,2)[0])==0


def test_sparse_serial_cell_is_not_zero():
    from run_candidate_SD1_persistence import serial_metric
    f=pd.DataFrame(dict(crossed=[True]*8,model_correct=[True]*8,congruency=[0]*8))
    result=serial_metric(f,np.arange(8)==0)
    assert not result['estimable']
    assert np.isnan(result['delta'])
