from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code/scripts"))

from run_candidate_C_L0_locus_screen import (L1_GRID,L2_GRID,L3_GRID,L4_GRID,L5_GRID,SEEDS,generate_streams,internal_noise,predeclared_payload,readout_batch,ww_batch)


def test_grids_and_seeds_are_frozen_and_small():
    assert len(SEEDS)==5
    assert tuple(map(len,[L1_GRID,L2_GRID,L3_GRID,L4_GRID,L5_GRID]))==(3,3,3,3,5)
    params=pd.DataFrame({"age_group":["20-29"],"threshold":[.12]})
    payload=predeclared_payload(params)
    assert payload["declared_before_behavioral_evaluation"] is True
    assert payload["H3_guardrail_inherited_exactly_from_candidate_B"]["fastest_bin_accuracy_change_min"]==-.05


def test_random_streams_are_reproducible_and_channel_centered():
    a,_=generate_streams(8);b,_=generate_streams(8)
    assert np.array_equal(a[SEEDS[0]]["parameter_xi"],b[SEEDS[0]]["parameter_xi"])
    noise=internal_noise(a[SEEDS[0]]["decision_epsilon"],.005)
    assert np.max(np.abs(noise.sum(axis=2)))<1e-12


def test_batch_baseline_is_deterministic_and_readable():
    evidence=np.zeros((6,80,4),dtype=float)
    t1,_=ww_batch(evidence);t2,_=ww_batch(evidence)
    assert np.array_equal(t1,t2)
    r=readout_batch(t1,np.full(6,.12),np.zeros(6))
    assert r["choice"].shape==(6,)
    assert np.all((r["commitment_step"]>=0)&(r["commitment_step"]<80))


def test_execution_alternative_never_equals_intended():
    intended=np.arange(100)%4
    u=np.linspace(0,.999,100)
    alt=1+np.floor(3*u).astype(int)
    observed=(intended+alt)%4
    assert np.all(observed!=intended)
