import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/scripts'))
import numpy as np
from run_late_visual_acceleration import accelerated_schedule


def test_lva_preserves_early_schedule_and_accelerates_late_weights():
    cfg={'schedule':{'compression':.275,'late_shift_seconds':.04,'width_scale':.8}}
    base=accelerated_schedule(cfg,1,14).to_numpy();fast=accelerated_schedule(cfg,3,14).to_numpy()
    assert np.array_equal(base[:15],fast[:15])
    assert np.isfinite(fast).all() and np.allclose(fast.sum(1),1)
    assert not np.array_equal(base[30:],fast[30:])


def test_lva_keeps_canonical_five_layer_order():
    cfg={'schedule':{'compression':.475,'late_shift_seconds':-.04,'width_scale':.8}}
    s=accelerated_schedule(cfg,2,22)
    assert list(s.columns)==['conv3','conv4','conv5','pooled','final']
    assert s.shape==(80,5)
