import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code/scripts'))
import numpy as np
import pandas as pd
import pytest
from nondecision_tail import sample_delay, apply_delay


def test_population_moments_and_prefix():
    delay, raw = sample_delay(200000, .6, .12, .5, 7)
    assert abs(raw.mean()-.6) < .001
    assert abs(raw.var()-.12**2) < .0002
    skew = np.mean(((raw-raw.mean())/raw.std())**3)
    assert abs(skew-2*.5**3) < .035
    assert np.array_equal(delay[:80], sample_delay(80, .6, .12, .5, 7)[0])


def test_floor_is_recorded_and_moments_are_only_prefloor():
    delay, raw = sample_delay(1000, .05, .2, .5, 8)
    assert (delay >= .05).all()
    assert (raw < .05).any()
    assert delay.mean() > raw.mean()


def test_calibrated_time_not_scaled_twice_and_censor_kept():
    f = pd.DataFrame(dict(decision_time=[.027, .2133], raw_decision_time=[.1, .79],
                         decision_time_scale=[.27, .27], crossed=[True, False],
                         pred_choice=[1, 2], model_correct=[True, False]))
    out = apply_delay(f, [.5, .5])
    assert out.pred_rt.iloc[0] == pytest.approx(.527)
    assert np.isnan(out.pred_rt.iloc[1])
    pd.testing.assert_frame_equal(out[f.columns], f)
    f.loc[0, 'decision_time'] = .1
    with pytest.raises(ValueError):
        apply_delay(f, [.5, .5])
