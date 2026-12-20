from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from models.sdnet_flanker.stopping import CausalStopRule
from models.sdnet_flanker.behavior_metrics import lag_metrics


def test_causal_stop_uses_second_sustained_step():
    p = np.asarray([[.40, .30, .20, .10], [.41, .29, .20, .10], [.70, .10, .10, .10], [.71, .09, .10, .10]])
    k, winner = CausalStopRule(threshold=.2, k_min=3, sustained=2).commit(p)
    assert (k, winner) == (4, 0)


def test_no_crossing_is_censored():
    p = np.full((8, 4), .25)
    assert CausalStopRule(k_min=4, k_max=8).commit(p) == (None, None)


def test_lag_metrics_respects_segment_boundaries():
    f = pd.DataFrame({"user_id": ["u"] * 6, "repeat": [0] * 6,
                      "segment_key": ["a", "a", "a", "b", "b", "b"], "simulation_position": [0, 1, 2, 0, 1, 2],
                      "model_correct": [True, False, False, True, False, False], "committed": [True] * 6,
                      "pred_rt": [.3, .4, .5, .3, .4, .5]})
    out = lag_metrics(f)
    assert int(out.loc[out.lag == 1, "n_segments"].iloc[0]) == 2
