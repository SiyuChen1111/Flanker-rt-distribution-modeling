from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/scripts"))
SPEC = importlib.util.spec_from_file_location(
    "participant_audit", ROOT / "code/scripts/run_participant_level_congruent_error_structure_audit.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_beta_binomial_rates_shrink_extremes() -> None:
    rows = []
    for uid, (n, k) in enumerate([(100, 0), (100, 2), (100, 8), (100, 20)], start=1):
        rows.extend({"user_id": uid, "age_group": "20-29", "error": i < k} for i in range(n))
    rates, _ = MODULE.participant_rates(pd.DataFrame(rows))
    assert rates.shrunk_error_rate.between(0, 1).all()
    assert rates.loc[rates.n_congruent_errors.eq(0), "shrunk_error_rate"].iloc[0] > 0
    assert rates.loc[rates.n_congruent_errors.eq(20), "shrunk_error_rate"].iloc[0] < .20
    assert (rates.ci_low < rates.shrunk_error_rate).all()
    assert (rates.ci_high > rates.shrunk_error_rate).all()


def test_metrics_reward_better_probabilities_for_rare_events() -> None:
    y = np.array([0] * 98 + [1] * 2)
    flat = np.full(100, .02)
    better = flat.copy()
    better[-2:] = .20
    better[:-2] = (2 - .4) / 98
    assert MODULE.metric_row(y, better)["log_loss"] < MODULE.metric_row(y, flat)["log_loss"]
    assert MODULE.metric_row(y, better)["brier_score"] < MODULE.metric_row(y, flat)["brier_score"]


def test_simulation_statistics_detect_known_rt_structure() -> None:
    n = 1000
    df = pd.DataFrame({
        "user_id": np.repeat(["1", "2"], n // 2),
        "rt_percentile": np.tile((np.arange(n // 2) + .5) / (n // 2), 2),
        "rt_quintile": np.tile(np.repeat(np.arange(1, 6), n // 10), 2).astype(str),
        "previous_error": "False", "stimulus_layout": np.tile(np.arange(5), n // 5),
        "xpos": np.tile(np.arange(2), n // 2), "ypos": np.tile(np.arange(4), n // 4),
    })
    error = df.rt_percentile.lt(.1).to_numpy()
    stats = MODULE.simulation_statistics(df, error)
    assert stats["median_error_rt_percentile"] < .1
    assert stats["caf_fast_minus_slow_error_rate"] > 0
