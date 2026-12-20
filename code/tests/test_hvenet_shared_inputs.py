import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/hvenet"))
sys.path.insert(0, str(ROOT / "code/hvenet/support"))

baseline_spec = importlib.util.spec_from_file_location(
    "run_output_lapse_validation", ROOT / "code/hvenet/01_baseline.py"
)
baseline_module = importlib.util.module_from_spec(baseline_spec)
sys.modules[baseline_spec.name] = baseline_module
baseline_spec.loader.exec_module(baseline_module)
apply_lapse = baseline_module.apply_lapse
source_summary = baseline_module.source_summary


def tiny_base():
    return pd.DataFrame({
        "pred_choice": [0, 1, 2, 3], "target_label": [0, 0, 2, 0], "flanker_label": [0, 1, 2, 1],
        "crossed": [True] * 4, "user_id": [1] * 4, "age_group": ["20-29"] * 4, "row_index": range(4),
        "condition": ["congruent", "incongruent", "congruent", "incongruent"], "commitment_step": [2, 3, 4, 5],
        "decision_time": [.02, .03, .04, .05], "pred_rt": [.5, .6, .7, .8],
        "target_recovery_time": [np.nan, .1, np.nan, .2], "reversal_time": [np.nan] * 4,
    })


def test_lapse_changes_only_output_fields():
    base = tiny_base(); out = apply_lapse(base, 1.0, 7, "Lapse-Uniform")
    assert out.lapse_event.all()
    assert (out.observed_choice != out.intended_choice).all()
    assert np.array_equal(out.commitment_step, base.commitment_step)
    assert np.array_equal(out.decision_rt_s, base.decision_time)
    assert np.array_equal(out.observed_rt_s, base.pred_rt)


def test_error_source_accounting_reconciles_observed_errors():
    out = apply_lapse(tiny_base(), 1.0, 9, "Lapse-Uniform")
    summary = source_summary(out)
    for scope in ["overall", "congruent", "incongruent"]:
        q = summary[(summary.scope == scope) & (summary.error_source != "LAPSE_CORRECTED_INTERNAL_ERROR")]
        assert q["count"].sum() == q.observed_error_count.iloc[0]
