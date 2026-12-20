from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "previous_error_visuals", ROOT / "code/scripts/plot_participant_previous_error_publication_figures.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_helper_tables_reconcile_completed_audit() -> None:
    data = MODULE.load_inputs(MODULE.DEFAULT_INPUT)
    tables = MODULE.build_helper_tables(data)
    participant = tables["figure2_participant_previous_error_effects"]
    summary = tables["figure5_summary_values"].iloc[0]
    assert len(participant) == 75
    assert participant.positive_effect.sum() == 73
    assert abs(summary.mean_previous_error_risk_difference - .040878) < 1e-5
    assert len(tables["figure3_previous_error_null_distribution"]) == 300


def test_model_improvements_use_positive_is_better_scale() -> None:
    tables = MODULE.build_helper_tables(MODULE.load_inputs(MODULE.DEFAULT_INPUT))
    models = tables["figure4_model_log_loss_improvement"].set_index("model")
    assert models.loc["M0_subject_baseline", "log_loss_improvement"] == 0
    assert models.loc["M3_subject_plus_history", "log_loss_improvement"] > models.loc["M1_subject_plus_rt", "log_loss_improvement"]
    assert models.loc["M3_subject_plus_history", "log_loss_improvement"] > models.loc["M2_subject_plus_stimulus", "log_loss_improvement"]
