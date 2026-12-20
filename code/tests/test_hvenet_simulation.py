import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/hvenet"))

simulation_spec = importlib.util.spec_from_file_location(
    "simulate_hvenet", ROOT / "code/hvenet/02_simulate.py"
)
simulation_module = importlib.util.module_from_spec(simulation_spec)
sys.modules[simulation_spec.name] = simulation_module
simulation_spec.loader.exec_module(simulation_module)
apply_m1c = simulation_module.apply_m1c


def base_frame():
    return pd.DataFrame({
        "pred_choice":[0,1,2,3],"target_label":[0,0,2,0],"flanker_label":[0,1,2,1],
        "condition":["congruent","incongruent","congruent","incongruent"],"crossed":[True]*4,
        "user_id":[1]*4,"age_group":["20-29"]*4,"row_index":range(4),"commitment_step":[2,3,4,5],
        "decision_time":[.02,.03,.04,.05],"pred_rt":[.5,.6,.7,.8],"target_recovery_time":[np.nan,.1,np.nan,.2],
        "reversal_time":[np.nan]*4,
    })


def test_incongruent_rows_are_exactly_untouched():
    base=base_frame();out=apply_m1c(base,7,None,"M1-C-Uniform");i=base.condition.eq("incongruent")
    assert np.array_equal(out.loc[i,"observed_choice"],base.loc[i,"pred_choice"])
    assert not out.loc[i,"lapse_event"].any()
    assert np.array_equal(out.loc[i,"commitment_step"],base.loc[i,"commitment_step"])
    assert np.array_equal(out.loc[i,"observed_rt_s"],base.loc[i,"pred_rt"])


def test_congruent_lapse_never_changes_rt():
    base=base_frame();out=apply_m1c(base,9,None,"M1-C-Uniform")
    assert np.array_equal(out.observed_rt_s,base.pred_rt)
    assert np.array_equal(out.decision_rt_s,base.decision_time)
