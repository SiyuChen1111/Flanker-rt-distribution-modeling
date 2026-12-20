import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code/scripts'))
import numpy as np
import pandas as pd
from run_participant_latency_calibration import calibrate, predict, split_rows


def frame():
    return pd.DataFrame(dict(age_group=['20-29']*8,user_id=[1]*4+[2]*4,row_index=range(8),
        crossed=[True]*7+[False],human_rt=[.6,.7,.8,.9]*2,
        pred_rt=[.5,.6,.7,.8,.5,.6,.7,np.nan],decision_time=[.1]*8))


def test_validation_outcomes_cannot_change_calibration_or_predictions():
    f=frame(); train=np.array([True,False,True,False]*2)
    p=calibrate(f,train); a=predict(f,p)
    edited=f.copy();edited.loc[~train,'human_rt']=200
    other=calibrate(edited,train); b=predict(edited,other)
    pd.testing.assert_frame_equal(p,other)
    np.testing.assert_allclose(a.candidate_rt,b.candidate_rt,equal_nan=True)


def test_split_is_stable_and_does_not_read_rt():
    f=frame(); changed=f.iloc[::-1].copy();changed['human_rt']=0
    assert np.array_equal(split_rows(f),split_rows(changed)[::-1])


def test_unseen_person_zero_shift_and_censor_is_missing():
    f=frame(); p=calibrate(f,f.user_id.eq(1)); out=predict(f,p)
    unseen=out.user_id.eq(2)&out.crossed
    np.testing.assert_allclose(out.loc[unseen,'candidate_rt'],f.loc[unseen,'pred_rt'])
    assert np.isnan(out.candidate_rt.iloc[-1])


def test_shift_preserves_within_person_rt_differences():
    f=frame(); p=calibrate(f,np.ones(len(f),bool));out=predict(f,p)
    for _,g in out[out.crossed].groupby('user_id'):
        assert np.allclose(np.diff(g.candidate_rt),np.diff(g.pred_rt))
    assert not out.floor_active.any()
