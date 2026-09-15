"""Regression checks for previously incorrect reporting and sequence handling."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/scripts'))
from plot_model_evaluation_standard import quantile_rows,adjacent_pairs,prepare,lag_table
from run_evidence_mechanism_screen import recovery_features,gate_candidate,participant_metrics
from reassess_human_history_sources import segmentize,history_pairs,design


def test_recovery_cannot_use_future_or_one_positive_sample():
    g=np.array([[-1,1,-1,1,1],[-1,1,1,-1,-1],[-1,1,-1,-1,-1],[1,1,1,1,1]],float)
    f=recovery_features(g,np.array([2,2,4,4]))
    assert f['recovered'].tolist()==[False,True,False,False]
    assert np.isnan(f['recovery_raw_s'][0]) and f['recovery_raw_s'][1]==.02


def test_censoring_does_not_remove_human_trial(tmp_path):
    p=tmp_path/'trials.csv'
    pd.DataFrame({'user_id':['1']*3,'age_group':['20-29']*3,'nth_play':[1]*3,'trial':[1,2,3],'crossed':['True','False','True'],'pred_rt':[.4,.79,.6],'model_correct':[1,1,0],'human_rt':[.5,.6,.7],'human_correct':[1,0,1],'congruency':[1]*3}).to_csv(p,index=False)
    d=prepare(p,False)
    assert len(d)==3 and d.human_correct.eq(0).sum()==1
    assert np.isnan(d.pred_rt.iloc[1]) and np.isnan(d.model_correct.iloc[1])
    assert len(adjacent_pairs(d,'model_correct'))==0
    assert len(adjacent_pairs(d,'model_correct',2))==0
    assert len(adjacent_pairs(d,'human_correct'))==2
    assert len(adjacent_pairs(d,'human_correct',2))==1


def test_lag_must_not_cross_gap_or_session():
    d=pd.DataFrame({'user_id':['a']*6,'nth_play':[1,1,1,1,2,2],'trial':[1,2,4,5,1,2],'congruency':[1]*6,'human_correct':[1,0,1,0,1,0]})
    assert len(adjacent_pairs(d,'human_correct'))==3
    assert len(adjacent_pairs(d,'human_correct',2))==0


def test_caf_is_per_subject_and_uses_physical_rt():
    d=pd.DataFrame({'user_id':['a']*5+['b']*10,'rt':list(np.arange(1,6))+list(np.arange(1,11)),'correct':[0,1,1,1,1]+[1]*10})
    q=quantile_rows(d,'rt','correct')
    assert q[q.bin.eq(1)].accuracy.mean()==.5
    assert q.n.sum()==len(d) and q.errors.sum()==1
    assert q[q.bin.eq(1)].rt.mean()==1.25


def test_zero_errors_remain_undefined_not_failing():
    n=20
    d=pd.DataFrame({'split':['discovery']*n+['validation']*n,'user_id':list(map(str,range(n)))*2})
    for metric in ['inc_caf_rmse','inc_error_correct_s_ae','model_inc_caf1','model_inc_caf5','model_inc_error_correct_s','inc_quantile_mae','con_quantile_mae','inc_tail_ae','con_tail_ae','inc_shape_ae','con_shape_ae','inc_error_ae','con_error_ae','state_capture_rate','state_recovery_rate','crossing_rate']:d[metric]=.1
    d['inc_error_correct_s_ae']=np.nan;d['model_inc_error_correct_s']=np.nan
    assert all(r['status']=='not_evaluable' and r['passed'] is None for r in gate_candidate(d,d))


def history_toy():
    n=12
    return pd.DataFrame({'nth_play':[1]*6+[2]*6,'trial':list(range(1,7))*2,'target':np.arange(n)%4,'flanker':(np.arange(n)+1)%4,'choice':(np.arange(n)+2)%4,'error':[1]*n,'rt':[.5]*n,'congruency':[1]*n,'layout':[1]*n,'x':[10]*n,'y':[20]*n,'is_training':[True]*6+[False]*6})


def test_shuffle_preserves_segments_and_number_of_history_pairs():
    d=segmentize(history_toy());p=history_pairs(d,shuffle=True)
    assert len(p)==10
    assert p.groupby('segment').nth_play.nunique().eq(1).all()
    assert p.groupby('segment').is_training.nunique().eq(1).all()


def test_joint_predictors_do_not_use_current_outcome_or_rt():
    d=history_pairs(segmentize(history_toy()));a,blocks=design(d)
    d['error']=1-d.error;d['rt']*=2;d['choice']=(d.choice+1)%4
    b,_=design(d)
    pd.testing.assert_frame_equal(a,b)
    assert set(blocks)=={'choice','condition','outcome'}
    assert 'error_previous_condition' in blocks['condition']
    assert 'error_previous_condition' in blocks['outcome']
