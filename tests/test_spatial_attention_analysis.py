"""Regression checks for counterfactual alignment and raw result separation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/scripts'))
import json
import numpy as np
import pandas as pd
import pytest
from spatial_attention_sequence import select_state_profiles
from assess_spatial_attention_model import load_profiles,caf_audit
from run_candidate_SD1_persistent_target_recovery import caf_table


def rows():
    return pd.DataFrame(dict(analysis_group=['young_20_29']*10,row_index=range(10),user_id=['a']*10,
        target_label=[0]*10,flanker_label=[1]*10,pred_choice=[0]*10,model_correct=[True]*10,
        congruency=[1]*10,crossed=[True]*10,computed_steps=[8]*10,commitment_step=[3]*10,
        decision_time=[.03]*10,pred_rt=np.arange(10)/10+.2))


def test_cached_counterfactual_reuse_is_trial_aligned():
    fast=rows();slow=rows();slow['pred_choice']=1;slow['model_correct']=False
    state=np.arange(10)%2
    result=select_state_profiles(fast,slow,state)
    assert np.array_equal(result.pred_choice,state)
    assert np.array_equal(result.model_correct,state==0)
    with pytest.raises(ValueError):select_state_profiles(fast,slow.iloc[::-1],state)


def test_fast_profile_cannot_absorb_other_controls(tmp_path):
    profiles=['fast','shifted_fast','global_matched_fast']
    (tmp_path/'predeclared_protocol.json').write_text(json.dumps({'profiles':profiles}))
    folder=tmp_path/'core_causal';folder.mkdir()
    (folder/'young_20_29_stimuli.csv').write_text('unused\n')
    for i,name in enumerate(profiles):
        f=rows();f['profile']=name;f['pred_choice']=i
        path=folder/f'young_20_29_{name}_000000.csv';f.to_csv(path,index=False)
        states=np.full((10,80,4),np.nan,np.float32);states[:,:8]=.1
        np.savez(path.with_suffix('.npz'),states=states,computed_steps=f.computed_steps.to_numpy())
    frames,_=load_profiles(tmp_path,'core',require_complete=False)
    for i,name in enumerate(profiles):
        assert len(frames[name])==10
        assert (frames[name].pred_choice==i).all()


def test_caf_audit_detects_wrong_RT_coordinates_and_excludes_censoring():
    f=rows();f.loc[0,['crossed','model_correct']]=False;f.loc[0,'pred_rt']=np.nan
    caf=caf_table(f,'test',0,0)
    assert caf.n.sum()==9 and caf_audit(f,caf)==5
    wrong=caf.copy();wrong.loc[0,'rt_s']=0.
    with pytest.raises(AssertionError):caf_audit(f,wrong)
