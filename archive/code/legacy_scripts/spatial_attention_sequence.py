"""Autonomous persistent focusing state connected to the full visual model."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from spatial_attention_ww import persistent_attention_states
from run_spatial_attention_causal import causal_spatial_inference


def select_state_profiles(fast: pd.DataFrame, slow: pd.DataFrame, state: np.ndarray):
    """Exact reuse is valid because only the focusing state persists between trials.

    Both profiles must be full image -> frozen WW counterfactuals on identical
    trials, not alternative labels or scores generated from human responses.
    """
    if len(fast)!=len(slow) or len(state)!=len(fast):raise ValueError('Trial counts differ')
    if not np.isin(state,[0,1]).all():raise ValueError('Invalid focusing state')
    for key in ['analysis_group','row_index','user_id','target_label','flanker_label']:
        if not np.array_equal(fast[key],slow[key]):raise ValueError(f'Counterfactual alignment differs: {key}')
    result=fast.copy();bad=np.asarray(state)==1
    result.loc[bad,:]=slow.loc[bad,:].to_numpy()
    result['attention_state']=np.asarray(state,dtype=np.int8)
    return result


def infer_attention_sequence(model,probes,images,centers,base,cfg,scales,schedule,reset,
                             *,rho=.9,bad_probability=.5,seed=2026091001,batch_size=64):
    """Image-to-choice/RT sequence inference, for one frozen age parameter set.

    State generation accepts only reset boundaries and independent RNG draws.
    Neither current nor previous human outcomes determine a focusing rate.
    """
    if len(images)!=len(base) or len(reset)!=len(base):raise ValueError('Sequence lengths differ')
    state=persistent_attention_states(reset,rho=rho,bad_probability=bad_probability,seed=seed)
    frames=[]
    with torch.inference_mode():
        for label,rate in [(0,model.config.fast_rate_per_s),(1,model.config.slow_rate_per_s)]:
            ids=np.flatnonzero(state==label)
            for offset in range(0,len(ids),batch_size):
                ix=ids[offset:offset+batch_size];ti=torch.as_tensor(ix,device=images.device)
                f,_,_,_=causal_spatial_inference(model,probes,images[ti],centers[ti],base.iloc[ix].reset_index(drop=True),
                    cfg,scales,schedule,rate=rate,control='spatial')
                f['_sequence_index']=ix;f['attention_state']=label;frames.append(f)
    if not len(base):return base.copy(),state
    frame=pd.concat(frames).sort_values('_sequence_index').drop(columns='_sequence_index').reset_index(drop=True)
    assert np.array_equal(frame.attention_state,state)
    return frame,state
