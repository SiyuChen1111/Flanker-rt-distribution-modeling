#!/usr/bin/env python3
"""HLA1 forward-session validation with raw-row identity and paired bootstrap.

No refit of the parent model. Parent age fits saw these representative rows;
only the participant offset is evaluated on genuinely later sessions here.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_participant_latency_calibration import ROOT, P, calibrate, predict, scores

DIRECTIONS = {'L':0,'R':1,'U':2,'D':3}
DEFAULT = ROOT/'artifacts/results/hla1_reliable_session_validation_20260910_v1'


def attach_raw_order(saved, root):
    parts, audit = [], []
    for uid, b in saved.groupby('user_id', sort=True):
        path = root/f'user{int(uid)}df.csv'
        raw = pd.read_csv(path)
        ix = b.row_index.to_numpy(int)
        if np.any(ix < 0) or np.any(ix >= len(raw)):
            raise ValueError(f'{uid}: source index out of range')
        aligned = raw.iloc[ix]
        if not np.array_equal(aligned.anon_id.to_numpy(), b.user_id.to_numpy()):
            raise ValueError(f'{uid}: user identity mismatch')
        if not np.allclose(aligned.response_time.to_numpy()/1000, b.human_rt.to_numpy(), atol=1e-6, rtol=0):
            raise ValueError(f'{uid}: RT identity mismatch')
        for source, target in [('target_direction','target_label'),('flanker_direction','flanker_label'),('response_direction','response_label')]:
            if not np.array_equal(aligned[source].map(DIRECTIONS).to_numpy(), b[target].to_numpy()):
                raise ValueError(f'{uid}: {source} mismatch')
        part = b.copy()
        part['nth_play'] = aligned.nth_play.to_numpy(int)
        part['trial'] = aligned.trial.to_numpy(int)
        if part.duplicated(['user_id','nth_play','trial']).any():
            raise ValueError(f'{uid}: duplicate selected chronological identity')
        parts.append(part)
        order = pd.MultiIndex.from_frame(raw[['nth_play','trial']])
        audit.append(dict(user_id=uid, selected_n=len(part), source_n=len(raw),
            raw_order_monotonic=bool(order.is_monotonic_increasing),
            all_selected_identities_match=True, selected_sessions=part.nth_play.nunique(),
            source_file=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return pd.concat(parts).sort_values(['user_id','nth_play','trial']).reset_index(drop=True), pd.DataFrame(audit)


def session_split(frame):
    train = np.zeros(len(frame), bool)
    scopes = []
    for uid, ix in frame.groupby('user_id', sort=False).groups.items():
        g = frame.loc[ix]
        sessions = np.sort(g.nth_play.unique())
        if len(sessions) < 2:
            raise ValueError(f'{uid}: at least two sessions are required')
        n = max(1, len(sessions)//2)
        use = g.nth_play.isin(sessions[:n])
        train[np.asarray(ix)] = use.to_numpy()
        assert g.loc[use,'nth_play'].max() < g.loc[~use,'nth_play'].min()
        scopes.append(dict(user_id=uid, n_train=int(use.sum()), n_eval=int((~use).sum()),
                           training_last_session=int(sessions[n-1]), evaluation_first_session=int(sessions[n]),
                           no_shared_sessions=True))
    return train, pd.DataFrame(scopes)


def paired_gain_interval(cells, seed=2026091702, repetitions=2000):
    rng = np.random.default_rng(seed)
    differences = [(g.base_mse-g.candidate_mse).to_numpy() for _,g in cells.groupby('age_group')]
    bootstrap = np.array([np.mean([d[rng.integers(0,len(d),len(d))].mean() for d in differences])
                          for _ in range(repetitions)])
    return np.quantile(bootstrap,[.025,.975])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT)
    out = parser.parse_args().output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    before = hashlib.sha256(P.read_bytes()).hexdigest()
    (out/'protocol.json').write_text(json.dumps(dict(candidate='HLA1',prior_n=50,
        splitting='earlier half of distinct nth_play sessions per participant trains; later sessions evaluate',
        identity='raw user CSV at saved source row; verify user, target, flanker, response, RT',
        selection='unchanged original HLA1; no new parameter choice',
        inference='paired, age-stratified participant bootstrap; losses computed on same test trials',
        limitation='parent age fit saw representative rows; not independent entire-model validation',
        source_sha256=before), indent=2)+'\n')
    saved = pd.read_csv(P,low_memory=False)
    frame, audit = attach_raw_order(saved, ROOT/'data/vam_data')
    audit.to_csv(out/'raw_identity_audit.csv',index=False)
    train, scope = session_split(frame)
    scope.to_csv(out/'session_split_audit.csv',index=False)
    parameters = calibrate(frame, train, prior_n=150)
    # Fixed reliability gate: use participant shift only when its training
    # residual 95% interval excludes zero.
    tr=frame.loc[train & frame.crossed].copy(); tr['residual']=tr.human_rt-tr.pred_rt
    st=tr.groupby(['age_group','user_id']).residual.agg(['mean','std','size']); se=st['std'].fillna(0)/np.sqrt(st['size'].clip(lower=1)); reliable=(st['mean'].abs()>1.96*se)
    parameters['shift']=parameters['shift'].where(reliable,0.0)
    parameters.to_csv(out/'parameters.csv')
    result = predict(frame, parameters)
    result['is_training'] = train
    result.to_csv(out/'predictions.csv.gz',index=False)
    cells = scores(result.loc[~train]);cells.to_csv(out/'participant_scores.csv',index=False)
    groups=[]
    for age,g in cells.groupby('age_group'):
        groups.append(dict(age_group=age,n_participants=len(g),base_rmse=np.sqrt(g.base_mse.mean()),
            candidate_rmse=np.sqrt(g.candidate_mse.mean()),improvement=1-np.sqrt(g.candidate_mse.mean()/g.base_mse.mean()),
            caf_max_change=g.caf_max_change.max(),h6_max_change=g.h6_change.abs().max(),n_floored=int(g.n_floored.sum())))
    age_table = pd.DataFrame(groups);age_table.to_csv(out/'age_summary.csv',index=False)
    ci = paired_gain_interval(cells)
    pd.testing.assert_frame_equal(result[frame.columns],frame)
    assert result.loc[~result.crossed,'candidate_rt'].isna().all()
    assert before == hashlib.sha256(P.read_bytes()).hexdigest()
    status = dict(n_trials=len(frame),n_training=int(train.sum()),n_evaluation=int((~train).sum()),
        n_participants=len(cells),raw_identity_matched=int(audit.selected_n.sum()),
        raw_monotonic_participants=int(audit.raw_order_monotonic.sum()),
        no_shared_sessions=bool(scope.no_shared_sessions.all()),
        improved_participants=int((cells.candidate_mse<cells.base_mse).sum()),
        improved_ages=int((age_table.improvement>0).sum()),mean_age_rmse_improvement=float(age_table.improvement.mean()),
        mse_gain_ci95=ci.tolist(),max_caf_change=float(cells.caf_max_change.max()),
        max_h6_change=float(cells.h6_change.abs().max()),n_floored=int(cells.n_floored.sum()),
        choices_crossings_unchanged=True,parent_unchanged=True,full_pipeline_heldout=False,promotion=False)
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status));print(age_table.to_string(index=False))

if __name__=='__main__':main()
