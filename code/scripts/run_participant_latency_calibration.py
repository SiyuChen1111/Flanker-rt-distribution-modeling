#!/usr/bin/env python3
"""HLA1 diagnostic: training-only shrunk participant latency intercept.

The parent age calibration already saw these rows. This split isolates the NEW
intercept calibration only; it is not independent full-pipeline validation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from project_paths import PROJECT_ROOT as ROOT

P = ROOT/'artifacts/results/c0v2_causal_commitment_baseline_20260813_v2/c0v2_all_age_trial_level_predictions.csv'
OUT = ROOT/'artifacts/results/hla1_participant_latency_20260910_v1'
AGES = ['20-29','30-39','40-49','50-59','60-69','70-79','80-89']


def split_rows(frame):
    # Outcome-independent assignment, stable under file reorder.
    keys = frame.age_group.astype(str)+'|'+frame.user_id.astype(str)+'|'+frame.row_index.astype(str)
    if keys.duplicated().any():
        raise ValueError('duplicate trial identity')
    return np.array([int(hashlib.sha256(('HLA1-fixed-split|'+k).encode()).hexdigest()[:8],16) % 2 == 0 for k in keys])


def calibrate(frame, train, prior_n=50):
    z = frame.loc[train & frame.crossed].copy()
    z['residual'] = z.human_rt-z.pred_rt
    stats = z.groupby(['age_group','user_id']).residual.agg(n='size', residual_mean='mean')
    stats['shift'] = stats.residual_mean*stats.n/(stats.n+prior_n)
    return stats


def predict(frame, parameters):
    keys = pd.MultiIndex.from_frame(frame[['age_group','user_id']])
    shift = parameters['shift'].reindex(keys).fillna(0).to_numpy()
    t0 = frame.pred_rt.to_numpy()-frame.decision_time.to_numpy()
    changed_t0 = np.maximum(.05, t0+shift)
    f = frame.copy()
    f['candidate_rt'] = np.where(frame.crossed, frame.decision_time+changed_t0, np.nan)
    f['latency_shift'] = shift
    f['floor_active'] = frame.crossed & (t0+shift < .05)
    return f


def scores(f):
    rows=[]
    for (age,uid), p in f.groupby(['age_group','user_id']):
        qbase=[]; qnew=[]; oldcaf=[]; newcaf=[]; h6=[]; cond=[]
        for con in [0,1]:
            h = p[p.congruency.eq(con)]
            m = h[h.crossed]
            if len(m)<10:
                continue
            hq = np.quantile(h.human_rt,np.linspace(.1,.9,9))
            qbase.extend((np.quantile(m.pred_rt,np.linspace(.1,.9,9))-hq)**2)
            qnew.extend((np.quantile(m.candidate_rt,np.linspace(.1,.9,9))-hq)**2)
            mc=m[m.model_correct]
            cond.append((con, mc.pred_rt.mean(), mc.candidate_rt.mean()))
            if con==1:
                ordered_h=h.sort_values(['human_rt','row_index'],kind='stable')
                hc=np.array([ordered_h.iloc[ix].human_correct.mean() for ix in np.array_split(np.arange(len(h)),5)])
                curves=[]
                for name in ['pred_rt','candidate_rt']:
                    order=m.sort_values([name,'row_index'],kind='stable')
                    curves.append(np.array([order.iloc[ix].model_correct.mean() for ix in np.array_split(np.arange(len(m)),5)]))
                oldcaf=curves[0];newcaf=curves[1]
                if m.model_correct.any() and (~m.model_correct).any():
                    for name in ['pred_rt','candidate_rt']:
                        h6.append(m.loc[~m.model_correct,name].mean()-m.loc[m.model_correct,name].mean())
        if qbase:
            rows.append(dict(age_group=age,user_id=uid,n=len(p),base_mse=np.mean(qbase),candidate_mse=np.mean(qnew),
                             caf_max_change=float(np.max(abs(np.asarray(oldcaf)-newcaf))) if len(oldcaf) else np.nan,
                             h6_change=h6[1]-h6[0] if h6 else np.nan,
                             n_floored=int(p.floor_active.sum())))
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    out=parser.parse_args().output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    source_hash=hashlib.sha256(P.read_bytes()).hexdigest()
    protocol=dict(candidate='HLA1',prior_effective_trials=50,train_fraction=.5,
        split='stable sha256 of age/user/row; all assignments fixed before residual access',
        intervention='one participant nondecision mean intercept, shrunk toward frozen age mean; floor .05s',
        calibration='training human RT minus frozen predicted RT; no validation outcomes',
        evaluation='unused-by-intercept half of each participant; parent age fit used all these rows',
        new_full_pipeline_heldout=False,serial_claim=False,
        gate='positive equal-participant RT MSE improvement with participant bootstrap lower bound >0; preserve choices, crossings; report CAF/H6/floor effects',
        no_grid_expansion=True,source_sha256=source_hash)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    f=pd.read_csv(P,low_memory=False)
    assert np.allclose(f.decision_time, f.raw_decision_time*f.decision_time_scale)
    train=split_rows(f)
    params=calibrate(f,train)
    params.to_csv(out/'parameters.csv')
    predictions=predict(f,params)
    predictions['is_training']=train
    predictions.to_csv(out/'trial_predictions.csv.gz',index=False)
    tab=scores(predictions.loc[~train]);tab.to_csv(out/'participant_scores.csv',index=False)
    summaries=[]
    for age,g in tab.groupby('age_group'):
        summaries.append(dict(age_group=age,n_participants=len(g),base_rmse=np.sqrt(g.base_mse.mean()),
            candidate_rmse=np.sqrt(g.candidate_mse.mean()),improvement=1-np.sqrt(g.candidate_mse.mean()/g.base_mse.mean()),
            max_caf_change=g.caf_max_change.max(),max_h6_change=g.h6_change.abs().max(),floored=g.n_floored.sum()))
    age=pd.DataFrame(summaries);age.to_csv(out/'age_summary.csv',index=False)
    # Stratified participant bootstrap; participants, not trials, are units.
    rng=np.random.default_rng(2026091601);draws=[]
    for _ in range(2000):
        diffs=[]
        for a,g in tab.groupby('age_group'):
            ix=rng.integers(0,len(g),len(g))
            diffs.append((g.base_mse-g.candidate_mse).to_numpy()[ix].mean())
        draws.append(np.mean(diffs))
    interval=np.quantile(draws,[.025,.975])
    assert hashlib.sha256(P.read_bytes()).hexdigest()==source_hash
    assert not predictions.loc[~f.crossed,'candidate_rt'].notna().any()
    untouched=[c for c in f.columns if c not in ['pred_rt']]
    pd.testing.assert_frame_equal(predictions[untouched],f[untouched])
    status=dict(n_trials=len(f),n_training=int(train.sum()),n_evaluation=int((~train).sum()),n_participants=len(tab),
                improved_ages=int((age.improvement>0).sum()),mean_age_rmse_improvement=float(age.improvement.mean()),
                mse_gain_ci95=interval.tolist(),new_intercept_split_pass=bool(interval[0]>0),
                max_caf_change=float(tab.caf_max_change.max()),max_h6_change=float(tab.h6_change.abs().max()),
                evaluation_floored=int(tab.n_floored.sum()),baseline_unchanged=True,
                full_pipeline_heldout=False,serial_dependence_established=False,promotion=False)
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status));print(age.to_string(index=False))

if __name__=='__main__':main()
