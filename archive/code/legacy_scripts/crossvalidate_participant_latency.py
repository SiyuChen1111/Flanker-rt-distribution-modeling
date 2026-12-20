"""Complementary two-fold HLA1 validation; fixed prior, no parameter search."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_participant_latency_calibration import P, ROOT, split_rows, calibrate, predict, scores


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'artifacts/results/model/rt/latency/cross_validation')
    out=parser.parse_args().output_dir;out.mkdir(parents=True,exist_ok=False)
    before=hashlib.sha256(P.read_bytes()).hexdigest()
    (out/'protocol.json').write_text(json.dumps(dict(prior_n=50,folds=2,
        assignment='original outcome-independent hash split and its complement',
        analysis='each row predicted once from opposite half of its participant; not a future-session test',
        parent_overlap='parent age parameters previously fit on all representative rows',
        purpose='diagnostic replication of new participant intercept only; no independent full-pipeline claim',
        source_sha256=before),indent=2)+'\n')
    f=pd.read_csv(P,low_memory=False);split=split_rows(f);parts=[];fold_rows=[]
    for fold,train in enumerate([split,~split]):
        params=calibrate(f,train)
        params.to_csv(out/f'parameters_fold{fold}.csv')
        p=predict(f.loc[~train].copy(),params);p['fold']=fold
        parts.append(p)
        s=scores(p);s['fold']=fold;fold_rows.append(s)
    pd.concat(parts).sort_index().to_csv(out/'crossfit_predictions.csv.gz',index=False)
    cells=pd.concat(fold_rows,ignore_index=True);cells.to_csv(out/'participant_fold_scores.csv',index=False)
    # Average fold losses per person; unequal trial counts cannot dominate.
    people=cells.groupby(['age_group','user_id']).agg(base_mse=('base_mse','mean'),candidate_mse=('candidate_mse','mean'),
        caf_change=('caf_max_change','max'),h6_change=('h6_change',lambda x:abs(x).max()),floor_count=('n_floored','sum')).reset_index()
    people.to_csv(out/'participant_summary.csv',index=False)
    age=people.groupby('age_group')[['base_mse','candidate_mse']].mean()
    age['rmse_improvement']=1-np.sqrt(age.candidate_mse/age.base_mse)
    age.to_csv(out/'age_summary.csv')
    rng=np.random.default_rng(2026091602);gain=[]
    groups=[g.base_mse.to_numpy()-g.candidate_mse.to_numpy() for _,g in people.groupby('age_group')]
    for _ in range(2000):
        gain.append(np.mean([g[rng.integers(0,len(g),len(g))].mean() for g in groups]))
    ci=np.quantile(gain,[.025,.975])
    assert sum(len(p) for p in parts)==len(f)
    assert not pd.concat(parts).index.duplicated().any()
    assert before==hashlib.sha256(P.read_bytes()).hexdigest()
    combined=pd.concat(parts).sort_index()
    assert np.array_equal(combined.pred_choice,f.pred_choice)
    assert np.array_equal(combined.commitment_step,f.commitment_step)
    assert np.array_equal(combined.crossed,f.crossed)
    assert combined.loc[~combined.crossed,'candidate_rt'].isna().all()
    status=dict(n_trials=len(f),n_participants=len(people),improved_participants=int((people.candidate_mse<people.base_mse).sum()),
        improved_ages=int((age.rmse_improvement>0).sum()),mean_age_rmse_improvement=float(age.rmse_improvement.mean()),
        mse_gain_ci95=ci.tolist(),max_caf_change=float(people.caf_change.max()),max_h6_change=float(people.h6_change.max()),
        floor_count=int(people.floor_count.sum()),each_row_predicted_without_own_rt=True,
        all_decisions_preserved=True,full_pipeline_heldout=False,promotion=False)
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status))

if __name__=='__main__':main()
