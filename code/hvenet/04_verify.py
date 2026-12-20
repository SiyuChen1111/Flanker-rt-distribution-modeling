#!/usr/bin/env python3
"""Independent raw-row verification. Deliberately does not import the runner."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
DEFAULT=ROOT/'data/local_runs/hvenet_component_validation'


def check_curves(frame,folder):
    """Recompute every seed-1 person/condition CAF and correct-only delta."""
    seed=int(frame.seed.min());f=frame[frame.seed.eq(seed)]
    caf=pd.read_csv(folder/'caf_raw_recomputed.csv',dtype={'user_id':str});caf=caf[caf.seed.eq(seed)]
    delta=pd.read_csv(folder/'delta_raw_recomputed.csv',dtype={'user_id':str});delta=delta[delta.seed.eq(seed)]
    ref_caf=caf.set_index(['user_id','source','condition','bin'])
    ref_delta=delta.set_index(['user_id','bin'])
    max_acc=max_rt=max_delta=0.;n_caf=n_delta=0
    for uid,p0 in f.groupby('user_id'):
        cells={}
        for source,rt_col,acc_col in [('human','human_rt','human_correct'),('model','observed_rt_s','observed_correct')]:
            p=p0 if source=='human' else p0[p0.crossed]
            for condition in [0,1]:
                a=p[p.congruency.eq(condition)].sort_values(rt_col,kind='mergesort')
                if len(a)>=5:
                    for i,indices in enumerate(np.array_split(np.arange(len(a)),5),1):
                        z=a.iloc[indices];saved=ref_caf.loc[(uid,source,condition,i)]
                        max_acc=max(max_acc,abs(float(z[acc_col].mean())-float(saved.accuracy)))
                        max_rt=max(max_rt,abs(float(z[rt_col].mean())-float(saved.rt_s)))
                        assert len(z)==int(saved.n_trials)
                        n_caf+=1
                cor=a[a[acc_col].eq(True)]
                if len(cor)>=5:
                    cells[(source,condition)]=np.array([cor.iloc[k][rt_col].mean() for k in np.array_split(np.arange(len(cor)),5)])
        for source in ['human','model']:
            if (source,0) not in cells or (source,1) not in cells:continue
            v=cells[source,1]-cells[source,0]
            for i,value in enumerate(v,1):
                saved=ref_delta.loc[(uid,i),source+'_delta_s']
                max_delta=max(max_delta,abs(float(value)-float(saved)));n_delta+=1
    assert max_acc<1e-12 and max_rt<1e-12 and max_delta<1e-12
    return {'file':str(folder.resolve().relative_to(ROOT.resolve())),'n_caf_cells':n_caf,'n_delta_cells':n_delta,'max_caf_accuracy_error':max_acc,'max_caf_rt_error_s':max_rt,'max_delta_error_s':max_delta}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,default=DEFAULT);a=ap.parse_args();root=a.output_dir
    protocol=json.loads((root/'protocol.json').read_text());source=[]
    for path,digest in protocol['source_sha256'].items():
        got=hashlib.sha256((ROOT/path).read_bytes()).hexdigest();assert got==digest;source.append({'source':path,'unchanged':True})
    split=pd.read_csv(root/'splits.csv',dtype={'user_id':str});assert len(split)==35000
    assert split.groupby('user_id').participant_fold.nunique().eq(1).all()
    assert split.groupby('stimulus_uid').stimulus_fold.nunique().eq(1).all()
    manifest=pd.read_csv(root/'matched_input_manifest.csv.gz',dtype={'user_id':str},low_memory=False).set_index('trial_uid')
    curves=[];audits=[];oof={};oof_seed1={}
    frozen=list(root.glob('frozen_*_trial_level.csv.gz'))
    paths=frozen+list(root.glob('in_sample/*/trial_level.csv.gz'))+list(root.glob('*holdout_*/*/trial_level.csv.gz'))
    for path in sorted(paths):
        f=pd.read_csv(path,dtype={'user_id':str,'observed_correct':'boolean'})
        assert not f.duplicated(['seed','trial_uid']).any()
        ix=manifest.loc[f.trial_uid]
        assert np.array_equal(f.target_label,ix.target_label) and np.array_equal(f.flanker_label,ix.flanker_label)
        assert np.array_equal(f.human_correct,ix.human_correct) and np.allclose(f.human_rt,ix.human_rt,rtol=0,atol=1e-12)
        inc=f.congruency.eq(1);cross=f.crossed
        assert np.array_equal(f.loc[inc,'intended_choice'],f.loc[inc,'observed_choice'])
        assert not f.loc[inc,'lapse_event'].any() and not f.loc[~cross,'lapse_event'].any()
        assert f.loc[~cross,'observed_rt_s'].isna().all() and f.loc[~cross,'observed_correct'].isna().all()
        assert np.isfinite(f.loc[cross,'observed_rt_s']).all()
        assert np.array_equal(f.loc[cross,'observed_correct'].astype(bool),f.loc[cross,'observed_choice'].eq(f.loc[cross,'target_label']))
        assert f.loc[f.lapse_event,'congruency'].eq(0).all()
        assert f.groupby('seed').size().eq(35000).all()
        if path.name.startswith('frozen_'):
            name=path.name.removeprefix('frozen_').removesuffix('_trial_level.csv.gz').removesuffix('_m1c')
            curves.append(check_curves(f,root/('frozen_'+name)))
        else:
            pdir=path.parent;r=pdir.parent;context=r.name
            train=np.ones(35000,bool) if context=='in_sample' else split['participant_fold' if context.startswith('participant_') else 'stimulus_fold'].to_numpy()!=int(context[-1])
            train_ids=set(split.loc[train,'trial_uid']);test_ids=set(split.loc[~train,'trial_uid'])
            if context!='in_sample':
                assert set(f.loc[f.role.eq('train'),'trial_uid'])==train_ids
                assert set(f.loc[f.role.eq('test'),'trial_uid'])==test_ids
                key=(f.protocol.iloc[0],f.arm.iloc[0]);oof.setdefault(key,[]).extend(sorted(test_ids))
                oof_seed1.setdefault(key,[]).append(f[f.role.eq('test')&f.seed.eq(f.seed.min())].copy())
            cal=json.loads((r/'training_only_calibration.json').read_text())
            assert cal['train_trial_hash']==hashlib.sha256('|'.join(sorted(train_ids)).encode()).hexdigest()
            # Reconstruct calibration from only training outcomes; pseudocounts predeclared.
            tr=manifest.loc[sorted(train_ids)];c=tr[tr.congruency.eq(0)]
            rates=(~c.human_correct).groupby(c.user_id).mean();lam=float(np.clip(rates.mean(),0,.05))
            assert abs(lam-cal['lambda_c'])<1e-12
            q=np.full((4,4),.5);np.fill_diagonal(q,0)
            err=c[~c.human_correct]
            for t,response in zip(err.target_label,err.response_label):q[int(t),int(response)]+=1
            q/=q.sum(axis=1,keepdims=True)
            np.testing.assert_allclose(q,cal['confusion_matrix'],rtol=0,atol=1e-12)
            grid=pd.read_csv(pdir/'training_search_grid.csv');selected=pd.read_csv(pdir/'selected_parameters.csv')
            for age,g in grid.groupby('age_group'):
                row=selected[selected.age_group.eq(age)].iloc[0]
                assert abs(row.loss-g.loss.min())<1e-12
                best=g.loc[g.loss.idxmin()]
                for col in ['compression','threshold','margin','scale','t0_mean','t0_sd']:assert abs(row[col]-best[col])<1e-12
            for role in f.role.unique():
                curves.append(check_curves(f[f.role.eq(role)],pdir/role))
        audits.append({'file':str(path.resolve().relative_to(ROOT.resolve())),'n_rows':len(f),'n_seeds':int(f.seed.nunique()),'no_duplicate_seed_trials':True,'incongruent_identity':True,'censored_rt_missing':True,'metadata_identical':True})
        print('verified',path.parent.name,path.name,flush=True)
    for key,ids in oof.items():
        assert len(ids)==35000 and len(set(ids))==35000
    assert len(oof)==8 and len(paths)==45
    for (protocol_name,arm),parts in oof_seed1.items():
        pooled=pd.concat(parts,ignore_index=True);folder=root/'aggregated'/protocol_name/arm
        curves.append(check_curves(pooled,folder))
        metric=pd.read_csv(folder/'participant_seed_metrics.csv',dtype={'user_id':str})
        metric=metric[metric.seed.eq(pooled.seed.min())].set_index('user_id')
        for uid,p in pooled.groupby('user_id'):
            h=p[p.congruency.eq(1)].sort_values('human_rt',kind='mergesort')
            z=p[p.crossed&p.congruency.eq(1)].sort_values('observed_rt_s',kind='mergesort')
            ha=np.array([h.iloc[i].human_correct.mean() for i in np.array_split(np.arange(len(h)),5)])
            ma=np.array([z.iloc[i].observed_correct.mean() for i in np.array_split(np.arange(len(z)),5)])
            assert abs(float(np.sqrt(np.mean((ha-ma)**2)))-metric.loc[uid,'caf_rmse'])<1e-12
    reproduction=pd.read_csv(root/'parent_dynamics_reproduction.csv')
    assert reproduction[['choice_agreement','commitment_agreement','crossing_agreement']].eq(1).all().all()
    payload={'passed':True,'n_trial_files':len(paths),'n_checked_seed_trial_rows':sum(r['n_rows'] for r in audits),'n_curve_tables':len(curves),'n_out_of_fold_arms':len(oof),'all_35000_trials_tested_once_per_seed_per_protocol_arm':True,'original_parent_dynamics_exact':True,'sources':source,'trial_checks':audits,'curve_checks':curves,'max_caf_accuracy_error':max(r['max_caf_accuracy_error'] for r in curves),'max_caf_rt_error_s':max(r['max_caf_rt_error_s'] for r in curves),'max_delta_error_s':max(r['max_delta_error_s'] for r in curves),'scope':'Numerical integrity and train/test calibration isolation; historical visual training/model selection not independent'}
    (root/'independent_verification.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    print('PASS',payload['n_checked_seed_trial_rows'],'rows',flush=True)
if __name__=='__main__':main()
