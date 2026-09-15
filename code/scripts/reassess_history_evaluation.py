#!/usr/bin/env python3
"""Reassess saved simulations; do not select or fit a new cognitive model."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pandas as pd
import torch
from run_evidence_mechanism_screen import (ROOT,AGES,SIGMAS,SEEDS,LAMBDAS,SAVED,PARAMS,TIMING,parameters,reference_scales,verify_parent,digest,dump,recovery_features,participant_metrics,gate_candidate,simulate,centered_noise,signed_reachability)
from plot_model_evaluation_standard import make_all_figures,prepare,interval
from run_human_condition_specific_error_transitions import clean_participant
SOURCE=ROOT/'artifacts/results/evidence_mechanism_screen_20260911_final_v3'
OUT=ROOT/'artifacts/results/history_evaluation_reassessment_20260911'


def canonical_keys(frame,out):
    keep=np.zeros(len(frame),bool);audit=[]
    for uid,g in frame.groupby('user_id',sort=False):
        path=ROOT/f'data/vam_data/user{uid}df.csv';raw=pd.read_csv(path);raw['source_row_index']=raw.index
        clean,qa=clean_participant(raw);keep[g.index]=g.row_index.isin(clean.source_row_index)
        audit.append({**qa,'source_sha256':digest(path)})
    pd.DataFrame(audit).to_csv(out/'canonical_cleaning_audit.csv',index=False)
    frame[['trial_id','user_id','row_index']].assign(canonical_valid=keep).to_csv(out/'matched_canonical_mask.csv',index=False)
    return keep


def run(out):
    torch.set_num_threads(1);torch.manual_seed(20260911);out.mkdir(parents=True,exist_ok=True)
    if (out/'model_assessment_status.json').exists():raise FileExistsError('Do not overwrite completed assessment')
    p=parameters();q=verify_parent(out,p,reference_scales())
    orig=prepare(SOURCE/'C0v2/trials.csv.gz',False)
    with np.load(SOURCE/'frozen_inputs.npz') as zz:
        ix=pd.Index(zz['trial_id']).get_indexer(orig.trial_id);x=zz['input'][ix];t0=zz['t0'][ix]
    assert len(orig)==33661 and orig.user_id.nunique()==75
    assert orig.groupby(['user_id','nth_play']).is_training.nunique().eq(1).all()
    split=orig.groupby(['is_training','user_id']).agg(n=('trial_id','size'),n_sessions=('nth_play','nunique')).reset_index();split.to_csv(out/'split_audit.csv',index=False)
    canonical=canonical_keys(orig,out)
    folders=sorted(SOURCE.glob('*/trials.csv.gz'));folders.sort(key=lambda f:(f.parent.name!='C0v2',f.parent.name))
    assert len(folders)==24
    artifacts={str(f.relative_to(ROOT)):digest(f) for f in folders}
    artifacts.update({str(f.relative_to(ROOT)):digest(f) for f in [SAVED,PARAMS,TIMING,SOURCE/'frozen_inputs.npz']})
    dump(out/'input_provenance.json',{'source':str(SOURCE),'source_hashes':artifacts,'bootstrap_seed':20260911,'bootstrap_repetitions':2000,'old_reports':'withdrawn; simulations rechecked here','sample_scopes':['original continuous cache','canonical-cleaning matched sensitivity'],'not_population_holdout':True})
    summaries=[];gates=[];base={};changes=[];qa=[];intervals=[]
    for path in folders:
        name=path.parent.name;folder=out/'models'/name;folder.mkdir(parents=True,exist_ok=True)
        d=prepare(path,False)
        assert np.array_equal(d.trial_id,orig.trial_id) and np.array_equal(d.user_id,orig.user_id)
        assert np.array_equal(d.row_index,orig.row_index) and np.array_equal(d.is_training,orig.is_training)
        assert np.allclose(d.nondecision_time,t0)
        assert np.allclose(d.raw_decision_time,d.commitment_step*.01)
        assert np.allclose(d.decision_time,d.raw_decision_time*.27)
        assert d.loc[~d.crossed,'pred_rt'].isna().all()
        np.testing.assert_allclose(d.loc[d.crossed,'pred_rt'],np.maximum(d.loc[d.crossed,'decision_time']+d.loc[d.crossed,'nondecision_time'],.05),atol=1e-7)
        with np.load(path.parent/'competition_trajectories.npz') as z:
            ix=pd.Index(z['trial_id']).get_indexer(d.trial_id); assert (ix>=0).all()
            gaps={key:z[key][ix] for key in ['input_gap','state_gap']}
        for prefix,key in [('input','input_gap'),('state','state_gap')]:
            features=recovery_features(gaps[key],d.commitment_step)
            for col,v in features.items():d[prefix+'_'+col]=v
            d[prefix+'_recovery_category']=np.select([~d.crossed,~d[prefix+'_ever_negative'],d[prefix+'_recovered']],['censored','no_capture','recovered'],default='not_recovered')
            d.loc[~d.crossed,prefix+'_recovery_raw_s']=np.nan
        # Causal event check on deterministic samples, including every censored
        # trial. Reconstruct only needed candidate inputs; cognitive parameters fixed.
        seed=int(d.seed.iloc[0]);mode='baseline';amp=0.;xx=x
        if name.startswith('noise_'):
            mode='noise';amp=float(name.split('_')[1]);xx=x+np.float32(amp)*centered_noise(orig,seed)
        elif name.startswith('reachability_'):
            mode='signed_lambda';amp=float(name.split('_')[1]);xx=signed_reachability(x,orig,amp)
        rng=np.random.default_rng(20260911);sample=np.unique(np.r_[rng.choice(len(d),min(140,len(d)),replace=False),np.flatnonzero(~d.crossed),np.flatnonzero(d.model_correct.eq(0))[:40]])
        check,st=simulate(d.iloc[sample].reset_index(drop=True),xx[sample],p,t0[sample])
        assert np.array_equal(check.crossed,d.iloc[sample].crossed)
        assert np.array_equal(check.commitment_step,d.iloc[sample].commitment_step)
        np.testing.assert_allclose(check.pred_choice,d.iloc[sample].pred_choice,equal_nan=True)
        # Full input trajectory identity; state gaps are independently checked on sample.
        n=np.arange(len(d));tg=d.target_label.to_numpy(int);fl=d.flanker_label.to_numpy(int)
        np.testing.assert_allclose(xx[n,:,tg]-xx[n,:,fl],gaps['input_gap'],atol=1e-6)
        ns=np.arange(len(sample));np.testing.assert_allclose(st[ns,:,tg[sample]]-st[ns,:,fl[sample]],gaps['state_gap'][sample],atol=1e-6)
        d.to_csv(folder/'evaluated_trials.csv.gz',index=False)
        qa.append(dict(candidate=name,n=len(d),n_censored=int((~d.crossed).sum()),sampled_event_checks=len(sample),full_input_gap_check=True,session_split_check=True))
        changes.append(dict(candidate=name,changed_choice_n=int((d.pred_choice.ne(orig.pred_choice)&d.crossed&orig.crossed).sum()),n_errors=int(d.model_correct.eq(0).sum()),n_congruent_errors=int((d.model_correct.eq(0)&d.congruency.eq(0)).sum())))
        for scope,mask in [('original',np.ones(len(d),bool)),('canonical_matched',canonical)]:
            pm=participant_metrics(d.loc[mask].copy());pm.to_csv(folder/f'participant_metrics_{scope}.csv',index=False)
            if name=='C0v2':base[scope]=pm
            for record in gate_candidate(base[scope],pm):
                if name=='C0v2':
                    record.update(status='not_evaluable',passed=None,reason='Reference model: improvement against itself is not applicable')
                gates.append({'candidate':name,'scope':scope,'mode':mode,'magnitude':amp,'seed':seed,**record})
            for split,part in pm.groupby('split'):
                avg=part.drop(columns=['user_id','age_group','split']).mean(numeric_only=True).to_dict()
                summaries.append({'candidate':name,'scope':scope,'mode':mode,'magnitude':amp,'seed':seed,'split':split,**avg})
                for metric in ['inc_caf_rmse','inc_error_correct_s_ae','inc_quantile_mae','con_quantile_mae','model_inc_error','model_con_error','model_inc_error_correct_s']:
                    bp=base[scope].query('split==@split').set_index('user_id')[metric];diff=part.set_index('user_id')[metric]-bp
                    mean,lo,hi,count=interval(diff);intervals.append(dict(candidate=name,scope=scope,split=split,metric=metric,delta_vs_C0v2=mean,ci_low=lo,ci_high=hi,n_paired=count))
        make_all_figures(d[~d.is_training].copy(),folder/'figures',name,path.parent/'competition_trajectories.npz')
        print(name,'reassessed',flush=True)
    gt=pd.DataFrame(gates);gt.to_csv(out/'candidate_gates.csv',index=False)
    pd.DataFrame(summaries).to_csv(out/'candidate_summary.csv',index=False);pd.DataFrame(changes).to_csv(out/'choice_changes.csv',index=False);pd.DataFrame(qa).to_csv(out/'simulation_integrity_qa.csv',index=False);pd.DataFrame(intervals).to_csv(out/'paired_metric_intervals.csv',index=False)
    seed_status=[]
    for (scope,mag,seed),g in gt[gt['mode'].eq('noise')].groupby(['scope','magnitude','seed']):
        status='not_evaluable' if g.status.eq('not_evaluable').any() else 'passed' if g.status.eq('passed').all() else 'failed'
        seed_status.append(dict(scope=scope,magnitude=mag,seed=seed,status=status))
    st=pd.DataFrame(seed_status);st.to_csv(out/'noise_seed_decisions.csv',index=False)
    accepted={scope:[float(mag) for mag,g in ss.groupby('magnitude') if g.status.eq('passed').sum()>=4] for scope,ss in st.groupby('scope')}
    assert all(digest(ROOT/k)==v for k,v in artifacts.items())
    dump(out/'model_assessment_status.json',{'completed':True,'parent_replay':q,'accepted_sigmas':accepted,'n_candidates_plus_baseline':24,'plots_per_model':7,'source_unchanged':True,'evaluation':'same-participant later sessions; not independent cohort','old_failure_conclusion':'withdrawn and replaced by explicit gate results','history_model_run':False})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,default=OUT);a=p.parse_args();run(a.output_dir)
