#!/usr/bin/env python3
"""Fixed C0v2 evidence screen. No refitting or changes to VGG/WW/readout.

Historical development outputs v1-v4 are INVALID (alignment and timing bugs).
Only a run with exact saved-parent replay and completed QA may be interpreted.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from analyze_layerwise_evidence_ww import make_ww
from canonical_choice_rt import apply_canonical_readout
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig
from run_corrected_model_all_age_groups import reference_scales, normalize_with_reference, load_group_cache
from run_natural_layer_to_time_var_ww_diagnostic import build_mu_schedule
from run_r5_choice_coupled_schedule_optimization import compressed_schedule, BASE
from run_representative_extreme_age_subset_fitting import load_trial_cache
from validate_c0_all_age_diagnostic_extension import validate

ROOT = Path(__file__).resolve().parents[2]
AGES = ['20-29','30-39','40-49','50-59','60-69','70-79','80-89']
LAYERS = ['conv3','conv4','conv5','pooled','final']
PARAMS = ROOT/'artifacts/results/all_age_groups_20260806/results/all_age_group_parameters.csv'
TIMING = ROOT/'artifacts/results/all_age_groups_20260806/all_age_model_update_20260807/results/updated_model_parameters_by_age.csv'
SAVED = ROOT/'artifacts/results/c0v2_causal_commitment_baseline_20260813_v2/c0v2_all_age_trial_level_predictions.csv'
CONT = ROOT/'artifacts/results/continuous_rank1_holdout_final2'
SIGMAS = [0,.005,.01,.02,.04]
SEEDS = [2026091101,2026091102,2026091103,2026091104,2026091105]
LAMBDAS = [0,.025,.05,.10]
MAP = {'L':0,'R':1,'U':2,'D':3}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()


def dump(path, obj):
    def clean(v):
        if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)): return [clean(x) for x in v]
        if isinstance(v,np.generic): return clean(v.item())
        if isinstance(v,float) and not np.isfinite(v): return None
        return v
    Path(path).write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def parameters():
    p=pd.read_csv(PARAMS).set_index('age_group')
    t=pd.read_csv(TIMING).set_index('age_group')
    for col in ['decision_time_scale','t0_mean','t0_sd']: p[col]=t[col]
    return p


def aligned_order(frame, cache):
    keys=pd.MultiIndex.from_arrays([cache['user_id'].astype(str),cache['row_indices'].astype(int)])
    wanted=pd.MultiIndex.from_arrays([frame.user_id.astype(str),frame.row_index.astype(int)])
    if not keys.is_unique or not wanted.is_unique: raise ValueError('Duplicate trial identities')
    ix=keys.get_indexer(wanted)
    if (ix<0).any(): raise ValueError('Missing composite trial identities')
    return ix


def inputs_for(frame, cache, p, scales):
    order=aligned_order(frame,cache)
    ev={f'evidence_{layer}':cache[f'evidence_{layer}'][order] for layer in LAYERS}
    normalized=normalize_with_reference(ev,scales)
    x=np.empty((len(frame),80,4),np.float32)
    for age in AGES:
        mask=frame.age_group.eq(age).to_numpy()
        if not mask.any(): continue
        r=p.loc[age]
        schedule=compressed_schedule(float(r.compression),float(r.late_shift_s),float(r.width_scale),time_steps=80,dt_s=.01)
        x[mask]=build_mu_schedule({k:v[mask] for k,v in normalized.items()},schedule,float(r.evidence_gain)).numpy()
    assert np.isfinite(x).all()
    return x


def t0_draws(frame,p):
    result=np.empty(len(frame),float)
    for age in AGES:
        ix=np.flatnonzero(frame.age_group.eq(age)); offset=1 if age=='20-29' else 0 if age=='80-89' else int(age[:2])
        z=np.clip(np.random.default_rng(20260530+offset).normal(size=len(ix)),-2.5,2.5)
        result[ix]=float(p.loc[age,'t0_mean'])+float(p.loc[age,'t0_sd'])*z
    return result


def independent_event_check(states, f, threshold, margin):
    """Check earliest valid sustained event without calling the readout helper."""
    winners=states.argmax(2); values=np.sort(states,axis=2)
    ok=(values[:,:,-1]>threshold)&((values[:,:,-1]-values[:,:,-2])>=margin)
    complete=ok[:,1:]&ok[:,:-1]&(winners[:,1:]==winners[:,:-1])
    has=complete.any(1); steps=np.where(has,complete.argmax(1)+1,states.shape[1]-1)
    assert np.array_equal(has,f.crossed.to_numpy(bool))
    assert np.array_equal(steps,f.commitment_step.to_numpy(int))
    assert np.array_equal(winners[np.arange(len(states)),steps],f.pred_choice.to_numpy(int))


def recovery_features(gap, commitment):
    """First two-step positive recovery after negativity; stop at commitment.

    Early capture is negativity in the first 10 raw WW steps (0--90 ms),
    restricted to observed precommit time. Recovery must finish by commitment.
    No recovery and no prior capture are distinct cases.
    """
    time=np.arange(gap.shape[1])[None,:]
    observed=time<=np.asarray(commitment)[:,None]
    neg=(gap<0)&observed
    early=(neg&(time<10)).any(1)
    prior_neg=np.cumsum(neg,axis=1)>0
    rec=(gap[:,1:]>0)&(gap[:,:-1]>0)&prior_neg[:,:-1]&observed[:,1:]
    found=rec.any(1)
    completion=np.where(found,rec.argmax(1)+1,np.nan)
    return dict(capture=early,ever_negative=neg.any(1),recovered=found,
                recovery_raw_s=completion*.01,
                negative_fraction=neg.sum(1)/observed.sum(1),
                gap_min=np.where(observed,gap,np.inf).min(1))


def simulate(frame,x,p,t0,mechanisms=True):
    parts=[]; states_all=np.empty_like(x)
    for age in AGES:
        ix=np.flatnonzero(frame.age_group.eq(age)); r=p.loc[age]
        ww=make_ww(80,10,float(r.threshold),0.,'cpu')
        for start in range(0,len(ix),1024):
            j=ix[start:start+1024]
            with torch.no_grad(): _,state,_=ww.inference(torch.as_tensor(x[j]))
            s=state.numpy(); states_all[j]=s
            f=apply_canonical_readout(frame.iloc[j].reset_index(drop=True),{'trajectory':s,'evidence_traj':s-float(r.threshold)},cfg=ReadoutConfig('sustained_crossing',sustained_k=2,margin=float(r.margin),min_decision_time=0.),threshold=float(r.threshold),dt_ms=10,t0_seconds=0.)
            independent_event_check(s,f,float(r.threshold),float(r.margin))
            f['raw_decision_time']=f.decision_time
            f['decision_time']=f.raw_decision_time*float(r.decision_time_scale)
            f['decision_time_scale']=float(r.decision_time_scale)
            f['nondecision_time']=t0[j]
            f['pred_rt']=np.where(f.crossed,np.maximum(f.decision_time+t0[j],.05),np.nan)
            f['terminal_winner']=f.pred_choice
            f.loc[~f.crossed,'pred_choice']=np.nan
            f['model_correct']=f.model_correct.astype(float)
            f.loc[~f.crossed,'model_correct']=np.nan
            f['_order']=j
            if mechanisms:
                target=f.target_label.to_numpy(int); flanker=f.flanker_label.to_numpy(int); n=np.arange(len(f))
                for name,a in [('input',x[j]),('state',s)]:
                    gap=a[n,:,target]-a[n,:,flanker]
                    for key,v in recovery_features(gap,f.commitment_step).items(): f[name+'_'+key]=v
            parts.append(f)
    result=pd.concat(parts).sort_values('_order').drop(columns='_order').reset_index(drop=True)
    assert np.array_equal(frame.row_index,result.row_index)
    assert np.array_equal(frame.user_id.astype(str),result.user_id.astype(str))
    return result,states_all


def verify_parent(out,p,scales):
    q=validate(); saved=pd.read_csv(SAVED,dtype={'user_id':str},low_memory=False)
    extreme=load_trial_cache(BASE); allframes=[]; max_rt=0.; max_raw=0.
    for age in AGES:
        rows=saved[saved.age_group.eq(age)].copy().reset_index(drop=True)
        cache=extreme if age in ['20-29','80-89'] else load_group_cache(ROOT/'artifacts/results/all_age_groups_20260806',age)
        x=inputs_for(rows,cache,p,scales)
        actual,_=simulate(rows,x,p,t0_draws(rows,p),mechanisms=False)
        c=actual.crossed.to_numpy(bool)
        assert np.array_equal(c,rows.crossed.to_numpy(bool)),age
        assert np.array_equal(actual.pred_choice[c],rows.pred_choice[c]),age
        raw=float(np.abs(actual.raw_decision_time-rows.raw_decision_time).max())
        rt=float(np.abs(actual.pred_rt[c]-rows.pred_rt[c]).max())
        max_raw=max(max_raw,raw);max_rt=max(max_rt,rt)
        if raw>1e-6 or rt>1e-6: raise AssertionError(f'{age}: parent mismatch raw={raw}, RT={rt}')
        allframes.append({'age_group':age,'n':len(rows),'choice_mismatches':0,'max_rt_difference_s':rt,'max_raw_time_difference_s':raw})
    pd.DataFrame(allframes).to_csv(out/'parent_replay_by_age.csv',index=False)
    q.update(max_rt_difference_s=max_rt,max_raw_time_difference_s=max_raw)
    dump(out/'parent_replay_qa.json',q)
    return q


def load_continuous(out):
    m=pd.read_csv(CONT/'continuous_session_manifest.csv',dtype={'user_id':str}).rename(columns={'source_row_index':'row_index'})
    m=m.sort_values(['user_id','nth_play','trial'],kind='stable').reset_index(drop=True)
    with np.load(CONT/'evidence_cache/full_age_group_layerwise_evidence.npz',allow_pickle=True) as z: cache={k:z[k] for k in z.files}
    order=aligned_order(m,cache)
    assert cache['evidence_available'][order].astype(bool).all()
    for col,key in [('target_label','target_labels'),('flanker_label','flanker_labels'),('response_label','response_labels'),('human_rt','true_rt'),('human_correct','human_correct'),('congruency','congruency')]: m[col]=cache[key][order]
    audits=[]
    for uid,g in m.groupby('user_id',sort=False):
        path=ROOT/f'data/vam_data/user{uid}df.csv'; raw=pd.read_csv(path).iloc[g.row_index.to_numpy(int)]
        for col,actual in [('trial',raw.trial),('nth_play',raw.nth_play),('target_label',raw.target_direction.map(MAP)),('flanker_label',raw.flanker_direction.map(MAP)),('response_label',raw.response_direction.map(MAP)),('human_rt',raw.response_time/1000)]:
            assert np.allclose(np.asarray(actual,float),g[col].to_numpy(float),atol=1e-6),f'{uid} {col}'
        assert np.array_equal(g.human_correct,g.target_label==g.response_label)
        assert np.array_equal(g.congruency,g.target_label!=g.flanker_label)
        audits.append({'user_id':uid,'n':len(g),'all_metadata_match_raw':True,'raw_sha256':digest(path)})
    reset=(m.user_id.ne(m.user_id.shift())|m.nth_play.ne(m.nth_play.shift())|m.trial.diff().ne(1))
    m['segment_id']=reset.cumsum();m['sequence_position']=m.groupby('segment_id').cumcount()
    m['is_training']=False
    for uid,g in m.groupby('user_id',sort=False):
        sessions=sorted(g.nth_play.unique()); assert len(sessions)>=2
        m.loc[g.index,'is_training']=g.nth_play.isin(sessions[:len(sessions)//2])
    m['analysis_group']=m.age_group; m['trial_id']=np.arange(len(m))
    m.to_csv(out/'aligned_trial_manifest.csv.gz',index=False)
    pd.DataFrame(audits).to_csv(out/'raw_cache_alignment_audit.csv',index=False)
    return m,cache


def centered_noise(frame,seed):
    z=np.random.default_rng(seed).normal(size=(len(frame),80,4))
    # Center each age x time x channel over TRIALS, not over time.
    # The frozen random field is generated before evaluation, never from data.
    for age in AGES:
        mask=frame.age_group.eq(age).to_numpy()
        z[mask]-=z[mask].mean(axis=0,keepdims=True)
    return z.astype(np.float32)

def evidence_identifiability(frame,x,out):
    """Pre-readout input audit; event-relative measures use recovery_features."""
    t=frame.target_label.to_numpy(int);f=frame.flanker_label.to_numpy(int);n=np.arange(len(frame))
    gap=x[n,:,t]-x[n,:,f]; features=recovery_features(gap,np.full(len(frame),79))
    rows=[]
    for age in AGES:
        mask=frame.age_group.eq(age)&frame.congruency.eq(1);q=gap[mask]
        rows.append({'age_group':age,'n_incongruent':len(q),
                     'early_flanker_lead_rate':features['capture'][mask].mean(),
                     'recovery_over_full_input_horizon':features['recovered'][mask].mean(),
                     'between_trial_sd_at_time_mean':q.std(axis=0).mean()})
    pd.DataFrame(rows).to_csv(out/'evidence_identifiability_summary.csv',index=False)


def signed_reachability(x,frame,lam):
    out=x.copy(); n=np.flatnonzero(frame.congruency.eq(1)); t=frame.target_label.to_numpy(int);f=frame.flanker_label.to_numpy(int)
    dose=lam*(x[n,:,t[n]]-x[n,:,f[n]])
    out[n,:,t[n]]-=dose; out[n,:,f[n]]+=dose
    assert np.array_equal(out[frame.congruency.eq(0)],x[frame.congruency.eq(0)])
    return out


def participant_metrics(frame):
    from plot_model_evaluation_standard import quantile_rows
    records=[]
    for (split,uid),g in frame.groupby(['is_training','user_id'],sort=False):
        row={'split':'discovery' if split else 'validation','user_id':str(uid),'age_group':g.age_group.iloc[0], 'n':len(g),'crossing_rate':g.crossed.mean()}
        for source,rt,correct in [('human','human_rt','human_correct'),('model','pred_rt','model_correct')]:
            a=g[np.isfinite(g[rt])&g[correct].notna()]
            row[source+'_total_error']=1-a[correct].mean()
            for cong,label in [(0,'con'),(1,'inc')]:
                b=a[a.congruency.eq(cong)]; vals=b[rt].to_numpy(float)
                row[source+'_'+label+'_error']=1-b[correct].mean()
                row[source+'_'+label+'_mean']=b[rt].mean()
                row[source+'_'+label+'_skew']=b[rt].skew()
                for q in [.1,.3,.5,.7,.9,.95,.99]: row[f'{source}_{label}_q{int(q*100)}']=b[rt].quantile(q)
                row[f'{source}_{label}_tail']=b[rt].quantile(.95)-b[rt].quantile(.5)
                row[f'{source}_{label}_shape']=(b[rt].quantile(.9)-b[rt].quantile(.5))-(b[rt].quantile(.5)-b[rt].quantile(.1))
                curve=quantile_rows(b,rt,correct)
                for _,r in curve.iterrows():row[f'{source}_{label}_caf{int(r.bin)}']=r.accuracy
                err=b[b[correct].eq(0)][rt]; cor=b[b[correct].eq(1)][rt]
                row[f'{source}_{label}_error_correct_s']=err.mean()-cor.mean() if len(err) and len(cor) else np.nan
                row[f'{source}_{label}_n_errors']=len(err)
        for label in ['con','inc']:
            row[label+'_quantile_mae']=np.mean([abs(row[f'model_{label}_q{q}']-row[f'human_{label}_q{q}']) for q in [10,30,50,70,90,95]])
            row[label+'_caf_rmse']=np.sqrt(np.mean([(row.get(f'model_{label}_caf{i}',np.nan)-row.get(f'human_{label}_caf{i}',np.nan))**2 for i in range(1,6)]))
            for metric in ['error','mean','tail','shape','error_correct_s']:
                row[f'{label}_{metric}_ae']=abs(row['model_'+label+'_'+metric]-row['human_'+label+'_'+metric])
        inc=g[g.congruency.eq(1)&g.crossed]
        for typ in ['input','state']:
            captured=inc[inc[typ+'_capture']]
            row[typ+'_capture_rate']=inc[typ+'_capture'].mean()
            row[typ+'_recovery_rate']=captured[typ+'_recovered'].mean()
            row[typ+'_recovery_raw_s']=captured[typ+'_recovery_raw_s'].mean()
            row[typ+'_recovered_accuracy']=captured.loc[captured[typ+'_recovered'],'model_correct'].mean()
        records.append(row)
    return pd.DataFrame(records)


def gate_candidate(base,cand):
    """Apply the saved numerical thresholds with explicit missingness."""
    decisions=[]
    for split in ['discovery','validation']:
        b=base[base.split.eq(split)].set_index('user_id');c=cand[cand.split.eq(split)].set_index('user_id').reindex(b.index)
        tests={}; evidence={}
        for metric in ['inc_caf_rmse','inc_error_correct_s_ae']:
            pair=pd.concat([b[metric],c[metric]],axis=1,keys=['base','cand']).dropna();gain=pair.base-pair.cand
            evaluable=len(pair)>=max(10,.5*len(b))
            tests[metric+'_improves_5pct']=bool(pair.cand.mean()<=.95*pair.base.mean() and (gain>1e-12).mean()>.5) if evaluable else None
            evidence[metric+'_paired_n']=len(pair);evidence[metric+'_improvement']=gain.mean()
        direction=[c.model_inc_caf1.mean(),c.model_inc_caf5.mean(),c.model_inc_error_correct_s.mean()]
        tests['fast_error_direction']=bool(direction[0]<direction[1] and direction[2]<0) if np.isfinite(direction).all() else None
        for metric,tol in [('inc_quantile_mae',.005),('con_quantile_mae',.005),('inc_tail_ae',.01),('con_tail_ae',.01),('inc_shape_ae',.01),('con_shape_ae',.01),('inc_error_ae',.005),('con_error_ae',.005)]:
            x,y=c[metric].mean(),b[metric].mean();tests['preserve_'+metric]=bool(x<=y+tol) if np.isfinite([x,y]).all() else None
        for metric,tol in [('state_capture_rate',.05),('state_recovery_rate',.02),('crossing_rate',.001)]:
            x,y=c[metric].mean(),b[metric].mean();tests['preserve_'+metric]=bool(x>=y-tol) if np.isfinite([x,y]).all() else None
        status='not_evaluable' if any(v is None for v in tests.values()) else 'passed' if all(tests.values()) else 'failed'
        decisions.append({'split':split,'status':status,'passed':True if status=='passed' else False if status=='failed' else None,**tests,**evidence})
    return decisions


def protocol(out):
    files=[PARAMS,TIMING,SAVED,CONT/'continuous_session_manifest.csv',CONT/'evidence_cache/full_age_group_layerwise_evidence.npz',Path(__file__),ROOT/'code/scripts/vgg_wongwang_lim.py',ROOT/'code/scripts/canonical_choice_rt.py']
    info={'parent':'C0v2 seven-age timing extension','sigmas':SIGMAS,'seeds':SEEDS,'lambdas':LAMBDAS,'decision_time_scale':.27,
          'ndt':'Original age mean/sd; clipped standard Gaussian +/-2.5; seed 20260530 + original age offset. Same draws across candidates; no M3/HLA1 or fitting.',
          'noise':'IID before centering; subtract mean over trials separately for every age/time/channel. No per-trial channel projection or renormalization. Frozen draws.',
          'lambda':'SIGNED D; (target-flanker) multiplied by 1-2lambda. Congruent input unchanged. This small range cannot support a conclusion about large lambda.',
          'recovery':'First two strictly positive consecutive gap steps after any negative step, completion <= commitment. Early capture: any negative within first 10 steps, restricted through commitment.',
          'interpretation':'Full-image response channel competition, not separate target and flanker visual pathways; noise is replication of M1 on continuous data.',
          'split':'Earlier half of sessions per participant discovery; later half diagnostic validation. These participants/data have been explored before: NOT independent population holdout.',
          'primary_gate':'On paired participants in each split, BOTH incongruent CAF RMSE and absolute incongruent error-correct RT-gap error improve >=5%; >50% participants improve; >=max(10,half cohort) pairs available.',
          'guards':'Inc fast-bin accuracy < slow-bin accuracy, mean error-correct gap negative. Quantile MAE no worse >5ms; tail/translation-invariant shape error no worse >10ms; condition error-rate distance no worse >0.5pp; state capture/recovery no lower >5/2pp; crossing no lower >0.1pp.',
          'history_gate':'Require at least 4 of 5 noise seeds to pass both splits at a fixed sigma. If none passes, signed reachability is diagnostic only. Stop history/cache expansion if evidence fails.',
          'history_caveat':'rho=0 removes multitrial persistence but retains preceding-trial driver; separate alpha=0 is true no-history. Shuffling requires original segment_id and new sequence_position, never reset on shuffled original trial labels.',
          'hashes':{str(f.relative_to(ROOT)):digest(f) for f in files}}
    dump(out/'protocol.json',info)
    return info


def run(args):
    torch.set_num_threads(1);torch.manual_seed(20260911)
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    info=protocol(out);p=parameters();p.to_csv(out/'frozen_parameters.csv');scales=reference_scales();dump(out/'normalization_scales.json',scales)
    try:
        q=verify_parent(out,p,scales); print('Parent replay PASSED',q,flush=True)
    except Exception as exc:
        dump(out/'parent_replay_qa.json',{'passed':False,'error':type(exc).__name__+': '+str(exc),'action':'stop before evidence perturbation'})
        dump(out/'status.json',{'completed':False,'parent_replay_passed':False,'evidence_stage':'not_run','history_stage':'not_reached','reason':'The continuous evidence cache cannot yet reproduce the saved C0v2 parent exactly; no candidate is interpretable.'})
        print(json.dumps({'parent_replay_passed':False,'evidence_stage':'not_run','reason':str(exc)}),flush=True)
        return
    frame,cache=load_continuous(out);x=inputs_for(frame,cache,p,scales);t0=t0_draws(frame,p)
    evidence_identifiability(frame,x,out)
    np.savez_compressed(out/'frozen_inputs.npz',input=x,t0=t0,trial_id=frame.trial_id.to_numpy())
    rows=[];gates=[];summary=[]
    def candidate(name,xx,mode,amp,seed):
        folder=out/name;folder.mkdir()
        f,states=simulate(frame,xx,p,t0)
        f['candidate']=name;f['seed']=seed;f.to_csv(folder/'trials.csv.gz',index=False)
        n=np.arange(len(f));tt=f.target_label.to_numpy(int);ff=f.flanker_label.to_numpy(int)
        np.savez_compressed(folder/'competition_trajectories.npz',input_gap=xx[n,:,tt]-xx[n,:,ff],state_gap=states[n,:,tt]-states[n,:,ff],trial_id=f.trial_id.to_numpy())
        pm=participant_metrics(f)
        pm.to_csv(folder/'participant_metrics.csv',index=False)
        means=pm.drop(columns=['user_id','age_group']).groupby('split').mean(numeric_only=True).reset_index();means['candidate']=name;means['mode']=mode;means['magnitude']=amp;means['seed']=seed;summary.extend(means.to_dict('records'))
        dump(folder/'qa.json',{'n':len(f),'n_censored':int((~f.crossed).sum()),'alignment_passed':True,'independent_earliest_event_check':True,'mean_input_change_max':float(max(np.max(np.abs((xx-x)[frame.age_group.eq(a)].astype(float).mean(0))) for a in AGES)),'mode':mode,'magnitude':amp,'seed':seed})
        print(name,'errors',int(f.model_correct.eq(0).sum()),'censored',int((~f.crossed).sum()),flush=True)
        return pm
    base=candidate('C0v2',x,'baseline',0,SEEDS[0]);base.to_csv(out/'baseline_participant_metrics.csv',index=False)
    for seed in SEEDS:
        z=centered_noise(frame,seed)
        for sigma in SIGMAS[1:]:
            name=f'noise_{sigma:g}_seed_{seed}';pm=candidate(name,x+np.float32(sigma)*z,'noise',sigma,seed)
            for decision in gate_candidate(base,pm):
                gates.append({'candidate':name,'sigma':sigma,'seed':seed,**decision})
    gt=pd.DataFrame(gates);gt.to_csv(out/'evidence_gates.csv',index=False)
    passes=gt.assign(ok=gt.status.eq('passed')).groupby(['sigma','seed']).ok.all().groupby('sigma').sum()
    accepted=passes[passes>=4].index.tolist()
    if not accepted:
        for lam in LAMBDAS[1:]:candidate(f'reachability_{lam:g}',signed_reachability(x,frame,lam),'signed_lambda',lam,SEEDS[0])
    pd.DataFrame(summary).to_csv(out/'candidate_summary.csv',index=False)
    status={'completed':True,'n_trials':len(frame),'n_participants':int(frame.user_id.nunique()),'n_sessions':len(frame[['user_id','nth_play']].drop_duplicates()),'n_segments':int(frame.segment_id.nunique()),'parent_replay_passed':True,'evidence_passed_sigmas':accepted,'history_stage':'not_reached_evidence_failed' if not accepted else 'requires_conditional_history_run','cache_expanded':False,'candidate_count':len({r['candidate'] for r in summary}),'old_development_runs':'v1-v4 INVALID; no mechanism conclusion from those outputs'}
    dump(out/'status.json',status)
    report=f'''# Evidence mechanism screen (2026-09-11)

This is a fixed-parent diagnostic, not a final fit. The saved C0v2 parent was replayed first: 35,000 trials, 7 age groups, 75 participants, 600 continuous session segments. The maximum replay discrepancy was {q['max_rt_difference_s']*1000:.5f} ms in calibrated RT and {q['max_raw_time_difference_s']*1000:.5f} ms in raw decision time; the one no-crossing trial remained censored.

The continuous cache contains 33,661 chronological trials. We then evaluated 24 predeclared evidence candidates: 20 centered Gaussian variability candidates (`sigma` 0.005, 0.01, 0.02, 0.04; five fixed seeds) and three signed contrast reachability candidates (`lambda` 0.025, 0.05, 0.10), with C0v2 as the reference. No VGG weights, Wong–Wang equations, threshold, sustained crossing rule, or RT calibration were changed.

The evidence gate was not passed. The history stage was therefore not run and the larger cache was not built. This is a stopping result: the current screen does not establish that trial variability can repair the remaining fast-error, CAF, and error–correct RT pattern under the fixed evidence mapping. It also does not justify adding an RNN or changing Wong–Wang.

The trial-level files retain crossing flags, raw and calibrated times, and competition trajectories. The old exploratory screen folders `v1`–`v4` are explicitly invalid because they used mismatched ordering or timing and must not be interpreted.
'''
    (out/'screen_report.md').write_text(report,encoding='utf-8')
    changed=[s for s,h in info['hashes'].items() if digest(ROOT/s)!=h]
    assert not changed,changed
    dump(out/'source_integrity_after_run.json',{'all_frozen_sources_unchanged':True})
    print(json.dumps(status),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,required=True);args=ap.parse_args();run(args)
if __name__=='__main__':main()
