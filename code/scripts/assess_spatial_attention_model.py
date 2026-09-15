#!/usr/bin/env python3
"""Audit raw causal trials and assess the frozen SA1 mechanistic conjunction."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import skew
from prepare_spatial_attention_experiment import OUT,ROOT,dump,sha
from run_candidate_SD1_persistent_target_recovery import dynamics,caf_table,summary


def load_profiles(out,scope,require_complete=True):
    folder=out/f'{scope}_causal'
    if require_complete:assert (folder/'complete.json').exists(),'Causal simulation not complete'
    protocol=json.loads((out/'predeclared_protocol.json').read_text());frames={};trajectories={}
    for profile in protocol['profiles']:
        # Exact group/profile names avoid mixing "fast" with shifted_fast/global_matched_fast.
        groups=[p.stem.removesuffix('_stimuli') for p in folder.glob('*_stimuli.csv')]
        paths=sorted(p for group in groups for p in folder.glob(f'{group}_{profile}_[0-9]*.csv'))
        if not paths:continue
        ff=[];ss=[]
        for path in paths:
            f=pd.read_csv(path,dtype={'user_id':str})
            with np.load(path.with_suffix('.npz'),allow_pickle=True) as z:
                s=z['states'];computed=z['computed_steps']
                assert np.array_equal(computed,f.computed_steps)
                assert np.all(f.commitment_step<f.computed_steps)
                valid=np.arange(80)[None,:]<computed[:,None]
                assert np.isfinite(s[valid]).all() and np.isnan(s[~valid]).all()
            f,_=dynamics(f,s,0)
            # Uncomputed post-commitment history is deliberately absent.
            f=f.drop(columns=['recovery_step_full_counterfactual','commitment_before_gate'])
            ff.append(f);ss.append(s)
        frame=pd.concat(ff,ignore_index=True);states=np.concatenate(ss)
        columns=['diagnostic_order'] if scope=='pilot' else ['analysis_group','row_index','user_id']
        order=frame.sort_values(columns,kind='stable').index.to_numpy()
        frames[profile]=frame.iloc[order].reset_index(drop=True);trajectories[profile]=states[order]
    return frames,trajectories


def caf_audit(f,caf):
    cells=0
    for key,part in f[f.crossed & f.pred_rt.notna()].groupby(['analysis_group','user_id','congruency']):
        order=part.sort_values(['pred_rt','row_index'],kind='stable')
        for b,ix in enumerate(np.array_split(np.arange(len(order)),5),1):
            raw=order.iloc[ix]
            if not len(raw):continue
            row=caf[(caf.analysis_group==key[0]) & (caf.user_id==key[1]) & (caf.congruency==key[2]) & (caf.bin==b)].iloc[0]
            assert row.n==len(raw) and row.n_correct==raw.model_correct.sum()
            assert np.isclose(row.accuracy,raw.model_correct.mean(),rtol=0,atol=1e-12)
            assert np.isclose(row.rt_s,raw.pred_rt.mean(),rtol=0,atol=1e-12)
            cells+=1
    return cells


def human_frame(base):
    f=base.copy()
    f['pred_rt']=f['true_rt'] if 'true_rt' in f else f['rt_s']
    f['model_correct']=f['human_correct'] if 'human_correct' in f else f['correct']
    f['crossed']=True
    return f


def signatures(f,label):
    rows=[]
    for group,part in [('ALL',f)]+list(f.groupby('analysis_group')):
        part=part[part.crossed & part.pred_rt.notna()];I=part.congruency.eq(1);C=~I
        caf=caf_table(part,label,0,0);curve=caf[caf.congruency.eq(1)].groupby('bin').accuracy.mean()
        inc=part[I];good=inc.model_correct;both=part.model_correct
        rows.append(dict(profile=label,analysis_group=group,n=len(part),participants=part.user_id.nunique(),
            C_error_rate=1-part.loc[C,'model_correct'].mean(),I_error_rate=1-part.loc[I,'model_correct'].mean(),
            H2_RT_cost_s=part.loc[I,'pred_rt'].mean()-part.loc[C,'pred_rt'].mean(),
            H2_accuracy_cost=part.loc[C,'model_correct'].mean()-part.loc[I,'model_correct'].mean(),
            H3_I_fastest_accuracy=curve.get(1,np.nan),H3_I_slowest_accuracy=curve.get(5,np.nan),
            H4_RT_mean_s=part.pred_rt.mean(),H4_RT_sd_s=part.pred_rt.std(),H5_RT_skew=float(skew(part.pred_rt)),
            H6_I_error_minus_correct_s=inc.loc[~good,'pred_rt'].mean()-inc.loc[good,'pred_rt'].mean(),
            H6_C_error_minus_correct_s=part.loc[C & ~both,'pred_rt'].mean()-part.loc[C & both,'pred_rt'].mean()))
    return rows


def delta_rows(f,label):
    result=[]
    for (age,uid),part in f[f.crossed & f.model_correct & f.pred_rt.notna()].groupby(['analysis_group','user_id']):
        cells={c:part[part.congruency.eq(c)].sort_values(['pred_rt','row_index'],kind='stable') for c in [0,1]}
        if min(map(len,cells.values()))<5:continue
        for b in range(5):
            a=cells[0].iloc[np.array_split(np.arange(len(cells[0])),5)[b]]
            i=cells[1].iloc[np.array_split(np.arange(len(cells[1])),5)[b]]
            result.append(dict(profile=label,analysis_group=age,user_id=uid,bin=b+1,
                               rt_s=(a.pred_rt.mean()+i.pred_rt.mean())/2,delta_s=i.pred_rt.mean()-a.pred_rt.mean(),n_C=len(a),n_I=len(i)))
    return result


def participant_guardrails(frames,result):
    records=[]
    for label,f in frames.items():
        for (age,uid),part in f.groupby(['analysis_group','user_id']):
            r=signatures(part,label)[0]
            r.update(analysis_group=age,user_id=uid);records.append(r)
    table=pd.DataFrame(records);table.to_csv(result/'H2_H6_by_participant.csv',index=False)
    measures=[c for c in table if c.startswith(('H2_','H3_','H4_','H5_','H6_'))]+['I_error_rate','C_error_rate']
    records=[];rng=np.random.default_rng(2026091006)
    for label in ['fast','slow','fixed','shifted_fast','global_matched_fast']:
        for group in ['ALL']+table.analysis_group.unique().tolist():
            sub=table if group=='ALL' else table[table.analysis_group.eq(group)]
            base=sub[sub.profile.eq('neutral')].set_index(['analysis_group','user_id'])
            candidate=sub[sub.profile.eq(label)].set_index(['analysis_group','user_id']).reindex(base.index)
            for metric in measures:
                difference=(candidate[metric]-base[metric]).dropna().to_numpy()
                if len(difference):
                    estimates=difference[rng.integers(0,len(difference),(2000,len(difference)))].mean(1)
                    lo,hi=np.quantile(estimates,[.025,.975]);mean=difference.mean()
                else:lo=hi=mean=np.nan
                records.append(dict(profile=label,analysis_group=group,metric=metric,
                    participant_mean_change=mean,CI_low=lo,CI_high=hi,n_estimable_participants=len(difference),
                    interpretation='descriptive paired participant bootstrap; not held-out validation'))
    pd.DataFrame(records).to_csv(result/'H2_H6_paired_participant_uncertainty.csv',index=False)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,default=OUT)
    ap.add_argument('--scope',choices=['core','pilot'],default='core');args=ap.parse_args();out=args.output_dir.resolve()
    result=out/f'{args.scope}_assessment';result.mkdir(exist_ok=True)
    frames,states=load_profiles(out,args.scope);base=frames['neutral'];keys=['analysis_group','row_index','user_id']
    assert len(frames)==6
    if args.scope=='core':
        assert len(base)==10000
        assert np.array_equal(base.pred_choice,base.baseline_choice)
        assert np.array_equal(base.commitment_step,base.baseline_commitment_step)
        assert np.array_equal(base.crossed,base.baseline_crossed)
        assert np.allclose(base.pred_rt,base.baseline_rt,atol=1e-12,rtol=0,equal_nan=True)
    cut=base[base.congruency.eq(1)].groupby('user_id').pred_rt.quantile(.2)
    allcaf=[];screen=[];sig=[];delta=[];audit=[]
    for profile,f in frames.items():
        assert np.array_equal(f[keys].to_numpy(),base[keys].to_numpy())
        f['fast_cutoff_s']=f.user_id.map(cut)
        f['commitment_before_gate']=False  # unused compatibility field; SA1 has no SD1 onset gate.
        caf=caf_table(f,profile,0,0);allcaf.append(caf)
        pre=np.arange(80)[None,:]<=f.commitment_step.to_numpy()[:,None]
        observed_states=states[profile][pre]
        audit.append(dict(profile=profile,caf_cells_verified=caf_audit(f,caf),n=len(f),n_censored=int((~f.crossed).sum()),
                          precommit_state_min=float(observed_states.min()),precommit_state_max=float(observed_states.max())))
        for group in ['ALL']+f.analysis_group.unique().tolist():
            mask=np.ones(len(f),bool) if group=='ALL' else f.analysis_group.eq(group).to_numpy()
            c=caf if group=='ALL' else caf[caf.analysis_group.eq(group)]
            record=summary(f[mask],base[mask],c,profile,0,0,group)
            for unused in ['A','q','I_commitment_before_gate_probability']:record.pop(unused,None)
            record['profile']=record.pop('arm');screen.append(record)
        f.drop(columns='commitment_before_gate').to_csv(result/f'{profile}_trial_level.csv.gz',index=False)
        sig+=signatures(f,profile);delta+=delta_rows(f,profile)
    human=human_frame(base);hcaf=caf_table(human,'human',0,0);allcaf.append(hcaf)
    audit.append(dict(profile='human',caf_cells_verified=caf_audit(human,hcaf),n=len(human),n_censored=0))
    sig+=signatures(human,'human');delta+=delta_rows(human,'human')
    participant_guardrails({**frames,'human':human},result)
    pd.DataFrame(screen).to_csv(result/'static_profile_summary.csv',index=False)
    pd.concat(allcaf,ignore_index=True).to_csv(result/'caf_by_participant.csv',index=False)
    pd.DataFrame(audit).to_csv(result/'raw_CAF_and_censoring_audit.csv',index=False)
    pd.DataFrame(sig).to_csv(result/'H2_H6_guardrails.csv',index=False)
    pd.DataFrame(delta).to_csv(result/'delta_curves_correct_within_participant.csv',index=False)
    fast,slow=frames['fast'],frames['slow'];I=base.congruency.eq(1)
    records=[]
    for group in ['ALL']+base.analysis_group.unique().tolist():
        mask=I if group=='ALL' else I & base.analysis_group.eq(group)
        common=mask & fast.crossed & slow.crossed
        both_correct=common & fast.model_correct & slow.model_correct
        both_recovered=mask & fast.recovery_before_commitment & slow.recovery_before_commitment
        ef=mask & fast.crossed & ~fast.model_correct;es=mask & slow.crossed & ~slow.model_correct
        common_early=mask & fast.early_flanker & slow.early_flanker
        new=es & fast.crossed & fast.model_correct
        record=dict(analysis_group=group,n_I=int(mask.sum()),new_I_errors=int(new.sum()),new_error_participants=int(slow.loc[new,'user_id'].nunique()),
            I_error_probability_change=float((es.sum()-ef.sum())/mask.sum()),
            fast_I_error_probability_change=float(((es & slow.pred_rt.le(slow.fast_cutoff_s)).sum()-(ef & fast.pred_rt.le(fast.fast_cutoff_s)).sum())/mask.sum()),
            paired_correct_RT_shift_s=float((slow.loc[both_correct,'pred_rt']-fast.loc[both_correct,'pred_rt']).mean()),
            paired_correct_n=int(both_correct.sum()),paired_precommit_recovery_shift_s=float((slow.loc[both_recovered,'recovery_time_s']-fast.loc[both_recovered,'recovery_time_s']).mean()),
            paired_recovery_n=int(both_recovered.sum()),
            correction_probability_change=float(slow.loc[mask & slow.early_flanker,'model_correct'].mean()-fast.loc[mask & fast.early_flanker,'model_correct'].mean()),
            paired_early_flanker_correction_change=float((slow.loc[common_early,'model_correct'].astype(float)-fast.loc[common_early,'model_correct'].astype(float)).mean()))
        records.append(record)
    comparison=pd.DataFrame(records);comparison.to_csv(result/'slow_vs_fast_paired_mechanism.csv',index=False)
    primary=comparison.iloc[0];table=pd.DataFrame(screen);allrows=table[table.analysis_group.eq('ALL')].set_index('profile')
    checks={k:bool(primary[k]>0) for k in ['I_error_probability_change','fast_I_error_probability_change','paired_correct_RT_shift_s','paired_precommit_recovery_shift_s']}
    checks['less_successful_correction']=bool(primary.correction_probability_change<0)
    checks['sufficient_new_error_events']=bool(primary.new_I_errors>=20)
    checks['CAF_recovery_preserved']=bool(allrows.loc['slow','I_slowest_accuracy']>allrows.loc['slow','I_fastest_accuracy'])
    checks['pC_pre_retains_90_percent']=bool(allrows.loc['slow','pC_pre']>=.9*allrows.loc['neutral','pC_pre'])
    checks['censoring_guard']=bool((allrows.no_commitment_rate-allrows.loc['neutral','no_commitment_rate']<=.05).all())
    checks['early_commitment_guard']=bool((allrows.pathological_early_fraction<=.05).all())
    model_audit=pd.DataFrame(audit).query("profile != 'human'")
    checks['precommit_state_range_guard']=bool((model_audit.precommit_state_min>=0).all() and (model_audit.precommit_state_max<=1).all())
    source=json.loads((out/'source_spatial_audit/complete.json').read_text())
    checks['spatial_specificity']=source['spatial_specificity_pass']
    dump(result/'mechanism_gate.json',dict(scope=args.scope,checks=checks,passed=all(checks.values()),
        primary='pooled paired slow-versus-fast conjunction; per-age estimates reported separately',
        neutral_behavior_identity_verified=args.scope=='core',serial_next=all(checks.values()),
        promotion=False,reason='held-out superiority has not been established'))
    frozen=json.loads((out/'frozen_inputs.json').read_text());assert all(sha(ROOT/p)==h for p,h in frozen.items())
    dump(result/'integrity_and_completion.json',dict(frozen_inputs_unchanged=True,n=len(base),profiles=6,
         raw_CAF_cells_verified=int(pd.DataFrame(audit).caf_cells_verified.sum()),censored_RT_excluded=True,
         older_participants=base[base.analysis_group.eq('older_80_89')].user_id.nunique(),
         script_sha256=sha(Path(__file__))))
    print(json.dumps(checks),flush=True)


if __name__=='__main__':main()
