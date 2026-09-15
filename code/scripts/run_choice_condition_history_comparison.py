#!/usr/bin/env python3
"""Frozen-parent choice/condition history comparison; no human inputs in generation."""
from pathlib import Path
import argparse,json,itertools
import numpy as np
import pandas as pd
import torch
from scipy.optimize import lsq_linear
from run_evidence_mechanism_screen import ROOT,parameters,simulate,participant_metrics,recovery_features,digest,dump
from plot_model_evaluation_standard import prepare,make_all_figures,interval,save,BLUE,ORANGE,GRAY
import matplotlib.pyplot as plt

SOURCE=ROOT/'artifacts/results/history_evaluation_reassessment_20260911'
INPUTS=ROOT/'artifacts/results/evidence_mechanism_screen_20260911_final_v3/frozen_inputs.npz'
OUT=ROOT/'artifacts/results/choice_condition_history_comparison_20260911_v1'
SEED=20260911
FAMILIES={'choice':['choice'],'condition':['condition'],'joint':['choice','condition']}
GRID=[(a,k) for a,k in itertools.product([-.1,-.05,0,.05,.1],repeat=2) if abs(a)+abs(k)<=.10000001]


def boundaries(d):
    return (d.user_id.ne(d.user_id.shift())|d.nth_play.ne(d.nth_play.shift())|d.trial.diff().ne(1)).to_numpy()


def load_data():
    basefile=SOURCE/'models/C0v2/evaluated_trials.csv.gz'
    d=prepare(basefile,False);mask=pd.read_csv(SOURCE/'matched_canonical_mask.csv').set_index('trial_id').canonical_valid
    d=d[d.trial_id.map(mask)].reset_index(drop=True)
    assert len(d)==33307 and d.user_id.nunique()==75
    assert d.groupby(['user_id','nth_play']).is_training.nunique().eq(1).all()
    with np.load(INPUTS) as z:
        ids=pd.Index(z['trial_id']);ix=ids.get_indexer(d.trial_id)
        assert ids.is_unique and (ix>=0).all()
        x=z['input'][ix].copy();t0=z['t0'][ix].copy()
    np.testing.assert_allclose(d.nondecision_time,t0,atol=1e-12)
    return d,x,t0


def sequence_pairs(d,source,lag=1,shuffle=False):
    """Rows in true segment order; missing intermediate response breaks pairing."""
    q=d.copy().reset_index(drop=True);q['_segment']=boundaries(q).cumsum()
    if shuffle:
        order=np.arange(len(q));rng=np.random.default_rng(SEED)
        for ix in q.groupby('_segment',sort=False).indices.values():order[ix]=rng.permutation(ix)
        q=q.iloc[order].reset_index(drop=True)
    choice='response_label' if source=='human' else 'pred_choice'
    correct='human_correct' if source=='human' else 'model_correct'
    rt='human_rt' if source=='human' else 'pred_rt'
    valid=q[choice].notna()&q[correct].notna()
    # Keep the artificial permutation sequence; never sort by old trial after shuffle.
    q['_run']=(q._segment.ne(q._segment.shift())|~valid|~valid.shift(fill_value=False)).cumsum()
    g=q.groupby('_run',sort=False)
    q['prev_choice']=g[choice].shift(lag);q['prev_condition']=g.congruency.shift(lag)
    q['current_correct']=q[correct];q['current_rt']=q[rt]
    return q[valid & q.prev_choice.notna()].copy()


def contrast_table(d,source,lag=1,shuffle=False,rt_override=None):
    q=sequence_pairs(d,source,lag,shuffle)
    if rt_override is not None:
        mapping=pd.Series(np.asarray(rt_override),index=d.trial_id)
        q['current_rt']=q.trial_id.map(mapping)
    rows=[]
    for (uid,train),g in q.groupby(['user_id','is_training'],sort=False):
        h=g[g.current_correct.eq(1)&np.isfinite(g.current_rt)].copy()
        h['align']=h.prev_choice.eq(h.target_label).astype(int)
        row=dict(user_id=str(uid),split='discovery' if train else 'validation',source=source,lag=lag,shuffled=shuffle,n_pairs=len(g))
        means=h.groupby('align').current_rt.agg(['mean','size'])
        ok=all(i in means.index and means.loc[i,'size']>=10 for i in [0,1])
        row['choice']=means.loc[0,'mean']-means.loc[1,'mean'] if ok else np.nan
        row['choice_min_cell_n']=min([means.loc[i,'size'] if i in means.index else 0 for i in [0,1]])
        means=h.groupby(['prev_condition','congruency']).current_rt.agg(['mean','size'])
        cells=[(0,0),(0,1),(1,0),(1,1)];ok=all(i in means.index and means.loc[i,'size']>=10 for i in cells)
        row['condition']=(means.loc[(0,1),'mean']-means.loc[(0,0),'mean'])-(means.loc[(1,1),'mean']-means.loc[(1,0),'mean']) if ok else np.nan
        row['condition_min_cell_n']=min([means.loc[i,'size'] if i in means.index else 0 for i in cells]);rows.append(row)
    return pd.DataFrame(rows)


def ndt_features(d,means=None):
    reset=boundaries(d);valid=d.crossed.to_numpy(bool);ch=d.pred_choice.to_numpy(float);co=d.congruency.to_numpy(int)
    prev=np.r_[np.nan,ch[:-1]];pv=np.r_[False,valid[:-1]]&~reset
    r=np.where(pv&valid,(ch==prev).astype(float),np.nan)
    q=np.where(~reset,(2*np.r_[0,co[:-1]]-1)*(2*co-1),np.nan).astype(float)
    z=pd.DataFrame({'user_id':d.user_id,'congruency':co,'choice':r,'condition':q})
    if means is None:means=z.loc[d.is_training.to_numpy()].groupby(['user_id','congruency'])[['choice','condition']].mean()
    mu=means.reindex(pd.MultiIndex.from_frame(z[['user_id','congruency']]))
    a=z[['choice','condition']].to_numpy()-mu.to_numpy()
    if np.any(np.isfinite(z[['choice','condition']].to_numpy())&~np.isfinite(mu.to_numpy())):raise ValueError('No discovery centering cell')
    return np.nan_to_num(a,nan=0),means


def apply_ndt(d,features,b):
    out=d.copy();delay=d.nondecision_time.to_numpy()+features@np.asarray(b)
    if not np.isfinite(delay).all() or np.any(delay<=0):raise ValueError('Nonpositive non-decision time')
    out['nondecision_time']=delay;out['pred_rt']=np.where(out.crossed,out.decision_time+delay,np.nan)
    return out


def fit_ndt(discovery,features,human,families):
    base=contrast_table(discovery,'model').set_index('user_id')
    h=human[human.split.eq('discovery')].set_index('user_id')
    derivatives=[contrast_table(discovery,'model',rt_override=features[:,j]).set_index('user_id') for j in range(2)]
    matrices=[];targets=[];counts={}
    for fam in families:
        ids=base.index.intersection(h.index);ok=base.loc[ids,fam].notna()&h.loc[ids,fam].notna()
        ids=ids[ok];counts[fam]=len(ids)
        if len(ids)<38:return None,{'status':'not_evaluable','paired_counts':counts}
        cols=[0 if f=='choice' else 1 for f in families]
        matrix=np.column_stack([derivatives[j].loc[ids,fam] for j in cols])
        matrices.append(matrix/np.sqrt(len(ids)));targets.append((h.loc[ids,fam]-base.loc[ids,fam]).to_numpy()/np.sqrt(len(ids)))
    fit=lsq_linear(np.vstack(matrices),np.concatenate(targets),bounds=(-.04,.04),tol=1e-12)
    if not fit.success:raise RuntimeError('NDT fitting failed')
    b=np.zeros(2)
    for i,f in enumerate(families):b[0 if f=='choice' else 1]=fit.x[i]
    return b,{'status':'fitted','paired_counts':counts,'b_seconds':b.tolist(),'at_boundary':bool((abs(b)>=.04-1e-7).any())}


def evidence_adjust(x,previous_choice,previous_condition,ac,ak):
    assert abs(ac)+abs(ak)<=.10000001
    x=np.asarray(x,np.float32);out=x.copy();span=np.ptp(x,axis=2)
    pc=np.asarray(previous_choice,float);pk=np.asarray(previous_condition,float)
    c=np.zeros((len(x),4),np.float32);valid=np.isfinite(pc)
    c[valid]=np.eye(4,dtype=np.float32)[pc[valid].astype(int)]-.25
    q=np.where(np.isfinite(pk),2*pk-1,0).astype(np.float32)
    w=np.maximum(1-np.arange(x.shape[1],dtype=np.float32)*.01/.10,0)
    out += np.float32(ac)*span[:,:,None]*c[:,None,:]
    out -= np.float32(ak)*q[:,None,None]*w[None,:,None]*(x-x.mean(2,keepdims=True))
    delta=out-x
    np.testing.assert_allclose(delta.sum(2),0,atol=3e-6)
    assert (abs(delta)<=.100001*span[:,:,None]+3e-6).all()
    return out


def choose_precomputed(d,alternatives,previous_slots):
    reset=boundaries(d);last=np.nan;pick=np.zeros(len(d),int)
    for i in range(len(d)):
        if reset[i]:last=np.nan
        slot=4 if not np.isfinite(last) else int(last)
        j=previous_slots.index(slot) if slot in previous_slots else 0
        pick[i]=j;f=alternatives[j]
        last=float(f.pred_choice.iloc[i]) if bool(f.crossed.iloc[i]) else np.nan
    result=alternatives[0].copy()
    for j,f in enumerate(alternatives):result.loc[pick==j]=f.loc[pick==j]
    return result,pick


def run_ww(d,x,t0,p,ac,ak):
    """Enumerate previous-choice inputs, then select through autonomous recursion.

    WW resets each trial: conditional lookup equals sequential inference exactly.
    Previous condition is exogenous; model previous choice is selected recursively.
    """
    reset=boundaries(d);pk=np.r_[np.nan,d.congruency.to_numpy(float)[:-1]];pk[reset]=np.nan
    slots=[0,1,2,3,4] if ac else [4];frames=[];traces=[]
    for slot in slots:
        pc=np.full(len(d),float(slot) if slot<4 else np.nan);pc[reset]=np.nan
        xx=evidence_adjust(x,pc,pk,ac,ak);f,states=simulate(d,xx,p,t0)
        n=np.arange(len(d));tg=d.target_label.to_numpy(int);fl=d.flanker_label.to_numpy(int)
        frames.append(f);traces.append({'input_gap':xx[n,:,tg]-xx[n,:,fl],'state_gap':states[n,:,tg]-states[n,:,fl]})
    result,pick=choose_precomputed(d,frames,slots);gaps={k:traces[0][k].copy() for k in traces[0]}
    for j,trace in enumerate(traces):
        for k in gaps:gaps[k][pick==j]=trace[k][pick==j]
    for typ in ['input','state']:
        for k,v in recovery_features(gaps[typ+'_gap'],result.commitment_step).items():result[typ+'_'+k]=v
        result.loc[~result.crossed,typ+'_recovery_raw_s']=np.nan
    return result,gaps


def metric_frame(d):
    pm=participant_metrics(d)
    for label in ['con','inc']:
        pm[label+'_fast_ae']=abs(pm['model_'+label+'_caf1']-pm['human_'+label+'_caf1'])
    return pm


def guards(base,candidate,split):
    b=base[base.split.eq(split)].set_index('user_id');c=candidate[candidate.split.eq(split)].set_index('user_id');rows=[]
    guardspec=[(f'{label}_{m}',tol) for label in ['con','inc'] for m,tol in [('caf_rmse',.005),('fast_ae',.01),('error_correct_s_ae',.005),('quantile_mae',.005),('tail_ae',.01),('shape_ae',.01),('error_ae',.005)]]
    for metric,tol in guardspec:
        pair=pd.concat([b[metric],c[metric]],axis=1,keys=['base','cand']).dropna()
        # Congruent RT gap is structurally absent when the parent has no errors.
        optional=metric=='con_error_correct_s_ae' and b[metric].notna().sum()==0
        val=(pair.cand-pair.base).mean();status='not_applicable' if optional else 'not_evaluable' if len(pair)<38 else 'passed' if val<=tol else 'failed'
        rows.append(dict(split=split,check='preserve_'+metric,value=val,tolerance=tol,n=len(pair),status=status))
    for metric,tol in [('state_capture_rate',.05),('state_recovery_rate',.02),('crossing_rate',.001)]:
        pair=pd.concat([b[metric],c[metric]],axis=1,keys=['base','cand']).dropna();val=(pair.base-pair.cand).mean()
        rows.append(dict(split=split,check='preserve_'+metric,value=val,tolerance=tol,n=len(pair),status='not_evaluable' if len(pair)<38 else 'passed' if val<=tol else 'failed'))
    for name,values in [('fast_error_direction',c.model_inc_caf5-c.model_inc_caf1),('errors_faster',-c.model_inc_error_correct_s)]:
        v=values.dropna();rows.append(dict(split=split,check=name,value=v.mean(),tolerance=0,n=len(v),status='not_evaluable' if len(v)<38 else 'passed' if v.mean()>0 else 'failed'))
    return pd.DataFrame(rows)


def combined_status(status):
    status=list(status)
    return 'not_evaluable' if 'not_evaluable' in status else 'failed' if 'failed' in status else 'passed'


def primary_gates(human,base,candidate,families,split):
    h=human[human.split.eq(split)].set_index('user_id');b=base[base.split.eq(split)].set_index('user_id');c=candidate[candidate.split.eq(split)].set_index('user_id');rows=[];details=[]
    for f in families:
        pair=pd.concat([h[f],b[f],c[f]],axis=1,keys=['human','base','cand']).dropna()
        eb=abs(pair.base-pair.human);ec=abs(pair.cand-pair.human);gain=eb-ec
        mean,lo,hi,n=interval(gain);direction=bool(pair.cand.mean()*pair.human.mean()>0)
        passed=ec.mean()<=.95*eb.mean() and (gain>1e-12).mean()>.5 and lo>0 and direction
        rows.append(dict(split=split,family=f,n=n,base_mae_s=eb.mean(),candidate_mae_s=ec.mean(),gain_s=mean,ci_low=lo,ci_high=hi,proportion_improved=(gain>1e-12).mean(),direction_match=direction,human_effect_s=pair.human.mean(),model_effect_s=pair.cand.mean(),status='not_evaluable' if n<38 else 'passed' if passed else 'failed'))
        for uid in pair.index:details.append(dict(split=split,family=f,user_id=uid,human_effect_s=pair.loc[uid,'human'],base_effect_s=pair.loc[uid,'base'],candidate_effect_s=pair.loc[uid,'cand'],gain_s=gain.loc[uid]))
    return pd.DataFrame(rows),pd.DataFrame(details)


def selection_loss(human,model,families):
    h=human[human.split.eq('discovery')].set_index('user_id');m=model[model.split.eq('discovery')].set_index('user_id');errors=[]
    for f in families:
        pair=pd.concat([h[f],m[f]],axis=1,keys=['h','m']).dropna()
        if len(pair)<38:return np.nan
        errors.append(np.mean((pair.h-pair.m)**2))
    return float(np.mean(errors))


def write_candidate(folder,d,gaps):
    folder.mkdir(parents=True,exist_ok=True);d.to_csv(folder/'evaluated_trials.csv.gz',index=False)
    np.savez_compressed(folder/'competition_trajectories.npz',trial_id=d.trial_id.to_numpy(),**gaps)


def read_candidate(folder):
    d=prepare(folder/'evaluated_trials.csv.gz',False)
    with np.load(folder/'competition_trajectories.npz') as z:gaps={k:z[k].copy() for k in ['input_gap','state_gap']}
    return d,gaps


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,default=OUT);a=parser.parse_args();out=a.output_dir
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);torch.set_num_threads(1);torch.manual_seed(SEED)
    d,x,t0=load_data();p=parameters();train=d.is_training.to_numpy(bool)
    sourcefiles=[INPUTS,SOURCE/'models/C0v2/evaluated_trials.csv.gz',SOURCE/'matched_canonical_mask.csv',ROOT/'code/scripts/vgg_wongwang_lim.py',ROOT/'code/scripts/canonical_choice_rt.py']
    provenance={str(f.relative_to(ROOT)):digest(f) for f in sourcefiles}
    dump(out/'protocol.json',dict(seed=SEED,source_sha256=provenance,n=len(d),n_discovery=int(train.sum()),n_validation=int((~train).sum()),participants=75,grid=GRID,ndt_bounds_seconds=[-.04,.04],min_correct_cell=10,min_participants=38,primary='paired MAE >=5% reduction; majority improve; paired bootstrap lower CI >0; direction; each joint target separately',guard_spec='CAF RMSE .005; fastest CAF AE .01; RT gap AE .005 s; quantile AE .005 s; tail and shape AE .010 s; error rate AE .005; capture .05; recovery .02; crossing .001',congruent_gap='not applicable if parent has no congruent errors; all other guards required',selection='discovery only; NDT bounded least squares; WW guarded fixed grid; no validation reselection',source_units='raw WW seconds, calibrated decision_time = raw * .27',permutation='one fixed within-segment whole-row shuffle of outputs; not causal evidence',limits='reused participants and explored data; no independent confirmation'))
    dump(out/'status.json',{'completed':False,'phase':'parent_replay'})
    baseline,gaps=run_ww(d,x,t0,p,0,0)
    for c in ['pred_choice','pred_rt','commitment_step','crossed']:
        np.testing.assert_allclose(baseline[c],d[c],equal_nan=True,atol=1e-7)
    write_candidate(out/'models/C0v2',d,gaps);print('C0v2 replay passed',flush=True)
    human=contrast_table(d,'human');basehist=contrast_table(d,'model');basepm=metric_frame(d)
    human.to_csv(out/'human_primary_contrasts.csv',index=False);basehist.to_csv(out/'baseline_primary_contrasts.csv',index=False)
    features,means=ndt_features(d);means.to_csv(out/'discovery_centering_means.csv')
    locked={};selection=[];all_guards=[]
    for family,fs in FAMILIES.items():
        b,info=fit_ndt(d.loc[train].reset_index(drop=True),features[train],human,fs)
        name='A_'+family
        if b is None:locked[name]=dict(route='A',family=family,status='not_evaluable',**info);continue
        cand=apply_ndt(d,features,b)
        for c in ['pred_choice','commitment_step','crossed','decision_time']:np.testing.assert_array_equal(cand[c],d[c])
        write_candidate(out/'models'/name,cand,gaps);locked[name]=dict(route='A',family=family,**info)
        print(name,info,flush=True)
    # Materialize only discovery WW grid records before selecting configurations.
    gridinfo=[]
    for idx,(ac,ak) in enumerate(GRID):
        folder=out/'discovery_grid'/f'g{idx:02d}'
        if ac==ak==0:gd=d.loc[train].reset_index(drop=True);gg={k:v[train] for k,v in gaps.items()}
        else:gd,gg=run_ww(d.loc[train].reset_index(drop=True),x[train],t0[train],p,ac,ak)
        write_candidate(folder,gd,gg);pm=metric_frame(gd);gh=contrast_table(gd,'model');guard=guards(basepm,pm,'discovery');guard['grid_id']=idx;all_guards.append(guard)
        eligible=combined_status(guard.status)=='passed'
        for fam,fs in FAMILIES.items():
            allowed=(ak==0 if fam=='choice' else ac==0 if fam=='condition' else True)
            gridinfo.append(dict(grid_id=idx,ac=ac,ak=ak,family=fam,allowed=allowed,guards_pass=eligible,loss=selection_loss(human,gh,fs)))
        print('WW discovery',idx,ac,ak,'guards',eligible,flush=True)
    gridtab=pd.DataFrame(gridinfo);gridtab.to_csv(out/'discovery_grid_selection.csv',index=False)
    pd.concat(all_guards).to_csv(out/'discovery_grid_guards.csv',index=False)
    for fam in FAMILIES:
        z=gridtab[gridtab.family.eq(fam)&gridtab.allowed&gridtab.guards_pass&gridtab.loss.notna()].copy();name='B_'+fam
        if z.empty:locked[name]=dict(route='B',family=fam,status='not_evaluable',reason='No evaluable discovery configuration satisfies guards');continue
        z['norm']=abs(z.ac)+abs(z.ak);minimum=z.loss.min();near=z[z.loss<=minimum+1e-15].sort_values(['norm','grid_id']);r=near.iloc[0]
        locked[name]=dict(route='B',family=fam,status='locked',ac=float(r.ac),ak=float(r.ak),grid_id=int(r.grid_id),discovery_loss=float(r.loss))
    dump(out/'locked_parameters.json',locked);lockhash=digest(out/'locked_parameters.json')
    # Validation generation begins only after all parameters have been frozen.
    valcache={}
    for name,info in locked.items():
        if info['route']!='B' or info['status']!='locked':continue
        key=(info['ac'],info['ak'])
        if key not in valcache:valcache[key]=run_ww(d.loc[~train].reset_index(drop=True),x[~train],t0[~train],p,*key)
        vd,vg=valcache[key];gd,gg=read_candidate(out/'discovery_grid'/f"g{info['grid_id']:02d}")
        full=pd.concat([gd,vd],ignore_index=True);order=pd.Index(full.trial_id).get_indexer(d.trial_id);full=full.iloc[order].reset_index(drop=True)
        fg={k:np.concatenate([gg[k],vg[k]])[order] for k in gg};write_candidate(out/'models'/name,full,fg)
        print(name,'validation generated',key,flush=True)
    primaries=[];details=[];guardrows=[];decisions=[];historyrows=[]
    for folder in sorted((out/'models').iterdir()):
        name=folder.name;cd,cg=read_candidate(folder);pm=metric_frame(cd);pm.to_csv(folder/'participant_metrics.csv',index=False)
        history=contrast_table(cd,'model');history.to_csv(folder/'primary_contrasts.csv',index=False)
        for source in ['human','model']:
            for shuffled in [False,True]:
                for lag in range(1,6):historyrows.append(contrast_table(cd,source,lag,shuffled).assign(candidate=name))
        if name!='C0v2':
            for split in ['discovery','validation']:
                pg,dt=primary_gates(human,basehist,history,FAMILIES[locked[name]['family']],split);pg['candidate']=name;dt['candidate']=name;primaries.append(pg);details.append(dt)
                gs=guards(basepm,pm,split);gs['candidate']=name;guardrows.append(gs)
                status=combined_status(list(pg.status)+list(gs.status))
                decisions.append(dict(candidate=name,split=split,status=status,route=locked[name]['route']))
        make_all_figures(cd[~cd.is_training].copy(),folder/'figures',name,folder/'competition_trajectories.npz')
        print(name,'evaluated and plotted',flush=True)
    for name,info in locked.items():
        if info['status']=='not_evaluable':decisions.append(dict(candidate=name,split='validation',status='not_evaluable',route=info['route']))
    pd.concat(primaries).to_csv(out/'primary_gates.csv',index=False);dt=pd.concat(details);dt.to_csv(out/'participant_improvements.csv',index=False);pd.concat(guardrows).to_csv(out/'protection_gates.csv',index=False)
    decisions=pd.DataFrame(decisions);decisions.to_csv(out/'candidate_decisions.csv',index=False)
    histories=pd.concat(historyrows);histories.to_csv(out/'history_lag_participant_values.csv',index=False)
    summary=[]
    for keys,g in histories.groupby(['candidate','source','split','shuffled','lag']):
        for f in FAMILIES['joint']:
            mean,lo,hi,n=interval(g[f]);summary.append(dict(zip(['candidate','source','split','shuffled','lag'],keys),family=f,mean=mean,ci_low=lo,ci_high=hi,n=n))
    hs=pd.DataFrame(summary);hs.to_csv(out/'history_lag_summary.csv',index=False)
    comparisons=[]
    for fam,fs in FAMILIES.items():
        for f in fs:
            a=dt[(dt.candidate=='A_'+fam)&dt.split.eq('validation')&dt.family.eq(f)].set_index('user_id')
            b=dt[(dt.candidate=='B_'+fam)&dt.split.eq('validation')&dt.family.eq(f)].set_index('user_id')
            ids=a.index.intersection(b.index);diff=abs(a.loc[ids,'candidate_effect_s']-a.loc[ids,'human_effect_s'])-abs(b.loc[ids,'candidate_effect_s']-b.loc[ids,'human_effect_s'])
            mean,lo,hi,n=interval(diff);comparisons.append(dict(family=fam,target=f,A_minus_B_absolute_error_s=mean,ci_low=lo,ci_high=hi,n=n))
    cp=pd.DataFrame(comparisons);cp.to_csv(out/'route_comparison.csv',index=False);plot_extra(out,hs,dt,cp)
    assert digest(out/'locked_parameters.json')==lockhash
    assert all(digest(ROOT/k)==v for k,v in provenance.items())
    dump(out/'status.json',dict(completed=True,n=len(d),n_discovery=int(train.sum()),n_validation=int((~train).sum()),participants=75,parent_replay=True,source_unchanged=True,locked_before_validation=True,retained=decisions.loc[decisions.split.eq('validation')&decisions.status.eq('passed'),'candidate'].tolist(),no_new_errors_required=True))


def plot_extra(out,hs,dt,cp):
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,f in zip(axes,['choice','condition']):
        for name,col,style in [('C0v2',GRAY,'--'),('A_'+f,BLUE,'-'),('B_'+f,ORANGE,'-')]:
            z=hs[hs.candidate.eq(name)&hs.source.eq('model')&hs.split.eq('validation')&~hs.shuffled&hs.family.eq(f)]
            ax.plot(z.lag,z['mean']*1000,style,marker='o',color=col,label=name)
        z=hs[hs.candidate.eq('C0v2')&hs.source.eq('human')&hs.split.eq('validation')&~hs.shuffled&hs.family.eq(f)]
        ax.errorbar(z.lag,z['mean']*1000,yerr=[(z['mean']-z.ci_low)*1000,(z.ci_high-z['mean'])*1000],color='black',marker='o',label='Human')
        ax.set(title=f+' history',xlabel='Lag (trials)',ylabel='Correct RT contrast (ms)',xticks=range(1,6));ax.legend(frameon=False,fontsize=8)
    fig.tight_layout();save(fig,out,'history_rt_comparison')
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,(name,g) in zip(axes.flat,dt[dt.split.eq('validation')].groupby('candidate')):
        for f,col in [('choice',BLUE),('condition',ORANGE)]:
            v=g[g.family.eq(f)].gain_s*1000
            if len(v):ax.hist(v,bins=15,alpha=.5,color=col,label=f)
        ax.axvline(0,color=GRAY);ax.set(title=name,xlabel='Paired fit improvement (ms)',ylabel='Participants');ax.legend(frameon=False)
    fig.tight_layout();save(fig,out,'participant_improvements')
    fig,ax=plt.subplots(figsize=(9,4));y=cp.A_minus_B_absolute_error_s*1000
    ax.errorbar(np.arange(len(cp)),y,yerr=[y-cp.ci_low*1000,cp.ci_high*1000-y],fmt='o',color=BLUE,capsize=4);ax.axhline(0,color=GRAY);ax.set(xticks=range(len(cp)),xticklabels=cp.family+'/'+cp.target,ylabel='A minus B absolute fit error (ms)',title='Paired route comparison; positive favours B');fig.tight_layout();save(fig,out,'route_comparison')

if __name__=='__main__':main()
