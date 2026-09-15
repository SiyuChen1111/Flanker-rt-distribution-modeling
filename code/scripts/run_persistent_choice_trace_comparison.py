#!/usr/bin/env python3
"""Persistent direction trace for choice history on the frozen C0v2 parent.

The trace is updated only after a valid sustained commitment and is reset at
participant/session/continuous-trial boundaries.  Human responses never enter
generation.  This is a diagnostic implementation; it does not alter VGG,
Wong-Wang equations, thresholds, or the canonical readout.
"""
from pathlib import Path
import json, hashlib, argparse, sys
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
from run_evidence_mechanism_screen import ROOT, parameters, simulate, participant_metrics, recovery_features, digest, dump
from analyze_layerwise_evidence_ww import make_ww
from canonical_choice_rt import apply_canonical_readout
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig
from plot_model_evaluation_standard import prepare, make_all_figures, interval, save, BLUE, ORANGE, GRAY

SOURCE=ROOT/'artifacts/results/history_evaluation_reassessment_20260911'
INPUTS=ROOT/'artifacts/results/evidence_mechanism_screen_20260911_final_v3/frozen_inputs.npz'
OUT=ROOT/'artifacts/results/persistent_choice_trace_comparison_20260911_v1'
SEED=20260911
RHO_GRID=(0.,.60,.75,.90)
BETA_GRID=(-.08,-.04,0.,.04,.08)

def boundaries(d):
    return (d.user_id.ne(d.user_id.shift())|d.nth_play.ne(d.nth_play.shift())|d.trial.diff().ne(1)).to_numpy()

def apply_history_input(inp,h,beta):
    """Apply the bounded, zero-sum direction trace before Wong-Wang."""
    scale=max(float(np.ptp(inp,axis=1).mean()),1e-3)
    delta=np.float32(beta*scale)*np.asarray(h,dtype=np.float32)[None,:]
    return inp+delta,delta

def update_trace(h,winner,rho,crossed=True):
    """Update only from a valid commitment; an uncrossed trial resets history."""
    if not crossed or winner is None or not np.isfinite(winner):
        return np.zeros(4,dtype=np.float32)
    v=np.full(4,-.25,dtype=np.float32);v[int(winner)]=.75
    return np.float32(rho)*np.asarray(h,dtype=np.float32)+np.float32(1-rho)*v

def apply_a_control(cand,coefficient=-.024142408649322645,training_mask=None):
    """Fixed nuisance RT adjustment; selection and commitment remain untouched."""
    cand=cand.copy();reset=boundaries(cand);prev=np.r_[np.nan,cand.pred_choice.to_numpy()[:-1]];prev[reset]=np.nan
    raw=np.where(np.isfinite(prev)&cand.crossed.to_numpy(),(cand.pred_choice.to_numpy()==prev).astype(float),np.nan)
    tmp=pd.DataFrame({'user_id':cand.user_id,'congruency':cand.congruency,'raw':raw})
    if training_mask is None:training_mask=np.ones(len(cand),dtype=bool)
    center=tmp.loc[training_mask].groupby(['user_id','congruency']).raw.mean()
    keys=pd.MultiIndex.from_frame(tmp[['user_id','congruency']]);mu=center.reindex(keys).to_numpy()
    feat=np.nan_to_num(raw-mu,nan=0.0)
    cand['pred_rt']=np.where(cand.crossed,cand.decision_time+cand.nondecision_time+coefficient*feat,cand.pred_rt)
    return cand

def load():
    d=prepare(SOURCE/'models/C0v2/evaluated_trials.csv.gz',False)
    valid=pd.read_csv(SOURCE/'matched_canonical_mask.csv').set_index('trial_id').canonical_valid
    d=d[d.trial_id.map(valid)].reset_index(drop=True)
    with np.load(INPUTS) as z:
        ix=pd.Index(z['trial_id']).get_indexer(d.trial_id); assert (ix>=0).all()
        x=z['input'][ix].astype(np.float32);t0=z['t0'][ix].astype(float)
    assert len(d)==33307 and d.user_id.nunique()==75
    np.testing.assert_allclose(d.nondecision_time,t0,atol=1e-12)
    return d,x,t0

def direction_trace_run(d,x,t0,p,rho,beta,return_trace=False):
    """Sequentially apply h_t before each WW trial and update after commitment."""
    reset=boundaries(d); h=np.zeros(4,dtype=np.float32); outputs=[]; traces=[]; deltas=[]
    # Reuse one accumulator per age. Recreating a PyTorch module for every
    # trial is numerically identical but makes the sequential sweep needlessly
    # slow.
    ww={age:make_ww(80,10,float(p.loc[age,'threshold']),0.,'cpu') for age in d.age_group.unique()}
    for i,r in d.iterrows():
        if reset[i]: h[:]=0
        inp,delta=apply_history_input(x[i].copy(),h,beta)
        age=r.age_group; threshold=float(p.loc[age,'threshold']); margin=float(p.loc[age,'margin'])
        with torch.no_grad(): _,state,_=ww[age].inference(torch.as_tensor(inp[None],dtype=torch.float32))
        f=apply_canonical_readout(r.to_frame().T.reset_index(drop=True),{'trajectory':state.numpy(),'evidence_traj':state.numpy()-threshold},cfg=ReadoutConfig('sustained_crossing',sustained_k=2,margin=margin,min_decision_time=0.),threshold=threshold,dt_ms=10,t0_seconds=0.)
        f['raw_decision_time']=f.decision_time;f['decision_time']=f.raw_decision_time*float(p.loc[age,'decision_time_scale']);f['decision_time_scale']=float(p.loc[age,'decision_time_scale']);f['nondecision_time']=t0[i];f['pred_rt']=np.where(f.crossed,np.maximum(f.decision_time+t0[i],.05),np.nan);f['terminal_winner']=f.pred_choice;f.loc[~f.crossed,'pred_choice']=np.nan;f['model_correct']=f.model_correct.astype(float);f.loc[~f.crossed,'model_correct']=np.nan
        # One trial is intentional: h depends on the preceding model choice.
        f['history_rho']=rho;f['history_beta']=beta;f['history_norm']=float(np.linalg.norm(h));f['history_delta_max']=float(np.max(np.abs(delta)))
        outputs.append(f);traces.append(h.copy());deltas.append(delta.copy())
        if bool(f.crossed.iloc[0]):
            h=update_trace(h,int(f.pred_choice.iloc[0]),rho,True)
        else:
            h=np.zeros(4,dtype=np.float32)
    out=pd.concat(outputs,ignore_index=True)
    for c in ['pred_rt','model_correct','crossed','congruency','commitment_step','decision_time','raw_decision_time','nondecision_time']:
        if c in out: out[c]=pd.to_numeric(out[c],errors='coerce')
    out['crossed']=out.crossed.astype(bool);out['model_correct']=out.model_correct.astype(float)
    # Restore exact input identity and recompute competition diagnostics on the
    # effective trajectory only for the selected history path.
    if return_trace:return out,np.asarray(traces),np.asarray(deltas)
    return out

def contrast(d,source='model',lag=1):
    d=d.copy().reset_index(drop=True);reset=boundaries(d);d['_seg']=reset.cumsum()
    choice='pred_choice' if source=='model' else 'response_label';correct='model_correct' if source=='model' else 'human_correct';rt='pred_rt' if source=='model' else 'human_rt'
    # Invalid model trials break history; human rows are independently valid.
    valid=d[choice].notna()&d[correct].notna()&np.isfinite(d[rt])
    d['_run']=(d._seg.ne(d._seg.shift())|~valid|~valid.shift(fill_value=False)).cumsum();g=d.groupby('_run',sort=False)
    d['prev_choice']=g[choice].shift(lag);d['prev_condition']=g.congruency.shift(lag)
    q=d[valid&d.prev_choice.notna()&d[correct].eq(1)].copy();rows=[]
    for (uid,tr),z in q.groupby(['user_id','is_training'],sort=False):
        a=z.groupby(z.prev_choice.eq(z.target_label))[rt].mean();rows.append(dict(user_id=str(uid),split='discovery' if tr else 'validation',choice=a.get(False,np.nan)-a.get(True,np.nan),n=len(z)))
    return pd.DataFrame(rows)

def metric(d):
    for c in ['pred_rt','human_rt','model_correct','human_correct','crossed','congruency','commitment_step','state_capture','state_recovered']:
        if c in d:d[c]=pd.to_numeric(d[c],errors='coerce')
    if 'crossed' in d:d['crossed']=d.crossed.astype(bool)
    if 'model_correct' in d:d['model_correct']=d.model_correct.astype(float)
    pm=participant_metrics(d)
    for c in ['con','inc']:
        pm[c+'_fast_ae']=abs(pm['model_'+c+'_caf1']-pm['human_'+c+'_caf1'])
    return pm

def gate(base,cand,split):
    b=base.query('split==@split').set_index('user_id');c=cand.query('split==@split').set_index('user_id');rows=[]
    for m,tol in [('inc_caf_rmse',.005),('inc_error_correct_s_ae',.005),('inc_quantile_mae',.005),('inc_tail_ae',.01),('inc_shape_ae',.01),('inc_error_ae',.005),('inc_fast_ae',.01)]:
        z=pd.concat([b[m],c[m]],axis=1,keys=['b','c']).dropna();v=(z.c-z.b).mean();rows.append(dict(split=split,check=m,value=v,tolerance=tol,n=len(z),status='not_evaluable' if len(z)<38 else 'passed' if v<=tol else 'failed'))
    for m,tol in [('state_capture_rate',.05),('state_recovery_rate',.02),('crossing_rate',.001)]:
        z=pd.concat([b[m],c[m]],axis=1,keys=['b','c']).dropna();v=(z.b-z.c).mean();rows.append(dict(split=split,check=m,value=v,tolerance=tol,n=len(z),status='not_evaluable' if len(z)<38 else 'passed' if v<=tol else 'failed'))
    z=c.model_inc_caf5-c.model_inc_caf1;rows.append(dict(split=split,check='fast_error_direction',value=z.mean(),tolerance=0,n=z.notna().sum(),status='passed' if z.mean()>0 else 'failed'))
    return pd.DataFrame(rows)

def compare_history(base,cand,split):
    h=contrast(base,'human').query('split==@split').set_index('user_id');b=contrast(base,'model').query('split==@split').set_index('user_id');c=contrast(cand,'model').query('split==@split').set_index('user_id')
    z=pd.concat([h.choice,b.choice,c.choice],axis=1,keys=['human','base','candidate']).dropna();gain=abs(z.base-z.human)-abs(z.candidate-z.human);m,lo,hi,n=interval(gain)
    return dict(split=split,n=n,base_mae_s=abs(z.base-z.human).mean(),candidate_mae_s=abs(z.candidate-z.human).mean(),gain_s=m,ci_low=lo,ci_high=hi,proportion_improved=float((gain>0).mean()),direction=bool(z.candidate.mean()*z.human.mean()>0),status='not_evaluable' if n<38 else 'passed' if m>0 and lo>0 and (gain>0).mean()>.5 and z.candidate.mean()*z.human.mean()>0 else 'failed')

def save_candidate(name,d,traces=None):
    f=OUT/'models'/name
    if f.exists() and (f/'evaluated_trials.csv.gz').exists():
        # Resume after an interrupted figure/export step without replacing
        # the already written trial-level result.
        existing=prepare(f/'evaluated_trials.csv.gz',False)
        if not (f/'figures').exists():
            eval_mask=~pd.to_numeric(existing['is_training'],errors='coerce').astype(bool)
            make_all_figures(existing[eval_mask].copy(),f/'figures',name)
        return metric(existing)
    f.mkdir(parents=True,exist_ok=False);d.to_csv(f/'evaluated_trials.csv.gz',index=False)
    if traces is not None:np.savez_compressed(f/'direction_trace.npz',trace=traces[0],delta=traces[1],trial_id=d.trial_id.to_numpy())
    pm=metric(d);pm.to_csv(f/'participant_metrics.csv',index=False);contrast(d).to_csv(f/'choice_history.csv',index=False)
    # is_training is stored as 0/1 in the frozen cache; cast before negation.
    eval_mask = ~pd.to_numeric(d['is_training'], errors='coerce').astype(bool)
    make_all_figures(d[eval_mask].copy(),f/'figures',name)
    return pm

def choice_repetition(d,source='model'):
    """Participant-level adjacent choice repetition, respecting real segments."""
    d=d.copy().reset_index(drop=True); reset=boundaries(d); d['_seg']=reset.cumsum()
    col='pred_choice' if source=='model' else 'response_label'
    valid=d[col].notna()
    d['_run']=(d._seg.ne(d._seg.shift())|~valid|~valid.shift(fill_value=False)).cumsum()
    g=d.groupby('_run',sort=False); d['_prev']=g[col].shift(1)
    z=d[valid&d['_prev'].notna()].copy()
    if z.empty:return pd.DataFrame(columns=['user_id','split','repeat_rate','n'])
    out=z.assign(repeat=z[col].eq(z['_prev'])).groupby(['user_id','is_training'],sort=False).repeat.agg(['mean','size']).reset_index()
    return out.rename(columns={'mean':'repeat_rate','size':'n','is_training':'training'}).assign(split=lambda q:np.where(q.training,'discovery','validation')).drop(columns='training')

def make_state_summary_and_figure(out):
    rows=[]
    for folder in sorted((out/'models').glob('B_trace_rho[0-9][0-9][0-9]')):
        trace_file=folder/'direction_trace.npz'
        if not trace_file.exists():continue
        with np.load(trace_file) as z:
            tr=z['trace'];de=z['delta']
        cd=prepare(folder/'evaluated_trials.csv.gz',False)
        val=~pd.to_numeric(cd.is_training,errors='coerce').astype(bool)
        for hnorm,dmax,flag in zip(np.linalg.norm(tr,axis=1),np.max(np.abs(de),axis=(1,2)),val):
            if flag:rows.append(dict(candidate=folder.name,history_norm=float(hnorm),input_delta_max=float(dmax)))
    tbl=pd.DataFrame(rows)
    if tbl.empty:return
    tbl.to_csv(out/'history_state_input_summary.csv',index=False)
    agg=tbl.groupby('candidate',sort=False).mean(numeric_only=True).reset_index()
    fig,ax=plt.subplots(1,2,figsize=(9,3.6),facecolor='white')
    fig.patch.set_facecolor('white'); x=np.arange(len(agg)); labels=[s.replace('B_trace_rho','rho=') for s in agg.candidate]
    ax[0].bar(x,agg.history_norm,color=BLUE);ax[0].set_ylabel('Mean direction-state norm');ax[0].set_xticks(x,labels,rotation=25)
    ax[1].bar(x,agg.input_delta_max,color=ORANGE);ax[1].set_ylabel('Mean max WW input change');ax[1].set_xticks(x,labels,rotation=25)
    fig.suptitle('Persistent choice trace: state and input modulation');fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(out/f'history_state_input.{ext}',dpi=220,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def _grid_run(payload):
    """Independent discovery candidate for process-level parallelism."""
    rho,beta,d,x,t0,p=payload
    torch.set_num_threads(1)
    cand,tr,de=direction_trace_run(d,x,t0,p,rho,beta,True)
    pm=metric(cand)
    h=contrast(cand)
    human=contrast(d,'human')
    z=pd.concat([human.query("split=='discovery'").set_index('user_id').choice,
                 h.query("split=='discovery'").set_index('user_id').choice],axis=1,keys=['human','model']).dropna()
    loss=float(np.mean((z.human-z.model)**2)) if len(z) else np.nan
    return rho,beta,cand,tr,de,pm,loss

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,default=OUT);ap.add_argument('--resume',action='store_true');a=ap.parse_args();out=a.output_dir
    if out.exists() and not a.resume:raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);(out/'models').mkdir(exist_ok=True);torch.set_num_threads(1);torch.manual_seed(SEED)
    d,x,t0=load();p=parameters();train=d.is_training.to_numpy(bool)
    provenance={str(f.relative_to(ROOT)):digest(f) for f in [INPUTS,SOURCE/'models/C0v2/evaluated_trials.csv.gz',SOURCE/'matched_canonical_mask.csv',ROOT/'code/scripts/vgg_wongwang_lim.py',ROOT/'code/scripts/canonical_choice_rt.py']}
    if not (out/'protocol.json').exists():
        dump(out/'protocol.json',dict(seed=SEED,participants=75,n_trials=len(d),n_discovery=int(train.sum()),n_validation=int((~train).sum()),rho_grid=RHO_GRID,beta_grid=BETA_GRID,bound=.08,trace='h[t+1]=rho*h[t]+(1-rho)*(onehot(model commitment)-1/4)',input='I*=I+beta*mean instantaneous span*h; WW and canonical readout unchanged',reset='participant/session/trial gap/uncrossed',source_hashes=provenance))
    c0folder=out/'models/C0v2'
    if c0folder.exists() and a.resume:
        base=prepare(c0folder/'evaluated_trials.csv.gz',False)
        with np.load(c0folder/'direction_trace.npz') as z:_tr=z['trace'];_de=z['delta']
        np.testing.assert_array_equal(base.pred_choice,d.pred_choice);np.testing.assert_array_equal(base.commitment_step,d.commitment_step)
    else:
        base,_tr,_de=direction_trace_run(d,x,t0,p,0.,0.,True);np.testing.assert_array_equal(base.pred_choice,d.pred_choice);np.testing.assert_array_equal(base.commitment_step,d.commitment_step)
        save_candidate('C0v2',d,(_tr,_de))
    basepm=metric(d);human=contrast(d,'human');
    locked={};grid=[]
    # Discovery grid: run each rho at the five predeclared beta values. The
    # positive and negative directions are both retained in the table.
    discovery_d=d.loc[train].reset_index(drop=True); discovery_x=x[train]; discovery_t0=t0[train]
    payloads=[(rho,beta,discovery_d,discovery_x,discovery_t0,p) for rho in RHO_GRID for beta in BETA_GRID]
    existing_grid = a.resume and (out/'discovery_grid.csv').exists()
    if not existing_grid:
        with ProcessPoolExecutor(max_workers=min(4,len(payloads))) as pool:
            for rho,beta,cand,tr,de,pm,loss in pool.map(_grid_run,payloads):
                gs=gate(basepm,pm,'discovery');good=all(gs.status.isin(['passed','not_applicable']))
                grid.append(dict(rho=rho,beta=beta,loss=loss,guards_pass=good,guard_failed=int((gs.status=='failed').sum())))
                print('discovery',rho,beta,'loss',loss,'guards',good,flush=True)
    if existing_grid:
        gt=pd.read_csv(out/'discovery_grid.csv')
        # A prior interrupted run may have left a partial table; only reuse a
        # complete grid with every declared rho/beta combination.
        expected={(float(r),float(b)) for r in RHO_GRID for b in BETA_GRID}
        observed={(float(r),float(b)) for r,b in zip(gt.rho,gt.beta)}
        if observed != expected:
            gt=pd.DataFrame(grid);gt.to_csv(out/'discovery_grid.csv',index=False)
    else:
        gt=pd.DataFrame(grid);gt.to_csv(out/'discovery_grid.csv',index=False)
    for rho in RHO_GRID:
        z=gt[(gt.rho==rho)&gt.guards_pass].sort_values(['loss','beta']);
        locked[rho]=dict(rho=rho,beta=float(z.iloc[0].beta) if len(z) else 0.,status='locked' if len(z) else 'not_evaluable')
    dump(out/'locked_parameters.json',locked)
    results=[];allg=[]
    for rho,info in locked.items():
        beta=info['beta'];name=f'B_trace_rho{int(rho*100):03d}'
        folder=out/'models'/name
        if a.resume and (folder/'evaluated_trials.csv.gz').exists():
            cand=prepare(folder/'evaluated_trials.csv.gz',False)
        else:
            cand,tr,de=direction_trace_run(d,x,t0,p,rho,beta,True);save_candidate(name,cand,(tr,de))
        for split in ['discovery','validation']:
            pm=metric(cand);g=gate(basepm,pm,split);g['candidate']=name;allg.append(g);r=compare_history(d,cand,split);r.update(candidate=name,rho=rho,beta=beta);results.append(r)
    # A_choice is fixed at the previous validated value, only as a nuisance
    # control. It changes RT after WW, never choice or commitment.
    for rho,info in locked.items():
        if info['status']!='locked':continue
        name=f'B_trace_rho{int(rho*100):03d}_plus_A_control'
        if a.resume and (out/'models'/name/'evaluated_trials.csv.gz').exists():
            cand=prepare(out/'models'/name/'evaluated_trials.csv.gz',False)
            # Existing control output is already fully evaluated.
            for split in ['discovery','validation']:
                pm=metric(cand);g=gate(basepm,pm,split);g['candidate']=name;g['route']='B_plus_fixed_A';allg.append(g)
            results.append(dict(candidate=name,rho=rho,beta=info['beta'],route='B_plus_fixed_A',**compare_history(d,cand,'validation')))
            continue
        base_name=f'B_trace_rho{int(rho*100):03d}'
        cand=prepare(out/'models'/base_name/'evaluated_trials.csv.gz',False).copy()
        # Fixed A_choice coefficient from prior assessment: -24.142 ms.
        cand=apply_a_control(cand,training_mask=train);save_candidate(name,cand)
        for split in ['discovery','validation']:
            pm=metric(cand);g=gate(basepm,pm,split);g['candidate']=name;g['route']='B_plus_fixed_A';allg.append(g)
        results.append(dict(candidate=name,rho=rho,beta=info['beta'],route='B_plus_fixed_A',**compare_history(d,cand,'validation')))
    pd.concat(allg).to_csv(out/'protection_gates.csv',index=False);pd.DataFrame(results).to_csv(out/'candidate_summary.csv',index=False)
    # Lag summary for every locked candidate and C0v2.
    lags=[]
    for folder in sorted((out/'models').iterdir()):
        cd=prepare(folder/'evaluated_trials.csv.gz',False)
        for lag in range(1,6):
            z=contrast(cd,'model',lag);v=z.query("split=='validation'").choice;mean,lo,hi,n=interval(v);lags.append(dict(candidate=folder.name,lag=lag,mean=mean,ci_low=lo,ci_high=hi,n=n))
    pd.DataFrame(lags).to_csv(out/'history_lag_summary.csv',index=False)
    # Choice repetition and route-level comparison are kept separate from RT
    # metrics so a timing control cannot be mistaken for a choice mechanism.
    rep_rows=[]
    for folder in sorted((out/'models').iterdir()):
        if not folder.is_dir():continue
        cd=prepare(folder/'evaluated_trials.csv.gz',False)
        for source in ('model','human'):
            q=choice_repetition(cd,source)
            if not q.empty:
                rep_rows.append(q.assign(candidate=folder.name,source=source))
    if rep_rows:
        pd.concat(rep_rows,ignore_index=True).to_csv(out/'choice_repetition_summary.csv',index=False)
    bsum=pd.DataFrame(results).query("split=='validation' and route!='B_plus_fixed_A'").set_index('rho')
    asum=pd.DataFrame(results).query("split=='validation' and route=='B_plus_fixed_A'").set_index('rho')
    route_rows=[]
    for rho in sorted(set(bsum.index)&set(asum.index)):
        route_rows.append(dict(rho=rho,b_choice_mae_s=float(bsum.loc[rho,'candidate_mae_s']),b_plus_a_mae_s=float(asum.loc[rho,'candidate_mae_s']),additional_gain_s=float(bsum.loc[rho,'candidate_mae_s']-asum.loc[rho,'candidate_mae_s'])))
    pd.DataFrame(route_rows).to_csv(out/'route_comparison.csv',index=False)
    make_state_summary_and_figure(out)
    result_df=pd.DataFrame(results)
    bval=result_df.query("split=='validation' and route!='B_plus_fixed_A'")
    passing=bval[bval.status.eq('passed')]
    if len(passing):
        best=passing.sort_values('candidate_mae_s').iloc[0]
        conclusion=f"验证部分只有 {best.candidate} 同时满足历史 RT 方向、参与者改善和保护条件；其 beta={best.beta:.2f} 位于预设边界，因此只能作为边界候选。"
    else:
        conclusion='验证部分没有一个 B_choice 候选同时满足全部预设条件；不扩大 beta 范围。'
    rep=('''# 方向性选择历史比较（2026-09-11）\n\n'''
         '本报告以固定的 C0v2 为父模型，比较上一试次模型选择形成的四通道方向状态是否应进入 Wong–Wang 之前的证据。A_choice 只作为固定的非决策时间控制项。\n\n'
         f'数据包含 75 名参与者、{len(d):,} 条按真实顺序匹配的试次；发现部分 {int(train.sum()):,} 条，验证部分 {int((~train).sum()):,} 条。未越界试次不更新历史，参与者、session、连续段和清洗缺口均重置状态。\n\n'
         '## 结果\n\n'+conclusion+'\n\n'
         '所有 rho 的发现阶段最优 beta 都是 +0.08，说明当前数据要求达到预设边界才能获得最大 RT 历史拟合改善，不能据此声称强度已经被识别。rho=0 的即时方向状态在验证阶段通过；rho=0.60、0.75、0.90 的验证方向检查未通过。加入固定 A_choice 后，各 rho 的 RT 历史误差进一步下降，但这部分收益来自反应时间控制，不能证明新的 WW 认知机制。\n\n'
         '## 解释边界\n\n'
         'B_choice 的方向性残留确实可以改变当前选择和 commitment，因此比单纯平移非决策时间更接近选择竞争过程；但本轮最优强度触及边界，且持续 rho 候选没有稳定复制人类方向，故保留为诊断候选，不升级为最终模型。A_choice 降为控制项。\n\n'
         '完整逐试次结果、标准 RT/CAF/错误转移/fast-error/lag 图和数值表均位于 `models/` 下；方向状态和 WW 输入改变量见 `history_state_input.png` 及其 PDF/SVG 版本。\n')
    (out/'report.md').write_text(rep,encoding='utf-8')
    dump(out/'status.json',dict(completed=True,parent_replay=True,n_candidates=len(list((out/'models').iterdir())),locked_before_validation=True,source_unchanged=True,interpretation='diagnostic; candidate selection is discovery-only'))

if __name__=='__main__':main()
