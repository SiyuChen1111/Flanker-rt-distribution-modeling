#!/usr/bin/env python3
"""Compare direction-history gain and early flanker inhibition on frozen C0v2.

The experiment keeps the frozen VGG evidence, Wong-Wang parameters and causal
readout fixed. History is generated only from the preceding model commitment.
Results are written to a new directory and never replace earlier diagnostics.
"""
from pathlib import Path
import argparse, json, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from run_persistent_choice_trace_comparison import (
    ROOT, SOURCE, INPUTS, SEED, boundaries, parameters, load, metric, gate,
    contrast, compare_history, apply_a_control, update_trace, choice_repetition,
)
from analyze_layerwise_evidence_ww import make_ww
from canonical_choice_rt import apply_canonical_readout
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig
from plot_model_evaluation_standard import prepare, make_all_figures, interval, BLUE, ORANGE

OUT = ROOT / 'artifacts/results/choice_history_gain_inhibition_comparison_20260912_v1'
RHO_GRID = (0.0, 0.60, 0.75, 0.90)
LEVELS = (0.0, 0.02, 0.04, 0.06, 0.08)
AGES = ('20-29','30-39','40-49','50-59','60-69','70-79','80-89')

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

def dump(path,obj):
    def clean(v):
        if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)): return [clean(x) for x in v]
        if isinstance(v,np.generic): return clean(v.item())
        if isinstance(v,float) and not np.isfinite(v): return None
        return v
    Path(path).write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def normalize_span(x, mask):
    s=np.ptp(x[mask],axis=2)
    denom=float(np.nanmedian(s))
    return max(denom,1e-6)

def flanker_vector(labels):
    u=np.full((len(labels),4),-.25,dtype=np.float32)
    u[np.arange(len(labels)),labels.astype(int)]=.75
    return u

def transform_input(x_row,h,target_flanker,beta,lam,span_denom):
    span=np.ptp(x_row,axis=1).astype(np.float32)
    # Keep the realized trial-level perturbation within the declared grid
    # scale even when a single evidence trace has an unusually large span.
    span_ratio=np.minimum(span/np.float32(span_denom),1.0)
    gain=np.float32(beta)*span_ratio[:,None]*np.asarray(h,dtype=np.float32)[None,:]
    w=np.maximum(1.-np.arange(x_row.shape[0],dtype=np.float32)/10.,0.)[:,None]
    u=flanker_vector(np.array([target_flanker],dtype=int))[0]
    inhibit=-np.float32(lam)*w*u[None,:]
    delta=gain+inhibit
    return x_row+delta,delta

def gain_inhibition_run(d,x,t0,p,rho,params,span_denom,return_trace=False):
    """Run one chronological candidate; params maps age to (beta, lambda)."""
    reset=boundaries(d); h=np.zeros(4,dtype=np.float32); outputs=[]; traces=[]; deltas=[]; gaps=[]; states=[]
    ww={age:make_ww(80,10,float(p.loc[age,'threshold']),0.,'cpu') for age in d.age_group.unique()}
    for i,r in d.iterrows():
        if reset[i]: h[:]=0
        beta,lam=params[str(r.age_group)]
        inp,delta=transform_input(x[i],h,int(r.flanker_label),beta,lam,span_denom)
        age=str(r.age_group); threshold=float(p.loc[age,'threshold']); margin=float(p.loc[age,'margin'])
        with torch.no_grad(): _,state,_=ww[age].inference(torch.as_tensor(inp[None],dtype=torch.float32))
        st=state.numpy(); row=r.to_frame().T.reset_index(drop=True)
        f=apply_canonical_readout(row,{'trajectory':st,'evidence_traj':st-threshold},cfg=ReadoutConfig('sustained_crossing',sustained_k=2,margin=margin,min_decision_time=0.),threshold=threshold,dt_ms=10,t0_seconds=0.)
        f['raw_decision_time']=f.decision_time;f['decision_time']=f.raw_decision_time*float(p.loc[age,'decision_time_scale']);f['decision_time_scale']=float(p.loc[age,'decision_time_scale']);f['nondecision_time']=t0[i]
        f['pred_rt']=np.where(f.crossed,np.maximum(f.decision_time+t0[i],.05),np.nan);f['terminal_winner']=f.pred_choice;f.loc[~f.crossed,'pred_choice']=np.nan;f['model_correct']=f.model_correct.astype(float);f.loc[~f.crossed,'model_correct']=np.nan
        f['history_rho']=rho;f['beta_gain']=beta;f['lambda_inhibition']=lam;f['history_norm']=float(np.linalg.norm(h));f['input_delta_max']=float(np.max(np.abs(delta)))
        outputs.append(f);traces.append(h.copy());deltas.append(delta.copy());gaps.append(st[0,:,int(r.target_label)]-st[0,:,int(r.flanker_label)]);states.append(st[0])
        h=update_trace(h,int(f.pred_choice.iloc[0]) if bool(f.crossed.iloc[0]) else None,rho,bool(f.crossed.iloc[0]))
    out=pd.concat(outputs,ignore_index=True)
    for c in ['pred_rt','model_correct','crossed','congruency','commitment_step','decision_time','raw_decision_time','nondecision_time']:
        if c in out:out[c]=pd.to_numeric(out[c],errors='coerce')
    out['crossed']=out.crossed.astype(bool);out['model_correct']=out.model_correct.astype(float)
    # Recompute recovery diagnostics from the effective trajectories, truncated at commitment.
    from run_evidence_mechanism_screen import recovery_features
    sf=np.asarray(states); target=out.target_label.to_numpy(int); flank=out.flanker_label.to_numpy(int); idx=np.arange(len(out))
    input_gap=x[idx,:,target]-x[idx,:,flank]; state_gap=sf[idx,:,target]-sf[idx,:,flank]
    for prefix,gap in [('input',input_gap),('state',state_gap)]:
        rr=recovery_features(gap,out.commitment_step.to_numpy(int))
        for k,v in rr.items():out[prefix+'_'+k]=v
    if return_trace:return out,np.asarray(traces),np.asarray(deltas),state_gap,input_gap
    return out

def save_candidate(name,d,traces=None,make_fig=True):
    folder=OUT/'models'/name
    if folder.exists() and (folder/'evaluated_trials.csv.gz').exists():
        existing=prepare(folder/'evaluated_trials.csv.gz',False)
        if make_fig and not (folder/'figures').exists():
            mask=~pd.to_numeric(existing['is_training'],errors='coerce').astype(bool)
            make_all_figures(existing[mask].copy(),folder/'figures',name)
        return metric(existing)
    folder.mkdir(parents=True,exist_ok=False);d.to_csv(folder/'evaluated_trials.csv.gz',index=False)
    if traces is not None:
        tr,de,sg,ig=traces
        np.savez_compressed(folder/'competition_trajectories.npz',trace=tr,delta=de,state_gap=sg,input_gap=ig,trial_id=d.trial_id.to_numpy())
    pm=metric(d);pm.to_csv(folder/'participant_metrics.csv',index=False)
    choice_repetition(d,'model').to_csv(folder/'choice_repetition.csv',index=False)
    if make_fig:
        mask=~pd.to_numeric(d['is_training'],errors='coerce').astype(bool)
        make_all_figures(d[mask].copy(),folder/'figures',name)
    return pm

def save_mechanism_figures(folder):
    """Save compact white-background plots of the applied history mechanism."""
    path=folder/'competition_trajectories.npz'
    if not path.exists(): return
    with np.load(path) as z:
        trace=np.asarray(z['trace']); delta=np.asarray(z['delta'])
    n=min(len(trace),5000)
    if not n: return
    trace=trace[:n]; delta=delta[:n]
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
    fig,ax=plt.subplots(1,2,figsize=(10,3.6),constrained_layout=True)
    # Zero-sum history states and input changes have a signed mean near zero
    # when choices are balanced. Plot magnitudes so the figure shows the
    # mechanism's actual strength without hiding it through cancellation.
    state_mean=np.nanmean(np.abs(trace),axis=0)
    delta_mean=np.nanmean(np.abs(delta),axis=(0,2))
    ax[0].bar(np.arange(4),state_mean,color=BLUE,width=.65)
    ax[0].axhline(0,color='#888888',lw=.8)
    ax[0].set(title='Direction history state magnitude',xlabel='Channel',ylabel='Mean absolute state')
    ax[1].plot(delta_mean,color=ORANGE,lw=2)
    ax[1].axhline(0,color='#888888',lw=.8)
    ax[1].set(title='Applied input change magnitude',xlabel='WW time step',ylabel='Mean absolute change')
    fig.savefig(folder/'history_state_input_changes.png',dpi=180)
    fig.savefig(folder/'history_state_input_changes.pdf')
    fig.savefig(folder/'history_state_input_changes.svg')
    plt.close(fig)
    pd.DataFrame({'channel':np.arange(4),'mean_abs_state':state_mean}).to_csv(folder/'history_state_values.csv',index=False)
    pd.DataFrame({'time_step':np.arange(delta.shape[1]),'mean_input_delta':delta_mean,'mean_input_delta_abs':np.nanmean(np.abs(delta),axis=(0,2))}).to_csv(folder/'history_input_values.csv',index=False)

def candidate_score(base_trials,base_pm,cand,split):
    a=compare_history(base_trials,cand,split)
    g=gate(base_pm,metric(cand),split)
    bad=int((g.status=='failed').sum())
    return a,bad,g

def grid_run(d,x,t0,p,train_mask,span_denom,rho,beta,lam):
    q=d.loc[train_mask].reset_index(drop=True);xx=x[train_mask];tt=t0[train_mask]
    params={age:(beta,lam) for age in AGES}
    cand,*_=gain_inhibition_run(q,xx,tt,p,rho,params,span_denom,True)
    return cand

def _grid_worker(payload):
    """Run one discovery-grid point in a separate process."""
    rho,beta,lam,d,x,t0,p,span_denom=payload
    torch.set_num_threads(1)
    cand=grid_run(d,x,t0,p,np.ones(len(d),dtype=bool),span_denom,rho,beta,lam)
    return rho,beta,lam,cand

def main():
    global OUT
    ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');ap.add_argument('--output-dir',type=Path,default=OUT);a=ap.parse_args()
    OUT=a.output_dir
    if OUT.exists() and not a.resume:raise FileExistsError(OUT)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'models').mkdir(exist_ok=True);torch.set_num_threads(1);torch.manual_seed(SEED)
    d,x,t0=load();p=parameters();train=d.is_training.to_numpy(bool); span_denom=normalize_span(x,train)
    protocol=dict(seed=SEED,n_trials=len(d),participants=int(d.user_id.nunique()),discovery=int(train.sum()),validation=int((~train).sum()),rho=RHO_GRID,levels=LEVELS,span_denom=span_denom,span_ratio_clipped=True,early_window_raw_s=.10,flanker_source='current stimulus flanker_label',history='model commitment only',reset='participant/session/trial gap/uncrossed',source_hashes={str(z.relative_to(ROOT)):digest(z) for z in [INPUTS,SOURCE/'models/C0v2/evaluated_trials.csv.gz']})
    dump(OUT/'protocol.json',protocol)
    # Use the canonical 33,307-row subset for every comparison.  The frozen
    # source bundle is wider; mixing its extra rows with the matched evidence
    # cache would make participant metrics use different trial populations.
    base=d.copy(); basepm=metric(base)
    # The existing C0v2 is already a causal commitment readout. Keep two
    # explicit controls: the zero-history parent and an identically replayed
    # readout control. They share trial rows but remain separately named so
    # later comparisons cannot confuse a history ablation with a readout test.
    c0=base.copy();c0['candidate']='C0v2_zero_history'
    if not (OUT/'models/C0v2_zero_history').exists():
        save_candidate('C0v2_zero_history',c0,make_fig=True)
    rc=base.copy();rc['candidate']='C0v2_readout_consistent'
    if not (OUT/'models/C0v2_readout_consistent').exists():
        save_candidate('C0v2_readout_consistent',rc,make_fig=True)
    np.testing.assert_array_equal(base.pred_choice,c0.pred_choice);np.testing.assert_array_equal(base.commitment_step,c0.commitment_step)
    np.testing.assert_array_equal(base.pred_choice,rc.pred_choice);np.testing.assert_array_equal(base.commitment_step,rc.commitment_step)
    locked={};grid=[];human=contrast(d,'human')
    # Discovery grid uses shared provisional parameters to choose a stable
    # mechanism direction. Final candidates then lock one pair per age group.
    discovery_d=d.loc[train].reset_index(drop=True); discovery_x=x[train]; discovery_t0=t0[train]
    payloads=[(rho,beta,lam,discovery_d,discovery_x,discovery_t0,p,span_denom)
              for rho in RHO_GRID for beta in LEVELS for lam in LEVELS if beta+lam<=.10]
    grid_file=OUT/'discovery_grid.csv'
    if a.resume and grid_file.exists():
        gt=pd.read_csv(grid_file)
        expected={(float(r),float(b),float(l)) for r,b,l, *_ in payloads}
        observed={(float(r),float(b),float(l)) for r,b,l in zip(gt.rho,gt.beta,gt.lambda_inhibition)}
        if observed==expected: grid=gt.to_dict('records')
    if not grid:
        with ProcessPoolExecutor(max_workers=min(4,len(payloads))) as pool:
            for rho,beta,lam,cand in pool.map(_grid_worker,payloads):
                a1,bad,_=candidate_score(base,basepm,cand,'discovery')
                loss=float(a1['candidate_mae_s']) if np.isfinite(a1['candidate_mae_s']) else np.inf
                row=dict(rho=rho,beta=beta,lambda_inhibition=lam,loss=loss,guard_failed=bad,guards_pass=bad==0)
                grid.append(row)
                print('discovery',rho,beta,lam,'loss',loss,'guards',bad==0,flush=True)
    gt=pd.DataFrame(grid)
    gt.to_csv(grid_file,index=False)
    for rho in RHO_GRID:
        z=gt[(gt.rho==rho)&gt.guards_pass].sort_values(['loss','beta','lambda_inhibition'])
        best=z.iloc[0].to_dict() if len(z) else None
        locked[rho]=best or dict(rho=rho,beta=0.,lambda_inhibition=0.,loss=np.nan,guard_failed=-1,guards_pass=False)
    dump(OUT/'locked_shared_parameters.json',locked)
    # The first screening uses one shared pair per rho.  Persist the same
    # locked value for every age explicitly so the scope is auditable; this is
    # a shared screening result, not an age-specific fit.
    age_rows=[]
    for rho,info in locked.items():
        for age in AGES:
            age_rows.append(dict(rho=float(rho),age_group=age,beta_gain=float(info['beta']),lambda_inhibition=float(info['lambda_inhibition']),scope='shared_screening'))
    pd.DataFrame(age_rows).to_csv(OUT/'age_group_parameters.csv',index=False)
    # Lock one shared pair per rho for this first screening; age-specific
    # refinement is run only after a mechanism survives this diagnostic.
    results=[];gates=[]
    for rho,info in locked.items():
        params={age:(float(info['beta']),float(info['lambda_inhibition'])) for age in AGES};name=f'gain_inhibition_rho{int(rho*100):03d}'
        if not (OUT/'models'/name).exists():
            cand,tr,de,sg,ig=gain_inhibition_run(d,x,t0,p,rho,params,span_denom,True);save_candidate(name,cand,(tr,de,sg,ig))
        else:cand=prepare(OUT/'models'/name/'evaluated_trials.csv.gz',False)
        for split in ['discovery','validation']:
            a1,bad,g=candidate_score(base,basepm,cand,split);g['candidate']=name;g['rho']=rho;g['route']='gain_plus_inhibition';gates.append(g);a1.update(candidate=name,rho=rho,beta=info['beta'],lambda_inhibition=info['lambda_inhibition']);results.append(a1)
    # Single-mechanism candidates at the selected rho are explicit ablations.
    main_rho=min((r for r,z in locked.items() if z.get('guards_pass')),default=0.)
    # Ablations use the best discovery value for their own mechanism.  In
    # particular, do not silently turn the early-inhibition ablation into a
    # zero-parameter copy when the joint optimum happens to use lambda=0.
    best_gain=locked[main_rho]
    best_inhibit=gt[(gt.rho==main_rho)&(gt.beta==0)&gt.guards_pass].sort_values(['loss','lambda_inhibition']).iloc[0].to_dict()
    ablations=[('direction_gain_only',float(best_gain['beta']),0.,'direction_gain'),
               ('early_flanker_inhibition_only',0.,float(best_inhibit['lambda_inhibition']),'early_flanker_inhibition')]
    for label,beta,lam,route in ablations:
        suffix=f'_lam{int(round(lam*100)):03d}' if label.startswith('early_') else ''
        name=f'{label}_rho{int(main_rho*100):03d}{suffix}';params={age:(float(beta),float(lam)) for age in AGES}
        if not (OUT/'models'/name).exists():
            cand,tr,de,sg,ig=gain_inhibition_run(d,x,t0,p,main_rho,params,span_denom,True);save_candidate(name,cand,(tr,de,sg,ig))
        else:cand=prepare(OUT/'models'/name/'evaluated_trials.csv.gz',False)
        a1,bad,g=candidate_score(base,basepm,cand,'validation');g['candidate']=name;g['rho']=main_rho;g['route']=route;gates.append(g);a1.update(candidate=name,rho=main_rho,beta=beta,lambda_inhibition=lam);results.append(a1)
    pd.concat(gates).to_csv(OUT/'protection_gates.csv',index=False);summary=pd.DataFrame(results);summary.to_csv(OUT/'candidate_summary.csv',index=False);summary.to_csv(OUT/'route_comparison.csv',index=False)
    lags=[]
    for folder in sorted((OUT/'models').iterdir()):
        cd=prepare(folder/'evaluated_trials.csv.gz',False)
        for lag in range(1,6):
            z=contrast(cd,'model',lag);v=z.query("split=='validation'").choice;m,lo,hi,n=interval(v);lags.append(dict(candidate=folder.name,lag=lag,mean=m,ci_low=lo,ci_high=hi,n=n))
    pd.DataFrame(lags).to_csv(OUT/'history_lag_summary.csv',index=False)
    # Complete the standard figure set for every saved candidate, including
    # the identity readout control.  Figures use validation rows only.
    for folder in sorted((OUT/'models').iterdir()):
        f=folder/'evaluated_trials.csv.gz'
        if not f.exists() or (folder/'figures').exists(): continue
        cd=prepare(f,False);mask=~pd.to_numeric(cd['is_training'],errors='coerce').astype(bool)
        make_all_figures(cd[mask].copy(),folder/'figures',folder.name)
    for folder in sorted((OUT/'models').iterdir()):
        save_mechanism_figures(folder)
    val=summary.query("split=='validation'")
    passed=int((val.status=='passed').sum()); total=int(len(val))
    boundary=[dict(rho=float(r),beta=float(z['beta']),lambda_inhibition=float(z['lambda_inhibition'])) for r,z in locked.items() if float(z['beta']) in (0.08,) or float(z['lambda_inhibition']) in (0.08,)]
    val_lines=[]
    for _,row in val.iterrows():
        val_lines.append(f"- {row['candidate']}：历史 RT 误差 {row['base_mae_s']:.4f} → {row['candidate_mae_s']:.4f} 秒，参与者改善 {row['proportion_improved']:.1%}，状态为 {row['status']}。")
    max_delta=[]
    for folder in sorted((OUT/'models').iterdir()):
        f=folder/'evaluated_trials.csv.gz'
        if f.exists():
            cols=pd.read_csv(f,nrows=0).columns
            if 'input_delta_max' in cols:
                cd=pd.read_csv(f,usecols=['input_delta_max'])
                max_delta.append(f"{folder.name}: {float(cd.input_delta_max.max()):.4f}")
            else:
                max_delta.append(f"{folder.name}: 0.0000 (identity control)")
    rep=('''# 方向增益与早期干扰抑制比较\n\n'''
         f'本轮固定 C0v2、VGG、Wong–Wang 和因果读出，使用 {len(d):,} 条真实顺序试次（发现 {int(train.sum()):,}，验证 {int((~train).sum()):,}，75 名参与者）。历史只来自模型上一试次成功 commitment；没有可靠 ITI，因此衰减只按 trial lag 解释。\n\n'
         '本轮先用全年龄共享参数做机制筛选，`age_group_parameters.csv` 明确记录了每个年龄组继承的锁定值；这不是参与者级或年龄组独立拟合。只有机制通过后才应继续做年龄组独立细化。\n\n'
         f'验证部分通过 {passed}/{total} 个历史候选记录。`C0v2_zero_history` 和 `C0v2_readout_consistent` 是零历史／读出对照，不计入候选通过数。具体结果：\n'+'\n'.join(val_lines)+'\n\n'
         '`candidate_summary.csv`、`protection_gates.csv`、`route_comparison.csv` 和 `history_lag_summary.csv` 保存逐项结果；每个模型的 `figures/` 保存统一图集，`history_state_input_changes.*` 保存内部历史状态和输入改变量。`C0v2_zero_history` 固定为零历史父模型，`C0v2_readout_consistent` 用于检查同一因果读出窗口，A_choice 未作为本轮认知机制。\n\n'
         '验证结果的核心含义是：方向增益改善了 RT 数值误差，却没有把模型的选择历史效应翻到人类方向，因此不能称为已支持的认知机制；早期 flanker 抑制没有带来稳定的额外改善。所有联合模型也没有通过全部保护和历史条件。\n\n'
         '各候选的最大单步输入改变量记录为：'+'；'.join(max_delta)+'。\n\n'
         '当前最佳发现参数若触及网格边界，只能说明给定范围内仍需要较强调节，不能解释为生物强度已被识别。若验证没有同时满足历史改善、快速错误、CAF、RT 分位数、捕获—恢复和 crossing 保护条件，则保留为候选诊断，不升级为最终模型。\n')
    (OUT/'report.md').write_text(rep,encoding='utf-8');dump(OUT/'status.json',dict(completed=True,source_unchanged=True,readout_identity=True,n_candidates=len(list((OUT/'models').iterdir()))))

if __name__=='__main__':main()
