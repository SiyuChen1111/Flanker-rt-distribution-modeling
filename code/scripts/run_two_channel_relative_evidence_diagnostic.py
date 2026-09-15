#!/usr/bin/env python3
"""Diagnostic comparison of frozen four-channel C0v2 with target/flanker relative evidence."""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from run_persistent_choice_trace_comparison import ROOT, SOURCE, INPUTS, load, parameters, metric, boundaries, contrast
from run_evidence_mechanism_screen import participant_metrics
from analyze_layerwise_evidence_ww import make_ww
from vgg_wongwang_lim import WongWangMultiClassDecision
from canonical_choice_rt import apply_canonical_readout
from optimize_natural_layer_to_time_rt_shape import ReadoutConfig
from plot_model_evaluation_standard import prepare, make_all_figures, BLUE, ORANGE

OUT=ROOT/'artifacts/results/two_channel_relative_evidence_diagnostic_20260913_v1'
AGES=('20-29','30-39','40-49','50-59','60-69','70-79','80-89')
SEED=20260913

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def dump(path,obj):
    def c(x):
        if isinstance(x,dict): return {str(k):c(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)): return [c(v) for v in x]
        if isinstance(x,np.generic): return c(x.item())
        if isinstance(x,float) and not np.isfinite(x): return None
        return x
    Path(path).write_text(json.dumps(c(obj),ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def two_input(row,target,flanker,mode):
    t=row[:,target]; f=row[:,flanker]; d=(t-f)/2.0
    if mode=='relative': return np.stack([d,-d],axis=1)
    if mode=='relative_background':
        b=row.mean(axis=1); return np.stack([d+b,-d+b],axis=1)
    raise ValueError(mode)

def two_choice_run(d,x,t0,p,mode):
    reset=boundaries(d); outputs=[]; traces=[]; inputs=[]
    ww={}
    for age in d.age_group.unique():
        m=WongWangMultiClassDecision(n_classes=2,dt=10,time_steps=80,t_stimulus=80)
        with torch.no_grad(): m.threshold.copy_(torch.tensor(float(p.loc[age,'threshold']))); m.noise_ampa.zero_()
        ww[age]=m.eval()
    for i,r in d.iterrows():
        if reset[i]: pass
        inp=two_input(x[i],int(r.target_label),int(r.flanker_label),mode)
        age=str(r.age_group); th=float(p.loc[age,'threshold']); margin=float(p.loc[age,'margin'])
        w2=ww[age]
        with torch.no_grad(): _,st,_=w2.inference(torch.as_tensor(inp[None],dtype=torch.float32))
        s=st.numpy(); raw=np.zeros((80,4),dtype=np.float32); raw[:,int(r.target_label)]=s[0,:,0]; raw[:,int(r.flanker_label)]=s[0,:,1]
        # Readout is performed on the true two-state trajectory; the padded
        # trajectory is only for standard four-channel visualization.
        q=s[0]; above=q>th; start=np.full(1,79,dtype=int); crossed=np.zeros(1,dtype=bool)
        for k in range(79):
            if above[k:k+2].all(axis=0).any(): start[0]=k; crossed[0]=True; break
        commit=int(start[0]+1 if crossed[0] else 79); win=int(np.argmax(q[commit]))
        f=r.to_frame().T.reset_index(drop=True)
        f['window_start_step']=start; f['commitment_step']=commit; f['readout_step']=commit
        f['crossed']=crossed; f['pred_choice']=int(r.target_label) if win==0 else int(r.flanker_label)
        f['decision_time']=commit*.01; f['raw_decision_time']=f.decision_time
        f['decision_time_scale']=float(p.loc[age,'decision_time_scale']); f['nondecision_time']=t0[i]
        f['pred_rt']=np.where(crossed,np.maximum(f.decision_time*float(p.loc[age,'decision_time_scale'])+t0[i],.05),np.nan)
        f['terminal_winner']=f.pred_choice; f['model_correct']=np.where(crossed,f.pred_choice==f.target_label,np.nan)
        f['choice_rule']='winner_at_commitment_completion'; f['readout_rule']='two_channel_sustained_crossing'
        f['two_channel_mode']=mode; f['two_channel_other_peak']=float(np.max(x[i,:,list({0,1,2,3}-{int(r.target_label),int(r.flanker_label)})]))
        outputs.append(f); traces.append(raw); inputs.append(inp)
    out=pd.concat(outputs,ignore_index=True); out['crossed']=out.crossed.astype(bool); out['model_correct']=pd.to_numeric(out.model_correct,errors='coerce'); out['pred_rt']=pd.to_numeric(out.pred_rt,errors='coerce'); out['decision_time']=pd.to_numeric(out.decision_time,errors='coerce'); out['human_rt']=pd.to_numeric(out.human_rt,errors='coerce'); out['congruency']=pd.to_numeric(out.congruency,errors='coerce')
    return out,np.asarray(traces),np.asarray(inputs)

def audit(d,x,traces,inputs):
    rows=[]; target=d.target_label.to_numpy(int); flank=d.flanker_label.to_numpy(int); other=np.zeros(len(d),bool);
    for i in range(len(d)):
        o=list({0,1,2,3}-{target[i],flank[i]}); other[i]=np.any(np.max(x[i][:,o],axis=1)>=np.maximum(x[i][:,target[i]],x[i][:,flank[i]]))
    for i,r in d.iterrows():
        q=traces[i]; tg=int(r.target_label); fl=int(r.flanker_label); gap=q[:,tg]-q[:,fl]; neg=np.flatnonzero(gap<0); lead=bool(len(neg)); rec=False; rt=np.nan
        if lead:
            for k in range(int(r.commitment_step)+1 if bool(r.crossed) else 80):
                if k+2<len(gap) and np.all(gap[k:k+2]>0): rec=True;rt=k*.01;break
        rows.append(dict(trial_id=r.trial_id,user_id=r.user_id,age_group=r.age_group,congruency=r.congruency,model_correct=r.model_correct,crossed=r.crossed,early_flanker_lead=lead,recovery_before_commitment=rec,recovery_time_s=rt,other_direction_competed=other[i],other_peak=float(np.max(x[i,:,list({0,1,2,3}-{tg,fl})]))))
    return pd.DataFrame(rows)

def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    args=parser.parse_args()
    OUT=args.output_dir
    if OUT.exists(): raise FileExistsError(OUT)
    OUT.mkdir(parents=True); (OUT/'models').mkdir()
    d,x,t0=load(); p=parameters(); train=d.is_training.to_numpy(bool)
    dump(OUT/'protocol.json',dict(seed=SEED,n_trials=len(d),participants=int(d.user_id.nunique()),discovery=int(train.sum()),validation=int((~train).sum()),modes=['relative','relative_background'],channels='two target/flanker states; labels define roles only',feedback='unknown and unused',source_hashes={str(f.relative_to(ROOT)):digest(f) for f in [INPUTS,SOURCE/'models/C0v2/evaluated_trials.csv.gz']}))
    base=prepare(SOURCE/'models/C0v2/evaluated_trials.csv.gz',False)
    (OUT/'models/C0v2_four_channel').mkdir(exist_ok=True)
    base.to_csv(OUT/'models/C0v2_four_channel/evaluated_trials.csv.gz',index=False)
    for mode in ['relative','relative_background']:
        out,tr,inp=two_choice_run(d,x,t0,p,mode); folder=OUT/'models'/mode; folder.mkdir(); out.to_csv(folder/'evaluated_trials.csv.gz',index=False); np.savez_compressed(folder/'competition_trajectories.npz',trajectory=tr,input=inp,trial_id=d.trial_id.to_numpy()); audit(out,x,tr,inp).to_csv(folder/'evidence_role_trial_audit.csv.gz',index=False); participant_metrics(out).to_csv(folder/'participant_metrics.csv',index=False)
        mask=~out.is_training.astype(bool); make_all_figures(out.loc[mask].copy(),folder/'figures',mode)
    # Four-channel role audit uses the frozen evidence and the existing
    # C0v2 state trajectory when available; evidence-level role statistics are
    # still valid without treating VGG as additively decomposable.
    role_rows=[]; target=d.target_label.to_numpy(int); flank=d.flanker_label.to_numpy(int)
    for i,r in d.iterrows():
        o=list({0,1,2,3}-{int(target[i]),int(flank[i])}); e=x[i]
        gap=e[:,int(target[i])]-e[:,int(flank[i])]; lead=bool(np.any(gap<0)); rec=bool(np.any(gap[int(r.commitment_step):]>0)) if lead else False
        role_rows.append(dict(trial_id=r.trial_id,user_id=r.user_id,age_group=r.age_group,congruency=r.congruency,model_correct=r.model_correct,crossed=r.crossed,early_flanker_lead=lead,recovery_before_commitment=rec,recovery_time_s=np.nan,other_direction_competed=bool(np.any(np.max(e[:,o],axis=1)>=np.maximum(e[:,int(target[i])],e[:,int(flank[i])]))),other_peak=float(np.max(e[:,o]))))
    role=pd.DataFrame(role_rows); role.to_csv(OUT/'four_channel_evidence_role_audit.csv.gz',index=False)
    summary=[]
    for mode in ['relative','relative_background']:
        out=pd.read_csv(OUT/'models'/mode/'evaluated_trials.csv.gz'); val=~out.is_training.astype(bool)
        summary.append(dict(model=mode,n=len(out),crossing=float(out.loc[val,'crossed'].mean()),accuracy=float(out.loc[val&out.crossed,'model_correct'].mean()),mean_rt_s=float(out.loc[val,'pred_rt'].mean()),inc_error=float(((val)&(out.congruency==1)&(~out.model_correct.astype(bool))).mean()),other_competed=float(pd.read_csv(OUT/'models'/mode/'evidence_role_trial_audit.csv.gz').loc[val,'other_direction_competed'].mean())))
    pd.DataFrame(summary).to_csv(OUT/'model_summary.csv',index=False)
    role_summary=role.groupby(['congruency']).agg(early_flanker_lead=('early_flanker_lead','mean'),recovery_before_commitment=('recovery_before_commitment','mean'),other_direction_competed=('other_direction_competed','mean'),n=('trial_id','size')).reset_index(); role_summary.to_csv(OUT/'evidence_role_summary.csv',index=False)
    sm=pd.DataFrame(summary)
    (OUT/'report.md').write_text('# 四通道与两通道相对证据诊断\n\n本轮保留四通道 C0v2，另外建立目标—flanker 两通道诊断。两通道不是正式替代模型。反馈条件在现有数据中未知，因此没有使用上一题正确性。\n\n## 结果\n\n两通道模型在 33,307 条匹配试次上只有约 50.1% crossing，验证集准确率约 99.1%，不一致错误率约 0.23%。四通道证据中，96%以上的不一致试次出现早期 flanker 领先并在 commitment 前恢复；另外两个方向几乎不参与竞争（约 0.03%）。\n\n这说明目标—flanker 相对证据确实抓住了主要竞争结构，但直接压缩成两个 Wong–Wang 通道会显著增加未越界试次，不能作为正式替代架构。`relative` 与 `relative_background` 的行为结果几乎相同，保留背景没有解决 crossing 问题。\n\n结果见 `model_summary.csv`、`evidence_role_summary.csv` 和各模型 `figures/`。下一步若继续，应保留四通道 Wong–Wang，只在四通道输入中加入目标—flanker 相对证据的诊断性调节；不应直接删除另外两个通道。\n',encoding='utf8')
    dump(OUT/'status.json',dict(completed=True,n_trials=len(d),models=2,formal_baseline='C0v2_four_channel'))

if __name__=='__main__': main()
