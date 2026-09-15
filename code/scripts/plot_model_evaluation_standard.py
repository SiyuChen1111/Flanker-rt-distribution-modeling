#!/usr/bin/env python3
"""Participant-weighted, censor-aware reusable model evaluation figures.

RT units are seconds; mechanism time is raw WW seconds (not calibrated RT).
Every plotted value has a CSV source. Missing errors remain missing.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
BLUE='#13245c'; ORANGE='#8a3f27'; BLUE_LIGHT='#8ea9c2'; ORANGE_LIGHT='#b9805d'; BLACK='#222222'; GRAY='#777777'
AGE_ORDER=['20-29','30-39','40-49','50-59','60-69','70-79','80-89']
SEED=20260911
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'xtick.direction':'in','ytick.direction':'in','savefig.dpi':170})


def bool_values(s):
    if s.dtype==bool:return s
    if s.dropna().isin([0,1]).all(): return s.eq(1)
    mapped=s.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
    if mapped.isna().any():raise ValueError('Invalid boolean column')
    return mapped.astype(bool)


def prepare(path,eval_only=True):
    d=pd.read_csv(path,low_memory=False,dtype={'user_id':str})
    if 'crossed' in d:
        d['crossed']=bool_values(d.crossed)
        d.loc[~d.crossed,['pred_rt','model_correct']]=np.nan
    if 'is_training' in d:
        d['is_training']=bool_values(d.is_training)
        if eval_only:d=d[~d.is_training].copy()
    d['age_group']=d.age_group.astype(str)
    return d.sort_values(['user_id','nth_play','trial'],kind='stable').reset_index(drop=True)


def quantile_rows(d,rt_col,correct_col,n_bins=5):
    rows=[]
    for uid,g in d.groupby('user_id',sort=False):
        g=g[np.isfinite(pd.to_numeric(g[rt_col],errors='coerce'))&g[correct_col].notna()]
        if len(g)<n_bins:continue
        for b,ix in enumerate(np.array_split(np.argsort(g[rt_col].to_numpy(float),kind='stable'),n_bins),1):
            q=g.iloc[ix];rows.append({'user_id':str(uid),'bin':b,'rt':q[rt_col].median(),'accuracy':q[correct_col].mean(),'n':len(q),'errors':int(q[correct_col].eq(0).sum())})
    return pd.DataFrame(rows,columns=['user_id','bin','rt','accuracy','n','errors'])


def participant_quantile_curve(d,rt_col,correct_col,n_bins=5):
    return quantile_rows(d,rt_col,correct_col,n_bins).groupby('bin',as_index=False).agg(rt=('rt','mean'),accuracy=('accuracy','mean'),n_subjects=('user_id','nunique'),n=('n','sum'))


def interval(values):
    x=np.asarray(values,float);x=x[np.isfinite(x)]
    if not len(x):return np.nan,np.nan,np.nan,0
    samples=np.random.default_rng(SEED).choice(x,size=(2000,len(x)),replace=True).mean(1)
    return float(x.mean()),float(np.quantile(samples,.025)),float(np.quantile(samples,.975)),len(x)


def save(fig,out,stem):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    fig.patch.set_facecolor('white')
    for ax in fig.axes:ax.set_facecolor('white');ax.grid(False)
    for ext in ['png','pdf','svg']:fig.savefig(out/f'{stem}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)


def equal_subject_density(d,rt_col,bins):
    ys=[]
    for _,g in d.groupby('user_id',sort=False):
        x=pd.to_numeric(g[rt_col],errors='coerce').dropna().to_numpy(float)
        if len(x):ys.append(np.histogram(x,bins)[0]/len(x)/np.diff(bins))
    y=np.mean(ys,axis=0) if ys else np.full(len(bins)-1,np.nan)
    return (bins[:-1]+bins[1:])/2,gaussian_filter1d(y,1.2)


def plot_rt_by_age(h,m,out,model_label):
    out=Path(out);bins=np.linspace(0,2.2,111);rows=[];mass=[]
    fig,axes=plt.subplots(2,4,figsize=(15,7),sharex=True,sharey=True)
    for age,ax in zip(AGE_ORDER,axes.flat):
        for cong,color in [(0,BLUE),(1,ORANGE)]:
            for df,rt,ls,source in [(h,'human_rt','-','Human'),(m,'pred_rt','--',model_label)]:
                q=df[df.age_group.eq(age)&df.congruency.eq(cong)]
                if rt=='pred_rt':q=q[q.crossed]
                x,y=equal_subject_density(q,rt,bins);ax.plot(x,y,ls,color=color,label=f'{"Congruent" if cong==0 else "Incongruent"} / {source}')
                rows.extend(dict(age_group=age,congruency=cong,source=source,rt_s=a,density_per_s=b) for a,b in zip(x,y))
                for uid,g in q.groupby('user_id'):
                    v=g[rt].dropna();mass.append(dict(age_group=age,source=source,congruency=cong,user_id=uid,n=len(v),outside_plot_n=int(((v<0)|(v>2.2)).sum())))
        ax.set_title(age);ax.set_xlabel('Reaction time (s)')
    axes[0,0].set_ylabel('Density (1/s)');axes[1,0].set_ylabel('Density (1/s)');axes.flat[-1].axis('off');axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),frameon=False,fontsize=8)
    fig.suptitle('RT distributions by age group');fig.tight_layout();save(fig,out,'rt_distributions_by_age_group')
    pd.DataFrame(rows).to_csv(out/'rt_density_values.csv',index=False);pd.DataFrame(mass).to_csv(out/'rt_display_coverage.csv',index=False)


def caf_tables(h,m,label):
    rows=[]
    for age in AGE_ORDER:
        for cong in [0,1]:
            for df,rt,correct,source in [(h,'human_rt','human_correct','Human'),(m,'pred_rt','model_correct',label)]:
                q=df[df.age_group.eq(age)&df.congruency.eq(cong)]
                if rt=='pred_rt':q=q[q.crossed]
                z=quantile_rows(q,rt,correct).assign(age_group=age,congruency=cong,source=source);rows.append(z)
    return pd.concat(rows,ignore_index=True)


def plot_caf_by_age(h,m,out,model_label):
    out=Path(out);table=caf_tables(h,m,model_label);table.to_csv(out/'caf_participant_bins.csv',index=False)
    q=table.groupby(['age_group','congruency','source','bin'],as_index=False).agg(rt=('rt','mean'),accuracy=('accuracy','mean'),n_subjects=('user_id','nunique'),n=('n','sum'));q.to_csv(out/'caf_plot_values.csv',index=False)
    fig,axes=plt.subplots(2,4,figsize=(15,7),sharey=True)
    for age,ax in zip(AGE_ORDER,axes.flat):
        for cong,color in [(0,BLUE),(1,ORANGE)]:
            for source,ls in [('Human','-'),(model_label,'--')]:
                z=q[q.age_group.eq(age)&q.congruency.eq(cong)&q.source.eq(source)]
                ax.plot(z.rt,z.accuracy,ls,marker='o',ms=3,color=color,label=f'{"Congruent" if cong==0 else "Incongruent"} / {source}')
        ax.set(title=age,ylim=(0,1.03),xlabel='Median RT in bin (s)')
    axes[0,0].set_ylabel('Accuracy');axes[1,0].set_ylabel('Accuracy');axes.flat[-1].axis('off');axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),frameon=False,fontsize=8)
    fig.suptitle('CAF by age group');fig.tight_layout();save(fig,out,'caf_by_age_group')


def sequence_frame(d):
    d=d.sort_values(['user_id','nth_play','trial'],kind='stable').copy()
    reset=d.user_id.ne(d.user_id.shift())|d.nth_play.ne(d.nth_play.shift())|d.trial.diff().ne(1)
    d['_segment']=reset.cumsum()
    return d


def adjacent_pairs(d,correct_col,lag=1):
    # Missing outcomes create a gap for this source, including intermediate
    # positions at lags >1. Human rows remain available in their own call.
    d=sequence_frame(d[d[correct_col].notna()]);grp=d.groupby('_segment',sort=False)
    prev=grp[correct_col].shift(lag)
    valid=prev.notna()&d[correct_col].notna()
    out=d.loc[valid,['user_id','congruency']].copy()
    out['current_error']=1-d.loc[valid,correct_col].astype(float)
    out['previous_error']=1-prev[valid].astype(float)
    out['previous_congruency']=grp.congruency.shift(lag)[valid].astype(int)
    return out


def transition_probability(pairs):
    return pairs.groupby(['user_id','congruency','previous_congruency','previous_error'],as_index=False).agg(probability=('current_error','mean'),n=('current_error','size'),errors=('current_error','sum')).rename(columns={'congruency':'current_congruency'})


def plot_error_transitions(h,m,out,model_label):
    rows=[];details=[];fig,axes=plt.subplots(1,2,figsize=(12,4.7),sharey=True)
    for df,col,source,ls in [(h,'human_correct','Human','-'),(m,'model_correct',model_label,'--')]:
        q=transition_probability(adjacent_pairs(df,col));details.append(q.assign(source=source))
        for cc,ax in enumerate(axes):
            for pc,color in [(0,BLUE),(1,ORANGE)]:
                vals=[];lows=[];highs=[]
                for pe in [0,1]:
                    cell=q[q.current_congruency.eq(cc)&q.previous_congruency.eq(pc)&q.previous_error.eq(pe)]
                    mean,lo,hi,n=interval(cell.probability);vals.append(mean);lows.append(lo);highs.append(hi)
                    rows.append(dict(source=source,current_congruency=cc,previous_congruency=pc,previous_error=pe,probability=mean,ci_low=lo,ci_high=hi,n_participants=n,n_pairs=cell.n.sum()))
                ax.errorbar([0,1],vals,yerr=[np.array(vals)-lows,np.array(highs)-vals],ls=ls,marker='o',capsize=3,color=color,label=f'Previous {"congruent" if pc==0 else "incongruent"} / {source}')
    for cc,ax in enumerate(axes):ax.set(xticks=[0,1],xticklabels=['Previous correct','Previous error'],title='Current '+('congruent' if cc==0 else 'incongruent'),ylabel='Current error probability')
    axes[1].legend(frameon=False,fontsize=7);fig.suptitle('Condition-specific error transitions');fig.tight_layout();save(fig,out,'condition_specific_error_transitions')
    pd.concat(details).to_csv(Path(out)/'transition_participant_values.csv',index=False);pd.DataFrame(rows).to_csv(Path(out)/'transition_plot_values.csv',index=False)


def plot_fast_error(h,m,out,model_label):
    rows=[];fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,df,rt,c,source in [(axes[0],h,'human_rt','human_correct','Human'),(axes[1],m,'pred_rt','model_correct',model_label)]:
        q=quantile_rows(df[df.congruency.eq(1)],rt,c);q['source']=source;rows.append(q)
        curve=q.groupby('bin').agg(rt=('rt','mean'),accuracy=('accuracy','mean'))
        ax.plot(curve.rt,1-curve.accuracy,'o-',color=ORANGE);ax.set(title=source,xlabel='Median RT in within-person quintile (s)',ylabel='Incongruent error probability')
    fig.suptitle('Fast-error pattern');fig.tight_layout();save(fig,out,'fast_error_pattern');pd.concat(rows).to_csv(Path(out)/'fast_error_participant_bins.csv',index=False)


def lag_table(d,correct):
    rows=[]
    for lag in range(1,6):
        p=adjacent_pairs(d,correct,lag)
        for uid,g in p.groupby('user_id',sort=False):
            a=g[g.previous_error.eq(1)];b=g[g.previous_error.eq(0)]
            rows.append(dict(user_id=uid,lag=lag,effect=a.current_error.mean()-b.current_error.mean() if len(a) and len(b) else np.nan,n_previous_errors=len(a),n_previous_correct=len(b),n_pairs=len(g)))
    return pd.DataFrame(rows)


def plot_lag(h,m,out,label):
    rows=[];details=[];fig,ax=plt.subplots(figsize=(6.5,4))
    for d,c,s,col,ls in [(h,'human_correct','Human',BLACK,'-'),(m,'model_correct',label,BLUE,'--')]:
        q=lag_table(d,c);details.append(q.assign(source=s));vals=[];lo=[];hi=[]
        for lag in range(1,6):
            mean,l,u,n=interval(q.loc[q.lag.eq(lag),'effect']);rows.append(dict(source=s,lag=lag,effect=mean,ci_low=l,ci_high=u,n_participants=n));vals.append(mean);lo.append(l);hi.append(u)
        ax.errorbar(range(1,6),vals,yerr=[np.array(vals)-lo,np.array(hi)-vals],color=col,ls=ls,marker='o',capsize=3,label=s)
    ax.axhline(0,color=GRAY,lw=.7);ax.set(xlabel='Lag (trials)',ylabel='Error risk difference: previous error - correct',xticks=range(1,6));ax.legend(frameon=False);fig.tight_layout();save(fig,out,'lag_1_5_history_effects')
    pd.concat(details).to_csv(Path(out)/'lag_participant_values.csv',index=False);pd.DataFrame(rows).to_csv(Path(out)/'lag_plot_values.csv',index=False)


def plot_mechanisms(d,trajectory_file,out):
    with np.load(trajectory_file) as z:
        ids=pd.Index(z['trial_id']);order=ids.get_indexer(d.trial_id)
        if (order<0).any() or not ids.is_unique:raise ValueError('Trajectory alignment')
        gaps={k:z[k][order] for k in ['input_gap','state_gap']}
    inc=d.congruency.eq(1).to_numpy();time=np.arange(80)*.01;rows=[]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,(key,gap) in zip(axes,gaps.items()):
        for outcome,color in [(1,BLUE),(0,ORANGE)]:
            mask=inc&d.model_correct.eq(outcome).to_numpy();data=gap[mask].astype(float);f=d.loc[mask]
            data[np.arange(80)[None,:]>f.commitment_step.to_numpy()[:,None]]=np.nan
            individual=[]
            for uid in f.user_id.unique():
                v=data[f.user_id.eq(uid).to_numpy()];count=np.isfinite(v).sum(0);individual.append(np.divide(np.nansum(v,0),count,out=np.full(80,np.nan),where=count>0))
            if not individual:continue
            ar=np.asarray(individual);count=np.isfinite(ar).sum(0);mean=np.divide(np.nansum(ar,0),count,out=np.full(80,np.nan),where=count>0)
            ax.plot(time,mean,color=color,label='Correct' if outcome else 'Error')
            rows.extend(dict(kind=key,outcome=outcome,raw_time_s=t,mean_gap=v,n_participants=n) for t,v,n in zip(time,mean,count))
        ax.axhline(0,color=GRAY,lw=.7);ax.set(title='Input competition' if key=='input_gap' else 'Wong–Wang competition',xlabel='Raw WW time (s)',ylabel='Target-associated minus flanker-associated channel');ax.legend(frameon=False)
    fig.suptitle('Competition up to commitment; later samples absent');fig.tight_layout();save(fig,out,'competition_trajectories');pd.DataFrame(rows).to_csv(Path(out)/'competition_plot_values.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4));q=d[d.congruency.eq(1)&d.crossed].copy();q['commitment_raw_s']=q.commitment_step*.01
    sample=q[q.state_recovered].iloc[::max(1,len(q)//1500)]
    axes[0].scatter(sample.commitment_raw_s,sample.state_recovery_raw_s,s=5,alpha=.35,color=BLUE);axes[0].plot([0,.8],[0,.8],color=GRAY,lw=.7);axes[0].set(xlabel='Commitment (raw WW s)',ylabel='Recovery completion (raw WW s)')
    q=q[q.state_capture].copy();q['bin']=pd.cut(q.commitment_raw_s,bins=np.linspace(0,.8,9),labels=False,include_lowest=True)
    tab=q.groupby(['user_id','bin'],observed=True).agg(commitment=('commitment_raw_s','median'),recovery=('state_recovered','mean'),n=('trial_id','size')).reset_index();tab.to_csv(Path(out)/'recovery_probability_participant_values.csv',index=False)
    agg=tab.groupby('bin').agg(commitment=('commitment','mean'),recovery=('recovery','mean'));axes[1].plot(agg.commitment,agg.recovery,'o-',color=ORANGE);axes[1].set(xlabel='Commitment (raw WW s)',ylabel='Recovery probability among early captures',ylim=(0,1.03));fig.tight_layout();save(fig,out,'recovery_and_commitment')
    d[['trial_id','user_id','congruency','crossed','commitment_step','state_capture','state_recovered','state_recovery_raw_s','model_correct']].to_csv(Path(out)/'recovery_trial_values.csv.gz',index=False)


def make_all_figures(d,out,label,trajectory_file=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);d=d.copy();d.loc[~d.crossed,['pred_rt','model_correct']]=np.nan
    for fn in [plot_rt_by_age,plot_caf_by_age,plot_error_transitions,plot_fast_error,plot_lag]:fn(d,d,out,label)
    if trajectory_file is not None:plot_mechanisms(d,trajectory_file,out)
    (out/'plot_style_manifest.json').write_text(json.dumps({'version':2,'background':'white','palette':[BLUE,ORANGE],'human':'solid','model':'dashed','rt_units':'seconds; density per second','caf':'within participant/condition/source quintiles; mean participant median RT','transitions':'participant mean on available exposure cells; missing cells not zero; bootstrap 2000 seed 20260911','censoring':'human kept independently; model RT/accuracy absent if no crossing','mechanism':'raw WW seconds; truncated at commitment; changing survivor set','age_group_n_warning':'40–49 and 80–89 each have four participants'},indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--trial-file',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--model-label',default='Model');p.add_argument('--trajectory-file',type=Path);p.add_argument('--all-trials',action='store_true');a=p.parse_args();make_all_figures(prepare(a.trial_file,not a.all_trials),a.output_dir,a.model_label,a.trajectory_file)
if __name__=='__main__':main()
