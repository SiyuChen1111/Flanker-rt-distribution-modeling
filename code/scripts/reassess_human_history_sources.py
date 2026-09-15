#!/usr/bin/env python3
"""Three history sources: participant/session holdout and joint block ablations.

All supplied canonical-cleaned trials; process one participant at a time.
Descriptive contrasts and out-of-session prediction are associations, not causality.
"""
from pathlib import Path
import argparse,json,warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from scipy.linalg import qr
from threadpoolctl import threadpool_limits
from run_human_condition_specific_error_transitions import clean_participant
from plot_model_evaluation_standard import interval,save,BLUE,ORANGE,GRAY,BLACK
import matplotlib.pyplot as plt
from run_evidence_mechanism_screen import ROOT,dump,digest
from reassess_history_evaluation import OUT,SOURCE
MAP={'L':0,'R':1,'U':2,'D':3}
PRIMARY={'choice':['choice_error_benefit','choice_rt_benefit_s'],'condition':['condition_error_adaptation','condition_rt_adaptation_s'],'outcome':['outcome_error_delta','outcome_rt_delta_s']}


def segmentize(d):
    d=d.sort_values(['nth_play','trial'],kind='stable').reset_index(drop=True)
    d['segment']= (d.nth_play.ne(d.nth_play.shift())|d.trial.diff().ne(1)).cumsum()
    return d


def history_pairs(d,lag=1,shuffle=False):
    d=d.copy()
    if shuffle:
        rng=np.random.default_rng(20260911)
        indices=np.arange(len(d))
        for ix in d.groupby('segment',sort=False).indices.values():indices[ix]=rng.permutation(ix)
        d=d.iloc[indices].reset_index(drop=True)
    group=d.groupby('segment',sort=False)
    for c in ['target','flanker','choice','error','rt','congruency','layout','x','y']:
        d['prev_'+c]=group[c].shift(lag)
    d=d[d.prev_target.notna()].copy()
    d['align']=d.prev_choice.eq(d.target).astype(int);d['align_flanker']=d.prev_choice.eq(d.flanker).astype(int)
    d['target_repeat']=d.target.eq(d.prev_target).astype(int);d['flanker_repeat']=d.flanker.eq(d.prev_flanker).astype(int)
    d['exact_repeat']=(d.target_repeat.eq(1)&d.flanker_repeat.eq(1)&d.layout.eq(d.prev_layout)&d.x.eq(d.prev_x)&d.y.eq(d.prev_y)).astype(int)
    return d


def descriptors(d,scope,uid,shuffle=False):
    records=[]
    for lag in range(1,6):
        pairs=history_pairs(d,lag,shuffle)
        for training,g in pairs.groupby('is_training'):
            row={'scope':scope,'user_id':str(uid),'lag':lag,'split':'discovery' if training else 'validation','shuffled':shuffle,'n_pairs':len(g)}
            # Within-person cell differences: absent exposure is NaN, never zero.
            for outcome,col in [('error','error'),('rt','rt')]:
                q=g if outcome=='error' else g[g.error.eq(0)]
                means=q.groupby('align')[col].mean()
                row['choice_error_benefit' if outcome=='error' else 'choice_rt_benefit_s']=means.get(0,np.nan)-means.get(1,np.nan)
                means=q.groupby('prev_error')[col].mean()
                row['outcome_error_delta' if outcome=='error' else 'outcome_rt_delta_s']=means.get(1,np.nan)-means.get(0,np.nan)
                means=q.groupby(['prev_congruency','congruency'])[col].mean()
                row['condition_error_adaptation' if outcome=='error' else 'condition_rt_adaptation_s']=(means.get((0,1),np.nan)-means.get((0,0),np.nan))-(means.get((1,1),np.nan)-means.get((1,0),np.nan))
            for cc in [0,1]:
                q=g[g.congruency.eq(cc)];r=q.groupby('prev_error').error.mean();row[f'outcome_error_delta_current{cc}']=r.get(1,np.nan)-r.get(0,np.nan)
            errors=g[g.error.eq(1)]
            row['n_current_errors']=len(errors);row['n_previous_errors']=int(g.prev_error.eq(1).sum());row['n_aligned']=int(g['align'].sum());row['n_exact_repeat']=int(g.exact_repeat.sum())
            row['error_repeats_previous_choice']=errors.choice.eq(errors.prev_choice).mean()
            row['uniform_wrong_direction_reference']=np.where(errors['align'].eq(1),0,1/3).mean() if len(errors) else np.nan
            records.append(row)
    return records


def design(g):
    """Only pre-response features; current response and current RT excluded."""
    z=pd.DataFrame(index=g.index)
    z['current_incongruent']=g.congruency
    for col in ['target','flanker','prev_target','prev_flanker']:
        for level in [1,2,3]:z[f'{col}_{level}']=g[col].eq(level).astype(float)
    for lev in range(1,7):z[f'layout_{lev}']=g.layout.eq(lev).astype(float)
    for c in ['x','y','target_repeat','flanker_repeat','exact_repeat','trial','nth_play']:z[c]=g[c].astype(float)
    z['previous_log_rt']=np.log(g.prev_rt)
    blocks={}
    z['previous_choice_matches_target']=g['align'];z['previous_choice_matches_flanker']=g.align_flanker
    for lev in [1,2,3]:z[f'previous_choice_{lev}']=g.prev_choice.eq(lev).astype(float)
    blocks['choice']=[c for c in z if c.startswith('previous_choice')]
    z['previous_incongruent']=g.prev_congruency;z['condition_interaction']=g.prev_congruency*g.congruency
    blocks['condition']=['previous_incongruent','condition_interaction']
    z['previous_error']=g.prev_error;z['error_current_condition']=g.prev_error*g.congruency;z['error_previous_condition']=g.prev_error*g.prev_congruency
    blocks['outcome']=['previous_error','error_current_condition','error_previous_condition']
    # An interaction belongs to both source blocks. Removing condition history
    # must not retain a previous-condition signal through the outcome block.
    blocks['condition'].append('error_previous_condition')
    return z.astype(float),blocks


def predictions(d,scope,uid):
    g=history_pairs(d);features,blocks=design(g);train=g.is_training.to_numpy(bool);validation=~train
    rows=[];audits=[];coeff=[];results={}
    if train.sum()<50 or validation.sum()<50:return [],[{'scope':scope,'user_id':uid,'issue':'insufficient_split_rows'}],[]
    scaler=StandardScaler().fit(features.loc[train]);matrix=scaler.transform(features)
    # Detect exact dependencies; never interpret a ridge coefficient as an
    # independently identified effect when design columns overlap.
    xt=np.column_stack([np.ones(train.sum()),matrix[train]]);_,r,piv=qr(xt,mode='economic',pivoting=True)
    diag=np.abs(np.diag(r));rank=int((diag>max(diag.max(),1)*1e-9).sum());names=['intercept']+features.columns.tolist()
    dependent=[names[i] for i in piv[rank:]]
    audits.append({'scope':scope,'user_id':uid,'n_train':int(train.sum()),'n_validation':int(validation.sum()),'rank':rank,'n_columns':len(names),'dependent_columns':'|'.join(dependent),'choice_target_equal_after_correct':bool(g.loc[g.prev_error.eq(0),'prev_choice'].eq(g.loc[g.prev_error.eq(0),'prev_target']).all()),'n_previous_errors_train':int(g.loc[train,'prev_error'].sum())})
    for removed in ['none','choice','condition','outcome']:
        use=np.array([c not in blocks.get(removed,[]) for c in features]);xx=matrix[:,use]
        for outcome in ['error','rt']:
            tr=train.copy();va=validation.copy()
            if outcome=='rt':tr &= g.error.eq(0).to_numpy();va &= g.error.eq(0).to_numpy()
            yy=g.error.to_numpy(int) if outcome=='error' else np.log(g.rt.to_numpy(float))
            if tr.sum()<20 or va.sum()<20 or (outcome=='error' and len(np.unique(yy[tr]))<2):
                results[(outcome,removed)]=np.nan;continue
            estimator=LogisticRegression(C=1.,solver='liblinear',max_iter=1000,random_state=20260911) if outcome=='error' else Ridge(alpha=1.)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning);estimator.fit(xx[tr],yy[tr])
            if any(issubclass(w.category,ConvergenceWarning) for w in caught):raise RuntimeError(f'Nonconverged {uid} {scope} {outcome}')
            pred=estimator.predict_proba(xx[va])[:,1] if outcome=='error' else estimator.predict(xx[va])
            if outcome=='error':pred=np.clip(pred,1e-10,1-1e-10);loss=-(yy[va]*np.log(pred)+(1-yy[va])*np.log(1-pred)).mean()
            else:loss=np.mean((yy[va]-pred)**2)
            results[(outcome,removed)]=float(loss)
            if removed=='none':
                coeff.extend(dict(scope=scope,user_id=uid,outcome=outcome,feature=c,coefficient=float(v),interpretation='regularized predictive coefficient; not causal') for c,v in zip(features.columns[use],np.ravel(estimator.coef_)))
    for outcome in ['error','rt']:
        for family in blocks:
            full=results.get((outcome,'none'),np.nan);without=results.get((outcome,family),np.nan)
            rows.append(dict(scope=scope,user_id=uid,outcome=outcome,family=family,full_loss=full,without_family_loss=without,predictive_gain=without-full))
    return rows,audits,coeff


def prepare_raw(path,age):
    raw=pd.read_csv(path);raw['source_row_index']=raw.index;d,audit=clean_participant(raw)
    f=pd.DataFrame({'row_index':d.source_row_index,'user_id':str(int(d.user_id.iloc[0])),'nth_play':d.nth_play,'trial':d.trial,'target':d.target_direction.astype(str).map(MAP),'flanker':d.flanker_direction.astype(str).map(MAP),'choice':d.response_direction.astype(str).map(MAP),'error':(~d.correct).astype(int),'rt':d.rt_s,'congruency':d.target_direction.astype(str).ne(d.flanker_direction.astype(str)).astype(int),'layout':d.stimulus_layout,'x':d.xpos,'y':d.ypos})
    f=segmentize(f);sessions=sorted(f.nth_play.unique());f['is_training']=f.nth_play.isin(sessions[:len(sessions)//2]);return f,audit


def summary_table(table,groupcols,metrics):
    rows=[]
    for keys,g in table.groupby(groupcols,dropna=False):
        if not isinstance(keys,tuple):keys=(keys,)
        for metric in metrics:
            mean,low,high,n=interval(g[metric]);values=g[metric].dropna()
            sign=np.sign(mean);prop=float((values*sign>0).mean()) if len(values) else np.nan
            rows.append({**dict(zip(groupcols,keys)),'metric':metric,'mean':mean,'ci_low':low,'ci_high':high,'n_participants':n,'proportion_same_direction':prop})
    return pd.DataFrame(rows)


def run(output_dir=OUT):
    out=Path(output_dir)/'human_recomputed';out.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(SOURCE/'aligned_trial_manifest.csv.gz',dtype={'user_id':str});models=pd.read_csv(SOURCE/'C0v2/trials.csv.gz',dtype={'user_id':str},low_memory=False)
    records=[];prediction_rows=[];audits=[];coeffs=[];cleaning=[];source_hashes={}
    with threadpool_limits(limits=1):
        for uid,mg in manifest.groupby('user_id',sort=True):
            checkpoint=out/f'participant_{uid}.json'
            if checkpoint.exists():
                pack=json.loads(checkpoint.read_text())
                if pack.get('prediction_version') != 2:
                    path=ROOT/f'data/vam_data/user{uid}df.csv';d,_=prepare_raw(path,mg.age_group.iloc[0]);pr=[];au=[];co=[]
                    assert digest(path)==pack['source_sha256']
                    for scope,data in [('full',d),('matched',d[d.row_index.isin(mg.row_index)].copy())]:
                        data=segmentize(data)
                        if scope=='matched':data['is_training']=data.row_index.map(mg.set_index('row_index').is_training).astype(bool)
                        a,b,c=predictions(data,scope,uid);pr+=a;au+=b;co+=c
                    pack.update(predictions=pr,audit=au,coefficients=co,prediction_version=2);dump(checkpoint,pack)
            else:
                path=ROOT/f'data/vam_data/user{uid}df.csv';d,qa=prepare_raw(path,mg.age_group.iloc[0]);rec=[];pr=[];au=[];co=[]
                for scope,data in [('full',d),('matched',d[d.row_index.isin(mg.row_index)].copy())]:
                    data=segmentize(data)
                    if scope=='matched':
                        trainmap=mg.set_index('row_index').is_training;data['is_training']=data.row_index.map(trainmap).astype(bool)
                    for shuffled in [False,True]:rec.extend(descriptors(data,scope,uid,shuffled))
                    a,b,c=predictions(data,scope,uid);pr+=a;au+=b;co+=c
                # Model on the identical canonical-cleaned matched trials, with
                # censored choices creating gaps rather than being called correct.
                model=models[models.user_id.eq(uid)&models.row_index.isin(d.row_index)].copy();h=d.set_index('row_index').loc[model.row_index]
                valid=model.crossed.to_numpy(bool);f=h.reset_index(drop=True).copy();f['choice']=model.pred_choice.to_numpy();f['error']=1-model.model_correct.to_numpy(float);f['rt']=model.pred_rt.to_numpy(float);f['is_training']=model.is_training.to_numpy(bool)
                f=segmentize(f.loc[valid]);rec.extend(descriptors(f,'C0v2_matched',uid,False))
                pack={'records':rec,'predictions':pr,'audit':au,'coefficients':co,'cleaning':qa,'source_sha256':digest(path),'prediction_version':2};dump(checkpoint,pack)
            records+=pack['records'];prediction_rows+=pack['predictions'];audits+=pack['audit'];coeffs+=pack['coefficients'];cleaning.append(pack['cleaning']);source_hashes[uid]=pack['source_sha256'];print('Human histories',uid,flush=True)
    t=pd.DataFrame(records);pred=pd.DataFrame(prediction_rows);qa=pd.DataFrame(audits)
    t.to_csv(out/'participant_history_contrasts.csv',index=False);pred.to_csv(out/'participant_predictive_gains.csv',index=False);qa.to_csv(out/'identifiability_audit.csv',index=False);pd.DataFrame(coeffs).to_csv(out/'predictive_coefficients.csv',index=False);pd.DataFrame(cleaning).to_csv(out/'cleaning_audit.csv',index=False)
    metrics=sum(PRIMARY.values(),[])+['outcome_error_delta_current0','outcome_error_delta_current1','error_repeats_previous_choice','uniform_wrong_direction_reference']
    ss=summary_table(t,['scope','split','shuffled','lag'],metrics);ss.to_csv(out/'history_contrast_summary.csv',index=False)
    real=t[~t.shuffled & ~t.scope.eq('C0v2_matched')]
    shuffled=t[t.shuffled]
    ordergap=real.merge(shuffled,on=['scope','user_id','split','lag'],suffixes=('_real','_shuffled'),validate='one_to_one')
    for metric in metrics:ordergap[metric]=ordergap[metric+'_real']-ordergap[metric+'_shuffled']
    ordergap[['scope','user_id','split','lag']+metrics].to_csv(out/'real_minus_shuffled_participant.csv',index=False)
    summary_table(ordergap,['scope','split','lag'],metrics).to_csv(out/'real_minus_shuffled_summary.csv',index=False)
    ps=summary_table(pred,['scope','family','outcome'],['predictive_gain']);ps.to_csv(out/'predictive_gain_summary.csv',index=False)
    # Matched, paired human-minus-C0v2 gaps, separate from full-data effects.
    hu=t[t.scope.eq('matched')&~t.shuffled];mo=t[t.scope.eq('C0v2_matched')]
    paired=hu.merge(mo,on=['user_id','split','lag'],suffixes=('_human','_model'),validate='one_to_one')
    for metric in metrics:paired[metric]=paired[metric+'_human']-paired[metric+'_model']
    paired[['user_id','split','lag']+metrics].to_csv(out/'human_minus_C0v2_participant.csv',index=False)
    gap=summary_table(paired,['split','lag'],metrics);gap.to_csv(out/'human_minus_C0v2_summary.csv',index=False)
    decisions=[]
    for family,ms in PRIMARY.items():
        for metric in ms:
            splitrows=ss[ss.scope.eq('full')&~ss.shuffled&ss.lag.eq(1)&ss.metric.eq(metric)].set_index('split')
            v=splitrows.loc['validation'];d=splitrows.loc['discovery'];outcome='error' if 'error' in metric else 'rt'
            p=ps[ps.scope.eq('full')&ps.family.eq(family)&ps.outcome.eq(outcome)].iloc[0]
            g=gap[gap.split.eq('validation')&gap.lag.eq(1)&gap.metric.eq(metric)].iloc[0]
            identifiable=not any(qa.loc[qa.scope.eq('full'),'dependent_columns'].fillna('').str.contains('previous_choice_matches_target|previous_error|condition_interaction'))
            support=bool(d['mean']*v['mean']>0 and v.ci_low*v.ci_high>0 and v.proportion_same_direction>.5 and p.ci_low>0 and g.ci_low*g.ci_high>0 and g.proportion_same_direction>.5)
            decisions.append(dict(family=family,metric=metric,discovery_validation_agree=bool(d['mean']*v['mean']>0),validation_effect_nonzero=bool(v.ci_low*v.ci_high>0),majority_participants=bool(v.proportion_same_direction>.5),joint_predictive_gain_supported=bool(p.ci_low>0),C0v2_gap_supported=bool(g.ci_low*g.ci_high>0 and g.proportion_same_direction>.5),meets_association_gates=support,independent_coefficient_identified=identifiable))
    dec=pd.DataFrame(decisions);dec.to_csv(out/'mechanism_recommendation_gates.csv',index=False)
    make_figures(ss,ps,gap,out)
    dump(out/'status.json',{'completed':True,'participants':len(source_hashes),'cleaned_trials':sum(a['final_trials'] for a in cleaning),'bootstrap_repetitions':2000,'seed':20260911,'source_sha256':source_hashes,'recommendable_associations':dec.loc[dec.meets_association_gates,'family'].unique().tolist(),'models':'one intercept per participant; joint ridge logistic C=1 and logRT ridge alpha=1; train-only standardization; drop whole source block','limits':'Existing participants; descriptive/forecast associations, not causal identification. One fixed within-segment shuffled realization, not a permutation p-value. Collinear designs identified explicitly.'})


def make_figures(ss,ps,gap,out):
    titles={'choice_error_benefit':'Choice alignment: error benefit','choice_rt_benefit_s':'Choice alignment: RT benefit',
            'condition_error_adaptation':'Prior conflict: error-cost reduction','condition_rt_adaptation_s':'Prior conflict: RT-cost reduction',
            'outcome_error_delta':'After error: error-risk increase','outcome_rt_delta_s':'After error: slowing on correct trials'}
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for col,(fam,ms) in enumerate(PRIMARY.items()):
        for row,metric in enumerate(ms):
            ax=axes[row,col]
            for scope,shuffled,color,ls,label in [('full',False,BLACK,'-','Human full'),('matched',False,ORANGE,'-','Human matched'),('full',True,GRAY,':','Human shuffled'),('C0v2_matched',False,BLUE,'--','C0v2 matched')]:
                z=ss[ss.scope.eq(scope)&ss.shuffled.eq(shuffled)&ss.split.eq('validation')&ss.metric.eq(metric)].sort_values('lag');ax.plot(z.lag,z['mean'],ls,color=color,marker='o',ms=3,label=label);ax.fill_between(z.lag,z.ci_low,z.ci_high,color=color,alpha=.1)
            ax.axhline(0,color=GRAY,lw=.5);ax.set(title=titles[metric],xlabel='Lag (trials)',xticks=range(1,6),ylabel='Probability difference' if row==0 else 'RT difference (s)')
    axes[0,0].legend(frameon=False,fontsize=7);fig.suptitle('Three history sources: later sessions');fig.text(.5,0,'75 participants; equal participant weights; shaded areas: 95% participant-bootstrap intervals. Evaluable counts vary by contrast.',ha='center',fontsize=8);fig.tight_layout(rect=(0,.025,1,1));save(fig,out,'three_history_sources')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,outcome in zip(axes,['error','rt']):
        z=ps[ps.scope.eq('full')&ps.outcome.eq(outcome)].set_index('family').reindex(PRIMARY)
        ax.bar(range(3),z['mean'],color=[BLUE,ORANGE,GRAY]);ax.errorbar(range(3),z['mean'],yerr=[z['mean']-z.ci_low,z.ci_high-z['mean']],fmt='none',color=BLACK,capsize=3);ax.axhline(0,color=BLACK,lw=.5);ax.set(xticks=range(3),xticklabels=list(PRIMARY),title=outcome,ylabel='Loss without source - full model')
    fig.suptitle('Unique predictive contribution on later sessions');fig.tight_layout();save(fig,out,'history_predictive_contributions')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    args=parser.parse_args()
    run(args.output_dir)
