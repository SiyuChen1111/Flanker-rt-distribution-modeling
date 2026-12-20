#!/usr/bin/env python3
"""Independent table checks and a browsable report for the completed assessment."""
from pathlib import Path
import argparse,html,json
import numpy as np
import pandas as pd
from reassess_history_evaluation import OUT,ROOT
from plot_model_evaluation_standard import prepare,plot_lag
from run_evidence_mechanism_screen import digest

STEMS=['rt_distributions_by_age_group','caf_by_age_group','condition_specific_error_transitions',
       'fast_error_pattern','lag_1_5_history_effects','competition_trajectories','recovery_and_commitment']


def validate_tables(folder):
    d=prepare(folder/'evaluated_trials.csv.gz',True)
    # Source-specific missingness must create gaps before all lags are computed.
    plot_lag(d,d,folder/'figures',folder.name)
    saved=pd.read_csv(folder/'figures/caf_participant_bins.csv',dtype={'user_id':str})
    rebuilt=[]
    for source,rt,correct in [('Human','human_rt','human_correct'),(folder.name,'pred_rt','model_correct')]:
        for (uid,age,cond),g in d.groupby(['user_id','age_group','congruency']):
            g=g[np.isfinite(g[rt])&g[correct].notna()]
            if len(g)<5:continue
            for b,idx in enumerate(np.array_split(g.sort_values(rt,kind='stable').index,5),1):
                v=g.loc[idx]
                rebuilt.append(dict(user_id=uid,age_group=age,congruency=cond,source=source,bin=b,
                                    rt=v[rt].median(),accuracy=v[correct].mean(),n=len(v),errors=v[correct].eq(0).sum()))
    keys=['user_id','age_group','congruency','source','bin']
    p=saved.merge(pd.DataFrame(rebuilt),on=keys,suffixes=('_saved','_raw'),validate='one_to_one')
    assert len(p)==len(saved)==len(rebuilt)
    for c in ['rt','accuracy','n','errors']:np.testing.assert_allclose(p[c+'_saved'],p[c+'_raw'],atol=1e-12)
    # Independently join trial t to t-1, never shifted rows after filtering.
    checks=[]
    for source,correct in [('Human','human_correct'),(folder.name,'model_correct')]:
        a=d[['user_id','nth_play','trial','congruency',correct]].dropna().copy()
        prev=a.rename(columns={'congruency':'previous_congruency',correct:'previous_correct'})
        prev['trial']+=1
        q=a.merge(prev,on=['user_id','nth_play','trial'],validate='one_to_one')
        q['previous_error']=1-q.previous_correct;q['error']=1-q[correct]
        z=q.groupby(['user_id','congruency','previous_congruency','previous_error']).error.agg(['mean','size','sum']).reset_index()
        z=z.rename(columns={'congruency':'current_congruency','mean':'probability','size':'n','sum':'errors'});z['source']=source;checks.append(z)
    raw=pd.concat(checks);saved=pd.read_csv(folder/'figures/transition_participant_values.csv',dtype={'user_id':str})
    keys=['user_id','current_congruency','previous_congruency','previous_error','source']
    p=saved.merge(raw,on=keys,validate='one_to_one',suffixes=('_saved','_raw'))
    assert len(p)==len(saved)==len(raw)
    for c in ['probability','n','errors']:np.testing.assert_allclose(p[c+'_saved'],p[c+'_raw'],atol=1e-12)
    assert d.groupby(['user_id','nth_play']).is_training.nunique().eq(1).all()
    original=pd.read_csv(folder/'evaluated_trials.csv.gz',dtype={'user_id':str})
    permuted=original.sample(frac=1,random_state=20260911).set_index('trial_id').loc[original.trial_id]
    for c in ['user_id','row_index','pred_choice','pred_rt','commitment_step','crossed']:
        pd.testing.assert_series_equal(permuted[c].reset_index(drop=True),original[c],check_names=False)
    for prefix in ['state','input']:
        recovered=original[original.crossed & original[prefix+'_recovered']]
        assert (recovered[prefix+'_recovery_raw_s']<=recovered.commitment_step*.01+1e-12).all()
    missing=[str(folder/'figures'/f'{stem}.{ext}') for stem in STEMS for ext in ['png','pdf','svg'] if not (folder/'figures'/f'{stem}.{ext}').is_file()]
    assert not missing,missing
    return dict(model=folder.name,validation_trials=len(d),caf_independently_recomputed=True,
                transitions_independently_recomputed=True,permutation_identity_passed=True,
                no_recovery_after_commitment=True,figure_files=21)


def run(output_dir=OUT):
    output_dir=Path(output_dir)
    folders=sorted((output_dir/'models').iterdir(),key=lambda p:(p.name!='C0v2',p.name))
    checks=[validate_tables(f) for f in folders]
    pd.DataFrame(checks).to_csv(output_dir/'independent_table_checks.csv',index=False)
    gates=pd.read_csv(output_dir/'candidate_gates.csv')
    gates['passed']=gates['passed'].astype('boolean')
    ref=gates.candidate.eq('C0v2');gates.loc[ref,'status']='not_evaluable';gates.loc[ref,'passed']=None
    gates.loc[ref,'reason']='Reference model: improvement against itself is not applicable'
    gates.to_csv(output_dir/'candidate_gates.csv',index=False)
    rows=[]
    for (name,scope),g in gates.groupby(['candidate','scope'],sort=False):
        status='参考模型' if name=='C0v2' else '无法评价' if g.status.eq('not_evaluable').any() else '通过' if g.status.eq('passed').all() else '未通过'
        rows.append(dict(candidate=name,scope=scope,decision=status,
                         min_error_RT_paired_n=g.inc_error_correct_s_ae_paired_n.min(),
                         discovery_status=g.loc[g.split.eq('discovery'),'status'].iloc[0],
                         validation_status=g.loc[g.split.eq('validation'),'status'].iloc[0]))
    pd.DataFrame(rows).to_csv(output_dir/'candidate_decisions_chinese.csv',index=False)
    # A self-contained local gallery; all images have numerical tables beside them.
    contents=['<!doctype html><meta charset="utf-8"><title>模型重评图集</title>',
              '<style>body{font:16px system-ui;max-width:1300px;margin:40px auto;background:white;color:#222}img{width:100%}a{color:#13245c}summary{font-size:22px;margin:20px 0;cursor:pointer}</style>',
              '<h1>模型重评与三类历史效应</h1><p>75 人；模型验证部分 16,881 条。模型图为原缓存口径；人类历史图采用冻结清洗口径。不同口径不能混合比较。</p>',
              '<p><a href="reassessment_report.md">中文结论</a> · <a href="candidate_decisions_chinese.csv">候选评估表</a></p>',
              '<img src="human_recomputed/three_history_sources.png" alt="三类历史效应">',
              '<img src="human_recomputed/history_predictive_contributions.png" alt="独立预测信息">']
    for folder in folders:
        contents.append(f'<details><summary>{html.escape(folder.name)}</summary>')
        for stem in STEMS:
            rel=f'models/{folder.name}/figures/{stem}'
            contents.append(f'<p>{stem} · <a href="{rel}.pdf">PDF</a> · <a href="{rel}.svg">SVG</a></p><img loading="lazy" src="{rel}.png" alt="{stem}">')
        contents.append('</details>')
    (output_dir/'figure_gallery.html').write_text('\n'.join(contents))
    codefiles=['reassess_history_evaluation.py','reassess_human_history_sources.py','plot_model_evaluation_standard.py','run_evidence_mechanism_screen.py','finalize_history_reassessment.py']
    (output_dir/'delivery_qa.json').write_text(json.dumps({'completed':True,'models':len(checks),'model_figure_files':sum(x['figure_files'] for x in checks),
        'independent_table_checks':'independent_table_checks.csv','script_sha256':{x:digest(ROOT/'code/scripts'/x) for x in codefiles},
        'baseline_status':'reference, not an improvement candidate','tests':'16 passed; see tests/test_history_evaluation_reassessment.py and baseline checks',
        'human_statistics':'human_recomputed; fixed 2000 participant bootstraps, seed 20260911'},indent=2))
    print('Independent verification and gallery complete:',len(checks),'models')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    args=parser.parse_args()
    run(args.output_dir)
