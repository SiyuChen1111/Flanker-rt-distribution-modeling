#!/usr/bin/env python3
"""Post-hoc explanatory trace of SA1 errors; never used to choose parameters."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from prepare_spatial_attention_experiment import OUT,dump
from run_spatial_attention_causal import prepared_scope
from spatial_attention_ww import assemble_ww_input,LAYER_NAMES


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,default=OUT)
    args=ap.parse_args();out=args.output_dir.resolve();folder=out/'core_causal'
    assert (folder/'complete.json').exists()
    result=out/'posthoc_error_trace';result.mkdir(exist_ok=True)
    dump(result/'analysis_scope.json',dict(status='post-hoc explanatory analysis after observing unexpected young-group error direction',
        purpose='test whether newly-created errors coincide with elevated early flanker current and premature commitment',
        no_parameter_selection_or_new_model_fitting=True,not_a_replacement_for_predeclared_gate=True))
    inputs=prepared_scope('core')
    scales=np.array([json.loads((out/'reference_scales.json').read_text())[k] for k in LAYER_NAMES],np.float32)
    records=[]
    for group,item in inputs.items():
        for profile in ['fast','slow','fixed','shifted_fast','global_matched_fast']:
            for path in sorted(folder.glob(f'{group}_{profile}_[0-9]*.csv')):
                start=int(path.stem.rsplit('_',1)[1]);f=pd.read_csv(path)
                ref=pd.read_csv(folder/f'{group}_neutral_{start:06d}.csv')
                z=np.load(path.with_suffix('.npz'));ev=z['evidence'];states=z['states'];diag=z['diagnostics']
                mu=assemble_ww_input(ev,scales,item['schedule'],item['cfg']['evidence_gain'])
                baseline=item['baseline_input'][start:start+len(f)]
                rows=np.arange(len(f));step=f.commitment_step.to_numpy(int)
                target=f.target_label.to_numpy(int);flanker=f.flanker_label.to_numpy(int)
                new=f.crossed & ~f.model_correct & ref.crossed & ref.model_correct & f.congruency.eq(1)
                retained=f.crossed & f.model_correct & ref.crossed & ref.model_correct & f.congruency.eq(1)
                for label,mask in [('new_I_error',new),('retained_I_correct',retained)]:
                    for i in np.flatnonzero(mask):
                        t=step[i];tg=target[i];fl=flanker[i]
                        records.append(dict(profile=profile,analysis_group=group,user_id=f.user_id.iloc[i],row_index=f.row_index.iloc[i],kind=label,
                            candidate_commitment_s=t*.01,baseline_commitment_s=ref.decision_time.iloc[i],
                            commitment_shift_s=t*.01-ref.decision_time.iloc[i],choice_is_flanker=bool(f.pred_choice.iloc[i]==fl),
                            target_mu_at_commitment=float(mu[i,t,tg]),flanker_mu_at_commitment=float(mu[i,t,fl]),
                            target_mu_change_at_same_time=float(mu[i,t,tg]-baseline[i,t,tg]),
                            flanker_mu_change_at_same_time=float(mu[i,t,fl]-baseline[i,t,fl]),
                            target_minus_flanker_state_at_commitment=float(states[i,t,tg]-states[i,t,fl]),
                            delivered_conv3_mass_ratio=float(diag[i,t,4]/diag[i,t,2])))
    raw=pd.DataFrame(records);raw.to_csv(result/'paired_trial_trace.csv.gz',index=False)
    sums=[]
    for (profile,kind),cell in raw.groupby(['profile','kind']):
        for group,part in [('ALL',cell)]+list(cell.groupby('analysis_group')):
            vals=part.select_dtypes(include=['number','bool']).mean().to_dict()
            for k in ['user_id','row_index']:vals.pop(k,None)
            sums.append(dict(profile=profile,kind=kind,analysis_group=group,n=len(part),participants=part.user_id.nunique(),**vals))
    pd.DataFrame(sums).to_csv(result/'trace_summary.csv',index=False)
    print('Post-hoc error timing and input-current trace saved',flush=True)


if __name__=='__main__':main()
