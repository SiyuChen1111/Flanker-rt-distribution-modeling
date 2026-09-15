#!/usr/bin/env python3
"""Replay CR1 against saved canonical trials; never treat reused rows as holdout.

This is an implementation correction, not a new parameter search. The original
CR1 constants are fixed. Selected age rows are not chronological; the legacy
persistent assignment is reproduced only to audit the old RT claim.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from project_paths import PROJECT_ROOT as ROOT
from competitive_recovery_ww import apply_competitive_recovery, state_transition
from run_corrected_model_all_age_groups import reference_scales, normalize_with_reference, load_group_cache
from run_natural_layer_to_time_var_ww_diagnostic import build_mu_schedule
from run_r5_choice_coupled_schedule_optimization import compressed_schedule
from run_candidate_SD1_persistent_target_recovery import simulate

AGES = ['30-39', '40-49', '50-59', '60-69']
SEEDS = tuple(range(2026091001, 2026091006))
SAVED = ROOT/'artifacts/results/c0v2_causal_commitment_baseline_20260813_v2/c0v2_all_age_trial_level_predictions.csv'
PARENT = ROOT/'artifacts/results/all_age_groups_20260806'
DEFAULT = ROOT/'artifacts/results/cr1_canonical_identity_audit_20260910_v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def participant_scores(frame):
    """Equal participant weights; censoring never removes human observations."""
    rows = []
    for uid, f in frame.groupby('user_id', sort=False):
        qerr, accerr, caferr, h6err = [], [], [], []
        for con in [0, 1]:
            c = f[f.congruency.eq(con)]
            m = c[c.crossed]
            if len(m) < 10 or len(c) < 10:
                continue
            quantiles = np.linspace(.1, .9, 9)
            qerr.append(np.mean((np.quantile(m.pred_rt, quantiles)-np.quantile(c.human_rt, quantiles))**2))
            accerr.append(abs(m.model_correct.mean()-c.human_correct.mean()))
            if con == 1:
                model_order = m.sort_values(['pred_rt', 'row_index'], kind='stable')
                human_order = c.sort_values(['human_rt', 'row_index'], kind='stable')
                ma = [v.model_correct.mean() for v in np.array_split(model_order, 5)]
                ha = [v.human_correct.mean() for v in np.array_split(human_order, 5)]
                caferr.append(np.mean((np.asarray(ma)-ha)**2))
                if min(m.model_correct.sum(), (~m.model_correct).sum(), c.human_correct.sum(), (~c.human_correct).sum()) >= 2:
                    mg = m.loc[~m.model_correct, 'pred_rt'].mean()-m.loc[m.model_correct, 'pred_rt'].mean()
                    hg = c.loc[~c.human_correct, 'human_rt'].mean()-c.loc[c.human_correct, 'human_rt'].mean()
                    h6err.append(abs(mg-hg))
        if qerr:
            rows.append(dict(user_id=str(uid), rt_mse=np.mean(qerr), accuracy_discrepancy=np.mean(accerr),
                             caf_mse=np.mean(caferr) if caferr else np.nan,
                             h6_discrepancy=np.mean(h6err) if h6err else np.nan))
    return pd.DataFrame(rows)


def calibrated_frame(frame, saved):
    # The saved fixed component is independent of candidate choice and RT.
    # Raw step timestamps in the archive have float32 rounding; use saved RT
    # plus the integer commitment shift to get bitwise neutral identity.
    out = frame.copy()
    scale = saved.decision_time_scale.to_numpy(float)
    delta = (out.commitment_step.to_numpy(int)-saved.commitment_step.to_numpy(int))*.01*scale
    out['pred_rt'] = np.where(out.crossed, saved.pred_rt.to_numpy(float)+delta, np.nan)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    params_path = PARENT/'results/all_age_group_parameters.csv'
    sources = [SAVED, params_path, ROOT/'configs/c0_all_age_diagnostic_extension.json',
               ROOT/'code/scripts/competitive_recovery_ww.py', Path(__file__),
               ROOT/'code/scripts/vgg_wongwang_lim.py', ROOT/'code/scripts/canonical_choice_rt.py']
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    protocol = dict(strength=.08, onset=22, ramp=5, probability=.5, rho=.75, seeds=SEEDS,
                    data_scope='previously inspected 20000 diagnostic rows; NOT held out',
                    profiles=['C0v2', 'constant_half', 'IID', 'legacy_arbitrary_order'],
                    timing='saved per-row RT + .01 * saved scale * commitment-step change; no new t0 draws',
                    selection='none; fixed original CR1 constants; no model promotion',
                    serial_claim=False, inputs=hashes)
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    torch.set_num_threads(1)
    saved_all = pd.read_csv(SAVED, low_memory=False)
    params = pd.read_csv(params_path).set_index('age_group')
    scales = reference_scales()
    scores, audits, summaries = [], [], []
    for age in AGES:
        saved = saved_all[saved_all.age_group.eq(age)].reset_index(drop=True)
        z = load_group_cache(PARENT, age)
        for col, key in [('row_index', 'row_indices'), ('target_label', 'target_labels'), ('flanker_label', 'flanker_labels'), ('congruency', 'congruency')]:
            assert np.array_equal(saved[col], z[key]), (age, col)
        assert np.array_equal(saved.user_id.astype(str), z['user_id'].astype(str))
        assert np.allclose(saved.human_rt, z['true_rt'], atol=1e-7, rtol=0)
        p = saved.iloc[0]
        mu = build_mu_schedule(normalize_with_reference(z, scales), compressed_schedule(p.compression, p.late_shift_s, p.width_scale), float(params.loc[age, 'evidence_gain'])).numpy()
        base = saved.copy()
        base['fixed_nondecision_component'] = 0.
        cfg = dict(threshold=float(params.loc[age, 'threshold']), sustained_k=int(p.sustained_k), margin=float(p.margin), min_decision_time_seconds=float(p.min_decision_time))
        item = dict(base=base, input=mu, cfg=cfg)
        neutral, states0 = simulate(item, mu)
        for col in ['pred_choice', 'commitment_step', 'crossed']:
            assert np.array_equal(neutral[col], saved[col]), (age, col)
        neutral = calibrated_frame(neutral, saved)
        assert np.array_equal(neutral.pred_rt, saved.pred_rt)
        target = saved.target_label.to_numpy(int)
        flanker = saved.flanker_label.to_numpy(int)
        endpoints = {}
        for q in [.5, 1.]:
            effective = apply_competitive_recovery(mu, target, flanker, strength=.08, state=np.full(len(base), q), onset=22, ramp=5)
            f, states = simulate(item, effective)
            assert np.array_equal(states[:, :23], states0[:, :23])
            assert np.array_equal(effective[target == flanker], mu[target == flanker])
            endpoints[q] = calibrated_frame(f, saved)
        audits.append(dict(age_group=age, n=len(base), choice_identity=True, commitment_identity=True, crossing_identity=True, rt_identity=True, prefix_identity=True, finite_states=True))
        profiles = [('C0v2', 0, neutral), ('constant_half', 0, endpoints[.5])]
        # Binary state affects current input only. Exact endpoint row selection
        # is equivalent to recomputing independent within-trial WW trajectories.
        for seed in SEEDS:
            for label, rho in [('IID', 0.), ('legacy_arbitrary_order', .75)]:
                reset = np.ones(len(base), bool) if rho == 0 else np.arange(len(base)) == 0
                q = state_transition(reset, rho=rho, bad_probability=.5, seed=seed+sum(map(ord, age)))
                f = neutral.copy()
                f.loc[q == 1] = endpoints[1.].loc[q == 1]
                f['enhancement_state'] = q
                profiles.append((label, seed, f))
        for label, seed, f in profiles:
            part = participant_scores(f)
            part['age_group'], part['profile'], part['seed'] = age, label, seed
            scores.append(part)
            qr = np.linspace(.1, .9, 9)
            summaries.append(dict(age_group=age, profile=label, seed=seed, n=len(f), n_participants=len(part),
                                  rt_rmse=float(np.sqrt(part.rt_mse.mean())),
                                  pooled_rt_rmse=float(np.sqrt(np.mean((np.quantile(f.loc[f.crossed, 'pred_rt'], qr)-np.quantile(f.human_rt, qr))**2))),
                                  accuracy_discrepancy=float(part.accuracy_discrepancy.mean()),
                                  caf_rmse=float(np.sqrt(part.caf_mse.mean())),
                                  no_commit=int((~f.crossed).sum())))
            f.to_csv(out/f'{age}_{label}_{seed}.csv.gz', index=False)
        print(f'{age}: exact saved baseline reproduced; scored fixed controls', flush=True)
    pd.DataFrame(audits).to_csv(out/'identity_audit.csv', index=False)
    pd.concat(scores, ignore_index=True).to_csv(out/'participant_scores.csv', index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out/'summary.csv', index=False)
    changes = []
    for (age, label), cell in summary.groupby(['age_group', 'profile']):
        if label == 'C0v2':
            continue
        b = summary[(summary.age_group == age) & (summary.profile == 'C0v2')].iloc[0]
        changes.append(dict(age_group=age, profile=label, n_seeds=len(cell),
                            rt_improvement_fraction=1-cell.rt_rmse.mean()/b.rt_rmse,
                            pooled_improvement_fraction=1-cell.pooled_rt_rmse.mean()/b.pooled_rt_rmse,
                            accuracy_discrepancy_change=cell.accuracy_discrepancy.mean()-b.accuracy_discrepancy,
                            caf_rmse_change=cell.caf_rmse.mean()-b.caf_rmse))
    pd.DataFrame(changes).to_csv(out/'changes.csv', index=False)
    assert hashes == {str(p.relative_to(ROOT)): digest(p) for p in sources}
    status = dict(canonical_identity_pass=True, frozen_files_unchanged=True, n_trials=20000,
                  previous_3p8_percent_claim_supported=False, heldout_validation=False,
                  serial_dependence_established=False, promotion=False)
    (out/'status.json').write_text(json.dumps(status, indent=2)+'\n')
    print(pd.DataFrame(changes).to_string(index=False))

if __name__ == '__main__':
    main()
