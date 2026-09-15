#!/usr/bin/env python3
"""Faithful fixed CR1 binary-state replay on the existing chronological pilot.

The old CR1 port copied SD1's A=.10 Gaussian state and opposite-sign gate.
This audit uses CR1's actual A=.08 binary enhancement state, rho=.75, and
five fixed seeds. No SD1 success certificate is imported.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from project_paths import PROJECT_ROOT as ROOT
from competitive_recovery_ww import apply_competitive_recovery, state_transition
from run_candidate_SD1_persistence import make_pilot, boundaries, lag_pairs, serial_metric, PILOT, CACHE
from run_candidate_SD1_persistent_target_recovery import simulate, dynamics, digest

DEFAULT = ROOT/'artifacts/results/cr1_true_sequence_audit_20260910_v1'
SEEDS = tuple(range(2026091001, 2026091006))


def matched_shuffle(q, reset, seed):
    result = q.copy()
    rng = np.random.default_rng(seed)
    for segment in np.unique(np.cumsum(reset)):
        ix = np.flatnonzero(np.cumsum(reset) == segment)
        result[ix] = q[rng.permutation(ix)]
        assert np.array_equal(np.sort(result[ix]), np.sort(q[ix]))
    return result


def mix_rows(low, high, q):
    assert len(low) == len(high) == len(q)
    out = low.copy()
    out.loc[q == 1] = high.loc[q == 1]
    out['enhancement_state'] = q
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT)
    out = parser.parse_args().output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source_onsets = ROOT/'artifacts/results/candidate_SD1_persistent_target_recovery/recovery_onset.json'
    sources = [PILOT, CACHE, source_onsets, Path(__file__), ROOT/'code/scripts/competitive_recovery_ww.py',
               ROOT/'code/scripts/vgg_wongwang_lim.py', ROOT/'code/scripts/canonical_choice_rt.py']
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    (out/'protocol.json').write_text(json.dumps(dict(strength=.08, rho=.75, probability=.5, seeds=SEEDS,
        state='binary enhancement; state=1 improves target-minus-flanker input, NOT vulnerability',
        onsets='20-29: 14; other ages: 22, matching fixed CR1 transfer', ramp=5,
        scope='previously inspected 3072-row chronological pilot; no heldout human-fit claim',
        controls=['CANONICAL', 'IID', 'PERSISTENT', 'SHUFFLE'],
        sequence_reset='participant, session or nonconsecutive trial',
        inference='all controls reported as diagnostic even if no current choices change; no copied SD1 gate',
        serial_rule='generic and current-I lag1 both positive and above IID and SHUFFLE in >=4/5 seeds each',
        state_mapping='report paired q=1 minus q=0 at same stimuli; no parameter tuning',
        inputs=hashes), indent=2)+'\n')
    # Only immutable onset metadata is shared; no copied pass classification.
    (out/'recovery_onset.json').write_bytes(source_onsets.read_bytes())
    torch.set_num_threads(1)
    subset, prepared, baseline = make_pilot(out)
    reset = boundaries(subset)
    high_parts, static = [], []
    for age, p in prepared.items():
        onset = 14 if age == '20-29' else 22
        item = p['item']
        b, _ = dynamics(p['baseline'], p['states'], onset)
        target, flanker = b.target_label.to_numpy(int), b.flanker_label.to_numpy(int)
        x = item['input']
        modified = apply_competitive_recovery(x, target, flanker, strength=.08, state=np.ones(len(b)), onset=onset, ramp=5)
        f, st = simulate(item, modified)
        assert np.array_equal(st[:, :onset+1], p['states'][:, :onset+1])
        f, _ = dynamics(f, st, onset)
        f['fast_cutoff_s'] = b.fast_cutoff_s
        inc = b.congruency.eq(1)
        both_correct = inc & b.crossed & f.crossed & b.model_correct & f.model_correct
        both_recovered = inc & b.recovery_before_commitment & f.recovery_before_commitment
        static.append(dict(age_group=age, onset=onset, n=len(f),
                           choices_changed=int((f.pred_choice != b.pred_choice).sum()),
                           errors_removed=int((b.crossed & ~b.model_correct & f.crossed & f.model_correct).sum()),
                           errors_added=int((b.crossed & b.model_correct & f.crossed & ~f.model_correct).sum()),
                           paired_correct_rt_change_s=(f.loc[both_correct, 'pred_rt']-b.loc[both_correct, 'pred_rt']).mean(),
                           paired_recovery_change_s=(f.loc[both_recovered, 'recovery_time_s']-b.loc[both_recovered, 'recovery_time_s']).mean(),
                           no_commit_change=int((~f.crossed).sum()-(~b.crossed).sum())))
        # Verify endpoint recombination by actually running a mixed input.
        q = np.random.default_rng(SEEDS[0]).integers(0, 2, len(b))
        mx = apply_competitive_recovery(x, target, flanker, strength=.08, state=q, onset=onset, ramp=5)
        mf, ms = simulate(item, mx)
        assert np.array_equal(ms, np.where(q[:, None, None] == 1, st, p['states']))
        assert np.array_equal(mf.pred_choice, np.where(q == 1, f.pred_choice, b.pred_choice))
        high_parts.append(f)
    high = pd.concat(high_parts).sort_values('diagnostic_order').reset_index(drop=True)
    pd.DataFrame(static).to_csv(out/'paired_static_mapping.csv', index=False)
    audit, serial, transitions, lags = [], [], [], []
    for seed in SEEDS:
        q = state_transition(reset, rho=.75, bad_probability=.5, seed=seed)
        iid = state_transition(reset, rho=0, bad_probability=.5, seed=seed)
        sh = matched_shuffle(q, reset, seed+100)
        split = len(q)//2
        assert np.array_equal(state_transition(reset[:split], rho=.75, bad_probability=.5, seed=seed), q[:split])
        # Changing earlier reset boundaries cannot leak into any later segment.
        altered = reset.copy()
        altered[:split] = True
        other = state_transition(altered, rho=.75, bad_probability=.5, seed=seed)
        later_starts = np.flatnonzero(reset & (np.arange(len(q)) >= split))
        assert len(later_starts) and np.array_equal(other[later_starts[0]:], q[later_starts[0]:])
        now, previous = lag_pairs(reset, 1)
        audit.append(dict(seed=seed, mean_state=float(q.mean()), lag1_acf=float(np.corrcoef(q[now],q[previous])[0,1]),
                          shuffle_multiset=True, prefix_causality=True, boundary_isolation=True, exact_mixed_simulation=True))
        for label, state in [('CANONICAL', np.zeros(len(q))), ('IID', iid), ('PERSISTENT', q), ('SHUFFLE', sh)]:
            f = mix_rows(baseline, high, state)
            f['condition'], f['seed'] = label, seed
            f.to_csv(out/f'{label}_{seed}.csv.gz', index=False)
            for scope, current_i in [('generic', False), ('I', True)]:
                serial.append(dict(seed=seed, condition=label, scope=scope, **serial_metric(f, reset, current_i=current_i)))
            for prev in [0, 1]:
                for curr in [0, 1]:
                    transitions.append(dict(seed=seed, condition=label, previous_congruency=prev, current_congruency=curr,
                                            **serial_metric(f, reset, transition=(prev,curr))))
            for lag in range(1,6):
                lags.append(dict(seed=seed, condition=label, lag=lag, **serial_metric(f, reset, lag=lag)))
        print(f'completed chronological CR1 and controls, seed {seed}', flush=True)
    tab = pd.DataFrame(serial)
    tab.to_csv(out/'serial_results_by_seed.csv', index=False)
    pd.DataFrame(transitions).to_csv(out/'transition_results.csv', index=False)
    pd.DataFrame(lags).to_csv(out/'lag_results.csv', index=False)
    pd.DataFrame(audit).to_csv(out/'latent_state_audit.csv', index=False)
    checks = []
    for scope in ['generic','I']:
        w = tab[tab.scope.eq(scope)].pivot(index='seed',columns='condition',values='delta')
        positive = int((w.PERSISTENT > 0).sum())
        above_iid = int((w.PERSISTENT > w.IID+1e-12).sum())
        above_shuffle = int((w.PERSISTENT > w.SHUFFLE+1e-12).sum())
        checks.append(dict(scope=scope, positive_seeds=positive, above_iid_seeds=above_iid,
                           above_shuffle_seeds=above_shuffle, passed=min(positive,above_iid,above_shuffle)>=4))
    pd.DataFrame(checks).to_csv(out/'serial_pass_checks.csv', index=False)
    assert hashes == {str(p.relative_to(ROOT)): digest(p) for p in sources}
    status = dict(n_trials=len(baseline), n_participants=int(baseline.user_id.nunique()), n_segments=int(reset.sum()),
                  total_potential_choices_changed=int((high.pred_choice != baseline.pred_choice).sum()),
                  serial_pass=all(c['passed'] for c in checks), human_fit_validated=False, promotion=False,
                  binary_state_rho=.75, strength=.08, frozen_files_unchanged=True)
    (out/'status.json').write_text(json.dumps(status, indent=2)+'\n')
    print(json.dumps(status))

if __name__ == '__main__':
    main()
