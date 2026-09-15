#!/usr/bin/env python3
"""Conditional SD1 Stage 2; no behavior enters the autonomous latent process."""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr
from scipy.stats import ks_2samp, spearmanr

from competitive_recovery_ww import apply_competitive_recovery
from run_candidate_SD1_persistent_target_recovery import (
    ROOT, OUT, RHOS, SEEDS, digest, dump, frozen_hashes, gate_weights,
    modulate, simulate, dynamics, recovery_start,
)
from run_candidate_B_directional_initial_state import make_inputs
from run_candidate_C_L0_locus_screen import ww_batch, readout_batch

PILOT = ROOT / "artifacts/results/candidate_B_directional_initial_state_20260816/candidate_B_diagnostic_subset.csv"
CACHE = ROOT / "artifacts/results/candidate_C_L0_locus_screen_20260816/candidate_C_L0_regenerated_evidence_cache.npz"
PARAMS = ROOT / "artifacts/results/all_age_groups_20260806/results/all_age_group_parameters.csv"
TIMING = ROOT / "artifacts/results/all_age_groups_20260806/all_age_model_update_20260807/results/updated_model_parameters_by_age.csv"


def boundaries(f):
    reset = np.ones(len(f), bool)
    reset[1:] = ((f.user_id.to_numpy()[1:] != f.user_id.to_numpy()[:-1]) |
                 (f.nth_play.to_numpy()[1:] != f.nth_play.to_numpy()[:-1]) |
                 (np.diff(f.trial.to_numpy()) != 1))
    return reset


def ar_state(reset, initial, eps, rho):
    z = np.empty(len(reset))
    for i in range(len(reset)):
        z[i] = initial[i] if reset[i] else rho*z[i-1] + np.sqrt(1-rho*rho)*eps[i]
    return z


def lag_pairs(reset, lag):
    segment = np.cumsum(reset)
    now = np.arange(lag, len(reset)); prior = now - lag
    keep = segment[now] == segment[prior]
    return now[keep], prior[keep]


def make_pilot(out):
    subset = pd.read_csv(PILOT)
    assert np.array_equal(subset.diagnostic_order, np.arange(len(subset)))
    assert not subset.duplicated(["user_id", "nth_play", "trial"]).any()
    with np.load(CACHE, allow_pickle=True) as z:
        evidence = {k:z[k] for k in z.files}
    x, _ = make_inputs(subset, evidence)
    params = pd.read_csv(PARAMS).set_index("age_group")
    onset_core = json.loads((out / "recovery_onset.json").read_text())["onset_step_by_group"]
    core_names = {"20-29":"young_20_29", "80-89":"older_80_89"}
    prepared, baselines, onsets, audit = {}, [], {}, []
    t0_rng = np.random.default_rng(20260530)
    draws = t0_rng.standard_normal(len(subset))
    # Original seven-group deterministic replay provides an independent identity comparison.
    old_states, _ = ww_batch(x.astype(np.float64))
    old_read = readout_batch(old_states, subset.age_group.map(params.threshold).to_numpy(), subset.age_group.map(params.margin).to_numpy())
    for age, indexes in subset.groupby("age_group", sort=False).groups.items():
        ix = np.asarray(indexes)
        base = subset.iloc[ix].copy().reset_index(drop=True)
        base = base[["diagnostic_order", "user_id", "age_group", "nth_play", "trial", "target_label", "flanker_label", "congruency_code", "global_stimulus_key"]]
        base["congruency"] = base.congruency_code
        base["row_index"] = base.diagnostic_order
        base["analysis_group"] = str(age)
        p = params.loc[age]
        cfg = dict(threshold=float(p.threshold), sustained_k=int(p.sustained_k), margin=float(p.margin), min_decision_time_seconds=0.)
        base["fixed_nondecision_component"] = np.maximum(float(p.t0_mean) + float(p.t0_sd)*draws[ix], .05)
        item = dict(base=base, cfg=cfg, input=x[ix])
        f, states = simulate(item, item["input"])
        assert np.array_equal(f.pred_choice, old_read["choice"][ix])
        assert np.array_equal(f.commitment_step, old_read["commitment_step"][ix])
        assert np.array_equal(f.crossed, old_read["crossed"][ix])
        max_diff = float(abs(states - old_states[ix]).max())
        before_commit = np.arange(80)[None, :] <= f.commitment_step.to_numpy()[:, None]
        pre_diff = float(abs(states - old_states[ix])[before_commit].max())
        assert pre_diff < 2e-5
        # Legacy replay uses float64 with a differently ordered recurrence.
        # Exact parent identity is established by the canonical implementation,
        # not by a bitwise comparison to that independent numerical reference.
        repeated, repeated_states = simulate(item, item["input"].copy())
        assert np.array_equal(states, repeated_states)
        assert np.array_equal(f.pred_choice, repeated.pred_choice)
        assert np.array_equal(f.commitment_step, repeated.commitment_step)
        if age in core_names:
            onset = onset_core[core_names[age]]
        else:
            d = states[np.arange(len(f)), :, f.target_label.to_numpy(int)] - states[np.arange(len(f)), :, f.flanker_label.to_numpy(int)]
            onset = recovery_start(d[f.congruency.eq(1)].mean(axis=0))[0]
            if not np.isfinite(onset):
                raise ValueError(f"No recovery onset for pilot age {age}")
        onset = int(onset); onsets[age] = onset
        f, _ = dynamics(f, states, onset)
        f["fast_cutoff_s"] = f.user_id.map(f[f.congruency.eq(1)].groupby("user_id").pred_rt.quantile(.2))
        prepared[age] = dict(item=item, baseline=f, states=states, onset=onset, indexes=ix)
        baselines.append(f)
        audit.append(dict(age_group=age, n=len(f), n_participants=f.user_id.nunique(), choice_identity=True,
                          commitment_identity=True, crossing_identity=True, max_state_abs_difference=max_diff,
                          precommit_state_abs_difference=pre_diff, canonical_repeat_bitwise_identity=True,
                          precommit_trajectory_tolerance=2e-5, onset_step=onset,
                          onset_source="frozen Stage-1 core" if age in core_names else "same preregistered model-only mean-state rule on frozen pilot"))
    pd.DataFrame(audit).to_csv(out / "chronological_identity_audit.csv", index=False)
    dump(out / "chronological_recovery_onset.json", {"onsets":onsets,"no_human_outcomes_used":True,
        "timing":"unscaled canonical decision time plus fixed original age-parameter t0 draw (seed 20260530); no fitted .27 timing scale"})
    base = pd.concat(baselines).sort_values("diagnostic_order").reset_index(drop=True)
    base.to_csv(out / "chronological_baseline.csv", index=False)
    return subset, prepared, base


def run_mapping(prepared, q, amplitude):
    rows=[]
    for age, p in prepared.items():
        b = p["baseline"]
        target = b.target_label.to_numpy(int); flanker = b.flanker_label.to_numpy(int)
        effective = apply_competitive_recovery(p["item"]["input"], target, flanker,
            strength=amplitude, state=q[p["indexes"]], onset=p["onset"], ramp=5)
        f, states = simulate(p["item"], effective)
        assert np.array_equal(states[:,:p["onset"]+1], p["states"][:,:p["onset"]+1])
        f, _ = dynamics(f, states, p["onset"])
        f["fast_cutoff_s"] = b.fast_cutoff_s
        rows.append(f)
    return pd.concat(rows).sort_values("diagnostic_order").reset_index(drop=True)


def pathway_rows(f, baseline, condition, seed, rho):
    rows=[]
    for bin_id in range(1,6):
        mask = f.q_bin.eq(bin_id) & f.congruency.eq(1)
        cell, base = f[mask], baseline[mask]
        correct = cell.crossed & cell.model_correct
        error = cell.crossed & ~cell.model_correct
        both_c = correct & base.crossed & base.model_correct
        both_r = cell.recovery_before_commitment & base.recovery_before_commitment
        early = cell.early_flanker
        n=len(cell)
        rows.append(dict(condition=condition, seed=seed, rho=rho, q_bin=bin_id, n=n,
            q_mean=cell.q.mean(), error_probability=error.mean(),
            fast_error_probability=(error & (cell.pred_rt <= cell.fast_cutoff_s)).mean(),
            correct_rt_s=cell.loc[correct,"pred_rt"].mean(), recovery_time_s=cell.recovery_time_s.mean(),
            correction_probability=cell.loc[early,"model_correct"].mean(),
            baseline_error_probability=(base.crossed & ~base.model_correct).mean(),
            baseline_fast_error_probability=(base.crossed & ~base.model_correct & (base.pred_rt <= base.fast_cutoff_s)).mean(),
            baseline_correct_rt_s=base.loc[base.crossed & base.model_correct,"pred_rt"].mean(),
            paired_correct_rt_shift_s=(cell.loc[both_c,"pred_rt"]-base.loc[both_c,"pred_rt"]).mean(),
            paired_recovery_shift_s=(cell.loc[both_r,"recovery_time_s"]-base.loc[both_r,"recovery_time_s"]).mean(),
            recovery_before_commitment=cell.recovery_before_commitment.mean(),
            paired_correction_change=(cell.loc[early,"model_correct"].astype(float)-base.loc[early,"model_correct"].astype(float)).mean(),
            new_errors=int((error & base.model_correct).sum()), n_correct=int(correct.sum()),
            n_recovered=int(cell.recovery_before_commitment.sum()), n_early_flanker=int(early.sum()),
            n_paired_correct=int(both_c.sum()),n_paired_recovered=int(both_r.sum())))
    return rows


def mapping_gate(pathway):
    # Equal condition/seed weight; each bin uses an identical set of paired baseline rows.
    pooled = pathway[pathway.condition.eq("AR")].groupby("q_bin").mean(numeric_only=True)
    pooled["error_change"] = pooled.error_probability - pooled.baseline_error_probability
    pooled["fast_error_change"] = pooled.fast_error_probability - pooled.baseline_fast_error_probability
    checks=[]
    signs={"error_probability":1,"fast_error_probability":1,"correct_rt_s":1,"recovery_time_s":1,
           "correction_probability":-1,"error_change":1,"fast_error_change":1,
           "paired_correct_rt_shift_s":1,"paired_recovery_shift_s":1,"paired_correction_change":-1}
    for col, sign in signs.items():
        v=pooled[col].to_numpy()
        change=float(v[-1]-v[0])
        rank=float(spearmanr(np.arange(5),v).statistic) if np.isfinite(v).all() and np.ptp(v)>0 else 0.
        passed=bool(np.isfinite(change) and sign*change>1e-10 and sign*rank>0)
        checks.append(dict(metric=col,high_minus_low=change,rank_correlation=rank,expected_sign=sign,passed=passed))
    return pooled.reset_index(),pd.DataFrame(checks)


def serial_metric(f, reset, lag=1, transition=None, current_i=False):
    now, prior=lag_pairs(reset,lag)
    keep=f.crossed.to_numpy()[now] & f.crossed.to_numpy()[prior]
    con=f.congruency.to_numpy(int)
    if current_i: keep &= con[now]==1
    if transition is not None: keep &= (con[prior]==transition[0]) & (con[now]==transition[1])
    now,prior=now[keep],prior[keep]
    error=~f.model_correct.to_numpy(bool); prev=error[prior]; curr=error[now]
    ne,nc=int(prev.sum()),int((~prev).sum())
    # Sparse cells are explicitly non-estimable, never silently zero.
    estimable=ne>=5 and nc>=5
    delta=float(curr[prev].mean()-curr[~prev].mean()) if estimable else np.nan
    return dict(delta=delta,n_pairs=len(now),n_previous_errors=ne,n_previous_correct=nc,estimable=estimable)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--output-dir",type=Path,default=OUT); args=ap.parse_args()
    out=args.output_dir.resolve()
    stage1=json.loads((out/"static_vulnerability_classification.json").read_text())
    if stage1["classification"]!="SD1-S1E": raise RuntimeError("Stage 1 stop rule forbids persistence")
    if (out/"persistence_protocol.json").exists(): raise FileExistsError("Refusing to overwrite Stage 2")
    amplitude=float(stage1["representative_A"])
    dump(out/"persistence_protocol.json",dict(A=amplitude,rhos=RHOS,seeds=SEEDS,
        autonomous_state="z_current=rho*z_previous+sqrt(1-rho^2)*epsilon_current; reset z=N(0,1); q=Phi(z)",
        reset="participant/session change or missing consecutive trial index",
        onset_transfer="use frozen core onsets for 20-29/80-89; identical model-only onset algorithm for the five intermediate ages in frozen pilot; no response/RT-based selection",
        nondecision_time="original unscaled age-parameter t0; fixed independent seed 20260530 shared across every counterfactual",
        stage2A="For pooled AR conditions (equal seed/rho weights), require high-low and Spearman directions for all five absolute phenotypes plus five stimulus-paired changes; diagnostic conservative operationalization of broadly ordered; no retuning if sparse",
        latent_audit="actual pilot moments/ACF/KS reported, approximate tolerance |mean z|<.3, variance .6..1.4, |ACF-theory|<.2, two-sample q KS<.12; exact reset/future causality and shuffle multiset checks",
        serial_rule="both generic and current-I positive and greater than IID and matched shuffle in >=4/5 seeds separately; no fit to human magnitudes",
        sparse_rule="at least 5 previous errors and 5 previous correct for each reported contrast; otherwise not estimable",
        optional_execution_extension="not planned; optional per user protocol"))
    before=frozen_hashes()
    extra={str(p.relative_to(ROOT)):digest(p) for p in [PARAMS,TIMING]}
    torch.set_num_threads(1)
    subset,prepared,base=make_pilot(out)
    reset=boundaries(subset); dump(out/"chronological_scope.json",dict(n_trials=len(base),n_participants=base.user_id.nunique(),n_sessions=len(base.groupby(["user_id","nth_play"])),n_segments=int(reset.sum()),trials_per_age=base.age_group.value_counts().to_dict(),participants_per_age=base.groupby("age_group").user_id.nunique().to_dict(),no_random_core_rows_concatenated=True))
    states={}; audit=[]; pathway=[]; frames={}; stream_hashes=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        initial,eps=rng.standard_normal(len(base)),rng.standard_normal(len(base))
        rank=rng.random(len(base))
        for name,arr in [("initial",initial),("innovation",eps),("shuffle_rank",rank)]:
            import hashlib
            stream_hashes.append(dict(seed=seed,stream=name,sha256=hashlib.sha256(arr.tobytes()).hexdigest()))
        iid_q=ndtr(ar_state(reset,initial,eps,0))
        for rho in RHOS:
            z=ar_state(reset,initial,eps,rho); q=ndtr(z)
            assert np.array_equal(z[reset],initial[reset])
            altered=eps.copy(); split=len(base)//2; altered[split+1:]+=100
            assert np.array_equal(ar_state(reset,initial,altered,rho)[:split+1],z[:split+1])
            # Changing innovations in other segments cannot affect this segment.
            for seg in np.unique(np.cumsum(reset)):
                ix=np.flatnonzero(np.cumsum(reset)==seg)
                local=ar_state(np.arange(len(ix))==0,initial[ix],eps[ix],rho)
                assert np.array_equal(local,z[ix])
            for lag in range(1,6):
                now,prev=lag_pairs(reset,lag); acf=float(np.corrcoef(z[now],z[prev])[0,1])
                audit.append(dict(seed=seed,rho=rho,lag=lag,mean_z=z.mean(),variance_z=z.var(),mean_q=q.mean(),variance_q=q.var(),acf=acf,theory_acf=rho**lag,acf_abs_error=abs(acf-rho**lag),q_ks_vs_iid=float(ks_2samp(q,iid_q).statistic),reset_identity=True,future_causality=True,segment_independence=True,pre_recovery_states_identical=True))
            states[seed,rho]=(z,q,rank)
            f=run_mapping(prepared,q,amplitude)
            f["z"],f["q"]=z,q
            f["q_bin"]=np.minimum((q*5).astype(int)+1,5)
            condition="IID" if rho==0 else "AR"
            f["condition"],f["rho"],f["seed"]=condition,rho,seed
            frames[seed,rho,condition]=f
            pathway+=pathway_rows(f,base,condition,seed,rho)
        print(f"mapped seed {seed}",flush=True)
    latent=pd.DataFrame(audit); latent.to_csv(out/"latent_state_audit.csv",index=False)
    dump(out/"latent_stream_manifest.json",dict(streams=stream_hashes,behavior_inputs=[],seeds=SEEDS))
    latent_pass=bool((abs(latent.mean_z)<.3).all() and latent.variance_z.between(.6,1.4).all() and (latent.acf_abs_error<.2).all() and (latent.q_ks_vs_iid<.12).all())
    path=pd.DataFrame(pathway); path.to_csv(out/"mechanistic_pathway.csv",index=False)
    pooled,checks=mapping_gate(path)
    pooled.to_csv(out/"mechanistic_pathway_pooled.csv",index=False); checks.to_csv(out/"persistent_mapping_checks.csv",index=False)
    with gzip.open(out/"persistent_trial_level.csv.gz","wt") as stream:
        for i,f in enumerate(frames.values()): f.to_csv(stream,index=False,header=i==0)
    s2a=bool(checks.passed.all() and latent_pass)
    status=dict(latent_audit_pass=latent_pass,mapping_pass=s2a,classification="SD1-S2A" if not s2a else "MAPPING_PASS",serial_reached=False)
    if s2a:
        # Only now test serial behavior and generate matched within-segment shuffles.
        serial=[];transitions=[];lags=[]
        for seed in SEEDS:
            for rho in RHOS:
                if rho==0: continue
                z,q,rank=states[seed,rho]; shuffled=q.copy()
                for seg in np.unique(np.cumsum(reset)):
                    ix=np.flatnonzero(np.cumsum(reset)==seg)
                    shuffled[ix]=q[ix[np.argsort(rank[ix])]]
                    assert np.array_equal(np.sort(shuffled[ix]),np.sort(q[ix]))
                f=run_mapping(prepared,shuffled,amplitude)
                f["q"],f["condition"],f["rho"],f["seed"]=shuffled,"SHUFFLE",rho,seed
                frames[seed,rho,"SHUFFLE"]=f
        for seed in SEEDS:
            evaluations=[(0.,"CANONICAL",base)]+[(r,c,f) for (s,r,c),f in frames.items() if s==seed]
            for rho,condition,f in evaluations:
                label=dict(seed=seed,rho=rho,condition=condition)
                for scope,current_i in [("generic",False),("I",True)]:
                    serial.append({**label,"scope":scope,**serial_metric(f,reset,current_i=current_i)})
                for prev in [0,1]:
                    for curr in [0,1]:
                        transitions.append({**label,"previous_congruency":prev,"current_congruency":curr,**serial_metric(f,reset,transition=(prev,curr))})
                for lag in range(1,6): lags.append({**label,"lag":lag,**serial_metric(f,reset,lag=lag)})
        serial=pd.DataFrame(serial); serial.to_csv(out/"serial_results_by_seed.csv",index=False)
        pd.DataFrame(transitions).to_csv(out/"transition_results.csv",index=False)
        pd.DataFrame(lags).to_csv(out/"lag_results.csv",index=False)
        passes=[]
        for rho in RHOS[1:]:
            for scope in ["generic","I"]:
                cell=serial[serial.scope.eq(scope)]
                ar=cell[(cell.condition=="AR") & (cell.rho==rho)].set_index("seed").delta
                iid=cell[cell.condition=="IID"].set_index("seed").delta
                sh=cell[(cell.condition=="SHUFFLE") & (cell.rho==rho)].set_index("seed").delta
                passes.append(dict(rho=rho,scope=scope,positive_seeds=int((ar>0).sum()),above_iid_seeds=int((ar>iid).sum()),above_shuffle_seeds=int((ar>sh).sum()),passed=bool((ar>0).sum()>=4 and (ar>iid).sum()>=4 and (ar>sh).sum()>=4)))
        pd.DataFrame(passes).to_csv(out/"serial_pass_checks.csv",index=False)
        status.update(serial_reached=True,serial_pass_checks=passes)
    dump(out/"persistence_classification.json",status)
    after=frozen_hashes(); assert before==after
    assert extra=={str(p.relative_to(ROOT)):digest(p) for p in [PARAMS,TIMING]}
    dump(out/"persistence_integrity_manifest.json",dict(before=before,after=after,unchanged=True,additional_inputs=extra,script_sha256=digest(Path(__file__)),protocol_sha256=digest(out/"persistence_protocol.json")))
    print(json.dumps(status),flush=True)


if __name__=="__main__": main()
