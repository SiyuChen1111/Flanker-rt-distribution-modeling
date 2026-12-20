#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import sys
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from project_paths import PROJECT_ROOT


BASE_DIR = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
NOISE_SCRIPT = PROJECT_ROOT / "code/scripts/run_wr2_age_specific_ww_noise.py"
OUT_DIR = BASE_DIR / "wr2_evidence_gate_and_execution_validation"
GROUPS = ["young_20_29", "older_80_89"]
GROUP_LABEL = {"young_20_29": "Young", "older_80_89": "Older"}
DT = 0.01
BASE_SEED = 20260711


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WR2 evidence-gate and execution-time validation.")
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--seeds", type=int, default=None)
    return p.parse_args()


def ensure_dirs() -> None:
    for sub in ["metrics", "figures_publication", "summaries", "logs", "scripts"]:
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)


def load_noise_module():
    spec = importlib.util.spec_from_file_location("wr2_gate_noise_base", NOISE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {NOISE_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wr2_gate_noise_base"] = mod
    spec.loader.exec_module(mod)
    mod.OUT_DIR = OUT_DIR
    return mod


def safe_mean(x: Any) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else math.nan


def safe_q(x: Any, q: float) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.quantile(a, q)) if a.size else math.nan


def rmse(a: Any, b: Any) -> float:
    aa, bb = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(aa) & np.isfinite(bb)
    return float(np.sqrt(np.mean((aa[ok] - bb[ok]) ** 2))) if ok.any() else math.nan


def base_spec(noise_mod, seed_index: int) -> dict[str, Any]:
    spec = noise_mod.make_spec("N2_WW_noise_plus_WR2_readout", 0.003, 0.006, seed_index)
    spec["model_config_id"] = f"G0_WR2_y0.003_o0.006_s{seed_index:02d}"
    spec["candidate_base_id"] = "G0_WR2_baseline"
    spec["model_family"] = "G0_WR2_baseline"
    spec["ww_seed"] = BASE_SEED + 1009 * seed_index
    return spec


def gate_grid(mode: str) -> list[dict[str, Any]]:
    base = [{"family": "G0", "conflict_delay": 0.0, "gap_threshold": 0.0, "max_wait": 0.0}]
    if mode == "smoke":
        return base + [
            {"family": "G1", "conflict_delay": 0.06, "gap_threshold": 0.0, "max_wait": 0.12},
            {"family": "G2", "conflict_delay": 0.0, "gap_threshold": 0.020, "max_wait": 0.12},
            {"family": "G3", "conflict_delay": 0.05, "gap_threshold": 0.015, "max_wait": 0.14},
            {"family": "G3", "conflict_delay": 0.08, "gap_threshold": 0.025, "max_wait": 0.18},
        ]
    rows = base
    rows += [{"family": "G1", "conflict_delay": d, "gap_threshold": 0.0, "max_wait": w} for d, w in product([0.03, 0.05, 0.07, 0.09], [0.10, 0.16])]
    rows += [{"family": "G2", "conflict_delay": 0.0, "gap_threshold": g, "max_wait": w} for g, w in product([0.010, 0.020, 0.030, 0.040], [0.10, 0.16])]
    rows += [{"family": "G3", "conflict_delay": d, "gap_threshold": g, "max_wait": w} for d, g, w in product([0.03, 0.05, 0.07], [0.010, 0.020, 0.030], [0.12, 0.18])]
    return rows


def gate_id(cfg: dict[str, Any]) -> str:
    return f"{cfg['family']}_d{int(cfg['conflict_delay']*1000):03d}_g{cfg['gap_threshold']:.3f}_w{int(cfg['max_wait']*1000):03d}"


def capture_baseline(noise_mod, base_mod, state, data, selected_noise, seed_index: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    spec = base_spec(noise_mod, seed_index)
    state["captured"] = []
    state["capture"] = True
    trial, _summary, _traj, _adaptive, _lapse = base_mod.run_candidate(data, spec, selected_noise)
    state["capture"] = False
    trajectories = {x["analysis_group"]: x["trajectory"] for x in state["captured"]}
    if set(trajectories) != set(GROUPS):
        raise RuntimeError("Failed to capture both age-group WW trajectories.")
    return trial.reset_index(drop=True), trajectories


def evidence_gap_time_rows(base: pd.DataFrame, trajectories: dict[str, np.ndarray], seed_index: int) -> pd.DataFrame:
    rows = []
    for group in GROUPS:
        part = base[base["analysis_group"].eq(group)].reset_index(drop=True)
        traj = trajectories[group]
        sorted_states = np.sort(traj, axis=2)
        winner_gap = sorted_states[:, :, -1] - sorted_states[:, :, -2]
        target = part["target_label"].to_numpy(int)
        flanker = part["flanker_label"].to_numpy(int)
        rr = np.arange(len(part))[:, None]
        tt = np.arange(traj.shape[1])[None, :]
        target_flanker = traj[rr, tt, target[:, None]] - traj[rr, tt, flanker[:, None]]
        for cong in ["congruent", "incongruent"]:
            mask = part["congruency"].eq(cong).to_numpy(bool)
            for t in range(traj.shape[1]):
                rows.append({
                    "seed_index": seed_index,
                    "analysis_group": group,
                    "congruency": cong,
                    "time": t * DT,
                    "winner_runnerup_gap_mean": safe_mean(winner_gap[mask, t]),
                    "winner_runnerup_gap_q25": safe_q(winner_gap[mask, t], .25),
                    "winner_runnerup_gap_q75": safe_q(winner_gap[mask, t], .75),
                    "target_minus_flanker_mean": safe_mean(target_flanker[mask, t]),
                    "target_minus_flanker_q25": safe_q(target_flanker[mask, t], .25),
                    "target_minus_flanker_q75": safe_q(target_flanker[mask, t], .75),
                })
    return pd.DataFrame(rows)


def apply_gate(base_mod, base: pd.DataFrame, trajectories: dict[str, np.ndarray], cfg: dict[str, Any], seed_index: int, selected_noise: dict[str, dict[str, float]]) -> pd.DataFrame:
    frames = []
    cid = gate_id(cfg)
    for group in GROUPS:
        part = base[base["analysis_group"].eq(group)].copy().reset_index(drop=True)
        traj = trajectories[group]
        if len(part) != len(traj):
            raise RuntimeError(f"Trajectory/trial mismatch for {group}")
        start = np.clip(np.rint(part["readout_time"].to_numpy(float) / DT).astype(int), 0, traj.shape[1] - 1)
        end = np.minimum(start + int(round(float(cfg["max_wait"]) / DT)), traj.shape[1] - 1)
        conflict = part["conflict_score"].to_numpy(float)
        conflict_z = (conflict - np.nanmedian(conflict)) / max(np.nanstd(conflict), 1e-6)
        delay = np.clip(np.rint(float(cfg["conflict_delay"]) * np.maximum(conflict_z, 0.0) / DT), 0, None).astype(int)
        required = np.minimum(start + delay, end)
        chosen = required.copy()
        if cfg["family"] in {"G2", "G3"}:
            for i in range(len(part)):
                for t in range(int(required[i]), int(end[i]) + 1):
                    vals = np.sort(traj[i, t])
                    if vals[-1] - vals[-2] >= float(cfg["gap_threshold"]):
                        chosen[i] = t
                        break
                else:
                    chosen[i] = end[i]
        states = traj[np.arange(len(part)), chosen]
        met = base_mod.state_metrics(states, part["target_label"].to_numpy(int), part["flanker_label"].to_numpy(int))
        deterministic = states.argmax(axis=1)
        noise_params = selected_noise[group]
        readout_time = chosen * DT
        max_time = max(float(readout_time.max()), 1e-9)
        earlyness = 1.0 - readout_time / max_time
        sigma = (
            noise_params["sigma_base"]
            + noise_params["sigma_time"] * earlyness
            + noise_params["sigma_gap"] * np.exp(-np.clip(met["gap"], 0, None) / max(noise_params["gap_scale"], 1e-9))
        )
        # Common random numbers keep candidate comparisons paired within each WW seed.
        rng = np.random.default_rng(BASE_SEED + 30011 * seed_index + (0 if group == GROUPS[0] else 1))
        final_choice = (states + rng.normal(0.0, 1.0, size=states.shape) * sigma[:, None]).argmax(axis=1).astype(int)
        t0_draw = part["model_rt"].to_numpy(float) - part["readout_time"].to_numpy(float)
        part["model_config_id"] = f"{cid}_s{seed_index:02d}"
        part["candidate_base_id"] = cid
        part["model_family"] = cfg["family"]
        part["gate_params"] = json.dumps(cfg, sort_keys=True)
        part["baseline_readout_time"] = part["readout_time"]
        part["readout_time"] = chosen * DT
        part["gate_wait_time"] = (chosen - start) * DT
        part["model_rt"] = np.clip(chosen * DT + t0_draw, 0.15, 2.5)
        part["deterministic_choice"] = deterministic
        part["final_choice"] = final_choice
        part["model_correct"] = final_choice == part["target_label"].to_numpy(int)
        part["choice_type"] = base_mod.choice_type(final_choice, part["target_label"].to_numpy(int), part["flanker_label"].to_numpy(int))
        part["gap_at_readout"] = met["gap"]
        part["target_rank_at_readout"] = met["target_rank"]
        part["signed_target_margin_at_readout"] = met["signed_target_margin"]
        part["choice_sigma"] = sigma
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def caf_rows(df: pd.DataFrame, source: str) -> pd.DataFrame:
    rows = []
    rt_col, ok_col = ("true_rt", "human_correct") if source == "human" else ("model_rt", "model_correct")
    for (mid, group, cong), p in df.groupby(["model_config_id", "analysis_group", "congruency"], sort=False):
        p = p.copy()
        p["rt_bin"] = pd.qcut(p[rt_col], 5, labels=False, duplicates="drop")
        for b, q in p.groupby("rt_bin"):
            rows.append({"model_config_id": mid, "source": source, "analysis_group": group, "congruency": cong, "rt_bin": int(b), "mean_rt": safe_mean(q[rt_col]), "accuracy": safe_mean(q[ok_col].astype(float)), "n": len(q)})
    return pd.DataFrame(rows)


def condition_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mid, base_id, family, seed, group, cong), p in df.groupby(["model_config_id", "candidate_base_id", "model_family", "seed_index", "analysis_group", "congruency"], sort=False):
        m_rt, h_rt = p["model_rt"].to_numpy(float), p["true_rt"].to_numpy(float)
        m_ok, h_ok = p["model_correct"].to_numpy(bool), p["human_correct"].to_numpy(bool)
        rows.append({
            "model_config_id": mid, "candidate_base_id": base_id, "model_family": family, "seed_index": seed,
            "analysis_group": group, "congruency": cong, "n": len(p),
            "model_error_rate": safe_mean(~m_ok), "human_error_rate": safe_mean(~h_ok),
            "model_rt_q50": safe_q(m_rt, .5), "human_rt_q50": safe_q(h_rt, .5),
            "model_rt_q90": safe_q(m_rt, .9), "human_rt_q90": safe_q(h_rt, .9),
            "model_rt_q95": safe_q(m_rt, .95), "human_rt_q95": safe_q(h_rt, .95),
            "model_q95_q50": safe_q(m_rt, .95)-safe_q(m_rt, .5), "human_q95_q50": safe_q(h_rt, .95)-safe_q(h_rt, .5),
            "error_rt_minus_correct_rt": safe_mean(m_rt[~m_ok])-safe_mean(m_rt[m_ok]),
            "fast_error_rate": safe_mean(~m_ok[m_rt <= np.nanmedian(m_rt)]),
            "mean_gate_wait": safe_mean(p["gate_wait_time"]),
            "mean_gap_at_readout": safe_mean(p["gap_at_readout"]),
        })
    return pd.DataFrame(rows)


def seed_metrics(trials: pd.DataFrame, cond: pd.DataFrame, caf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    baseline_caf = {}
    for seed in sorted(cond.seed_index.unique()):
        bmid = cond[(cond.seed_index.eq(seed)) & (cond.model_family.eq("G0"))]["model_config_id"].iloc[0]
        baseline_caf[seed] = caf[(caf.model_config_id.eq(bmid)) & (caf.source.eq("model"))].sort_values(["analysis_group", "congruency", "rt_bin"])["accuracy"].to_numpy(float)
    for (mid, base_id, family, seed), p in cond.groupby(["model_config_id", "candidate_base_id", "model_family", "seed_index"], sort=False):
        def row(g, c): return p[(p.analysis_group.eq(g)) & (p.congruency.eq(c))].iloc[0]
        yg, yi, og, oi = row(GROUPS[0], "congruent"), row(GROUPS[0], "incongruent"), row(GROUPS[1], "congruent"), row(GROUPS[1], "incongruent")
        cp = caf[(caf.model_config_id.eq(mid)) & (caf.source.eq("model"))].sort_values(["analysis_group", "congruency", "rt_bin"])
        hp = caf[(caf.model_config_id.eq(mid)) & (caf.source.eq("human"))].sort_values(["analysis_group", "congruency", "rt_bin"])
        slopes_ok = []
        for g, c in product(GROUPS, ["congruent", "incongruent"]):
            cm = cp[(cp.analysis_group.eq(g)) & (cp.congruency.eq(c))].accuracy.to_numpy(float)
            hm = hp[(hp.analysis_group.eq(g)) & (hp.congruency.eq(c))].accuracy.to_numpy(float)
            slopes_ok.append(len(cm)>1 and len(hm)>1 and np.sign(cm[-1]-cm[0]) == np.sign(hm[-1]-hm[0]))
        caf_rmse = rmse(cp.accuracy, hp.accuracy)
        base_caf_rmse = rmse(baseline_caf[int(seed)], hp.accuracy.to_numpy(float))
        median_bad = max(abs(x.model_rt_q50-x.human_rt_q50) for x in [yg,yi,og,oi])
        baseline_cond = cond[(cond.seed_index.eq(seed)) & (cond.model_family.eq("G0"))].sort_values(["analysis_group", "congruency"])
        current_cond = p.sort_values(["analysis_group", "congruency"])
        median_worsening_vs_wr2 = max(
            np.maximum(
                np.abs(current_cond.model_rt_q50.to_numpy(float) - current_cond.human_rt_q50.to_numpy(float))
                - np.abs(baseline_cond.model_rt_q50.to_numpy(float) - baseline_cond.human_rt_q50.to_numpy(float)),
                0.0,
            )
        )
        older_tail = np.mean([abs(og.model_q95_q50-og.human_q95_q50), abs(oi.model_q95_q50-oi.human_q95_q50)])
        cons = {
            "young_incongruent_le_0.11": yi.model_error_rate <= .11,
            "older_incongruent_le_0.06": oi.model_error_rate <= .06,
            "young_congruent_human_pm_0.01": abs(yg.model_error_rate-yg.human_error_rate) <= .01,
            "older_congruent_human_pm_0.01": abs(og.model_error_rate-og.human_error_rate) <= .01,
            "caf_all_directions": all(slopes_ok),
            "caf_rmse_not_worse_10pct": caf_rmse <= base_caf_rmse*1.10 + 1e-9,
            "rt_median_not_worse_than_wr2_20ms": median_worsening_vs_wr2 <= .020,
        }
        failed = [k for k,v in cons.items() if not v]
        score = (abs(yi.model_error_rate-yi.human_error_rate)*4 + abs(oi.model_error_rate-oi.human_error_rate)*2 + abs(yg.model_error_rate-yg.human_error_rate) + abs(og.model_error_rate-og.human_error_rate) + caf_rmse + median_bad + older_tail)
        rows.append({"model_config_id":mid,"candidate_base_id":base_id,"model_family":family,"seed_index":seed,"score_total":score,
                     "young_congruent_error":yg.model_error_rate,"young_incongruent_error":yi.model_error_rate,"older_congruent_error":og.model_error_rate,"older_incongruent_error":oi.model_error_rate,
                     "caf_rmse":caf_rmse,"caf_direction_match_rate":safe_mean(slopes_ok),"max_median_abs_error":median_bad,"median_worsening_vs_wr2":median_worsening_vs_wr2,"older_tail_abs_error":older_tail,
                     **cons,"pass_choice_constraints":len(failed)==0,"failed_constraints":";".join(failed),"failure_reason":failed[0] if failed else "passed"})
    return pd.DataFrame(rows)


def aggregate(seed: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for (bid,fam),p in seed.groupby(["candidate_base_id","model_family"],sort=False):
        natural_error_rate = safe_mean(p["young_congruent_human_pm_0.01"] & p["older_congruent_human_pm_0.01"])
        median_preservation_rate = safe_mean(p["rt_median_not_worse_than_wr2_20ms"])
        rows.append({"candidate_base_id":bid,"model_family":fam,"n_seeds":len(p),"pass_rate":safe_mean(p.pass_choice_constraints),"natural_error_preservation_rate":natural_error_rate,"median_preservation_rate":median_preservation_rate,"score_total_mean":safe_mean(p.score_total),"score_total_sd":np.nanstd(p.score_total),
                     "young_congruent_error_mean":safe_mean(p.young_congruent_error),"young_incongruent_error_mean":safe_mean(p.young_incongruent_error),"older_congruent_error_mean":safe_mean(p.older_congruent_error),"older_incongruent_error_mean":safe_mean(p.older_incongruent_error),
                     "caf_direction_match_rate_mean":safe_mean(p.caf_direction_match_rate),"caf_rmse_mean":safe_mean(p.caf_rmse),"older_tail_abs_error_mean":safe_mean(p.older_tail_abs_error),
                     "failure_reason":p.failure_reason.mode().iloc[0]})
    return pd.DataFrame(rows).sort_values(["pass_rate","natural_error_preservation_rate","median_preservation_rate","caf_direction_match_rate_mean","score_total_mean"],ascending=[False,False,False,False,True]).reset_index(drop=True)


def execution_grid(mode: str) -> list[dict[str, Any]]:
    if mode == "smoke":
        return [{"family":"X0_fixed"},{"family":"X1_lognormal","young_sd":.025,"older_sd":.080},{"family":"X2_gamma","young_sd":.025,"older_sd":.080}]
    return [{"family":"X0_fixed"}] + [
        {"family":fam,"young_sd":ys,"older_sd":os}
        for fam,ys,os in product(["X1_lognormal","X2_gamma"],[.015,.030,.045],[.060,.090,.120,.150])
    ]


def add_execution_time(choice_trials: pd.DataFrame, cfg: dict[str, Any], seed_index: int) -> pd.DataFrame:
    out=choice_trials.copy()
    cfg_seed = int(hashlib.sha1(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:8], 16) % 10000
    rng=np.random.default_rng(BASE_SEED+70001+seed_index*997+cfg_seed)
    extra=np.zeros(len(out))
    if cfg["family"] != "X0_fixed":
        for g,key in [(GROUPS[0],"young_sd"),(GROUPS[1],"older_sd")]:
            idx=out.analysis_group.eq(g).to_numpy(); sd=float(cfg[key])
            if cfg["family"]=="X1_lognormal":
                sigma=.55; raw=rng.lognormal(mean=-.5*sigma*sigma,sigma=sigma,size=idx.sum()); z=(raw-raw.mean())/max(raw.std(),1e-9)
            else:
                raw=rng.gamma(shape=2.5,scale=1/2.5,size=idx.sum()); z=(raw-raw.mean())/max(raw.std(),1e-9)
            extra[idx]=z*sd
    exec_id = cfg["family"] if cfg["family"] == "X0_fixed" else f"{cfg['family']}_y{cfg['young_sd']:.3f}_o{cfg['older_sd']:.3f}"
    out["execution_family"]=cfg["family"]; out["execution_config_id"]=exec_id; out["execution_params"]=json.dumps(cfg,sort_keys=True)
    out["model_rt"]=np.clip(out.model_rt.to_numpy(float)+extra,.15,2.5)
    out["model_config_id"]=out.model_config_id.astype(str)+"__"+exec_id
    out["candidate_base_id"]=out.candidate_base_id.astype(str)+"__"+exec_id
    return out


def execution_metrics(df: pd.DataFrame, baseline_choice: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    base_cond=condition_metrics(baseline_choice)
    for (bid,fam,eid),allp in df.groupby(["candidate_base_id","execution_family","execution_config_id"],sort=False):
        improvements=[]; med_deltas=[]
        for seed,p in allp.groupby("seed_index"):
            c=condition_metrics(p); b=base_cond[base_cond.seed_index.eq(seed)]
            old_c=c[c.analysis_group.eq(GROUPS[1])]; old_b=b[b.analysis_group.eq(GROUPS[1])]
            cerr=safe_mean(abs(old_c.model_q95_q50-old_c.human_q95_q50)); berr=safe_mean(abs(old_b.model_q95_q50-old_b.human_q95_q50))
            improvements.append((berr-cerr)/max(berr,1e-9))
            merged=c.merge(b,on=["analysis_group","congruency"],suffixes=("","_base")); med_deltas.append(max(abs(merged.model_rt_q50-merged.model_rt_q50_base)))
        imp=safe_mean(improvements); md=safe_mean(med_deltas); passed=imp>=.20 and md<=.020
        rows.append({"candidate_base_id":bid,"execution_family":fam,"execution_config_id":eid,"n_seeds":len(improvements),"older_tail_relative_improvement":imp,"max_median_change_mean":md,"choices_frozen":True,"pass_execution_constraints":passed,"failure_reason":"passed" if passed else ("tail_improvement_below_20pct" if imp<.20 else "median_changed_over_20ms")})
    return pd.DataFrame(rows).sort_values(["pass_execution_constraints","older_tail_relative_improvement"],ascending=[False,False])


def kde(ax, values: Any, color: str, ls: str, label: str) -> None:
    x=np.asarray(values,float); x=x[np.isfinite(x)]
    if len(x)<8:return
    lo,hi=np.quantile(x,[.005,.995]); grid=np.linspace(max(.1,lo-.12),hi+.18,320); bw=max(1.06*np.std(x)*len(x)**(-.2),.025)
    den=np.exp(-.5*((grid[:,None]-x[None,:])/bw)**2).mean(axis=1)/(bw*np.sqrt(2*np.pi))
    ax.plot(grid,den,color=color,ls=ls,lw=1.8,label=label)


def make_figures(final_trials: pd.DataFrame, ranking: pd.DataFrame, caf: pd.DataFrame, cond: pd.DataFrame) -> None:
    best=ranking.iloc[0].candidate_base_id
    seed0=final_trials[(final_trials.candidate_base_id.eq(best)) & (final_trials.seed_index.eq(0))]
    for group in GROUPS:
        fig,axes=plt.subplots(1,2,figsize=(8,3.6),sharey=False)
        for ax,source in zip(axes,["Human","Model"]):
            for cong,ls in [("congruent","-"),("incongruent","--")]:
                p=seed0[(seed0.analysis_group.eq(group)) & (seed0.congruency.eq(cong))]
                kde(ax,p.true_rt if source=="Human" else p.model_rt,"#2166ac",ls,cong)
            ax.set_title(source); ax.set_xlabel("RT (s)"); ax.spines[["top","right"]].set_visible(False)
        axes[0].set_ylabel("Density"); axes[1].legend(frameon=False,fontsize=8); fig.suptitle(f"{GROUP_LABEL[group]} RT distributions")
        fig.tight_layout(); fig.savefig(OUT_DIR/f"figures_publication/rt_density_{group}.png",dpi=300,bbox_inches="tight"); fig.savefig(OUT_DIR/f"figures_publication/rt_density_{group}.pdf",bbox_inches="tight"); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4)); top=ranking.head(15).iloc[::-1]; ax.barh(top.candidate_base_id,top.score_total_mean,color=np.where(top.pass_rate>=.8,"#2a9d8f","#7a869a")); ax.set_xlabel("Score (lower is better)"); ax.spines[["top","right"]].set_visible(False); fig.tight_layout(); fig.savefig(OUT_DIR/"figures_publication/gate_candidate_ranking.png",dpi=300); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(9,7));
    for ax,(g,c) in zip(axes.ravel(),product(GROUPS,["congruent","incongruent"])):
        p=caf[(caf.model_config_id.eq(seed0.model_config_id.iloc[0]))&(caf.analysis_group.eq(g))&(caf.congruency.eq(c))]
        for src,col in [("human","black"),("model","#2166ac")]:
            q=p[p.source.eq(src)]; ax.plot(q.mean_rt,q.accuracy,"o-",color=col,label=src)
        ax.set_title(f"{GROUP_LABEL[g]} {c}"); ax.set_xlabel("RT bin mean (s)"); ax.set_ylabel("Accuracy"); ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(frameon=False); fig.tight_layout(); fig.savefig(OUT_DIR/"figures_publication/caf_best_human_vs_model.png",dpi=300); fig.savefig(OUT_DIR/"figures_publication/caf_best_human_vs_model.pdf"); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); q=cond[cond.candidate_base_id.eq(best)].groupby(["analysis_group","congruency"])[["model_rt_q50","model_rt_q90","model_rt_q95","human_rt_q50","human_rt_q90","human_rt_q95"]].mean().reset_index(); x=np.arange(len(q)); ax.plot(x,q.human_rt_q50,"ko-",label="Human Q50"); ax.plot(x,q.model_rt_q50,"o-",color="#2166ac",label="Model Q50"); ax.plot(x,q.human_rt_q95,"ks--",label="Human Q95"); ax.plot(x,q.model_rt_q95,"s--",color="#d95f02",label="Model Q95"); ax.set_xticks(x,q.analysis_group.str.replace("_20_29","").str.replace("_80_89","")+"\n"+q.congruency); ax.set_ylabel("RT (s)"); ax.legend(frameon=False,ncol=2); ax.spines[["top","right"]].set_visible(False); fig.tight_layout(); fig.savefig(OUT_DIR/"figures_publication/rt_quantile_profile_best.png",dpi=300); plt.close(fig)


def make_gap_figure(gap: pd.DataFrame) -> None:
    avg = gap.groupby(["analysis_group", "congruency", "time"], as_index=False).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, group in zip(axes, GROUPS):
        for cong, ls in [("congruent", "-"), ("incongruent", "--")]:
            p = avg[(avg.analysis_group.eq(group)) & (avg.congruency.eq(cong))]
            ax.plot(p.time, p.winner_runnerup_gap_mean, color="#2166ac", ls=ls, label=f"winner gap {cong}")
            ax.plot(p.time, p.target_minus_flanker_mean, color="#d95f02", ls=ls, label=f"target-flanker {cong}")
        ax.axhline(0, color="#888888", lw=.7)
        ax.set_title(GROUP_LABEL[group]); ax.set_xlabel("Time (s)"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("WW evidence difference"); axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT_DIR/"figures_publication/evidence_gap_over_time.png", dpi=300); fig.savefig(OUT_DIR/"figures_publication/evidence_gap_over_time.pdf"); plt.close(fig)


def make_execution_density_figure(execution_trials: pd.DataFrame, best_execution_id: str) -> None:
    plot = execution_trials[(execution_trials.candidate_base_id.eq(best_execution_id)) & (execution_trials.seed_index.eq(0))]
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.8), sharey=False)
    for row, group in enumerate(GROUPS):
        for ax, source in zip(axes[row], ["Human", "Model + execution variability"]):
            for cong, ls in [("congruent", "-"), ("incongruent", "--")]:
                p = plot[(plot.analysis_group.eq(group)) & (plot.congruency.eq(cong))]
                kde(ax, p.true_rt if source == "Human" else p.model_rt, "#2166ac", ls, cong)
            ax.set_title(f"{GROUP_LABEL[group]}: {source}"); ax.set_xlabel("RT (s)"); ax.spines[["top", "right"]].set_visible(False)
        axes[row, 0].set_ylabel("Density")
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT_DIR/"figures_publication/rt_density_best_execution_extension.png", dpi=300, bbox_inches="tight"); fig.savefig(OUT_DIR/"figures_publication/rt_density_best_execution_extension.pdf", bbox_inches="tight"); plt.close(fig)


def write_summary(ranking: pd.DataFrame, execution: pd.DataFrame, seed: pd.DataFrame, mode: str) -> None:
    best=ranking.iloc[0]; xb=execution.iloc[0]; strict=ranking[ranking.pass_rate>=.8]
    lines=["# WR2 证据门控与执行时间验证", "", f"- 运行模式：{mode}。", f"- 随机重复：{int(best.n_seeds)}次。", f"- 最佳门控候选：`{best.candidate_base_id}`。", f"- 重复通过率：{best.pass_rate:.2f}。", f"- 年轻组冲突错误率：{best.young_incongruent_error_mean:.4f}。", f"- 老年组冲突错误率：{best.older_incongruent_error_mean:.4f}。", f"- CAF方向匹配率：{best.caf_direction_match_rate_mean:.2f}。", "", "## 执行时间验证", "", f"- 最佳执行时间候选：`{xb.candidate_base_id}`。", f"- 老年尾部相对改善：{xb.older_tail_relative_improvement:.1%}。", f"- 是否通过执行时间约束：{bool(xb.pass_execution_constraints)}。", "", "## 结论", ""]
    if not strict.empty:
        lines.append("- 找到在至少80%随机重复中通过核心约束的候选，可作为下一轮主模型候选；仍需在完整样本上复核。")
    else:
        lines.append("- 没有候选达到升级主模型所需的稳定标准，因此当前 Word 版 HVENet/WR2 仍是阶段性主模型。")
    if not execution.pass_execution_constraints.any(): lines.append("- 年龄相关执行时间分布未能同时满足尾部改善和中位数稳定要求，不继续增加其自由度。")
    lines += ["- 年龄特异 WW noise 保留为理论上合理的补充设置，不再扩大参数搜索。", "- 本实验的正式门控不使用正确目标身份，只依据早期冲突和当前领先证据差距。", ""]
    (OUT_DIR/"summaries/wr2_evidence_gate_and_execution_summary.md").write_text("\n".join(lines),encoding="utf-8")


def validate() -> None:
    req=["metrics/gate_all_candidates.csv","metrics/gate_seed_level.csv","metrics/gate_trial_level_best.csv","metrics/execution_time_results.csv","metrics/condition_quantile_error_metrics.csv","metrics/caf_source_data.csv","metrics/evidence_gap_over_time.csv","summaries/wr2_evidence_gate_and_execution_summary.md","logs/run_log.txt","figures_publication/rt_density_young_20_29.png","figures_publication/rt_density_older_80_89.png","figures_publication/evidence_gap_over_time.png","figures_publication/rt_density_best_execution_extension.png"]
    missing=[x for x in req if not (OUT_DIR/x).exists() or (OUT_DIR/x).stat().st_size==0]
    if missing: raise AssertionError("Missing outputs: "+", ".join(missing))
    rank=pd.read_csv(OUT_DIR/"metrics/gate_all_candidates.csv"); seed=pd.read_csv(OUT_DIR/"metrics/gate_seed_level.csv")
    if rank.empty or seed.empty or seed.failure_reason.isna().any(): raise AssertionError("Invalid candidate outputs")
    if not np.isfinite(rank.select_dtypes(include=[np.number]).to_numpy()).all(): raise AssertionError("Non-finite ranking metrics")


def main() -> None:
    args=parse_args(); ensure_dirs(); shutil.copy2(Path(__file__),OUT_DIR/"scripts"/Path(__file__).name)
    noise_mod=load_noise_module(); base_mod=noise_mod.load_base_module(); noise_mod.install_wr2_override(base_mod); state=noise_mod.install_age_noise_run_ww_override(base_mod)
    base_mod.check_inputs(); data=base_mod.load_inputs(); selected_noise=base_mod.selected_time_gap_params(data["readout_rank"])
    nseeds=args.seeds if args.seeds is not None else (2 if args.mode=="smoke" else 10)
    trials=[]; gap_frames=[]; logs=[f"mode={args.mode}",f"n_seeds={nseeds}",f"gate_candidates={len(gate_grid(args.mode))}"]
    for s in range(nseeds):
        base,traj=capture_baseline(noise_mod,base_mod,state,data,selected_noise,s)
        gap_frames.append(evidence_gap_time_rows(base, traj, s))
        for cfg in gate_grid(args.mode):
            x=apply_gate(base_mod,base,traj,cfg,s,selected_noise); x["seed_index"]=s; trials.append(x)
        logs.append(f"seed {s+1}/{nseeds} complete")
    all_trials=pd.concat(trials,ignore_index=True); gap=pd.concat(gap_frames,ignore_index=True); caf=pd.concat([caf_rows(all_trials,"human"),caf_rows(all_trials,"model")],ignore_index=True); cond=condition_metrics(all_trials); seed=seed_metrics(all_trials,cond,caf); ranking=aggregate(seed)
    best_id=ranking.iloc[0].candidate_base_id; best_trials=all_trials[all_trials.candidate_base_id.eq(best_id)].copy()
    exec_frames=[]
    for cfg in execution_grid(args.mode):
        for s,p in best_trials.groupby("seed_index"):
            exec_frames.append(add_execution_time(p,cfg,int(s)))
    exec_trials=pd.concat(exec_frames,ignore_index=True); exec_result=execution_metrics(exec_trials,best_trials)
    metrics=OUT_DIR/"metrics"; ranking.to_csv(metrics/"gate_all_candidates.csv",index=False); ranking.head(20).to_csv(metrics/"gate_best_candidates.csv",index=False); seed.to_csv(metrics/"gate_seed_level.csv",index=False); cond.to_csv(metrics/"condition_quantile_error_metrics.csv",index=False); caf.to_csv(metrics/"caf_source_data.csv",index=False); gap.to_csv(metrics/"evidence_gap_over_time.csv",index=False); best_trials.to_csv(metrics/"gate_trial_level_best.csv",index=False); exec_result.to_csv(metrics/"execution_time_results.csv",index=False); exec_trials[exec_trials.candidate_base_id.eq(exec_result.iloc[0].candidate_base_id)].to_csv(metrics/"execution_trial_level_best.csv",index=False)
    make_figures(best_trials,ranking,caf,cond); make_gap_figure(gap); make_execution_density_figure(exec_trials, exec_result.iloc[0].candidate_base_id); write_summary(ranking,exec_result,seed,args.mode)
    logs += [f"best_gate={best_id}",f"best_gate_pass_rate={ranking.iloc[0].pass_rate:.3f}",f"best_execution={exec_result.iloc[0].candidate_base_id}",f"strict_survivors={int((ranking.pass_rate>=.8).sum())}"]
    (OUT_DIR/"logs/run_log.txt").write_text("\n".join(logs)+"\n",encoding="utf-8"); validate()


if __name__ == "__main__":
    main()
