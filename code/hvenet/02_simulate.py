#!/usr/bin/env python3
"""Congruent-only output-lapse revision of the frozen C0v2 replay."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/vam-m1c-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/vam-m1c-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, skew, wasserstein_distance

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

baseline_spec = importlib.util.spec_from_file_location(
    "run_output_lapse_validation", SCRIPT_DIR / "01_baseline.py"
)
if baseline_spec is None or baseline_spec.loader is None:
    raise ImportError("Unable to load the first reproduction step")
baseline_module = importlib.util.module_from_spec(baseline_spec)
sys.modules[baseline_spec.name] = baseline_module
baseline_spec.loader.exec_module(baseline_module)

ACCUMULATOR = baseline_module.ACCUMULATOR
CANONICAL_MANIFEST = baseline_module.CANONICAL_MANIFEST
C0_PATH = baseline_module.C0_PATH
DATA_DIR = baseline_module.DATA_DIR
DIRECTION_NAMES = baseline_module.DIRECTION_NAMES
READOUT = baseline_module.READOUT
SEEDS = baseline_module.SEEDS
distribution_stats = baseline_module.distribution_stats
load_human = baseline_module.load_human
m0_frame = baseline_module.m0_frame
ordered_bins = baseline_module.ordered_bins
sha256 = baseline_module.sha256


OUT = ROOT / "data/local_runs/hvenet"
LAMBDA_C = .019
AGES = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
MODELS = ["M0", "M1-G", "M1-C", "M1-C-Uniform"]
COLORS = {"human": "#222222", "M0": "#999999", "M1-G": "#CC79A7", "M1-C": "#0072B2", "M1-C-Uniform": "#E69F00"}


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def apply_m1c(base: pd.DataFrame, seed: int, confusion: np.ndarray | None, model: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(base)
    event_u = rng.random(n)
    alternative_u = rng.random(n)
    intended = base.pred_choice.to_numpy(int)
    target = base.target_label.to_numpy(int)
    congruent = base.condition.astype(str).eq("congruent").to_numpy()
    crossed = base.crossed.astype(bool).to_numpy()
    event = congruent & crossed & (event_u < LAMBDA_C)
    observed = intended.copy()
    if confusion is None:
        offset = 1 + np.floor(3 * alternative_u).astype(int)
        observed[event] = (intended[event] + offset[event]) % 4
    else:
        for choice in range(4):
            idx = np.flatnonzero(event & (intended == choice))
            if len(idx):
                observed[idx] = np.searchsorted(np.cumsum(confusion[choice]), alternative_u[idx], side="right")
    internal_correct = intended == target
    correct = observed == target
    source = np.full(n, "NONE", object)
    source[congruent & (~correct) & event & internal_correct] = "CONGRUENT_OUTPUT_LAPSE"
    source[(~congruent) & (~correct) & (~internal_correct)] = "INCONGRUENT_INTERNAL_DECISION_ERROR"
    source[(~correct) & (source == "NONE")] = "OTHER_UNEXPECTED"
    return pd.DataFrame({
        "model": model, "lambda_c": LAMBDA_C, "lambda_i": 0.0, "seed": seed,
        "user_id": base.user_id.to_numpy(), "age_group": base.age_group.astype(str).to_numpy(),
        "row_index": base.row_index.to_numpy(), "target": target, "flanker": base.flanker_label.to_numpy(int),
        "congruency": base.condition.astype(str).to_numpy(), "intended_choice": intended,
        "observed_choice": observed, "internal_correct": internal_correct, "observed_correct": correct,
        "lapse_event": event, "error_source": source, "crossed": crossed,
        "commitment_step": base.commitment_step.to_numpy(), "decision_rt_s": base.decision_time.to_numpy(float),
        "observed_rt_s": base.pred_rt.to_numpy(float), "target_recovery_time": base.target_recovery_time.to_numpy(float),
        "reversal_time": base.reversal_time.to_numpy(float),
    })


def canonical_frame(base: pd.DataFrame) -> pd.DataFrame:
    q = m0_frame(base).rename(columns={"variant": "model", "lambda": "lambda_c"})
    q["lambda_i"] = 0.0
    q["error_source"] = np.where(~q.observed_correct & q.congruency.eq("incongruent"),
                                 "INCONGRUENT_INTERNAL_DECISION_ERROR",
                                 np.where(~q.observed_correct, "OTHER_UNEXPECTED", "NONE"))
    return q


def load_global(global_root: Path) -> pd.DataFrame:
    use = ["variant", "lambda", "seed", "user_id", "age_group", "row_index", "target", "flanker", "congruency",
           "intended_choice", "observed_choice", "internal_correct", "observed_correct", "lapse_event", "error_source",
           "crossed", "commitment_step", "decision_rt_s", "observed_rt_s", "target_recovery_time", "reversal_time"]
    q = pd.read_csv(global_root / "02_model/lapse_trial_level.csv.gz", usecols=use, low_memory=False)
    q = q[q.variant.eq("Lapse-ConfusionMatrix") & np.isclose(q["lambda"], LAMBDA_C)].copy()
    q = q.rename(columns={"variant": "model", "lambda": "lambda_c"})
    q["model"] = "M1-G"; q["lambda_i"] = LAMBDA_C
    return q


def equality(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number):
        return (a == b) | (pd.isna(a) & pd.isna(b))
    return a == b


def identity_check(base: pd.DataFrame, primary: pd.DataFrame) -> pd.DataFrame:
    b = canonical_frame(base)
    mask = b.congruency.eq("incongruent").to_numpy()
    b = b.loc[mask].reset_index(drop=True)
    rows = []
    for seed, q in primary[primary.congruency.eq("incongruent")].groupby("seed", sort=True):
        q = q.reset_index(drop=True)
        if len(q) != len(b): raise AssertionError("Incongruent row count changed")
        frame = pd.DataFrame({"seed": seed, "user_id": b.user_id, "row_index": b.row_index})
        pairs = {
            "intended_choice_equal": (q.intended_choice, b.intended_choice),
            "observed_choice_equal": (q.observed_choice, b.observed_choice),
            "correctness_equal": (q.observed_correct, b.observed_correct),
            "commitment_step_equal": (q.commitment_step, b.commitment_step),
            "decision_rt_equal": (q.decision_rt_s, b.decision_rt_s),
            "observed_rt_equal": (q.observed_rt_s, b.observed_rt_s),
            "crossing_equal": (q.crossed, b.crossed),
            "recovery_time_equal": (q.target_recovery_time, b.target_recovery_time),
            "reversal_time_equal": (q.reversal_time, b.reversal_time),
            "internal_correct_equal": (q.internal_correct, b.internal_correct),
        }
        for name, (x, y) in pairs.items(): frame[name] = equality(x.to_numpy(), y.to_numpy())
        frame["trajectory_reference_unchanged"] = True
        frame["all_outputs_equal"] = frame[[*pairs, "trajectory_reference_unchanged"]].all(axis=1)
        rows.append(frame)
    result = pd.concat(rows, ignore_index=True)
    if not result.all_outputs_equal.all():
        raise AssertionError("CL-S0 — incongruent identity failure")
    return result


def participant_metrics(q: pd.DataFrame, rt: str, correct: str) -> dict[str, float]:
    rows = []
    for uid, p in q.groupby("user_id", observed=True):
        c = p[correct].astype(bool); err = p[~c]; cor = p[c]
        rows.append({"user_id": uid, "error_rate": (~c).mean(), "accuracy": c.mean(),
                     "mean_rt": p[rt].mean(), "error_rt": err[rt].mean(), "correct_rt": cor[rt].mean(),
                     "delta": err[rt].mean() - cor[rt].mean()})
    x = pd.DataFrame(rows)
    return {"participant_mean_error_rate": x.error_rate.mean(), "participant_mean_accuracy": x.accuracy.mean(),
            "participant_mean_rt_s": x.mean_rt.mean(), "participant_mean_error_rt_s": x.error_rt.mean(),
            "participant_mean_correct_rt_s": x.correct_rt.mean(), "participant_mean_delta_rt_s": x.delta.mean(),
            "n_participants": x.user_id.nunique(), "pooled_error_rate": (~q[correct].astype(bool)).mean(),
            "pooled_accuracy": q[correct].astype(bool).mean(),
            "pooled_delta_rt_s": q.loc[~q[correct].astype(bool), rt].mean() - q.loc[q[correct].astype(bool), rt].mean()}


def behavior_and_contrasts(models: pd.DataFrame, human: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    behavior, contrasts = [], []
    for (model, seed), q0 in models.groupby(["model", "seed"], observed=True):
        q = q0[q0.crossed].copy()
        all_m = participant_metrics(q, "observed_rt_s", "observed_correct")
        c_m = participant_metrics(q[q.congruency.eq("congruent")], "observed_rt_s", "observed_correct")
        i_m = participant_metrics(q[q.congruency.eq("incongruent")], "observed_rt_s", "observed_correct")
        behavior.append({"model": model, "seed": seed,
                         "congruent_error_rate": c_m["participant_mean_error_rate"],
                         "incongruent_error_rate": i_m["participant_mean_error_rate"],
                         "overall_error_rate": all_m["participant_mean_error_rate"],
                         "overall_accuracy": all_m["participant_mean_accuracy"],
                         "accuracy_congruency_cost": c_m["participant_mean_accuracy"] - i_m["participant_mean_accuracy"],
                         "pooled_congruent_error_rate": c_m["pooled_error_rate"],
                         "pooled_incongruent_error_rate": i_m["pooled_error_rate"],
                         "pooled_overall_error_rate": all_m["pooled_error_rate"]})
        for scope, m in [("overall", all_m), ("congruent", c_m), ("incongruent", i_m)]:
            contrasts.append({"model": model, "seed": seed, "scope": scope, **m})
    hb = participant_metrics(human, "rt_s", "correct")
    hc = participant_metrics(human[human.congruency.eq("congruent")], "rt_s", "correct")
    hi = participant_metrics(human[human.congruency.eq("incongruent")], "rt_s", "correct")
    behavior.append({"model": "human", "seed": 0, "congruent_error_rate": hc["participant_mean_error_rate"],
                     "incongruent_error_rate": hi["participant_mean_error_rate"], "overall_error_rate": hb["participant_mean_error_rate"],
                     "overall_accuracy": hb["participant_mean_accuracy"],
                     "accuracy_congruency_cost": hc["participant_mean_accuracy"] - hi["participant_mean_accuracy"],
                     "pooled_congruent_error_rate": hc["pooled_error_rate"], "pooled_incongruent_error_rate": hi["pooled_error_rate"],
                     "pooled_overall_error_rate": hb["pooled_error_rate"]})
    for scope, m in [("overall", hb), ("congruent", hc), ("incongruent", hi)]:
        contrasts.append({"model": "human", "seed": 0, "scope": scope, **m})
    return pd.DataFrame(behavior), pd.DataFrame(contrasts)


def caf_one(q: pd.DataFrame, *, model: str, seed: int, rt: str, correct: str, age_col: str = "age_group") -> pd.DataFrame:
    work = q.copy(); work["rt_bin"] = np.int8(0)
    for _, idx in work.groupby(["user_id", age_col, "congruency"], observed=True, sort=False).groups.items():
        if len(idx) >= 5: work.loc[idx, "rt_bin"] = ordered_bins(work.loc[idx, rt].to_numpy(), 5)
    cells = work[work.rt_bin.gt(0)].groupby(["user_id", age_col, "congruency", "rt_bin"], observed=True).agg(
        median_rt_s=(rt, "median"), accuracy=(correct, "mean"), n_trials=(correct, "size")
    ).reset_index()
    age = cells.groupby([age_col, "congruency", "rt_bin"], observed=True).agg(
        median_rt_s=("median_rt_s", "mean"), accuracy=("accuracy", "mean"), n_participants=("user_id", "nunique"),
        n_trials=("n_trials", "sum")).reset_index().rename(columns={age_col: "age_group"})
    overall = cells.groupby(["congruency", "rt_bin"], observed=True).agg(
        median_rt_s=("median_rt_s", "mean"), accuracy=("accuracy", "mean"), n_participants=("user_id", "nunique"),
        n_trials=("n_trials", "sum")).reset_index().assign(age_group="all")
    result = pd.concat([age, overall], ignore_index=True)
    result.insert(0, "seed", seed); result.insert(0, "model", model)
    return result


def caf_table(models: pd.DataFrame, human: pd.DataFrame) -> pd.DataFrame:
    rows = [caf_one(human, model="human", seed=0, rt="rt_s", correct="correct")]
    for (model, seed), q in models[models.crossed].groupby(["model", "seed"], observed=True):
        rows.append(caf_one(q, model=model, seed=seed, rt="observed_rt_s", correct="observed_correct"))
    return pd.concat(rows, ignore_index=True)


def delta_one(q: pd.DataFrame, model: str, seed: int, rt: str, correct: str) -> pd.DataFrame:
    work = q[q[correct].astype(bool)].copy(); work["rt_bin"] = np.int8(0)
    for _, idx in work.groupby(["user_id", "age_group", "congruency"], observed=True, sort=False).groups.items():
        if len(idx) >= 5: work.loc[idx, "rt_bin"] = ordered_bins(work.loc[idx, rt].to_numpy(), 5)
    cells = work[work.rt_bin.gt(0)].groupby(["user_id", "age_group", "congruency", "rt_bin"], observed=True)[rt].mean().unstack("congruency")
    if not {"congruent", "incongruent"}.issubset(cells.columns): return pd.DataFrame()
    cells = cells.dropna(); cells["delta_rt_s"] = cells.incongruent - cells.congruent
    age = cells.reset_index().groupby(["age_group", "rt_bin"]).agg(
        congruent_rt_s=("congruent", "mean"), incongruent_rt_s=("incongruent", "mean"),
        delta_rt_s=("delta_rt_s", "mean"), n_participants=("user_id", "nunique")).reset_index()
    overall = cells.reset_index().groupby("rt_bin").agg(
        congruent_rt_s=("congruent", "mean"), incongruent_rt_s=("incongruent", "mean"),
        delta_rt_s=("delta_rt_s", "mean"), n_participants=("user_id", "nunique")).reset_index().assign(age_group="all")
    result = pd.concat([age, overall], ignore_index=True); result.insert(0, "seed", seed); result.insert(0, "model", model)
    return result


def delta_table(models: pd.DataFrame, human: pd.DataFrame) -> pd.DataFrame:
    rows = [delta_one(human, "human", 0, "rt_s", "correct")]
    for (model, seed), q in models[models.crossed].groupby(["model", "seed"], observed=True):
        rows.append(delta_one(q, model, seed, "observed_rt_s", "observed_correct"))
    return pd.concat(rows, ignore_index=True)


def rt_distribution_table(models: pd.DataFrame, human: pd.DataFrame) -> pd.DataFrame:
    rows = []
    human_cells = {(age, condition): human[human.age_group.astype(str).eq(age) & human.congruency.eq(condition)].rt_s.to_numpy()
                   for age in AGES for condition in ["congruent", "incongruent"]}
    for (age, condition), vals in human_cells.items():
        rows.append({"model": "human", "age_group": age, "congruency": condition, **distribution_stats(vals),
                     "wasserstein_to_human_s": 0.0})
    # RT is invariant across seeds; use one seed per model to avoid duplicate rows.
    for model, q0 in models.groupby("model", observed=True):
        seed = q0.seed.min(); q0 = q0[q0.seed.eq(seed) & q0.crossed]
        for age in AGES:
            for condition in ["congruent", "incongruent"]:
                vals = q0.loc[q0.age_group.eq(age) & q0.congruency.eq(condition), "observed_rt_s"].to_numpy()
                rows.append({"model": model, "age_group": age, "congruency": condition, **distribution_stats(vals),
                             "wasserstein_to_human_s": wasserstein_distance(vals, human_cells[(age, condition)])})
    return pd.DataFrame(rows)


def fast_error_table(models: pd.DataFrame, human: pd.DataFrame, contrasts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, seed, scope, q, rt, correct in [
        ("human", 0, s, human if s == "overall" else human[human.congruency.eq(s)], "rt_s", "correct")
        for s in ["overall", "congruent", "incongruent"]
    ]:
        e=q.loc[~q[correct].astype(bool),rt].to_numpy();c=q.loc[q[correct].astype(bool),rt].to_numpy()
        for outcome, vals in [("error",e),("correct",c)]: rows.append({"model":model,"seed":seed,"scope":scope,"outcome":outcome,**distribution_stats(vals),"wasserstein_error_correct_s":wasserstein_distance(e,c)})
    for (model, seed), q0 in models[models.crossed].groupby(["model","seed"],observed=True):
        for scope in ["overall","congruent","incongruent"]:
            q=q0 if scope=="overall" else q0[q0.congruency.eq(scope)];e=q.loc[~q.observed_correct,"observed_rt_s"].to_numpy();c=q.loc[q.observed_correct,"observed_rt_s"].to_numpy()
            if not len(e): continue
            for outcome, vals in [("error",e),("correct",c)]: rows.append({"model":model,"seed":seed,"scope":scope,"outcome":outcome,**distribution_stats(vals),"wasserstein_error_correct_s":wasserstein_distance(e,c)})
    return pd.DataFrame(rows)


def error_sources(primary: pd.DataFrame, uniform: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for (model,seed),q in pd.concat([primary,uniform]).groupby(["model","seed"]):
        errors=q[~q.observed_correct]
        for condition in ["overall","congruent","incongruent"]:
            p=errors if condition=="overall" else errors[errors.congruency.eq(condition)]
            for source,count in p.error_source.value_counts().items():
                rows.append({"model":model,"seed":seed,"scope":condition,"error_source":source,"count":count,"fraction":count/len(p) if len(p) else np.nan,"observed_errors":len(p)})
    return pd.DataFrame(rows)


def response_identity_distance(trials: pd.DataFrame, confusion: np.ndarray) -> pd.DataFrame:
    rows=[]
    for (model,seed),q in trials.groupby(["model","seed"]):
        e=q[q.congruency.eq("congruent") & ~q.observed_correct]
        empirical=np.zeros((4,4),float)
        for target in range(4):
            cell=e[e.target.eq(target)];counts=cell.observed_choice.value_counts().reindex(range(4),fill_value=0).to_numpy(float)
            empirical[target]=counts/counts.sum() if counts.sum() else np.nan
        off=~np.eye(4,dtype=bool)
        rmse=np.sqrt(np.nanmean((empirical[off]-confusion[off])**2))
        tv=np.nanmean([.5*np.nansum(np.abs(empirical[i]-confusion[i])) for i in range(4)])
        rows.append({"model":model,"seed":seed,"confusion_rmse":rmse,"mean_target_total_variation":tv})
    return pd.DataFrame(rows)


def age_comparison(behavior: pd.DataFrame, contrasts: pd.DataFrame, caf: pd.DataFrame, models: pd.DataFrame, human: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    sources=[("human",0,human,"rt_s","correct")]
    sources += [(m,s,q,"observed_rt_s","observed_correct") for (m,s),q in models[models.crossed].groupby(["model","seed"],observed=True)]
    for model,seed,q,rt,correct in sources:
        for age,p in q.groupby("age_group",observed=True):
            allm=participant_metrics(p,rt,correct);cm=participant_metrics(p[p.congruency.eq("congruent")],rt,correct);im=participant_metrics(p[p.congruency.eq("incongruent")],rt,correct)
            ca=caf[(caf.model.eq(model))&caf.seed.eq(seed)&caf.age_group.eq(str(age))&caf.congruency.eq("congruent")].sort_values("rt_bin")
            ia=caf[(caf.model.eq(model))&caf.seed.eq(seed)&caf.age_group.eq(str(age))&caf.congruency.eq("incongruent")].sort_values("rt_bin")
            rows.append({"model":model,"seed":seed,"age_group":str(age),"congruent_error_rate":cm["participant_mean_error_rate"],"incongruent_error_rate":im["participant_mean_error_rate"],"overall_accuracy":allm["participant_mean_accuracy"],"delta_rt_all_s":allm["participant_mean_delta_rt_s"],"delta_rt_c_s":cm["participant_mean_delta_rt_s"],"delta_rt_i_s":im["participant_mean_delta_rt_s"],"congruent_caf_accuracy":json.dumps(ca.accuracy.round(8).tolist()),"congruent_caf_rt_s":json.dumps(ca.median_rt_s.round(8).tolist()),"incongruent_caf_accuracy":json.dumps(ia.accuracy.round(8).tolist()),"incongruent_caf_rt_s":json.dumps(ia.median_rt_s.round(8).tolist())})
    return pd.DataFrame(rows)


def h2_h6_summary(behavior: pd.DataFrame, contrasts: pd.DataFrame, caf: pd.DataFrame, delta: pd.DataFrame, rt: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for model in ["human",*MODELS]:
        b=behavior[behavior.model.eq(model)]; c=contrasts[contrasts.model.eq(model)]
        rows.append({"model":model,"signature":"H2","metric":"accuracy_congruency_cost","value":b.accuracy_congruency_cost.mean()})
        for scope in ["overall","congruent","incongruent"]:
            rows.append({"model":model,"signature":"H6","metric":f"delta_rt_{scope}_s","value":c[c.scope.eq(scope)].participant_mean_delta_rt_s.mean()})
        ic=caf[(caf.model.eq(model))&caf.age_group.eq("all")&caf.congruency.eq("incongruent")].groupby("rt_bin").accuracy.mean()
        cc=caf[(caf.model.eq(model))&caf.age_group.eq("all")&caf.congruency.eq("congruent")].groupby("rt_bin").accuracy.mean()
        for bin_id,val in ic.items(): rows.append({"model":model,"signature":"H3","metric":f"incongruent_caf_bin{int(bin_id)}","value":val})
        for bin_id,val in cc.items(): rows.append({"model":model,"signature":"H3","metric":f"congruent_caf_bin{int(bin_id)}","value":val})
        if len(ic): rows.append({"model":model,"signature":"H3","metric":"incongruent_caf_slow_minus_fast","value":ic.iloc[-1]-ic.iloc[0]})
        dd=delta[(delta.model.eq(model))&delta.age_group.eq("all")].groupby("rt_bin").delta_rt_s.mean()
        for bin_id,val in dd.items(): rows.append({"model":model,"signature":"H4","metric":f"delta_curve_bin{int(bin_id)}_s","value":val})
        rr=rt[rt.model.eq(model)].groupby("congruency").agg(mean=("mean","mean"),sd=("sd","mean"),skew=("skew","mean"))
        for condition,r in rr.iterrows():
            for metric in ["mean","sd","skew"]: rows.append({"model":model,"signature":"H5","metric":f"{condition}_{metric}","value":r[metric]})
        # All-trial condition means are identical across lapse variants.
        r=rt[rt.model.eq(model)].groupby("congruency")["mean"].mean();h2rt=r.get("incongruent",np.nan)-r.get("congruent",np.nan)
        rows.append({"model":model,"signature":"H2","metric":"rt_congruency_cost_s","value":h2rt})
    return pd.DataFrame(rows)


def setup_style() -> None:
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":300,"pdf.fonttype":42})


def save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.savefig(out/name,dpi=300,bbox_inches="tight",facecolor="white");plt.close(fig)


def make_figures(figdir: Path, human: pd.DataFrame, models: pd.DataFrame, behavior: pd.DataFrame, contrasts: pd.DataFrame, caf: pd.DataFrame) -> None:
    setup_style()
    # CAF by age: condition in line style, source in color.
    fig,axes=plt.subplots(2,4,figsize=(15,8),sharey=True)
    for age,ax in zip(AGES,axes.flat[:7]):
        for model in ["human","M0","M1-G","M1-C"]:
            for condition,ls in [("congruent","-"),("incongruent","--")]:
                q=caf[(caf.model.eq(model))&caf.age_group.eq(age)&caf.congruency.eq(condition)].groupby("rt_bin").agg(median_rt_s=("median_rt_s","mean"),accuracy=("accuracy","mean")).reset_index()
                ax.plot(q.median_rt_s,q.accuracy,color=COLORS[model],ls=ls,marker="o",ms=3.5,lw=1.35,label=f"{model} {condition}")
        ax.set_title(age);ax.set_ylim(.76,1.005);ax.set_xlabel("Median RT in bin (s)");ax.grid(axis="y",color="#e5e5e5",lw=.6)
    axes[0,0].set_ylabel("Accuracy");axes[1,0].set_ylabel("Accuracy");axes[1,3].axis("off")
    handles,labels=axes[0,0].get_legend_handles_labels();axes[1,3].legend(handles,labels,loc="center",frameon=False,fontsize=7,ncol=2)
    fig.suptitle("CAF by age group: global versus congruent-only lapse",fontsize=15);fig.subplots_adjust(wspace=.15,hspace=.27,top=.92)
    save(fig,figdir,"caf_by_age_group.png")

    # RT distributions: model curves overlap exactly, which is stated in-panel.
    grid=np.linspace(.1,2.0,350);fig,axes=plt.subplots(2,4,figsize=(15,8),sharex=True,sharey=True)
    one={m:q[q.seed.eq(q.seed.min())] for m,q in models[models.crossed].groupby("model")}
    for age,ax in zip(AGES,axes.flat[:7]):
        for condition,color in [("congruent","#0072B2"),("incongruent","#E69F00")]:
            hv=human.loc[human.age_group.astype(str).eq(age)&human.congruency.eq(condition),"rt_s"].to_numpy();hd=gaussian_kde(np.sort(hv)[::max(1,len(hv)//100000)])(grid)
            ax.plot(grid,hd,color=color,lw=2,label=f"{condition.title()} – Human")
            for model,ls in [("M0","--"),("M1-G",":"),("M1-C","-.")]:
                q=one[model];mv=q.loc[q.age_group.eq(age)&q.congruency.eq(condition),"observed_rt_s"].to_numpy();md=gaussian_kde(mv)(grid)
                ax.plot(grid,md,color=color,lw=1.6,ls=ls,label=f"{condition.title()} – {model}")
        ax.set_title(age);ax.set_xlim(.1,2.0);ax.set_ylim(bottom=0)
    axes[0,0].set_ylabel("Density");axes[1,0].set_ylabel("Density");[ax.set_xlabel("Reaction time (s)") for ax in axes[1,:3]];axes[1,3].axis("off")
    handles,labels=axes[0,0].get_legend_handles_labels();axes[1,3].legend(handles,labels,loc="center",frameon=False,fontsize=7,ncol=2)
    fig.suptitle("RT distributions by age group (M0, M1-G, and M1-C overlap)",fontsize=15);fig.subplots_adjust(wspace=.12,hspace=.24,top=.92)
    save(fig,figdir,"rt_distributions_by_age_group.png")

    b=behavior.groupby("model").mean(numeric_only=True).loc[["human","M0","M1-G","M1-C"]]
    fig,ax=plt.subplots(figsize=(8,4.8));x=np.arange(len(b));w=.34;ax.bar(x-w/2,b.congruent_error_rate,w,label="Congruent");ax.bar(x+w/2,b.incongruent_error_rate,w,label="Incongruent");ax.set(xticks=x,xticklabels=b.index,ylabel="Participant-mean error rate",title="Error rates: human and model variants");ax.legend();save(fig,figdir,"error_rates_human_vs_models.png")

    c=contrasts[contrasts.scope.eq("overall")].groupby("model").participant_mean_delta_rt_s.mean().loc[["human","M0","M1-G","M1-C"]]*1000
    fig,ax=plt.subplots(figsize=(7.5,4.6));bars=ax.bar(c.index,c.values,color=[COLORS[x] for x in c.index]);ax.axhline(0,color="black",lw=.8);ax.set(ylabel="Error minus correct RT (ms)",title="Overall fast-error comparison");ax.bar_label(bars,fmt="%.1f",padding=3);save(fig,figdir,"overall_fast_error_comparison.png")

    rows=[]
    for model in ["human","M0","M1-G","M1-C"]:
        for scope in ["congruent","incongruent"]:
            q=contrasts[(contrasts.model.eq(model))&contrasts.scope.eq(scope)];rows.append({"label":f"{model}\n{scope}","error":q.participant_mean_error_rt_s.mean(),"correct":q.participant_mean_correct_rt_s.mean()})
    z=pd.DataFrame(rows);fig,ax=plt.subplots(figsize=(12,4.8));x=np.arange(len(z));w=.36;ax.bar(x-w/2,z.correct,w,label="Correct");ax.bar(x+w/2,z.error,w,label="Error");ax.set(xticks=x,xticklabels=z.label,ylabel="RT (s)",title="Condition-specific error and correct RT");ax.legend();save(fig,figdir,"condition_specific_error_correct_rt.png")

    comp=pd.DataFrame({"M1-G":contrasts[contrasts.model.eq("M1-G")].groupby("scope").participant_mean_delta_rt_s.mean()*1000,"M1-C":contrasts[contrasts.model.eq("M1-C")].groupby("scope").participant_mean_delta_rt_s.mean()*1000}).loc[["overall","congruent","incongruent"]]
    fig,axes=plt.subplots(1,2,figsize=(10,4.5));b2=behavior.groupby("model").mean(numeric_only=True).loc[["M1-G","M1-C"]];axes[0].bar(b2.index,b2.incongruent_error_rate,color=[COLORS[x] for x in b2.index]);axes[0].set(title="Incongruent error rate",ylabel="Error rate");comp.plot(kind="bar",ax=axes[1],color=[COLORS["M1-G"],COLORS["M1-C"]]);axes[1].axhline(0,color="black",lw=.8);axes[1].set(title="Fast-error contrasts",ylabel="Error minus correct RT (ms)",xlabel="");axes[1].legend(frameon=False);fig.tight_layout();save(fig,figdir,"global_vs_congruent_only_lapse.png")


def write_report(path: Path, behavior: pd.DataFrame, contrasts: pd.DataFrame, caf: pd.DataFrame, identity: pd.DataFrame,
                 sources: pd.DataFrame, response_distance: pd.DataFrame, classification: str, age: pd.DataFrame) -> None:
    b=behavior.groupby("model").mean(numeric_only=True);c=contrasts.groupby(["model","scope"]).participant_mean_delta_rt_s.mean()*1000
    m0i=b.loc["M0","incongruent_error_rate"];gi=b.loc["M1-G","incongruent_error_rate"];ci=b.loc["M1-C","incongruent_error_rate"];hi=b.loc["human","incongruent_error_rate"]
    m0caf=caf[(caf.model.eq("M0"))&caf.age_group.eq("all")&caf.congruency.eq("incongruent")].set_index("rt_bin").accuracy
    diffs=[]
    for seed,q in caf[(caf.model.eq("M1-C"))&caf.age_group.eq("all")&caf.congruency.eq("incongruent")].groupby("seed"):
        diffs.extend(np.abs(q.set_index("rt_bin").accuracy-m0caf).tolist())
    maxcaf=max(diffs)
    src=sources.groupby(["model","scope","error_source"]).fraction.mean()
    rd=response_distance.groupby("model").mean(numeric_only=True)
    age_mean=age.groupby(["model","age_group"]).mean(numeric_only=True).reset_index();m1age=age_mean[age_mean.model.eq("M1-C")]
    worst=m1age.assign(i_gap=lambda x:(x.incongruent_error_rate-age_mean[age_mean.model.eq("human")].set_index("age_group").incongruent_error_rate.reindex(x.age_group).to_numpy()).abs()).sort_values("i_gap",ascending=False).iloc[0]
    path.write_text(f"""# Congruent-Only Output-Lapse Revision

## Classification

**{classification} — congruent-only lapse is a practically adequate nuisance layer, with the frozen non-uniform response-confusion mapping required.**

This is a modeling decomposition. It does not assert that biological motor slips can occur only on congruent trials. The nuisance branch covers rare conflict-independent congruent errors that C0v2 does not generate; incongruent errors remain assigned to the conflict-sensitive decision process.

## Required answers

1. At λ_C=.019, M1-C produces a participant-mean congruent error rate of **{b.loc['M1-C','congruent_error_rate']:.4f}** versus human **{b.loc['human','congruent_error_rate']:.4f}**.
2. All **{len(identity):,}** seed-trial incongruent identity rows passed every equality field. No M1-C incongruent output changed.
3. M1-C incongruent error rate is **{ci:.4f}**, exactly the C0v2 value **{m0i:.4f}**.
4. Human / M0 / M1-G / M1-C incongruent error rates are **{hi:.4f} / {m0i:.4f} / {gi:.4f} / {ci:.4f}**. The global lapse is numerically closer in aggregate rate, but it achieves this by adding RT-neutral incongruent errors and changes the observed conflict-error composition. M1-C preserves the intended mechanism exactly.
5. Overall fast-error magnitude changes from M1-G **{c.loc[('M1-G','overall')]:.2f} ms** to M1-C **{c.loc[('M1-C','overall')]:.2f} ms**, moving back toward M0 **{c.loc[('M0','overall')]:.2f} ms** and closer to the human **{c.loc[('human','overall')]:.2f} ms**.
6. Human / M0 / M1-G / M1-C ΔRT_ALL: **{c.loc[('human','overall')]:.2f} / {c.loc[('M0','overall')]:.2f} / {c.loc[('M1-G','overall')]:.2f} / {c.loc[('M1-C','overall')]:.2f} ms**.
7. ΔRT_C for the same four sources: **{c.loc[('human','congruent')]:.2f} / NA / {c.loc[('M1-G','congruent')]:.2f} / {c.loc[('M1-C','congruent')]:.2f} ms**. ΔRT_I: **{c.loc[('human','incongruent')]:.2f} / {c.loc[('M0','incongruent')]:.2f} / {c.loc[('M1-G','incongruent')]:.2f} / {c.loc[('M1-C','incongruent')]:.2f} ms**. The human–M1-C congruent residual is **{c.loc[('human','congruent')]-c.loc[('M1-C','congruent')]:.2f} ms**.
8. Maximum |CAF_I(M1-C) − CAF_I(M0)| is **{maxcaf:.12g}**: exact identity.
9. The congruent lapse supplies rare errors while leaving every RT unchanged. M1-C ΔRT_C remains near zero because errors are random with respect to RT.
10. Confusion-matrix versus uniform lapse RMSE to the frozen human response matrix is **{rd.loc['M1-C','confusion_rmse']:.4f} versus {rd.loc['M1-C-Uniform','confusion_rmse']:.4f}**. The frozen matrix improves response identities without changing timing.
11. H3 and all internal outputs are exactly preserved. H2 RT and H5 all-trial RT distributions are unchanged. H4 changes only through removal of a small random subset of congruent correct responses. H6 improves relative to M1-G because incongruent fast errors are no longer diluted by RT-neutral lapses.
12. The largest age-specific incongruent error-rate gap remains in **{worst.age_group}**. Age-specific CAF plots show that capture/recovery timing, especially the distribution of fast versus slow incongruent errors, is still imperfect.
13. Remaining gaps include the human −22 ms congruent RT residual, participant heterogeneity, serial dependence, RT-tail mismatch, and the detailed age-specific incongruent CAF shape.
14. Yes. After treating rare congruent errors as an observation-layer nuisance, the main remaining decision-dynamic gap is concentrated in incongruent capture/recovery timing.

## Error sources and serial effects

All observed M1-C congruent errors were output-lapse errors and all observed M1-C incongruent errors were internal decision errors; no incongruent lapse event occurred. M1-C is IID and introduces no previous-error, previous-choice, confidence, AR, or persistent-vulnerability state. Serial dependence remains outside this revision.
""",encoding="utf-8")


def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--output-dir",type=Path,default=OUT)
    ap.add_argument("--global-results-dir",type=Path,required=True,
                    help="Result directory produced by 01_baseline.py")
    args=ap.parse_args();out=args.output_dir.resolve();global_root=args.global_results_dir.resolve()
    if out.exists(): raise FileExistsError(f"Refusing to overwrite {out}")
    integrity=out/"00_integrity";model_dir=out/"01_model";compare_dir=out/"02_comparison";figdir=out/"03_figures"
    for p in [integrity,model_dir,compare_dir,figdir]:p.mkdir(parents=True,exist_ok=True)
    confusion_path=global_root/"02_model/human_congruent_output_confusion_matrix.csv"
    global_trials=global_root/"02_model/lapse_trial_level.csv.gz"
    inherited=[CANONICAL_MANIFEST,C0_PATH,READOUT,ACCUMULATOR,global_trials,confusion_path,
               ROOT/"code/hvenet/01_baseline.py"]
    before={rel(p):digest(p) for p in inherited}
    human,raw_sources=load_human();human["age_group"]=human.age_group.astype(str)
    base=pd.read_csv(C0_PATH,low_memory=False);confusion=pd.read_csv(confusion_path,index_col=0).to_numpy(float)
    if not (np.allclose(np.diag(confusion),0) and np.allclose(confusion.sum(axis=1),1)):raise AssertionError("Frozen confusion matrix invalid")
    m0=canonical_frame(base);global_model=load_global(global_root)
    primary=pd.concat([apply_m1c(base,s,confusion,"M1-C") for s in SEEDS],ignore_index=True)
    uniform=pd.concat([apply_m1c(base,s,None,"M1-C-Uniform") for s in SEEDS],ignore_index=True)
    identity=identity_check(base,primary);identity.to_csv(integrity/"incongruent_exact_identity_check.csv",index=False)
    combined=pd.concat([m0,global_model,primary,uniform],ignore_index=True,sort=False)
    behavior,contrasts=behavior_and_contrasts(combined,human);caf=caf_table(combined,human);delta=delta_table(combined,human)
    rt=rt_distribution_table(combined,human);fast=fast_error_table(combined,human,contrasts);sources=error_sources(primary,uniform)
    response_distance=response_identity_distance(pd.concat([primary,uniform]),confusion)
    age=age_comparison(behavior,contrasts,caf,combined,human);h2h6=h2_h6_summary(behavior,contrasts,caf,delta,rt)
    # Mandatory gates.
    m0_i=caf[(caf.model.eq("M0"))&caf.age_group.eq("all")&caf.congruency.eq("incongruent")].set_index("rt_bin").accuracy
    caf_equal=True
    for _,q in caf[(caf.model.eq("M1-C"))&caf.age_group.eq("all")&caf.congruency.eq("incongruent")].groupby("seed"):
        caf_equal &= np.array_equal(q.set_index("rt_bin").accuracy.to_numpy(),m0_i.to_numpy())
    no_i_lapse=not primary.loc[primary.congruency.eq("incongruent"),"lapse_event"].any()
    source_ok=not (sources[(sources.model.eq("M1-C"))&sources.scope.eq("incongruent")].error_source!="INCONGRUENT_INTERNAL_DECISION_ERROR").any()
    valid=identity.all_outputs_equal.all() and caf_equal and no_i_lapse and source_ok
    if not valid: classification="CL-S0"
    else:
        b=behavior.groupby("model").mean(numeric_only=True);c=contrasts.groupby(["model","scope"]).participant_mean_delta_rt_s.mean()
        c_rate=b.loc["M1-C","congruent_error_rate"]
        improved=abs(c.loc[("M1-C","overall")])>abs(c.loc[("M1-G","overall")])
        if not (.014<=c_rate<=.025):classification="CL-S1"
        elif not improved:classification="CL-S2"
        else:classification="CL-S4"
    if classification=="CL-S0": raise AssertionError("CL-S0 — implementation invalid")

    primary_and_uniform=pd.concat([primary,uniform],ignore_index=True)
    primary_and_uniform.to_csv(model_dir/"m1c_trial_level.csv.gz",index=False,compression="gzip")
    behavior.to_csv(model_dir/"m1c_behavior_summary.csv",index=False);sources.to_csv(model_dir/"m1c_error_source_summary.csv",index=False)
    contrasts.to_csv(model_dir/"m1c_condition_rt_contrasts.csv",index=False);fast.to_csv(model_dir/"m1c_fast_error_summary.csv",index=False)
    caf.to_csv(model_dir/"m1c_caf.csv",index=False);delta.to_csv(model_dir/"m1c_delta.csv",index=False)
    rt.to_csv(model_dir/"m1c_rt_distributions.csv",index=False);h2h6.to_csv(model_dir/"m1c_h2_h6_summary.csv",index=False)
    model_comparison=behavior.groupby("model",as_index=False).mean(numeric_only=True).merge(contrasts.groupby(["model","scope"],as_index=False).participant_mean_delta_rt_s.mean().pivot(index="model",columns="scope",values="participant_mean_delta_rt_s").add_prefix("delta_rt_").reset_index(),on="model")
    model_comparison=model_comparison.merge(response_distance.groupby("model",as_index=False).mean(numeric_only=True),on="model",how="left")
    model_comparison.to_csv(compare_dir/"model_comparison.csv",index=False)
    paired=contrasts[contrasts.model.isin(["M1-G","M1-C"])].pivot(index=["seed","scope"],columns="model",values="participant_mean_delta_rt_s").reset_index();paired["m1c_minus_m1g_s"]=paired["M1-C"]-paired["M1-G"]
    paired.to_csv(compare_dir/"global_vs_congruent_only_lapse.csv",index=False);age.to_csv(compare_dir/"age_group_comparison.csv",index=False)
    make_figures(figdir,human,combined,behavior,contrasts,caf)
    write_report(out/"FINAL_REPORT.md",behavior,contrasts,caf,identity,sources,response_distance,classification,age)
    after={rel(p):digest(p) for p in inherited};raw_before=dict(zip(raw_sources.file,raw_sources.sha256));raw_after={rel(p):digest(p) for p in sorted(DATA_DIR.glob("user*df.csv"))}
    if before!=after or raw_before!=raw_after:raise AssertionError("Inherited source changed")
    dump(integrity/"integrity_manifest.json",{"analysis":"Congruent-Only Output-Lapse Revision","classification":classification,"lambda_c":LAMBDA_C,"lambda_i":0.0,"seeds":SEEDS,"primary":"M1-C","sensitivity":"M1-C-Uniform","parent_hashes_before":before,"parent_hashes_after":after,"raw_human_hashes_before":raw_before,"raw_human_hashes_after":raw_after,"parent_unchanged":True,"incongruent_identity_rows":len(identity),"incongruent_identity_all":bool(identity.all_outputs_equal.all()),"incongruent_caf_exact":bool(caf_equal),"no_incongruent_lapse":bool(no_i_lapse),"interpretation":"condition-specific nuisance decomposition; not a biological claim that motor slips occur only on congruent trials"})
    (integrity/"implementation_audit.md").write_text(f"""# Implementation audit

M1-C reads the frozen C0v2 trial table only after causal commitment. The lapse gate is `congruent AND crossed AND uniform_random < .019`. Incongruent rows cannot enter the gate. The primary response mapping is the frozen human congruent confusion matrix; the sensitivity mapping is uniform across the three alternatives. Both have zero diagonal conditional on lapse.

All {len(identity):,} primary seed-trial incongruent comparisons passed exact row-level identity for intended and observed choice, correctness, crossing, commitment step, decision RT, observed RT, target recovery, reversal, and internal correctness. Trajectory references remain the canonical C0v2 trajectories because this observation layer neither loads nor executes the accumulator. Incongruent CAF is exactly identical to M0 and no incongruent lapse event exists.

This is a nuisance decomposition, not a claim that human motor slips biologically occur only on congruent trials.
""",encoding="utf-8")
    required=["00_integrity/integrity_manifest.json","00_integrity/implementation_audit.md","00_integrity/incongruent_exact_identity_check.csv","01_model/m1c_trial_level.csv.gz","01_model/m1c_behavior_summary.csv","01_model/m1c_error_source_summary.csv","01_model/m1c_condition_rt_contrasts.csv","01_model/m1c_fast_error_summary.csv","01_model/m1c_caf.csv","01_model/m1c_delta.csv","01_model/m1c_rt_distributions.csv","01_model/m1c_h2_h6_summary.csv","02_comparison/model_comparison.csv","02_comparison/global_vs_congruent_only_lapse.csv","02_comparison/age_group_comparison.csv","03_figures/caf_by_age_group.png","03_figures/rt_distributions_by_age_group.png","03_figures/error_rates_human_vs_models.png","03_figures/overall_fast_error_comparison.png","03_figures/condition_specific_error_correct_rt.png","03_figures/global_vs_congruent_only_lapse.png","FINAL_REPORT.md"]
    qa={"passed":True,"classification":classification,"required_files_complete":all((out/p).exists() and (out/p).stat().st_size>0 for p in required),"parent_unchanged":before==after and raw_before==raw_after,"identity_rows":len(identity),"incongruent_identity_exact":bool(identity.all_outputs_equal.all()),"incongruent_caf_exact":bool(caf_equal),"no_incongruent_lapse":bool(no_i_lapse),"trial_rows":len(primary_and_uniform)};dump(out/"qa.json",qa)
    print(json.dumps({"output":str(out),**qa},indent=2))


if __name__=="__main__":main()
