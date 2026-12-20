#!/usr/bin/env python3
"""Generate a traceable FS-Net project overview from existing repository evidence."""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from textwrap import shorten

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


REPO = Path("/Users/siyu/Documents/GitHub/fs-net")
BUILD_ROOT = Path("/private/tmp/fsnet_overview_build")
OUT = BUILD_ROOT / "overview"
FIG = OUT / "figures"
SCRIPTS = OUT / "scripts"


@dataclass
class Evidence:
    claim: str
    source_type: str
    source_path: str
    commit: str
    figure: str
    confidence: str


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def read_text(path: Path, limit: int | None = None) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""
    if limit is not None:
        return text[:limit]
    return text


def run(cmd: list[str], cwd: Path = REPO) -> str:
    try:
        return subprocess.check_output(cmd, cwd=str(cwd), text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return ""


def ensure_dirs() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    FIG.mkdir(parents=True, exist_ok=True)
    SCRIPTS.mkdir(parents=True, exist_ok=True)


def git_first_commit(path: str) -> tuple[str, str]:
    output = run(["git", "log", "--follow", "--format=%h|%ad|%s", "--date=short", "--", path])
    lines = [line for line in output.splitlines() if line.strip()]
    if not lines:
        return "", ""
    parts = lines[-1].split("|", 2)
    if len(parts) >= 2:
        return parts[0], parts[1]
    return parts[0], ""


def gather_repo_inventory() -> dict[str, object]:
    files = []
    for path in REPO.rglob("*"):
        if ".git" in path.parts or ".venv" in path.parts or ".trae" in path.parts:
            continue
        if path.is_file():
            files.append(path)
    counts = Counter(p.suffix.lower() or "<none>" for p in files)
    return {
        "n_files": len(files),
        "counts": dict(counts.most_common(20)),
        "scripts": sorted(rel(p) for p in (REPO / "2_scripts").glob("*") if p.is_file()),
        "results": sorted(rel(p) for p in (REPO / "3_results").rglob("*") if p.is_file())[:200],
        "reports": sorted(rel(p) for p in (REPO / "5_report").rglob("*") if p.is_file())[:200],
    }


def build_evidence() -> list[Evidence]:
    evidence = [
        Evidence(
            "FS-Net combines dual image encoders, RNN evidence accumulation, decision time output, and evidence noise.",
            "README",
            "README.md",
            "",
            "",
            "high",
        ),
        Evidence(
            "Main workflow includes contrastive pretraining, main training, representation analysis, and ablation studies.",
            "README",
            "README.md",
            "",
            "",
            "high",
        ),
        Evidence(
            "The with-errors training script uses Exp1_postpro.csv, includes error trials, and trains on ground-truth matchness labels.",
            "code",
            "2_scripts/1_train_with_errors.py",
            git_first_commit("2_scripts/1_train_with_errors.py")[0],
            "",
            "high",
        ),
        Evidence(
            "Ablation conditions are baseline, contrastive-learning only, noise only, and CL plus noise/full model.",
            "code",
            "2_scripts/3_ablation_study.py",
            git_first_commit("2_scripts/3_ablation_study.py")[0],
            "",
            "high",
        ),
        Evidence(
            "20-seed stability report states FS-Net achieved FSE in 19/20 seeds under fixed epoch-6 settings.",
            "report",
            ".sisyphus/notepads/20seeds-stability-final-report.md",
            "",
            "",
            "medium",
        ),
        Evidence(
            "Model comparison report identifies RT supervision as the major condition differentiating stable FSE from noise-only unsupervised runs.",
            "report",
            ".sisyphus/notepads/model-comparison-full-report.md",
            "",
            "",
            "medium",
        ),
        Evidence(
            "Representation comparison reports supervised RT training changes later ConvLSTM and decision-layer representations more than encoder representations.",
            "report",
            ".sisyphus/notepads/complete_comparison_report.md",
            "",
            "",
            "medium",
        ),
        Evidence(
            "Current repository search did not confirm WR2, G2 gate, age-specific t0, or lognormal execution modules as FS-Net mainline mechanisms.",
            "code search",
            "README.md; 2_scripts/*.py; logs/logs.md; .sisyphus/notepads/*.md",
            "",
            "",
            "medium",
        ),
        Evidence(
            "Logs document early failures: FSE was unstable, epsilon changes did not alter decision time, and ACC/RT trade-offs depended on training stage.",
            "log",
            "logs/logs.md",
            "",
            "",
            "medium",
        ),
    ]
    return evidence


def build_versions() -> pd.DataFrame:
    rows = [
        {
            "version_id": "V0",
            "model_name": "Pre-FS-Net / initial RT penalty prototype",
            "parent_version": "",
            "first_commit": "60cfb0a",
            "date": "",
            "main_code_files": "historical commits; drafts/fs-net_rl",
            "architecture_change": "Initial neural classifier with speed/RT penalty ideas.",
            "changed_component": "training objective; early RT objective",
            "previous_problem": "No project baseline existed for shape-symbol decision time modeling.",
            "theoretical_hypothesis": "Penalizing slow decisions may make network outputs resemble response times.",
            "expected_improvement": "Produce usable decision times without explicit cognitive accumulator structure.",
            "actual_improvement": "Established early direction but logs report unstable or weak fast-same behavior.",
            "new_failure": "RT mechanism not independently validated; FSE not stable.",
            "current_status": "historical baseline",
            "recommended_action": "retain as history only",
            "confidence": "medium",
            "evidence_source": "git log; logs/logs.md",
        },
        {
            "version_id": "V1",
            "model_name": "RL / RDM exploratory branch",
            "parent_version": "V0",
            "first_commit": "7295409",
            "date": "",
            "main_code_files": "drafts/fs-net_rl",
            "architecture_change": "Explored reinforcement-learning and RDM-style decision modeling.",
            "changed_component": "training objective; task framing",
            "previous_problem": "Supervised speed penalties did not give a robust mechanism for RT distributions.",
            "theoretical_hypothesis": "Reward-driven decision learning might produce more natural decision timing.",
            "expected_improvement": "More generative decision dynamics and better RT variability.",
            "actual_improvement": "Repository notes indicate RL remained poor and lacked distributional results.",
            "new_failure": "No comparable full behavioral benchmark found.",
            "current_status": "abandoned exploration",
            "recommended_action": "reject as paper mainline; cite as failed attempt if useful",
            "confidence": "medium",
            "evidence_source": "git log commits 7295409/4236039; logs/logs.md",
        },
        {
            "version_id": "V2",
            "model_name": "RTify-style differentiable accumulator",
            "parent_version": "V0",
            "first_commit": "3cd1d37",
            "date": "",
            "main_code_files": "2_scripts/1_train.py",
            "architecture_change": "Dual CNN encoder feeds ConvLSTM evidence accumulator with differentiable threshold crossing.",
            "changed_component": "evidence representation; accumulation dynamics; stopping rule",
            "previous_problem": "Simple RT penalties did not define a clear decision process.",
            "theoretical_hypothesis": "A recurrent evidence accumulator can map visual evidence to choice and decision time.",
            "expected_improvement": "Jointly predict labels and model-like RT while preserving a mechanistic pathway.",
            "actual_improvement": "Became the main architecture used in later training and ablation scripts.",
            "new_failure": "Discrete 20-step decision times and learned evidence may limit human-like RT distribution shape.",
            "current_status": "main architecture family",
            "recommended_action": "retain and test generative capacity directly",
            "confidence": "high",
            "evidence_source": "2_scripts/1_train.py; README.md",
        },
        {
            "version_id": "V3",
            "model_name": "FS-Net with contrastive encoder pretraining",
            "parent_version": "V2",
            "first_commit": git_first_commit("2_scripts/0_pretrain_contrastive.py")[0],
            "date": git_first_commit("2_scripts/0_pretrain_contrastive.py")[1],
            "main_code_files": "2_scripts/0_pretrain_contrastive.py; 2_scripts/1_train.py",
            "architecture_change": "Pretrain dual encoders so match pairs are close and mismatch pairs are separated.",
            "changed_component": "evidence representation",
            "previous_problem": "End-to-end training from scratch was less stable and representations were weak.",
            "theoretical_hypothesis": "Better visual relational representations should stabilize later evidence accumulation.",
            "expected_improvement": "Improve accuracy, convergence, and FSE stability.",
            "actual_improvement": "20-seed comparison suggests CL improves stability modestly but is not the main FSE driver.",
            "new_failure": "CL does not by itself establish RT-generation mechanism.",
            "current_status": "useful component",
            "recommended_action": "retain for stability; do not overclaim as cognitive mechanism",
            "confidence": "high",
            "evidence_source": "README.md; model-comparison-full-report.md",
        },
        {
            "version_id": "V4",
            "model_name": "FS-Net with evidence noise",
            "parent_version": "V2/V3",
            "first_commit": git_first_commit("2_scripts/1_train.py")[0],
            "date": git_first_commit("2_scripts/1_train.py")[1],
            "main_code_files": "2_scripts/1_train.py; 2_scripts/3_ablation_study.py",
            "architecture_change": "Add dropout/Gaussian noise to input features or evidence trajectory.",
            "changed_component": "accumulation dynamics; trial-to-trial variability",
            "previous_problem": "Deterministic accumulator outputs were too rigid and FSE was unstable.",
            "theoretical_hypothesis": "Noisy evidence accumulation can approximate variability in human decision making.",
            "expected_improvement": "Increase RT variability and allow a stable match/mismatch decision-time difference.",
            "actual_improvement": "Noise plus RT supervision produced stable FSE in formal comparisons; noise without RT supervision did not.",
            "new_failure": "Noise may add variability without proving a DDM-like first-passage process.",
            "current_status": "retain as ablation-critical component",
            "recommended_action": "retain, but test separately with controlled evidence",
            "confidence": "high",
            "evidence_source": "3_results/3_ablation; .sisyphus/notepads/model-comparison-full-report.md",
        },
        {
            "version_id": "V5",
            "model_name": "RT-supervised FS-Net",
            "parent_version": "V4",
            "first_commit": "3adf485",
            "date": "",
            "main_code_files": "2_scripts/1_train.py; 2_scripts/3_ablation_study.py",
            "architecture_change": "Train with label loss plus human RT MSE and speed penalty.",
            "changed_component": "loss function; stopping behavior",
            "previous_problem": "Unsupervised decision times did not align with human RT patterns.",
            "theoretical_hypothesis": "RT labels can shape recurrent evidence dynamics into behaviorally meaningful timing.",
            "expected_improvement": "Increase fast-same effect, RT correlation, and human-scale timing alignment.",
            "actual_improvement": "Reports identify RT supervision as necessary for stable FSE; supervised models show non-saturated evidence dynamics.",
            "new_failure": "Mechanism may be supervised fitting rather than emergent cognitive explanation.",
            "current_status": "current strongest behavioral configuration",
            "recommended_action": "retain, but separate explanatory mechanism from supervised compensation",
            "confidence": "high",
            "evidence_source": "complete_comparison_report.md; model-comparison-full-report.md",
        },
        {
            "version_id": "V6",
            "model_name": "With-errors training variant",
            "parent_version": "V5",
            "first_commit": git_first_commit("2_scripts/1_train_with_errors.py")[0],
            "date": git_first_commit("2_scripts/1_train_with_errors.py")[1],
            "main_code_files": "2_scripts/1_train_with_errors.py",
            "architecture_change": "Use Exp1_postpro.csv including human error trials while training labels from ground truth matchness.",
            "changed_component": "training data; label policy",
            "previous_problem": "Correct-only training excludes human errors and may bias RT distribution.",
            "theoretical_hypothesis": "Including error-trial stimuli can expose model to the full behavioral dataset.",
            "expected_improvement": "Better coverage of observed RT and error contexts.",
            "actual_improvement": "Script support exists, but repository evidence does not yet establish superior unified benchmark results.",
            "new_failure": "Using ground-truth labels means human error responses are not directly modeled as errors.",
            "current_status": "current extension; evidence incomplete",
            "recommended_action": "revise/evaluate with explicit error-pattern metrics",
            "confidence": "high for code, medium for effect",
            "evidence_source": "2_scripts/1_train_with_errors.py",
        },
        {
            "version_id": "V7",
            "model_name": "20-seed stability / selected full FS-Net",
            "parent_version": "V5",
            "first_commit": "",
            "date": "2026-02-21",
            "main_code_files": "2_scripts/1_train.py; 3_results/3_ablation; .sisyphus/pending-deletion/results/results_20seeds_stability",
            "architecture_change": "Fixed epoch and seed-grid evaluation around CL+noise+RT configuration.",
            "changed_component": "evaluation protocol; run selection",
            "previous_problem": "Single runs could not prove FSE stability.",
            "theoretical_hypothesis": "If mechanism is robust, FSE direction should recur across random seeds.",
            "expected_improvement": "Stable aggregate evidence for FSE.",
            "actual_improvement": "Reported 19/20 seeds with FSE and mean effect about 36 ms.",
            "new_failure": "Stability of mean effect does not prove full RT shape, fast errors, or DDM-like generativity.",
            "current_status": "best current evidence package",
            "recommended_action": "retain as main benchmark, then run decisive generative tests",
            "confidence": "medium-high",
            "evidence_source": ".sisyphus/notepads/20seeds-stability-final-report.md; 3_results/3_ablation",
        },
    ]
    return pd.DataFrame(rows)


def build_runs(versions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    final_files = [
        REPO / "3_results/3_ablation/noise_only_20seeds/final_results.csv",
        REPO / "3_results/3_ablation/noise_only_unsupervised_20seeds/final_results.csv",
    ]
    for f in final_files:
        if not f.exists():
            continue
        df = pd.read_csv(f)
        version = "V4/V5" if "unsupervised" not in str(f) else "V4"
        for _, row in df.iterrows():
            rows.append(
                {
                    "run_id": f"{f.parent.name}_seed_{int(row.get('seed', -1))}",
                    "version_id": version,
                    "age_group": "not modeled",
                    "subject_scope": "aggregate test set",
                    "seed": int(row.get("seed", -1)),
                    "hyperparameters": "see parent directory and scripts; evidence_mask_p=0.3 where reported",
                    "checkpoint": "",
                    "data_split": "human train/test data from repository",
                    "result_directory": rel(f.parent),
                    "training_status": "completed",
                    "notes": f"effect={row.get('effect', '')}; fse={row.get('fse', '')}",
                }
            )

    stability_root = REPO / ".sisyphus/pending-deletion/results/results_20seeds_stability"
    if stability_root.exists():
        for seed_dir in sorted(stability_root.glob("seed_*"))[:80]:
            if not seed_dir.is_dir():
                continue
            seed = seed_dir.name.replace("seed_", "")
            sigs = sorted(seed_dir.glob("*_significance.csv"))
            rows.append(
                {
                    "run_id": f"stability_seed_{seed}",
                    "version_id": "V7",
                    "age_group": "not modeled",
                    "subject_scope": "aggregate test set",
                    "seed": seed,
                    "hyperparameters": "epochs=6, batch_size=16, lr=0.001, evidence_std=0.1, mask=0.3, speed=0.02, RT supervision",
                    "checkpoint": "; ".join(rel(p) for p in sorted(seed_dir.glob("*BEST*.pth"))[:3]),
                    "data_split": "repository train/test split",
                    "result_directory": rel(seed_dir),
                    "training_status": "completed",
                    "notes": f"{len(sigs)} significance files found",
                }
            )

    if not rows:
        rows.append(
            {
                "run_id": "no_structured_runs_found",
                "version_id": "",
                "age_group": "",
                "subject_scope": "",
                "seed": "",
                "hyperparameters": "",
                "checkpoint": "",
                "data_split": "",
                "result_directory": "",
                "training_status": "unresolved",
                "notes": "No parseable run files were found.",
            }
        )
    return pd.DataFrame(rows)


def _skew(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan")
    sd = x.std(ddof=0)
    if sd == 0:
        return 0.0
    return float(np.mean(((x - x.mean()) / sd) ** 3))


def _ks(x: np.ndarray, y: np.ndarray) -> float:
    x = np.sort(x[np.isfinite(x)])
    y = np.sort(y[np.isfinite(y)])
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    vals = np.sort(np.unique(np.concatenate([x, y])))
    fx = np.searchsorted(x, vals, side="right") / len(x)
    fy = np.searchsorted(y, vals, side="right") / len(y)
    return float(np.max(np.abs(fx - fy)))


def _wasserstein_1d(x: np.ndarray, y: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    q = np.linspace(0, 1, 101)
    return float(np.mean(np.abs(np.quantile(x, q) - np.quantile(y, q))))


def _js_divergence(x: np.ndarray, y: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    if lo == hi:
        return 0.0
    bins = np.linspace(lo, hi, 31)
    px, _ = np.histogram(x, bins=bins, density=False)
    py, _ = np.histogram(y, bins=bins, density=False)
    px = px.astype(float) + 1e-12
    py = py.astype(float) + 1e-12
    px /= px.sum()
    py /= py.sum()
    m = 0.5 * (px + py)
    klx = np.sum(px * np.log2(px / m))
    kly = np.sum(py * np.log2(py / m))
    return float(0.5 * (klx + kly))


def _quantile_rmse(x: np.ndarray, y: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    q = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    return float(np.sqrt(np.mean((np.quantile(x, q) - np.quantile(y, q)) ** 2)))


def metrics_for_array(values: np.ndarray) -> dict[str, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {}
    return {
        "n": len(values),
        "mean_rt": float(np.mean(values)),
        "median_rt": float(np.median(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "skewness": _skew(values),
        "q10": float(np.quantile(values, 0.1)),
        "q30": float(np.quantile(values, 0.3)),
        "q50": float(np.quantile(values, 0.5)),
        "q70": float(np.quantile(values, 0.7)),
        "q90": float(np.quantile(values, 0.9)),
        "lower_tail_p": float(np.mean(values <= np.quantile(values, 0.1))),
        "upper_tail_p": float(np.mean(values >= np.quantile(values, 0.9))),
    }


def parse_decision_times(path: Path) -> list[dict[str, object]]:
    out_rows: list[dict[str, object]] = []
    try:
        df = pd.read_csv(path)
    except Exception:
        return out_rows
    if "condition" not in df.columns:
        return out_rows

    model_col = "model_decision_time_ms" if "model_decision_time_ms" in df.columns else "model_decision_time_normalized"
    human_col = "human_rt_ms" if "human_rt_ms" in df.columns else "human_rt_normalized"
    scale = "ms" if model_col.endswith("_ms") else "normalized"
    run_id = path.name.replace("_decision_times.csv", "")
    version = "V7" if "results_20seeds_stability" in str(path) else "V5"
    if "rtify_unsupervised" in str(path):
        version = "V4"
    elif "noise_only" in str(path):
        version = "V4/V5"

    for source, col in [("model", model_col), ("human", human_col)]:
        for condition, g in df.groupby("condition"):
            vals = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
            m = metrics_for_array(vals)
            if not m:
                continue
            acc = float(pd.to_numeric(df["correct"], errors="coerce").mean()) if "correct" in df.columns and source == "model" else ""
            out_rows.append(
                {
                    "version_run": run_id,
                    "version_id": version,
                    "condition": condition,
                    "age_group": "not modeled",
                    "human_model": source,
                    "accuracy": acc,
                    "error_rate": (1.0 - acc) if isinstance(acc, float) else "",
                    "correct_rt": "",
                    "error_rt": "",
                    "fast_error_rate": "",
                    "congruency_effect": "",
                    "distribution_distance": "",
                    "scale": scale,
                    "source_file": rel(path),
                    **m,
                }
            )

    for condition, g in df.groupby("condition"):
        if model_col in g and human_col in g:
            mx = pd.to_numeric(g[model_col], errors="coerce").to_numpy(dtype=float)
            hx = pd.to_numeric(g[human_col], errors="coerce").to_numpy(dtype=float)
            distances = {
                "wasserstein": _wasserstein_1d(mx, hx),
                "ks": _ks(mx, hx),
                "js": _js_divergence(mx, hx),
                "quantile_rmse": _quantile_rmse(mx, hx),
            }
            out_rows.append(
                {
                    "version_run": run_id,
                    "version_id": version,
                    "condition": condition,
                    "age_group": "not modeled",
                    "human_model": "model_vs_human",
                    "accuracy": "",
                    "error_rate": "",
                    "mean_rt": "",
                    "median_rt": "",
                    "mode_peak_rt": "",
                    "sd": "",
                    "skewness": "",
                    "q10": "",
                    "q30": "",
                    "q50": "",
                    "q70": "",
                    "q90": "",
                    "correct_rt": "",
                    "error_rt": "",
                    "fast_error_rate": "",
                    "congruency_effect": "",
                    "distribution_distance": json.dumps(distances, ensure_ascii=False),
                    "scale": scale,
                    "source_file": rel(path),
                }
            )
    return out_rows


def build_metrics() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    decision_files = []
    for root in [REPO / "3_results", REPO / ".sisyphus/pending-deletion/results"]:
        if root.exists():
            decision_files.extend(root.rglob("*decision_times.csv"))
    for path in sorted(decision_files)[:500]:
        rows.extend(parse_decision_times(path))

    for f in [
        REPO / "3_results/3_ablation/noise_only_20seeds/final_results.csv",
        REPO / "3_results/3_ablation/noise_only_unsupervised_20seeds/final_results.csv",
    ]:
        if f.exists():
            df = pd.read_csv(f)
            source = f.parent.name
            for _, r in df.iterrows():
                rows.append(
                    {
                        "version_run": f"{source}_seed_{int(r.get('seed', -1))}",
                        "version_id": "V4/V5" if "unsupervised" not in source else "V4",
                        "condition": "match_vs_mismatch",
                        "age_group": "not modeled",
                        "human_model": "model",
                        "accuracy": "",
                        "error_rate": "",
                        "mean_rt": "",
                        "median_rt": "",
                        "mode_peak_rt": "",
                        "sd": "",
                        "skewness": "",
                        "q10": "",
                        "q30": "",
                        "q50": "",
                        "q70": "",
                        "q90": "",
                        "correct_rt": "",
                        "error_rt": "",
                        "fast_error_rate": "",
                        "congruency_effect": float(r.get("effect", np.nan)),
                        "distribution_distance": "",
                        "scale": "ms",
                        "source_file": rel(f),
                        "cohens_d": float(r.get("cohens_d", np.nan)),
                        "p_value": float(r.get("pval", np.nan)),
                        "fse": bool(r.get("fse", False)),
                    }
                )

    if not rows:
        rows.append({"version_run": "no_metrics_found", "source_file": ""})
    return pd.DataFrame(rows)


def build_evidence_map(evidence: list[Evidence]) -> pd.DataFrame:
    rows = []
    for e in evidence:
        rows.append(
            {
                "conclusion": e.claim,
                "code file": e.source_path if e.source_type == "code" else "",
                "config": "",
                "commit": e.commit,
                "result file": e.source_path if e.source_type in {"report", "log"} else "",
                "figure": e.figure,
                "relevant line/function": "",
                "confidence": e.confidence,
            }
        )
    return pd.DataFrame(rows)


def build_unresolved() -> pd.DataFrame:
    rows = [
        {
            "unresolved issue": "Whether the with-errors training variant improves unified RT and error metrics.",
            "why unresolved": "Script exists but no complete formal benchmark was found in the first evidence pass.",
            "missing evidence": "Comparable decision_times/significance outputs for with-errors runs.",
            "impact": "Cannot claim this variant improves behavior fit.",
            "recommended clarification": "Evaluate with error-pattern metrics and compare against V5.",
        },
        {
            "unresolved issue": "Whether current accumulator can generate DDM-like first-passage RT in a controlled setting.",
            "why unresolved": "Existing results are task-trained; no controlled accumulator sanity test found.",
            "missing evidence": "Constant-evidence/noise tests and synthetic DDM recovery tests.",
            "impact": "Core generative-capacity claim remains unproven.",
            "recommended clarification": "Run the three decisive tests in next_experiments.md.",
        },
        {
            "unresolved issue": "WR2, G2 gate, age-specific t0, and lognormal execution-time mechanisms.",
            "why unresolved": "Initial repo search did not confirm these mechanisms in FS-Net mainline code.",
            "missing evidence": "Implementation files, commits, or result folders showing these modules.",
            "impact": "They should not be included in FS-Net genealogy without evidence.",
            "recommended clarification": "If these belong to another repo or branch, add path or commit hash.",
        },
        {
            "unresolved issue": "Young/old age-group fit.",
            "why unresolved": "FS-Net data and outputs inspected here do not expose a clear age-group modeling interface.",
            "missing evidence": "Age-group labels and model outputs grouped by age.",
            "impact": "Age-specific claims should be excluded from current overview.",
            "recommended clarification": "Provide age-coded datasets or branch if age modeling exists.",
        },
    ]
    return pd.DataFrame(rows)


def write_excel(versions: pd.DataFrame, runs: pd.DataFrame, metrics: pd.DataFrame, evidence_map: pd.DataFrame, unresolved: pd.DataFrame) -> None:
    path = OUT / "model_registry.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        versions.to_excel(writer, index=False, sheet_name="Versions")
        runs.to_excel(writer, index=False, sheet_name="Runs")
        metrics.to_excel(writer, index=False, sheet_name="Metrics")
        evidence_map.to_excel(writer, index=False, sheet_name="Evidence Map")
        unresolved.to_excel(writer, index=False, sheet_name="Unresolved")

    wb = load_workbook(path)
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="2F4858")
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        for col in range(1, ws.max_column + 1):
            letter = get_column_letter(col)
            max_len = 12
            for cell in ws[letter][: min(ws.max_row, 100)]:
                val = "" if cell.value is None else str(cell.value)
                max_len = max(max_len, min(60, len(val) + 2))
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            ws.column_dimensions[letter].width = max_len
    wb.save(path)


def draw_genealogy_png() -> None:
    img = Image.new("RGB", (1800, 1100), "white")
    d = ImageDraw.Draw(img)
    try:
        title_font = ImageFont.truetype("Arial.ttf", 44)
        font = ImageFont.truetype("Arial.ttf", 26)
        small = ImageFont.truetype("Arial.ttf", 20)
    except Exception:
        title_font = font = small = ImageFont.load_default()

    d.text((70, 48), "FS-Net model genealogy", fill="#17202A", font=title_font)
    nodes = {
        "V0": (120, 160, "V0 Initial RT penalty\nProblem: no timing mechanism"),
        "V1": (120, 360, "V1 RL/RDM exploration\nResult: poor distribution evidence"),
        "V2": (560, 160, "V2 RTify accumulator\nConvLSTM + threshold"),
        "V3": (1010, 70, "V3 Contrastive encoder\nRepresentation stability"),
        "V4": (1010, 255, "V4 Evidence noise\nAdds trial variability"),
        "V5": (1010, 440, "V5 RT supervision\nMain driver of stable FSE"),
        "V6": (1410, 350, "V6 With-errors training\nEvidence still incomplete"),
        "V7": (1410, 590, "V7 20-seed stability\nBest current evidence"),
    }
    edges = [
        ("V0", "V1", "test reward-driven timing"),
        ("V0", "V2", "need explicit accumulator"),
        ("V2", "V3", "stabilize representation"),
        ("V2", "V4", "add variability"),
        ("V4", "V5", "align timing to human RT"),
        ("V5", "V6", "include error-trial stimuli"),
        ("V5", "V7", "prove seed stability"),
        ("V3", "V5", "combine CL + noise + RT"),
    ]
    box_w, box_h = 330, 120
    for a, b, label in edges:
        ax, ay, _ = nodes[a]
        bx, by, _ = nodes[b]
        start = (ax + box_w, ay + box_h // 2)
        end = (bx, by + box_h // 2)
        d.line([start, end], fill="#6C7A89", width=4)
        ang = math.atan2(end[1] - start[1], end[0] - start[0])
        arrow = [
            end,
            (end[0] - 18 * math.cos(ang - 0.35), end[1] - 18 * math.sin(ang - 0.35)),
            (end[0] - 18 * math.cos(ang + 0.35), end[1] - 18 * math.sin(ang + 0.35)),
        ]
        d.polygon(arrow, fill="#6C7A89")
        # Edge reasons are preserved in the Mermaid source; the PNG keeps labels out of the node paths.

    colors_map = {
        "V0": "#F7DC6F",
        "V1": "#FADBD8",
        "V2": "#D6EAF8",
        "V3": "#D5F5E3",
        "V4": "#D1F2EB",
        "V5": "#ABEBC6",
        "V6": "#FCF3CF",
        "V7": "#A9CCE3",
    }
    for vid, (x, y, text) in nodes.items():
        d.rounded_rectangle([x, y, x + box_w, y + box_h], radius=18, fill=colors_map[vid], outline="#34495E", width=3)
        for i, line in enumerate(text.split("\n")):
            d.text((x + 18, y + 18 + i * 34), line, fill="#17202A", font=font if i == 0 else small)

    d.text(
        (70, 940),
        "Interpretation: current strongest evidence is V5/V7. V6 is code-complete but not yet proven superior. WR2/G2/gate/age-specific/lognormal modules were not confirmed in this repo.",
        fill="#17202A",
        font=small,
    )
    img.save(FIG / "model_genealogy.png")
    img.save(OUT / "model_genealogy.png")


def write_genealogy_files() -> None:
    mmd = """flowchart LR
    V0["V0 Initial RT penalty prototype"] -->|"need explicit accumulator"| V2["V2 RTify-style accumulator"]
    V0 -->|"test reward-driven timing"| V1["V1 RL/RDM exploration"]
    V2 -->|"stabilize representation"| V3["V3 Contrastive encoder"]
    V2 -->|"add trial variability"| V4["V4 Evidence noise"]
    V3 -->|"combine representation with RT loss"| V5["V5 RT-supervised FS-Net"]
    V4 -->|"align timing to human RT"| V5
    V5 -->|"include error-trial stimuli"| V6["V6 With-errors training"]
    V5 -->|"prove seed stability"| V7["V7 20-seed stability"]
"""
    (OUT / "model_genealogy.mmd").write_text(mmd, encoding="utf-8")
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="780" viewBox="0 0 1600 780">
<rect width="1600" height="780" fill="white"/>
<style>.t{font:700 26px Arial}.s{font:18px Arial;fill:#334}.e{font:16px Arial;fill:#667}.b{stroke:#34495E;stroke-width:3;rx:14}.l{stroke:#7f8c8d;stroke-width:4;fill:none;marker-end:url(#a)}</style>
<defs><marker id="a" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#7f8c8d"/></marker></defs>
<text x="60" y="55" class="t">FS-Net model genealogy</text>
<g>
<rect x="80" y="110" width="280" height="85" fill="#F7DC6F" class="b"/><text x="100" y="145" class="t">V0 Initial RT penalty</text><text x="100" y="176" class="s">Early timing objective</text>
<rect x="80" y="300" width="280" height="85" fill="#FADBD8" class="b"/><text x="100" y="335" class="t">V1 RL/RDM</text><text x="100" y="366" class="s">Rejected as mainline</text>
<rect x="470" y="110" width="310" height="85" fill="#D6EAF8" class="b"/><text x="490" y="145" class="t">V2 RTify accumulator</text><text x="490" y="176" class="s">ConvLSTM + threshold</text>
<rect x="890" y="35" width="310" height="85" fill="#D5F5E3" class="b"/><text x="910" y="70" class="t">V3 Contrastive encoder</text><text x="910" y="101" class="s">Representation stability</text>
<rect x="890" y="180" width="310" height="85" fill="#D1F2EB" class="b"/><text x="910" y="215" class="t">V4 Evidence noise</text><text x="910" y="246" class="s">Trial variability</text>
<rect x="890" y="330" width="310" height="85" fill="#ABEBC6" class="b"/><text x="910" y="365" class="t">V5 RT supervision</text><text x="910" y="396" class="s">Stable FSE driver</text>
<rect x="1290" y="250" width="250" height="85" fill="#FCF3CF" class="b"/><text x="1310" y="285" class="t">V6 With errors</text><text x="1310" y="316" class="s">Needs benchmark</text>
<rect x="1290" y="455" width="250" height="85" fill="#A9CCE3" class="b"/><text x="1310" y="490" class="t">V7 Stability</text><text x="1310" y="521" class="s">19/20 seeds FSE</text>
<path d="M360 153 L470 153" class="l"/><text x="375" y="136" class="e">explicit accumulator</text>
<path d="M220 195 L220 300" class="l"/><text x="235" y="255" class="e">RL timing test</text>
<path d="M780 153 L890 78" class="l"/><text x="790" y="95" class="e">representation</text>
<path d="M780 153 L890 223" class="l"/><text x="790" y="205" class="e">variability</text>
<path d="M1045 265 L1045 330" class="l"/><text x="1060" y="305" class="e">RT loss</text>
<path d="M1045 120 L1045 330" class="l"/><text x="1060" y="150" class="e">combine</text>
<path d="M1200 373 L1290 293" class="l"/><text x="1215" y="320" class="e">error trials</text>
<path d="M1200 373 L1290 498" class="l"/><text x="1215" y="455" class="e">seed stability</text>
</g>
<text x="60" y="715" class="s">Unconfirmed in this repository: WR2, G2 gate, age-specific t0, lognormal execution-time variation.</text>
</svg>
"""
    (OUT / "model_genealogy.svg").write_text(svg, encoding="utf-8")
    draw_genealogy_png()


def draw_benchmark_png(metrics: pd.DataFrame) -> None:
    source_rows = metrics[(metrics.get("condition") == "match_vs_mismatch") & metrics.get("cohens_d").notna()] if "cohens_d" in metrics else pd.DataFrame()
    if source_rows.empty:
        return
    groups = []
    for version, g in source_rows.groupby("version_id"):
        groups.append(
            {
                "version": version,
                "n": len(g),
                "fse_rate": float(pd.Series(g["fse"]).astype(bool).mean()),
                "mean_effect": float(pd.to_numeric(g["congruency_effect"], errors="coerce").mean()),
                "mean_d": float(pd.to_numeric(g["cohens_d"], errors="coerce").mean()),
            }
        )
    img = Image.new("RGB", (1300, 760), "white")
    d = ImageDraw.Draw(img)
    try:
        title_font = ImageFont.truetype("Arial.ttf", 42)
        font = ImageFont.truetype("Arial.ttf", 24)
        small = ImageFont.truetype("Arial.ttf", 18)
    except Exception:
        title_font = font = small = ImageFont.load_default()
    d.text((60, 40), "Unified existing-results benchmark", fill="#17202A", font=title_font)
    d.text((60, 95), "Formal CSV results parsed from existing ablation/stability files; no retraining.", fill="#566573", font=small)
    x0, y0, w, h = 120, 180, 950, 360
    d.line([(x0, y0 + h), (x0 + w, y0 + h)], fill="#34495E", width=3)
    d.line([(x0, y0), (x0, y0 + h)], fill="#34495E", width=3)
    bar_w = 120
    gap = 90
    colors_seq = ["#2E86AB", "#A23B72", "#F18F01", "#3B945E"]
    for i, item in enumerate(groups):
        x = x0 + 90 + i * (bar_w + gap)
        bh = int(h * item["fse_rate"])
        d.rectangle([x, y0 + h - bh, x + bar_w, y0 + h], fill=colors_seq[i % len(colors_seq)])
        d.text((x + 10, y0 + h - bh - 34), f"{item['fse_rate']*100:.0f}%", fill="#17202A", font=font)
        d.text((x - 12, y0 + h + 18), item["version"], fill="#17202A", font=font)
        d.text((x - 35, y0 + h + 50), f"n={item['n']}", fill="#566573", font=small)
        d.text((x - 35, y0 + h + 78), f"effect={item['mean_effect']:.1f} ms", fill="#566573", font=small)
    for p in [0, 0.25, 0.5, 0.75, 1.0]:
        y = y0 + h - int(h * p)
        d.line([(x0 - 8, y), (x0, y)], fill="#34495E", width=2)
        d.text((x0 - 70, y - 10), f"{int(p*100)}%", fill="#34495E", font=small)
    d.text((120, 140), "FSE rate", fill="#17202A", font=font)
    d.text((60, 650), "Interpretation: RT-supervised/noise configurations produce stable FSE; unsupervised noise does not.", fill="#17202A", font=font)
    img.save(FIG / "unified_benchmark.png")


def report_markdown(versions: pd.DataFrame, runs: pd.DataFrame, metrics: pd.DataFrame, evidence: list[Evidence]) -> str:
    n_versions = len(versions)
    n_runs = len(runs)
    formal = metrics[(metrics.get("condition") == "match_vs_mismatch") & metrics.get("cohens_d").notna()] if "cohens_d" in metrics else pd.DataFrame()
    fse_summary = ""
    if not formal.empty:
        parts = []
        for version, g in formal.groupby("version_id"):
            parts.append(
                f"- {version}: FSE rate {pd.Series(g['fse']).astype(bool).mean()*100:.1f}%, "
                f"mean effect {pd.to_numeric(g['congruency_effect'], errors='coerce').mean():.2f} ms, "
                f"mean Cohen's d {pd.to_numeric(g['cohens_d'], errors='coerce').mean():.2f}."
            )
        fse_summary = "\n".join(parts)

    cards = []
    for _, row in versions.iterrows():
        cards.append(
            f"""### {row['version_id']} - {row['model_name']}

- Parent model: {row['parent_version'] or 'none'}
- Core modification: {row['architecture_change']}
- Problem being addressed: {row['previous_problem']}
- Cognitive/computational rationale: {row['theoretical_hypothesis']}
- Actual result: {row['actual_improvement']}
- Remaining failure: {row['new_failure']}
- Verdict: {row['recommended_action']}
- Evidence: {row['evidence_source']}
"""
        )

    md = f"""# FS-Net Model Overview Report

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 1. Executive Summary

This overview identifies **{n_versions} substantive model versions** and **{n_runs} structured runs** from the existing repository evidence. The current strongest FS-Net line evolved from early RT-penalty prototypes into an RTify-style recurrent accumulator, then added contrastive pretraining, evidence noise, RT supervision, and finally seed-stability evaluation. The with-errors script is a current extension, but available evidence is not yet sufficient to claim it improves the full behavior fit.

The three most consequential modifications are:

1. **RTify-style evidence accumulation**: created an explicit path from visual input to decision time.
2. **RT supervision with speed pressure**: made stable fast-same effects possible, but also risks being supervised compensation rather than emergent mechanism.
3. **Evidence noise plus seed-stability evaluation**: showed the effect is not just a single lucky run, while still leaving full RT-shape generation unresolved.

Main judgment: FS-Net currently explains the **direction and stability of the fast-same effect** better than it explains the full human RT distribution. The likely bottleneck is not only visual evidence representation; it is the combination of **accumulation dynamics and stopping rule**, especially whether the accumulator can generate DDM-like right-skewed first-passage-time distributions without post-hoc correction.

## 2. Project Objective

From first principles, the model should approximate:

`P(choice, RT | stimulus, condition, subject/age)`

That means the target is not merely high classification accuracy or lower RT loss. A convincing cognitive model should jointly account for choice, error rate, match/mismatch differences, RT distribution shape, correct/error RT, fast errors, and subject or age differences when those labels are available.

## 3. Repository and Evidence Audit

Evidence sources inspected include:

- `README.md`, `readme.txt`, `0_protocol/README.md`
- `2_scripts/0_pretrain_contrastive.py`, `1_train.py`, `1_train_with_errors.py`, `2_representation_analysis.py`, `3_ablation_study.py`
- `3_results/3_ablation/*/final_results.csv`
- `4_figures/`
- `logs/logs.md`
- `.sisyphus/notepads/*.md`
- `.sisyphus/pending-deletion/results/**/decision_times.csv`
- Git history

Key limitation: the `.sisyphus/pending-deletion/` tree contains useful historical evidence, but it should be treated as lower confidence than formal `3_results/` outputs.

## 4. First-Principles Decomposition

### A. Evidence Representation

The dual encoder and contrastive pretraining address whether the model can represent shape-symbol similarity. Evidence indicates contrastive learning improves stability, but the strongest reports suggest it is **not sufficient** to generate FSE without RT supervision.

### B. Accumulation Dynamics

The ConvLSTM plus evidence network creates a time-indexed evidence trajectory. Supervised RT training appears to prevent trivial/saturated evidence dynamics. However, current evidence does not prove the accumulator can behave like a Wiener/DDM process under controlled input.

### C. Stopping Rule

The model uses threshold crossing over cumulative evidence, with a differentiable decision-time surrogate. This is mechanistically useful, but the 20-step discretization and learned evidence scale may limit human-like RT distribution shapes.

### D. Non-Decision and Execution Process

No confirmed mainline evidence was found for age-specific non-decision time, subject-specific motor execution, or lognormal execution-time variation. Observed RT mismatch should therefore not be hidden by execution-stage add-ons unless new evidence is introduced.

## 5. Model Genealogy

See `model_genealogy.mmd`, `model_genealogy.svg`, and `model_genealogy.png`.

```text
V0 Initial RT penalty prototype
├── V1 RL/RDM exploratory branch
└── V2 RTify-style accumulator
    ├── V3 Contrastive encoder
    └── V4 Evidence noise
        └── V5 RT-supervised FS-Net
            ├── V6 With-errors training
            └── V7 20-seed stability benchmark
```

## 6. Version-by-Version Review

{chr(10).join(cards)}

## 7. Unified Behavioral Evaluation

The generated registry contains all parseable metrics in `model_registry.xlsx`, sheet `Metrics`. Existing formal CSV summaries show:

{fse_summary or '- No formal summary rows were parseable.'}

Interpretation:

- Accuracy and FSE direction are not enough; the next evaluation must emphasize skewness, quantiles, lower/upper tails, correct/error RT, and model-human distribution distance.
- Existing evidence supports RT supervision as a practical driver of FSE.
- Existing evidence does not yet show whether this is an emergent cognitive mechanism or supervised fitting to observed RT.

## 8. Current With-Errors Training Script

`2_scripts/1_train_with_errors.py` is best understood as a **data-policy extension** of the main FS-Net training family. It:

- Reads `Exp1_postpro.csv`, which includes human error trials.
- Handles the newer `shape_en` and string `matchness` columns.
- Uses ground-truth match/mismatch labels for all trials.
- Does not directly train the model to reproduce human wrong responses as wrong responses.

Therefore, it may improve exposure to error-trial stimuli and RT contexts, but it does **not by itself** solve human error generation.

## 9. Choice-Fit Versus RT-Fit Trade-Offs

The project repeatedly shows a tension: configurations can achieve strong accuracy while producing weak, unstable, or mechanistically ambiguous RT effects. The most important distinction is:

- Choice improvements mostly come from representation and supervised classification.
- RT mean/effect improvements mostly come from RT supervision, speed penalty, and evidence noise.
- RT distribution-shape adequacy remains insufficiently proven.

## 10. DDM-Equivalence and Generative Capacity

Current evidence is insufficient to claim the accumulator can approximate:

`dx_t = v dt + sigma dW_t`

The model has a threshold-crossing form, but it still needs controlled sanity tests. Without them, stable FSE could reflect the supervised loss shaping outputs rather than a general first-passage-time process.

## 11. Main Failure Modes

1. **Generative capacity unresolved**: no controlled evidence that the accumulator independently produces right-skewed DDM-like RT.
2. **Error modeling incomplete**: with-errors training uses error-trial stimuli but ground-truth labels, so human mistakes are not fully modeled.
3. **Mechanism attribution risk**: RT supervision may be doing more explanatory work than the proposed cognitive mechanism.
4. **Age/subject claims unsupported here**: no confirmed age-specific or subject-specific module in the inspected FS-Net mainline.

## 12. Recommended Model Direction

### Priority 1 - Accumulator sanity test

Strip away visual encoding and train/test the accumulator on controlled constant evidence plus Gaussian noise. Success requires stronger evidence -> higher accuracy, shorter RT, right-skewed first-passage distributions, and sensible threshold/noise effects.

### Priority 2 - Synthetic DDM recovery

Generate known-parameter DDM data and ask the current model family to recover drift, boundary, non-decision time, starting point, and noise directionally. Failure localizes the architecture bottleneck.

### Priority 3 - Minimal module ablation

Add modules one by one: base accumulator, visual evidence, contrastive encoder, evidence noise, RT supervision, with-errors data. Evaluate with the same metric table rather than selecting by training loss.

## 13. Limitations and Unresolved Questions

See `model_registry.xlsx`, sheet `Unresolved`, and `next_experiments.md`.

## 14. Reproducibility Appendix

Generated files were created from existing repository evidence only. No training runs were launched and no original results were overwritten. Regeneration entrypoint: `overview/scripts/generate_fsnet_overview.py`.
"""
    return md


def write_pdf(md_text: str) -> None:
    pdf_path = OUT / "model_overview_report.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, rightMargin=1.6 * cm, leftMargin=1.6 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallMono", parent=styles["BodyText"], fontName="Courier", fontSize=7, leading=9))
    story = []
    for block in md_text.split("\n\n"):
        stripped = block.strip()
        if not stripped:
            continue
        if stripped.startswith("# "):
            story.append(Paragraph(stripped[2:], styles["Title"]))
        elif stripped.startswith("## "):
            story.append(Spacer(1, 8))
            story.append(Paragraph(stripped[3:], styles["Heading2"]))
        elif stripped.startswith("### "):
            story.append(Spacer(1, 5))
            story.append(Paragraph(stripped[4:], styles["Heading3"]))
        elif stripped.startswith("```"):
            continue
        elif stripped.startswith("- "):
            for line in stripped.splitlines():
                story.append(Paragraph(line.replace("&", "&amp;"), styles["BodyText"]))
        else:
            story.append(Paragraph(stripped.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), styles["BodyText"]))
        story.append(Spacer(1, 4))
    doc.build(story)


def next_experiments_text() -> str:
    return """# FS-Net Decisive Next Experiments

## Test 1 - Accumulator sanity test

Hypothesis: If the current accumulator is a valid decision-time generator, controlled drift and Gaussian noise should produce DDM-like qualitative effects.

Implementation: remove visual encoder, contrastive pretraining, with-errors data policy, and any task-specific feature extraction. Feed constant signed evidence streams with configurable drift, noise, threshold, and time step count.

Required data: synthetic evidence only.

Metrics: accuracy, mean RT, median RT, skewness, q10/q50/q90, correct/error RT, lower-tail and upper-tail probability, threshold/noise manipulation slopes.

Expected outcome: stronger evidence yields higher accuracy and shorter RT; higher threshold yields slower but more accurate decisions; moderate noise produces errors and right-skewed first-passage RT.

Possible interpretation: failure means the bottleneck is in accumulation/stopping, not visual representation.

Estimated cost: low; minutes on CPU/GPU.

Stop criterion: stop once each manipulation has at least 5 drift levels and stable qualitative slopes across 3 seeds.

## Test 2 - Fit synthetic DDM data

Hypothesis: A model with DDM-like capacity should recover directional effects of known drift, boundary, non-decision time, starting point, and noise.

Implementation: simulate DDM data using known parameter grids, then fit the current accumulator family to predict choice and RT. Compare recovered latent manipulations with ground truth.

Required data: synthetic DDM choices and RTs.

Metrics: parameter-direction recovery, RT quantile RMSE, KS distance, Wasserstein distance, accuracy, correct/error RT relationship.

Expected outcome: increasing drift shortens RT and improves accuracy; increasing boundary slows RT and improves accuracy; increasing non-decision time shifts RT without changing choice.

Possible interpretation: if RT shifts are recovered but skew is not, stopping/execution split is wrong. If choice is recovered but RT is not, accumulator timing is wrong.

Estimated cost: low to medium; no image encoder required.

Stop criterion: stop when all DDM manipulations have been tested on held-out synthetic parameter values.

## Test 3 - Module ablation

Hypothesis: Each module should make a specific, measurable contribution rather than merely improving training loss.

Implementation: compare base accumulator, visual evidence, contrastive encoder, evidence noise, RT supervision, and with-errors data policy under one unified evaluator.

Required data: existing Exp1/SPE datasets and existing checkpoints when available.

Metrics: choice accuracy, FSE effect, Cohen's d, RT skewness, quantiles, model-human KS/Wasserstein/JS distance, correct/error RT, fast-error rate.

Expected outcome: contrastive learning mainly improves representation and stability; RT supervision mainly shapes timing; noise contributes variability; with-errors training should improve error-context metrics if useful.

Possible interpretation: modules that only improve mean RT but worsen distribution distance should be retained as ablations, not paper mainline mechanisms.

Estimated cost: medium if existing checkpoints are reused; avoid broad hyperparameter search.

Stop criterion: stop after one matched configuration per module plus 3 seeds for stability.
"""


def write_readme(inventory: dict[str, object]) -> None:
    text = f"""# FS-Net Overview Outputs

This folder contains a traceable overview of the FS-Net model project.

## Files

- `model_registry.xlsx`: model versions, runs, unified metrics, evidence map, and unresolved issues.
- `model_genealogy.mmd`: Mermaid source for the model genealogy.
- `model_genealogy.svg` and `model_genealogy.png`: visual model genealogy.
- `model_overview_report.md`: full overview report.
- `model_overview_report.pdf`: PDF export of the report.
- `next_experiments.md`: decisive next experiments.
- `evidence_manifest.csv`: source map for key claims.
- `figures/`: generated overview figures.
- `scripts/`: regeneration scripts.

## How This Was Generated

The overview was generated from existing repository evidence only. No model was retrained, no checkpoint was overwritten, and no historical result file was modified.

Repository scanned: `/Users/siyu/Documents/GitHub/fs-net`

Approximate inventory: {inventory.get('n_files')} files. Most common extensions: `{inventory.get('counts')}`.

Regeneration entrypoint:

```bash
python overview/scripts/generate_fsnet_overview.py
```

## Important Caveats

- `.sisyphus/pending-deletion/` evidence is treated as historical/lower confidence.
- WR2, G2 gate, age-specific t0, and lognormal execution modules were not confirmed in the inspected FS-Net mainline.
- The with-errors training script exists and is documented, but still needs a matched benchmark before claiming improvement.
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def write_slide_outline() -> None:
    text = """# FS-Net Model Overview Slides Outline

1. FS-Net must explain full behavior, not only average RT.
2. The modeling problem separates into evidence, accumulation, stopping, and execution.
3. The shared backbone is a dual encoder feeding a recurrent evidence accumulator.
4. The project evolved from RT penalties to RTify-style accumulation and supervised FS-Net.
5. Early RT/RL attempts exposed the need for an explicit decision-time mechanism.
6. Contrastive learning helped representation stability but did not explain timing alone.
7. Evidence noise and RT supervision made FSE stable, but mechanism attribution remains cautious.
8. Unified benchmark: supervised/noisy variants beat unsupervised noise on FSE stability.
9. Current with-errors training broadens data exposure but does not yet model human wrong responses directly.
10. The main failure is unresolved RT distribution generation, especially DDM-like first-passage behavior.
11. More tuning is lower value than testing accumulator capacity directly.
12. The next step is a three-test program: sanity test, synthetic DDM recovery, matched ablation.
13. Recommended paper line: keep FS-Net as a supervised cognitive-modeling scaffold, not yet a complete generative RT model.
14. Immediate action plan: build the controlled evaluator, benchmark existing checkpoints, then decide architecture changes.
"""
    (OUT / "model_overview_slides_outline.md").write_text(text, encoding="utf-8")


def write_manifest(evidence: list[Evidence]) -> None:
    with (OUT / "evidence_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["claim", "source type", "source path", "commit", "figure", "confidence"])
        writer.writeheader()
        for e in evidence:
            writer.writerow(
                {
                    "claim": e.claim,
                    "source type": e.source_type,
                    "source path": e.source_path,
                    "commit": e.commit,
                    "figure": e.figure,
                    "confidence": e.confidence,
                }
            )


def write_scripts_copy() -> None:
    src = Path(__file__)
    dst = SCRIPTS / "generate_fsnet_overview.py"
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)


def main() -> None:
    ensure_dirs()
    inventory = gather_repo_inventory()
    evidence = build_evidence()
    versions = build_versions()
    runs = build_runs(versions)
    metrics = build_metrics()
    evidence_map = build_evidence_map(evidence)
    unresolved = build_unresolved()

    write_manifest(evidence)
    write_excel(versions, runs, metrics, evidence_map, unresolved)
    write_genealogy_files()
    draw_benchmark_png(metrics)
    md = report_markdown(versions, runs, metrics, evidence)
    (OUT / "model_overview_report.md").write_text(md, encoding="utf-8")
    write_pdf(md)
    (OUT / "next_experiments.md").write_text(next_experiments_text(), encoding="utf-8")
    write_readme(inventory)
    write_scripts_copy()

    # Compact machine-readable summary for final checks.
    formal = metrics[(metrics.get("condition") == "match_vs_mismatch") & metrics.get("cohens_d").notna()] if "cohens_d" in metrics else pd.DataFrame()
    summary = {
        "n_versions": int(len(versions)),
        "n_runs": int(len(runs)),
        "n_metrics_rows": int(len(metrics)),
        "formal_groups": [],
    }
    if not formal.empty:
        for version, g in formal.groupby("version_id"):
            summary["formal_groups"].append(
                {
                    "version_id": version,
                    "n": int(len(g)),
                    "fse_rate": float(pd.Series(g["fse"]).astype(bool).mean()),
                    "mean_effect": float(pd.to_numeric(g["congruency_effect"], errors="coerce").mean()),
                    "mean_cohens_d": float(pd.to_numeric(g["cohens_d"], errors="coerce").mean()),
                }
            )
    (OUT / "overview_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Generated overview at {OUT}")


if __name__ == "__main__":
    main()
