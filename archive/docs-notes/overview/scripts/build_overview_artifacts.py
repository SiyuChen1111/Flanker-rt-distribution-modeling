#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import zipfile
from pathlib import Path
from textwrap import dedent, wrap
from xml.sax.saxutils import escape

os.environ.setdefault("MPLCONFIGDIR", "/tmp/vam_overview_matplotlib_cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OVERVIEW = ROOT / "overview"
FIGURES = OVERVIEW / "figures"

REP_ROOT = ROOT / "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000"
FIT_DIR = REP_ROOT / "fitting"
BEST_DIR = REP_ROOT / "best_model_R5_combined_best"


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def ensure_dirs() -> None:
    OVERVIEW.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    (OVERVIEW / "scripts").mkdir(exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def get_git_commit_for_path(path: str) -> str:
    # Filled from local git history inspection, not from runtime shell calls.
    mapping = {
        "code/vam/vam/models.py": "9bc4926",
        "code/scripts/vgg_wongwang_lim.py": "9bc4926",
        "code/scripts/stage1_evidence_sampler.py": "525d2e5",
        "code/scripts/train_variational_ww_smoke.py": "836fc3e",
        "code/scripts/train_dmc_var_ww_smoke.py": "836fc3e",
        "code/scripts/run_representative_extreme_age_subset_fitting.py": "fff3465",
        "code/scripts/run_wr2_evidence_gate_and_execution_validation.py": "fff3465",
        "code/scripts/run_wr2_uncertainty_schedule_fine_search.py": "fff3465",
        "code/scripts/run_wr2_rt_variability_extension.py": "fff3465",
    }
    return mapping.get(path, "not uniquely resolved")


def version_rows() -> list[dict[str, str]]:
    rows = [
        {
            "version_id": "V00",
            "model_name": "Original VAM: CNN -> LBA with ELBO",
            "parent_version": "",
            "first_commit": "9bc4926",
            "date": "2026-04-09",
            "main_code_files": "code/vam/vam/models.py; code/vam/vam/lba.py; code/vam/vam/training.py",
            "architecture_change": "Baseline inherited visual accumulator model: images produce drift rates; LBA likelihood explains choice and RT.",
            "changed_component": "Evidence representation; accumulation/execution via LBA",
            "previous_problem": "Project needed a principled way to connect image evidence to P(choice, RT).",
            "theoretical_hypothesis": "A cognitive accumulator with image-computable drifts can explain both response and RT.",
            "expected_improvement": "Jointly fit choice, RT, and interpretable t0/boundary-like parameters.",
            "actual_improvement": "Provides the original probabilistic target and LBA reference implementation.",
            "new_failure": "Later project notes moved away from the original VAM path for flanker-specific fast-error mechanisms.",
            "current_status": "Historical reference",
            "recommended_action": "Retain as conceptual baseline and reproducibility anchor.",
            "confidence": "high",
            "evidence_source": "docs/project/REPRODUCE_VAM.md; code/vam/vam/models.py; code/vam/vam/lba.py",
        },
        {
            "version_id": "V01",
            "model_name": "Static VGG -> Wong-Wang baseline",
            "parent_version": "V00",
            "first_commit": "9bc4926",
            "date": "2026-04-09",
            "main_code_files": "code/scripts/vgg_wongwang_lim.py; docs/architecture/best_model_architecture_and_results.md",
            "architecture_change": "Replaced LBA readout with four-population Wong-Wang competition, threshold crossing, and soft-index RT readout.",
            "changed_component": "Accumulation dynamics; stopping/readout",
            "previous_problem": "A CNN drift model alone did not expose mechanistic recurrent competition.",
            "theoretical_hypothesis": "Neural population competition should preserve visual evidence and produce RT dynamics.",
            "expected_improvement": "Better RT mean/quantiles and a biologically interpretable decision layer.",
            "actual_improvement": "Earlier B3 result matched RT center/quantiles reasonably but made near-perfect choices and slow errors.",
            "new_failure": "Fast errors and human-like error rates were not recovered.",
            "current_status": "Retain as ablation",
            "recommended_action": "Use as the accumulator/readout baseline for all later mechanisms.",
            "confidence": "high",
            "evidence_source": "docs/architecture/best_model_architecture_and_results.md; code/scripts/vgg_wongwang_lim.py",
        },
        {
            "version_id": "V02",
            "model_name": "Variational evidence -> Wong-Wang",
            "parent_version": "V01",
            "first_commit": "836fc3e",
            "date": "2026-05-11",
            "main_code_files": "code/scripts/stage1_evidence_sampler.py; code/scripts/train_variational_ww_smoke.py",
            "architecture_change": "Stage-1 evidence becomes a time-varying stochastic sequence; WW receives resampled variational evidence.",
            "changed_component": "Evidence representation; accumulation input",
            "previous_problem": "Static evidence and GRU-style accumulator lost evidence quality and lacked stochastic trial variability.",
            "theoretical_hypothesis": "Stochastic evidence plus WW competition should support error variability and right-tailed RT.",
            "expected_improvement": "Recover evidence quality, right skew, and faster errors through noise-threshold interaction.",
            "actual_improvement": "Recovered evidence preservation and some positive skew; parameter scan later found delta-RT floor near zero.",
            "new_failure": "Pure symmetric noise did not robustly produce human fast-error direction.",
            "current_status": "Retain as ablation",
            "recommended_action": "Keep for testing evidence uncertainty, but do not treat as standalone explanation.",
            "confidence": "high",
            "evidence_source": "artifacts/results/rt_model_variational_ww_synthesis/var_ww_mechanism_memo.md",
        },
        {
            "version_id": "V03",
            "model_name": "DMC + variational evidence -> Wong-Wang",
            "parent_version": "V02",
            "first_commit": "836fc3e",
            "date": "2026-05-11",
            "main_code_files": "code/scripts/train_dmc_var_ww_smoke.py; artifacts/results/rt_model_dmc_var_ww/summary_smoke.md",
            "architecture_change": "Added DMC-like early conflict capture before WW, making flanker evidence directional in time.",
            "changed_component": "Evidence time course; accumulation input",
            "previous_problem": "Symmetric WW noise could not generate reliable fast errors.",
            "theoretical_hypothesis": "Human fast errors require early flanker-favored evidence followed by target recovery.",
            "expected_improvement": "Negative error-correct RT and sensible congruency gap.",
            "actual_improvement": "Smoke run produced right-skewed RT and negative error-correct RT, but RT-scale hard gates failed.",
            "new_failure": "Mean/median RT and lower-tail gates were not stable enough for scale-up.",
            "current_status": "Reject as final; retain as mechanism evidence",
            "recommended_action": "Use as evidence that directional early conflict matters; do not scale unchanged.",
            "confidence": "high",
            "evidence_source": "artifacts/results/rt_model_dmc_var_ww/summary_smoke.md",
        },
        {
            "version_id": "V04",
            "model_name": "Premature readout / time-gap stopping variants",
            "parent_version": "V03",
            "first_commit": "not uniquely resolved",
            "date": "2026-06 to 2026-07",
            "main_code_files": "code/scripts/run_premature_readout_evidence_schedule_optimization.py; code/scripts/vgg_wongwang_lim.py",
            "architecture_change": "Tested time-, gap-, urgency-, and stochastic readout rules to commit before evidence fully separates.",
            "changed_component": "Stopping rule; evidence-to-choice mapping",
            "previous_problem": "Stable attractor states made choices too deterministic and missed fast-error/CAF patterns.",
            "theoretical_hypothesis": "Premature commitment under small evidence gap should recover early errors.",
            "expected_improvement": "Better fast errors, CAF, and RT shape without changing VGG evidence.",
            "actual_improvement": "Some candidates improved parts of the pattern; best readout candidates still failed CAF or produced excessive conflict errors.",
            "new_failure": "Readout-only fixes can create too many conflict errors or wrong CAF direction.",
            "current_status": "Retain as diagnostic",
            "recommended_action": "Use to localize failures; avoid promoting readout-only correction.",
            "confidence": "high",
            "evidence_source": "artifacts/results/premature_readout_evidence_schedule_optimization/summaries/00_overall_summary.md",
        },
        {
            "version_id": "V05",
            "model_name": "Natural layer-to-time evidence",
            "parent_version": "V04",
            "first_commit": "not uniquely resolved",
            "date": "2026-06 to 2026-07",
            "main_code_files": "code/scripts/build_representative_extreme_age_vgg_cache.py; code/scripts/run_representative_extreme_age_subset_fitting.py",
            "architecture_change": "Mapped VGG conv3/conv4/conv5/pooled/final evidence onto a time sequence instead of using only final logits.",
            "changed_component": "Evidence representation",
            "previous_problem": "Static evidence did not naturally separate early flanker influence from later target recovery.",
            "theoretical_hypothesis": "Earlier visual layers carry earlier, more local/conflict-prone evidence; later layers support target recovery.",
            "expected_improvement": "More realistic evidence dynamics and interpretable target/flanker trajectories.",
            "actual_improvement": "Enabled representative subset mechanism diagnostics and target recovery analyses.",
            "new_failure": "Evidence dynamics alone did not solve choice/error and RT-tail mismatch.",
            "current_status": "Retain",
            "recommended_action": "Keep as current evidence backbone, but validate evidence direction and scale independently.",
            "confidence": "medium-high",
            "evidence_source": "docs/model_framework_summary.md; artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/best_model_R5_combined_best/summaries/current_model_training_architecture_testing_summary.md",
        },
        {
            "version_id": "V06",
            "model_name": "Readout-choice uncertainty: time + evidence-gap",
            "parent_version": "V05",
            "first_commit": "not uniquely resolved",
            "date": "2026-07",
            "main_code_files": "code/scripts/run_readout_choice_uncertainty_mechanism_comparison.py",
            "architecture_change": "Added uncertainty in the mapping from internal evidence state to final response, driven by early time and small winner gap.",
            "changed_component": "Evidence-to-choice mapping; stopping/readout",
            "previous_problem": "Deterministic readout generated no natural congruent errors once a channel led.",
            "theoretical_hypothesis": "Early low-gap decisions should be less reliable and can generate fast congruent errors.",
            "expected_improvement": "Recover low but nonzero congruent errors and fast-error signatures.",
            "actual_improvement": "M3 time+gap outperformed time-only and gap-only; shared M3 matched young congruent error rate closely.",
            "new_failure": "Older congruent errors remained difficult; age-specific interpretation remains exploratory.",
            "current_status": "Retain as candidate mechanism",
            "recommended_action": "Validate on larger subsets before making age claims.",
            "confidence": "high",
            "evidence_source": "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/readout_choice_uncertainty_mechanism_comparison/summaries/readout_choice_uncertainty_mechanism_comparison_summary.md",
        },
        {
            "version_id": "V07",
            "model_name": "WR2 uncertainty schedule fine search",
            "parent_version": "V06",
            "first_commit": "fff3465",
            "date": "2026-07-19",
            "main_code_files": "code/scripts/run_wr2_uncertainty_schedule_fine_search.py",
            "architecture_change": "Searched uncertainty schedules while preserving the Word-compatible WR2 backbone.",
            "changed_component": "Evidence time weighting; choice uncertainty",
            "previous_problem": "Current seed did not meet main/strict matching criteria.",
            "theoretical_hypothesis": "Tuned uncertainty schedule can improve incongruent and fast-error patterns without lapses.",
            "expected_improvement": "Lower young incongruent error and preserve congruent fast-error signs.",
            "actual_improvement": "Found main survivors and lower young incongruent error, but no strict survivor.",
            "new_failure": "Still not a stable final model under strict constraints.",
            "current_status": "Retain as stage candidate",
            "recommended_action": "Use recommended WR2 candidate as a controlled comparator, not as solved model.",
            "confidence": "high",
            "evidence_source": "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/wr2_uncertainty_schedule_fine_search/summaries/wr2_fine_search_summary.md",
        },
        {
            "version_id": "V08",
            "model_name": "WR2 + evidence-gap gate (G2)",
            "parent_version": "V07",
            "first_commit": "fff3465",
            "date": "2026-07-19",
            "main_code_files": "code/scripts/run_wr2_evidence_gate_and_execution_validation.py",
            "architecture_change": "Added a gate based on early conflict and current leading evidence gap, without using true target identity.",
            "changed_component": "Stopping rule",
            "previous_problem": "WR2 retained RT/error failures and needed a principled gate rather than target-aware correction.",
            "theoretical_hypothesis": "Evidence-gap gating can delay unreliable decisions and improve CAF/RT signatures.",
            "expected_improvement": "Better CAF and tail behavior without cheating with target labels.",
            "actual_improvement": "Best G2 candidate had CAF direction match 0.78, but repeat pass rate was 0.00.",
            "new_failure": "Gate was not stable enough for promotion.",
            "current_status": "Reject as main; retain as ablation",
            "recommended_action": "Keep as a negative stopping-rule result.",
            "confidence": "high",
            "evidence_source": "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/wr2_evidence_gate_and_execution_validation/summaries/wr2_evidence_gate_and_execution_summary.md",
        },
        {
            "version_id": "V09",
            "model_name": "WR2 + gate + lognormal execution-time variation",
            "parent_version": "V08",
            "first_commit": "fff3465",
            "date": "2026-07-19",
            "main_code_files": "code/scripts/run_wr2_evidence_gate_and_execution_validation.py; code/scripts/run_wr2_rt_variability_extension.py",
            "architecture_change": "Added post-decision execution-time variation, including lognormal age-specific tail components.",
            "changed_component": "Non-decision/execution process",
            "previous_problem": "Accumulator and gate underproduced human-like right-tail structure.",
            "theoretical_hypothesis": "Observed RT tail may partly reflect execution/motor variability outside the accumulator.",
            "expected_improvement": "Improve old-age upper tail without damaging choice mechanisms.",
            "actual_improvement": "One execution candidate improved older tail, but broader WR2 variability grid did not beat original WR2.",
            "new_failure": "Execution variation risks masking accumulator failures and did not solve strict model promotion.",
            "current_status": "Retain as diagnostic only",
            "recommended_action": "Use only after accumulator sanity tests; do not make it the primary explanation yet.",
            "confidence": "high",
            "evidence_source": "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/wr2_evidence_gate_and_execution_validation/summaries/wr2_evidence_gate_and_execution_summary.md; artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/wr2_rt_variability_extension/summaries/wr2_rt_variability_extension_summary.md",
        },
        {
            "version_id": "V10",
            "model_name": "Representative R0 fixed current",
            "parent_version": "V05",
            "first_commit": "fff3465",
            "date": "2026-07-19",
            "main_code_files": "code/scripts/run_representative_extreme_age_subset_fitting.py",
            "architecture_change": "Fixed evidence_gain, threshold, sustained crossing, margin, and global t0=0.25 on representative young/older subset.",
            "changed_component": "Ablation baseline",
            "previous_problem": "Needed a comparable anchor after switching to representative rather than forced-balanced subset.",
            "theoretical_hypothesis": "A fixed current model should reveal uncorrected RT location/spread errors.",
            "expected_improvement": "None; diagnostic anchor.",
            "actual_improvement": "Showed huge RT location mismatch: total score 1.3697.",
            "new_failure": "RT center and spread far from human.",
            "current_status": "Retain as ablation",
            "recommended_action": "Use only as baseline.",
            "confidence": "high",
            "evidence_source": "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/fitting/representative_model_comparison.csv",
        },
        {
            "version_id": "V11",
            "model_name": "Representative R1 group t0_mean",
            "parent_version": "V10",
            "first_commit": "fff3465",
            "date": "2026-07-19",
            "main_code_files": "code/scripts/run_representative_extreme_age_subset_fitting.py",
            "architecture_change": "Allowed young and older groups to have different t0 mean.",
            "changed_component": "Non-decision time",
            "previous_problem": "R0 RT center was too early.",
            "theoretical_hypothesis": "Age-group RT location can be shifted by non-decision time.",
            "expected_improvement": "Mean/median RT alignment.",
            "actual_improvement": "Improved total score from 1.3697 to 0.6637, mainly by shifting RT center.",
            "new_failure": "RT spread and CAF remained weak; accuracy score unchanged.",
            "current_status": "Retain as ablation",
            "recommended_action": "Do not use alone; combine only if justified.",
            "confidence": "high",
            "evidence_source": "fitting/representative_model_comparison.csv; fitting/representative_parameter_estimates.csv",
        },
        {
            "version_id": "V12",
            "model_name": "Representative R2 group t0_mean + t0_sd",
            "parent_version": "V11",
            "first_commit": "fff3465",
            "date": "2026-07-19",
            "main_code_files": "code/scripts/run_representative_extreme_age_subset_fitting.py",
            "architecture_change": "Added group-specific t0 variability: young sd=0.12, older sd=0.20.",
            "changed_component": "Non-decision/execution variability",
            "previous_problem": "R1 shifted RT location but could not reproduce distribution width.",
            "theoretical_hypothesis": "Age differences include non-decision variability, not just mean delay.",
            "expected_improvement": "Improve RT spread and quantile profile.",
            "actual_improvement": "Improved total score to 0.4334 and RT quantile score to 0.0471.",
            "new_failure": "Accuracy/error mismatch unchanged; execution variability can be descriptive rather than mechanistic.",
            "current_status": "Retain",
            "recommended_action": "Keep in candidate set, but test whether it masks accumulator problems.",
            "confidence": "high",
            "evidence_source": "fitting/representative_model_comparison.csv; best_model_R5_combined_best/summaries/representative_extreme_age_diagnostic_summary.md",
        },
        {
            "version_id": "V13",
            "model_name": "Representative R3 group WW/readout",
            "parent_version": "V11",
            "first_commit": "fff3465",
            "date": "2026-07-19",
            "main_code_files": "code/scripts/run_representative_extreme_age_subset_fitting.py",
            "architecture_change": "Allowed group-specific WW/readout parameters: gain, threshold, sustained_k, margin, min_decision_time.",
            "changed_component": "Accumulation/readout parameters",
            "previous_problem": "Timing shift alone did not express age-specific decision-layer behavior.",
            "theoretical_hypothesis": "Age differences can appear in decision caution/readout reliability.",
            "expected_improvement": "Improve CAF and mechanism fit.",
            "actual_improvement": "Score 0.5716; better than R1 but worse than t0_sd-only R2.",
            "new_failure": "CAF score worsened relative to R2; accuracy unchanged.",
            "current_status": "Retain as component",
            "recommended_action": "Combine with t0 variability only if it improves total score and does not worsen error patterns.",
            "confidence": "high",
            "evidence_source": "fitting/representative_model_comparison.csv; fitting/representative_parameter_estimates.csv",
        },
        {
            "version_id": "V14",
            "model_name": "Representative R4 variational evidence noise",
            "parent_version": "V11",
            "first_commit": "fff3465",
            "date": "2026-07-19",
            "main_code_files": "code/scripts/run_representative_extreme_age_subset_fitting.py",
            "architecture_change": "Added representative variational evidence noise; best selected conflict-dependent sigma.",
            "changed_component": "Evidence variability",
            "previous_problem": "Needed trial-to-trial stochasticity beyond deterministic layer evidence.",
            "theoretical_hypothesis": "Conflict-dependent evidence noise can improve errors and RT shape.",
            "expected_improvement": "Better error variability and RT distribution.",
            "actual_improvement": "Score 0.6616, not better than R2 or R3; accuracy score slightly worse.",
            "new_failure": "Noise alone did not solve the main fit.",
            "current_status": "Reject as standalone; retain as ablation",
            "recommended_action": "Do not prioritize alone unless paired with a validated accumulator/stopping mechanism.",
            "confidence": "high",
            "evidence_source": "fitting/representative_model_comparison.csv; fitting/representative_parameter_estimates.csv",
        },
        {
            "version_id": "V15",
            "model_name": "Representative R5 combined best",
            "parent_version": "V12 + V13",
            "first_commit": "fff3465",
            "date": "2026-07-19",
            "main_code_files": "code/scripts/run_representative_extreme_age_subset_fitting.py; code/scripts/make_representative_extreme_age_figures.py",
            "architecture_change": "Combined group-specific t0_mean+t0_sd with group-specific WW/readout parameters; did not include variational noise in the selected combo.",
            "changed_component": "Non-decision variability + decision readout",
            "previous_problem": "R2 improved RT spread; R3 added decision-layer flexibility; neither alone was best.",
            "theoretical_hypothesis": "Observed RT differences need both execution variability and decision readout adjustment.",
            "expected_improvement": "Best composite score while preserving target recovery error-correct gap.",
            "actual_improvement": "Best total score 0.4036; RT quantile score 0.0316; mean RT close in both groups.",
            "new_failure": "Model accuracy is too low versus human and incongruent error rate too high; right skew is still much weaker than human.",
            "current_status": "Current retained best diagnostic model",
            "recommended_action": "Retain for reporting, but run accumulator/DDM sanity tests before adding more corrections.",
            "confidence": "high",
            "evidence_source": "best_model_R5_combined_best/README_best_model_R5_combined_best.md; fitting/representative_model_comparison.csv; rt_skewness_diagnostic_summary.md",
        },
    ]
    return rows


def runs_from_params(params: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    version_map = {
        "R0_fixed_current": "V10",
        "R1_group_t0_mean": "V11",
        "R2_group_t0_mean_sd": "V12",
        "R3_group_ww_readout": "V13",
        "R4_variational_noise": "V14",
        "R5_combined_best": "V15",
    }
    for i, row in params.iterrows():
        model_name = str(row["model_name"])
        rows.append(
            {
                "run_id": f"REP-{i+1:03d}",
                "version_id": version_map.get(model_name, ""),
                "age_group": row.get("analysis_group", ""),
                "subject_scope": "representative subset; 5000 trials per age group",
                "seed": "20260530; R4 also averaged over five variational seeds",
                "hyperparameters": row.get("parameter_details", ""),
                "checkpoint": "offline finite candidate; no new checkpoint written in overview",
                "data_split": "representative_extreme_age_subset_5000",
                "result_directory": rel(FIT_DIR),
                "training_status": "existing offline evaluation reused",
                "notes": f"{model_name}; score_total={row.get('score_total', '')}",
            }
        )
    rows.extend(
        [
            {
                "run_id": "HIST-001",
                "version_id": "V02",
                "age_group": "20-29",
                "subject_scope": "matched smoke subset",
                "seed": "various",
                "hyperparameters": "noise_ampa x threshold scans; see memo",
                "checkpoint": "reported as unknown in smoke summary",
                "data_split": "matched 20-29 smoke",
                "result_directory": "artifacts/results/rt_model_variational_ww_synthesis/",
                "training_status": "completed historical smoke/scan",
                "notes": "Var->WW recovered positive skew but not robust negative delta-RT.",
            },
            {
                "run_id": "HIST-002",
                "version_id": "V03",
                "age_group": "20-29",
                "subject_scope": "smoke subset",
                "seed": "a5_s3_neg_drt label",
                "hyperparameters": "DMC+Var->WW",
                "checkpoint": "unknown",
                "data_split": "smoke",
                "result_directory": "artifacts/results/rt_model_dmc_var_ww/",
                "training_status": "completed; rejected for scale-up",
                "notes": "Right-skew improved and delta-RT became negative, but RT-scale hard gates failed.",
            },
            {
                "run_id": "HIST-003",
                "version_id": "V08",
                "age_group": "young_20_29; older_80_89",
                "subject_scope": "representative subset",
                "seed": "10 random repeats",
                "hyperparameters": "best G2_d000_g0.020_w160",
                "checkpoint": "none",
                "data_split": "representative_extreme_age_subset_5000",
                "result_directory": "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/wr2_evidence_gate_and_execution_validation/",
                "training_status": "completed validation",
                "notes": "Repeat pass rate 0.00, therefore not promoted.",
            },
        ]
    )
    return pd.DataFrame(rows)


def build_metrics(group_metrics: pd.DataFrame, comparisons: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    version_map = {
        "R0_fixed_current": "V10",
        "R1_group_t0_mean": "V11",
        "R2_group_t0_mean_sd": "V12",
        "R3_group_ww_readout": "V13",
        "R4_variational_noise": "V14",
        "R5_combined_best": "V15",
    }
    score_by_model = comparisons.set_index("model_name").to_dict("index") if not comparisons.empty else {}
    for _, r in group_metrics.iterrows():
        model = r["model_name"]
        score = score_by_model.get(model, {})
        rows.append(
            {
                "version_id": version_map.get(model, ""),
                "run_id": f"REP-{model}",
                "model_name": model,
                "condition": "overall",
                "age_group": r["analysis_group"],
                "source": "human_vs_model",
                "accuracy": r["model_accuracy"],
                "human_accuracy": r["human_accuracy"],
                "accuracy_gap_model_minus_human": r["model_accuracy"] - r["human_accuracy"],
                "error_rate": 1 - r["model_accuracy"],
                "human_error_rate": 1 - r["human_accuracy"],
                "mean_rt": r["model_mean_rt"],
                "human_mean_rt": r["human_mean_rt"],
                "median_rt": r["model_median_rt"],
                "human_median_rt": r["human_median_rt"],
                "mode_peak_rt": "",
                "sd": "",
                "skewness": "",
                "q10": r["model_q10"],
                "q30": "",
                "q50": r["model_q50"],
                "q70": "",
                "q90": r["model_q90"],
                "correct_rt": r["model_correct_rt"],
                "human_correct_rt": r["human_correct_rt"],
                "error_rt": r["model_error_rt"],
                "human_error_rt": r["human_error_rt"],
                "fast_error_rate": "",
                "congruency_effect": r["model_incongruent_error_rate"] - r.get("model_congruent_error_rate", math.nan) if "model_congruent_error_rate" in r else "",
                "human_incongruent_error_rate": r["human_incongruent_error_rate"],
                "model_incongruent_error_rate": r["model_incongruent_error_rate"],
                "distribution_distance": f"score_rt_quantile={score.get('score_rt_quantile', '')}; caf_rmse={r['caf_binwise_rmse']}",
                "score_total": score.get("score_total", ""),
                "notes": "Unified representative-subset metric; lower composite score is better.",
            }
        )
    skew = read_csv(REP_ROOT / "rt_skewness_diagnostic/metrics/rt_skewness_by_group.csv")
    if not skew.empty:
        for _, r in skew.iterrows():
            rows.append(
                {
                    "version_id": "V15",
                    "run_id": "REP-R5-skewness",
                    "model_name": "R5_combined_best",
                    "condition": "overall",
                    "age_group": r["analysis_group"],
                    "source": r["source"],
                    "accuracy": "",
                    "human_accuracy": "",
                    "accuracy_gap_model_minus_human": "",
                    "error_rate": "",
                    "human_error_rate": "",
                    "mean_rt": r["mean_rt"],
                    "human_mean_rt": "",
                    "median_rt": r["median_rt"],
                    "human_median_rt": "",
                    "mode_peak_rt": "",
                    "sd": r["sd_rt"],
                    "skewness": r["fisher_pearson_skewness"],
                    "q10": r["q10"],
                    "q30": "",
                    "q50": r["q50"],
                    "q70": "",
                    "q90": r["q90"],
                    "correct_rt": "",
                    "human_correct_rt": "",
                    "error_rt": "",
                    "human_error_rt": "",
                    "fast_error_rate": "",
                    "congruency_effect": "",
                    "human_incongruent_error_rate": "",
                    "model_incongruent_error_rate": "",
                    "distribution_distance": "",
                    "score_total": "",
                    "notes": "Skewness diagnostic for current best model only.",
                }
            )
    dens = read_csv(REP_ROOT / "rt_skewness_diagnostic/metrics/rt_density_shape_correlation.csv")
    if not dens.empty:
        for _, r in dens.iterrows():
            rows.append(
                {
                    "version_id": "V15",
                    "run_id": "REP-R5-density-distance",
                    "model_name": "R5_combined_best",
                    "condition": "overall",
                    "age_group": r["analysis_group"],
                    "source": "model_vs_human",
                    "accuracy": "",
                    "human_accuracy": "",
                    "accuracy_gap_model_minus_human": "",
                    "error_rate": "",
                    "human_error_rate": "",
                    "mean_rt": "",
                    "human_mean_rt": "",
                    "median_rt": "",
                    "human_median_rt": "",
                    "mode_peak_rt": "",
                    "sd": "",
                    "skewness": "",
                    "q10": "",
                    "q30": "",
                    "q50": "",
                    "q70": "",
                    "q90": "",
                    "correct_rt": "",
                    "human_correct_rt": "",
                    "error_rt": "",
                    "human_error_rt": "",
                    "fast_error_rate": "",
                    "congruency_effect": "",
                    "human_incongruent_error_rate": "",
                    "model_incongruent_error_rate": "",
                    "distribution_distance": f"Wasserstein={r['wasserstein_distance']}; JS={r['jensen_shannon_divergence']}; density_r={r['pearson_correlation']}",
                    "score_total": "",
                    "notes": "Distribution distance from skewness diagnostic.",
                }
            )
    return pd.DataFrame(rows)


def evidence_rows() -> list[dict[str, str]]:
    rows = [
        {
            "conclusion": "The current target is P(choice, RT | stimulus, condition, age/subject), not mean RT alone.",
            "code file": "README.md",
            "config": "",
            "commit": "6a03204",
            "result file": "",
            "figure": "",
            "relevant line/function": "README current focus and conclusion",
            "confidence": "high",
        },
        {
            "conclusion": "R5_combined_best is the current retained representative-subset best model.",
            "code file": "code/scripts/run_representative_extreme_age_subset_fitting.py",
            "config": "",
            "commit": "fff3465",
            "result file": "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/fitting/representative_model_comparison.csv",
            "figure": "best_model_R5_combined_best/figures_publication/representative_extreme_age_diagnostic_figure.png",
            "relevant line/function": "R0-R5 candidate construction; score_summary",
            "confidence": "high",
        },
        {
            "conclusion": "R2 t0 variability improved RT spread; R5 retained it.",
            "code file": "code/scripts/run_representative_extreme_age_subset_fitting.py",
            "config": "T0_SD_GRID",
            "commit": "fff3465",
            "result file": "fitting/representative_model_comparison.csv; fitting/representative_parameter_estimates.csv",
            "figure": "",
            "relevant line/function": "apply_group_t0; R2 loop",
            "confidence": "high",
        },
        {
            "conclusion": "R3 WW/readout parameters helped relative to R1 but did not beat R2 alone.",
            "code file": "code/scripts/run_representative_extreme_age_subset_fitting.py",
            "config": "r3_param_grid",
            "commit": "fff3465",
            "result file": "fitting/representative_model_comparison.csv",
            "figure": "",
            "relevant line/function": "R3 finite WW/readout candidates",
            "confidence": "high",
        },
        {
            "conclusion": "R4 variational noise did not outperform t0 variability or combined t0+WW/readout.",
            "code file": "code/scripts/run_representative_extreme_age_subset_fitting.py",
            "config": "r4_grid",
            "commit": "fff3465",
            "result file": "fitting/representative_model_comparison.csv",
            "figure": "",
            "relevant line/function": "R4 representative variational noise",
            "confidence": "high",
        },
        {
            "conclusion": "Current best still under-reproduces human RT right skew.",
            "code file": "code/scripts/run_representative_rt_skewness_diagnostic.py",
            "config": "",
            "commit": "not uniquely resolved",
            "result file": "rt_skewness_diagnostic/metrics/rt_skewness_by_group.csv",
            "figure": "rt_skewness_diagnostic/figures_publication/rt_distribution_kde_with_skewness.svg",
            "relevant line/function": "skewness summary",
            "confidence": "high",
        },
        {
            "conclusion": "Soft-index readout can prevent first crossing from being the sole RT generator.",
            "code file": "code/scripts/vgg_wongwang_lim.py",
            "config": "readout mode soft_index",
            "commit": "9bc4926",
            "result file": "artifacts/results/rt_model_variational_ww_synthesis/var_ww_mechanism_memo.md",
            "figure": "",
            "relevant line/function": "compute_soft_index_readout",
            "confidence": "high",
        },
        {
            "conclusion": "WR2 + evidence-gap gate was not stable enough for promotion.",
            "code file": "code/scripts/run_wr2_evidence_gate_and_execution_validation.py",
            "config": "G2_d000_g0.020_w160",
            "commit": "fff3465",
            "result file": "wr2_evidence_gate_and_execution_validation/summaries/wr2_evidence_gate_and_execution_summary.md",
            "figure": "",
            "relevant line/function": "gate validation summary",
            "confidence": "high",
        },
        {
            "conclusion": "Simple RT variability extensions did not clearly beat original WR2 in the tested grid.",
            "code file": "code/scripts/run_wr2_rt_variability_extension.py",
            "config": "12 candidates",
            "commit": "fff3465",
            "result file": "wr2_rt_variability_extension/summaries/wr2_rt_variability_extension_summary.md",
            "figure": "",
            "relevant line/function": "summary",
            "confidence": "high",
        },
        {
            "conclusion": "Documentation conflicts on accuracy direction; CSV shows R5 model accuracy lower than human.",
            "code file": "docs/current_results_and_limitations.md; best_model_R5_combined_best/summaries/current_model_training_architecture_testing_summary.md",
            "config": "",
            "commit": "various",
            "result file": "fitting/representative_model_group_metrics.csv",
            "figure": "",
            "relevant line/function": "human_accuracy/model_accuracy columns",
            "confidence": "high for CSV; medium for interpretation of old prose",
        },
    ]
    return rows


def unresolved_rows() -> list[dict[str, str]]:
    return [
        {
            "unresolved issue": "Some prose summaries state that the model overestimates accuracy, while current R5 CSV shows model accuracy below human.",
            "why unresolved": "Likely documentation drift across model generations; final direction depends on which result bundle is being discussed.",
            "missing evidence": "A versioned statement tying each prose paragraph to a specific CSV/checkpoint.",
            "impact": "Important for choice-fit interpretation; the overview uses current representative CSV as authoritative for R5.",
            "recommended clarification": "Add model/result IDs to every future written claim.",
        },
        {
            "unresolved issue": "First commit for several June/July exploratory scripts cannot be uniquely reconstructed from current visible git output.",
            "why unresolved": "Several files entered through packaged commits rather than isolated commits.",
            "missing evidence": "Fine-grained branch-local history before packaging.",
            "impact": "Low for scientific conclusions, medium for exact historical archaeology.",
            "recommended clarification": "Record future model birth events in the registry at run time.",
        },
        {
            "unresolved issue": "No definitive evidence that the current accumulator can recover known DDM parameters in a synthetic setting.",
            "why unresolved": "Existing diagnostics test behavior on LIM subsets, not parameter recovery against synthetic DDM data.",
            "missing evidence": "Accumulator sanity test and fit-synthetic-DDM experiment.",
            "impact": "High; this is the main next-step blocker for theory claims.",
            "recommended clarification": "Run the three decisive tests proposed in next_experiments.md.",
        },
        {
            "unresolved issue": "Full-data age-group conclusion is not supported by current retained result package.",
            "why unresolved": "Current best model is explicitly a representative 5,000-trial-per-group diagnostic subset.",
            "missing evidence": "Full-cohort or all-age validated evaluation with the same gates.",
            "impact": "High for paper claims; moderate for group-meeting discussion.",
            "recommended clarification": "Keep wording as model-development diagnostic until broader validation.",
        },
    ]


def write_registry(
    versions: pd.DataFrame,
    runs: pd.DataFrame,
    metrics: pd.DataFrame,
    evidence: pd.DataFrame,
    unresolved: pd.DataFrame,
) -> None:
    path = OVERVIEW / "model_registry.xlsx"
    sheets = {
        "Versions": versions,
        "Runs": runs,
        "Metrics": metrics,
        "Evidence Map": evidence,
        "Unresolved": unresolved,
    }
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for sheet_name, df in sheets.items():
                df.to_excel(writer, sheet_name=sheet_name, index=False)
            for sheet_name in writer.sheets:
                ws = writer.sheets[sheet_name]
                ws.freeze_panes = "A2"
                for col in ws.columns:
                    max_len = min(max(len(str(cell.value or "")) for cell in col) + 2, 70)
                    ws.column_dimensions[col[0].column_letter].width = max_len
    except Exception:
        write_minimal_xlsx(path, sheets)


def col_name(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        name = chr(65 + rem) + name
    return name


def cell_xml(value: object, row_idx: int, col_idx: int) -> str:
    ref = f"{col_name(col_idx)}{row_idx + 1}"
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return f'<c r="{ref}"/>'
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f'<c r="{ref}"><v>{value}</v></c>'
    text = escape(str(value))
    return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'


def worksheet_xml(df: pd.DataFrame) -> str:
    header = list(df.columns)
    rows = [header] + df.astype(object).where(pd.notna(df), "").values.tolist()
    body = []
    for r_idx, row in enumerate(rows):
        cells = "".join(cell_xml(value, r_idx, c_idx) for c_idx, value in enumerate(row))
        body.append(f'<row r="{r_idx + 1}">{cells}</row>')
    dim = f"A1:{col_name(max(len(header) - 1, 0))}{max(len(rows), 1)}"
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<dimension ref="{dim}"/>'
        '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
        f'<sheetData>{"".join(body)}</sheetData>'
        '</worksheet>'
    )


def write_minimal_xlsx(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    sheet_items = list(sheets.items())
    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
    ]
    for i in range(1, len(sheet_items) + 1):
        content_types.append(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
    content_types.append("</Types>")
    workbook_sheets = []
    rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
    ]
    for i, (name, _) in enumerate(sheet_items, start=1):
        workbook_sheets.append(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>')
        rels.append(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>')
    rels.append(f'<Relationship Id="rId{len(sheet_items)+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>')
    rels.append("</Relationships>")
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets>{"".join(workbook_sheets)}</sheets></workbook>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="1"><fill><patternFill patternType="none"/></fill></fills>'
        '<borders count="1"><border/></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>'
        '</styleSheet>'
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "".join(content_types))
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", "".join(rels))
        zf.writestr("xl/styles.xml", styles)
        for i, (_, df) in enumerate(sheet_items, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", worksheet_xml(df))


def write_evidence_manifest(evidence: pd.DataFrame) -> None:
    out = evidence.rename(
        columns={
            "conclusion": "claim",
            "code file": "source path",
            "result file": "result path",
        }
    ).copy()
    out.insert(1, "source type", "code/result/doc")
    out.to_csv(OVERVIEW / "evidence_manifest.csv", index=False)


def write_genealogy() -> None:
    mmd = dedent(
        """
        flowchart TD
          V00["V00 Original VAM<br/>CNN -> LBA/ELBO"]
          V01["V01 Static VGG -> WW<br/>recurrent competition"]
          V02["V02 Variational evidence -> WW<br/>stochastic sequence"]
          V03["V03 DMC + Var -> WW<br/>early flanker capture"]
          V04["V04 Premature readout<br/>time/gap/urgency stopping"]
          V05["V05 Natural layer-to-time evidence<br/>conv3-5 mapped to time"]
          V06["V06 Readout-choice uncertainty<br/>time + gap"]
          V07["V07 WR2 schedule search<br/>uncertainty weighting"]
          V08["V08 G2 evidence-gap gate<br/>target-free stopping"]
          V09["V09 Execution variation<br/>lognormal/t0 tail"]
          V10["V10 R0 fixed current<br/>representative ablation anchor"]
          V11["V11 R1 group t0_mean<br/>RT location"]
          V12["V12 R2 group t0_mean+t0_sd<br/>RT spread"]
          V13["V13 R3 group WW/readout<br/>decision parameters"]
          V14["V14 R4 variational noise<br/>evidence variability"]
          V15["V15 R5 combined best<br/>t0 variability + WW/readout"]

          V00 -->|"need recurrent decision dynamics"| V01
          V01 -->|"need trial variability and evidence uncertainty"| V02
          V02 -->|"symmetric noise cannot make robust fast errors"| V03
          V03 -->|"commitment timing may be too late/stable"| V04
          V04 -->|"static evidence obscures early-vs-late visual information"| V05
          V05 -->|"deterministic readout has no natural congruent errors"| V06
          V06 -->|"tune uncertainty schedule under constraints"| V07
          V07 -->|"test target-free evidence-gap stopping"| V08
          V08 -->|"test whether RT tail is post-decision execution"| V09
          V05 -->|"representative-subset benchmark anchor"| V10
          V10 -->|"fix RT location"| V11
          V11 -->|"fix RT spread"| V12
          V11 -->|"test decision/readout parameters"| V13
          V11 -->|"test evidence noise alone"| V14
          V12 -->|"combine best timing contribution"| V15
          V13 -->|"combine best decision contribution"| V15
        """
    ).strip() + "\n"
    (OVERVIEW / "model_genealogy.mmd").write_text(mmd, encoding="utf-8")

    nodes = [
        ("V00", "Original VAM\nCNN -> LBA/ELBO", 60, 50),
        ("V01", "Static VGG -> WW", 310, 50),
        ("V02", "Variational evidence -> WW", 560, 50),
        ("V03", "DMC + Var -> WW", 810, 50),
        ("V04", "Premature readout", 1060, 50),
        ("V05", "Layer-to-time evidence", 60, 210),
        ("V06", "Readout-choice uncertainty", 310, 210),
        ("V07", "WR2 schedule search", 560, 210),
        ("V08", "G2 evidence-gap gate", 810, 210),
        ("V09", "Execution variation", 1060, 210),
        ("V10", "R0 fixed current", 60, 390),
        ("V11", "R1 group t0 mean", 310, 390),
        ("V12", "R2 t0 mean + sd", 560, 330),
        ("V13", "R3 group WW/readout", 560, 450),
        ("V14", "R4 variational noise", 560, 570),
        ("V15", "R5 combined best", 860, 390),
    ]
    edges = [
        ("V00", "V01", "recurrent dynamics"),
        ("V01", "V02", "stochastic evidence"),
        ("V02", "V03", "directional conflict"),
        ("V03", "V04", "premature commitment"),
        ("V04", "V05", "evidence timing"),
        ("V05", "V06", "uncertain choice"),
        ("V06", "V07", "schedule tuning"),
        ("V07", "V08", "gap gate"),
        ("V08", "V09", "execution tail"),
        ("V05", "V10", "benchmark"),
        ("V10", "V11", "RT location"),
        ("V11", "V12", "RT spread"),
        ("V11", "V13", "WW/readout"),
        ("V11", "V14", "noise alone"),
        ("V12", "V15", "combine"),
        ("V13", "V15", "combine"),
    ]
    node_pos = {n[0]: (n[2], n[3]) for n in nodes}
    svg_lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="700" viewBox="0 0 1280 700">',
        '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L9,3 z" fill="#334155"/></marker></defs>',
        '<rect width="1280" height="700" fill="#f8fafc"/>',
        '<text x="60" y="30" font-family="Arial" font-size="22" font-weight="700" fill="#0f172a">Model genealogy: mechanism changes, not training runs</text>',
    ]
    for src, dst, label in edges:
        x1, y1 = node_pos[src]
        x2, y2 = node_pos[dst]
        svg_lines.append(f'<line x1="{x1+170}" y1="{y1+38}" x2="{x2}" y2="{y2+38}" stroke="#334155" stroke-width="1.6" marker-end="url(#arrow)"/>')
        mx, my = (x1 + x2 + 170) / 2, (y1 + y2 + 76) / 2 - 7
        svg_lines.append(f'<text x="{mx}" y="{my}" text-anchor="middle" font-family="Arial" font-size="11" fill="#475569">{label}</text>')
    for vid, label, x, y in nodes:
        fill = "#dcfce7" if vid == "V15" else ("#e0f2fe" if vid.startswith("V1") else "#ffffff")
        svg_lines.append(f'<rect x="{x}" y="{y}" width="170" height="76" rx="8" fill="{fill}" stroke="#64748b" stroke-width="1.2"/>')
        parts = label.split("\n")
        svg_lines.append(f'<text x="{x+12}" y="{y+28}" font-family="Arial" font-size="14" font-weight="700" fill="#0f172a">{vid}</text>')
        for j, p in enumerate(parts):
            svg_lines.append(f'<text x="{x+12}" y="{y+48+16*j}" font-family="Arial" font-size="12" fill="#334155">{p}</text>')
    svg_lines.append("</svg>")
    svg_path = OVERVIEW / "model_genealogy.svg"
    svg_path.write_text("\n".join(svg_lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(16, 8.75))
    ax.set_xlim(0, 1280)
    ax.set_ylim(700, 0)
    ax.axis("off")
    ax.set_facecolor("#f8fafc")
    ax.text(60, 30, "Model genealogy: mechanism changes, not training runs", fontsize=18, weight="bold", color="#0f172a")
    for src, dst, label in edges:
        x1, y1 = node_pos[src]
        x2, y2 = node_pos[dst]
        ax.annotate("", xy=(x2, y2 + 38), xytext=(x1 + 170, y1 + 38), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.4))
        ax.text((x1 + x2 + 170) / 2, (y1 + y2 + 76) / 2 - 10, label, ha="center", fontsize=8, color="#475569")
    for vid, label, x, y in nodes:
        color = "#dcfce7" if vid == "V15" else ("#e0f2fe" if vid.startswith("V1") else "#ffffff")
        ax.add_patch(plt.Rectangle((x, y), 170, 76, linewidth=1.2, edgecolor="#64748b", facecolor=color))
        ax.text(x + 12, y + 27, vid, fontsize=11, weight="bold", color="#0f172a")
        for j, p in enumerate(label.split("\n")):
            ax.text(x + 12, y + 48 + 14 * j, p, fontsize=9, color="#334155")
    fig.savefig(OVERVIEW / "model_genealogy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_figures(group_metrics: pd.DataFrame, comparisons: pd.DataFrame) -> None:
    # Composite score benchmark.
    comp = comparisons.sort_values("score_total", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = ["#22c55e" if x == "R5_combined_best" else "#64748b" for x in comp["model_name"]]
    ax.barh(comp["model_name"], comp["score_total"], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Composite score (lower is better)")
    ax.set_title("Unified representative-subset benchmark")
    ax.grid(axis="x", color="#e2e8f0")
    fig.tight_layout()
    fig.savefig(FIGURES / "unified_benchmark_scores.png", dpi=180)
    plt.close(fig)

    # Current best RT and error gaps.
    best = group_metrics[group_metrics["model_name"].eq("R5_combined_best")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = range(len(best))
    axes[0].bar([i - 0.18 for i in x], best["human_mean_rt"], width=0.36, label="human", color="#0ea5e9")
    axes[0].bar([i + 0.18 for i in x], best["model_mean_rt"], width=0.36, label="model", color="#f97316")
    axes[0].set_xticks(list(x), best["analysis_group"], rotation=0)
    axes[0].set_ylabel("Mean RT (s)")
    axes[0].set_title("Mean RT is close in R5")
    axes[0].legend(frameon=False)
    axes[1].bar([i - 0.18 for i in x], 1 - best["human_accuracy"], width=0.36, label="human", color="#0ea5e9")
    axes[1].bar([i + 0.18 for i in x], 1 - best["model_accuracy"], width=0.36, label="model", color="#f97316")
    axes[1].set_xticks(list(x), best["analysis_group"], rotation=0)
    axes[1].set_ylabel("Error rate")
    axes[1].set_title("Choice/error fit is still poor")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(axis="y", color="#e2e8f0")
    fig.tight_layout()
    fig.savefig(FIGURES / "r5_mean_rt_and_error_gap.png", dpi=180)
    plt.close(fig)

    # Skewness gap.
    skew = read_csv(REP_ROOT / "rt_skewness_diagnostic/metrics/rt_skewness_by_group.csv")
    if not skew.empty:
        pivot = skew.pivot(index="analysis_group", columns="source", values="fisher_pearson_skewness")
        fig, ax = plt.subplots(figsize=(7.5, 4.3))
        groups = list(pivot.index)
        x = range(len(groups))
        ax.bar([i - 0.18 for i in x], pivot["human"], width=0.36, label="human", color="#0ea5e9")
        ax.bar([i + 0.18 for i in x], pivot["model"], width=0.36, label="model", color="#f97316")
        ax.set_xticks(list(x), groups)
        ax.set_ylabel("Fisher-Pearson skewness")
        ax.set_title("R5 remains much less right-skewed than human RT")
        ax.legend(frameon=False)
        ax.grid(axis="y", color="#e2e8f0")
        fig.tight_layout()
        fig.savefig(FIGURES / "r5_skewness_gap.png", dpi=180)
        plt.close(fig)

    # Copy a few source figures for report/deck use.
    source_figs = [
        BEST_DIR / "figures_publication/representative_extreme_age_diagnostic_figure.png",
        BEST_DIR / "figures/representative_rt_quantile_profile_human_vs_model.png",
        REP_ROOT / "rt_skewness_diagnostic/figures_publication/rt_quantile_profile_human_vs_model.png",
    ]
    for src in source_figs:
        if src.exists():
            shutil.copy2(src, FIGURES / src.name)


def report_markdown(
    versions: pd.DataFrame,
    comparisons: pd.DataFrame,
    group_metrics: pd.DataFrame,
    metrics: pd.DataFrame,
) -> str:
    comp_md = comparisons.to_markdown(index=False)
    best = group_metrics[group_metrics["model_name"].eq("R5_combined_best")].copy()
    best_md = best[
        [
            "analysis_group",
            "human_accuracy",
            "model_accuracy",
            "human_mean_rt",
            "model_mean_rt",
            "human_q90_minus_q10",
            "model_q90_minus_q10",
            "human_incongruent_error_rate",
            "model_incongruent_error_rate",
            "caf_binwise_rmse",
        ]
    ].to_markdown(index=False)
    version_brief = versions[["version_id", "model_name", "parent_version", "changed_component", "current_status", "recommended_action"]].to_markdown(index=False)
    return dedent(
        f"""
        # Model Overview Report

        ## 1. Executive summary

        This overview reconstructed 16 substantive model-version entries: 10 historical mechanism families and 6 directly comparable representative-subset ablation candidates. The current retained best diagnostic model is **V15 / R5_combined_best**, which combines group-specific non-decision timing variability with group-specific Wong-Wang/readout parameters. It improves RT location and quantile fit, but it does not solve the core generative problem: human RT is much more right-skewed, and the current model's choice/error pattern is still not human-like.

        The three most important changes were: moving from static VGG evidence to recurrent WW competition; adding time-structured conflict/evidence mechanisms; and adding group-specific t0 variability plus WW/readout in the representative-subset benchmark. The strongest current lesson is not that the final model is solved. It is that **the failure must now be localized with accumulator/DDM sanity tests before adding more post-hoc correction modules**.

        ## 2. Project objective

        From first principles, the model should generate:

        $$P(\\text{{choice}},\\ \\text{{RT}} \\mid \\text{{stimulus}},\\ \\text{{condition}},\\ \\text{{age/subject}}).$$

        This means it must explain choice, accuracy, error rate, congruent/incongruent differences, full RT distributions, correct/error RT, fast errors, age differences, and eventually subject differences. A model that only matches mean RT is not sufficient.

        ## 3. First-principles decomposition

        **A. Evidence representation.** The project moved from original CNN drift/LBA and static VGG logits toward VGG layer-to-time evidence. The scientific question is whether early visual layers carry flanker-like capture and later layers carry target recovery.

        **B. Accumulation dynamics.** The central accumulator is a four-population Wong-Wang system with self-excitation, mutual inhibition, threshold crossing, and OU-like noise. This is mechanistically richer than a pure feedforward readout, but current evidence does not yet prove it can recover a DDM/Wiener first-passage regime in a controlled synthetic setting.

        **C. Stopping rule.** Multiple readout and stopping candidates were tested: first crossing, soft-index, urgency, time/gap stochastic readout, and evidence-gap gates. They improve different pieces but can also produce excessive conflict errors or CAF failures.

        **D. Non-decision and execution.** Group-specific t0_mean and t0_sd are currently the strongest contributors to RT-location and spread improvements. This is useful, but it may be descriptive unless the accumulator's own generative capacity is verified.

        ## 4. Repository and evidence audit

        Read-only audit covered the top-level repository, README, Git history, VAM/JAX source, PyTorch WW source, representative subset scripts, current result bundles, summaries, existing slides, notebooks, checkpoint metadata, and age-group outputs. No blocking ambiguity prevented the overview. The main unresolved issue is documentation drift: some prose claims about accuracy direction conflict with the current R5 CSV.

        ## 5. Base architecture

        The historical base is `VAM`: image -> CNN drift rates -> LBA likelihood/ELBO. The later main line uses VGG/layerwise evidence -> Wong-Wang competition -> readout/RT. The current representative-subset path uses cached stimulus-level evidence shared across age groups, then allows age/group effects in decision and timing layers.

        ## 6. Model-version definition

        A new version was counted only when evidence generation, evidence timing, uncertainty, accumulation, stopping, readout, non-decision time, execution-time distribution, or objective changed. Random seed, epoch, checkpoint, or grid point alone was treated as a run.

        ## 7. Model genealogy

        See `overview/model_genealogy.mmd`, `overview/model_genealogy.svg`, and `overview/model_genealogy.png`.

        ## 8. Version-by-version review

        {version_brief}

        ## 9. Unified behavioral evaluation

        The directly comparable R0-R5 benchmark uses the same representative young_20_29 / older_80_89 subset, same metric family, and no new training. Lower composite score is better.

        {comp_md}

        Current R5 behavior summary:

        {best_md}

        Interpretation:

        - R1 fixes RT location more than mechanism.
        - R2 adds t0 variability and substantially improves RT quantiles.
        - R3 tests group-specific WW/readout and helps relative to R1, but not more than R2.
        - R4 tests evidence noise alone and does not win.
        - R5 wins by combining R2's timing variability with R3's decision/readout parameters.

        ## 10. Current full model analysis

        R5's current strength is RT distribution alignment at the quantile level: young mean RT is 0.603s human vs 0.612s model; older mean RT is 0.941s human vs 0.919s model. Its weakness is behavioral generation: model accuracy is lower than human in current CSVs, and model incongruent error rates are much higher than human. This should be described as **choice/error mismatch**, not simply as overfitting or underfitting.

        ## 11. Choice-fit versus RT-fit trade-offs

        The project repeatedly shows trade-offs:

        - t0 changes improve mean/median RT but do not explain choice.
        - t0_sd improves spread but is partly execution-stage, not accumulator-stage.
        - Variational noise increases variability but does not solve core behavior.
        - Readout-choice uncertainty can create fast/congruent errors, but older-group stability remains weak.
        - Evidence-gap gate and execution variation may improve tail metrics but failed promotion/stability criteria.

        ## 12. DDM-equivalence and generative-capacity analysis

        Current WW dynamics contain drift-like input, recurrent self-excitation, mutual inhibition, threshold crossing, and OU-like noise. However, the implemented soft-index readout computes RT as a probability-weighted average of class crossing times, which means observed RT is not always a pure first-passage time. Existing results therefore do **not** prove the model can approximate:

        $$dx_t = v\\,dt + \\sigma\\,dW_t.$$

        The correct next step is to remove VGG, WR2, gates, age adjustments, and execution variation, then test constant evidence plus Gaussian noise.

        ## 13. Main failure modes

        1. **RT right-tail failure:** human skewness is far larger than model skewness. Young Fisher-Pearson skewness is about 4.16 human vs 0.85 model; older is about 6.86 human vs 0.79 model.
        2. **Choice/error failure:** current R5 makes too many model errors relative to human in the representative CSVs, especially incongruent errors.
        3. **Correct/error RT relation:** model error RT is not consistently human-like, and incongruent error/correct coupling remains fragile.
        4. **Age mechanism underidentification:** older and young target recovery times are very similar in R5, so internal older-specific recovery delay is not established.
        5. **Potential post-hoc compensation:** t0_sd and execution variation can improve distribution shape without proving accumulator adequacy.

        ## 14. What failed models taught

        Failed models are informative. Pure symmetric WW noise does not robustly create fast errors. Readout-only premature commitment can break CAF or inflate conflict errors. Variational evidence noise alone is not enough. Evidence-gap gates and execution tails are plausible but unstable. These failures point to a need to test the accumulator's basic first-passage capacity before adding richer cognitive mechanisms.

        ## 15. Recommended model direction

        Priority 1: validate basic generative capacity. The model must show DDM-like monotonic effects of drift, boundary, and noise in a simplified setting.

        Priority 2: localize the failure. Run modular ablation to decide whether the failure is evidence, accumulator, stopping, or execution.

        Priority 3: only then choose a theory upgrade. The strongest candidates are DDM-equivalent parameter regime, resource-rational stopping, and uncertainty-dependent control. More schedule searches should wait.

        ## 16. Decisive next experiments

        See `overview/next_experiments.md` for three detailed tests: accumulator sanity test, synthetic DDM fitting, and module ablation.

        ## 17. Limitations and unresolved questions

        The overview relies on existing offline results and did not retrain models. Current best is a representative subset diagnostic, not full-cohort final fitting. Exact first commits for some exploratory branches are bundled in broader commits. The biggest open scientific question is whether the current accumulator/readout can independently generate human-like first-passage RT distributions.

        ## 18. Reproducibility appendix

        Main inputs:

        - `README.md`
        - `docs/model_framework_summary.md`
        - `docs/current_results_and_limitations.md`
        - `docs/architecture/best_model_architecture_and_results.md`
        - `code/scripts/vgg_wongwang_lim.py`
        - `code/scripts/run_representative_extreme_age_subset_fitting.py`
        - `artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/fitting/representative_model_comparison.csv`
        - `artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/fitting/representative_model_group_metrics.csv`
        - `artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/rt_skewness_diagnostic/metrics/rt_skewness_by_group.csv`

        New outputs are under `overview/`. No historical results or checkpoints were modified.
        """
    ).strip() + "\n"


def write_next_experiments() -> None:
    text = dedent(
        """
        # Next Experiments

        ## Priority decision

        The next step should not be another broad mechanism search. The project first needs to verify whether the accumulator/readout can generate DDM-like RT behavior under controlled evidence.

        ## Test 1: Accumulator sanity test

        **Hypothesis.** With VGG, WR2, uncertainty gate, age adjustment, and execution variation removed, the accumulator should behave like a first-passage process: stronger evidence increases accuracy, shortens RT, and produces a right-skewed RT distribution under Gaussian noise.

        **Implementation.** Feed constant evidence vectors into the WW accumulator. Sweep drift strength, threshold, noise, leak/self-excitation/inhibition, and time step. Compare pure first-crossing readout against soft-index readout.

        **Required data.** Synthetic evidence only; no images or human data required.

        **Metrics.** Accuracy, mean/median RT, skewness, q10/q50/q90/q95, correct/error RT, first-passage crossing rate, monotonic drift effect, threshold effect, noise effect.

        **Expected outcome.** Drift up -> accuracy up and RT down; threshold up -> RT up and accuracy up; noise up -> errors up and wider/skewed RT.

        **Interpretation.** If this fails, do not add more cognitive modules; fix accumulator/readout first. If it passes under first crossing but fails under soft-index, the readout is the bottleneck.

        **Estimated cost.** Low; CPU simulation with synthetic batches.

        **Stop criterion.** A compact parameter region passes monotonicity and right-skew gates across repeated seeds.

        ## Test 2: Fit synthetic DDM data

        **Hypothesis.** A model that claims DDM-like capacity should recover simulated effects of drift, boundary, t0, starting point, and noise, even if exact parameter values differ.

        **Implementation.** Generate synthetic DDM data with known parameter manipulations. Fit the current simplified accumulator/readout family to those data without VGG. Test whether recovered model summaries preserve the true manipulation order.

        **Required data.** Synthetic DDM choices and RTs across drift, boundary, t0, and noise conditions.

        **Metrics.** Parameter rank recovery, Wasserstein distance, KS statistic, quantile RMSE, skewness gap, correct/error RT gap, likelihood or simulation-based distance.

        **Expected outcome.** Drift and boundary manipulations should be distinguishable; t0 shifts should not be mistaken for accumulator changes.

        **Interpretation.** Failure means the model cannot be interpreted as a general first-passage decision model yet.

        **Estimated cost.** Low to moderate; no image feature extraction.

        **Stop criterion.** Correct rank recovery for drift and boundary in at least 90% of seeds and acceptable quantile RMSE.

        ## Test 3: Module ablation

        **Hypothesis.** Each module should have a distinct behavioral signature; if a module only repairs a metric through post-hoc compensation, it should be labeled descriptive rather than mechanistic.

        **Implementation.** Add modules stepwise: base accumulator, VGG evidence, layer-to-time evidence, WR2/time-gap uncertainty, gate, execution variation, age/subject parameters.

        **Required data.** Existing representative subset and, after passing gates, additional age groups.

        **Metrics.** Accuracy, congruent/incongruent error, mean/median RT, RT quantiles, skewness, Wasserstein, JS divergence, CAF RMSE, correct/error RT, fast-error proportion.

        **Expected outcome.** Evidence modules should alter condition-specific choice signals; stopping modules should alter early/low-gap decisions; execution modules should alter tail without changing choice.

        **Interpretation.** A module that improves tail but leaves CAF/error ordering wrong is not a full mechanism.

        **Estimated cost.** Moderate if using cached evidence; high only if rebuilding full VGG caches.

        **Stop criterion.** A module is promoted only if it improves its target metric without violating predefined choice/error and CAF gates.

        ## Three recommended directions

        1. **Validate basic generation.** This is top priority because current right-tail and DDM-equivalence evidence is insufficient. It is suitable as the foundation of a paper method section if successful.
        2. **Localize the failed layer.** Use module ablation to decide whether the current failure is evidence, accumulator, stopping, or execution. This is essential for scientific diagnosis.
        3. **Then choose theory upgrade.** Only after Tests 1-2 should the project decide between DDM-equivalent regime, resource-rational stopping, subject-specific parameters, or uncertainty-dependent control.
        """
    ).strip() + "\n"
    (OVERVIEW / "next_experiments.md").write_text(text, encoding="utf-8")


def write_slides_outline() -> None:
    text = dedent(
        """
        # Model Overview Slides Outline

        1. **The model must generate choice and the full RT distribution**  
           Core claim: the target is P(choice, RT | stimulus, condition, age/subject), not mean RT.

        2. **Failures can occur in four different places**  
           Evidence -> Accumulation -> Stopping -> Execution.

        3. **The shared backbone turns images into timed evidence and WW trajectories**  
           VGG/layer evidence, WW competition, readout, t0/execution.

        4. **The project evolved through mechanism failures, not simple score chasing**  
           Genealogy from VAM/LBA to VGG-WW, variational evidence, DMC, WR2/gates, R5.

        5. **Static WW fixed RT center but missed fast errors**  
           Early success and failure of VGG->WW.

        6. **Stochastic evidence helped, but symmetric noise was not enough**  
           Var->WW and DMC+Var->WW lessons.

        7. **Readout/gate fixes improved pieces but were unstable**  
           Premature readout, time+gap uncertainty, G2 gate, execution variation.

        8. **R5 is the best comparable model on the representative subset**  
           Unified R0-R5 score table/chart.

        9. **R5 improves RT location and spread mainly through t0 variability**  
           Ablation matrix: R0/R1/R2/R3/R4/R5.

        10. **The current core failure is generative, not just tuning**  
            Skewness gap, incongruent error gap, correct/error mismatch.

        11. **Post-decision fixes risk hiding accumulator limitations**  
            Why not continue adding distribution corrections.

        12. **The decisive test is whether the accumulator can behave like DDM**  
            Sanity test and synthetic DDM fit.

        13. **Recommended route: validate, localize, then upgrade theory**  
            Three prioritized directions.

        14. **Near-term action plan**  
            Minimal experiments, success criteria, and decision gates.
        """
    ).strip() + "\n"
    (OVERVIEW / "model_overview_slides_outline.md").write_text(text, encoding="utf-8")


def write_readme() -> None:
    text = dedent(
        """
        # Overview Outputs

        This folder contains a traceable model overview for the LIM / Flanker RT modeling project.

        ## Files

        - `model_registry.xlsx`: model-version registry, run registry, unified metrics, evidence map, unresolved issues.
        - `model_genealogy.mmd`: Mermaid source for the model lineage.
        - `model_genealogy.svg` and `model_genealogy.png`: rendered lineage figures generated from the same node/edge data.
        - `model_overview_report.md`: full analysis report.
        - `model_overview_report.pdf`: PDF export when local tooling succeeds.
        - `model_overview_slides.pptx`: group-meeting slide deck.
        - `model_overview_slides_outline.md`: slide-by-slide outline.
        - `next_experiments.md`: decisive next experiments and success criteria.
        - `evidence_manifest.csv`: claim-to-source manifest.
        - `figures/`: copied and newly generated figures used by the overview.
        - `scripts/`: generation scripts.

        ## How to regenerate

        From the repository root:

        ```bash
        python overview/scripts/build_overview_artifacts.py
        ```

        The script reuses existing result files and does not retrain or overwrite historical checkpoints.

        ## Main source results

        - `artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/fitting/representative_model_comparison.csv`
        - `artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/fitting/representative_model_group_metrics.csv`
        - `artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/rt_skewness_diagnostic/metrics/rt_skewness_by_group.csv`
        - `artifacts/results/rt_model_variational_ww_synthesis/var_ww_mechanism_memo.md`
        - `artifacts/results/rt_model_dmc_var_ww/summary_smoke.md`
        - WR2, gate, execution-variation summaries under the representative subset result tree.

        ## New analyses run

        No new training was run. The overview performs offline aggregation, registry creation, figure rendering, and report/deck generation from existing evidence.

        ## Still uncertain

        The current best model is a representative-subset diagnostic result, not a full-data final fit. The largest unresolved scientific issue is whether the accumulator/readout can generate DDM-like first-passage RT distributions in a controlled synthetic setting.
        """
    ).strip() + "\n"
    (OVERVIEW / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    group_metrics = read_csv(FIT_DIR / "representative_model_group_metrics.csv")
    comparisons = read_csv(FIT_DIR / "representative_model_comparison.csv")
    params = read_csv(FIT_DIR / "representative_parameter_estimates.csv")
    if group_metrics.empty or comparisons.empty or params.empty:
        raise SystemExit("Required representative fitting CSVs are missing.")

    versions = pd.DataFrame(version_rows())
    runs = runs_from_params(params)
    metrics = build_metrics(group_metrics, comparisons)
    evidence = pd.DataFrame(evidence_rows())
    unresolved = pd.DataFrame(unresolved_rows())

    write_registry(versions, runs, metrics, evidence, unresolved)
    write_evidence_manifest(evidence)
    write_genealogy()
    make_figures(group_metrics, comparisons)
    write_next_experiments()
    write_readme()
    report = report_markdown(versions, comparisons, group_metrics, metrics)
    (OVERVIEW / "model_overview_report.md").write_text(report, encoding="utf-8")
    print(json.dumps({"overview": str(OVERVIEW), "versions": len(versions), "metrics_rows": len(metrics)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
