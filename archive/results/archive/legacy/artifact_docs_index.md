# Artifact Results Documentation Index

This is the top-level navigation layer for Markdown documents under `artifacts/results/`. It classifies generated reports without rewriting their historical contents.

## Reading Order

**2026-09-11 评估纠错（current_supporting，非正式模型升级）**：阅读 [模型重评与三类历史报告](history_evaluation_reassessment_20260911/reassessment_report.md) 和 [统一图集](history_evaluation_reassessment_20260911/figure_gallery.html)。旧 `evidence_mechanism_screen_20260911*` 报告中笼统的“证据层失败”结论已撤回，改以新目录的实际验收表为准；旧文件仅保留溯源。23 个候选未达到固定改善标准，不等于序列依赖或整个证据层被否定。C0v2 是参考模型，不适用相对自身改善的验收。

1. C0v2 causal canonical identity: `c0v2_causal_commitment_baseline_20260813_v2/REPORT.md`; lineage and manifest: `../../docs/model_lineage_and_canonical_baseline.md` and `../../configs/canonical_baseline_manifest.json`.
2. Current interpretation: `all_age_groups_20260806/all_age_model_update_20260807/summaries/updated_model_summary_chinese.md`.
3. C0 all-age diagnostic extension identity: `all_age_groups_20260806/all_age_model_update_20260807/C0_ALL_AGE_DIAGNOSTIC_EXTENSION.md`; figures: `all_age_groups_20260806/all_age_model_update_20260807/figures_publication/`.
4. Earlier two-group interpretation: `r5_choice_coupled_schedule_optimization_20260803/summary.md`.
5. Superseded C0 audit and failed identity gate: `c0_canonical_h1_h6_audit_20260813/INVALIDATED_IDENTITY_GATE_FAILURE.md` and `c0_canonical_identity_gate_20260813_v2/c0_identity_mismatch_report.md`; provenance only, never canonical evidence.
6. D0 isolated choice-rule audit: `d0_choice_rule_harmonization_audit_20260813/d0_report.md`.
7. Earlier RT-shape and congruency figures: `r5_rt_distribution_kde_20260803/` and `r5_caf_delta_curves_20260803/`.
8. Readout correction: `r5_choice_rule_alignment_audit_20260803/summary.md` and `r5_choice_coupled_refit_20260803/summary.md`.
9. Real VGG target/flanker audit: `r5_real_vgg_target_flanker_audit_20260803/summary.md`.
10. Supporting supervisor and core checks: `r5_supervisor_followup/`, `r5_supervisor_round2_20260802/`, and `ww_diffdecision_core_audit_20260802/`.
11. Retained legacy R5 baseline: `natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/best_model_R5_combined_best/README_best_model_R5_combined_best.md`.
12. Historical or exploratory materials only when tracing provenance.

## Classification Summary

| Category | Count | Meaning |
|---|---:|---|
| `current_spine` | 21 | Current promoted or supervisor-facing R5 documentation. |
| `current_supporting` | 125 | Current representative-subset and controlled-mechanism context that supports the R5 branch. |
| `exploratory_or_side_diagnostic` | 118 | Side diagnostics and ablations; useful context, not promoted final evidence. |
| `legacy_or_historical_reference` | 103 | Historical outputs retained for provenance; do not treat as current truth. |
| `unclassified_reference` | 4 | Older or root-level references that require reader caution. |

## Top-Level Folder Counts

| Folder | Markdown files |
|---|---:|
| `natural_layer_to_time_var_ww` | 124 |
| `diagnostics` | 101 |
| `organized` | 56 |
| `repro_legacy_interim` | 34 |
| `r5_supervisor_followup` | 10 |
| `all_age_groups_20260806` | 1 |
| `r5_caf_delta_curves_20260803` | 1 |
| `r5_choice_coupled_refit_20260803` | 2 |
| `r5_choice_coupled_schedule_optimization_20260803` | 2 |
| `r5_choice_rule_alignment_audit_20260803` | 1 |
| `r5_real_vgg_target_flanker_audit_20260803` | 2 |
| `r5_rt_distribution_kde_20260803` | 1 |
| `r5_supervisor_round2_20260802` | 1 |
| `premature_readout_evidence_schedule_optimization` | 8 |
| `flanker_suppression_full_ww_validation` | 7 |
| `rtshape_experiment` | 4 |
| `age_groups_interim` | 3 |
| `rt_model_dmc_var_ww` | 3 |
| `proposal_aligned_behavior` | 2 |
| `age_groups` | 1 |
| `age_groups_full_matched_compare` | 1 |
| `age_groups_response_supervision_frozen` | 1 |
| `age_groups_response_supervision_interim` | 1 |
| `.` | 1 |
| `model_aligned_20_29` | 1 |
| `rt_model_variational_ww_synthesis` | 1 |
| `ww_diffdecision_core_audit_20260802` | 1 |

## Duplicate-Suffix Copies

The following files look like duplicate Finder/script copies because their filenames contain ` 2.md`. They were not deleted because they may still be useful for provenance; treat them as cleanup candidates only after confirming contents.

- `repro_legacy_interim/README 2.md`
- `repro_legacy_interim/flanker_mechanism_evaluation_framework 2.md`
- `repro_legacy_interim/hybrid_legacy_parameter_notes 2.md`
- `repro_legacy_interim/legacy_reference_comparison 2.md`
- `repro_legacy_interim/postpatch_canonical_gate_clarification 2.md`
- `repro_legacy_interim/true_single_subject_feasibility/true_single_subject_feasibility_summary 2.md`
- `repro_legacy_interim/urgency_readout_decision_memo 2.md`
- `rtshape_experiment/rtshape_experiment_summary 2.md`
- `rtshape_experiment/rtshape_tail_loss_summary 2.md`

## Machine-Readable Inventory

See `artifact_docs_inventory.csv` for the complete list of Markdown files, category, trust level, title, size, and duplicate-suffix flag.

## SD1 follow-up (2026-09-09; exploratory, not promoted)

- `candidate_SD1_persistent_target_recovery/final_report.md`: **SD1-F2**, static **S1E**, persistent mapping **S2A**. The frozen C0v2 core passes a weak static late target-channel phenotype at A=0.10; the 3,072-row chronological pilot changes recovery and RT but no choices across five seeds and four persistence levels. Formal serial comparisons were not reached. This is not evidence of improved human fit or a replacement canonical model. Includes raw trial tables, integrity manifests, participant-level H2–H6 checks, and reproducible scripts.

## SA1 spatial attention follow-up (2026-09-09; exploratory, not promoted)

- `candidate_SA1_spatial_persistent_attention_20260909/final_report.md`: implemented spatial focusing within frozen VGG plus an autonomous persistent two-state controller. Six profiles on the exact 10,000 C0v2 core trials, 1,008 source counterfactuals, and real-sequence integration checks were completed. The fixed mechanism failed the slow-focus vulnerability conjunction; formal serial and held-out efficacy stages were not reached. Neutral visual/behavioral identity passed; C0v2 remains the baseline. `core_profiles/` is only a partial engineering reference; completed primary data are in `core_causal/` and `core_assessment/`.

## Guardrails

## CR1 competitive recovery follow-up (2026-09-10; failed mechanistic candidate)

- `candidate_CR1_all_age_holdout_20260910/final_report.md`: an earlier report claimed a 3.8% RT improvement, but a later canonical replay found that claim was caused by incorrect timing reconstruction. The corrected replay in `cr1_canonical_identity_audit_20260910_v1/` does not support the claim. `cr1_true_sequence_audit_20260910_v1/` also found no serial pass. CR1 is not promoted.

## LVA1 late visual acceleration follow-up (2026-09-10; provisional exploratory)

- `candidate_LVA1_late_visual_acceleration_20260910/PROVISIONAL_MODEL.md`: moving the already-defined late visual schedule earlier (factor 3) reduced discovery-set RT-quantile RMSE by about 7%, while condition-error, CAF and H6 guardrails stayed within the fixed limits. This is a provisional candidate only; held-out validation is still required and C0v2 remains canonical.

- Do not use older diagnostic summaries as current R5 evidence unless they are explicitly linked by the current README or R5 package.
- Do not delete historical result docs without a separate provenance check.
- When a new result becomes current, update this index, `README.md`, and `docs/current_results_and_limitations.md` together.

## M2 temporal evidence variability (2026-09-10; exploratory)

- `candidate_M2_temporal_evidence_variability_20260910/screen.csv`: fixed colored evidence variation produced tiny RT-distribution changes while preserving crossing, but increased some conflict errors and did not establish a robust improvement. C0v2 remains canonical.

## M3 ex-Gaussian non-decision time (2026-09-10; provisional improvement)

- `candidate_M3_exgaussian_nondecision_20260910/final_report.md`: replacing the symmetric trial-level non-decision-time draw with a mean/variance-matched right-skewed draw reduced RT-distribution error across all four 30–69 age groups and five fixed seeds, while leaving choices and crossing logic unchanged. Full seven-age and participant-level validation remains required.

- `candidate_M3b_all_age_validation_20260910/final_report.md`: an initial pooled-trial screen suggested improvement, but `candidate_M3b_participant_validation_20260910/final_report.md` found the effect was not stable across participant-weighted repeated cells. M3b is not promoted; C0v2 remains canonical.

## HLA1 participant latency calibration (2026-09-10; calibration candidate)

- `hla1_participant_latency_20260910_v1/final_report.md`: an outcome-independent hash split calibrated a shrunk participant latency offset on one half and evaluated the other. 54/75 participants and all seven age means improved. CAF/H6 and decisions were preserved; the parent age fit had already used these representative rows, so this is not full-pipeline held-out validation.
- `hla1_complementary_validation_20260910_v1/final_report.md`: two complementary folds confirmed the participant-level calibration effect: 56/75 participants improved, all seven age groups improved on average, and the participant bootstrap gain interval stayed above zero. The parent age fit used these representative rows; this tests only the new intercept out of fold, not independent full-pipeline generalization. It is not promoted.
