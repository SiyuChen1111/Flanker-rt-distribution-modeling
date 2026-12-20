# Results Draft: Dynamic Visual Evidence and Conflict Decisions

> 说明：本稿使用当前仓库中已核验的 C0v2 结果。C0v2 core、C0v2 all-age diagnostic extension 和 M1-C output-lapse layer 保持分开。方括号中的文件路径是内部证据来源，提交论文时可替换为正式图号和补充表号。

## Human behavioral targets

We first established the behavioral targets for the model using the complete cleaned LIM dataset. The audit retained 3,208,423 trials from 75 participants after removing 9,491 trials with reaction times below 250 ms or non-finite values and 11,502 participant-level RT outliers under the 10-MAD rule [source: `artifacts/results/human/signatures/human_signature_audit.md`]. Participants showed a mean congruent error rate of 0.01879, with a 95% participant-bootstrap interval of [0.01573, 0.02230], and repeated-stimulus response inconsistency of 0.05733 with interval [0.04923, 0.06568] [source: `artifacts/results/human/signatures/human_H1_summary.csv`].

The aggregate congruency effect was 0.07543 s for correct-trial RT and 0.05750 for accuracy, with 95% intervals of [0.07039, 0.08065] s and [0.05038, 0.06517], respectively [source: `artifacts/results/human/signatures/human_H2_summary.csv`]. On incongruent trials, accuracy increased across five within-participant RT quintiles: the CAF slope was 0.44861 accuracy/s, the fastest-bin accuracy was 0.81590, and the slowest-bin accuracy was 0.97592, giving a slow-minus-fast contrast of 0.16002 [source: `artifacts/results/human/signatures/human_H3_summary.csv`]. The RT-dependent congruency cost also increased across the RT distribution, with a delta slope of 0.19172 and a late-minus-early difference of 0.05609 s [source: `artifacts/results/human/signatures/human_H4_summary.csv`]. Correct RT distributions were positively skewed, with mean skewness of 1.58987 on congruent trials and 1.08928 on incongruent trials [source: `artifacts/results/human/signatures/human_signature_summary.csv`]. Finally, errors were faster than correct responses by 0.02242 s on congruent trials and 0.09120 s on incongruent trials; the interaction was −0.06878 s [source: `artifacts/results/human/signatures/human_H6_summary.csv`].

**[Figure 1 placeholder: Human H1–H6 behavioral targets.]** Candidate panels: `artifacts/results/human/signatures/H1_congruent_error_and_repeat_consistency.pdf`, `H2_congruency_effects.pdf`, `H3_incongruent_CAF.pdf`, `H4_delta_plot.pdf`, `H5_RT_distributions.pdf`, and `H6_correct_error_RT.pdf`.

## A causal VGG-to-accumulator pipeline

We next evaluated the current causal baseline, C0v2. Each stimulus was reconstructed as a 128×128×3 image and processed by a fixed VGG16 representation. Directional evidence was extracted at `conv3`, `conv4`, `conv5`, `pooled`, and `final`, normalized with `per_layer_gap_scale`, and mapped to an 80-step sequence with a 10 ms step size. The resulting four-direction input drove a four-choice recurrent Wong–Wang network. A response was committed at the completion of the first two-step sustained crossing; the recorded choice was the winner at that same commitment event [sources: `configs/canonical_baseline_manifest.json`; `code/scripts/canonical_choice_rt.py`; `code/scripts/vgg_wongwang_lim.py`].

The causal readout audit covered 10,000 fixed core trials. Event consistency, prefix sufficiency, post-commitment mutation invariance, and sustained-window validity all passed for 100.0% of trials, and no whole-trajectory choice rule entered the C0v2 path [source: `artifacts/results/current/c0v2/baseline/config/qa.json`]. The seven-age diagnostic extension contained 35,000 representative trials; 34,999 trials crossed, while one trial in the 70–79 group was retained as censored and excluded from observed RT summaries [source: `artifacts/results/current/c0v2/README.md`; `artifacts/results/current/all_age/model/C0_ALL_AGE_DIAGNOSTIC_EXTENSION.md`].

**[Figure 2 placeholder: Model architecture and causal readout.]** Candidate figure: `artifacts/thesis_consolidation/Model_Architecture/C0v2.svg`; supporting mechanism figure: `artifacts/results/model/r5/evidence/05_natural_emergence_evidence_chain.pdf`.

## Hierarchical evidence contains an early flanker-to-late target reversal

To identify the information supplied to the accumulator, we separated layerwise evidence from recurrent state dynamics. Among 4,989 incongruent trials, `conv3` favored the flanker on 100.0% of trials, whereas the final layer favored the target on 100.0% of trials. The time-mapped Wong–Wang input preserved this reversal on 100.0% of trials. The recurrent state retained the early-negative/late-positive target-minus-flanker pattern on 82.2% of trials [source: `artifacts/results/model/r5/evidence/summary.md`; `layerwise_evidence_summary.csv`].

The C0v2 trajectory audit showed the same computational asymmetry at the commitment level. Incongruent trials began with a wrong meaningful leader on 96.893% of trials; conditional on this early wrong lead, 93.815% were corrected before commitment. Congruent trials showed no wrong pre-commitment leader in the 5,011-trial core audit [source: `artifacts/results/current/c0v2/audits/h1_h6/c0v2_trajectory_summary.csv`; `artifacts/results/model/diagnostics/rtann_result_audit_20261014/verification/raw_result_verification.json`].

These results show that the current implementation contains a target-recovery pathway that can be followed from the visual layers to the accumulator state. They do not establish that this pathway is necessary, unique, or biologically realized.

**[Figure 3 placeholder: Early flanker evidence, late target evidence, and Wong–Wang state trajectory.]** Candidate figure: `artifacts/results/model/r5/evidence/05_natural_emergence_evidence_chain.pdf`.

## Aggregate RT and accuracy effects

The all-age diagnostic timing extension reduced the mean absolute error between human and model condition RT gaps to 0.00320 s across the seven age groups [source: `artifacts/results/current/all_age/model/data/shared_timing_metrics.csv`]. In the independently recomputed 35,000-row comparison, the human RT congruency effect was 0.07697 s, compared with 0.07533 s for C0v2 and 0.07529 s for M1-C [source: `artifacts/thesis_consolidation/Derived_All_Age_Comparison.csv`]. The corresponding accuracy costs were 0.06073 for human data, 0.06885 for C0v2, and 0.05029 for M1-C [same source].

The timing alignment varied by age group. For example, in the 20–29 group, the human and model mean RTs were 0.58116 s and 0.56561 s on congruent trials, and 0.62490 s and 0.62500 s on incongruent trials [source: `artifacts/results/current/all_age/model/data/updated_model_rt_distribution_summary.csv`]. The mean RT alignment therefore captures the condition contrast while leaving residual distributional differences.

**[Figure 4 placeholder: Human and model RT distributions across age groups.]** Candidate figure: `artifacts/results/current/all_age/model/figures/all_age_rt_distribution_updated_model.pdf`.

## Conditional accuracy and speed–accuracy dynamics

The core C0v2 result reproduced the human direction of the incongruent CAF. In the matched 16-participant core subset, human CAF accuracy increased from 0.84235 in the fastest bin to 0.97767 in the slowest bin, whereas C0v2 increased from 0.83244 to 0.99750. The human and model slopes were 0.39153 and 0.35451 accuracy/s, respectively, and the curve RMSE was 0.01234 [source: `artifacts/results/current/c0v2/audits/h1_h6/c0v2_h1_h6_metrics.csv`; `c0v2_h1_h6_distances.csv`].

Across the seven-age diagnostic extension, the model retained the same qualitative CAF direction but with a smaller average amplitude. Human slow-minus-fast accuracy was 0.16342, compared with 0.07396 for C0v2 and M1-C; the corresponding same-bin CAF RMSE was 0.03873 [source: `artifacts/thesis_consolidation/Derived_All_Age_Comparison.csv`]. The model’s seven-age incongruent CAF RMSE was 0.03564 under the age-summary calculation [source: `artifacts/results/current/all_age/model/data/shared_timing_metrics.csv`].

M1-C left the incongruent CAF exactly unchanged. Across its ten fixed seeds, the maximum change in internal incongruent CAF values was 0, and the incongruent identity rows were exact [source: `artifacts/results/congruent_only_lapse/FINAL_REPORT.md`; `artifacts/results/congruent_only_lapse/qa.json`].

**[Figure 5 placeholder: Human and model incongruent CAF.]** Candidate figures: `artifacts/results/current/c0v2/audits/h1_h6/02_h3_curve.png` and `artifacts/results/current/all_age/model/figures/all_age_caf_updated_model.pdf`.

## Correct–error RT relationships and output-layer diagnostic

The human data showed a condition-dependent error–correct RT relationship: errors were 0.02242 s faster than correct responses on congruent trials and 0.09120 s faster on incongruent trials, producing an interaction of −0.06878 s [source: `artifacts/results/human/signatures/human_H6_summary.csv`]. The C0v2 core produced no congruent errors, making the congruent contrast and interaction formally non-estimable. Its incongruent error–correct contrast was −0.23833 s in the matched core summary [source: `artifacts/results/current/c0v2/audits/h1_h6/c0v2_h1_h6_metrics.csv`].

We therefore evaluated a separate observation-layer diagnostic, M1-C. M1-C applied an IID lapse probability of 0.019 only to crossed congruent trials, selected the wrong response with a fixed non-uniform confusion matrix, and preserved the internal C0v2 choice, commitment, RT, and trajectory. Across ten fixed seeds, the participant-mean congruent error rate was 0.01857, compared with 0.01879 in human data; the incongruent error rate remained 0.06885, exactly matching C0v2 [source: `artifacts/results/congruent_only_lapse/02_comparison/model_comparison.csv`]. The confusion-matrix RMSE to the frozen human response matrix was 0.05256, compared with 0.09191 for the uniform-lapse sensitivity condition [same source].

M1-C moved the overall error–correct RT contrast to −0.02250 s, compared with −0.05357 s in human data. Its congruent auxiliary contrast was −0.00158 s and its incongruent auxiliary contrast was −0.05692 s; the formal H6 threshold of at least 20 errors per condition was not met for the congruent cells [same source; `artifacts/thesis_consolidation/Derived_All_Age_Comparison.csv`]. Thus, M1-C repairs the frequency of rare congruent observation errors while leaving the remaining timing mismatch unresolved.

**[Figure 6 placeholder: Internal errors versus output lapses.]** Candidate figures: `artifacts/results/congruent_only_lapse/03_figures/error_rates_human_vs_models.png`, `condition_specific_error_correct_rt.png`, and `caf_by_age_group.png`.

## Diagnostic model comparisons and negative results

Several completed analyses constrained interpretation without replacing C0v2. A right-skewed non-decision-time candidate reduced RT RMSE in four discovery age groups and produced model skew values of approximately 0.59–0.70, but the participant-level M3b check failed its promotion criteria across 35 age-by-seed cells [sources: `artifacts/results/model/rt/nondecision/m3/main/final_report.md`; `artifacts/results/model/rt/nondecision/m3b/runs/participant/status.json`]. A participant-level latency calibration improved 56 of 75 participants and all seven age groups, with an MSE-gain interval of [0.00411, 0.00802], but it used human RT for calibration and was explicitly marked full-pipeline-heldout=false [source: `artifacts/results/model/rt/latency/cross_validation/status.json`]. Late visual acceleration improved the discovery RT metric by up to 0.06966 but had 0 of 4 age groups improve in the all-age holdout check [sources: `artifacts/results/model/evidence/lva/main/discovery_summary.csv`; `runs/all_age/validation_status.json`].

History experiments also remained diagnostic. Human data showed an outcome-history effect that survived the real-versus-shuffled comparison at lag 1: error-risk difference 0.03280 and RT difference 0.12000 s, with intervals [0.02522,0.04020] and [0.10798,0.13344] s, respectively [source: `artifacts/results/serial/history_analysis/data/human_recomputed/real_minus_shuffled_summary.csv`]. The tested SD1, spatial-attention, low-rank history, gain/inhibition, and relative-evidence branches did not become a replacement parent model [source: `artifacts/results/serial/README.md`; relevant experiment reports].

## Comparison with the published VAM

Jaffe et al. introduced an image-computable model that combined a CNN with a linear ballistic accumulator and jointly fit visual and behavioral data in a Bayesian framework. The paper reported strong correspondence for aggregate RT, accuracy, and congruency effects, while also reporting an opposite incongruent CAF trend: human participants tended to be less accurate on faster incongruent trials, whereas the fitted VAMs showed the opposite trend [source: `docs/papers/Jaffe et al. - 2025 - An image-computable model of speeded decision-making.pdf`, pp. 2–5].

The current project extends the computational pipeline by using layerwise evidence as a time-varying input to a recurrent four-choice accumulator. The present results show that this design can recover the direction of the incongruent CAF and expose an early flanker-to-late target recovery pathway. A direct claim of superiority over VAM is not supported because the repository does not contain a matched VAM rerun under the final H1–H6 preprocessing, input set, and evaluation protocol.

**[Figure 7 placeholder: VAM and C0v2 architecture comparison.]** Candidate figure: `artifacts/thesis_consolidation/Model_Architecture/Model_Architecture.svg`.

## Limitations

The timing calibration and seven-age extension are descriptive in-sample diagnostics. One trial in the 70–79 group is censored, and the 40–49 and 80–89 groups each contain four participants in the human data [sources: `configs/c0_all_age_diagnostic_extension.json`; `artifacts/results/human/signatures/human_signature_audit.md`]. The current model does not reproduce the human right-skewed RT shape, does not generate congruent internal errors, and does not provide a formally estimable congruent H6 contrast. The causal readout audit establishes software consistency rather than biological causality. A full recurrent-versus-nonrecurrent ablation, direct VAM rerun, and independent participant-balanced validation remain unavailable in the current implementation.
