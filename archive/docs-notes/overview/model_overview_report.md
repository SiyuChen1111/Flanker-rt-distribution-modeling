# Model Overview Report

        ## 1. Executive summary

        This overview reconstructed 16 substantive model-version entries: 10 historical mechanism families and 6 directly comparable representative-subset ablation candidates. The current retained best diagnostic model is **V15 / R5_combined_best**, which combines group-specific non-decision timing variability with group-specific Wong-Wang/readout parameters. It improves RT location and quantile fit, but it does not solve the core generative problem: human RT is much more right-skewed, and the current model's choice/error pattern is still not human-like.

        The three most important changes were: moving from static VGG evidence to recurrent WW competition; adding time-structured conflict/evidence mechanisms; and adding group-specific t0 variability plus WW/readout in the representative-subset benchmark. The strongest current lesson is not that the final model is solved. It is that **the failure must now be localized with accumulator/DDM sanity tests before adding more post-hoc correction modules**.

        ## 2. Project objective

        From first principles, the model should generate:

        $$P(\text{choice},\ \text{RT} \mid \text{stimulus},\ \text{condition},\ \text{age/subject}).$$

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

        | version_id   | model_name                                      | parent_version   | changed_component                                       | current_status                                | recommended_action                                                                              |
|:-------------|:------------------------------------------------|:-----------------|:--------------------------------------------------------|:----------------------------------------------|:------------------------------------------------------------------------------------------------|
| V00          | Original VAM: CNN -> LBA with ELBO              |                  | Evidence representation; accumulation/execution via LBA | Historical reference                          | Retain as conceptual baseline and reproducibility anchor.                                       |
| V01          | Static VGG -> Wong-Wang baseline                | V00              | Accumulation dynamics; stopping/readout                 | Retain as ablation                            | Use as the accumulator/readout baseline for all later mechanisms.                               |
| V02          | Variational evidence -> Wong-Wang               | V01              | Evidence representation; accumulation input             | Retain as ablation                            | Keep for testing evidence uncertainty, but do not treat as standalone explanation.              |
| V03          | DMC + variational evidence -> Wong-Wang         | V02              | Evidence time course; accumulation input                | Reject as final; retain as mechanism evidence | Use as evidence that directional early conflict matters; do not scale unchanged.                |
| V04          | Premature readout / time-gap stopping variants  | V03              | Stopping rule; evidence-to-choice mapping               | Retain as diagnostic                          | Use to localize failures; avoid promoting readout-only correction.                              |
| V05          | Natural layer-to-time evidence                  | V04              | Evidence representation                                 | Retain                                        | Keep as current evidence backbone, but validate evidence direction and scale independently.     |
| V06          | Readout-choice uncertainty: time + evidence-gap | V05              | Evidence-to-choice mapping; stopping/readout            | Retain as candidate mechanism                 | Validate on larger subsets before making age claims.                                            |
| V07          | WR2 uncertainty schedule fine search            | V06              | Evidence time weighting; choice uncertainty             | Retain as stage candidate                     | Use recommended WR2 candidate as a controlled comparator, not as solved model.                  |
| V08          | WR2 + evidence-gap gate (G2)                    | V07              | Stopping rule                                           | Reject as main; retain as ablation            | Keep as a negative stopping-rule result.                                                        |
| V09          | WR2 + gate + lognormal execution-time variation | V08              | Non-decision/execution process                          | Retain as diagnostic only                     | Use only after accumulator sanity tests; do not make it the primary explanation yet.            |
| V10          | Representative R0 fixed current                 | V05              | Ablation baseline                                       | Retain as ablation                            | Use only as baseline.                                                                           |
| V11          | Representative R1 group t0_mean                 | V10              | Non-decision time                                       | Retain as ablation                            | Do not use alone; combine only if justified.                                                    |
| V12          | Representative R2 group t0_mean + t0_sd         | V11              | Non-decision/execution variability                      | Retain                                        | Keep in candidate set, but test whether it masks accumulator problems.                          |
| V13          | Representative R3 group WW/readout              | V11              | Accumulation/readout parameters                         | Retain as component                           | Combine with t0 variability only if it improves total score and does not worsen error patterns. |
| V14          | Representative R4 variational evidence noise    | V11              | Evidence variability                                    | Reject as standalone; retain as ablation      | Do not prioritize alone unless paired with a validated accumulator/stopping mechanism.          |
| V15          | Representative R5 combined best                 | V12 + V13        | Non-decision variability + decision readout             | Current retained best diagnostic model        | Retain for reporting, but run accumulator/DDM sanity tests before adding more corrections.      |

        ## 9. Unified behavioral evaluation

        The directly comparable R0-R5 benchmark uses the same representative young_20_29 / older_80_89 subset, same metric family, and no new training. Lower composite score is better.

        | model_name           |   score_total |   score_rt_quantile |   score_caf |   score_accuracy |   score_mechanism |
|:---------------------|--------------:|--------------------:|------------:|-----------------:|------------------:|
| R5_combined_best     |      0.403642 |           0.031558  |    0.137551 |          0.1342  |                 0 |
| R2_group_t0_mean_sd  |      0.433355 |           0.04713   |    0.136597 |          0.1342  |                 0 |
| R3_group_ww_readout  |      0.571558 |           0.0926708 |    0.168011 |          0.1342  |                 0 |
| R4_variational_noise |      0.661644 |           0.141346  |    0.162275 |          0.13554 |                 0 |
| R1_group_t0_mean     |      0.663722 |           0.141762  |    0.163998 |          0.1342  |                 0 |
| R0_fixed_current     |      1.36969  |           0.494746  |    0.163998 |          0.1342  |                 0 |

        Current R5 behavior summary:

        | analysis_group   |   human_accuracy |   model_accuracy |   human_mean_rt |   model_mean_rt |   human_q90_minus_q10 |   model_q90_minus_q10 |   human_incongruent_error_rate |   model_incongruent_error_rate |   caf_binwise_rmse |
|:-----------------|-----------------:|-----------------:|----------------:|----------------:|----------------------:|----------------------:|-------------------------------:|-------------------------------:|-------------------:|
| older_80_89      |           0.9756 |           0.83   |        0.940945 |        0.919169 |                0.5501 |              0.693274 |                      0.0389402 |                       0.341228 |           0.149298 |
| young_20_29      |           0.9494 |           0.8266 |        0.603013 |        0.611934 |                0.275  |              0.3209   |                      0.0832666 |                       0.347078 |           0.125803 |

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

        $$dx_t = v\,dt + \sigma\,dW_t.$$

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
