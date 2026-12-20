# Human Signature Targets v1.0

Status: FROZEN Human Signature Targets v1.0. Source: full 75-participant LIM human dataset. Model outputs were not used.

## Shared rules

- Trials: all supplied gameplay trials after the repository-defined RT filter (RT >= 250 ms and participant-level absolute deviation < 10 MAD); no 25,000-trial model cap.
- Participants: all 75 metadata-linked participants; no participant exclusions.
- Grouping: participant-first estimates; age groups are descriptive only in this H1-H6 audit.
- Uncertainty: 5,000 participant bootstrap samples with seed 20260812.
- Later model tolerances: **TOLERANCE NOT YET FROZEN**. Human estimates and uncertainty intervals are not model pass bands.

## H1

- Operationalization: participant congruent error rate; pooled estimate is secondary. Direct repeat metric uses unordered presentation pairs within participant and exact stimulus tuple `(target, flanker, layout, x, y)`.
- Human target: participant-mean congruent error rate 0.019, 95% CI [0.016, 0.022]; participant-mean repeated-stimulus different-response probability 0.057, 95% CI [0.049, 0.066].
- Qualitative target: responses are non-deterministic; direct same-stimulus decision stochasticity is estimable and present.
- Later evaluation metric: error-rate difference and repeated-stimulus inconsistency difference.
- Frozen: operationalization, empirical estimates, uncertainty, and direction. Tolerance not frozen.

## H2

- Operationalization: within-participant correct-trial mean RT difference `incongruent - congruent`; accuracy difference `congruent - incongruent` on all valid trials.
- Human target: RT effect 0.075 s, 95% CI [0.070, 0.081]; accuracy effect 0.057, 95% CI [0.050, 0.065].
- Qualitative target: incongruent trials are slower and less accurate.
- Later evaluation metric: absolute effect differences for RT and accuracy.
- Frozen: operationalization, estimates, uncertainty, and direction. Tolerance not frozen.

## H3

- Operationalization: within-participant incongruent trials sorted into five equal-count RT bins; retain actual bin mean RT and bin accuracy. Slope is ordinary least squares across each participant's five actual RT coordinates.
- Human target: participant-mean CAF slope 0.449 accuracy/s, 95% CI [0.380, 0.519]; fastest accuracy 0.816; slowest-minus-fastest 0.160.
- Qualitative target: lower accuracy among fastest incongruent responses with overall recovery; strict bin-by-bin monotonicity is not required.
- Later evaluation metric: slope difference, fast-slow contrast difference, and five-point curve RMSE using actual RT coordinates.
- Frozen: full empirical curve and listed metrics. Tolerance not frozen.

## H4

- Operationalization: correct congruent and incongruent trials separately sorted into five equal-count bins within participant; subtract corresponding bin means and plot against their actual mean RT.
- Human target: participant-mean delta slope 0.192, 95% CI [0.171, 0.211]; latest-minus-earliest cost 0.056 s.
- Qualitative target: the RT congruency cost increases across the RT distribution.
- Later evaluation metric: slope difference and five-point curve RMSE.
- Frozen: empirical curve, metrics, uncertainty, direction. Tolerance not frozen.

## H5

- Operationalization: empirical correct-trial RT distributions separately by congruency, summarized per participant by mean, median, SD, skewness, q10/q25/q50/q75/q90/q95/q99, q95/q50, and upper/lower spread ratio. Error distributions are secondary and require at least 20 trials per cell.
- Human target: participant-mean correct-trial skewness 1.590 congruent and 1.089 incongruent; the complete frozen quantile table is `human_H5_RT_quantiles.csv`.
- Qualitative target: both correct-trial distributions are positively skewed and long-tailed, with condition-dependent shape.
- Later evaluation metric: quantile error, skewness difference, tail-ratio difference, and Wasserstein distance.
- Frozen: empirical distributions and summaries. Tolerance not frozen.

## H6

- Operationalization: participant mean `error RT - correct RT` separately by congruency and their interaction; primary inclusion requires at least 20 errors in each congruency cell. Thresholds 5, 10, and 50 are retained as sensitivity checks.
- Human target: among 75 eligible participants, congruent contrast -0.022 s, 95% CI [-0.033, -0.013]; incongruent contrast -0.091 s, 95% CI [-0.099, -0.083]; interaction -0.069 s, 95% CI [-0.077, -0.061].
- Qualitative target: errors are faster than correct responses, with a stronger fast-error relationship on incongruent trials.
- Later evaluation metric: both condition contrasts, interaction difference, and condition-specific distribution distance.
- Frozen: primary threshold, estimates, uncertainty, and empirical direction. Tolerance not frozen.
