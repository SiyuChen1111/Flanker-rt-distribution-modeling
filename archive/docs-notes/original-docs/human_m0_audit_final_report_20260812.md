# Human H1-H6 and Frozen M0 Final Audit

## Scope

This report completes the three requested phases without modifying M0 or creating Model M1. Human targets use all 75 metadata-linked LIM participants and all valid trials. M0 is the retained two-group, 10,000-trial `best_model_R5_combined_best` diagnostic package, renamed `M0_fast_error_baseline` only for explicit versioning. It is not a full-cohort or held-out fit.

## Human preprocessing

- Raw trials: 3,229,416; retained valid trials: 3,208,423.
- Repository-defined exclusions: 9,491 RTs below 250 ms or nonfinite; 11,502 participant-level 10-MAD RT outliers.
- No missing responses, other required fields, invalid response/stimulus codes, or duplicate participant-session-trial keys were found.
- No explicit practice or timeout flag exists. All supplied gameplay sessions were retained. No minimum participant trial-count exclusion was added.
- Available fields and participant inventory are recorded in the human audit output. Accuracy and congruency were recomputed from response, target, and flanker directions.

## Frozen human targets

| Signature | Human estimate | 95% participant-bootstrap interval | Status | Frozen metric |
|---|---|---|---|---|
| H1 | congruent error 0.019; repeated-stimulus inconsistency 0.057 | [0.016, 0.022]; [0.049, 0.066] | CONFIRMED | participant error rate and exact-stimulus response-pair inconsistency |
| H2 | RT cost 0.075 s; accuracy cost 0.057 | [0.070, 0.081]; [0.050, 0.065] | CONFIRMED | within-participant condition contrasts |
| H3 | CAF slope 0.449; slow-fast accuracy 0.160 | slope [0.380, 0.519] | CONFIRMED | participant quintile CAF at actual RT coordinates |
| H4 | delta slope 0.192; late-early cost 0.056 s | slope [0.171, 0.211] | CONFIRMED | participant correct-trial delta curve at actual RT coordinates |
| H5 | correct RT skew 1.590 congruent, 1.089 incongruent | [1.540, 1.638]; [1.050, 1.132] | CONFIRMED | empirical quantiles, skew, tails, Wasserstein distance |
| H6 | error-correct RT: -0.022 s congruent, -0.091 s incongruent; interaction -0.069 s | [-0.033, -0.013]; [-0.099, -0.083]; [-0.077, -0.061] | CONFIRMED | participant contrasts with at least 20 errors per condition |

No arbitrary model-pass tolerance was created. Empirical targets, directions, curves, and uncertainty are frozen; later model tolerances remain unfrozen.

Exact stimuli repeat sufficiently often in the full human data, so repeated-stimulus stochasticity is estimable. This result is separate from the finding that congruent errors are rare.

## Exploratory serial dependence

Human behavior shows several participant-level sequential associations: after an error, current RT is 0.096 s slower and error probability is 0.050 higher; one-SD longer previous RT predicts 0.017 s longer current RT and 0.004 lower error probability; response repetitions are 0.024 s faster but error probability is 0.012 higher. Previous congruency/target-flanker relation and the previous-by-current congruency term have small RT associations. These are exploratory, not promoted to H1-H6. They justify later confirmatory work but do not displace the direct M0 Case A diagnosis or make serial carry-over the first intervention.

## Human/VAM/M0 result

The machine-readable unified scorecard is `artifacts/results/archive/baselines/m0/human_vam_m0_scorecard.csv`. VAM entries are the qualitative published statuses frozen in the criteria document, not a new VAM rerun. M0 distances use human trials matched to M0's existing subset.

- H1: M0 has zero congruent errors versus matched human 0.013. A matched repeated-stimulus distance is not estimable because the M0 subset has only one repeated pair.
- H2: direction is preserved, but M0 overstates RT cost (0.109 versus 0.065 s) and accuracy cost (0.336 versus 0.057).
- H3: M0 has the desired positive CAF direction but remains quantitatively distant (curve RMSE 0.272; slope 0.332 versus 0.392 matched human).
- H4: direction is preserved but M0 overstates the delta slope (0.285 versus 0.182; curve RMSE 0.057 s).
- H5: condition Wasserstein distances are 0.038 s congruent and 0.057 s incongruent; this remains a representative-subset result.
- H6: congruent error RT is not estimable for M0. Incongruent errors are faster, but the contrast differs from matched humans.

M0 therefore improves the published VAM H3 failure directionally, but it does not yet preserve H2/H4 quantitatively and fails H1. It should not be described as a broadly successful final model.

## Congruent-error mechanism

Frozen replay matched 100% of saved choices and all decision times to numerical precision. M0 uses the historical whole-trajectory choice rule; this is reproduced only to audit the frozen baseline. Future fits must continue to use the sustained-crossing winner rule required by the current project guide.

Across 5,011 congruent M0 trials:

- errors: 0;
- any wrong state ever exceeded the correct state: 0;
- wrong first meaningful leader: 0;
- mean wrong-state peak: 0.0966;
- median remaining distance from wrong peak to threshold: 0.0426;
- minimum observed remaining distance: about 0.0226;
- `pC = P(final correct | first meaningful state wrong)`: not estimable because no wrong entry occurred;
- `pE = P(final wrong | first meaningful state correct)`: 0.

Across 4,989 incongruent trials, every trial began with a wrong meaningful leader and 65.6% were ultimately corrected. Fast errors had larger wrong-state peaks than fast or slow correct trials. Thus the recurrent model can correct a wrong entry, but congruent evidence never creates such an entry.

The best-supported diagnosis is **CASE A**: wrong states almost never become competitive under congruency. This is not primarily a threshold-crossing or over-correction failure because the wrong state does not first reach a competitive regime.

## First Model M1 proposal

The first experiment should add one low-amplitude sensory/evidence-variability factor, with every other M0 component held fixed. It targets H1 using the smallest intervention that can create trial-to-trial differences inside sensory/decision processing rather than appending random response flips.

Required guardrails are H3 CAF first, then H2 congruency effects, H4 delta shape, H5 RT distributions, H6, mean RT, accuracy, and threshold-crossing coverage. Every candidate must recompute all H1-H6. Evaluate variants as a Pareto set using H1 human distance versus H3 human distance. Starting-state variability is second priority, threshold variability third, serial carry-over only after confirmatory analysis, and lapse/random response last.

No Model M1 was implemented. M0 evidence, Wong-Wang parameters, thresholds, starting states, RT mappings, choices, and saved artifacts were not modified.
