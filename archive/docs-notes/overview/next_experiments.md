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
