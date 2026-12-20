# Serial-Dependence Experiment Index

## Current Conclusion

These experiments have not produced a serial-dependence model that can replace C0v2. C0v2 remains the fixed parent model; every history module is currently a mechanism diagnostic, an exploratory candidate, or an incomplete experiment.

The most reliable new findings come from the human data rather than from an added model mechanism. After an error, the next correct response is slower and the risk of another error is higher; the error-risk association can persist across several trials. Choice and condition history also contain information about RT, but their independent support for error risk is weaker. The current model still produces too few congruent errors, so many outcome-history measures cannot be evaluated reliably.

## Recommended Reading Order

| Order | Experiment | Purpose | Result and status | Main entry |
|---:|---|---|---|---|
| 1 | SD1 persistent recovery vulnerability | Weaken target evidence and strengthen distractor evidence between VGG and Wong-Wang, with a state that persists across trials | Slowed recovery and RT within individual trials, but did not change choices in the real continuous records or produce serial dependence in errors. Exploratory; not retained | [Report](recovery/README.md) |
| 2 | SA1 persistent spatial attention | Narrow the attention window over time in an intermediate VGG layer, with the narrowing state persisting across trials | Changed the spatial representation, but did not jointly produce more fast errors and poorer recovery as expected. It did not proceed to a formal sequence test. Exploratory; not retained | [Report](spatial_attention/README.md) |
| 3 | Low-rank rank-1/rank-2 history | Use a recovery state and a directional state to adjust evidence before Wong-Wang while retaining a right-skewed RT control | Changed only a small number of choices and did not reproduce a stable human-like lag 1-5 decay. Exploratory; not retained | [Report](low_rank/README.md) |
| 4 | Continuous rank-1 holdout check | Compare real and shuffled order in 75 participants and 33,661 continuous records | Validation differences between real and shuffled order were near zero; the model did not meet the promotion criteria | [Report](low_rank/runs/holdout/README.md) |
| 5 | Reassessment of evidence noise and reachability | Test whether zero-mean evidence variability and target-flanker contrast adjustments can recover fast errors | None of the 20 noise candidates or 3 reachability controls met the fixed improvement criteria. The earlier claim that the entire evidence layer had failed was withdrawn | [Report](history_analysis/README.md) |
| 6 | Human three-source history decomposition | Test choice, condition, and outcome history separately | Outcome history had the strongest evidence and was associated with both RT and error risk; choice and condition history mainly supported RT effects | [Report](history_analysis/README.md) |
| 7 | A/B choice-condition routes | Compare timing-only adjustment with evidence adjustment before Wong-Wang | A_choice passed the RT criteria; B_choice also passed but reached the parameter boundary. Condition-history and combined candidates did not pass | [Report](choice_condition/README.md) |
| 8 | Persistent directional choice state | Test whether the directional trace of the previous choice persists across multiple trials | Only the nonpersistent immediate version passed, and its strength reached the boundary. Persistent versions did not reproduce the human direction | [Report](choice_trace/README.md) |
| 9 | Directional gain and early flanker inhibition | Let the previous choice strengthen same-direction evidence and temporarily inhibit the current flanker | None of six history candidates passed. Some RT values improved slightly, but the direction of the choice-history effect was wrong | [Report](gain_inhibition/README.md) |
| 10 | Two-channel relative-evidence diagnostic | Test whether four-direction competition can be compressed to target-versus-flanker relative competition | The other two directions rarely entered the competition, but only about 50.1% of trials completed a decision in the two-channel model, so it cannot replace the four-channel model | [Report](relative_evidence/README.md) |
| 11 | Dual-timescale outcome history | Use a slow vulnerability state for error clustering and a brief awareness state for post-error slowing | Stopped under the 20-minute limit. Every completed candidate was unevaluable because the model produced too few congruent errors; the second half of the experiment was not run | [Interruption note](outcome_history/README.md) |

## Related Side Experiments

These results help locate the problem but are not supported serial-dependence mechanisms.

| Experiment | Result | Relation to this experiment line |
|---|---|---|
| SA2/SA3 spatial-only inhibition | Stronger inhibition further reduced incongruent errors and fast errors | Directly suppressing the flanker does not recover human fast errors |
| CR1 competition recovery | The early RT improvement came from an error in reconstructing time. After correction, it changed only one choice and did not pass the sequence test | The earlier improvement claim was withdrawn; C0v2 remains unchanged |
| LVA1 late visual acceleration | RT-distribution error improved by about 7% in the discovery sample, without independent validation | This changes within-trial timing and does not explain across-trial history |
| M3/M3b right-skewed nondecision time | M3 improved right skew in an age-group screen; M3b was unstable in participant-level validation | This can explain RT shape but not choices or error sequences |
| HLA1 individual speed calibration | RT distributions improved for 56 of 75 participants and all seven age groups | This calibrates individual speed and does not explain flanker competition or serial dependence |

## What This Work Established

- A fixed C0v2 parent model, genuine continuous-trial boundaries, a causal decision time, and censoring rules.
- Separate definitions for choice, condition, and outcome history, avoiding the use of one state for every adjacent-trial effect.
- A common set of numerical checks and figures for RT, CAF, fast errors, error transitions, lag 1-5 effects, capture, and recovery.
- Evidence that target and flanker are the main competing directions in the four-channel representation, along with evidence that removing the other two channels disrupts the decision-completion rate.
- Clear negative results for several specific implementations: simple persistent recovery vulnerability, persistent spatial narrowing, fixed low-rank directional traces, and fixed early flanker inhibition are insufficient to explain the human history effects.

## Unresolved Questions

- The model still produces almost no congruent errors, which makes key outcome-history comparisons frequently unevaluable.
- No history mechanism both preserves the existing RT, CAF, and fast-error behavior and reproduces the human lag 1-5 decay.
- Choice history improves some RT measures, but the present data do not locate the effect in response execution or evidence competition.
- It remains unknown whether the historical task version provided trial-level accuracy feedback, so outcome history cannot be interpreted directly as explicit error awareness.
- The dual-timescale outcome-history experiment was incomplete; its interrupted results must not be reported as a model failure.

## File Retention Rules

The original results have been moved into the short, research-oriented directories above. Use the [migration map](../catalog/paths.csv) to find an old path. Git retains only:

- experiment entry points, shared evaluation scripts, and regression tests;
- one conclusion report for each major experiment;
- small protocols, locked parameters, and core summary tables;
- PDF/SVG mechanism diagrams and small PNG previews.

Large trial-level tables, NPZ caches, full figure galleries, duplicate PNG exports, and repeated trial-run directories remain local generated artifacts and are not included in this commit. The following locations are for provenance or debugging and are not formal reading entries:

- `archive/low_rank/smoke1` through `smoke4`;
- intermediate versions under `archive/continuous_rank1/`;
- intermediate versions under `archive/evidence_screen/`;
- `archive/gain_inhibition/uncapped`;
- `discovery_grid/`, trial-level files, and duplicate-format figures within experiment directories.

## Reproduction Entry Points

Run commands from the repository root. Always specify a new output directory to avoid overwriting saved results.

```bash
python code/scripts/run_candidate_SD1_persistent_target_recovery.py --output-dir <new-dir>
python code/scripts/run_candidate_SD1_persistence.py --output-dir <same-new-dir>
python code/scripts/report_candidate_SD1.py --output-dir <same-new-dir>

python code/scripts/run_low_rank_history_rt_model.py --output-dir <new-dir>
python code/scripts/run_continuous_rank1_holdout.py --output-dir <new-dir>

python code/scripts/reassess_history_evaluation.py --output-dir <new-dir>
python code/scripts/reassess_human_history_sources.py --output-dir <same-new-dir>
python code/scripts/finalize_history_reassessment.py --output-dir <same-new-dir>

python code/scripts/run_choice_condition_history_comparison.py --output-dir <new-dir>
python code/scripts/run_persistent_choice_trace_comparison.py --output-dir <new-dir>
python code/scripts/run_choice_history_gain_inhibition_comparison.py --output-dir <new-dir>
python code/scripts/run_two_channel_relative_evidence_diagnostic.py --output-dir <new-dir>
python code/scripts/run_dual_state_outcome_history_model.py --output-dir <new-dir>
```

The complete SA1 run order is preserved in the [spatial-attention report](spatial_attention/README.md). The shared plotting entry point is `code/scripts/plot_model_evaluation_standard.py`.

## Current Scientific Assessment

The results support across-trial history structure in human behavior, but they do not support adding any tested state directly to the formal Wong-Wang model. The parent model must first produce enough internally generated errors with realistic temporal structure in both congruent and incongruent trials. The slow vulnerability state can then be evaluated again; otherwise, additional history states will repeatedly encounter the same evaluability bottleneck.
