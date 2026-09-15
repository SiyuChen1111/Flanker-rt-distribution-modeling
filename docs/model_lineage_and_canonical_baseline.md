# Model Lineage and Canonical Baseline

## Why this document exists

The repository retains several useful generations of model and readout experiments. Their results remain reproducible, but their behavioral definitions are not interchangeable. This document fixes one meaning of a model decision so future comparisons do not accidentally mix historical choices with current RTs.

## Decision

The repository has one causal canonical parent baseline:

- **C0v2 — `C0v2_causal_commitment_baseline`**. With zero-based indexing, the first qualifying sustained window begins at `window_start_step`; its causal commitment is the inclusive completion `window_start_step + sustained_k - 1`. Choice is the winner of that completed window and decision time is `commitment_step × 10 ms`; observed model RT adds the unchanged non-decision time.

The former **C0 — `C0_canonical_choice_rt_baseline`** is a **SUPERSEDED CANONICAL CANDIDATE — start-of-window timestamp semantics**. It is retained unchanged for provenance. With `sustained_k=2`, its recorded step `t` depended on sample `t+1`, so it failed the strict causal identity gate and is not a valid parent for future work.

The frozen historical comparator is:

- **M0 — `M0_fast_error_baseline`**. This is the retained `best_model_R5_combined_best` package. Its RT uses sustained crossing, but its choice is the channel with the largest value over the full trajectory. It is preserved for reproduction and audits only and is not a valid parent for new model development.

The machine-readable definition is `configs/canonical_baseline_manifest.json`. Future D0/reference evaluations and M1 sensory-variability work must start from that manifest and call `code/scripts/canonical_choice_rt.py::apply_canonical_readout`. They must not consume the historical `pred_choice` returned by the low-level trajectory utility.

## Three-level lineage

| Level | Role | Included model families and results | Allowed use |
|---|---|---|---|
| A | Archive / exploratory | Published-VAM reproduction; DMC/Var-WW; M3/time-gap; dual-route, uncertainty, response-level, schedule-search, and other diagnostics under `artifacts/results/diagnostics/`, `organized/`, `repro_legacy_interim/`, and non-promoted result folders | Provenance, hypothesis generation, or explicit comparison only |
| B | Historical frozen baseline | `M0_fast_error_baseline`; implementation lineage in `run_representative_extreme_age_subset_fitting.py`; retained result `best_model_R5_combined_best`; reconstruction/audits in `run_r5_supervisor_followup.py` and `run_frozen_m0_h1_h6_and_trajectory_audit.py` | Reproduction and audit only; never a parent baseline |
| C | Canonical baseline | `C0v2_causal_commitment_baseline`; causal identity result `c0v2_causal_commitment_baseline_20260813_v2`; canonical readout wrapper; all-age result as a supporting extension | Sole parent for new model branches and canonical reference evaluation |

The all-age package has the stable result name `C0_all_age_diagnostic_extension`. It is an in-sample extension of the C0 decision semantics, not a separate canonical parent. The original schedule search is provenance for C0's already selected fixed schedule; rerunning that search is not part of baseline evaluation.

### D0 rule-harmonization result

The isolated `M0_SC_reference` audit applies the current choice rule to the frozen historical M0 trajectories without changing any RT, parameter, trial, or trajectory. It changes 26.53% of all choices, entirely among incongruent trials, and raises the incongruent error rate from 34.4% to 83.7%. It leaves the zero congruent-error failure unchanged and materially worsens H2-H4 distances. D0 is therefore classified as **C: important signatures materially worsen**.

This means the historical M0 trajectories were behaviorally dependent on post-decision recovery. It does not invalidate the current rule; it shows that changing the rule without rebuilding upstream timing is not a viable model. D0 remains an isolation audit under `artifacts/results/d0_choice_rule_harmonization_audit_20260813/`. Future M1 work must branch from fixed C0, not from `M0_SC_reference`.

### Superseded C0 audit result

The historical audit under `artifacts/results/c0_canonical_h1_h6_audit_20260813/` is invalidated for canonical evidence because C0 later failed the strict identity gate. It remains provenance only; its behavioral scorecard must not be revived.

### C0v2 causal identity result

The result under `artifacts/results/c0v2_causal_commitment_baseline_20260813_v2/` replays the same 10,000 fixed core trials without tuning. All trials pass event consistency, post-commitment mutation invariance, prefix sufficiency, and sustained-window validity. Choices are preserved exactly and core RTs move by one 10 ms step. The seven-age descriptive extension preserves all choices and accuracies; its existing 0.27 decision-time scale converts the raw 10 ms correction to 2.7 ms for the 34,999 crossed trials. The single no-crossing trial remains censored. Congruent errors remain zero. This is a semantic correction, not Model M1.

The C0 congruent diagnosis is CASE A: no incorrect channel leads before commitment. Among incongruent trials, 96.9% begin with an incorrect leader and 93.8% of those are corrected before commitment. Every wrong commitment later shows internal target recovery, but this is explicitly post-commitment and never changes behavior. The audit recommends low-amplitude sensory/evidence variability as the first M1 candidate, with H3 and incongruent accuracy as strict preservation guardrails; it does not implement M1.

### C0 result scopes

| Result identity | Role | Coverage | Timing definition | Use |
|---|---|---|---|---|
| `C0_core` | Defines the canonical parent model | `20-29` and `80-89`, 5,000 trials each | Original fixed C0 selected result | Branch point for D0/reference evaluation and M1 |
| `C0_all_age_diagnostic_extension` | Preferred descriptive C0 result across ages | Seven groups, 5,000 trials each | Same choice and crossing events; raw decision time multiplied by `0.27`, then age-specific non-decision time | Age-pattern reporting and diagnostic figures only |

The all-age calibration does not alter VGG evidence, Wong-Wang trajectories, choices, readout steps, or crossing status. Because the scale and non-decision-time values were selected on the evaluated representative trials, this extension is not held-out evidence and does not establish a causal age mechanism. Its machine-readable definition is `configs/c0_all_age_diagnostic_extension.json`.

## Exact C0v2 definition

### Inputs and accumulator

- VGG16 evidence from `conv3`, `conv4`, `conv5`, `pooled`, and `final`.
- `per_layer_gap_scale` normalization and 80 time steps of 10 ms.
- Four mutually competitive Wong-Wang channels, deterministic AMPA noise setting, and seed `20260530`.
- Young group: gain `0.8`, threshold `0.12`, margin `0.00`, two-step sustained crossing, minimum decision time `0.00` s.
- Older group: gain `0.8`, threshold `0.14`, margin `0.02`, two-step sustained crossing, minimum decision time `0.00` s.
- Fixed group schedules and non-decision-time values are recorded in the canonical manifest and the selected result tables.

### Decision event

At each time step, the accumulator channels are ranked. A step qualifies when the winning state is strictly above threshold and its lead over the runner-up is at least the configured margin. For `sustained_k = 2`, the same channel must remain the winner and satisfy both tests for two consecutive steps. The earliest qualifying window is selected; its inclusive final sample is the decision event.

The recorded choice is the winner of that completed window. With zero-based indexing, `commitment_step = window_start_step + sustained_k - 1`; decision time is `commitment_step * 0.01 s`, and model RT is decision time plus non-decision time. Later states cannot revise choice or time. A trial without a qualifying step is marked as not crossed; its final-step time is only a censoring sentinel and must not be interpreted as an observed RT.

### Fixed identity and execution

- Canonical readout API: `code/scripts/canonical_choice_rt.py::apply_canonical_readout`.
- Accumulator: `code/scripts/vgg_wongwang_lim.py::WongWangMultiClassDecision`.
- Fixed result package: `artifacts/results/r5_choice_coupled_schedule_optimization_20260803/`.
- Fixed manifest: `configs/canonical_baseline_manifest.json`.
- All-age result-extension manifest: `configs/c0_all_age_diagnostic_extension.json`.
- Read-only evaluation: `python code/scripts/reproduce_presentation_model.py --group all --analysis-only`.
- Read-only all-age validation: `python code/scripts/validate_c0_all_age_diagnostic_extension.py`.
- Semantic tests: `pytest tests/test_canonical_choice_rt_baseline.py`.

### C0 result figures

- Two-group mechanism-defining CAF/delta result: `artifacts/results/r5_caf_delta_curves_20260803/current_model_caf_and_delta_overview.png`.
- Two-group RT distribution: `artifacts/results/r5_rt_distribution_kde_20260803/observed_vs_model_rt_kde.png`.
- Seven-group CAF: `artifacts/results/all_age_groups_20260806/all_age_model_update_20260807/figures_publication/all_age_caf_updated_model.png`.
- Seven-group RT distributions: `artifacts/results/all_age_groups_20260806/all_age_model_update_20260807/figures_publication/all_age_rt_distribution_updated_model.png`.
- Seven-group timing-calibration boundary: `artifacts/results/all_age_groups_20260806/all_age_model_update_20260807/figures_publication/condition_rt_alignment_before_after.png`.

`run_r5_choice_coupled_schedule_optimization.py` records how the fixed C0 schedule was selected. It now uses the canonical wrapper, but it remains an optimization/provenance script and is not the entry point for later M1 work.

## Full-trajectory choice audit

The search covered code, tests, configuration, documentation, and README references to `trajectory_max_choice` and `compute_legacy_choice_logits`. A second syntax-level scan searched for time-axis `max`/`amax` followed by class `argmax`, so equivalent implementations without those names were also checked. The classification below is exhaustive for the explicit symbols and the equivalent whole-trajectory implementations found at consolidation time.

| File | Classification | Reason and restriction |
|---|---|---|
| `code/scripts/vgg_wongwang_lim.py` | UTILITY | Defines the legacy whole-trajectory logits helper. It remains available for reproduction but is not imported by the canonical readout. |
| `code/scripts/analyze_layerwise_evidence_ww.py` | UTILITY / POTENTIAL BUG IF REUSED | Low-level `run_ww` returns a historical full-trajectory `pred_choice`. Canonical callers must overwrite it through `apply_canonical_readout`; direct use is not canonical. |
| `code/scripts/optimize_natural_layer_to_time_rt_shape.py` | UTILITY | Shared core supports both rules for comparisons. Its legacy switch is intentionally hidden by the canonical wrapper. |
| `code/scripts/train_age_groups_efficient.py` | LEGACY / ARCHIVE | Historical stage-2 training and evaluation uses whole-trajectory choice logits. It is outside C0 and must not seed new branches. |
| `code/scripts/train_dmc_var_ww_smoke.py` | LEGACY / ARCHIVE | Exploratory DMC/Var-WW smoke training contains an equivalent time-maximum choice implementation. It belongs to lineage level A. |
| `code/scripts/train_variational_ww_smoke.py` | LEGACY / ARCHIVE | Exploratory variational-WW smoke training contains the same equivalent time-maximum choice implementation. It belongs to lineage level A. |
| `code/scripts/analyze_natural_layer_to_time_readout_rt_patterns.py` | LEGACY / ARCHIVE | Historical comparison labels and exploratory readout analysis, not the canonical path. |
| `code/scripts/run_r5_supervisor_followup.py` | LEGACY / ARCHIVE | Explicit frozen-R5 reconstruction. Its legacy rule is required for historical fidelity. |
| `code/scripts/run_representative_readout_caf_mechanism_diagnostic.py` | LEGACY / ARCHIVE | Explicit diagnostic of the retained historical model. |
| `code/scripts/run_frozen_m0_h1_h6_and_trajectory_audit.py` | LEGACY / ARCHIVE | Explicit M0 audit-only reproduction. |
| `code/scripts/run_r5_choice_rule_alignment_audit.py` | UTILITY | Deliberately computes both rules to expose their disagreement. It is not a production model path. |
| `code/scripts/write_model_identification.py` | UTILITY | Documentation generator describing the historical/canonical distinction. |
| `configs/presentation_model.json` | LEGACY / ARCHIVE | Mixed historical presentation manifest retained for provenance; superseded for canonical work by `canonical_baseline_manifest.json`. |
| `tests/test_r5_choice_rule_alignment_audit.py` | UTILITY | Synthetic comparison test that explicitly verifies the legacy/canonical difference. |

No whole-trajectory choice occurrence is classified as CANONICAL. Other `argmax(axis=1)` matches were class selection on a single state, first-crossing lookup, summary measurement, or archived alternative mechanisms rather than a maximum across the full time axis. The active C0 provenance script may receive a legacy `outputs["pred_choice"]` field from `run_ww`, but it immediately passes the trajectory through the canonical wrapper; the wrapper recomputes choice at `readout_step` and verifies both choice and decision time before returning.

## Leakage controls and tests

The canonical wrapper has no `choice_rule` argument, always requests `winner_at_readout`, and raises an error if the returned choice, rule label, or decision time is inconsistent with the recorded readout step. The canonical result validator rejects missing event columns, a non-canonical rule label, or decision times that do not equal the event index times 10 ms.

Focused tests verify:

1. the first qualifying sustained crossing defines the event;
2. the winner at that event is the recorded choice;
3. decision time comes from the same event;
4. changing all post-decision states cannot change choice or decision time;
5. threshold, margin, sustained-window length, and minimum decision time are enforced;
6. a fixed seed produces identical inputs and outputs; and
7. an early wrong winner followed by later target recovery produces different historical and canonical choices, with C0 retaining the early committed winner.

## Repository reading order

1. `README.md` for the scientific scope and canonical-model notice.
2. `configs/canonical_baseline_manifest.json` for the exact fixed C0 identity.
3. This document for lineage and restrictions.
4. `docs/PRESENTATION_MODEL_MANIFEST.md` for detailed evidence and figure provenance.
5. `artifacts/results/ARTIFACT_DOCS_INDEX.md` before interpreting older generated reports.

Historical and exploratory files were indexed rather than moved or deleted. This preserves reproducibility while making the active path explicit.

## Future model-development rule

The choice/RT rule is infrastructure, not a parameter to tune while testing a new mechanism. A future model must branch from C0, change one mechanistic factor, run the full H1-H6 regression audit, and then be retained or rejected. Testing an alternative decision rule would require a separately declared study rather than a silent change inside M1 or M2.

The required sequence is `C0 -> one mechanistic change -> full H1-H6 audit -> retain/reject`. Historical M0 remains a retrospective comparator and cannot be used as the parent of M1.
