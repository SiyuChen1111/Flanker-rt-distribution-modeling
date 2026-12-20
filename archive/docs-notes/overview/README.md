# Overview Outputs

This folder contains a traceable model overview for the LIM / Flanker RT modeling project.

## Files

- `model_registry.xlsx`: model-version registry, run registry, unified metrics, evidence map, unresolved issues.
- `model_genealogy.mmd`: Mermaid source for the model lineage.
- `model_genealogy.svg` and `model_genealogy.png`: rendered lineage figures generated from the same node/edge data.
- `model_overview_report.md`: full analysis report.
- `model_overview_report.pdf`: PDF export when local tooling succeeds.
- `model_version_review.md`: focused version-by-version review with architecture, result, limitation, and verdict notes.
- `model_version_review.pdf`: readable PDF version of the focused version review.
- `model_version_review.docx`: editable Word version of the focused version review.
- `next_experiments.md`: decisive next experiments and success criteria.
- `evidence_manifest.csv`: claim-to-source manifest.
- `figures/`: copied and newly generated figures used by the overview.
- `scripts/`: generation scripts.

## How to regenerate

From the repository root:

```bash
python overview/scripts/build_overview_artifacts.py
/Users/siyu/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 overview/scripts/render_report_pdf.py
/Users/siyu/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 overview/scripts/build_model_version_review.py
```

The scripts reuse existing result files and do not retrain or overwrite historical checkpoints.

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
