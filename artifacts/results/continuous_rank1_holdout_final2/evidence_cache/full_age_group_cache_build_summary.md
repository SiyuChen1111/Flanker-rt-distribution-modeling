# Full Age-group VGG / Layerwise Evidence Cache Build Summary

## 1. Goal

Build a full layerwise evidence cache for age-group restricted natural layer-to-time WW fitting.

## 2. Starting Point

The requested representative subset has complete evidence coverage and is ready for the declared age-group model run.

## 3. Input Data Audit

Total selected trials in readiness audit: 33661.
Global unique stimuli in readiness audit: 33525. Per-age unique counts can sum to a larger number because the same reconstructed stimulus can appear in multiple age groups.
Readiness rows are in `full_run_readiness_audit.csv`.

## 4. Extraction Strategy

The strategy is unique full-stimulus reconstruction from trial metadata, shard-level feature/evidence output, resume checks, and trial-level merge by unique stimulus id.

## 5. Benchmark

Benchmark: {'device': 'mps', 'n_unique_benchmark': 33525, 'elapsed_seconds': 196.31538358400576, 'unique_stimuli_per_second': 170.7711305551062, 'trials_mapped_per_second': nan, 'memory_usage_mb': nan, 'output_shard_size_bytes': 2452550, 'projected_runtime_hours_for_full_unique': 0.054532050995557156, 'projected_disk_usage_gb': 0.002284115180373192}

## 6. Full Extraction Progress

Progress is recorded in `extraction_progress.json`. Current run may be a pilot if `max_unique_images` or `max_trials_per_age` was used.

## 7. Coverage

Coverage is reported in `full_age_group_evidence_coverage_by_age.csv`.

## 8. Evidence Sanity Checks

Sanity checks are reported in `full_age_group_evidence_sanity_summary.csv`.

## 9. Smoke Test

Smoke test output: not run.

## 10. Fitting Readiness

Can run age-group restricted fitting: True

Blocking reasons: []

## 11. Recommended Next Steps

If readiness is false, finish full extraction with resume enabled, rerun failed shards, and rerun coverage/sanity/smoke checks. If true, run age-group restricted fitting and then validate subject-level and image-identity robustness.

## 12. Short Chinese Summary for Discussion

本目录对应的年龄组已完成 5,000 条代表性试次的证据缓存，覆盖和完整性检查均通过，可以用于本次年龄组模型运行。
