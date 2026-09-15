# Full Age-group Evidence Audit Summary

## Goal

Build a full trial-level VGG / layerwise evidence cache for age-group restricted parameter fitting, without retraining VGG and without changing the evidence or readout definitions.

## Input data

Human trials came from `/Users/siyu/Documents/GitHub/VAM-studying/data/vam_data` and age labels from `/Users/siyu/Documents/GitHub/VAM-studying/data/vam_data/metadata.csv`. The old cache at `/Users/siyu/Documents/GitHub/VAM-studying/artifacts/results/model/diagnostics/layerwise_evidence_cache/layerwise_evidence.npz` was used only for schema comparison.

## Extraction unit decision

The selected strategy is Option C: reconstruct unique full-stimulus images from trial fields, then merge evidence back to trial rows by deterministic `image_id`.

## Cache schema

The new cache preserves old keys such as `evidence_conv3`, `evidence_conv4`, `evidence_conv5`, `evidence_pooled`, `evidence_final`, labels, RT, age group, user id, row indices, and stimulus image path. It also adds `global_trial_id`, `image_id`, `human_correct`, `evidence_available`, and `evidence_missing_reason`.

## Evidence coverage

Selected trial rows: 33661.
Selected unique reconstructed stimuli: 33525.
Evidence coverage: 1.000000.
Can run age-group restricted fitting: True.

## Computational notes

Device: `mps`.
Batch size: 64.
Dry run: False.
Resume: False.
Max unique images: None.
The full dataset has millions of mostly unique stimulus configurations, so full extraction should be run as a long job with `--resume` and a suitable accelerator if available.

## Smoke test

Smoke testing was not requested. If present, results are saved in `smoke_test_fixed_candidate_summary.csv`.

## Recommended next step

Run age-group restricted fitting against this complete cache and validate the trial-level outputs.
