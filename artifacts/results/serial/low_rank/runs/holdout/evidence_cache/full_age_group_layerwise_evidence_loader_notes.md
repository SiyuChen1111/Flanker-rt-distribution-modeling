# Full Age-group Evidence Loader Notes

The memory-safe full extraction path writes unique-stimulus evidence shards under `shards/`.
Each shard contains `unique_stimulus_id`, `evidence_conv3`, `evidence_conv4`, `evidence_conv5`,
`evidence_pooled`, `evidence_final`, `extraction_status`, and `error_message`.

`full_age_group_layerwise_evidence_metadata.csv` maps each trial to `image_id`
(`unique_stimulus_id`) and `feature_shard_id`. For small/pilot runs the script also writes
`full_age_group_layerwise_evidence.npz` with repeated trial-level evidence for compatibility
with the older pipeline.

For a very large full run, prefer a future fitting loader that joins trial rows to shard rows
on demand instead of materializing repeated trial-level evidence in memory.
