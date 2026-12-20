# Data and local inputs

Participant-level records, generated datasets, feature caches, checkpoints, and run outputs stay in local folders outside the published file set. The full reproduction command expects the following local files.

## Full replay inputs

- `data/vam_data/metadata.csv`
- `data/vam_data/user*df.csv`
- `archive/results/current/c0v2/baseline/data/c0v2_all_age_trial_level_predictions.csv`, the frozen 35,000-row C0v2 parent prediction table
- `artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000/evidence_cache/representative_subset_layerwise_evidence.npz`
- `artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000/manifests/representative_subset_trial_to_stimulus_mapping.csv`
- `artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000/manifests/representative_subset_unique_stimuli.csv`
- `artifacts/results/current/all_age/evidence_cache/` full evidence caches and metadata for ages 30–39 through 70–79

The VAM participant dataset and accompanying article are available from the [Zenodo record](https://doi.org/10.5281/zenodo.10775513) and [eLife article](https://doi.org/10.7554/eLife.98351.3). Retrieve the source files directly and follow the source dataset’s terms.

In this working copy, the evidence-cache paths above are compatibility links to ignored local files under `archive/local-only/unversioned-historical-results/`. The replay folders contain only the cache payloads and mappings it reads. Older extraction logs, shards, dry runs, and diagnostic notes are kept separately under `archive/local-only/research-history/` and are excluded from Git. A fresh clone must obtain or rebuild the caches at the expected paths before running the full replay.

## Rebuilding visual evidence caches

- `data/age_groups/20-29/train_data.csv`
- Stimulus images and mappings referenced by the age-group records
- `artifacts/checkpoints/test/stage1/best_model.pth`, the VGG stage-1 checkpoint used by evidence extraction
- Source participant records and feature-cache inputs for the earlier cache-building scripts preserved in `archive/code/hvenet/cache_rebuilding/`

The model replay uses previously extracted evidence and does not rebuild it. The earlier cache-building scripts are preserved under `archive/code/hvenet/cache_rebuilding/`. Rebuilding caches from source images requires the files listed here. The checkpoint is about 385 MB and stays local. The packaged figures and aggregate tables can be exported with `--mode figures` without these inputs.

## Local outputs

Write reproduction outputs below `data/local_runs/`. Git leaves these run directories on the local machine.
