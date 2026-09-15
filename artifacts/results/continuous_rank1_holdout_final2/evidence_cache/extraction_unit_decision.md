# Extraction Unit Decision

## Selected option

Option C: reconstruct unique full-stimulus images from trial metadata.

## Why

The full raw human trial files do not contain `stimulus_image_path`. They do contain `xpos`, `ypos`, `stimulus_layout`, `target_direction`, and `flanker_direction`, and the repository contains the original bird sprites and background image. That makes full-stimulus reconstruction possible without changing the target/flanker evidence definition or image preprocessing.

Option A is available only for already generated subsets such as `data/age_groups/20-29` and `data/age_groups/80-89`. Option B is not appropriate because the existing evidence cache and layerwise pipeline use the full displayed stimulus rather than independent target/flanker component images.

## Alignment

Each trial receives a deterministic `image_id` from `xpos|ypos|stimulus_layout|target_direction|flanker_direction`. VGG evidence is extracted once per selected unique `image_id` and merged back to all matching trial rows by that ID.

## Missing trials

This run contains 33661 selected trial rows and 33525 selected unique reconstructed stimuli. Evidence coverage is recorded per trial in `evidence_available` and `evidence_missing_reason`.

## Can this support age-group restricted fitting?

True. It supports formal fitting only when all requested decade groups have complete evidence coverage. Pilot runs with `--max-unique-images` are intentionally not sufficient for formal fitting.
