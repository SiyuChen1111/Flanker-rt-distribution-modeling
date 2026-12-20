# Archived research materials

This directory retains earlier code, exploratory analyses, result bundles, and project notes that are outside the thesis’s HVENet result spine. Files are organized by their former role rather than presented as current results.

## Main locations

- `code/legacy_scripts/` contains earlier scripts from `code/scripts/` and later experiments outside the thesis reproduction pipeline.
- `code/hvenet/cache_rebuilding/` preserves scripts for rebuilding visual evidence caches from local source images and checkpoints.
- `code/hvenet/historical_audits/` preserves earlier model identity, baseline, and trajectory audits outside the thesis reproduction pipeline.
- `code/legacy_vam/`, `code/legacy_Kar/`, `code/models/`, and `code/tests/` contain older project code and tests.
- `results/` contains historical generated figures, tables, reports, and result bundles formerly under `artifacts/results/`.
- `docs-notes/original-docs/` contains former project documentation.
- `docs-notes/prepublication/` preserves the previous root README, guide, ignore rules, and requirements for reference.
- `docs-notes/prepublication/release_readiness_review.md` preserves an internal cleanup review that described an earlier project state.
- `data_sources/` retains older data loaders and source notes. The associated raw dataset files are excluded below `local-only/`.
- `local-only/` contains local material excluded from Git, such as source data, checkpoints, caches, reference papers, and personal notes. The compact replay caches are kept in their expected paths, while extraction logs, shards, dry runs, and diagnostic notes are grouped under `local-only/research-history/`.

Only compact historical research material is intended for publication from this archive. Raw data, large caches, checkpoints, temporary outputs, thesis-audit working files, and duplicate third-party papers are kept under the ignored `local-only/` location.

Archived results have differing evidence status. Use `artifacts/results/hvenet/` and the current README for the thesis-facing figures and tables.
