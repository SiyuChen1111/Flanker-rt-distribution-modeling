# HVENet

**HVENet** is the name used in 陈思羽’s undergraduate thesis, *视觉冲突抑制的动态计算机制*. The thesis model is the project’s C0v2 decision/evidence backbone with the M1-C congruent-only output-lapse layer. The public-facing name follows the thesis, while the code keeps historical names where they identify the implementation lineage.

This repository contains the model code, configuration, thesis figures, and result tables. Participant-level source data, large feature caches, and model checkpoints remain local and are described in `data/README.md`.

## Thesis results

The model adds a congruent-only output lapse with probability λ = 0.019 after the internal decision is committed. Its incongruent decisions and reaction times remain those of the frozen C0v2 backbone. The analysis uses ten fixed simulation seeds and seven age groups. One non-crossing trial in ages 70–79 is treated as censored and excluded from model reaction-time summaries.

The thesis reports human and HVENet error rates of 1.879% and 1.857% for congruent trials, and 7.629% and 6.886% for incongruent trials. Interpret these results alongside the model’s unresolved age-specific and reaction-time patterns. The held-out component checks evaluate components conditional on historically frozen visual representations and model choices.

Figures and tables are in [`artifacts/results/hvenet/`](artifacts/results/hvenet/). Table A7 and A8 are transcribed from thesis v7 because no independently verifiable source result tables were found. Figure 1 and Appendix Figure A1 are thesis-provided images. Figures 2 and 3 include aggregate source tables. Figure 4 includes the published VAM comparison and is attributed in the result manifest.

## Reproduce

To export the packaged figures, tables, and their source manifest into a new directory:

```bash
python code/hvenet/00_reproduce.py --mode figures --output-dir data/local_runs/hvenet-figure-export
```

To rerun the model and supplementary validation from the frozen caches and local inputs described in [`data/README.md`](data/README.md):

```bash
python code/hvenet/00_reproduce.py --mode full --output-dir data/local_runs/hvenet-full-reproduction
```

The full run follows the numbered stages in `code/hvenet/`: baseline validation, HVENet simulation, component validation, and result verification.

The full run uses the archived 35,000-row C0v2 parent prediction table, participant records, and precomputed evidence caches. Rebuilding those caches requires the original images and a VGG checkpoint. Those large inputs remain local. See [`docs/REPRODUCING_RESULTS.md`](docs/REPRODUCING_RESULTS.md) for the expected paths and scope.

## Contents

- `code/hvenet/` contains the five numbered reproduction entry points. Their supporting model and analysis modules are grouped in `code/hvenet/support/`.
- `configs/hvenet.json` records the paper model and reported settings.
- `artifacts/results/hvenet/` contains thesis figures and summary tables.
- `archive/` contains earlier audits and cache-building scripts outside the frozen-input reproduction path, plus historical results. Local data, checkpoints, and caches are excluded.

The code is released under the MIT License. Archived third-party material may have separate terms. See [`LICENSE`](LICENSE).
