# Reproducing the reported results

## Exporting the packaged thesis assets

The `figures` mode copies the thesis-facing figures and tables into a new output directory, then writes a manifest with source hashes and each asset’s provenance. This mode exports the packaged assets without rerendering figures or recalculating tables.

```bash
python code/hvenet/00_reproduce.py --mode figures --output-dir data/local_runs/hvenet-figure-export
```

Figure 1 and Appendix Figure A1 are provided as thesis-v7 images. Figure 2 and Figure 3 include aggregate plotting tables. Figure 4 combines the project’s age summary with the VAM comparison from Jaffe et al. (2025), Figure 2G, attributed in the thesis as CC BY 4.0. Tables A7 and A8 are transcribed from thesis v7 because an independently verifiable source table was not found. The original thesis document is not included because it contains personal and administrative information.

## Replaying the model from frozen evidence

```bash
python code/hvenet/00_reproduce.py --mode full --output-dir data/local_runs/hvenet-full-reproduction
```

The command runs four numbered stages in order. `01_baseline.py` creates the human/output-lapse baseline, `02_simulate.py` replays HVENet, `03_validate.py` runs component checks, and `04_verify.py` verifies the results. Each result is written beneath the requested output directory. Existing directories are not overwritten.

The run uses fixed inputs and previously computed VGG features. The participant records, C0v2 parent table, and feature caches are listed in `data/README.md`. The C0v2 parent table must have 35,000 rows, selected as 5,000 representative trials for each of seven age groups. The full component-validation step also requires representative-subset evidence caches and full evidence caches for the five middle age groups. Rebuilding visual evidence caches requires additional image data and the VGG checkpoint listed in the data guide.

## Interpretation and verification limits

- HVENet denotes the thesis model, implemented as the frozen C0v2 decision/evidence backbone with the M1-C output-lapse layer.
- The output lapse probability is 0.019, applied only to crossed congruent trials after internal commitment. Incongruent decisions are preserved from C0v2.
- A non-crossing trial is a censoring sentinel, not an observed reaction time. The single such trial in ages 70–79 is excluded from model reaction-time summaries.
- Cross-validation evaluates components conditional on frozen visual representations and historical model selection. Its scope covers component checks within the established image-to-decision pipeline.
- Tables A7 and A8 have no separate result files in the repository to independently reproduce their values. The export manifest marks them as transcribed thesis tables.

## Data source

The VAM participant dataset is distributed with the [Zenodo record](https://doi.org/10.5281/zenodo.10775513) and described in the [eLife article](https://doi.org/10.7554/eLife.98351.3). Obtain data directly from the source and follow its terms. Participant-level data and large model assets remain local.
