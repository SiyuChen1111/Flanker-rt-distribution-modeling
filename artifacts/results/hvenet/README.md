# HVENet thesis figures and tables

This folder contains the figures and tables reported in 陈思羽’s thesis v7, plus aggregate data tables that support selected plots and checks.

## Figures

- `figures/Figure_1_architecture.png` and `figures/Figure_A1_channel_dynamics.png` are images extracted from thesis v7.
- `figures/Figure_2_caf.png` and `figures/Figure_3_rt_distributions.png` are thesis figures. Their plotted aggregate values are retained in `tables/figure_2_caf_source.csv` and `tables/figure_3_density_source.csv.gz`.
- `figures/Figure_4_age_comparison.png` is the thesis composite. The VAM panel is attributed in the thesis to Jaffe et al. (2025), Figure 2G, under CC BY 4.0. The project’s corresponding aggregate tables are in `tables/figure_4_age_summary.csv` and `tables/figure_4_age_comparison_source.csv`.

## Tables

- `table_1.csv`, `table_2.csv`, and `table_A1.csv` through `table_A8.csv` are transcriptions of the thesis tables.
- `table_A5.csv` can be compared with `supplementary_paired_ablation_contrasts.csv`.
- `table_A7.csv` and `table_A8.csv` have no independently verifiable source result tables in the repository. They are preserved as reported in thesis v7.
- `supplementary_aggregate_metrics.csv`, `age_group_timing_parameters_by_group.csv`, and `human_congruent_output_confusion_matrix.csv` are aggregate model and validation summaries. They contain no trial-level participant records.

The thesis DOCX is kept outside the repository because it contains personal and administrative information. `python code/hvenet/00_reproduce.py --mode figures --output-dir <new-directory>` exports these packaged assets with a hash and provenance manifest. The command copies the figures and tables without recalculating them.
