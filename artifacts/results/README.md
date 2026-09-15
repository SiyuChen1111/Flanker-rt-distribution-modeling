# Results

Results are organized by research question rather than by script name or run date. For a first review, use the following reading order.

| Entry | Contents | Recommended use |
|---|---|---|
| [current](current/README.md) | Fixed C0v2 parent model and seven-age-group reference | Identify the current comparison baseline |
| [human](human/README.md) | Human RT, error patterns, age effects, and history effects | Identify the behavior the model must explain |
| [serial](serial/README.md) | Complete serial-dependence experiment line | Review recent mechanism tests and conclusions |
| [model](model/README.md) | R5, evidence, attention, RT, and readout diagnostics | Trace other model development |
| [archive](archive/README.md) | Superseded versions, smoke runs, and historical material | Use only for provenance |
| [catalog](catalog/README.md) | Full catalog and old-to-new path mapping | Locate files or repair old references |

## Current Scientific Status

- C0v2 is the fixed parent model for subsequent comparisons, but it is not a final population-level model.
- The seven-age-group results are diagnostic updates on representative samples, not independent held-out validation.
- Serial dependence is present in the human behavior, but none of the added history mechanisms currently replaces C0v2.
- Trials without a completed decision remain censored; the deadline must not be treated as an observed RT.

## Saving New Results

New experiments should be stored under the relevant topic and use this internal structure:

```text
experiment/
├── README.md
├── config/
├── data/
├── figures/
├── tables/
├── runs/
└── logs/
```

Store parameter searches and dated versions under `runs/`. Do not create new long-named directories at the top level of `artifacts/results/`.
