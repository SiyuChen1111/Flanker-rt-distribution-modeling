# Repository guide

This repository publishes the HVENet model and results reported in 陈思羽’s thesis *视觉冲突抑制的动态计算机制*.

## Current model

- HVENet is the public name for the frozen C0v2 backbone plus the M1-C congruent-only output-lapse layer.
- The lapse probability is λ = 0.019 and is applied after internal commitment on congruent crossed trials only.
- The incongruent choice and timing remain inherited from C0v2.
- Ten fixed simulation seeds and seven age groups are used. The single non-crossing trial in ages 70–79 is censored and excluded from model RT summaries.
- Held-out checks are conditional on frozen visual representations and historical model selection. Do not describe them as external or end-to-end independent validation.

## Reproduction

Run commands from the repository root.

```bash
python code/hvenet/00_reproduce.py --mode figures --output-dir data/local_runs/hvenet-figure-export
python code/hvenet/00_reproduce.py --mode full --output-dir data/local_runs/hvenet-full-reproduction
pytest -q code/tests/test_hvenet_simulation.py code/tests/test_hvenet_shared_inputs.py code/tests/test_hvenet_components.py
```

The figure export requires no private inputs. The full run requires local data and caches described in `data/README.md`. Result outputs must be written to a new directory.

## Organization

- Current thesis figures and tables: `artifacts/results/hvenet/`
- Active model and supporting scripts: `code/hvenet/`
- Historical research materials: `archive/`
- Local inputs and run outputs: `data/`, ignored by Git except for `data/README.md`

When updating paper results, keep the model identity, censoring rules, and validation limitations aligned with `configs/hvenet.json` and `docs/REPRODUCING_RESULTS.md`.
