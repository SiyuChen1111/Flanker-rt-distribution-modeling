# R5 Model Development Line

- `pipeline/`: frozen VGG, layer-to-time evidence, and the original R5 package.
- `schedule/`: choice-coupled timing schedules.
- `evidence/`: real target and flanker evidence dynamics.
- `readout/`: choice-rule checks and refitting.
- `evaluation/`: RT distributions, CAF, and delta curves.
- `audits/`: supervisor questions, Wong-Wang core checks, and second-round audits.

R5 is the main line for model development and mechanism diagnostics. It must not be conflated with the [C0v2 fixed parent model](../../current/c0v2/README.md) or described as a final model.
