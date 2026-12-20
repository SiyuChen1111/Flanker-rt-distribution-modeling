# HVENet support modules

The numbered scripts in the parent folder are the public reproduction steps. These modules provide the calculations and data handling they call. Start the figures export or full replay with the commands in the repository README. These support modules are imported by the numbered steps and are not run directly.

| File | Purpose |
| --- | --- |
| `age_group_training.py` | VGG age-group training and stimulus data helpers |
| `canonical_readout.py` | C0v2 choice and reaction-time readout |
| `dmc_diagnostics.py` | Remaining layerwise DMC diagnostic calculations |
| `human_signature.py` | Participant-record cleaning and human signature summaries |
| `layerwise_dmc_comparison.py` | Layerwise evidence and DMC comparison |
| `layerwise_evidence.py` | Visual evidence and Wong–Wang accumulator calculations |
| `paths.py` | Project data, results, and checkpoint paths |
| `reaction_time_patterns.py` | Reaction-time pattern and readout timing calculations |
| `reaction_time_shape.py` | Reaction-time readout configuration and transformations |
| `representative_fit.py` | Representative-trial fitting and cached input loading |
| `schedule_optimization.py` | Timing schedule used in component validation |
| `supervisor_followup.py` | Age-group follow-up parameter helpers |
| `timing_variability.py` | Evidence timing and variability diagnostics |
| `wong_wang_vgg.py` | VGG feature model and Wong–Wang decision components |
