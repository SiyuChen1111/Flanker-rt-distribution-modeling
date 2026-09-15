# Mechanism schematic verification

The schematic was regenerated successfully with:

```text
python code/scripts/plot_serial_dependence_mechanism_schematics.py --output-dir artifacts/results/serial_dependence_mechanism_schematics_20260910
```

The PNG and vector exports are readable at the generated resolution. The common pipeline is shown as frozen VGG evidence -> optional history module -> original Wong-Wang and sustained-crossing readout. The history box now explicitly says `previous output -> next input`, so it is not presented as an RNN replacing Wong-Wang.

Formula checks against the implementation:

- SD1 uses the stationary Gaussian AR process `z[t+1] = rho z[t] + sqrt(1-rho^2) eps[t]`, then `q = Phi(z)`. The intervention is late target-channel attenuation with a ramp gate, not a generic target-derived evidence source.
- SA1 uses a persistent binary fast/slow state selecting the focusing rate. The width follows `width(t) = final + (initial-final) exp(-rate*t)` and a normalized spatial mask is inserted after VGG conv3. This is an implemented spatial-attention candidate, not a Wong-Wang replacement.
- Candidate B updates a zero-sum direction vector from the previous model winner and injects it into the initial Wong-Wang state. The exact error-dependent sign families remain in its source script; the schematic intentionally shows the generic form.
- CR1 uses a binary persistent enhancement state. After a fixed age-specific onset, the target input receives `+delta` and the flanker receives `-delta`, preserving the four-channel mean. Congruent trials are unchanged.
- Rank-1 updates a scalar continuous state from model-only error/conflict/slow evidence and shifts the current incongruent target/flanker inputs by a bounded fraction of their instantaneous gap. Rank-2 adds a zero-sum previous-winner direction state.

The schematics explain intervention locations and do not imply that any candidate passed the serial-dependence acceptance test. The held-out continuous rank-1 analysis remains negative for the human lag-1-to-5 curve.
