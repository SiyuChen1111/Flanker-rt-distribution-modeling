# C0v2 causal commitment baseline

## Decision

**PASS — CAUSAL CANONICAL BASELINE ESTABLISHED**

Old C0 recorded the zero-based start of a qualifying `sustained_k=2` window. C0v2 records its inclusive completion: `commitment_step = window_start_step + sustained_k - 1`. Choice is the winner at that same completion event and decision time is `commitment_step × 0.01 s`. `sustained_k` and every model parameter remain unchanged.

All 10,000 fixed core trials passed event consistency, post-commitment mutation invariance (100.0%), prefix sufficiency (100.0%), and full sustained-window validity. No whole-trajectory choice entered the C0v2 path.

Core choice preservation was 100.0%; the mean RT shift was 10.0 ms. H3 CAF accuracy was exactly preserved: True. Congruent error rate remained 0.0%.

The seven-age descriptive extension preserved choices and accuracy at 100.0%; its calibrated mean RT shift was 2.7 ms. The only RT-distribution change is the fixed semantic translation induced by completing the existing sustained window; Wasserstein shift was 2.7 ms.

No evidence, accumulator setting, threshold, gain, starting state, non-decision-time draw, seed, or age parameter was changed or fitted. The next separate task is **C0v2 Human H1-H6 Audit and Commitment-Consistent Trajectory Audit**. Model M1 was not created.
