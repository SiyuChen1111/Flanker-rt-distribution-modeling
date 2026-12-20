"""Ex-Gaussian nondecision delay with analytic pre-floor moment matching."""
import numpy as np


def sample_delay(n, mean, sd, fraction, seed, floor=.05):
    if n < 0 or not np.isfinite([mean, sd, fraction, floor]).all():
        raise ValueError('invalid delay parameters')
    if sd < 0 or not 0 <= fraction <= 1 or floor < 0:
        raise ValueError('invalid delay parameters')
    # Independent streams give exact prefix stability and paired normal draws
    # between Gaussian and ex-Gaussian controls at the same seed.
    streams = np.random.SeedSequence(seed).spawn(2)
    normal = np.random.default_rng(streams[0]).standard_normal(n)
    expo = np.random.default_rng(streams[1]).exponential(1., n)
    tau = sd * fraction
    raw = mean + sd*np.sqrt(1-fraction*fraction)*normal + tau*(expo-1)
    return np.maximum(raw, floor), raw


def apply_delay(saved, delay):
    delay = np.asarray(delay, float)
    if delay.shape != (len(saved),) or not np.isfinite(delay).all() or (delay < 0).any():
        raise ValueError('invalid delay values')
    # Archive decision_time is ALREADY calibrated. Never rescale again.
    if not np.allclose(saved.decision_time, saved.raw_decision_time*saved.decision_time_scale):
        raise ValueError('canonical timing identity failed')
    out = saved.copy()
    out['pred_rt'] = np.where(saved.crossed, saved.decision_time+delay, np.nan)
    return out
