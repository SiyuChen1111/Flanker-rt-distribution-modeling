"""Causal Gaussian session-readiness filter for calibrated nondecision latency.

A session's responses are assimilated only after every prediction in that
session. This is a conditional calibrated predictor, not autonomous error
history generation. The generator is a random walk on latency offsets.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize_scalar


def prequential(means, variances, sessions, process_variance, initial_variance=.01):
    means, variances, sessions = map(lambda x:np.asarray(x,float),(means,variances,sessions))
    if not (means.shape == variances.shape == sessions.shape) or means.ndim!=1:
        raise ValueError('shape mismatch')
    if not np.isfinite(means).all() or not np.isfinite(variances).all() or np.any(variances<=0):
        raise ValueError('invalid observations')
    if not np.isfinite(sessions).all() or np.any(np.diff(sessions)<=0):
        raise ValueError('sessions must increase')
    if not np.isfinite(process_variance) or process_variance<0 or initial_variance<=0:
        raise ValueError('invalid process variance')
    mean=0.; variance=initial_variance; predictions=[]; nll=0.
    for j,(obs,noise) in enumerate(zip(means,variances)):
        if j:
            variance += process_variance*(sessions[j]-sessions[j-1])
        predictions.append(mean)
        innovation_variance=variance+noise
        nll += .5*(np.log(innovation_variance)+(obs-mean)**2/innovation_variance)
        gain=variance/innovation_variance
        mean += gain*(obs-mean)
        variance *= 1-gain
    return np.asarray(predictions),float(nll)


def fit_process(training_sequences):
    def objective(logq):
        return sum(prequential(m,v,s,np.exp(logq))[1] for m,v,s in training_sequences)
    fit=minimize_scalar(objective,bounds=(np.log(1e-8),np.log(.04)),method='bounded',options={'xatol':1e-6})
    if not fit.success:
        raise RuntimeError('readiness variance optimization failed')
    return float(np.exp(fit.x)),float(fit.fun)
