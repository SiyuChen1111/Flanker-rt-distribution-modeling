"""Structured temporal evidence variability with zero channel common-mode."""
from __future__ import annotations
import numpy as np

def ar_channel_noise(shape, sigma: float, rho: float, seed: int) -> np.ndarray:
    if len(shape)!=3 or shape[2]!=4 or not 0<=rho<1 or sigma<0: raise ValueError('invalid noise specification')
    rng=np.random.default_rng(seed); n,t,c=shape; out=np.zeros(shape,np.float32)
    innov=rng.standard_normal(shape).astype(np.float32)
    out[:,0]=innov[:,0]
    for k in range(1,t): out[:,k]=rho*out[:,k-1]+np.sqrt(1-rho*rho)*innov[:,k]
    out-=out.mean(2,keepdims=True)
    scale=out.std()
    return out*(np.float32(sigma)/max(float(scale),1e-12))

def apply_temporal_variability(mu: np.ndarray, *, sigma: float, rho: float, seed: int) -> np.ndarray:
    x=np.asarray(mu,np.float32)
    return x+ar_channel_noise(x.shape,sigma,rho,seed)
