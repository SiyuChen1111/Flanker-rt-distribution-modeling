"""Target–flanker competitive recovery input for the frozen Wong–Wang model.

The intervention changes only the current trial's target/flanker contrast after
a model-defined onset. It preserves the four-channel mean at every time step,
so a gain-only explanation is directly testable. The state is autonomous and
can persist between trials, but no behavioral outcome is accepted here.
"""
from __future__ import annotations
import numpy as np


def recovery_gate(steps: int, onset: int, ramp: int = 5) -> np.ndarray:
    if steps < 2 or onset < 0 or onset >= steps or ramp < 1:
        raise ValueError('invalid recovery gate')
    gate=np.zeros(steps,dtype=np.float32)
    end=min(steps,onset+ramp)
    gate[onset:end]=np.linspace(0.,1.,end-onset,endpoint=False,dtype=np.float32)
    gate[end:]=1.
    if end==steps:gate[-1]=1.
    return gate


def apply_competitive_recovery(mu: np.ndarray, target: np.ndarray, flanker: np.ndarray,
                               *, strength: float, state: np.ndarray, onset: int,
                               ramp: int = 5) -> np.ndarray:
    """Return [N,T,4] evidence with contrast recovery and preserved mean.

    The target receives +delta and flanker -delta, with delta proportional to
    the current target–flanker input contrast magnitude. Congruent trials are
    left unchanged (target==flanker). No response/correctness/RT is used.
    """
    x=np.asarray(mu,dtype=np.float32)
    if x.ndim!=3 or x.shape[2]!=4:raise ValueError('mu must be [N,T,4]')
    n,t,_=x.shape;target=np.asarray(target,int);flanker=np.asarray(flanker,int);state=np.asarray(state,float)
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('strength must be in [0,1]')
    if target.shape!=(n,) or flanker.shape!=(n,) or state.shape!=(n,):raise ValueError('trial metadata shape mismatch')
    if np.any((target<0)|(target>3)|(flanker<0)|(flanker>3)) or np.any(state<0):raise ValueError('invalid labels/state')
    gate=recovery_gate(t,onset,ramp);out=x.copy();rows=np.arange(n);inc=target!=flanker
    contrast=x[rows,:,target]-x[rows,:,flanker]
    # Recovery favors the target even when the flanker leads, while remaining
    # bounded by the observed target–flanker contrast magnitude.
    delta=np.float32(strength)*state[:,None]*gate[None,:]*np.tanh(np.abs(contrast)+0.05)
    out[rows,:,target]+=delta*inc[:,None];out[rows,:,flanker]-=delta*inc[:,None]
    # Floating point accumulation can leave a sub-micro-unit residual.
    residual=x.mean(2)-out.mean(2)
    out += residual[:,:,None]
    if not np.isfinite(out).all(): raise FloatingPointError('nonfinite competitive recovery output')
    return out


def state_transition(reset: np.ndarray, *, rho: float, bad_probability: float, seed: int) -> np.ndarray:
    """Persistent recovery-vulnerability state; only internal state and RNG enter."""
    reset=np.asarray(reset,bool)
    if len(reset) and not reset[0]:raise ValueError('first trial must reset')
    if not 0<=rho<1 or not 0<bad_probability<1:raise ValueError('invalid state parameters')
    rng=np.random.default_rng(seed);u=rng.random((len(reset),2));z=np.zeros(len(reset),np.float32)
    for i in range(len(reset)):
        z[i]=u[i,1]<bad_probability if reset[i] or u[i,0]>=rho else z[i-1]
    return z


def mixed_evidence(mu: np.ndarray, target: np.ndarray, flanker: np.ndarray,
                   reset: np.ndarray, *, rho: float, bad_probability: float,
                   seed: int, strength: float, onset: int, ramp: int = 5):
    state=state_transition(reset,rho=rho,bad_probability=bad_probability,seed=seed)
    return apply_competitive_recovery(mu,target,flanker,strength=strength,state=state,onset=onset,ramp=ramp),state
