"""Spatial selection upstream of the frozen C0v2 visual/decision pathway.

No target direction, human response, correctness, or RT is accepted by the
attention controller. Coordinates are in the original 640 x 480 display.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


LAYER_NAMES = ("conv3", "conv4", "conv5", "pooled", "final")
TAP_INDICES = {15: "conv3", 22: "conv4", 29: "conv5"}


@dataclass(frozen=True)
class SpatialAttentionConfig:
    strength: float = 0.05
    initial_width_px: float = 160.0
    final_width_px: float = 32.0
    fast_rate_per_s: float = 16.0
    slow_rate_per_s: float = 4.0
    fixed_rate_per_s: float = 8.0
    dt_s: float = 0.01
    steps: int = 80
    screen_width_px: int = 640
    screen_height_px: int = 480

    def __post_init__(self):
        if not 0 <= self.strength <= 1:
            raise ValueError("strength must lie in [0, 1]")
        if not 0 < self.final_width_px <= self.initial_width_px:
            raise ValueError("attention width must remain positive and narrow")
        if min(self.fast_rate_per_s, self.slow_rate_per_s, self.fixed_rate_per_s) <= 0:
            raise ValueError("focusing rates must be positive")
        if self.fast_rate_per_s <= self.slow_rate_per_s:
            raise ValueError("fast rate must exceed slow rate")
        if self.dt_s <= 0 or self.steps < 2:
            raise ValueError("invalid simulation grid")

    def widths(self, rate_per_s: float) -> np.ndarray:
        if rate_per_s < 0:
            raise ValueError("focusing rate cannot be negative")
        t = np.arange(self.steps, dtype=np.float64) * self.dt_s
        return self.final_width_px + (self.initial_width_px - self.final_width_px) * np.exp(-rate_per_s * t)

    def to_dict(self):
        return asdict(self)


def spatial_gate(centers_xy: torch.Tensor, widths_px: torch.Tensor,
                 height: int, width: int, config: SpatialAttentionConfig,
                 *, control: str = "spatial") -> torch.Tensor:
    """Unit-mean spatial mask; shifted control preserves its exact value multiset."""
    if centers_xy.ndim != 2 or centers_xy.shape[1] != 2:
        raise ValueError("centers must have shape [batch, 2]")
    if control not in {"spatial", "shifted", "neutral", "global_matched", "suppress", "shifted_suppress", "global_matched_suppress"}:
        raise ValueError(f"unknown control {control}")
    if not torch.isfinite(centers_xy).all() or not torch.isfinite(widths_px).all() or (widths_px <= 0).any():
        raise ValueError("nonfinite coordinates or invalid widths")
    n = len(centers_xy)
    if widths_px.numel() not in {1, n}:
        raise ValueError("one width per trial or a shared width is required")
    if control == "neutral" or config.strength == 0:
        return torch.ones((n, 1, height, width), device=centers_xy.device, dtype=centers_xy.dtype)
    yy = (torch.arange(height, device=centers_xy.device, dtype=centers_xy.dtype) + .5) * config.screen_height_px / height
    xx = (torch.arange(width, device=centers_xy.device, dtype=centers_xy.dtype) + .5) * config.screen_width_px / width
    dist2 = (xx[None, None, :] - centers_xy[:, 0, None, None]) ** 2 + (yy[None, :, None] - centers_xy[:, 1, None, None]) ** 2
    log_m = -dist2 / (2 * widths_px.reshape(-1, 1, 1) ** 2)
    # Stable even for an off-screen center or a very narrow mask.
    m = torch.exp(log_m - log_m.amax(dim=(1, 2), keepdim=True))
    m = m / m.mean(dim=(1, 2), keepdim=True)
    if control in {"suppress", "shifted_suppress", "global_matched_suppress"}:
        # Pure selection: the peak remains exactly one and every other
        # location is attenuated. No spatial position receives amplification.
        g = 1 - config.strength * (1 - m / m.amax(dim=(1, 2), keepdim=True).clamp_min(1e-20))
    else:
        g = 1 + config.strength * (m - 1)
    if control in {"shifted", "shifted_suppress"}:
        g = torch.roll(g, shifts=(height // 2, width // 2), dims=(1, 2))
    return g[:, None]


class SpatialAttentionVGG(nn.Module):
    """Reuse exact frozen VGG layers, inserting one gate after conv3_3 ReLU.

    The neutral route performs the same operations as LayerwiseFeatureTap.
    Late-layer source scores are recomputed through the nonlinear network.
    """
    def __init__(self, model: nn.Module, config: SpatialAttentionConfig | None = None):
        super().__init__()
        self.config = config or SpatialAttentionConfig()
        self.features = model.features
        self.avgpool = model.avgpool
        self.classifier = model.classifier
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        # Inference-only architecture: never accidentally reactivate dropout.
        return super().train(False)

    def encode_prefix(self, images: torch.Tensor) -> torch.Tensor:
        z = images
        for index in range(16):
            z = self.features[index](z)
        return z

    def from_prefix(self, prefix: torch.Tensor, centers_xy: torch.Tensor,
                    widths_px: torch.Tensor, *, control: str = "spatial") -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        g = spatial_gate(centers_xy, widths_px, *prefix.shape[-2:], self.config, control=control)
        gated = prefix * g
        original_mass = prefix.sum(dim=(1, 2, 3))
        gated_mass = gated.sum(dim=(1, 2, 3))
        if control in {"global_matched", "global_matched_suppress"}:
            # Same actual conv3 activation mass as spatial intervention, spread uniformly.
            gain = torch.where(original_mass > 0, gated_mass / original_mass.clamp_min(1e-20), torch.ones_like(original_mass))
            gated = prefix * gain[:, None, None, None]
        outputs = {"conv3": torch.flatten(F.adaptive_avg_pool2d(gated, (1, 1)), 1)}
        z = gated
        for index in range(16, len(self.features)):
            z = self.features[index](z)
            if index in TAP_INDICES:
                outputs[TAP_INDICES[index]] = torch.flatten(F.adaptive_avg_pool2d(z, (1, 1)), 1)
        # Exactly match the parent model's MPS pooling convention.
        pooled = self.avgpool(z.cpu()).to(z.device) if z.device.type == "mps" else self.avgpool(z)
        outputs["pooled"] = torch.flatten(pooled, 1)
        outputs["final"] = self.classifier(outputs["pooled"])
        diagnostics = {"gate_mean": g.mean(dim=(1, 2, 3)), "gate_max": g.amax(dim=(1, 2, 3)),
                       "original_mass": original_mass, "spatial_mass": gated_mass,
                       "delivered_mass": gated.sum(dim=(1, 2, 3))}
        return outputs, diagnostics

    def forward(self, images: torch.Tensor, centers_xy: torch.Tensor,
                widths_px: torch.Tensor, *, control: str = "spatial"):
        return self.from_prefix(self.encode_prefix(images), centers_xy, widths_px, control=control)


def project_features(features: Mapping[str, torch.Tensor], probes: Mapping[str, object]) -> np.ndarray:
    """Frozen centroid projections plus the original VGG classifier: [N,5,4]."""
    values = []
    for name in LAYER_NAMES:
        x = features[name].detach().cpu().numpy().astype(np.float32)
        if name == "final":
            values.append(x)
        else:
            p = probes[name]
            scores = p.decision_function(x)
            if not np.array_equal(p.classes_, np.arange(4)):
                raise ValueError("frozen probes must cover all four directions in canonical order")
            values.append(scores.astype(np.float32))
    return np.stack(values, axis=1)


def sequence_boundaries(participant, session, trial) -> np.ndarray:
    participant, session, trial = np.asarray(participant), np.asarray(session), np.asarray(trial)
    if not (len(participant) == len(session) == len(trial)):
        raise ValueError("sequence metadata lengths differ")
    reset = np.ones(len(trial), bool)
    if len(trial) > 1:
        reset[1:] = ((participant[1:] != participant[:-1]) | (session[1:] != session[:-1]) | (np.diff(trial) != 1))
    return reset


def persistent_attention_states(reset: np.ndarray, *, rho: float, bad_probability: float,
                                seed: int) -> np.ndarray:
    """Autonomous two-state process with stationary P(bad)=bad_probability.

    Redraw with probability 1-rho; otherwise keep prior state. ACF is rho^k
    within sequences. Random draws are row-aligned across rho values.
    """
    if not 0 <= rho < 1 or not 0 < bad_probability < 1:
        raise ValueError("invalid persistence or stationary occupancy")
    reset = np.asarray(reset, bool)
    if len(reset) and not reset[0]:
        raise ValueError("the first row must begin a sequence")
    rng = np.random.default_rng(seed)
    # Draw pairs so generating a shorter prefix gives exactly the same states.
    uniforms = rng.random((len(reset), 2))
    state = np.zeros(len(reset), np.int8)
    for i in range(len(reset)):
        state[i] = int(uniforms[i, 1] < bad_probability) if reset[i] or uniforms[i, 0] >= rho else state[i-1]
    return state


def shuffle_states_within_sequences(state: np.ndarray, reset: np.ndarray, seed: int) -> np.ndarray:
    state = np.asarray(state)
    reset = np.asarray(reset, bool)
    if state.shape != reset.shape or (len(reset) and not reset[0]):
        raise ValueError("invalid sequence boundaries")
    out = state.copy()
    rng = np.random.default_rng(seed)
    for segment in np.unique(np.cumsum(reset)):
        ix = np.flatnonzero(np.cumsum(reset) == segment)
        out[ix] = rng.permutation(state[ix])
    return out


def assemble_ww_input(evidence: np.ndarray, scales: np.ndarray, schedule: np.ndarray, gain: float) -> np.ndarray:
    """Apply only the frozen C0v2 centering, scale and layer-to-time mapping.

    evidence is [N,T,5,4], or [N,5,4] for time-independent neutral evidence.
    """
    ev = np.asarray(evidence, np.float32)
    if ev.ndim == 3:
        ev = np.broadcast_to(ev[:, None], (len(ev), len(schedule), 5, 4))
    if ev.ndim != 4 or ev.shape[1:] != (len(schedule), 5, 4):
        raise ValueError("invalid evidence timecourse")
    if np.asarray(scales).shape != (5,) or np.any(np.asarray(scales) <= 0):
        raise ValueError("invalid frozen reference scales")
    norm = (ev - ev.mean(axis=3, keepdims=True)) / np.asarray(scales, np.float32)[None,None,:,None]
    mu = np.zeros((len(ev), len(schedule), 4), np.float32)
    # Preserve canonical summation order rather than changing it to einsum.
    for layer in range(5):
        mu += norm[:,:,layer] * np.asarray(schedule, np.float32)[None,:,layer,None]
    return mu * np.float32(gain)
