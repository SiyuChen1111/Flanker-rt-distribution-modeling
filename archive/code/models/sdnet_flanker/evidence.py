from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

LAYERS = ("conv3", "conv4", "conv5", "pooled", "final")


def load_cache(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        return {key: z[key] for key in z.files}


def _scaled_logits(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    scale = np.median(np.std(x, axis=1))
    return x / max(float(scale), 1e-3)


def evidence_logits(cache: dict[str, np.ndarray], source: str = "final") -> np.ndarray:
    if source == "final":
        return _scaled_logits(cache["evidence_final"])
    if source == "multilayer":
        # A fixed, declared temporal schedule.  No human RT or outcome enters.
        pieces = [_scaled_logits(cache[f"evidence_{name}"]) for name in LAYERS]
        return np.stack(pieces, axis=1)
    raise ValueError("source must be 'final' or 'multilayer'")


def probabilities(cache: dict[str, np.ndarray], source: str = "final", temperature: float = 1.0) -> np.ndarray:
    logits = evidence_logits(cache, source)
    if logits.ndim == 2:
        logits = logits[:, None, :]
    logits = logits / float(temperature)
    logits = logits - logits.max(axis=-1, keepdims=True)
    out = np.exp(logits)
    return out / out.sum(axis=-1, keepdims=True)


def labels_to_int(values: Iterable[object]) -> np.ndarray:
    mapping = {"L": 0, "U": 1, "R": 2, "D": 3}
    arr = np.asarray(list(values))
    if arr.dtype.kind in "iu":
        return arr.astype(np.int64)
    return np.asarray([mapping.get(str(v), int(v)) for v in arr], dtype=np.int64)
