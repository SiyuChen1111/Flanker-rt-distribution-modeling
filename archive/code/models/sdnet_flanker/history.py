from __future__ import annotations

import numpy as np


def carry_state(previous: np.ndarray | None, reset: bool, lam: float) -> np.ndarray | None:
    if reset or previous is None:
        return None
    return float(lam) * previous


def segment_keys(user_id: np.ndarray, session: np.ndarray) -> np.ndarray:
    return np.asarray([f"{u}:{s}" for u, s in zip(user_id, session)], dtype=object)
