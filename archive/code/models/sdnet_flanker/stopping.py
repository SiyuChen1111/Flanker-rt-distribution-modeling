from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CausalStopRule:
    threshold: float = 0.20
    k_min: int = 4
    k_max: int = 200
    sustained: int = 2
    dt: float = 0.01

    def commit(self, probabilities: np.ndarray) -> tuple[int | None, int | None]:
        """Return one-based K and winner; a missing K is a censored rollout."""
        probs = np.asarray(probabilities, dtype=float)
        last_winner = None
        run = 0
        for k, row in enumerate(probs[: self.k_max], start=1):
            order = np.argsort(row)[::-1]
            winner = int(order[0])
            margin = float(row[order[0]] - row[order[1]])
            qualifying = k >= self.k_min and margin >= self.threshold
            if qualifying and winner == last_winner:
                run += 1
            elif qualifying:
                run = 1
            else:
                run = 0
            last_winner = winner if qualifying else None
            if run >= self.sustained:
                return k, winner
        return None, None
