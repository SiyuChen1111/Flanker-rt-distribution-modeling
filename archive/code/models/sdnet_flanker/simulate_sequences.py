from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .history import carry_state
from .recurrent import SDNetGRU
from .stopping import CausalStopRule


def simulate(q: np.ndarray, meta: pd.DataFrame, model: SDNetGRU, rule: CausalStopRule,
             seed: int, repeats: int = 8, lam: float = 0.0, t_nd: float | dict[str, float] = 0.2,
             source: str = "final") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    model.eval()
    previous_by_segment: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for rep in range(repeats):
            previous_by_segment.clear()
            for i, row in meta.reset_index(drop=True).iterrows():
                seg = str(row["segment_key"])
                reset = i == 0 or str(meta.iloc[i - 1]["segment_key"]) != seg
                hidden_np = carry_state(previous_by_segment.get(seg), reset, lam)
                hidden = torch.zeros((1, model.hidden_size)) if hidden_np is None else torch.as_tensor(hidden_np[None, :], dtype=torch.float32)
                probs = q[i] if q.ndim == 3 else q[i][None, :]
                traj = []
                last_winner = None
                qualifying_run = 0
                k = None
                winner = None
                for step in range(rule.k_max):
                    p = probs[min(step, len(probs) - 1)]
                    sample = int(rng.choice(4, p=p / p.sum()))
                    onehot = torch.zeros((1, 4)); onehot[0, sample] = 1.0
                    hidden, logits = model.step(onehot, hidden)
                    probs_step = torch.softmax(logits[0], dim=0).numpy()
                    traj.append(probs_step)
                    order = np.argsort(probs_step)[::-1]
                    candidate = int(order[0])
                    margin = float(probs_step[order[0]] - probs_step[order[1]])
                    qualifying = (step + 1) >= rule.k_min and margin >= rule.threshold
                    if qualifying and candidate == last_winner:
                        qualifying_run += 1
                    elif qualifying:
                        qualifying_run = 1
                    else:
                        qualifying_run = 0
                    last_winner = candidate if qualifying else None
                    if qualifying_run >= rule.sustained:
                        k, winner = step + 1, candidate
                        break
                if k is None:
                    decision = np.nan; choice = -1; committed = False
                else:
                    decision = k * rule.dt; choice = winner; committed = True
                previous_by_segment[seg] = hidden[0].numpy().copy()
                nd = float(t_nd.get(str(row["age_group"]), 0.2) if isinstance(t_nd, dict) else t_nd)
                rows.append({"repeat": rep, "simulation_position": i, "user_id": row["user_id"],
                             "segment_key": seg, "row_index": row["row_index"], "age_group": row["age_group"],
                             "target_label": row["target_label"], "flanker_label": row["flanker_label"],
                             "human_correct": row["human_correct"], "human_rt": row["human_rt"],
                             "congruency": row["congruency"], "pred_choice": choice,
                             "model_correct": bool(committed and choice == int(row["target_label"])),
                             "committed": committed, "K": k if k is not None else rule.k_max,
                             "decision_time": decision, "t_nd": nd,
                             "pred_rt": decision + nd if committed else np.nan,
                             "lambda": lam, "source": source, "seed": seed,
                             "k_min": rule.k_min, "k_max": rule.k_max, "threshold": rule.threshold,
                             "dt": rule.dt, "censored": not committed})
    return pd.DataFrame(rows)
