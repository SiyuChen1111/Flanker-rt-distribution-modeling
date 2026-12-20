from __future__ import annotations

import numpy as np
import pandas as pd


def _bounds(human: pd.DataFrame) -> dict[int, np.ndarray]:
    out = {}
    for c, part in human.groupby("congruency"):
        x = pd.to_numeric(part["human_rt"], errors="coerce").dropna().to_numpy()
        out[int(c)] = np.unique(np.r_[0.0, np.quantile(x, [0.10, .25, .50, .75, .90, .95]), np.inf])
    return out


def joint_score(human: pd.DataFrame, model: pd.DataFrame, smoothing: float = 1e-4) -> pd.DataFrame:
    bounds = _bounds(human)
    h = human.copy(); m = model.copy()
    rows = []
    for user in sorted(h.user_id.astype(str).unique()):
        hp = h[h.user_id.astype(str) == user]
        mp = m[m.user_id.astype(str) == user]
        for c in (0, 1):
            hb = bounds[c]
            hh = hp[hp.congruency == c].copy(); mm = mp[mp.congruency == c].copy()
            if hh.empty or mm.empty: continue
            hh["rt_bin"] = np.digitize(hh.human_rt, hb[1:-1], right=True)
            mm["rt_bin"] = np.digitize(mm.pred_rt, hb[1:-1], right=True)
            hcount = hh.groupby(["human_correct", "rt_bin"]).size().reindex(pd.MultiIndex.from_product([[False, True], range(len(hb)-1)]), fill_value=0).to_numpy(float)
            mcount = mm[mm.committed].groupby(["model_correct", "rt_bin"]).size().reindex(pd.MultiIndex.from_product([[False, True], range(len(hb)-1)]), fill_value=0).to_numpy(float)
            hpv = (hcount + smoothing) / (hcount.sum() + smoothing * len(hcount))
            mpv = (mcount + smoothing) / (mcount.sum() + smoothing * len(mcount))
            rows.append({"user_id": user, "congruency": c, "joint_cross_entropy": float(-np.sum(hpv * np.log(mpv))), "n_human": len(hh), "n_model": len(mm)})
    return pd.DataFrame(rows)


def summaries(frame: pd.DataFrame, source: str, rt_col: str, correct_col: str) -> pd.DataFrame:
    rows = []
    for (user, c), part in frame.groupby([frame.user_id.astype(str), "congruency"]):
        x = pd.to_numeric(part[rt_col], errors="coerce")
        ok = x.notna() & part[correct_col].astype(bool)
        if not ok.any(): continue
        vals = x[ok].to_numpy()
        rows.append({"source": source, "user_id": user, "congruency": int(c), "n": len(vals),
                     "mean_rt": float(np.mean(vals)), "q10": float(np.quantile(vals,.10)),
                     "q25": float(np.quantile(vals,.25)), "q50": float(np.quantile(vals,.50)),
                     "q75": float(np.quantile(vals,.75)), "q90": float(np.quantile(vals,.90)),
                     "q95": float(np.quantile(vals,.95)), "accuracy": float(part[correct_col].astype(bool).mean())})
    return pd.DataFrame(rows)
