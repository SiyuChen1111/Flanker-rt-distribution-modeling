from __future__ import annotations

import numpy as np
import pandas as pd


def caf(frame: pd.DataFrame, rt_col: str, correct_col: str, source: str, bins: int = 5) -> pd.DataFrame:
    rows = []
    for (user, congruency), part in frame.groupby([frame.user_id.astype(str), "congruency"]):
        x = pd.to_numeric(part[rt_col], errors="coerce")
        part = part.loc[x.notna()].copy(); part["_rt"] = x.loc[part.index]
        if part.empty: continue
        for b, idx in enumerate(np.array_split(part.sort_values("_rt").index.to_numpy(), bins), 1):
            cell = part.loc[idx]
            rows.append({"source": source, "user_id": str(user), "congruency": int(congruency), "rt_bin": b,
                         "n": len(cell), "median_rt": float(cell._rt.median()), "accuracy": float(cell[correct_col].astype(bool).mean())})
    return pd.DataFrame(rows)


def delta(frame: pd.DataFrame, rt_col: str, correct_col: str, source: str, bins: int = 5) -> pd.DataFrame:
    rows = []
    for user, part in frame.groupby(frame.user_id.astype(str)):
        vals = {}
        for c in (0, 1):
            x = pd.to_numeric(part.loc[(part.congruency == c) & part[correct_col].astype(bool), rt_col], errors="coerce").dropna().sort_values().to_numpy()
            vals[c] = np.array_split(x, bins)
        for b, (cv, iv) in enumerate(zip(vals[0], vals[1]), 1):
            if len(cv) and len(iv):
                rows.append({"source": source, "user_id": str(user), "rt_bin": b,
                             "congruent_median_rt": float(np.median(cv)), "incongruent_median_rt": float(np.median(iv)),
                             "delta_rt": float(np.median(iv) - np.median(cv))})
    return pd.DataFrame(rows)


def history_metrics(frame: pd.DataFrame, choice_col: str = "pred_choice", error_col: str = "model_correct") -> pd.DataFrame:
    rows = []
    for user, part in frame.sort_values(["user_id", "segment_key", "simulation_position"]).groupby(frame.user_id.astype(str)):
        p = part.reset_index(drop=True)
        err = p[error_col].astype(bool).to_numpy()
        prev_err = np.r_[False, err[:-1]]
        prev_choice = p[choice_col].shift(1)
        current_error = ~p[error_col].astype(bool)
        valid = p["committed"].astype(bool)
        rows.append({"user_id": str(user), "n_trials": int(valid.sum()),
                     "post_error_error_rate": float(current_error.to_numpy()[prev_err & valid.to_numpy()].mean()) if (prev_err & valid.to_numpy()).any() else np.nan,
                     "post_correct_error_rate": float(current_error.to_numpy()[(~prev_err) & valid.to_numpy()].mean()) if ((~prev_err) & valid.to_numpy()).any() else np.nan,
                     "choice_repeat_rate": float((p[choice_col] == prev_choice)[valid & prev_choice.notna()].mean()) if (valid & prev_choice.notna()).any() else np.nan})
    return pd.DataFrame(rows)


def lag_metrics(frame: pd.DataFrame, max_lag: int = 5, error_col: str = "model_correct", eval_split: str | None = None) -> pd.DataFrame:
    rows = []
    ordered = frame.sort_values(["user_id", "repeat", "segment_key", "simulation_position"])
    for lag in range(1, max_lag + 1):
        effects = []
        for _, part in ordered.groupby(["user_id", "repeat", "segment_key"]):
            err = part[error_col].astype(bool).to_numpy()
            valid = part["committed"].astype(bool).to_numpy()
            if len(err) <= lag: continue
            after = valid[lag:] & np.isfinite(part["pred_rt"].to_numpy()[lag:])
            if eval_split is not None and "split" in part:
                after &= part["split"].to_numpy()[lag:] == eval_split
            if not after.any(): continue
            current_error = ~err[lag:]
            previous_error = ~err[:-lag]
            current_error = current_error[after]
            previous_error = previous_error[after]
            if previous_error.any() and (~previous_error).any():
                effects.append(float(current_error[previous_error].mean() - current_error[~previous_error].mean()))
        rows.append({"lag": lag, "n_segments": len(effects), "error_rate_delta_after_previous_error": float(np.mean(effects)) if effects else np.nan})
    return pd.DataFrame(rows)


def trial_repeat_inconsistency(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (user, row_index), part in frame.groupby([frame.user_id.astype(str), "row_index"]):
        choices = part.loc[part.committed.astype(bool), "pred_choice"]
        if len(choices) >= 2:
            rows.append({"user_id": str(user), "row_index": int(row_index), "n_repeats": len(choices),
                         "repeat_inconsistency": float(1.0 - choices.value_counts(normalize=True).iloc[0])})
    return pd.DataFrame(rows)
