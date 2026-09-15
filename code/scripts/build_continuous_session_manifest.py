#!/usr/bin/env python3
"""Build a deterministic complete-session manifest with raw source row identity."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
AGE_LOOKUP = ROOT / "artifacts/results/all_age_groups_20260806/manifests/all_age_group_trial_manifest.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sessions-per-person", type=int, default=8)
    parser.add_argument("--min-trials", type=int, default=40)
    args = parser.parse_args()
    ages = pd.read_csv(AGE_LOOKUP, low_memory=False)[["user_id", "age_group"]].drop_duplicates()
    age_by_user = {str(uid): str(age) for uid, age in ages.itertuples(index=False)}
    rows: list[dict[str, object]] = []
    for path in sorted((ROOT / "data/vam_data").glob("user*df.csv")):
        raw = pd.read_csv(path, low_memory=False)
        if raw.empty:
            continue
        uid = str(raw["anon_id"].iloc[0])
        if uid not in age_by_user:
            raise ValueError(f"No age-group mapping for user {uid}")
        # Keep the raw file index. The cache builder uses this same index when
        # joining the manifest back to source rows.
        valid = raw["response_time"].between(150, 10000)
        sessions: list[int] = []
        for session, part in raw.loc[valid].groupby("nth_play", sort=True):
            trial_values = part.sort_values("trial")["trial"].to_numpy(int)
            if len(trial_values) >= args.min_trials and len(trial_values) > 1 and (trial_values[1:] - trial_values[:-1] == 1).all():
                sessions.append(int(session))
            if len(sessions) == args.sessions_per_person:
                break
        if len(sessions) < args.sessions_per_person:
            raise ValueError(f"{uid}: only {len(sessions)} qualifying sessions")
        for session in sessions:
            part = raw.loc[valid & raw["nth_play"].eq(session)].sort_values("trial")
            trial_values = part["trial"].to_numpy(int)
            if len(trial_values) < args.min_trials or not (trial_values[1:] - trial_values[:-1] == 1).all():
                raise ValueError(f"{uid}/{session}: selected trial sequence is not complete")
            for source_index, trial in zip(part.index.to_numpy(int), trial_values):
                rows.append({
                    "subject_id": uid,
                    "user_id": uid,
                    "source_row_index": int(source_index),
                    "age_group": age_by_user[uid],
                    "nth_play": session,
                    "trial": int(trial),
                })
    manifest = pd.DataFrame(rows)
    if manifest.duplicated(["user_id", "nth_play", "trial"]).any():
        raise AssertionError("duplicate participant/session/trial identity")
    manifest = manifest.sort_values(["user_id", "nth_play", "trial"], kind="stable").reset_index(drop=True)
    manifest.insert(0, "trial_id", range(len(manifest)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False)
    print({"n_trials": len(manifest), "n_participants": int(manifest.user_id.nunique()),
           "n_sessions": int(manifest[["user_id", "nth_play"]].drop_duplicates().shape[0]),
           "sessions_per_person": args.sessions_per_person, "min_trials": args.min_trials})


if __name__ == "__main__":
    main()
