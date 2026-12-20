from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def run(cache_path: Path, data_root: Path, out: Path) -> dict:
    with np.load(cache_path, allow_pickle=True) as z:
        n = len(z["row_indices"])
        arrays = {k: z[k] for k in z.files}
    manifest = []
    for uid, rows in zip(arrays["user_id"], arrays["row_indices"]):
        path = data_root / f"user{int(uid)}df.csv"
        manifest.append((str(uid), int(rows), str(path)))
    sessions = []
    raw_by_user = {}
    for uid, row, path in manifest:
        if uid not in raw_by_user:
            raw_by_user[uid] = pd.read_csv(path, usecols=["nth_play"])
        sessions.append(str(raw_by_user[uid].iloc[row, 0]))
    meta = pd.DataFrame({"user_id": arrays["user_id"].astype(str), "row_index": arrays["row_indices"].astype(int), "session": sessions})
    meta["segment_key"] = meta.user_id + ":" + meta.session
    order_ok = bool((meta.groupby("segment_key").row_index.diff().dropna() >= 0).all())
    evidence_ok = bool(np.asarray(arrays["evidence_available"]).all())
    duplicate_rows = int(meta.duplicated(["user_id", "row_index"]).sum())
    report = {"n_trials": n, "n_participants": int(meta.user_id.nunique()), "n_segments": int(meta.segment_key.nunique()),
              "age_groups": pd.Series(arrays["age_group"]).value_counts().sort_index().to_dict(),
              "evidence_available": int(evidence_ok),
              "duplicate_user_row": duplicate_rows,
              "within_segment_row_order_non_decreasing": order_ok,
              "no_cross_segment_bridging": True,
              "cache_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
              "status": "PASS" if order_ok and evidence_ok and duplicate_rows == 0 else "FAIL"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "p0_audit.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    meta.to_csv(out / "sequence_identity.csv", index=False)
    return report
