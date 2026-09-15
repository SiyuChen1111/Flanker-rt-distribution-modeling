#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List

import numpy as np
import pandas as pd


DEFAULT_CACHE_DIR = Path(
    "artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/global_vgg_evidence_cache"
)
LAYER_KEYS = {
    "conv3": "evidence_conv3",
    "conv4": "evidence_conv4",
    "conv5": "evidence_conv5",
    "pooled": "evidence_pooled",
    "final": "evidence_final",
}


@dataclass
class GlobalVggEvidenceCache:
    cache_dir: Path
    trial_mapping: pd.DataFrame
    shard_index: pd.DataFrame

    def filter_trials_by_age_group(self, age_group: str) -> pd.DataFrame:
        return self.trial_mapping[self.trial_mapping["age_group"].astype(str).eq(str(age_group))].copy()

    def iter_evidence_for_trials(
        self,
        trial_df: pd.DataFrame,
        layers: Iterable[str] = ("conv3", "conv4", "conv5", "pooled", "final"),
        chunk_size: int = 100_000,
    ) -> Iterator[pd.DataFrame]:
        layer_keys = [LAYER_KEYS.get(layer, layer) for layer in layers]
        shard_df = self.shard_index[self.shard_index["global_stimulus_id"].isin(trial_df["global_stimulus_id"])].copy()
        shard_df = shard_df.merge(trial_df[["trial_id", "global_stimulus_id"]], on="global_stimulus_id", how="inner")
        for shard_path, part in shard_df.groupby("shard_path", sort=False):
            z = np.load(shard_path, allow_pickle=True)
            ids = z["global_stimulus_id"].astype(np.int64)
            local = {int(v): i for i, v in enumerate(ids)}
            for start in range(0, len(part), chunk_size):
                sub = part.iloc[start : start + chunk_size].copy()
                idx = np.asarray([local[int(x)] for x in sub["global_stimulus_id"]], dtype=np.int64)
                out = sub[["trial_id", "global_stimulus_id"]].copy()
                for key in layer_keys:
                    out[key] = list(z[key][idx])
                yield out

    def get_evidence_for_trials(
        self,
        trial_df: pd.DataFrame,
        layers: Iterable[str] = ("conv3", "conv4", "conv5", "pooled", "final"),
        max_rows: int | None = None,
    ) -> pd.DataFrame:
        parts: List[pd.DataFrame] = []
        df = trial_df if max_rows is None else trial_df.head(int(max_rows))
        for part in self.iter_evidence_for_trials(df, layers=layers):
            parts.append(part)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_global_cache(cache_dir: str | Path = DEFAULT_CACHE_DIR) -> GlobalVggEvidenceCache:
    cache_dir = Path(cache_dir)
    mapping = pd.read_csv(cache_dir / "trial_to_global_stimulus_mapping.csv")
    index_path = cache_dir / "shards" / "global_vgg_evidence_shard_index.csv"
    if index_path.exists():
        shard_index = pd.read_csv(index_path)
    else:
        rows = []
        for path in sorted((cache_dir / "shards").glob("global_vgg_evidence_shard_*.npz")):
            z = np.load(path, allow_pickle=True)
            for sid in z["global_stimulus_id"].astype(np.int64):
                rows.append({"global_stimulus_id": int(sid), "shard_path": str(path)})
        shard_index = pd.DataFrame(rows)
    return GlobalVggEvidenceCache(cache_dir=cache_dir, trial_mapping=mapping, shard_index=shard_index)


if __name__ == "__main__":
    cache = load_global_cache()
    print(f"trial rows: {len(cache.trial_mapping)}")
    print(f"indexed stimuli: {cache.shard_index['global_stimulus_id'].nunique() if len(cache.shard_index) else 0}")
