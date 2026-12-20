#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from cache_vgg_stage2_features import load_stage1_model
from project_paths import PROJECT_ROOT
from train_age_groups_efficient import DIRECTION_MAP, StimulusDataset, to_jsonable


DEFAULT_AGE_GROUPS = ("20-29", "80-89")
TASKS = {
    "target": "target_label",
    "flanker": "flanker_label",
    "congruency": "congruency",
}


def resolve_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def balanced_indices(dataset: StimulusDataset, max_rows: int, seed: int) -> np.ndarray:
    n_rows = len(dataset)
    if max_rows <= 0 or n_rows <= max_rows:
        return np.arange(n_rows, dtype=np.int64)
    rng = np.random.default_rng(seed)
    keys = np.asarray(
        [
            f"{dataset.target_labels[i]}_{dataset.flanker_labels[i]}_{dataset.response_labels[i] != dataset.target_labels[i]}"
            for i in range(n_rows)
        ]
    )
    selected: List[int] = []
    per_key = max(1, max_rows // max(len(np.unique(keys)), 1))
    for key in np.unique(keys):
        candidates = np.flatnonzero(keys == key)
        take = min(len(candidates), per_key)
        if take:
            selected.extend(rng.choice(candidates, size=take, replace=False).tolist())
    if len(selected) < max_rows:
        remaining = np.setdiff1d(np.arange(n_rows, dtype=np.int64), np.asarray(selected, dtype=np.int64), assume_unique=False)
        take = min(len(remaining), max_rows - len(selected))
        if take:
            selected.extend(rng.choice(remaining, size=take, replace=False).tolist())
    return np.asarray(sorted(selected[:max_rows]), dtype=np.int64)


def extract_pooled_and_logits(csv_path: Path, indices: np.ndarray, batch_size: int, device: str) -> Dict[str, np.ndarray]:
    dataset = StimulusDataset(str(csv_path))
    subset = Subset(dataset, indices.tolist())
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
    model = load_stage1_model(device)
    pooled_batches: List[np.ndarray] = []
    logit_batches: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            pooled, logits = model.forward_features_and_logits(images)
            pooled_batches.append(pooled.detach().cpu().numpy())
            logit_batches.append(logits.detach().cpu().numpy())
    return {
        "pooled": np.concatenate(pooled_batches, axis=0).astype(np.float32),
        "final_logits": np.concatenate(logit_batches, axis=0).astype(np.float32),
    }


def load_or_extract_split(
    *,
    age_group: str,
    split: str,
    data_root: Path,
    feature_cache_root: Path | None,
    max_rows: int,
    batch_size: int,
    device: str,
    seed: int,
) -> pd.DataFrame:
    csv_path = data_root / age_group / f"{split}_data.csv"
    dataset = StimulusDataset(str(csv_path))
    indices = balanced_indices(dataset, max_rows=max_rows, seed=seed)

    feature_data: Dict[str, np.ndarray] | None = None
    cache_path = None
    if feature_cache_root is not None:
        candidates = [
            feature_cache_root / age_group / f"{split}_features.npz",
            feature_cache_root / f"{age_group}_matched" / f"{split}_features.npz",
            feature_cache_root / f"{split}_features.npz",
        ]
        for candidate in candidates:
            if candidate.exists():
                cache_path = candidate
                cached = np.load(candidate, allow_pickle=False)
                feature_data = {
                    "pooled": np.asarray(cached["pooled_features" if "pooled_features" in cached.files else "features"], dtype=np.float32)[indices],
                    "final_logits": np.asarray(cached["logits"], dtype=np.float32)[indices],
                }
                break
    if feature_data is None:
        feature_data = extract_pooled_and_logits(
            csv_path=csv_path,
            indices=indices,
            batch_size=batch_size,
            device=device,
        )

    df = pd.DataFrame(
        {
            "age_group": age_group,
            "split": split,
            "row_index": indices,
            "target_label": dataset.target_labels[indices],
            "flanker_label": dataset.flanker_labels[indices],
            "response_label": dataset.response_labels[indices],
            "congruency": dataset.congruency[indices],
            "human_correct": dataset.response_labels[indices] == dataset.target_labels[indices],
            "true_rt": dataset.rts[indices],
            "feature_source": str(cache_path) if cache_path else "extracted_from_stage1_checkpoint",
        }
    )
    for layer_name, values in feature_data.items():
        df.attrs[layer_name] = values
    return df


def fit_probe(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    model = make_pipeline(
        StandardScaler(),
        SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-4,
            max_iter=2000,
            tol=1e-3,
            random_state=seed,
        ),
    )
    model.fit(train_x, train_y)
    pred = model.predict(test_x)
    return pred, {
        "accuracy": float(accuracy_score(test_y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(test_y, pred)),
    }


def add_trial_metrics(df: pd.DataFrame, layer: str, task: str, pred: np.ndarray) -> pd.DataFrame:
    out = df[
        [
            "age_group",
            "split",
            "row_index",
            "target_label",
            "flanker_label",
            "response_label",
            "congruency",
            "human_correct",
            "true_rt",
        ]
    ].copy()
    label_col = TASKS[task]
    out["feature_layer"] = layer
    out["probe_task"] = task
    out["probe_true"] = out[label_col].to_numpy(dtype=np.int64)
    out["probe_pred"] = pred.astype(np.int64)
    out["probe_correct"] = out["probe_true"] == out["probe_pred"]
    return out


def summarize_subgroups(trial_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for keys in [
        ["feature_layer", "probe_task"],
        ["feature_layer", "probe_task", "age_group"],
        ["feature_layer", "probe_task", "congruency"],
        ["feature_layer", "probe_task", "human_correct"],
        ["feature_layer", "probe_task", "age_group", "human_correct"],
    ]:
        for name, group in trial_df.groupby(keys, dropna=False):
            if not isinstance(name, tuple):
                name = (name,)
            row = {key: value for key, value in zip(keys, name)}
            row.update(
                {
                    "group": " | ".join(f"{k}={v}" for k, v in zip(keys, name)),
                    "n_trials": int(len(group)),
                    "accuracy": float(group["probe_correct"].mean()) if len(group) else np.nan,
                    "balanced_accuracy": float(
                        balanced_accuracy_score(group["probe_true"], group["probe_pred"])
                    )
                    if group["probe_true"].nunique() > 1
                    else np.nan,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def plot_accuracy(summary: pd.DataFrame, task: str, output_path: Path) -> None:
    rows = summary[(summary["probe_task"] == task) & summary["age_group"].isna() & summary["congruency"].isna() & summary["human_correct"].isna()]
    if rows.empty:
        rows = summary[(summary["probe_task"] == task) & summary["group"].str.startswith("feature_layer=", na=False)]
    order = ["pooled", "final_logits"]
    rows = rows.copy()
    rows["feature_layer"] = pd.Categorical(rows["feature_layer"], categories=order, ordered=True)
    rows = rows.sort_values("feature_layer")
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.bar(rows["feature_layer"].astype(str), rows["accuracy"], color=["#4C78A8", "#F58518"][: len(rows)])
    ax.axhline(0.25 if task != "congruency" else 0.50, color="#333333", linewidth=1, linestyle="--")
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Probe accuracy")
    ax.set_title(f"{task} decoding accuracy")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def write_memo(summary: pd.DataFrame, output_dir: Path, metadata: Dict[str, Any]) -> None:
    def acc(layer: str, task: str) -> float:
        rows = summary[
            (summary["feature_layer"] == layer)
            & (summary["probe_task"] == task)
            & summary["age_group"].isna()
            & summary["congruency"].isna()
            & summary["human_correct"].isna()
        ]
        return float(rows["accuracy"].iloc[0]) if not rows.empty else float("nan")

    pooled_flanker = acc("pooled", "flanker")
    logits_flanker = acc("final_logits", "flanker")
    pooled_target = acc("pooled", "target")
    logits_target = acc("final_logits", "target")
    pooled_cong = acc("pooled", "congruency")
    logits_cong = acc("final_logits", "congruency")
    memo = f"""# Hidden Feature Flanker Probe Full

## Files read

- `code/scripts/vgg_wongwang_lim.py`
- `code/scripts/stage1_evidence_sampler.py`
- `code/scripts/cache_vgg_stage2_features.py`
- `code/scripts/train_age_group_semisup_spea.py`
- `code/scripts/train_age_groups_efficient.py`
- age-group CSVs under `{metadata['data_root']}`
- Stage-1 checkpoint or feature cache listed in `metadata.json`

## Commands run

```bash
python code/scripts/analyze_hidden_feature_flanker_probe.py --age_groups {','.join(metadata['age_groups'])} --max_train_per_age {metadata['max_train_per_age']} --max_test_per_age {metadata['max_test_per_age']} --device {metadata['device']}
```

## Output files

- `hidden_feature_probe_summary_full.csv`
- `hidden_feature_probe_trial_level_full.csv`
- figures in `figures/`
- `metadata.json`

## Main result

This run tested two representations: pooled VGG feature and final logits.

- pooled target accuracy: {pooled_target:.3f}
- final-logit target accuracy: {logits_target:.3f}
- pooled flanker accuracy: {pooled_flanker:.3f}
- final-logit flanker accuracy: {logits_flanker:.3f}
- pooled congruency accuracy: {pooled_cong:.3f}
- final-logit congruency accuracy: {logits_cong:.3f}

## Interpretation

- If pooled flanker accuracy is clearly above 0.25 while final-logit flanker accuracy is near 0.25, the hidden representation still contains flanker direction, but the final classifier head suppresses it.
- If both pooled and final-logit flanker accuracy are near 0.25, the current VGG path is probably not retaining enough flanker direction for no-DMC Wong-Wang to use.
- If final logits decode target much better than flanker, the target-only classification objective is a plausible cause of target-dominant final evidence.
- The current probe does not yet localize conv3/conv4/conv5 separately. It answers the first low-cost question: whether the pooled hidden feature preserves flanker information before the final head.
- Leakage checks: this run uses the existing train/test split, not a random trial-level split. Image-identity and subject-level split checks are not completed here. Age-group differences are only available for the age groups included in this run.

## What this supports

- It supports using an auxiliary flanker loss if hidden features decode flanker better than final logits.
- It supports a stronger representation change if hidden features also fail to decode flanker.

## What this does not support

- It does not prove that auxiliary loss will produce human-like fast errors.
- It does not show the exact layer where flanker information disappears unless conv-layer extraction is added.
- It does not replace the no-DMC trajectory test; it only checks whether useful flanker information exists upstream.

## Next step

Use these results to justify a minimal frozen-backbone auxiliary-head smoke run. Add conv3/conv4/conv5 taps only if pooled-feature results are ambiguous or if layer localization becomes necessary.
"""
    (output_dir / "hidden_feature_flanker_probe_full.md").write_text(memo, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/age_groups")
    parser.add_argument("--feature_cache_root", default="")
    parser.add_argument("--output_dir", default="artifacts/results/model/diagnostics/hidden_feature_flanker_probe_full")
    parser.add_argument("--age_groups", default=",".join(DEFAULT_AGE_GROUPS))
    parser.add_argument("--max_train_per_age", type=int, default=4000)
    parser.add_argument("--max_test_per_age", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260522)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = resolve_path(args.data_root)
    feature_cache_root = resolve_path(args.feature_cache_root) if args.feature_cache_root else None
    output_dir = resolve_path(args.output_dir)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    age_groups = tuple(x.strip() for x in str(args.age_groups).split(",") if x.strip())

    train_frames = []
    test_frames = []
    train_features: Dict[str, List[np.ndarray]] = {"pooled": [], "final_logits": []}
    test_features: Dict[str, List[np.ndarray]] = {"pooled": [], "final_logits": []}

    for age_idx, age_group in enumerate(age_groups):
        train_df = load_or_extract_split(
            age_group=age_group,
            split="train",
            data_root=data_root,
            feature_cache_root=feature_cache_root,
            max_rows=int(args.max_train_per_age),
            batch_size=int(args.batch_size),
            device=str(args.device),
            seed=int(args.seed) + age_idx,
        )
        test_df = load_or_extract_split(
            age_group=age_group,
            split="test",
            data_root=data_root,
            feature_cache_root=feature_cache_root,
            max_rows=int(args.max_test_per_age),
            batch_size=int(args.batch_size),
            device=str(args.device),
            seed=int(args.seed) + 100 + age_idx,
        )
        for layer in train_features:
            train_features[layer].append(train_df.attrs[layer])
            test_features[layer].append(test_df.attrs[layer])
        train_df.attrs.clear()
        test_df.attrs.clear()
        train_frames.append(train_df)
        test_frames.append(test_df)

    train_meta = pd.concat(train_frames, ignore_index=True)
    test_meta = pd.concat(test_frames, ignore_index=True)
    summary_rows: List[Dict[str, Any]] = []
    trial_frames: List[pd.DataFrame] = []

    for layer in ["pooled", "final_logits"]:
        train_x = np.concatenate(train_features[layer], axis=0)
        test_x = np.concatenate(test_features[layer], axis=0)
        for task, label_col in TASKS.items():
            pred, metrics = fit_probe(
                train_x=train_x,
                train_y=train_meta[label_col].to_numpy(dtype=np.int64),
                test_x=test_x,
                test_y=test_meta[label_col].to_numpy(dtype=np.int64),
                seed=int(args.seed),
            )
            summary_rows.append(
                {
                    "feature_layer": layer,
                    "probe_task": task,
                    "group": "overall_fit",
                    "n_train": int(len(train_meta)),
                    "n_trials": int(len(test_meta)),
                    **metrics,
                }
            )
            trial_frames.append(add_trial_metrics(test_meta, layer, task, pred))

    trial_level = pd.concat(trial_frames, ignore_index=True)
    subgroup_summary = summarize_subgroups(trial_level)
    overall_summary = pd.DataFrame(summary_rows)
    summary = pd.concat([overall_summary, subgroup_summary], ignore_index=True, sort=False)
    summary.to_csv(output_dir / "hidden_feature_probe_summary_full.csv", index=False)
    trial_level.to_csv(output_dir / "hidden_feature_probe_trial_level_full.csv", index=False)

    figure_names = {
        "target": "target_decoding_by_representation.png",
        "flanker": "flanker_decoding_by_representation.png",
        "congruency": "congruency_decoding_by_representation.png",
    }
    for task in TASKS:
        plot_accuracy(summary, task, figure_dir / figure_names[task])
    flanker_rows = overall_summary[overall_summary["probe_task"] == "flanker"].copy()
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.bar(flanker_rows["feature_layer"], flanker_rows["accuracy"], color=["#4C78A8", "#F58518"])
    ax.axhline(0.25, color="#333333", linewidth=1, linestyle="--")
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Probe accuracy")
    ax.set_title("Final logits vs pooled flanker decoding")
    fig.tight_layout()
    fig.savefig(figure_dir / "pooled_vs_final_logits_flanker_accuracy.png", dpi=220)
    plt.close(fig)

    metadata = {
        "data_root": str(data_root),
        "feature_cache_root": str(feature_cache_root) if feature_cache_root else None,
        "output_dir": str(output_dir),
        "max_train_per_age": int(args.max_train_per_age),
        "max_test_per_age": int(args.max_test_per_age),
        "device": str(args.device),
        "seed": int(args.seed),
        "feature_layers": ["pooled", "final_logits"],
        "age_groups": list(age_groups),
    }
    (output_dir / "metadata.json").write_text(json.dumps(to_jsonable(metadata), indent=2), encoding="utf-8")
    write_memo(summary, output_dir, metadata)


if __name__ == "__main__":
    main()
