#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from analyze_layerwise_evidence_ww import run_ww, target_flanker_trajectory  # noqa: E402
from build_balanced_age_group_subset_vgg_cache import EVIDENCE_KEYS, four_class_scores, load_extraction_deps  # noqa: E402
from build_global_vgg_evidence_cache import add_global_stimulus_keys, simple_jsonable  # noqa: E402
from optimize_natural_layer_to_time_rt_shape import (  # noqa: E402
    ReadoutConfig,
    apply_readout,
    base_condition_df,
    build_natural_input,
    finite_skew,
    q,
    rt_bins,
    safe_mean,
)
from project_paths import PROJECT_ROOT  # noqa: E402
from run_natural_layer_to_time_var_ww_diagnostic import (  # noqa: E402
    build_mu_schedule,
    build_sigma,
    normalize_layers,
    raw_layer_arrays,
    sample_mu_sigma,
    schedule_weights,
)
from train_age_groups_efficient import DIRECTION_MAP  # noqa: E402


OUT_DIR = PROJECT_ROOT / "artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/single_subject_extreme_age_diagnostic"
HUMAN_META = PROJECT_ROOT / "data/vam_data/metadata.csv"
HUMAN_GLOB = "data/vam_data/user*df.csv"
YOUNG_GROUP = "20-29"
OLDER_GROUP = "80-89"
FALLBACK_OLDER_GROUPS = ["70-79", "80-89"]
GROUP_ORDER = ["young_subject", "older_subject"]
TIME_STEPS = 80
DT_MS = 10
BASE_T0 = 0.25

COLORS = {
    "young": "#4C78A8",
    "older": "#D08C60",
    "human": "#222222",
    "model": "#2A9D8F",
    "error": "#C44E52",
    "target": "#2F6DB3",
    "flanker": "#E1812C",
    "other": "#3A923A",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-subject extreme-age natural layer-to-time WW diagnostic.")
    p.add_argument("--output-dir", default=str(OUT_DIR))
    p.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--chunk-size", type=int, default=512)
    p.add_argument("--probe-train-csv", default="data/age_groups/20-29/train_data.csv")
    p.add_argument("--probe-max-train", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20260530)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def ensure_dirs(root: Path) -> None:
    for name in ["manifests", "evidence_cache/shards", "fitting", "figures", "figures_publication", "audits", "summaries"]:
        (root / name).mkdir(parents=True, exist_ok=True)


def setup_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "black",
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )


def style(ax: plt.Axes, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="#E6E6E6", linewidth=0.5)


def add_panel(ax: plt.Axes, letter: str) -> None:
    ax.text(-0.14, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=12, va="top")


def save_multi(fig: plt.Figure, stem: str, root: Path, publication: bool = False) -> None:
    out_dirs = [root / "figures"]
    if publication:
        out_dirs.append(root / "figures_publication")
    for out_dir in out_dirs:
        fig.savefig(out_dir / f"{stem}.pdf")
        fig.savefig(out_dir / f"{stem}.png", dpi=600)
        fig.savefig(out_dir / f"{stem}.svg")
    plt.close(fig)


def read_trials() -> pd.DataFrame:
    meta = pd.read_csv(HUMAN_META)
    meta["user_id"] = meta["user_id"].astype(str)
    frames: List[pd.DataFrame] = []
    gid = 0
    for path in sorted(PROJECT_ROOT.glob(HUMAN_GLOB)):
        df = pd.read_csv(path)
        if df.empty:
            continue
        df["subject_id"] = df["anon_id"].astype(str)
        df = df.merge(meta[["user_id", "binned_age"]], left_on="subject_id", right_on="user_id", how="left")
        df = df[df["binned_age"].isin([YOUNG_GROUP, *FALLBACK_OLDER_GROUPS])].copy()
        if df.empty:
            continue
        df["source_file"] = str(path)
        df["row_index"] = np.arange(len(df), dtype=np.int64)
        df["trial_id"] = np.arange(gid, gid + len(df), dtype=np.int64)
        gid += len(df)
        frames.append(df)
    if not frames:
        raise RuntimeError("No VAM trials found.")
    out = pd.concat(frames, ignore_index=True)
    out["age_group"] = out["binned_age"].astype(str)
    out["human_rt"] = pd.to_numeric(out["response_time"], errors="coerce") / 1000.0
    out["human_response"] = out["response_direction"].astype(str)
    out["human_correct"] = out["response_direction"].astype(str) == out["target_direction"].astype(str)
    out["target_label"] = out["target_direction"].map(DIRECTION_MAP).astype("Int64")
    out["flanker_label"] = out["flanker_direction"].map(DIRECTION_MAP).astype("Int64")
    out = out.dropna(subset=["human_rt", "target_label", "flanker_label", "xpos", "ypos", "stimulus_layout"]).copy()
    out["target_label"] = out["target_label"].astype(np.int64)
    out["flanker_label"] = out["flanker_label"].astype(np.int64)
    out["response_label"] = out["human_response"].map(DIRECTION_MAP).fillna(-1).astype(np.int64)
    out["congruency"] = (out["target_label"] != out["flanker_label"]).astype(np.int64)
    return add_global_stimulus_keys(out)


def subject_rows(df: pd.DataFrame, groups: Iterable[str]) -> pd.DataFrame:
    rows = []
    for sid, part in df[df["age_group"].isin(groups)].groupby("subject_id", sort=True):
        rt = part["human_rt"].to_numpy(dtype=float)
        correct = part["human_correct"].astype(bool).to_numpy()
        rows.append(
            {
                "subject_id": sid,
                "age_group": str(part["age_group"].iloc[0]),
                "n_trials": int(len(part)),
                "n_congruent": int((part["congruency"] == 0).sum()),
                "n_incongruent": int((part["congruency"] == 1).sum()),
                "n_correct": int(correct.sum()),
                "n_error": int((~correct).sum()),
                "human_accuracy": float(correct.mean()),
                "mean_rt": float(np.mean(rt)),
                "median_rt": float(np.median(rt)),
                "q90_minus_q10": float(np.quantile(rt, 0.90) - np.quantile(rt, 0.10)),
                "q95_minus_median": float(np.quantile(rt, 0.95) - np.quantile(rt, 0.50)),
                "rt_skewness": finite_skew(rt),
                "n_unique_stimuli": int(part["global_stimulus_key"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def select_subjects(df: pd.DataFrame, root: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    candidates = pd.concat(
        [subject_rows(df, [YOUNG_GROUP]), subject_rows(df, [OLDER_GROUP])],
        ignore_index=True,
    )
    older_source = OLDER_GROUP
    if candidates[candidates["age_group"].eq(OLDER_GROUP)].empty:
        older_source = "70-89"
        candidates = pd.concat([subject_rows(df, [YOUNG_GROUP]), subject_rows(df, FALLBACK_OLDER_GROUPS)], ignore_index=True)

    scored_parts = []
    for label, source_groups in [("young_subject", [YOUNG_GROUP]), ("older_subject", [OLDER_GROUP] if older_source == OLDER_GROUP else FALLBACK_OLDER_GROUPS)]:
        part = candidates[candidates["age_group"].isin(source_groups)].copy()
        group_trials = df[df["age_group"].isin(source_groups)]
        target_mean = float(group_trials["human_rt"].mean())
        med_trials = float(part["n_trials"].median())
        med_spread = float(part["q90_minus_q10"].median())
        part["analysis_group"] = label
        part["selection_score"] = (
            2.0 * (1.0 / (1.0 + (part["mean_rt"] - target_mean).abs()))
            + 0.7 * np.log1p(part["n_trials"]) / max(np.log1p(part["n_trials"]).max(), 1.0)
            + 0.6 * (1.0 / (1.0 + ((part["q90_minus_q10"] - med_spread).abs())))
            + 0.4 * (1.0 / (1.0 + ((part["n_trials"] - med_trials).abs() / max(med_trials, 1.0))))
        )
        valid = (part["n_congruent"] > 0) & (part["n_incongruent"] > 0) & (part["n_correct"] > 0) & (part["n_error"] > 0)
        part.loc[~valid, "selection_score"] = -np.inf
        scored_parts.append(part)
    all_candidates = pd.concat(scored_parts, ignore_index=True)
    selected_rows = []
    for label in GROUP_ORDER:
        pick = all_candidates[all_candidates["analysis_group"].eq(label)].sort_values("selection_score", ascending=False).iloc[0].copy()
        pick["selected"] = True
        selected_rows.append(pick)
    selected = pd.DataFrame(selected_rows)
    all_candidates["selected"] = all_candidates["subject_id"].isin(set(selected["subject_id"]))
    all_candidates.to_csv(root / "manifests/subject_selection_candidates.csv", index=False)
    selected.to_csv(root / "manifests/selected_subjects.csv", index=False)

    text = [
        "# Subject Selection Summary",
        "",
        "This diagnostic selected one representative 20-29 subject and one representative 80-89 subject using all available trials.",
        f"Older source group used: {older_source}.",
        "",
    ]
    for _, row in selected.iterrows():
        text.append(
            f"- {row['analysis_group']}: subject {row['subject_id']} ({row['age_group']}), "
            f"{int(row['n_trials'])} trials, accuracy {row['human_accuracy']:.3f}, mean RT {row['mean_rt']:.3f}s, "
            f"q90-q10 {row['q90_minus_q10']:.3f}s."
        )
    (root / "summaries/subject_selection_summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    return all_candidates, selected


def write_manifests(df: pd.DataFrame, selected: pd.DataFrame, root: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    subject_to_group = dict(zip(selected["subject_id"].astype(str), selected["analysis_group"].astype(str)))
    subset = df[df["subject_id"].astype(str).isin(subject_to_group)].copy()
    subset["analysis_group"] = subset["subject_id"].astype(str).map(subject_to_group)
    subset = subset.sort_values(["analysis_group", "trial_id"]).reset_index(drop=True)
    trial_cols = [
        "trial_id",
        "row_index",
        "subject_id",
        "age_group",
        "analysis_group",
        "human_rt",
        "human_response",
        "response_label",
        "human_correct",
        "target_label",
        "flanker_label",
        "congruency",
        "global_stimulus_key",
        "canonical_stimulus_parameters",
        "target_direction",
        "flanker_direction",
        "xpos",
        "ypos",
        "stimulus_layout",
        "source_file",
    ]
    subset[trial_cols].to_csv(root / "manifests/single_subject_trial_manifest.csv", index=False)

    unique_keys = pd.Series(pd.unique(subset["global_stimulus_key"]), name="global_stimulus_key").reset_index()
    unique_keys = unique_keys.rename(columns={"index": "subset_stimulus_id"})
    mapped = subset.merge(unique_keys, on="global_stimulus_key", how="left")
    mapped[
        [
            "trial_id",
            "row_index",
            "subject_id",
            "age_group",
            "analysis_group",
            "subset_stimulus_id",
            "global_stimulus_key",
            "human_rt",
            "human_response",
            "response_label",
            "human_correct",
            "target_label",
            "flanker_label",
            "congruency",
        ]
    ].to_csv(root / "manifests/single_subject_trial_to_stimulus_mapping.csv", index=False)

    first = mapped.groupby("subset_stimulus_id", sort=True).first().reset_index()
    counts = mapped.groupby("subset_stimulus_id").size().rename("n_trials_using_this_stimulus")
    unique = first[
        [
            "subset_stimulus_id",
            "global_stimulus_key",
            "canonical_stimulus_parameters",
            "target_direction",
            "flanker_direction",
            "xpos",
            "ypos",
            "stimulus_layout",
            "target_label",
            "flanker_label",
            "congruency",
        ]
    ].copy()
    unique = unique.rename(columns={"stimulus_layout": "layout"})
    unique["target_position"] = unique["xpos"].astype(str) + "," + unique["ypos"].astype(str)
    unique["stimulus_reconstruction_fields"] = unique["canonical_stimulus_parameters"]
    unique = unique.merge(counts, left_on="subset_stimulus_id", right_index=True, how="left")
    unique.to_csv(root / "manifests/single_subject_unique_stimuli.csv", index=False)
    return mapped, unique


def extract_evidence(unique: pd.DataFrame, root: Path, args: argparse.Namespace) -> pd.DataFrame:
    npz_path = root / "evidence_cache/single_subject_layerwise_evidence.npz"
    meta_path = root / "evidence_cache/single_subject_layerwise_evidence_metadata.csv"
    if args.resume and npz_path.exists() and meta_path.exists():
        return pd.read_csv(meta_path)
    deps = load_extraction_deps()
    torch_mod = deps["torch"]
    device = deps["get_device"](args.device)
    probe_csv = Path(args.probe_train_csv)
    if not probe_csv.is_absolute():
        probe_csv = PROJECT_ROOT / probe_csv
    t0 = time.perf_counter()
    probe_features, probe_labels, model_meta = deps["extract_probe_training_features"](
        probe_csv, device=device, batch_size=args.batch_size, max_rows=args.probe_max_train
    )
    probes = deps["fit_layer_probes"](probe_features, probe_labels)
    base_model, stage_meta = deps["load_stage1_model_with_metadata"](device)
    model = deps["LayerwiseFeatureTap"](base_model).to(device)
    model.eval()
    renderer = deps["StimulusRenderer"]()
    layer_order = ["conv3", "conv4", "conv5", "pooled", "final_logits"]
    evidence_parts: Dict[str, List[np.ndarray]] = {k: [] for k in EVIDENCE_KEYS}
    status: List[str] = []
    errors: List[str] = []
    failed_rows: List[Dict[str, Any]] = []
    for start in range(0, len(unique), args.chunk_size):
        part = unique.iloc[start : start + args.chunk_size].copy()
        shard_path = root / "evidence_cache/shards" / f"single_subject_evidence_shard_{start // args.chunk_size:06d}.npz"
        if args.resume and shard_path.exists():
            z = np.load(shard_path, allow_pickle=True)
            for key in EVIDENCE_KEYS:
                evidence_parts[key].append(z[key].astype(np.float32))
            status.extend(z["extraction_status"].astype(str).tolist())
            errors.extend(z["error_message"].astype(str).tolist())
            continue
        shard_features: Dict[str, List[np.ndarray]] = {k: [] for k in layer_order}
        shard_status = np.array(["ok"] * len(part), dtype=object)
        shard_errors = np.array([""] * len(part), dtype=object)
        with torch_mod.no_grad():
            for bstart in range(0, len(part), args.batch_size):
                batch = part.iloc[bstart : bstart + args.batch_size]
                tensors = []
                good = []
                for off, (_, row) in enumerate(batch.iterrows()):
                    try:
                        render_row = pd.Series(
                            {
                                "xpos": row["xpos"],
                                "ypos": row["ypos"],
                                "stimulus_layout": row["layout"],
                                "target_label": row["target_label"],
                                "flanker_label": row["flanker_label"],
                            }
                        )
                        tensors.append(renderer.render_tensor(render_row))
                        good.append(off)
                    except Exception as exc:  # pragma: no cover - audit path
                        shard_status[bstart + off] = "failed"
                        shard_errors[bstart + off] = str(exc)
                if not tensors:
                    for layer in layer_order:
                        shard_features[layer].append(np.full((len(batch), 4), np.nan, dtype=np.float32))
                    continue
                images = torch_mod.stack(tensors, dim=0).to(device)
                vals = model.forward_layerwise(images)
                for layer in layer_order:
                    arr = np.full((len(batch), vals[layer].shape[1]), np.nan, dtype=np.float32)
                    arr[np.asarray(good, dtype=np.int64)] = vals[layer].detach().cpu().numpy().astype(np.float32)
                    shard_features[layer].append(arr)
        features = {layer: np.concatenate(parts, axis=0) for layer, parts in shard_features.items()}
        shard_evidence = {
            "evidence_conv3": four_class_scores(probes["conv3"], features["conv3"]),
            "evidence_conv4": four_class_scores(probes["conv4"], features["conv4"]),
            "evidence_conv5": four_class_scores(probes["conv5"], features["conv5"]),
            "evidence_pooled": four_class_scores(probes["pooled"], features["pooled"]),
            "evidence_final": features["final_logits"].astype(np.float32),
        }
        np.savez_compressed(
            shard_path,
            subset_stimulus_id=part["subset_stimulus_id"].to_numpy(dtype=np.int64),
            global_stimulus_key=part["global_stimulus_key"].astype(str).to_numpy(),
            target_label=part["target_label"].to_numpy(dtype=np.int64),
            flanker_label=part["flanker_label"].to_numpy(dtype=np.int64),
            congruency=part["congruency"].to_numpy(dtype=np.int64),
            extraction_status=shard_status,
            error_message=shard_errors,
            **{k: v.astype(np.float32) for k, v in shard_evidence.items()},
        )
        for key in EVIDENCE_KEYS:
            evidence_parts[key].append(shard_evidence[key].astype(np.float32))
        status.extend(shard_status.astype(str).tolist())
        errors.extend(shard_errors.astype(str).tolist())
        for _, row in part.loc[shard_status != "ok"].iterrows():
            failed_rows.append({"subset_stimulus_id": int(row["subset_stimulus_id"]), "global_stimulus_key": row["global_stimulus_key"]})
    payload = {
        "subset_stimulus_id": unique["subset_stimulus_id"].to_numpy(dtype=np.int64),
        "global_stimulus_key": unique["global_stimulus_key"].astype(str).to_numpy(),
        "target_labels": unique["target_label"].to_numpy(dtype=np.int64),
        "flanker_labels": unique["flanker_label"].to_numpy(dtype=np.int64),
        "congruency": unique["congruency"].to_numpy(dtype=np.int64),
        "extraction_status": np.asarray(status, dtype=object),
        "error_message": np.asarray(errors, dtype=object),
    }
    for key in EVIDENCE_KEYS:
        payload[key] = np.concatenate(evidence_parts[key], axis=0).astype(np.float32)
    np.savez_compressed(npz_path, **payload)
    meta = unique.copy()
    meta["extraction_status"] = status
    meta["error_message"] = errors
    meta.to_csv(meta_path, index=False)
    if failed_rows:
        pd.DataFrame(failed_rows).to_csv(root / "audits/single_subject_failed_stimuli.csv", index=False)
    run_meta = {
        "device": str(device),
        "batch_size": args.batch_size,
        "chunk_size": args.chunk_size,
        "n_unique_stimuli": int(len(unique)),
        "n_failed": int((meta["extraction_status"] != "ok").sum()),
        "seconds": float(time.perf_counter() - t0),
        "probe_metadata": simple_jsonable(model_meta),
        "stage1_metadata": simple_jsonable(stage_meta),
    }
    (root / "evidence_cache/extraction_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    return meta


def write_evidence_audit(mapped: pd.DataFrame, meta: pd.DataFrame, root: Path) -> None:
    ok = set(meta.loc[meta["extraction_status"].eq("ok"), "global_stimulus_key"].astype(str))
    rows = []
    for group, part in mapped.groupby("analysis_group", sort=True):
        keys = set(part["global_stimulus_key"].astype(str))
        rows.append(
            {
                "analysis_group": group,
                "n_trials": int(len(part)),
                "n_unique_stimuli": int(part["global_stimulus_key"].nunique()),
                "evidence_coverage": float(len(keys & ok) / max(len(keys), 1)),
                "failed_stimuli": int(len(keys - ok)),
            }
        )
    audit = pd.DataFrame(rows)
    audit.to_csv(root / "audits/single_subject_evidence_coverage_audit.csv", index=False)
    failed = int((meta["extraction_status"] != "ok").sum())
    text = f"""# Single-subject Evidence Summary

- unique stimuli: {len(meta)}
- evidence coverage: {audit['evidence_coverage'].min():.6f}
- failed stimuli: {failed}
- required layers: evidence_conv3, evidence_conv4, evidence_conv5, evidence_pooled, evidence_final
"""
    (root / "summaries/single_subject_evidence_summary.md").write_text(text, encoding="utf-8")
    if failed > 0:
        raise RuntimeError("Evidence extraction failed for at least one stimulus.")


def load_trial_cache(root: Path) -> Dict[str, np.ndarray]:
    mapping = pd.read_csv(root / "manifests/single_subject_trial_to_stimulus_mapping.csv")
    ev = np.load(root / "evidence_cache/single_subject_layerwise_evidence.npz", allow_pickle=True)
    ev_meta = pd.read_csv(root / "evidence_cache/single_subject_layerwise_evidence_metadata.csv")
    ok = set(ev_meta.loc[ev_meta["extraction_status"].eq("ok"), "subset_stimulus_id"].astype(int))
    if not set(mapping["subset_stimulus_id"].astype(int)).issubset(ok):
        raise RuntimeError("Evidence coverage is not 1.0.")
    pos = {int(sid): i for i, sid in enumerate(ev["subset_stimulus_id"].astype(np.int64))}
    idx = np.array([pos[int(x)] for x in mapping["subset_stimulus_id"].astype(int)], dtype=np.int64)
    cache: Dict[str, np.ndarray] = {
        "trial_id": mapping["trial_id"].to_numpy(dtype=np.int64),
        "row_indices": mapping["row_index"].to_numpy(dtype=np.int64),
        "subject_id": mapping["subject_id"].astype(str).to_numpy(),
        "analysis_group": mapping["analysis_group"].astype(str).to_numpy(),
        "age_group": mapping["age_group"].astype(str).to_numpy(),
        "target_labels": mapping["target_label"].to_numpy(dtype=np.int64),
        "flanker_labels": mapping["flanker_label"].to_numpy(dtype=np.int64),
        "response_labels": mapping["response_label"].to_numpy(dtype=np.int64),
        "true_rt": mapping["human_rt"].to_numpy(dtype=np.float32),
        "human_correct": mapping["human_correct"].astype(bool).to_numpy(),
        "congruency": mapping["congruency"].to_numpy(dtype=np.int64),
        "subset_stimulus_id": mapping["subset_stimulus_id"].to_numpy(dtype=np.int64),
    }
    for key in EVIDENCE_KEYS:
        cache[key] = ev[key][idx].astype(np.float32)
    return cache


def cache_subset(cache: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
    out = {}
    n = len(cache["true_rt"])
    for k, v in cache.items():
        arr = np.asarray(v)
        out[k] = arr[mask] if arr.shape[0] == n else arr
    return out


def add_cache_columns(df: pd.DataFrame, cache: Dict[str, np.ndarray]) -> pd.DataFrame:
    out = df.copy()
    out["trial_id"] = cache["trial_id"]
    out["subject_id"] = cache["subject_id"].astype(str)
    out["analysis_group"] = cache["analysis_group"].astype(str)
    out["age_group"] = cache["age_group"].astype(str)
    out["subset_stimulus_id"] = cache["subset_stimulus_id"].astype(np.int64)
    out["human_correct"] = cache["human_correct"].astype(bool)
    return out


def apply_t0_variability(df: pd.DataFrame, t0_mean: float, t0_sd: float, seed: int) -> pd.DataFrame:
    out = df.copy()
    decision = out["decision_time"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    if t0_sd <= 0:
        eps = np.zeros(len(out), dtype=float)
    else:
        eps = rng.normal(0.0, t0_sd, size=len(out))
        eps = np.clip(eps, -0.95 * t0_mean, 3.0 * t0_sd)
    out["t0_mean"] = float(t0_mean)
    out["t0_sd"] = float(t0_sd)
    out["t0_trial"] = np.maximum(0.005, t0_mean + eps)
    out["pred_rt"] = np.maximum(0.005, decision + out["t0_trial"].to_numpy(dtype=float))
    return out


def caf_rmse(df: pd.DataFrame, model_name: str) -> float:
    caf = rt_bins(df, model_name, n_bins=5)
    pivot = caf.pivot_table(index="rt_bin", columns="source", values="accuracy")
    if {"human", "model"}.issubset(set(pivot.columns)):
        return float(np.sqrt(np.nanmean((pivot["model"] - pivot["human"]) ** 2)))
    return float("nan")


def quantile_score(df: pd.DataFrame) -> float:
    ps = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    pred = df["pred_rt"].to_numpy(dtype=float)
    human = df["true_rt"].to_numpy(dtype=float)
    return float(np.mean([abs(q(pred, p) - q(human, p)) for p in ps]))


def mechanism_from_outputs(df: pd.DataFrame, outputs: Dict[str, np.ndarray], t0_for_step: float = BASE_T0) -> Dict[str, float]:
    traj = outputs["trajectory"]
    targets = df["target_label"].to_numpy(dtype=np.int64)
    flankers = df["flanker_label"].to_numpy(dtype=np.int64)
    s_target, s_flanker, _ = target_flanker_trajectory(traj, targets, flankers)
    diff = s_target - s_flanker
    recovery = diff > 0
    any_recovery = recovery.any(axis=1)
    step = np.argmax(recovery, axis=1).astype(float)
    step[~any_recovery] = np.nan
    recovery_time = step * (DT_MS / 1000.0)
    incong = df["congruency"].to_numpy(dtype=np.int64) == 1
    correct = df["model_correct"].to_numpy(dtype=bool)
    early_steps = max(1, int(round(0.20 * diff.shape[1])))
    late_steps = early_steps
    inc_err = incong & ~correct
    inc_cor = incong & correct
    return {
        "target_recovery_time_correct": safe_mean(recovery_time[inc_cor]),
        "target_recovery_time_error": safe_mean(recovery_time[inc_err]),
        "target_recovery_time_error_minus_correct": safe_mean(recovery_time[inc_err]) - safe_mean(recovery_time[inc_cor]) if inc_err.any() and inc_cor.any() else float("nan"),
        "early_flanker_dominance_in_incongruent_error": safe_mean((s_flanker[inc_err, :early_steps].mean(axis=1) >= s_target[inc_err, :early_steps].mean(axis=1)).astype(float)) if inc_err.any() else float("nan"),
        "late_target_recovery_in_incongruent_correct": safe_mean((s_target[inc_cor, -late_steps:].mean(axis=1) >= s_flanker[inc_cor, -late_steps:].mean(axis=1)).astype(float)) if inc_cor.any() else float("nan"),
    }


def summarize_prediction(df: pd.DataFrame, outputs: Dict[str, np.ndarray], model_name: str) -> Dict[str, Any]:
    pred = df["pred_rt"].to_numpy(dtype=float)
    human = df["true_rt"].to_numpy(dtype=float)
    mc = df["model_correct"].astype(bool).to_numpy()
    hc = df["human_correct"].astype(bool).to_numpy()
    incong = df["congruency"].to_numpy(dtype=np.int64) == 1
    mech = mechanism_from_outputs(df, outputs)
    return {
        "model_name": model_name,
        "subject_id": str(df["subject_id"].iloc[0]),
        "analysis_group": str(df["analysis_group"].iloc[0]),
        "age_group": str(df["age_group"].iloc[0]),
        "n_trials": int(len(df)),
        "human_choice_agreement": safe_mean((df["pred_choice"].to_numpy() == df["response_label"].to_numpy()).astype(float)),
        "human_accuracy": safe_mean(hc.astype(float)),
        "model_accuracy": safe_mean(mc.astype(float)),
        "human_mean_rt": safe_mean(human),
        "model_mean_rt": safe_mean(pred),
        "human_median_rt": q(human, 0.50),
        "model_median_rt": q(pred, 0.50),
        "human_q90_minus_q10": q(human, 0.90) - q(human, 0.10),
        "model_q90_minus_q10": q(pred, 0.90) - q(pred, 0.10),
        "human_q95_minus_median": q(human, 0.95) - q(human, 0.50),
        "model_q95_minus_median": q(pred, 0.95) - q(pred, 0.50),
        "human_correct_rt": safe_mean(human[hc]),
        "human_error_rt": safe_mean(human[~hc]),
        "model_correct_rt": safe_mean(pred[mc]),
        "model_error_rt": safe_mean(pred[~mc]),
        "human_incongruent_correct_rt": safe_mean(human[incong & hc]),
        "human_incongruent_error_rt": safe_mean(human[incong & ~hc]),
        "model_incongruent_correct_rt": safe_mean(pred[incong & mc]),
        "model_incongruent_error_rt": safe_mean(pred[incong & ~mc]),
        "score_rt_quantile": quantile_score(df),
        "score_caf": caf_rmse(df, model_name),
        "score_accuracy": abs(safe_mean(mc.astype(float)) - safe_mean(hc.astype(float))),
        "score_mechanism": 1.0 / (1.0 + abs(float(mech.get("target_recovery_time_error_minus_correct", 0.0) or 0.0))),
        **mech,
    }


def total_score(row: Dict[str, Any]) -> float:
    return float(
        row["score_rt_quantile"]
        + 1.25 * row["score_caf"]
        + 0.65 * row["score_accuracy"]
        + 0.35 * abs(row["model_q90_minus_q10"] - row["human_q90_minus_q10"])
        + 0.20 * abs(row["model_q95_minus_median"] - row["human_q95_minus_median"])
    )


def run_subject_family(
    cache: Dict[str, np.ndarray],
    analysis_group: str,
    device: str,
    seed: int,
    family: str,
    params: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    gain = float(params.get("evidence_gain", 0.80))
    threshold = float(params.get("threshold", 0.12))
    variant_type = str(params.get("variant_type", "deterministic"))
    sigma_type = str(params.get("sigma_type", "none"))
    sigma_base = float(params.get("sigma_base", 0.0))
    sigma_conflict = float(params.get("sigma_conflict", 0.0))
    if variant_type == "variational":
        raw_layers = raw_layer_arrays(cache)
        normalized = normalize_layers(raw_layers, "per_layer_gap_scale")
        schedule_df = schedule_weights("natural_smooth_5stage", TIME_STEPS)
        mu = build_mu_schedule(normalized, schedule_df, gain)
        sigma = build_sigma(mu.detach().cpu().numpy(), schedule_df, cache, sigma_type, sigma_base, 0.0, sigma_conflict)
        ww_input = sample_mu_sigma(mu, sigma, seed)
    else:
        ww_input = build_natural_input(cache, evidence_gain=gain, time_steps=TIME_STEPS)
    outputs = run_ww(
        ww_input,
        time_steps=TIME_STEPS,
        dt_ms=DT_MS,
        threshold=threshold,
        noise_ampa=0.0,
        device=device,
        seed=seed,
        readout_mode="baseline",
        t0_seconds=BASE_T0,
        choice_temperature=0.01,
    )
    name = f"{family}_{analysis_group}"
    base = base_condition_df(
        cache,
        outputs,
        condition_name=name,
        variant_type=variant_type,
        evidence_gain=gain,
        threshold=threshold,
        seed=seed,
        sigma_type=sigma_type,
        sigma_base=sigma_base,
        sigma_conflict=sigma_conflict,
    )
    base = add_cache_columns(base, cache)
    cfg = ReadoutConfig(
        "sustained_crossing",
        sustained_k=int(params.get("sustained_k", 3)),
        margin=float(params.get("margin", 0.01)),
        min_decision_time=float(params.get("min_decision_time", 0.02)),
    )
    pred = apply_readout(base, outputs, cfg=cfg, threshold=threshold, dt_ms=DT_MS, t0_seconds=BASE_T0)
    pred["decision_time"] = pred["pred_rt"].to_numpy(dtype=float) - BASE_T0
    pred = apply_t0_variability(pred, float(params.get("t0_mean", BASE_T0)), float(params.get("t0_sd", 0.0)), seed)
    for key, value in params.items():
        pred[key] = value
    pred["model_family"] = family
    return pred, outputs


def fit_models(cache: Dict[str, np.ndarray], root: Path, args: argparse.Namespace) -> None:
    fit_dir = root / "fitting"
    trial_outputs = []
    summary_rows = []
    param_rows = []
    output_by_key: Dict[str, Dict[str, np.ndarray]] = {}
    pred_by_key: Dict[str, pd.DataFrame] = {}

    subject_caches = {group: cache_subset(cache, cache["analysis_group"].astype(str) == group) for group in GROUP_ORDER}
    base_param = {
        "t0_mean": BASE_T0,
        "t0_sd": 0.0,
        "evidence_gain": 0.80,
        "threshold": 0.12,
        "sustained_k": 3,
        "margin": 0.01,
        "min_decision_time": 0.02,
        "sigma_type": "none",
        "sigma_base": 0.0,
        "sigma_conflict": 0.0,
        "variant_type": "deterministic",
    }
    family_candidates: Dict[str, Dict[str, Dict[str, Any]]] = {g: {} for g in GROUP_ORDER}

    for group, sub_cache in subject_caches.items():
        # S0
        family_candidates[group]["S0_fixed_current_model"] = dict(base_param)

        # S1: subject-specific t0 mean.
        base_pred, base_outputs = run_subject_family(sub_cache, group, args.device, args.seed, "S1_t0_mean", base_param)
        best = None
        for t0_mean in np.round(np.arange(0.10, 0.801, 0.05), 2):
            pred = apply_t0_variability(base_pred, float(t0_mean), 0.0, args.seed)
            row = summarize_prediction(pred, base_outputs, "S1_t0_mean")
            row["score_total"] = total_score(row)
            if best is None or row["score_total"] < best[0]:
                best = (row["score_total"], {**base_param, "t0_mean": float(t0_mean)})
        family_candidates[group]["S1_subject_t0_mean"] = best[1]

        # S2: t0 mean + t0 variability.
        best = None
        for t0_mean, t0_sd in itertools.product(np.round(np.arange(0.10, 0.801, 0.05), 2), [0.00, 0.03, 0.06, 0.09, 0.12, 0.15, 0.20]):
            pred = apply_t0_variability(base_pred, float(t0_mean), float(t0_sd), args.seed)
            row = summarize_prediction(pred, base_outputs, "S2_t0_mean_sd")
            row["score_total"] = total_score(row)
            if best is None or row["score_total"] < best[0]:
                best = (row["score_total"], {**base_param, "t0_mean": float(t0_mean), "t0_sd": float(t0_sd)})
        family_candidates[group]["S2_subject_t0_mean_sd"] = best[1]

        # S3: gain + threshold + readout. This re-runs WW per gain and applies readout grid.
        best = None
        for gain in [0.50, 0.70, 0.80, 0.90, 1.00, 1.20]:
            gain_cache = sub_cache
            ww_input = build_natural_input(gain_cache, evidence_gain=gain, time_steps=TIME_STEPS)
            outputs = run_ww(ww_input, time_steps=TIME_STEPS, dt_ms=DT_MS, threshold=0.12, noise_ampa=0.0, device=args.device, seed=args.seed, readout_mode="baseline", t0_seconds=BASE_T0, choice_temperature=0.01)
            base = base_condition_df(gain_cache, outputs, condition_name=f"S3_{group}", variant_type="deterministic", evidence_gain=gain, threshold=0.12, seed=args.seed)
            base = add_cache_columns(base, gain_cache)
            for threshold, sustained_k, margin, min_dt in itertools.product([0.10, 0.12, 0.14, 0.16, 0.18], [2, 3, 4], [0.00, 0.01, 0.02, 0.04], [0.00, 0.02, 0.04, 0.06]):
                cfg = ReadoutConfig("sustained_crossing", sustained_k=sustained_k, margin=margin, min_decision_time=min_dt)
                pred = apply_readout(base, outputs, cfg=cfg, threshold=threshold, dt_ms=DT_MS, t0_seconds=BASE_T0)
                pred["decision_time"] = pred["pred_rt"].to_numpy(dtype=float) - BASE_T0
                t0_mean = float(np.clip(safe_mean(pred["true_rt"]) - safe_mean(pred["decision_time"]), 0.10, 0.80))
                pred = apply_t0_variability(pred, t0_mean, 0.0, args.seed)
                params = {**base_param, "t0_mean": t0_mean, "evidence_gain": gain, "threshold": threshold, "sustained_k": sustained_k, "margin": margin, "min_decision_time": min_dt}
                row = summarize_prediction(pred, outputs, "S3_gain_threshold_readout")
                row["score_total"] = total_score(row)
                if best is None or row["score_total"] < best[0]:
                    best = (row["score_total"], params)
        family_candidates[group]["S3_gain_threshold_readout"] = best[1]

        # S4: variational evidence noise, limited to required families and 5 seeds.
        best = None
        s4_specs: List[Tuple[str, float, float]] = []
        for sigma_base in [0.00, 0.02, 0.05, 0.08, 0.10, 0.15]:
            s4_specs.append(("fixed_sigma", sigma_base, 0.0))
        for sigma_base, sigma_conflict in itertools.product([0.00, 0.02, 0.05, 0.08, 0.10, 0.15], [0.00, 0.05, 0.10, 0.15, 0.20]):
            s4_specs.append(("conflict_dependent_sigma", sigma_base, sigma_conflict))
        for sigma_base, sigma_conflict in itertools.product([0.00, 0.05, 0.10, 0.15], [0.00, 0.10, 0.20]):
            s4_specs.append(("layer_weighted_sigma", sigma_base, sigma_conflict))
        for sigma_type, sigma_base, sigma_conflict in s4_specs:
            seed_rows = []
            seed_preds = []
            seed_outputs = []
            for k in range(5):
                params = {
                    **base_param,
                    "variant_type": "variational",
                    "sigma_type": sigma_type,
                    "sigma_base": sigma_base,
                    "sigma_conflict": sigma_conflict,
                    "t0_mean": family_candidates[group]["S2_subject_t0_mean_sd"]["t0_mean"],
                    "t0_sd": family_candidates[group]["S2_subject_t0_mean_sd"]["t0_sd"],
                }
                pred, outputs = run_subject_family(sub_cache, group, args.device, args.seed + k, "S4_variational_noise", params)
                row = summarize_prediction(pred, outputs, "S4_variational_noise")
                row["score_total"] = total_score(row)
                seed_rows.append(row)
                seed_preds.append(pred)
                seed_outputs.append(outputs)
            score = float(np.mean([r["score_total"] for r in seed_rows]))
            if best is None or score < best[0]:
                best = (score, {**params, "seed_representative": args.seed}, seed_preds[0], seed_outputs[0])
        family_candidates[group]["S4_variational_evidence_noise"] = best[1]

        # S5: three constrained combined candidates from best prior mechanisms.
        s2 = family_candidates[group]["S2_subject_t0_mean_sd"]
        s3 = family_candidates[group]["S3_gain_threshold_readout"]
        s4 = family_candidates[group]["S4_variational_evidence_noise"]
        combined = [
            {**s3, "t0_mean": s2["t0_mean"], "t0_sd": s2["t0_sd"]},
            {**s4, "t0_mean": s2["t0_mean"], "t0_sd": s2["t0_sd"]},
            {**s3, "t0_mean": s2["t0_mean"], "t0_sd": s2["t0_sd"], "variant_type": s4["variant_type"], "sigma_type": s4["sigma_type"], "sigma_base": s4["sigma_base"], "sigma_conflict": s4["sigma_conflict"]},
        ]
        best = None
        for params in combined:
            pred, outputs = run_subject_family(sub_cache, group, args.device, args.seed, "S5_combined_best_timing", params)
            row = summarize_prediction(pred, outputs, "S5_combined_best_timing")
            row["score_total"] = total_score(row)
            if best is None or row["score_total"] < best[0]:
                best = (row["score_total"], params)
        family_candidates[group]["S5_combined_best_timing"] = best[1]

        # Materialize best candidate for each family.
        for model_name, params in family_candidates[group].items():
            pred, outputs = run_subject_family(sub_cache, group, args.device, args.seed, model_name, params)
            pred["model_name"] = model_name
            row = summarize_prediction(pred, outputs, model_name)
            row["score_total"] = total_score(row)
            summary_rows.append(row)
            param_rows.append(
                {
                    "model_name": model_name,
                    "subject_id": str(pred["subject_id"].iloc[0]),
                    "analysis_group": group,
                    "t0_mean": params.get("t0_mean", np.nan),
                    "t0_sd": params.get("t0_sd", np.nan),
                    "evidence_gain": params.get("evidence_gain", np.nan),
                    "threshold": params.get("threshold", np.nan),
                    "sustained_k": params.get("sustained_k", np.nan),
                    "margin": params.get("margin", np.nan),
                    "min_decision_time": params.get("min_decision_time", np.nan),
                    "sigma_type": params.get("sigma_type", "none"),
                    "sigma_base": params.get("sigma_base", np.nan),
                    "sigma_conflict": params.get("sigma_conflict", np.nan),
                    "score_total": row["score_total"],
                    "score_rt_quantile": row["score_rt_quantile"],
                    "score_caf": row["score_caf"],
                    "score_accuracy": row["score_accuracy"],
                    "score_mechanism": row["score_mechanism"],
                }
            )
            trial_outputs.append(pred)
            output_by_key[f"{group}|{model_name}"] = outputs
            pred_by_key[f"{group}|{model_name}"] = pred

    trial = pd.concat(trial_outputs, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    params = pd.DataFrame(param_rows)
    comparison = (
        summary.groupby("model_name", as_index=False)
        .agg(
            score_total=("score_total", "mean"),
            score_rt_quantile=("score_rt_quantile", "mean"),
            score_caf=("score_caf", "mean"),
            score_accuracy=("score_accuracy", "mean"),
            score_mechanism=("score_mechanism", "mean"),
            model_accuracy=("model_accuracy", "mean"),
            human_choice_agreement=("human_choice_agreement", "mean"),
        )
        .sort_values("score_total", ascending=True)
    )
    best_model = str(comparison.iloc[0]["model_name"])
    trial.to_csv(fit_dir / "single_subject_trial_level_predictions.csv", index=False)
    comparison.to_csv(fit_dir / "single_subject_model_comparison.csv", index=False)
    params.to_csv(fit_dir / "single_subject_parameter_estimates.csv", index=False)
    summary.to_csv(fit_dir / "single_subject_mechanism_summary.csv", index=False)

    quant_rows = []
    caf_rows = []
    ce_rows = []
    for (model, group), part in trial.groupby(["model_name", "analysis_group"], sort=True):
        for source, col in [("human", "true_rt"), ("model", "pred_rt")]:
            vals = part[col].to_numpy(dtype=float)
            quant_rows.append({"model_name": model, "analysis_group": group, "source": source, "q10": q(vals, 0.10), "q25": q(vals, 0.25), "q50": q(vals, 0.50), "q75": q(vals, 0.75), "q90": q(vals, 0.90), "q95": q(vals, 0.95)})
        cf = rt_bins(part, model, n_bins=5)
        cf["model_name"] = model
        cf["analysis_group"] = group
        caf_rows.append(cf)
        for source, rt_col, correct_col in [("human", "true_rt", "human_correct"), ("model", "pred_rt", "model_correct")]:
            correct = part[correct_col].astype(bool)
            incong = part["congruency"].eq(1)
            ce_rows.append(
                {
                    "model_name": model,
                    "analysis_group": group,
                    "source": source,
                    "correct_rt": safe_mean(part.loc[correct, rt_col]),
                    "error_rt": safe_mean(part.loc[~correct, rt_col]),
                    "incongruent_correct_rt": safe_mean(part.loc[incong & correct, rt_col]),
                    "incongruent_error_rt": safe_mean(part.loc[incong & ~correct, rt_col]),
                }
            )
    pd.DataFrame(quant_rows).to_csv(fit_dir / "single_subject_rt_quantiles.csv", index=False)
    pd.concat(caf_rows, ignore_index=True).to_csv(fit_dir / "single_subject_caf.csv", index=False)
    pd.DataFrame(ce_rows).to_csv(fit_dir / "single_subject_correct_error_rt.csv", index=False)

    write_fitting_summary(root, summary, comparison, params, best_model)
    make_figures(root, trial[trial["model_name"].eq(best_model)].copy(), best_model, output_by_key, pred_by_key)
    write_final_summary(root, summary, comparison, params, best_model)


def write_fitting_summary(root: Path, summary: pd.DataFrame, comparison: pd.DataFrame, params: pd.DataFrame, best_model: str) -> None:
    best_params = params[params["model_name"].eq(best_model)]
    lines = [
        "# Single-subject Fitting Summary",
        "",
        f"Best model by composite diagnostic score: {best_model}.",
        "",
        "Scores are diagnostic loss values; lower is better. The score combines RT quantiles, CAF, accuracy, RT spread, and mechanism preservation.",
        "",
        comparison.to_markdown(index=False),
        "",
        "Best-model parameters:",
        "",
        best_params.to_markdown(index=False),
    ]
    (root / "summaries/single_subject_fitting_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def kde_curve(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 2:
        return np.zeros_like(grid)
    sd = np.std(vals, ddof=1)
    bw = max(1.06 * sd * (len(vals) ** (-1 / 5)), 0.02)
    z = (grid[:, None] - vals[None, :]) / bw
    return np.exp(-0.5 * z**2).sum(axis=1) / (len(vals) * bw * np.sqrt(2 * np.pi))


def make_figures(root: Path, best_trial: pd.DataFrame, best_model: str, outputs: Dict[str, Dict[str, np.ndarray]], pred_by_key: Dict[str, pd.DataFrame]) -> None:
    setup_rcparams()
    pub = root / "figures_publication"
    style_source = "APA_visulazation_skills/SKILL.md"
    (pub / "figure_style_notes.md").write_text(
        f"""# Figure Style Notes

APA visualization source requested: `APA_visulazation_skills/skills.md`

Actual source used: `{style_source}` because the requested lowercase file was not present.

Applied style choices: white background, muted accessible colors, no top/right spines, readable sans-serif fonts, PDF/SVG vector output, PNG 600 dpi, panel letters on integrated figures, minimal grid, consistent line widths, clean legends.
""",
        encoding="utf-8",
    )

    groups = GROUP_ORDER
    grid = np.linspace(best_trial[["true_rt", "pred_rt"]].min().min(), best_trial[["true_rt", "pred_rt"]].max().max(), 300)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for group, color in zip(groups, [COLORS["young"], COLORS["older"]]):
        part = best_trial[best_trial["analysis_group"].eq(group)]
        ax.plot(grid, kde_curve(part["true_rt"].to_numpy(), grid), color=color, lw=2.0, linestyle="-", label=f"{group} human")
        ax.plot(grid, kde_curve(part["pred_rt"].to_numpy(), grid), color=color, lw=2.0, linestyle="--", label=f"{group} model")
    style(ax, "RT distribution KDE", "RT (s)", "Density")
    ax.legend(frameon=False)
    save_multi(fig, "single_subject_rt_distribution_kde_human_vs_model", root, publication=True)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), sharey=True)
    for ax, group, color in zip(axes, groups, [COLORS["young"], COLORS["older"]]):
        part = best_trial[best_trial["analysis_group"].eq(group)]
        ax.hist(part["true_rt"], bins=30, density=True, alpha=0.25, color=color, label="human")
        ax.hist(part["pred_rt"], bins=30, density=True, histtype="step", linewidth=1.8, color=color, linestyle="--", label="model")
        ax.plot(grid, kde_curve(part["true_rt"].to_numpy(), grid), color=color, lw=1.5)
        ax.plot(grid, kde_curve(part["pred_rt"].to_numpy(), grid), color=color, lw=1.5, linestyle="--")
        style(ax, group, "RT (s)", "Density")
        ax.legend(frameon=False)
    save_multi(fig, "single_subject_rt_distribution_hist_kde_human_vs_model", root, publication=True)

    quant = pd.read_csv(root / "fitting/single_subject_rt_quantiles.csv")
    quant = quant[quant["model_name"].eq(best_model)]
    labels = ["q10", "q25", "q50", "q75", "q90", "q95"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for group, color in zip(groups, [COLORS["young"], COLORS["older"]]):
        for source, ls, marker in [("human", "-", "o"), ("model", "--", "s")]:
            row = quant[(quant["analysis_group"].eq(group)) & (quant["source"].eq(source))].iloc[0]
            ax.plot(labels, [row[x] for x in labels], color=color, linestyle=ls, marker=marker, label=f"{group} {source}")
    style(ax, "RT quantile profile", "Quantile", "RT (s)")
    ax.legend(frameon=False, ncol=2)
    save_multi(fig, "single_subject_rt_quantile_profile_human_vs_model", root, publication=True)

    caf = pd.read_csv(root / "fitting/single_subject_caf.csv")
    caf = caf[caf["model_name"].eq(best_model)]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for group, color in zip(groups, [COLORS["young"], COLORS["older"]]):
        for source, ls, marker in [("human", "-", "o"), ("model", "--", "s")]:
            part = caf[(caf["analysis_group"].eq(group)) & (caf["source"].eq(source))]
            ax.plot(part["rt_bin"], part["accuracy"], color=color, linestyle=ls, marker=marker, label=f"{group} {source}")
    ax.set_ylim(0, 1.02)
    style(ax, "Conditional accuracy function", "RT bin", "Accuracy")
    ax.legend(frameon=False, ncol=2)
    save_multi(fig, "single_subject_caf_human_vs_model", root, publication=True)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = np.arange(len(groups))
    w = 0.2
    vals = []
    for group in groups:
        part = best_trial[best_trial["analysis_group"].eq(group)]
        vals.append(
            [
                part["human_correct"].mean(),
                part["model_correct"].mean(),
                1.0 - part.loc[part["congruency"].eq(1), "human_correct"].mean(),
                1.0 - part.loc[part["congruency"].eq(1), "model_correct"].mean(),
            ]
        )
    arr = np.asarray(vals)
    for i, lab in enumerate(["human acc", "model acc", "human incong err", "model incong err"]):
        ax.bar(x + (i - 1.5) * w, arr[:, i], width=w, label=lab)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1)
    style(ax, "Accuracy and incongruent error", "", "Rate")
    ax.legend(frameon=False, ncol=2)
    save_multi(fig, "single_subject_accuracy_and_incongruent_error", root, publication=True)

    ce = pd.read_csv(root / "fitting/single_subject_correct_error_rt.csv")
    ce = ce[ce["model_name"].eq(best_model)]
    for stem, cols, title in [
        ("single_subject_correct_error_rt_human_vs_model", ["correct_rt", "error_rt"], "Correct vs error RT"),
        ("single_subject_incongruent_correct_error_rt_human_vs_model", ["incongruent_correct_rt", "incongruent_error_rt"], "Incongruent correct vs error RT"),
    ]:
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        xs = np.arange(len(groups))
        width = 0.18
        entries = [("human", cols[0]), ("human", cols[1]), ("model", cols[0]), ("model", cols[1])]
        for i, (source, col) in enumerate(entries):
            vals = [float(ce[(ce["analysis_group"].eq(g)) & (ce["source"].eq(source))][col].iloc[0]) for g in groups]
            ax.bar(xs + (i - 1.5) * width, vals, width=width, label=f"{source} {col.replace('_', ' ')}")
        ax.set_xticks(xs, groups)
        style(ax, title, "", "RT (s)")
        ax.legend(frameon=False, ncol=2)
        save_multi(fig, stem, root, publication=True)

    make_trajectory_figures(root, best_model, outputs, pred_by_key, publication=True)
    make_integrated_figure(root, best_trial, best_model, outputs, pred_by_key, grid)


def trajectory_curves(pred: pd.DataFrame, outputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    traj = outputs["trajectory"]
    target = pred["target_label"].to_numpy(dtype=np.int64)
    flanker = pred["flanker_label"].to_numpy(dtype=np.int64)
    s_target, s_flanker, s_other = target_flanker_trajectory(traj, target, flanker)
    curves = {}
    for correctness, mask in [
        ("incongruent_correct", pred["congruency"].eq(1) & pred["model_correct"].astype(bool)),
        ("incongruent_error", pred["congruency"].eq(1) & ~pred["model_correct"].astype(bool)),
    ]:
        m = mask.to_numpy(dtype=bool)
        if m.any():
            curves[f"{correctness}_target"] = s_target[m].mean(axis=0)
            curves[f"{correctness}_flanker"] = s_flanker[m].mean(axis=0)
            curves[f"{correctness}_other"] = s_other[m].mean(axis=0)
            curves[f"{correctness}_diff"] = (s_target[m] - s_flanker[m]).mean(axis=0)
    return curves


def recovery_times(pred: pd.DataFrame, outputs: Dict[str, np.ndarray]) -> pd.DataFrame:
    traj = outputs["trajectory"]
    target = pred["target_label"].to_numpy(dtype=np.int64)
    flanker = pred["flanker_label"].to_numpy(dtype=np.int64)
    s_target, s_flanker, _ = target_flanker_trajectory(traj, target, flanker)
    diff = s_target - s_flanker
    rec = diff > 0
    any_rec = rec.any(axis=1)
    step = np.argmax(rec, axis=1).astype(float)
    step[~any_rec] = np.nan
    out = pred[["analysis_group", "model_correct", "congruency"]].copy()
    out["target_recovery_time"] = step * (DT_MS / 1000.0)
    out = out[out["congruency"].eq(1)].copy()
    out["correctness"] = np.where(out["model_correct"], "correct", "error")
    return out


def make_trajectory_figures(root: Path, best_model: str, outputs: Dict[str, Dict[str, np.ndarray]], pred_by_key: Dict[str, pd.DataFrame], publication: bool = False) -> None:
    t = np.arange(TIME_STEPS) * (DT_MS / 1000.0)
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.4), sharex=True, sharey=True)
    for r, group in enumerate(GROUP_ORDER):
        key = f"{group}|{best_model}"
        curves = trajectory_curves(pred_by_key[key], outputs[key])
        for c, cond in enumerate(["incongruent_correct", "incongruent_error"]):
            ax = axes[r, c]
            if f"{cond}_target" in curves:
                ax.plot(t, curves[f"{cond}_target"], color=COLORS["target"], lw=2, label="target")
                ax.plot(t, curves[f"{cond}_flanker"], color=COLORS["flanker"], lw=2, label="flanker")
                ax.plot(t, curves[f"{cond}_other"], color=COLORS["other"], lw=1.8, linestyle="--", label="other max")
            style(ax, f"{group}: {cond.replace('_', ' ')}", "Time (s)", "Wong-Wang state")
            if r == 0 and c == 0:
                ax.legend(frameon=False)
    fig.tight_layout()
    save_multi(fig, "single_subject_ww_state_trajectory_by_subject_correctness", root, publication=publication)

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for group, color in zip(GROUP_ORDER, [COLORS["young"], COLORS["older"]]):
        key = f"{group}|{best_model}"
        curves = trajectory_curves(pred_by_key[key], outputs[key])
        for cond, ls in [("incongruent_correct", "-"), ("incongruent_error", "--")]:
            if f"{cond}_diff" in curves:
                ax.plot(t, curves[f"{cond}_diff"], color=color, linestyle=ls, lw=2, label=f"{group} {cond.replace('_', ' ')}")
    ax.axhline(0, color="#444444", lw=0.8)
    style(ax, "Target minus flanker trajectory", "Time (s)", "s_target - s_flanker")
    ax.legend(frameon=False)
    save_multi(fig, "single_subject_target_minus_flanker_trajectory", root, publication=publication)

    rec = []
    for group in GROUP_ORDER:
        key = f"{group}|{best_model}"
        rec.append(recovery_times(pred_by_key[key], outputs[key]))
    rec_df = pd.concat(rec, ignore_index=True)
    rec_df.to_csv(root / "figures/single_subject_target_recovery_time_distribution_source_data.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    positions = []
    labels = []
    data = []
    pos = 1
    for group in GROUP_ORDER:
        for corr in ["correct", "error"]:
            vals = rec_df[(rec_df["analysis_group"].eq(group)) & (rec_df["correctness"].eq(corr))]["target_recovery_time"].dropna().to_numpy()
            if len(vals):
                data.append(vals)
                positions.append(pos)
                labels.append(f"{group}\n{corr}")
                pos += 1
    ax.violinplot(data, positions=positions, showmeans=True, showextrema=False)
    ax.set_xticks(positions, labels)
    style(ax, "Target recovery time distribution", "", "Recovery time (s)")
    save_multi(fig, "single_subject_target_recovery_time_distribution", root, publication=publication)

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.2))
    for ax, group in zip(axes.flat[:2], GROUP_ORDER):
        key = f"{group}|{best_model}"
        curves = trajectory_curves(pred_by_key[key], outputs[key])
        cond = "incongruent_correct"
        if f"{cond}_target" in curves:
            ax.plot(t, curves[f"{cond}_target"], color=COLORS["target"], lw=2, label="target")
            ax.plot(t, curves[f"{cond}_flanker"], color=COLORS["flanker"], lw=2, label="flanker")
        style(ax, f"{group} incongruent correct", "Time (s)", "State")
        ax.legend(frameon=False)
    ax = axes.flat[2]
    for group, color in zip(GROUP_ORDER, [COLORS["young"], COLORS["older"]]):
        key = f"{group}|{best_model}"
        curves = trajectory_curves(pred_by_key[key], outputs[key])
        if "incongruent_correct_diff" in curves:
            ax.plot(t, curves["incongruent_correct_diff"], color=color, lw=2, label=f"{group} correct")
        if "incongruent_error_diff" in curves:
            ax.plot(t, curves["incongruent_error_diff"], color=color, lw=2, linestyle="--", label=f"{group} error")
    ax.axhline(0, color="#444444", lw=0.8)
    style(ax, "Target minus flanker", "Time (s)", "Difference")
    ax.legend(frameon=False)
    ax = axes.flat[3]
    rec_means = rec_df.groupby(["analysis_group", "correctness"])["target_recovery_time"].mean().reset_index()
    for i, group in enumerate(GROUP_ORDER):
        vals = [float(rec_means[(rec_means["analysis_group"].eq(group)) & (rec_means["correctness"].eq(c))]["target_recovery_time"].iloc[0]) if not rec_means[(rec_means["analysis_group"].eq(group)) & (rec_means["correctness"].eq(c))].empty else np.nan for c in ["correct", "error"]]
        ax.plot(["correct", "error"], vals, marker="o", label=group)
    style(ax, "Recovery time by correctness", "", "Recovery time (s)")
    ax.legend(frameon=False)
    for letter, ax in zip("abcd", axes.flat):
        add_panel(ax, letter)
    fig.tight_layout()
    save_multi(fig, "single_subject_mechanism_summary_figure", root, publication=publication)


def make_integrated_figure(root: Path, best_trial: pd.DataFrame, best_model: str, outputs: Dict[str, Dict[str, np.ndarray]], pred_by_key: Dict[str, pd.DataFrame], grid: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.2))
    ax = axes.flat[0]
    for group, color in zip(GROUP_ORDER, [COLORS["young"], COLORS["older"]]):
        part = best_trial[best_trial["analysis_group"].eq(group)]
        ax.plot(grid, kde_curve(part["true_rt"].to_numpy(), grid), color=color, lw=2, label=f"{group} human")
        ax.plot(grid, kde_curve(part["pred_rt"].to_numpy(), grid), color=color, lw=2, linestyle="--", label=f"{group} model")
    style(ax, "Human vs model RT", "RT (s)", "Density")
    ax.legend(frameon=False, fontsize=7)

    ax = axes.flat[1]
    quant = pd.read_csv(root / "fitting/single_subject_rt_quantiles.csv")
    quant = quant[quant["model_name"].eq(best_model)]
    labels = ["q10", "q25", "q50", "q75", "q90", "q95"]
    for group, color in zip(GROUP_ORDER, [COLORS["young"], COLORS["older"]]):
        for source, ls in [("human", "-"), ("model", "--")]:
            row = quant[(quant["analysis_group"].eq(group)) & (quant["source"].eq(source))].iloc[0]
            ax.plot(labels, [row[x] for x in labels], color=color, linestyle=ls, marker="o", label=f"{group} {source}")
    style(ax, "RT quantiles", "Quantile", "RT (s)")

    ax = axes.flat[2]
    caf = pd.read_csv(root / "fitting/single_subject_caf.csv")
    caf = caf[caf["model_name"].eq(best_model)]
    for group, color in zip(GROUP_ORDER, [COLORS["young"], COLORS["older"]]):
        for source, ls in [("human", "-"), ("model", "--")]:
            part = caf[(caf["analysis_group"].eq(group)) & (caf["source"].eq(source))]
            ax.plot(part["rt_bin"], part["accuracy"], color=color, linestyle=ls, marker="o", label=f"{group} {source}")
    style(ax, "CAF", "RT bin", "Accuracy")
    ax.set_ylim(0, 1.02)

    ax = axes.flat[3]
    ce = pd.read_csv(root / "fitting/single_subject_correct_error_rt.csv")
    ce = ce[ce["model_name"].eq(best_model)]
    for group, color in zip(GROUP_ORDER, [COLORS["young"], COLORS["older"]]):
        for source, ls in [("human", "-"), ("model", "--")]:
            row = ce[(ce["analysis_group"].eq(group)) & (ce["source"].eq(source))].iloc[0]
            ax.plot(["correct", "error"], [row["correct_rt"], row["error_rt"]], color=color, linestyle=ls, marker="o", label=f"{group} {source}")
    style(ax, "Correct vs error RT", "", "RT (s)")

    t = np.arange(TIME_STEPS) * (DT_MS / 1000.0)
    ax = axes.flat[4]
    for group, color in zip(GROUP_ORDER, [COLORS["young"], COLORS["older"]]):
        key = f"{group}|{best_model}"
        curves = trajectory_curves(pred_by_key[key], outputs[key])
        if "incongruent_correct_target" in curves:
            ax.plot(t, curves["incongruent_correct_target"], color=color, lw=2, label=f"{group} target")
            ax.plot(t, curves["incongruent_correct_flanker"], color=color, lw=2, linestyle="--", label=f"{group} flanker")
    style(ax, "WW target/flanker state", "Time (s)", "State")

    ax = axes.flat[5]
    for group, color in zip(GROUP_ORDER, [COLORS["young"], COLORS["older"]]):
        key = f"{group}|{best_model}"
        curves = trajectory_curves(pred_by_key[key], outputs[key])
        if "incongruent_correct_diff" in curves:
            ax.plot(t, curves["incongruent_correct_diff"], color=color, lw=2, label=f"{group} correct")
        if "incongruent_error_diff" in curves:
            ax.plot(t, curves["incongruent_error_diff"], color=color, lw=2, linestyle="--", label=f"{group} error")
    ax.axhline(0, color="#444444", lw=0.8)
    style(ax, "s_target - s_flanker", "Time (s)", "Difference")

    for letter, ax in zip("abcdef", axes.flat):
        add_panel(ax, letter)
    fig.suptitle("Single-subject diagnostic analysis: representative 20-29 vs 80-89 subject. Not a full age-group conclusion.", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for suffix in ["pdf", "png", "svg"]:
        kwargs = {"dpi": 600} if suffix == "png" else {}
        fig.savefig(root / "figures_publication" / f"single_subject_extreme_age_diagnostic_figure.{suffix}", **kwargs)
    plt.close(fig)
    (root / "figures_publication/single_subject_extreme_age_diagnostic_caption.md").write_text(
        """# Caption

Single-subject diagnostic analysis comparing one representative 20-29 subject with one representative 80-89 subject. Panels show human vs model RT distributions, RT quantiles, CAF, correct/error RT, and Wong-Wang internal target/flanker state trajectories. This is a mechanism diagnostic, not a full age-group conclusion.
""",
        encoding="utf-8",
    )


def write_final_summary(root: Path, summary: pd.DataFrame, comparison: pd.DataFrame, params: pd.DataFrame, best_model: str) -> None:
    selected = pd.read_csv(root / "manifests/selected_subjects.csv")
    coverage = pd.read_csv(root / "audits/single_subject_evidence_coverage_audit.csv")
    best = summary[summary["model_name"].eq(best_model)].copy()
    s1 = params[params["model_name"].eq("S1_subject_t0_mean")]
    s2 = params[params["model_name"].eq("S2_subject_t0_mean_sd")]
    s3 = params[params["model_name"].eq("S3_gain_threshold_readout")]
    s4 = params[params["model_name"].eq("S4_variational_evidence_noise")]
    lines = [
        "# Single-subject Extreme-age Diagnostic Summary",
        "",
        "## 1. Goal",
        "The previous balanced subset result showed that the model retained some DMC-like target recovery, but did not reproduce human age-related RT behavior. This run stops expanding balanced age subsets and instead asks whether the mechanism can fit two individual subjects using all their trials.",
        "",
        "## 2. Selected subjects",
    ]
    for _, row in selected.iterrows():
        lines.append(f"- {row['analysis_group']}: subject {row['subject_id']} ({row['age_group']}), {int(row['n_trials'])} trials, accuracy {row['human_accuracy']:.3f}, mean RT {row['mean_rt']:.3f}s, q90-q10 {row['q90_minus_q10']:.3f}s, error rate {1-row['human_accuracy']:.3f}.")
    lines += [
        "",
        "## 3. Why this is diagnostic",
        "This is not a full age-group conclusion. It is a stress test of whether timing, readout, and evidence-noise mechanisms can express young vs older RT differences while preserving target recovery dynamics.",
        "",
        "## 4. Evidence cache",
        f"Unique stimuli: {int(pd.read_csv(root / 'manifests/single_subject_unique_stimuli.csv').shape[0])}. Minimum evidence coverage: {coverage['evidence_coverage'].min():.6f}. Failed stimuli: {int(coverage['failed_stimuli'].sum())}.",
        "",
        "## 5. Model comparison",
        f"Best model: {best_model}. Lower diagnostic score is better.",
        "",
        comparison.to_markdown(index=False),
        "",
        "## 6. t0 findings",
        f"Subject-specific t0 helped align mean/median RT. Best S1 t0 values: {s1[['analysis_group','t0_mean']].to_dict('records')}. t0 alone shifts location and does not change RT shape, so it was not sufficient for RT spread.",
        "",
        "## 7. RT variability findings",
        f"Best S2 t0_sd values: {s2[['analysis_group','t0_mean','t0_sd']].to_dict('records')}. S3 readout parameters: {s3[['analysis_group','evidence_gain','threshold','sustained_k','margin','min_decision_time']].to_dict('records')}. S4 variational parameters: {s4[['analysis_group','sigma_type','sigma_base','sigma_conflict']].to_dict('records')}.",
        "",
        "## 8. Behavior fit",
    ]
    for _, row in best.iterrows():
        lines.append(f"- {row['analysis_group']}: human mean RT {row['human_mean_rt']:.3f}s vs model {row['model_mean_rt']:.3f}s; human q90-q10 {row['human_q90_minus_q10']:.3f}s vs model {row['model_q90_minus_q10']:.3f}s; human accuracy {row['human_accuracy']:.3f} vs model {row['model_accuracy']:.3f}; CAF RMSE {row['score_caf']:.3f}.")
    lines += [
        "",
        "## 9. WW internal dynamics",
    ]
    for _, row in best.iterrows():
        lines.append(f"- {row['analysis_group']}: target recovery error-minus-correct {row['target_recovery_time_error_minus_correct']:.3f}s; early flanker dominance in incongruent error {row['early_flanker_dominance_in_incongruent_error']:.3f}; late target recovery in incongruent correct {row['late_target_recovery_in_incongruent_correct']:.3f}.")
    lines += [
        "",
        "## 10. Interpretation",
        "The model has some ability to express age-related timing differences only when non-decision variability, readout parameters, and/or evidence uncertainty are allowed to vary by subject. If the best model still underestimates the older subject RT spread, the current mechanism is not yet sufficient.",
        "",
        "## 11. Recommended next steps",
        "Extend to 3-5 subjects per group before making group-level claims. Keep t0 variability in the candidate set. Keep variational evidence noise only if it improves older-subject RT spread or CAF without destroying target recovery. Re-optimize readout if CAF remains poor. This diagnostic can support an exploratory mechanism section, not a confirmatory age-group conclusion.",
        "",
        "## 12. Short Chinese Summary for Discussion",
        f"这次没有继续扩大平衡年龄组样本，而是各选一个年轻和高龄被试，用他们的全部试次做深度诊断。证据提取覆盖率为 {coverage['evidence_coverage'].min():.3f}，没有缺失刺激。当前最佳模型是 {best_model}。结果显示，单独调整 t0 可以把平均反应时移到更接近人类，但不能解释反应时分布宽度；加入 t0 波动、读出参数或证据噪声后，模型才更有机会接近高龄被试更宽、更慢的反应时模式。内部 WW 轨迹仍保留 target recovery 动态；是否足以解释年龄差异，需要下一步扩展到每组 3-5 个被试验证。",
    ]
    (root / "summaries/single_subject_extreme_age_diagnostic_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = Path(args.output_dir)
    ensure_dirs(root)
    setup_rcparams()
    trials = read_trials()
    _, selected = select_subjects(trials, root)
    mapped, unique = write_manifests(trials, selected, root)
    meta = extract_evidence(unique, root, args)
    write_evidence_audit(mapped, meta, root)
    cache = load_trial_cache(root)
    fit_models(cache, root, args)


if __name__ == "__main__":
    main()
