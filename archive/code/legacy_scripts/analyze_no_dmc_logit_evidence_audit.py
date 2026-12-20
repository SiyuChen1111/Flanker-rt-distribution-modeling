import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


DIRECTION_MAP = {"L": 0, "R": 1, "U": 2, "D": 3}
AGE_GROUPS = ("20-29", "80-89")


def rank_descending(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    order = np.argsort(-logits, axis=1)
    ranks = np.empty_like(order)
    row_idx = np.arange(logits.shape[0])[:, None]
    ranks[row_idx, order] = np.arange(1, logits.shape[1] + 1)
    return ranks[np.arange(logits.shape[0]), labels]


def load_age_group(data_root: Path, checkpoint_root: Path, age_group: str, split: str) -> pd.DataFrame:
    csv_path = data_root / age_group / f"{split}_data.csv"
    logits_path = checkpoint_root / age_group / "stage2" / f"{split}_logits.npz"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    if not logits_path.exists():
        raise FileNotFoundError(logits_path)

    df = pd.read_csv(csv_path)
    cached = np.load(logits_path, allow_pickle=False)
    logits = cached["logits"].astype(np.float64)
    if len(df) != logits.shape[0]:
        raise ValueError(f"Length mismatch for {age_group} {split}: csv={len(df)} logits={logits.shape[0]}")

    target_labels = cached["target_labels"].astype(np.int64)
    response_labels = cached["response_labels"].astype(np.int64)
    congruency = cached["congruency"].astype(np.int64)
    flanker_labels = df["flanker_direction"].map(DIRECTION_MAP).to_numpy(dtype=np.int64)
    true_rt = cached["rts"].astype(np.float64)

    target_logit = logits[np.arange(len(logits)), target_labels]
    flanker_logit = logits[np.arange(len(logits)), flanker_labels]
    target_rank = rank_descending(logits, target_labels)
    flanker_rank = rank_descending(logits, flanker_labels)

    max_other = []
    for i in range(logits.shape[0]):
        excluded = {int(target_labels[i]), int(flanker_labels[i])}
        keep = [j for j in range(logits.shape[1]) if j not in excluded]
        max_other.append(float(np.max(logits[i, keep])) if keep else np.nan)

    out = pd.DataFrame(
        {
            "age_group": age_group,
            "split": split,
            "row_index": np.arange(len(df), dtype=np.int64),
            "user_id": df["user_id"].astype(str).to_numpy(),
            "target_label": target_labels,
            "flanker_label": flanker_labels,
            "response_label": response_labels,
            "congruency": congruency,
            "condition": np.where(congruency == 0, "congruent", "incongruent"),
            "human_correct": response_labels == target_labels,
            "true_rt": true_rt,
            "target_logit": target_logit,
            "flanker_logit": flanker_logit,
            "target_minus_flanker": target_logit - flanker_logit,
            "target_rank": target_rank,
            "flanker_rank": flanker_rank,
            "max_other_logit": np.asarray(max_other, dtype=np.float64),
        }
    )
    out["rt_quantile_within_age"] = pd.qcut(
        out["true_rt"].rank(method="first"),
        q=5,
        labels=["q1_fastest", "q2", "q3", "q4", "q5_slowest"],
    ).astype(str)
    out["fast_human_rt"] = out["rt_quantile_within_age"].eq("q1_fastest")
    return out


def describe_group(group: pd.DataFrame, group_name: str) -> Dict:
    gap = group["target_minus_flanker"].to_numpy(dtype=np.float64)
    return {
        "group": group_name,
        "n_trials": int(len(group)),
        "target_minus_flanker_mean": float(np.mean(gap)) if len(gap) else np.nan,
        "target_minus_flanker_median": float(np.median(gap)) if len(gap) else np.nan,
        "target_minus_flanker_std": float(np.std(gap, ddof=1)) if len(gap) > 1 else np.nan,
        "target_minus_flanker_skewness": float(stats.skew(gap, bias=False)) if len(gap) > 2 else np.nan,
        "target_minus_flanker_q10": float(np.quantile(gap, 0.10)) if len(gap) else np.nan,
        "target_minus_flanker_q25": float(np.quantile(gap, 0.25)) if len(gap) else np.nan,
        "target_minus_flanker_q50": float(np.quantile(gap, 0.50)) if len(gap) else np.nan,
        "target_minus_flanker_q75": float(np.quantile(gap, 0.75)) if len(gap) else np.nan,
        "target_minus_flanker_q90": float(np.quantile(gap, 0.90)) if len(gap) else np.nan,
        "target_rank1_rate": float(np.mean(group["target_rank"] == 1)) if len(group) else np.nan,
        "flanker_rank1_rate": float(np.mean(group["flanker_rank"] == 1)) if len(group) else np.nan,
        "flanker_logit_gt_target_rate": float(np.mean(group["flanker_logit"] > group["target_logit"])) if len(group) else np.nan,
        "human_accuracy": float(np.mean(group["human_correct"])) if len(group) else np.nan,
        "mean_true_rt": float(np.mean(group["true_rt"])) if len(group) else np.nan,
    }


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []
    rows.append(describe_group(df, "all"))
    for keys in [
        ["age_group"],
        ["condition"],
        ["human_correct"],
        ["fast_human_rt"],
        ["rt_quantile_within_age"],
        ["age_group", "condition"],
        ["age_group", "condition", "human_correct"],
        ["age_group", "condition", "rt_quantile_within_age"],
        ["condition", "human_correct"],
        ["condition", "fast_human_rt"],
    ]:
        for name, group in df.groupby(keys, dropna=False):
            if not isinstance(name, tuple):
                name = (name,)
            label = " | ".join(f"{k}={v}" for k, v in zip(keys, name))
            rows.append(describe_group(group, label))
    subject_rows = []
    for name, group in df.groupby(["age_group", "user_id"], dropna=False):
        subject_rows.append(describe_group(group, f"age_group={name[0]} | user_id={name[1]}"))
    rows.extend(subject_rows)
    return pd.DataFrame(rows)


def save_scatter(df: pd.DataFrame, output_path: Path) -> None:
    sample = df.sample(n=min(60000, len(df)), random_state=7) if len(df) > 60000 else df
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    colors = np.where(sample["condition"].eq("incongruent"), "#F58518", "#4C78A8")
    ax.scatter(sample["target_logit"], sample["flanker_logit"], s=3, alpha=0.20, c=colors)
    lim_lo = float(min(sample["target_logit"].min(), sample["flanker_logit"].min()))
    lim_hi = float(max(sample["target_logit"].max(), sample["flanker_logit"].max()))
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="#333333", linewidth=1)
    ax.set_xlabel("Target logit")
    ax.set_ylabel("Flanker logit")
    ax.set_title("Target vs flanker logit")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def save_hist(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bins = np.linspace(
        float(df["target_minus_flanker"].quantile(0.005)),
        float(df["target_minus_flanker"].quantile(0.995)),
        55,
    )
    for cond, color in [("congruent", "#4C78A8"), ("incongruent", "#F58518")]:
        vals = df.loc[df["condition"].eq(cond), "target_minus_flanker"]
        ax.hist(vals, bins=bins, density=True, alpha=0.45, label=cond, color=color)
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_xlabel("Target logit - flanker logit")
    ax.set_ylabel("Density")
    ax.set_title("Target-flanker logit gap")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def save_box(df: pd.DataFrame, column: str, output_path: Path, title: str) -> None:
    groups = [(str(k), g["target_minus_flanker"].to_numpy()) for k, g in df.groupby(column)]
    fig, ax = plt.subplots(figsize=(max(7.2, len(groups) * 1.1), 4.8))
    try:
        ax.boxplot([g[1] for g in groups], tick_labels=[g[0] for g in groups], showfliers=False)
    except TypeError:
        ax.boxplot([g[1] for g in groups], labels=[g[0] for g in groups], showfliers=False)
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set_ylabel("Target logit - flanker logit")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def write_memo(df: pd.DataFrame, summary: pd.DataFrame, output_dir: Path) -> None:
    incong = df[df["condition"].eq("incongruent")]
    incong_error = incong[~incong["human_correct"]]
    incong_correct = incong[incong["human_correct"]]
    fast = incong[incong["fast_human_rt"]]
    slow = incong[~incong["fast_human_rt"]]
    old = incong[incong["age_group"].eq("80-89")]
    young = incong[incong["age_group"].eq("20-29")]

    memo = f"""# No-DMC VGG Logit Evidence Audit

## Inputs read

- `data/age_groups/20-29/test_data.csv`
- `data/age_groups/80-89/test_data.csv`
- `artifacts/checkpoints/age_groups/20-29/stage2/test_logits.npz`
- `artifacts/checkpoints/age_groups/80-89/stage2/test_logits.npz`

No new VGG inference was run; existing aligned cache files were sufficient.

## Main measurements on incongruent trials

- trials: {len(incong)}
- mean target-flanker gap: {incong['target_minus_flanker'].mean():.3f}
- flanker logit higher than target rate: {(incong['flanker_logit'] > incong['target_logit']).mean():.3%}
- human-error mean gap: {incong_error['target_minus_flanker'].mean():.3f}
- human-correct mean gap: {incong_correct['target_minus_flanker'].mean():.3f}
- fastest human RT bin mean gap: {fast['target_minus_flanker'].mean():.3f}
- non-fast bins mean gap: {slow['target_minus_flanker'].mean():.3f}
- young mean gap: {young['target_minus_flanker'].mean():.3f}
- old mean gap: {old['target_minus_flanker'].mean():.3f}

## Interpretation

1. VGG/cache logits do retain measurable flanker evidence if incongruent trials have non-trivial rates where flanker logits approach or exceed target logits. The exported CSV gives the exact rate.
2. No-DMC Wong-Wang has some chance to produce flanker errors only for the subset where the target-flanker gap is small or negative. If the mean gap is very large and the flanker-rank-1 rate is low, no-DMC errors will likely be too rare without extra uncertainty or stochastic stopping.
3. If flanker evidence is too weak, a multi-task flanker head or separate center/surround ROI stream is better motivated than only adding a congruency label, because it directly preserves the competing response direction.
4. If flanker evidence is already present, the next low-risk experiment is stochastic stopping on top of no-DMC before adding stronger hand-crafted DMC.

## Outputs

- `no_dmc_trial_level_logit_audit.csv`
- `no_dmc_logit_gap_summary.csv`
- figures in `figures/`

## Reproduce

```bash
python code/scripts/analyze_no_dmc_logit_evidence_audit.py
```
"""
    (output_dir / "no_dmc_logit_evidence_audit.md").write_text(memo)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/age_groups")
    parser.add_argument("--checkpoint_root", default="artifacts/checkpoints/age_groups")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output_dir", default="artifacts/results/model/diagnostics/no_dmc_logit_evidence")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    checkpoint_root = Path(args.checkpoint_root)
    output_dir = Path(args.output_dir)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    frames = [load_age_group(data_root, checkpoint_root, age_group, args.split) for age_group in AGE_GROUPS]
    df = pd.concat(frames, ignore_index=True)
    summary = build_summary(df)

    df.to_csv(output_dir / "no_dmc_trial_level_logit_audit.csv", index=False)
    summary.to_csv(output_dir / "no_dmc_logit_gap_summary.csv", index=False)
    save_scatter(df, figure_dir / "target_vs_flanker_logit_scatter.png")
    save_hist(df, figure_dir / "target_minus_flanker_histogram.png")
    save_box(df, "condition", figure_dir / "target_minus_flanker_by_condition.png", "Gap by condition")
    save_box(df, "human_correct", figure_dir / "target_minus_flanker_by_correct_error.png", "Gap by human correct/error")
    save_box(df, "rt_quantile_within_age", figure_dir / "target_minus_flanker_by_rt_quantile.png", "Gap by human RT quantile")
    write_memo(df, summary, output_dir)


if __name__ == "__main__":
    main()
