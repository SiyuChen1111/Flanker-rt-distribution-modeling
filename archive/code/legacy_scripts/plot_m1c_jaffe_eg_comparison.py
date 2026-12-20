#!/usr/bin/env python3
"""Plot matched-trial M1-C analogues of Jaffe Figure 2E and 2G.

This script reads frozen predictions only; it never fits or simulates a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/vam-m1c-jaffe-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import linregress


ROOT = Path(__file__).resolve().parents[2]
BASE_PATH = ROOT / "artifacts/results/current/c0v2/baseline/data/c0v2_all_age_trial_level_predictions.csv"
MODEL_PATH = ROOT / "artifacts/results/congruent_only_lapse/01_model/m1c_trial_level.csv.gz"
DEFAULT_OUTPUT = ROOT / "artifacts/results/m1c_jaffe_eg_comparison_20261026"
AGES = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-89"]
AGE_MAP = {"70-79": "70-89", "80-89": "70-89"}
EXPECTED_COUNTS = [12, 7, 4, 11, 21, 20]
SEEDS = list(range(2026091701, 2026091711))
BOOTSTRAP_SEED = 20261026
N_BOOT = 1000
BLUE = "#13245c"
BROWN = "#8a3f27"
KEYS = ["user_id", "row_index"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def pair_trials(base: pd.DataFrame, model: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Require identical trial coverage in every seed before shared exclusions."""
    require(not base.duplicated(KEYS).any(), "Duplicate human trial keys")
    require(not model.duplicated(["seed", *KEYS]).any(), "Duplicate model seed/trial keys")
    require(set(model.model) == {"M1-C"}, "Only primary M1-C predictions are allowed")
    require(base.groupby("user_id").age_group.nunique().eq(1).all(), "Inconsistent participant age")
    for frame, columns in [(base, ["crossed", "human_correct"]),
                           (model, ["crossed", "observed_correct"])]:
        for column in columns:
            require(pd.api.types.is_bool_dtype(frame[column]), f"{column} must be boolean")
    counts = model.groupby("seed").size()
    require(len(counts) > 0 and counts.eq(len(base)).all(), "Incomplete model seed coverage")
    human = base[KEYS + ["age_group", "condition", "target_label", "flanker_label",
                         "human_correct", "human_rt", "crossed", "pred_rt"]].rename(
        columns={"age_group": "base_age", "crossed": "base_crossed"})
    joined = model.merge(human, on=KEYS, how="left", validate="many_to_one", indicator=True)
    require(joined._merge.eq("both").all(), "Unmatched model trial")
    for left, right in [("age_group", "base_age"), ("congruency", "condition"),
                        ("target", "target_label"), ("flanker", "flanker_label"),
                        ("crossed", "base_crossed")]:
        require(joined[left].eq(joined[right]).all(), f"Trial metadata mismatch: {left}")
    require(joined.observed_correct.eq(joined.observed_choice.eq(joined.target)).all(),
            "Saved correctness disagrees with observed choice")
    require(np.isfinite(joined.human_rt).all() and joined.human_rt.gt(0).all(), "Invalid human RT")
    valid = joined.crossed
    require(np.isfinite(joined.loc[valid, "observed_rt_s"]).all()
            and joined.loc[valid, "observed_rt_s"].gt(0).all(), "Invalid crossed model RT")
    require(np.allclose(joined.loc[valid, "observed_rt_s"], joined.loc[valid, "pred_rt"],
                        atol=1e-12, rtol=0), "M1-C changed frozen RTs")
    excluded = base.loc[~base.crossed, KEYS + ["age_group", "condition", "human_rt", "pred_rt"]].copy()
    excluded["reason"] = "no_sustained_crossing; excluded from BOTH Human and M1-C"
    paired = joined.loc[valid].drop(columns="_merge").copy()
    paired["age_bin"] = paired.age_group.replace(AGE_MAP)
    require(paired.age_bin.isin(AGES).all(), "Unknown age bin")
    require(set(paired.congruency) == {"congruent", "incongruent"}, "Unknown condition")
    return paired, excluded


def summarize_source(frame: pd.DataFrame, group: list[str], correct: str, rt: str) -> pd.DataFrame:
    """Correct-only RT pools conditions within person, never across people."""
    cells = frame.groupby(group + ["congruency"], observed=True)
    acc = cells[correct].mean().unstack("congruency")
    n = cells.size().unstack("congruency")
    require(acc.notna().all().all(), "A participant is missing a condition")
    result = pd.DataFrame(index=acc.index)
    for condition in ["congruent", "incongruent"]:
        result[f"accuracy_{condition}"] = acc[condition]
        result[f"n_{condition}"] = n[condition]
    result["accuracy_effect"] = acc.congruent - acc.incongruent
    correct_rows = frame.loc[frame[correct]]
    result["correct_mean_rt_s"] = correct_rows.groupby(group, observed=True)[rt].mean()
    result["n_correct"] = correct_rows.groupby(group, observed=True).size()
    require(result.notna().all().all(), "Missing participant statistic")
    return result.reset_index()


def participant_tables(paired: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    human_rows = paired.drop_duplicates(KEYS)
    human = summarize_source(human_rows, ["user_id", "age_bin"], "human_correct", "human_rt")
    by_seed = summarize_source(paired, ["seed", "user_id", "age_bin"], "observed_correct", "observed_rt_s")
    numeric = [c for c in by_seed if c not in ["seed", "user_id", "age_bin"]]
    means = by_seed.groupby(["user_id", "age_bin"], observed=True)[numeric].mean().add_prefix("model_")
    means["model_n_seeds"] = by_seed.groupby(["user_id", "age_bin"], observed=True).seed.nunique()
    human = human.rename(columns={c: f"human_{c}" for c in numeric})
    participants = human.merge(means.reset_index(), on=["user_id", "age_bin"], validate="one_to_one")
    require(participants.model_n_seeds.eq(paired.seed.nunique()).all(), "Missing participant seeds")
    require(np.array_equal(participants.human_n_congruent, participants.model_n_congruent)
            and np.array_equal(participants.human_n_incongruent, participants.model_n_incongruent),
            "Human and model trial counts differ")
    return participants.sort_values("user_id"), by_seed.sort_values(["seed", "user_id"])


def age_summary(participants: pd.DataFrame, *, n_boot: int = N_BOOT,
                seed: int = BOOTSTRAP_SEED) -> pd.DataFrame:
    """Paired participant bootstrap; seed-averaged predictions are fixed."""
    rng = np.random.default_rng(seed)
    rows = []
    for age in AGES:
        group = participants.loc[participants.age_bin.eq(age)].sort_values("user_id")
        require(len(group) > 0, f"Empty age bin: {age}")
        values = group[["human_correct_mean_rt_s", "model_correct_mean_rt_s"]].to_numpy()
        indices = rng.integers(0, len(group), size=(n_boot, len(group)))
        boot = values[indices].mean(axis=1)
        for column, source in enumerate(["Human", "M1-C"]):
            low, high = np.quantile(boot[:, column], [.025, .975])
            rows.append({"age_bin": age, "source": source, "n_participants": len(group),
                         "mean_correct_rt_s": float(values[:, column].mean()),
                         "ci95_low_s": float(low), "ci95_high_s": float(high),
                         "n_bootstrap": n_boot, "bootstrap_seed": seed})
    return pd.DataFrame(rows)


def scatter_statistics(participants: pd.DataFrame) -> dict:
    x = participants.human_accuracy_effect.to_numpy()
    y = participants.model_accuracy_effect.to_numpy()
    fit = linregress(x, y)
    return {"n_participants": len(x), "pearson_r": float(fit.rvalue),
            "ols_slope": float(fit.slope), "ols_intercept": float(fit.intercept),
            "mae_proportion": float(np.mean(np.abs(y - x))),
            "mae_percentage_points": float(100 * np.mean(np.abs(y - x))),
            "rmse_percentage_points": float(100 * np.sqrt(np.mean((y - x) ** 2))),
            "mean_signed_error_percentage_points": float(100 * (y - x).mean())}


def numerical_audit(paired: pd.DataFrame, participants: pd.DataFrame,
                    by_seed: pd.DataFrame, ages: pd.DataFrame) -> dict:
    """Independently check exported statistics against raw matched trial rows."""
    lookup = participants.set_index("user_id")
    seed_lookup = by_seed.set_index(["seed", "user_id"])
    checked = 0
    for uid, group in paired.groupby("user_id", sort=True):
        human = group.drop_duplicates(KEYS)
        h_effect = (human.loc[human.congruency.eq("congruent"), "human_correct"].mean()
                    - human.loc[human.congruency.eq("incongruent"), "human_correct"].mean())
        np.testing.assert_allclose(lookup.loc[uid, "human_accuracy_effect"], h_effect, atol=1e-14)
        np.testing.assert_allclose(lookup.loc[uid, "human_correct_mean_rt_s"],
                                   human.loc[human.human_correct, "human_rt"].mean(), atol=1e-14)
        effects, rts = [], []
        for seed, trials in group.groupby("seed", sort=True):
            effect = (trials.loc[trials.congruency.eq("congruent"), "observed_correct"].mean()
                      - trials.loc[trials.congruency.eq("incongruent"), "observed_correct"].mean())
            rt = trials.loc[trials.observed_correct, "observed_rt_s"].mean()
            np.testing.assert_allclose(seed_lookup.loc[(seed, uid), "accuracy_effect"], effect, atol=1e-14)
            np.testing.assert_allclose(seed_lookup.loc[(seed, uid), "correct_mean_rt_s"], rt, atol=1e-14)
            effects.append(effect)
            rts.append(rt)
            checked += 1
        np.testing.assert_allclose(lookup.loc[uid, "model_accuracy_effect"], np.mean(effects), atol=1e-14)
        np.testing.assert_allclose(lookup.loc[uid, "model_correct_mean_rt_s"], np.mean(rts), atol=1e-14)
    for row in ages.itertuples():
        column = "human_correct_mean_rt_s" if row.source == "Human" else "model_correct_mean_rt_s"
        np.testing.assert_allclose(row.mean_correct_rt_s,
                                   participants.loc[participants.age_bin.eq(row.age_bin), column].mean(), atol=1e-14)
    return {"participant_seed_cells_checked_from_raw": checked,
            "raw_trial_statistics_match": True, "age_means_equal_weight_participants": True,
            "paired_participant_bootstrap_only": True}


def setup_style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .8, "xtick.direction": "out", "ytick.direction": "out",
                         "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "savefig.dpi": 600})


def panel_e(ax: plt.Axes, participants: pd.DataFrame, stats: dict) -> None:
    x, y = participants.human_accuracy_effect, participants.model_accuracy_effect
    low = min(0., float(min(x.min(), y.min()))) - .006
    high = max(float(x.max()), float(y.max())) + .012
    line = np.array([low, high])
    ax.plot(line, line, color="#666666", linewidth=1, label="Equality", zorder=1)
    ax.plot(line, stats["ols_intercept"] + stats["ols_slope"] * line,
            color=BROWN, linestyle="--", linewidth=1.3, label="Linear fit", zorder=2)
    ax.scatter(x, y, s=15, color=BLUE, alpha=.85, linewidths=0, zorder=3)
    ax.set(xlim=(low, high), ylim=(low, high),
           xlabel="Participant accuracy\ncongruency effect",
           ylabel="M1-C accuracy\ncongruency effect", title="Accuracy congruency effect")
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.text(.035, .96, f"n = {stats['n_participants']} participants\n"
            f"Pearson r = {stats['pearson_r']:.3f}\n"
            f"Slope = {stats['ols_slope']:.3f}\n"
            f"MAE = {stats['mae_percentage_points']:.2f} pp",
            transform=ax.transAxes, va="top", fontsize=7.4,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 2})
    ax.legend(loc="lower right", fontsize=7, handlelength=2)
    ax.text(-.2, 1.07, "E", transform=ax.transAxes, fontweight="bold", fontsize=13)


def panel_g(ax: plt.Axes, ages: pd.DataFrame) -> None:
    positions = np.arange(len(AGES))
    width = .36
    for source, color, offset in [("Human", BLUE, -width / 2), ("M1-C", BROWN, width / 2)]:
        group = ages.loc[ages.source.eq(source)].set_index("age_bin").loc[AGES]
        center = group.mean_correct_rt_s.to_numpy()
        errors = np.array([center - group.ci95_low_s, group.ci95_high_s - center])
        require((errors >= 0).all(), "Bootstrap interval does not enclose mean")
        ax.bar(positions + offset, center, width=width, color=color, label=source,
               yerr=errors, error_kw={"elinewidth": .9, "capsize": 2, "capthick": .9,
                                     "ecolor": "#333333"})
    n = ages.loc[ages.source.eq("Human")].set_index("age_bin").loc[AGES].n_participants
    ax.set_xticks(positions, [f"{age}\n(n = {count})" for age, count in zip(AGES, n)])
    ax.tick_params(axis="x", labelsize=7)
    upper = float(ages.ci95_high_s.max())
    ax.set(ylim=(0, max(1., upper * 1.18)), xlabel="Age bin (years)",
           ylabel="Mean correct RT (s)", title="Mean RT by age")
    ax.legend(loc="upper left", ncol=2, handlelength=1.3, columnspacing=1.1)
    ax.text(-.2, 1.07, "G", transform=ax.transAxes, fontweight="bold", fontsize=13)


def render_figures(output: Path, participants: pd.DataFrame, ages: pd.DataFrame, stats: dict) -> list[Path]:
    setup_style()
    files = []
    for kind in ["E", "G", "EG"]:
        if kind == "EG":
            fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), gridspec_kw={"width_ratios": [1, 1.08]})
            panel_e(axes[0], participants, stats)
            panel_g(axes[1], ages)
            fig.subplots_adjust(left=.095, right=.98, top=.83, bottom=.25, wspace=.46)
        else:
            fig, ax = plt.subplots(figsize=(3.65, 3.8))
            if kind == "E":
                panel_e(ax, participants, stats)
            else:
                panel_g(ax, ages)
            fig.subplots_adjust(left=.22, right=.97, top=.83, bottom=.25)
        fig.text(.5, .095, "Matched trials | 10 model seeds averaged per participant", ha="center", fontsize=7)
        fig.text(.5, .05, "In-sample diagnostic; ages 40–49: n = 4", ha="center", fontsize=7, color="#555555")
        stem = {"E": "E_accuracy_congruency_effect", "G": "G_correct_mean_rt_by_age",
                "EG": "EG_m1c_jaffe_comparison"}[kind]
        for extension in ["png", "pdf", "svg"]:
            path = output / "figures" / f"{stem}.{extension}"
            fig.savefig(path, facecolor="white")
            files.append(path)
        plt.close(fig)
    return files


def write_readme(output: Path, stats: dict) -> None:
    text = f"""# M1-C 与 Jaffe 图 2E、2G 的同类指标对照

这里只读取冻结结果，没有重新拟合或运行模型。目标是展示准确率条件差异的逐人预测，以及各年龄组平均正确反应时间的接近程度；不预设模型已经拟合良好。

- [E、G 合版 PNG](figures/EG_m1c_jaffe_comparison.png) · [PDF](figures/EG_m1c_jaffe_comparison.pdf) · [可编辑 SVG](figures/EG_m1c_jaffe_comparison.svg)
- [E 准确率差异散点图](figures/E_accuracy_congruency_effect.png) · [PDF](figures/E_accuracy_congruency_effect.pdf) · [SVG](figures/E_accuracy_congruency_effect.svg)
- [G 六年龄组反应时间](figures/G_correct_mean_rt_by_age.png) · [PDF](figures/G_correct_mean_rt_by_age.pdf) · [SVG](figures/G_correct_mean_rt_by_age.svg)

## E 图说明

横轴为人类一致条件准确率减去不一致条件准确率，纵轴为 M1-C 同一指标。准确率以 0—1 比例表示；pp 指百分点。深蓝散点每点对应一位参与者，共 75 点；灰色实线为相等参考线，棕色虚线为含截距的最小二乘拟合线。模型先逐人、逐模拟计算，再平均十次模拟。Pearson r = {stats['pearson_r']:.4f}，斜率 = {stats['ols_slope']:.4f}，平均绝对预测误差 = {stats['mae_percentage_points']:.3f} 个百分点，RMSE = {stats['rmse_percentage_points']:.3f} 个百分点。这些指标用于描述对应程度，不作显著性检验或优势宣称。

## G 图说明

深蓝为人类，棕色为 M1-C，使用当前 A 组的两种颜色；本图颜色区分数据来源，不代表一致/不一致条件。每位参与者只用其自身正确反应计算平均 RT，合并两种条件后按正确试次计算，不把两个条件简单平均。模型再逐人平均十次模拟的正确 RT 均值，最后在年龄组内对参与者等权平均。

六组人数依次为 12、7、4、11、21、20；40—49 岁组仅 4 人，其年龄比较应谨慎解释。70—79 和 80—89 岁参与者直接合并为 70—89 岁，不平均原七组的组均值。柱状图从零起画，不裁切柱高。

误差条为参与者平均值的 95% 百分位自助置信区间，共 1,000 次抽样，随机种子 20261026。同年龄组的人类与模型使用相同的参与者重抽样索引。模型十次模拟先平均，既不视为额外参与者，也不把区间解释为模型种子变化或试次抽样的不确定性。

## 配对与排除

模型仅选 model == M1-C，不含 M1-C-Uniform。原始选择为七年龄组各 5,000 试次，共 35,000 个试次、75 位参与者。按 user_id 与 row_index 对齐，人类数据直接来自冻结基线表中同一试次的 human_correct、human_rt。十次模拟逐一核对试次完整性、年龄、条件、目标/干扰方向、有效决策标记、正确性和未改变的 RT。

70—79 岁的一条记录没有有效持续越阈决策，即使其保存的正确性字段为真，也不能当作观察到的正确反应；本次从人类和每次模型模拟中共同排除。实际每方每次使用 34,999 个配对试次。排除明细见 data/excluded_trials.csv，纳入键见 data/matched_trial_keys.csv。

## 与原文比较的边界

参照 [Jaffe 等原文图 2](https://elifesciences.org/articles/98351/figures#fig2)及本地原文代码：准确率差异为一致减不一致；G 图只统计正确反应；置信区间按参与者计算。当前只画 E、G，不画漂移率 F。

原文在未参与训练的刺激上评估逐人拟合模型；本项目 M1-C 使用年龄组参数和代表性抽样，属于样本内诊断，不能因图形或指标接近就宣称优于原文模型。这里没有提取或叠加原文 VAM 预测，也没有重新构建其训练/测试划分。

M1-C 不改变单条记录的 RT，但它会改变哪些一致试次被归为正确，因此“正确试次平均 RT”仍可能随输出失误种子发生小幅变化。

## 复现与核对

运行 code/scripts/plot_m1c_jaffe_eg_comparison.py，可用 --output-dir 指定一个不存在的新目录。脚本拒绝覆盖已有结果目录。

- data/participant_metrics.csv：75 人的人类指标、模型十次平均指标和试次数。
- data/model_participant_seed_metrics.csv：750 个参与者×模拟单元的指标。
- data/age_summary.csv：六组的均值、人数、置信区间。
- data/scatter_statistics.json：散点图相关、斜率、误差。
- manifest.json：来源指纹、计算定义、环境与原文件未变核验。
- qa.json：逐条记录复算与导出检查结果。
"""
    (output / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    require(not output.exists(), f"Refusing to overwrite result directory: {output}")
    source_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in [BASE_PATH, MODEL_PATH]}
    base = pd.read_csv(BASE_PATH, low_memory=False)
    columns = ["model", "seed", *KEYS, "age_group", "congruency", "target", "flanker",
               "observed_choice", "observed_correct", "crossed", "observed_rt_s"]
    model = pd.read_csv(MODEL_PATH, usecols=columns)
    model = model.loc[model.model.eq("M1-C")].copy()
    require(len(base) == 35000 and base.user_id.nunique() == 75, "Frozen base scope changed")
    require(sorted(model.seed.unique()) == SEEDS, "Unexpected M1-C seeds")
    paired, excluded = pair_trials(base, model)
    require(len(excluded) == 1 and excluded.iloc[0].age_group == "70-79", "Censoring scope changed")
    require(len(paired) == 34999 * 10, "Matched trial count changed")
    participants, by_seed = participant_tables(paired)
    require(len(participants) == 75, "Expected exactly 75 scatter points")
    require(participants.groupby("age_bin").size().reindex(AGES).tolist() == EXPECTED_COUNTS,
            "Unexpected age-group participant counts")
    ages = age_summary(participants)
    stats = scatter_statistics(participants)
    audit = numerical_audit(paired, participants, by_seed, ages)
    output.mkdir(parents=True)
    (output / "data").mkdir()
    (output / "figures").mkdir()
    participants.to_csv(output / "data/participant_metrics.csv", index=False)
    by_seed.to_csv(output / "data/model_participant_seed_metrics.csv", index=False)
    ages.to_csv(output / "data/age_summary.csv", index=False)
    excluded.to_csv(output / "data/excluded_trials.csv", index=False)
    paired.drop_duplicates(KEYS)[KEYS + ["age_group", "age_bin", "congruency"]].sort_values(KEYS).to_csv(
        output / "data/matched_trial_keys.csv", index=False)
    (output / "data/scatter_statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    figures = render_figures(output, participants, ages, stats)
    write_readme(output, stats)
    after = {str(p.relative_to(ROOT)): sha256(p) for p in [BASE_PATH, MODEL_PATH]}
    require(source_hashes == after, "Frozen sources changed")
    manifest = {"purpose": "matched-trial M1-C analogues of Jaffe Figure 2E/G",
                "model_runs": 0, "fits": 0, "source_sha256": source_hashes, "sources_unchanged": True,
                "script_sha256": sha256(Path(__file__)), "model_seeds": SEEDS,
                "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_samples": N_BOOT,
                "bootstrap_unit": "participant; paired source indices; fixed seed-averaged model",
                "age_order": AGES, "participant_counts": EXPECTED_COUNTS,
                "included_unique_trials": 34999, "excluded_unique_trials": 1,
                "human_source": "paired frozen baseline human_correct and human_rt",
                "accuracy_effect": "accuracy_congruent minus accuracy_incongruent",
                "rt": "correct trials only; participant mean; model seed mean; equal participant age mean",
                "colors": {"Human_or_scatter": BLUE, "M1-C_or_fit": BROWN},
                "status": "in-sample representative-subset diagnostic; not a held-out VAM comparison",
                "reference": "https://elifesciences.org/articles/98351/figures#fig2",
                "reference_implementation": "code/vam/vam/mixins.py::BasicAnalysisMixin; manuscript/figures.py::Figure2",
                "environment": {"numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
                "figures": [str(p.relative_to(output)) for p in figures]}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    qa = {"status": "PASS_NUMERICAL", **audit, "scatter_points": 75, "age_bins": 6,
          "participant_seed_cells": len(by_seed), "matched_rows_per_seed": 34999,
          "excluded_no_crossing_from_both_sources": 1, "sources_unchanged": True,
          "figure_files": len(figures), "visual_review": "pending"}
    (output / "qa.json").write_text(json.dumps(qa, indent=2) + "\n")
    print(json.dumps({"output": str(output), "scatter": stats, "qa": qa}, indent=2))


if __name__ == "__main__":
    main()
