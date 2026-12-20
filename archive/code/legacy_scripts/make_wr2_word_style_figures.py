#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from project_paths import PROJECT_ROOT


BASE = PROJECT_ROOT / "artifacts/results/model/r5/pipeline/representative_extreme_age_subset_5000"
WR2_DIR = BASE / "wr2_uncertainty_schedule_fine_search"
FIG_DIR = WR2_DIR / "figures_word_style"
METRIC_DIR = WR2_DIR / "metrics"
SUMMARY_DIR = WR2_DIR / "summaries"
REC_ID = "WR2_fine_3744359a"


COLORS = {
    "human": "#2f4b7c",
    "model": "#f28e2b",
    "congruent": "#4e79a7",
    "incongruent": "#e15759",
    "young_20_29": "#59a14f",
    "older_80_89": "#af7aa1",
}
GROUP_LABELS = {"young_20_29": "Young 20-29", "older_80_89": "Older 80-89"}
CONG_LABELS = {"congruent": "Congruent", "incongruent": "Incongruent"}


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, name: str) -> None:
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_trial() -> pd.DataFrame:
    path = METRIC_DIR / "wr2_fine_search_top_candidates_trial_level.csv"
    trial = pd.read_csv(path)
    trial = trial[trial["model_config_id"].eq(REC_ID)].copy()
    if trial.empty:
        raise RuntimeError(f"Recommended model {REC_ID} not found in {path}")
    trial["human_rt"] = trial["true_rt"].astype(float)
    trial["model_rt"] = trial["model_rt"].astype(float)
    trial["human_correct_bool"] = trial["human_correct"].astype(bool)
    trial["model_correct_bool"] = trial["model_correct"].astype(bool)
    return trial


def source_long(trial: pd.DataFrame) -> pd.DataFrame:
    human = trial[["trial_id", "analysis_group", "congruency", "human_rt", "human_correct_bool"]].rename(
        columns={"human_rt": "rt", "human_correct_bool": "correct"}
    )
    human["source"] = "human"
    model = trial[["trial_id", "analysis_group", "congruency", "model_rt", "model_correct_bool"]].rename(
        columns={"model_rt": "rt", "model_correct_bool": "correct"}
    )
    model["source"] = "model"
    return pd.concat([human, model], ignore_index=True)


def safe_quantile(x: pd.Series, q: float) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna()
    return float(x.quantile(q)) if len(x) else np.nan


def make_signature_summary(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (source, group, cong), part in long_df.groupby(["source", "analysis_group", "congruency"], sort=False):
        correct = part[part["correct"]]
        error = part[~part["correct"]]
        rows.append(
            {
                "source": source,
                "analysis_group": group,
                "congruency": cong,
                "n": len(part),
                "accuracy": float(part["correct"].mean()),
                "error_rate": float((~part["correct"]).mean()),
                "mean_rt": float(part["rt"].mean()),
                "median_rt": float(part["rt"].median()),
                "rt_q10": safe_quantile(part["rt"], 0.10),
                "rt_q50": safe_quantile(part["rt"], 0.50),
                "rt_q90": safe_quantile(part["rt"], 0.90),
                "correct_mean_rt": float(correct["rt"].mean()) if len(correct) else np.nan,
                "error_mean_rt": float(error["rt"].mean()) if len(error) else np.nan,
                "error_minus_correct_rt": (float(error["rt"].mean()) - float(correct["rt"].mean())) if len(error) and len(correct) else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(METRIC_DIR / "wr2_recommended_signature_summary.csv", index=False)
    return out


def make_rt_quantiles(long_df: pd.DataFrame) -> pd.DataFrame:
    qs = [0.1, 0.3, 0.5, 0.7, 0.9]
    rows = []
    for (source, group, cong), part in long_df.groupby(["source", "analysis_group", "congruency"], sort=False):
        for q in qs:
            rows.append(
                {
                    "source": source,
                    "analysis_group": group,
                    "congruency": cong,
                    "quantile": q,
                    "rt": safe_quantile(part["rt"], q),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(METRIC_DIR / "wr2_recommended_rt_quantiles.csv", index=False)
    return out


def make_caf(long_df: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    rows = []
    for (source, group, cong), part in long_df.groupby(["source", "analysis_group", "congruency"], sort=False):
        part = part.dropna(subset=["rt"]).sort_values("rt").copy()
        if len(part) < n_bins:
            continue
        part["rt_bin"] = pd.qcut(part["rt"], n_bins, labels=False, duplicates="drop")
        for rt_bin, bin_part in part.groupby("rt_bin", sort=True):
            rows.append(
                {
                    "source": source,
                    "analysis_group": group,
                    "congruency": cong,
                    "rt_bin": int(rt_bin) + 1,
                    "mean_rt": float(bin_part["rt"].mean()),
                    "accuracy": float(bin_part["correct"].mean()),
                    "error_rate": float((~bin_part["correct"]).mean()),
                    "n": len(bin_part),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(METRIC_DIR / "wr2_recommended_caf_source_data.csv", index=False)
    return out


def plot_rt_distribution(long_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=False)
    bins = np.linspace(0.25, 1.45, 38)
    for i, group in enumerate(["young_20_29", "older_80_89"]):
        for j, cong in enumerate(["congruent", "incongruent"]):
            ax = axes[i, j]
            for source in ["human", "model"]:
                part = long_df[(long_df["analysis_group"].eq(group)) & (long_df["congruency"].eq(cong)) & (long_df["source"].eq(source))]
                ax.hist(part["rt"], bins=bins, density=True, histtype="step", linewidth=2.0, color=COLORS[source], label=source.capitalize())
            ax.set_title(f"{GROUP_LABELS[group]} - {CONG_LABELS[cong]}", fontsize=10)
            ax.set_xlabel("RT (s)")
            ax.set_ylabel("Density")
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0 and j == 0:
                ax.legend(frameon=False)
    fig.suptitle("RT distribution: human vs WR2 recommended model", fontsize=13)
    fig.tight_layout()
    save_fig(fig, "wr2_recommended_rt_distribution_human_vs_model")


def plot_caf(caf: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, group in zip(axes, ["young_20_29", "older_80_89"]):
        for source in ["human", "model"]:
            for cong in ["congruent", "incongruent"]:
                part = caf[(caf["analysis_group"].eq(group)) & (caf["source"].eq(source)) & (caf["congruency"].eq(cong))].sort_values("rt_bin")
                if part.empty:
                    continue
                linestyle = "-" if source == "human" else "--"
                color = COLORS[cong]
                label = f"{source.capitalize()} {CONG_LABELS[cong]}"
                ax.plot(part["rt_bin"], part["accuracy"], marker="o", linewidth=2, linestyle=linestyle, color=color, label=label)
        ax.set_title(GROUP_LABELS[group], fontsize=10)
        ax.set_xlabel("RT bin (fast to slow)")
        ax.set_ylim(0.55, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Conditional accuracy function (CAF)", fontsize=13)
    fig.tight_layout()
    save_fig(fig, "wr2_recommended_caf_human_vs_model")


def plot_accuracy_and_errors(summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    x = np.arange(2)
    width = 0.34
    for ax, group in zip(axes, ["young_20_29", "older_80_89"]):
        for offset, source in [(-width / 2, "human"), (width / 2, "model")]:
            vals = []
            for cong in ["congruent", "incongruent"]:
                row = summary[(summary["source"].eq(source)) & (summary["analysis_group"].eq(group)) & (summary["congruency"].eq(cong))]
                vals.append(float(row["error_rate"].iloc[0]))
            ax.bar(x + offset, vals, width, label=source.capitalize(), color=COLORS[source], alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(["Congruent", "Incongruent"])
        ax.set_title(GROUP_LABELS[group], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Error rate")
    axes[1].legend(frameon=False)
    fig.suptitle("Error rate by condition", fontsize=13)
    fig.tight_layout()
    save_fig(fig, "wr2_recommended_error_rate_by_condition")


def plot_correct_error_rt(summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    x = np.arange(2)
    width = 0.34
    for ax, group in zip(axes, ["young_20_29", "older_80_89"]):
        for offset, source in [(-width / 2, "human"), (width / 2, "model")]:
            vals = []
            for cong in ["congruent", "incongruent"]:
                row = summary[(summary["source"].eq(source)) & (summary["analysis_group"].eq(group)) & (summary["congruency"].eq(cong))]
                vals.append(float(row["error_minus_correct_rt"].iloc[0]))
            ax.bar(x + offset, vals, width, label=source.capitalize(), color=COLORS[source], alpha=0.9)
        ax.axhline(0, color="#333333", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(["Congruent", "Incongruent"])
        ax.set_title(GROUP_LABELS[group], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Error RT - correct RT (s)")
    axes[1].legend(frameon=False)
    fig.suptitle("Fast-error signature", fontsize=13)
    fig.tight_layout()
    save_fig(fig, "wr2_recommended_correct_error_rt_human_vs_model")


def plot_rt_quantiles(qdf: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, group in zip(axes, ["young_20_29", "older_80_89"]):
        for source in ["human", "model"]:
            for cong in ["congruent", "incongruent"]:
                part = qdf[(qdf["analysis_group"].eq(group)) & (qdf["source"].eq(source)) & (qdf["congruency"].eq(cong))].sort_values("quantile")
                linestyle = "-" if source == "human" else "--"
                ax.plot(part["quantile"], part["rt"], marker="o", color=COLORS[cong], linestyle=linestyle, linewidth=2, label=f"{source.capitalize()} {CONG_LABELS[cong]}")
        ax.set_title(GROUP_LABELS[group], fontsize=10)
        ax.set_xlabel("RT quantile")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("RT (s)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("RT quantile profile", fontsize=13)
    fig.tight_layout()
    save_fig(fig, "wr2_recommended_rt_quantile_profile_human_vs_model")


def plot_trajectory() -> None:
    path = METRIC_DIR / "wr2_fine_search_trajectory_diagnostics.csv"
    traj = pd.read_csv(path)
    traj = traj[traj["model_config_id"].eq(REC_ID)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, group in zip(axes, ["young_20_29", "older_80_89"]):
        for cong in ["congruent", "incongruent"]:
            part = traj[(traj["analysis_group"].eq(group)) & (traj["congruency"].eq(cong)) & (traj["split"].eq("human_correct"))].sort_values("time")
            if part.empty:
                continue
            ax.plot(part["time"], part["s_target_mean"], color=COLORS[cong], linewidth=2, label=f"Target {CONG_LABELS[cong]}")
            ax.plot(part["time"], part["s_flanker_mean"], color=COLORS[cong], linewidth=1.8, linestyle="--", label=f"Flanker {CONG_LABELS[cong]}")
        ax.set_title(GROUP_LABELS[group], fontsize=10)
        ax.set_xlabel("Time (s)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("WW state")
    axes[1].legend(frameon=False, fontsize=7, ncol=1)
    fig.suptitle("Target-flanker evidence trajectory", fontsize=13)
    fig.tight_layout()
    save_fig(fig, "wr2_recommended_target_flanker_trajectory")


def plot_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.5, 3.8))
    ax.axis("off")
    boxes = [
        ("Stimulus", 0.04, 0.58, 0.12, 0.22, "#dbeafe"),
        ("VGG-16\nlayer-wise evidence", 0.21, 0.58, 0.16, 0.22, "#dbeafe"),
        ("Natural layer-to-time\nschedule", 0.43, 0.58, 0.16, 0.22, "#e5e7eb"),
        ("WR2 uncertainty\nschedule", 0.64, 0.58, 0.15, 0.22, "#fde68a"),
        ("Wong-Wang\nevidence\naccumulation", 0.83, 0.58, 0.16, 0.22, "#dcfce7"),
        ("time + gap\nreadout", 0.64, 0.18, 0.15, 0.20, "#ffedd5"),
        ("RT / choice /\nCAF signatures", 0.83, 0.18, 0.16, 0.20, "#fce7f3"),
    ]
    for text, x, y, w, h, color in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#374151", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)
    arrows = [
        ((0.16, 0.69), (0.21, 0.69)),
        ((0.37, 0.69), (0.43, 0.69)),
        ((0.59, 0.69), (0.64, 0.69)),
        ((0.79, 0.69), (0.83, 0.69)),
        ((0.91, 0.58), (0.72, 0.38)),
        ((0.79, 0.28), (0.83, 0.28)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", linewidth=1.4, color="#374151"))
    ax.text(0.43, 0.37, "Word version stops mainly at the natural schedule + WW backbone.\nWR2 adds a general uncertainty-triggered timing adjustment before readout.", ha="center", va="center", fontsize=9, color="#374151")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    save_fig(fig, "wr2_model_architecture_vs_word_version")


def write_guidance(summary: pd.DataFrame, best_row: pd.Series) -> None:
    params = json.loads(best_row["parameter_setting"])
    y_incong_model = summary[(summary.source.eq("model")) & (summary.analysis_group.eq("young_20_29")) & (summary.congruency.eq("incongruent"))]["error_rate"].iloc[0]
    y_incong_human = summary[(summary.source.eq("human")) & (summary.analysis_group.eq("young_20_29")) & (summary.congruency.eq("incongruent"))]["error_rate"].iloc[0]
    lines = [
        "# WR2 model architecture and Word writing guidance",
        "",
        "## 这个模型的架构",
        "",
        "推荐模型不是推翻 Word 版 HVENet，而是在原来的主干后面加了一个很小的读出时间调度层。主干仍然是：图像输入 VGG-16，抽取不同层级的视觉证据；早期层更容易保留干扰项影响，后期层更偏目标项；这些证据再输入 Wong-Wang 竞争积累模块，产生随时间变化的内部证据轨迹。",
        "",
        "新增的 WR2 层做的事情是：当早期证据熵较高、胜者与第二名差距较小时，模型认为这个 trial 的内部证据还不稳定，于是调整证据进入读出的时间进程。它不使用 human correctness、不使用 target/flanker 标签作为控制信号，也不引入随机 lapse。",
        "",
        "## 训练/拟合流程",
        "",
        "这里不是端到端重新训练神经网络。VGG-16 固定，layer-wise evidence cache 固定，Wong-Wang 主干固定；本轮只在 WR2 时间调度参数附近做机制模型搜索。搜索目标是同时保留 RT 分布、CAF、一致试次少量快错和不一致试次错误率，而不是单纯最大化分类正确率。",
        "",
        "## 相对 Word 版的区别",
        "",
        "- Word 版：VGG layer-wise evidence -> natural schedule -> Wong-Wang accumulation -> readout。",
        "- WR2 版：在 natural schedule 和 readout 之间加入 uncertainty-dependent schedule adjustment。",
        "- 主要收益：年轻组不一致错误率明显下降，同时保留一致试次少量快错。",
        "- 主要限制：仍没有通过 strict 标准，所以应写作“进一步改善/更优候选”，不要写成最终解决。",
        "",
        "## 推荐模型关键数值",
        "",
        f"- 推荐模型：`{REC_ID}`。",
        f"- 年轻组不一致错误率：human = {y_incong_human:.4f}, model = {y_incong_model:.4f}。",
        f"- WR2 参数：compression_low={params['adaptive']['compression_low']}, compression_high={params['adaptive']['compression_high']}, theta_quantile={params['adaptive']['theta_quantile']}, temp={params['adaptive']['temp']}。",
        "",
        "## Word 里可以这样改写",
        "",
        "可以把方法部分改成：在原有 HVENet 基础上，本研究进一步加入基于内部证据不确定性的读出时间调度机制。该机制根据早期证据分布的熵和候选反应之间的证据差距，调整证据进入最终读出的时间进程，以模拟人在证据尚未充分分离时发生的过早反应。",
        "",
        "结果部分可以写成：相较于原始 HVENet，WR2 模型在保留一致试次少量快速错误的同时，降低了不一致试次中过度选择干扰项的倾向，并改善了 RT/CAF 相关行为签名。但该模型尚未达到严格拟合标准，提示当前模型仍可能缺少更完整的反应执行或视觉证据形成机制。",
        "",
        "结论部分建议写成：结果支持层级视觉证据和 Wong-Wang 积累可以作为解释冲突任务 RT 与选择行为的主干机制；进一步加入基于证据不确定性的读出时间调度后，模型对人类行为签名的解释有所改善。注意力节律路线在当前数据和模型设置下未显示稳定增益，因此更适合作为对照或负结果，而非主线解释。",
    ]
    (SUMMARY_DIR / "wr2_model_architecture_and_word_guidance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    trial = load_trial()
    long_df = source_long(trial)
    summary = make_signature_summary(long_df)
    qdf = make_rt_quantiles(long_df)
    caf = make_caf(long_df)
    best = pd.read_csv(METRIC_DIR / "wr2_fine_search_best_models.csv").iloc[0]
    plot_rt_distribution(long_df)
    plot_caf(caf)
    plot_accuracy_and_errors(summary)
    plot_correct_error_rt(summary)
    plot_rt_quantiles(qdf)
    plot_trajectory()
    plot_architecture()
    write_guidance(summary, best)


if __name__ == "__main__":
    main()
