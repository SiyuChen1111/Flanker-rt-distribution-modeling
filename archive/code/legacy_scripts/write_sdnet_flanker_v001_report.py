#!/usr/bin/env python3
"""Write a compact Chinese report for the verified SDNet pilot."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts/results/serial/sdnet_flanker_v001_verified"


def model_stats(path: Path, model: str) -> dict:
    d = pd.read_csv(path / f"{model.lower()}_trial_level.csv.gz")
    v = d[d["split"].eq("validation")]
    c = v[v.committed.astype(bool)]
    return {"commit": float(v.committed.mean()), "accuracy": float(c.model_correct.mean()),
            "censored": float(v.censored.mean()), "mean_rt": float(c.pred_rt.mean()),
            "repeat_inconsistency": float(pd.read_csv(path / f"{model.lower()}_repeat_inconsistency.csv").repeat_inconsistency.mean()),
            "c_error": float(1 - c.loc[c.congruency.eq(0), "model_correct"].mean()),
            "i_error": float(1 - c.loc[c.congruency.eq(1), "model_correct"].mean())}


def main() -> None:
    lines = ["# SDNet-inspired Flanker v001 首轮报告", "", "本报告记录 P0–P2 试点和 GH 对照，不是最终模型，也不是全体参与者确认性结果。", ""]
    for source in ("final", "multilayer"):
        p = RUN / source
        manifest = json.loads((p / "manifest.json").read_text())
        score = pd.read_csv(p / "joint_scores_validation.csv")
        lines += [f"## 视觉输入：{source}", "", f"- 参与者：{manifest['n_participants']}；原始试次：{manifest['n_trials']}；发现集：{manifest['n_discovery']}；验证集：{manifest['n_validation']}。", f"- 验证集联合交叉熵（越低越好）：G0={score.loc[score.model.eq('G0'), 'joint_cross_entropy'].mean():.3f}；GH={score.loc[score.model.eq('GH'), 'joint_cross_entropy'].mean():.3f}。", ""]
        for model in ("G0", "GH"):
            s = model_stats(p, model)
            lines.append(f"- {model}：验证集承诺率 {s['commit']:.3f}，已承诺试次准确率 {s['accuracy']:.3f}，删失率 {s['censored']:.3f}，平均 RT {s['mean_rt']:.3f}s；一致错误率 {s['c_error']:.3f}，不一致错误率 {s['i_error']:.3f}；重复同一试次的反应不一致性 {s['repeat_inconsistency']:.3f}。")
        lines.append("")
    c0 = json.loads((RUN / "final" / "c0v2_match_summary.json").read_text())
    lines += ["## C0v2 对照边界", "", f"验证集与 C0v2 真正重合的试次只有 {c0['matched_rows']} 条（来自 {c0['matched_participants']} 名参与者）。因此保留了 C0v2 对照文件，但不把这组极小重合样本当作正式排名依据；正式比较前仍需建立完全相同的输入清单。", "", "## P0–P2 判断", "", "- P0：通过。缓存身份、参与者/段落边界、视觉证据可用性和重复试次索引均通过审计。", "- P1：通过工程检查。G0/GH 能自主产生随机选择、RT、少量一致和不一致错误，并对未越阈试次保留删失标记；没有把最大步数当作观测 RT。", "- P2：尚未达到合格标准。验证集删失率约 31%，已承诺试次准确率约 0.85–0.86，RT 主要集中在由固定时间步形成的窄区间；这说明当前 GRU、停止阈值和视觉读出组合还没有同时解释人类 RT–ACC 分布。", "- GH 相对 G0 的联合分数改善很小（final 约 0.018，多层约 0.029），且准确率略降，不能据此宣称跨试次残留有独立行为收益。", "- 多层视觉输入的联合分数低于 final 输入，但它同时改变了视觉时间安排，当前只能说“在这次试点中更容易拟合”，不能把收益归因于记忆。", "", "## 下一步", "", "先冻结这次试点的代码和参数；下一轮应使用完全匹配的 C0v2 输入、增加参与者覆盖，并单独校准停止阈值/步数可达性，再决定是否进入更大规模 P2。"]
    out = RUN / "report_zh.md"; out.write_text("\n".join(lines) + "\n", encoding="utf-8"); print(out)


if __name__ == "__main__":
    main()
