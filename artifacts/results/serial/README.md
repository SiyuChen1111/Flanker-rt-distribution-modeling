# Serial dependence 实验线索引

## 当前结论

这批实验尚未得到可以替换 C0v2 的 serial-dependence 模型。C0v2 继续作为固定父模型；所有历史模块都属于机制诊断、探索性候选或未完成实验。

目前最可靠的新发现来自人类数据，而不是新增模型：上一题错误之后，下一题正确反应平均更慢，错误风险也更高；错误风险关联可延续数个 trial。选择历史和条件历史对 RT 也有信息，但对错误风险的独立支持较弱。现有模型仍缺少足够的一致条件错误，因此很多结果历史指标无法稳定评价。

## 推荐阅读顺序

| 顺序 | 实验 | 目的 | 结果与状态 | 主要入口 |
|---:|---|---|---|---|
| 1 | SD1 持续恢复脆弱性 | 在 VGG 与 Wong-Wang 之间减弱目标、增强干扰，并让状态跨 trial 延续 | 单个 trial 内可使恢复和 RT 变慢，但真实连续记录中没有改变选择；未形成错误序列依赖。探索性，未升级 | [报告](overview/candidate_SD1_persistent_target_recovery/final_report.md) |
| 2 | SA1 持续空间注意 | 在 VGG 中间层让注意范围随时间收拢，并让收拢状态跨 trial 延续 | 确实改变了空间表征，但没有按预期同时产生更多快速错误和更差恢复；未进入正式序列检验。探索性，未升级 | [报告](overview/candidate_SA1_spatial_persistent_attention_20260909/final_report.md) |
| 3 | 低秩 rank-1/rank-2 | 用一个恢复状态和一个方向状态调节 WW 前证据，同时保留右偏 RT 对照 | 只改变少量选择，lag 1-5 未稳定复现人类衰减。探索性，未升级 | [报告](overview/low_rank_history_rt_model_20260911_v2/README.md) |
| 4 | 连续 rank-1 留出检查 | 在 75 人、33,661 条连续记录中比较真实顺序与打乱顺序 | 真实与打乱的验证差异接近零，未通过升级条件 | [报告](overview/continuous_rank1_holdout_final2/README.md) |
| 5 | 证据噪声与可达到性重评 | 检查零均值证据变异和目标-干扰对比度调整能否补足快速错误 | 20 个噪声候选和 3 个可达到性对照均未达到固定改善标准；旧的“整个证据层失败”表述已撤回 | [报告](overview/history_evaluation_reassessment_20260911/reassessment_report.md) |
| 6 | 人类三类历史分解 | 分开检验选择、条件、结果历史 | 结果历史同时关联 RT 和错误风险，证据最强；选择与条件历史主要支持 RT | [报告](overview/history_evaluation_reassessment_20260911/reassessment_report.md) |
| 7 | A/B choice-condition 路线 | 比较只调时间与调 WW 前证据 | A_choice 通过 RT 指标；B_choice 也通过但参数触及边界；条件历史和联合模型未通过 | [报告](overview/choice_condition_history_comparison_20260911_v2/README.md) |
| 8 | 持续方向选择状态 | 检查上一选择的方向残留是否跨多个 trial | 只有无持续性的即时版本通过，且强度触及边界；持续版本未复制人类方向 | [报告](overview/persistent_choice_trace_comparison_20260911_v1/report.md) |
| 9 | 方向增益与早期干扰抑制 | 让上一选择增强同方向证据，并暂时抑制当前 flanker | 0/6 个历史候选通过；RT 数值略有改善，但选择历史方向不对 | [报告](overview/choice_history_gain_inhibition_comparison_20260912_v1/report.md) |
| 10 | 两通道相对证据诊断 | 判断四方向竞争能否压缩为目标与 flanker 的相对竞争 | 另外两个方向很少进入竞争，但两通道只有约 50.1% trial 完成决定，不能替代四通道 | [报告](overview/two_channel_relative_evidence_diagnostic_20260913_v1/report.md) |
| 11 | 双时间尺度结果历史 | 用慢速易错状态解释错误聚集，用短暂觉察状态解释后错误减速 | 按 20 分钟限制中断；已完成候选均因一致条件错误不足而无法评价，后半实验未运行 | [中断说明](overview/dual_state_outcome_history_20260914_v1/interrupted_run_note_zh.md) |

## 相关旁支实验

这些结果帮助定位问题，但不属于已通过的 serial-dependence 机制：

| 实验 | 结果 | 与本实验线的关系 |
|---|---|---|
| SA2/SA3 纯空间抑制 | 更强抑制反而继续减少不一致错误和快速错误 | 说明直接压低 flanker 不能补足人类快速错误 |
| CR1 竞争恢复 | 早期的 RT 改善来自时间重建错误；纠正后只改变 1 次选择，也未通过序列检验 | 已撤回旧改善结论，C0v2 保持不变 |
| LVA1 后期视觉加速 | 发现样本的 RT 分布误差约改善 7%，尚未完成独立验证 | 这是 trial 内时间安排，不解释跨 trial 历史 |
| M3/M3b 右偏非决策时间 | M3 的年龄组初筛改善右偏；M3b 参与者级验证不稳定 | 只能解释 RT 形状，不能解释选择或错误序列 |
| HLA1 个体速度校准 | 56/75 人和七个年龄组的 RT 分布改善 | 是个体速度校准，不解释 flanker 竞争或 serial dependence |

## 这批工作解决了什么

- 建立了固定 C0v2 父模型、真实连续 trial 边界、因果决定时刻和删失规则。
- 明确区分了选择历史、条件历史和结果历史，避免把所有相邻 trial 影响混成一个状态。
- 建立了统一的 RT、CAF、fast-error、错误转移、lag 1-5、捕获和恢复图形与数值检查。
- 证明目标与 flanker 是四通道证据中的主要竞争双方，同时证明直接删除另外两个通道会破坏完成决定的比例。
- 排除了几种具体实现：简单持续恢复脆弱性、持续空间收拢、固定低秩方向残留和固定早期 flanker 抑制都不足以解释人类历史效应。

## 尚未解决的问题

- 模型仍几乎不产生一致条件错误，导致结果历史的关键比较经常无法评价。
- 没有一个历史机制同时保留现有 RT、CAF 和快速错误表现，并复现人类 lag 1-5 的衰减。
- 选择历史能改善部分 RT，但尚不能确定它发生在反应执行阶段还是证据竞争阶段。
- 历史任务版本是否提供逐 trial 正误反馈仍未确认，因此结果历史不能直接解释为明确的错误觉察。
- 双时间尺度结果历史实验没有完成，不能把中断结果写成模型失败。

## 文件保留规则

本索引不移动原始结果目录，因为报告、代码和图形之间已有路径引用。Git 只保留以下内容：

- 实验入口、共用评估脚本和回归测试；
- 每个主要实验的一份结论报告；
- 小型协议、锁定参数和核心汇总表；
- 机制示意图的 PDF/SVG 版本和小型 PNG 预览。

逐 trial 大表、NPZ 缓存、完整图集、PNG 副本和重复试跑目录继续作为本地生成物保存，不纳入本次提交。以下目录仅用于溯源或调试，不作为正式阅读入口：

- `low_rank_history_rt_model_20260911_smoke*`；
- `continuous_rank1_holdout_20260911_v2` 至 `v13`、`continuous_rank1_holdout_final3` 和 `final4`；
- `evidence_mechanism_screen_20260911_v3`、`v4`、`final` 和 `final_v2`；
- `choice_history_gain_inhibition_comparison_20260912_v1_uncapped`；
- 各实验目录中的 `discovery_grid/`、逐 trial 文件和重复格式图片。

## 复现入口

从仓库根目录运行。每次必须指定新的输出目录，避免覆盖已保存结果。

```bash
python code/scripts/run_candidate_SD1_persistent_target_recovery.py --output-dir <new-dir>
python code/scripts/run_candidate_SD1_persistence.py --output-dir <same-new-dir>
python code/scripts/report_candidate_SD1.py --output-dir <same-new-dir>

python code/scripts/run_low_rank_history_rt_model.py --output-dir <new-dir>
python code/scripts/run_continuous_rank1_holdout.py --output-dir <new-dir>

python code/scripts/reassess_history_evaluation.py --output-dir <new-dir>
python code/scripts/reassess_human_history_sources.py --output-dir <same-new-dir>
python code/scripts/finalize_history_reassessment.py --output-dir <same-new-dir>

python code/scripts/run_choice_condition_history_comparison.py --output-dir <new-dir>
python code/scripts/run_persistent_choice_trace_comparison.py --output-dir <new-dir>
python code/scripts/run_choice_history_gain_inhibition_comparison.py --output-dir <new-dir>
python code/scripts/run_two_channel_relative_evidence_diagnostic.py --output-dir <new-dir>
python code/scripts/run_dual_state_outcome_history_model.py --output-dir <new-dir>
```

SA1 的完整运行顺序保留在其 `final_report.md` 中。统一绘图入口为 `code/scripts/plot_model_evaluation_standard.py`。

## 当前科学判断

现有结果支持“人类行为存在跨 trial 历史结构”，但不支持把某一个已测试状态直接加入正式 Wong-Wang 模型。下一步应先让父模型在一致和不一致条件下都产生足够、时间结构合理的内部错误，再重新评价慢速易错状态；否则继续增加历史状态只会反复遇到同一个可评价性瓶颈。
