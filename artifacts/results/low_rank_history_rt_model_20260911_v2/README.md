# 受约束低秩历史状态 + 右偏 RT：首轮连续试次诊断

这是基于冻结 C0v2 的探索性重放，不是正式升级模型。使用 12 名参与者、3,072 个真实连续试次，按参与者、session 和非连续 trial 重置历史状态。历史状态只读取模型自己的上一试次结果；没有读取人的上一试次反应或 RT。

- `rank1_history`：全局冲突/恢复状态，作用于目标—干扰证据差。
- `rank2_history`：rank-1 加上上一模型选择的零和方向偏置。
- `M3+HLA1`：仅作为 RT 形状和个体速度的对照，不改变 Wong–Wang 轨迹。

零幅度 identity audit 逐年龄组复现 C0v2 的 choice、commitment 和 crossing。原始输入文件哈希保持不变，Wong–Wang 和 canonical readout 文件未修改。

本轮结果是机制筛选：rank-1/rank-2 只产生很小的选择变化，lag 1–5 的错误风险曲线没有稳定复现人类的单调衰减，因此不能称为成功的 serial-dependence 模型。`fig_lag_decay.png` 将真实顺序与段内打乱对照并列；`participant_metrics.csv` 是参与者级 RT/CAF 摘要。
