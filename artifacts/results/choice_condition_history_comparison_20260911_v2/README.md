# 选择历史与条件历史路线比较

本轮固定 C0v2、VGG 输入、Wong–Wang 和因果读出，在 75 人、33,307 条冻结清洗匹配记录上比较两条路线：A 只调非决策时间；B 在 WW 前做零和证据调节。参数只用发现部分锁定，再评估验证部分。

## 结果

- `A_choice`：验证通过。选择历史的正确 RT 对比误差降低约 20.6%，超过半数参与者改善；选择、commitment、WW 决定时间完全不变。它支持一个“选择历史主要影响时间分配”的候选解释。
- `B_choice`：验证通过，但最优配置为证据方向调节 `a_C=0.10`，位于预设边界。它也通过保护条件，不过对选择的影响应谨慎解释；不能据此证明选择历史必须进入 WW。
- `A_condition`、`B_condition`：未通过。条件历史的 RT 目标虽有小幅改善，但未达到预设的 5% 配对改善和方向/保护联合标准。
- `A_joint`、`B_joint`：未通过。联合模型不能让两个目标同时满足验收，条件历史是主要限制。

因此，当前最稳妥的保留结果是 `A_choice` 作为 RT 历史模块候选；不把条件历史加入正式模型，也不把 `B_choice` 解释为已确认的生物竞争机制。所有结果仍是已探索参与者上的机制诊断，不是独立人群验证。

图形和数值表在各候选的 `figures/` 与 `primary_contrasts.csv`、`participant_metrics.csv` 中；完整参数锁定、网格和保护检查见 `locked_parameters.json`、`discovery_grid_selection.csv`、`primary_gates.csv`、`protection_gates.csv`。复现实验：

```bash
python code/scripts/run_choice_condition_history_comparison.py --output-dir artifacts/results/choice_condition_history_comparison_20260911_v2
```

该目录已生成，重复运行会因保护性检查而停止，避免覆盖。
