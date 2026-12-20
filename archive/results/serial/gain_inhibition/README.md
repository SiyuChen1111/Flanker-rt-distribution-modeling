# 方向增益与早期干扰抑制比较

本轮固定 C0v2、VGG、Wong–Wang 和因果读出，使用 33,307 条真实顺序试次（发现 16,586，验证 16,721，75 名参与者）。历史只来自模型上一试次成功 commitment；没有可靠 ITI，因此衰减只按 trial lag 解释。

本轮先用全年龄共享参数做机制筛选，`age_group_parameters.csv` 明确记录了每个年龄组继承的锁定值；这不是参与者级或年龄组独立拟合。只有机制通过后才应继续做年龄组独立细化。

验证部分通过 0/6 个历史候选记录。`C0v2_zero_history` 和 `C0v2_readout_consistent` 是零历史／读出对照，不计入候选通过数。具体结果：
- gain_inhibition_rho000：历史 RT 误差 0.0395 → 0.0375 秒，参与者改善 76.0%，状态为 failed。
- gain_inhibition_rho060：历史 RT 误差 0.0395 → 0.0386 秒，参与者改善 74.7%，状态为 failed。
- gain_inhibition_rho075：历史 RT 误差 0.0395 → 0.0389 秒，参与者改善 74.7%，状态为 failed。
- gain_inhibition_rho090：历史 RT 误差 0.0395 → 0.0396 秒，参与者改善 50.7%，状态为 failed。
- direction_gain_only_rho000：历史 RT 误差 0.0395 → 0.0375 秒，参与者改善 76.0%，状态为 failed。
- early_flanker_inhibition_only_rho000_lam008：历史 RT 误差 0.0395 → 0.0396 秒，参与者改善 44.0%，状态为 failed。

`candidate_summary.csv`、`protection_gates.csv`、`route_comparison.csv` 和 `history_lag_summary.csv` 保存逐项结果；每个模型的 `figures/` 保存统一图集，`history_state_input_changes.*` 保存内部历史状态和输入改变量。`C0v2_zero_history` 固定为零历史父模型，`C0v2_readout_consistent` 用于检查同一因果读出窗口，A_choice 未作为本轮认知机制。

验证结果的核心含义是：方向增益改善了 RT 数值误差，却没有把模型的选择历史效应翻到人类方向，因此不能称为已支持的认知机制；早期 flanker 抑制没有带来稳定的额外改善。所有联合模型也没有通过全部保护和历史条件。

各候选的最大单步输入改变量记录为：C0v2_readout_consistent: 0.0000 (identity control)；C0v2_zero_history: 0.0000 (identity control)；direction_gain_only_rho000: 0.0600；early_flanker_inhibition_only_rho000_lam008: 0.0600；gain_inhibition_rho000: 0.0600；gain_inhibition_rho060: 0.0582；gain_inhibition_rho075: 0.0536；gain_inhibition_rho090: 0.0647。

当前最佳发现参数若触及网格边界，只能说明给定范围内仍需要较强调节，不能解释为生物强度已被识别。若验证没有同时满足历史改善、快速错误、CAF、RT 分位数、捕获—恢复和 crossing 保护条件，则保留为候选诊断，不升级为最终模型。
