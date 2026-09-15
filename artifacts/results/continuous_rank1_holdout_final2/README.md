# 连续 rank-1 留出检查

本目录记录 rank-1 恢复状态在 75 名参与者、33,661 条真实顺序 trial 上的留出检查。发现部分 16,780 条，验证部分 16,881 条；同一参与者的发现和验证 session 不重叠。

验证结果没有支持模型升级。真实顺序和段内打乱顺序的总体错误率、正确 RT 及 lag 1-5 错误历史差异非常接近；`promotion` 为 `false`。这说明该版连续 rank-1 可以稳定运行并保持原有行为结构，但没有产生人类所需的序列效应。

正式结果读取顺序：

1. `model_run/status.json`：样本、总体指标和最终状态；
2. `model_run/holdout_lag_metrics.csv`：验证部分的 lag 1-5；
3. `model_run/holdout_bootstrap_summary.csv`：参与者重采样结果；
4. `model_run/session_split_audit.csv`：发现与验证 session 核对；
5. `evidence_cache/full_age_group_evidence_audit_summary.md`：连续视觉证据覆盖检查。

`continuous_rank1_holdout_20260911_v2` 至 `v13`、`continuous_rank1_holdout_final3` 和 `final4` 是实现与调试过程，不应替代本目录作为结论入口。逐 trial 压缩表和完整证据缓存属于可再生成的大文件，本次 Git 提交只保留本说明与关键小型汇总。
