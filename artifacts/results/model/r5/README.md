# R5 模型开发线

- `pipeline/`：冻结 VGG、层到时间证据和原始 R5 包；
- `schedule/`：选择耦合时间安排；
- `evidence/`：真实目标与 flanker 证据动态；
- `readout/`：选择规则检查与重拟合；
- `evaluation/`：RT 分布、CAF 和 delta 曲线；
- `audits/`：导师问题、Wong-Wang 核心和第二轮检查。

R5 是模型开发与机制诊断主线，不应与 [C0v2 固定父模型](../../current/c0v2/README.md) 混称为最终模型。
