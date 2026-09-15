# 结果目录

这里按研究问题保存结果，而不是按脚本名称或运行日期堆放。第一次查看时按下面顺序阅读。

| 入口 | 内容 | 建议用途 |
|---|---|---|
| [current](current/README.md) | C0v2 固定父模型与七年龄组参照 | 确认当前比较基准 |
| [human](human/README.md) | 人类 RT、错误模式、年龄和历史效应 | 确认模型需要解释的行为 |
| [serial](serial/README.md) | serial dependence 的完整实验线 | 查看近期机制尝试与结论 |
| [model](model/README.md) | R5、证据、注意、RT 和读出诊断 | 追踪其他模型开发 |
| [archive](archive/README.md) | 被替代版本、smoke 和历史材料 | 只用于追溯 |
| [catalog](catalog/README.md) | 完整目录和旧新路径对照 | 查找文件或修复旧引用 |

## 当前科学状态

- C0v2 是后续比较使用的固定父模型，但不是最终完成的人群模型。
- 七年龄组结果是代表性样本上的诊断更新，不能表述为独立留出验证。
- serial dependence 已确认存在于人类行为中，但目前没有一个新增历史机制可以替换 C0v2。
- 未完成决定的 trial 仍按删失处理，不能把截止时间当作实际 RT。

## 新结果如何保存

新实验应进入相应主题目录，并使用以下内部结构：

```text
experiment/
├── README.md
├── config/
├── data/
├── figures/
├── tables/
├── runs/
└── logs/
```

参数搜索和日期版本放在 `runs/`，不要再向 `artifacts/results/` 顶层创建长名称目录。
