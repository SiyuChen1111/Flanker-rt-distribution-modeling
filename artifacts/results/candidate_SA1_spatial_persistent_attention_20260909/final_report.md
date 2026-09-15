# SA1：持续空间注意架构的实现与检验

## 结论

架构已实现：完整图片进入冻结 VGG，在仍保留空间位置的层上施加逐渐收拢的注意权重，再经过剩余冻结视觉层、原 Wong–Wang 和正式因果决定规则。内部状态可连续多个试验保持收拢较快或较慢。

本次固定方案的机制联合检验：**未通过**。没有证明它比 C0v2 更好，没有替换原模型。按事先规定停止正式持续性和独立验证阶段；没有事后扩展参数范围或将两个状态倒置以追求通过。

## 实际实现

![空间注意架构示意](/Users/siyu/Documents/GitHub/VAM-studying/artifacts/results/candidate_SA1_spatial_persistent_attention_20260909/fig_spatial_attention_architecture.png)

- 图片空间权重插在 conv3_3 激活之后；中心使用任务记录中的目标位置，注意控制器不读取方向答案。
- 初始范围 160 像素，最小范围 32 像素；两种收拢速度固定为 16/秒和 4/秒；空间强度固定为 0.05。
- 二状态过程只使用自身上一状态和独立随机来源。在参与者、场次或连续试验中断处重置。
- VGG、原方向读出、标准化、层到时间安排、Wong–Wang 方程、门槛和决定规则均保持原样。
- 每 10 毫秒精确重算非线性视觉证据。只跳过决定完成后的计算；没有插值、时间降采样或替代累积器。
- 仍假设目标位置可作为任务信息获得；尚未实现从未知图片自主定位目标，不能声称已解决这一问题。

## 检查完成情况

- 3,072 张真实刺激的无注意分支，所有视觉特征与原视觉运算逐项一致。与历史证据缓存的归一化最大数值差为 4.51e-05。
- 原始缓存路径的 10,000 次 C0v2 选择、决定时刻、是否决定及 RT 全部复现。
- 从原图片重新计算的无注意分支，10,000 次选择、决定时刻、是否决定及 RT 也全部一致。
- 六种条件共 60,000 次核心模拟；所有决定均通过决定前缀及决定后轨迹篡改检查。
- 64 张刺激、六种条件的完整 80 步计算，与决定后停止计算的选择和时刻全部一致；最大决定前状态误差见 `full_vs_stopped_audit.csv`。
- 64 次真实连续记录完成完整图片到持续状态到选择/RT 的整合检查；删除未来记录或修改人的正误、反应、RT、答案标签，都不改变当前预测。这是程序验证，不是序列效应的效果证据。
- 1120 个 CAF 单元逐一与原始试验核对；图的横轴使用真实 RT。delta 先在每名参与者的正确试验中计算，再聚合。80–89 岁只有 4 人。
- 原始输入文件哈希全部保持不变。所有新文件保存在本目录，原结果未被覆盖。

## 空间机制发生了什么

在 1,008 张受控完整图片中，分别改变目标和干扰方向，覆盖全部 16 个方向组合、7 种布局、3 个位置和3种间距。没有将单独目标与单独干扰的证据相加。

收窄注意后，conv3 的目标/干扰敏感性比由 0.284 增至 0.596；conv4 也增强了目标的相对区分。这说明空间权重确实改变了中间视觉表示。

但是最终输出的同一比例由 2.117 变为 1.804，对干扰方向的绝对敏感性同时增加。最终目标减干扰分数虽改善，却没有通过更保守的“相对来源敏感性与方向优势同时改善”检查。保留这一失败，不将其改写为空间注意已成功抑制干扰。

中心移位和实际特征激活总量匹配两个对照均已运行。后者的实际总量误差已核对，见 `source_spatial_audit/activation_mass_match_audit.csv`。这些结果不能支持将整个效应简单解释为整体增益，但也不能证明末端来源选择已经正确。

## 同一刺激：慢收拢相对快收拢

| 指标 | 慢减快 |
|---|---:|
| 冲突错误概率 | -4.670 个百分点 |
| 快速冲突错误概率（固定无注意快速界限） | -3.087 个百分点 |
| 两种状态均答对的 RT | +42.15 ms |
| 两种状态均在决定前恢复的恢复时间 | +19.25 ms |
| 早期受干扰后成功纠正的概率 | +5.094 个百分点 |
| 慢状态新产生的冲突错误 | 20 次、8 名参与者 |

这五项必须联合出现预期方向，不能只根据反应速度、总正确率或少量新错误宣称成功。未通过的检查：I_error_probability_change, fast_I_error_probability_change, less_successful_correction, spatial_specificity。

作为看到结果后的解释性检查，快收拢相对无注意基线新增 426 次冲突错误，其中 100.0% 选择干扰方向；同一图片的决定平均提前 172.0 ms。在新错误发生时，干扰通道输入相对基线同一时刻平均变化 +0.250，目标通道变化 +0.212。这一轨迹检查用于解释失败，未用于改参数或替换事先的判断标准。原始逐试验对照见 `posthoc_error_trace/paired_trial_trace.csv.gz`。

## 与同批人类记录的描述性比较

以下仅为原代表性子样本的诊断，未重新拟合，也不是独立测试。错误率、RT 代价、错误减正确 RT 和偏度按试验汇总；最快组正确率先在参与者内分组，再平均。因此部分数值与旧报告中按参与者等权平均的口径不同，不代表基线发生变化。

| 条件 | 冲突错误率 | 冲突 RT 代价（ms） | 最快冲突组正确率 | 冲突错误减正确 RT（ms） | 总 RT 偏度 |
|---|---:|---:|---:|---:|---:|
| human | 6.11% | 64.7 | 84.28% | -180.8 | 5.41 |
| neutral | 5.99% | 264.6 | 83.24% | -238.3 | 0.47 |
| fast | 14.41% | 192.6 | 71.47% | -152.2 | 0.55 |
| slow | 9.71% | 234.5 | 77.59% | -202.6 | 0.48 |
| fixed | 11.82% | 215.3 | 75.11% | -169.6 | 0.50 |
| shifted_fast | 4.23% | 270.4 | 87.45% | -261.2 | 0.45 |
| global_matched_fast | 10.43% | 237.6 | 75.72% | -211.1 | 0.49 |

不能因某一项更接近人类，就忽略其他指标退步。完整年龄分组数据见 `core_assessment/H2_H6_guardrails.csv`。

![原始记录核对后的 CAF 与 delta 曲线](/Users/siyu/Documents/GitHub/VAM-studying/artifacts/results/candidate_SA1_spatial_persistent_attention_20260909/fig_SA1_CAF_delta.png)

另提供按参与者分别计算的指标和成对重抽样区间：`core_assessment/H2_H6_by_participant.csv`、`core_assessment/H2_H6_paired_participant_uncertainty.csv`。只有 4 名年长参与者，其区间和总体代表性均有限；这些区间不是独立验证。

## 为什么尚不能叫“更优模型”

“加入状态”“状态能够持续”“注意图看起来集中”都不是行为解释成功的充分证据。必须先证明该状态以预期方式改变当前的错误和纠正，再证明这种变化在连续记录里形成超过独立状态、同值打乱的序列结构，最后在未用于选机制或参数的数据上改善人类行为预测。本次还未满足这条证据链。

以前 SD1 在 3,072 次真实顺序记录中没有改变任何选择，因此它当时不足以解释错误的相邻聚集。这限制了那一具体机制，不否定序列依赖本身。SA1 改变了真正的空间表示，科学上属于不同假设，但仍必须接受上述失败检验。

## 使用与复现

可复用模型入口：`code/scripts/spatial_attention_ww.py`、`code/scripts/run_spatial_attention_causal.py`、`code/scripts/spatial_attention_sequence.py`。`infer_attention_sequence` 接受完整图片、任务位置、真实边界和冻结参数，直接输出选择、RT 与注意状态。

实验命令（仓库根目录，已完成的结果不要覆盖；中断的核心模拟可用原命令继续）：

```bash
/opt/anaconda3/bin/python code/scripts/prepare_spatial_attention_experiment.py
/opt/anaconda3/bin/python code/scripts/audit_spatial_attention_sources.py
/opt/anaconda3/bin/python code/scripts/run_spatial_attention_causal.py --scope core
/opt/anaconda3/bin/python code/scripts/verify_spatial_attention_causality.py
/opt/anaconda3/bin/python code/scripts/verify_spatial_attention_sequence.py
/opt/anaconda3/bin/python code/scripts/assess_spatial_attention_model.py
/opt/anaconda3/bin/python code/scripts/trace_spatial_attention_errors.py
/opt/anaconda3/bin/python code/scripts/report_spatial_attention_model.py
/opt/anaconda3/bin/python -m pytest -q tests/test_spatial_attention_ww.py tests/test_spatial_attention_analysis.py
```

没有重训 VGG，没有替换 Wong–Wang，没有用人的上次错误驱动状态，没有增加额外输出错误分支，也没有改变原模型基线。
