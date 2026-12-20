# Model Version Review

这个文档专门用于回顾模型版本。它把历史机制家族和当前 R0-R5 代表性子集消融分开整理，重点回答每个版本的架构、结果、不足和当前判断。

## 总思维框架

| 层级 | 当前结论 | 暴露的问题 | 下一步含义 |
|---|---|---|---|
| 视觉证据 | VGG/layer-to-time 说明 target 与 flanker 信息存在。 | 证据方向和尺度仍需独立验证。 | 不先否定视觉层，但要控制证据输入。 |
| WW 积累/readout | R5 通过 WW/readout 与 t0 改善 RT 拟合。 | RT 右尾、choice/error、CAF/CRF 仍不稳。 | 先做 accumulator/DDM sanity test。 |
| 非决策时间 | t0_mean/t0_sd 是 R5 的关键贡献。 | 可能是描述性补偿。 | 必须拆开 t0 与 accumulator 的贡献。 |
| 机制搜索 | WR2、gate、noise、DMC 都有局部价值。 | 没有稳定统一解释。 | 不再盲目加模块，先定位瓶颈。 |

## 读这份文档的逻辑线

这项工作的目标不是只把反应时拟合得更接近人类，而是解释图像中的目标和干扰信息如何随时间影响选择。一个可信的模型至少要同时解释四件事：选择是否正确、反应时分布的形状、错误通常发生在什么时间，以及年轻组和老年组为什么不同。

项目最初使用 CNN 加 LBA。这个版本能够把图像证据与选择、反应时联系起来，因此保留为基础参照。但它没有直接呈现目标与干扰信息如何在决策过程中竞争，也不容易解释冲突试次中的快速错误。基于这个不足，后续版本把决策部分换成了 Wong-Wang 竞争网络。

引入 Wong-Wang 网络后，每个反应方向都有一条随时间变化的内部状态轨迹。外部视觉证据推动这些状态变化，通道之间同时发生自激励和相互抑制；某条轨迹越过阈值时，模型据此读出决策时间。这一步使“证据如何积累并形成反应”变得可以检查，而不再只是比较最终预测。

随后加入 variational evidence、DMC、layer-to-time、提前读出和噪声等机制，是因为基础 Wong-Wang 模型虽然能生成决策时间，却不能稳定再现人类的错误结构和慢反应尾部。这些修改分别尝试解释证据的不确定性、早期干扰捕获、不同视觉层的时间顺序，以及证据尚未充分分离时的提前反应。它们在局部指标上有帮助，但没有一个机制能够单独解决所有问题。

R0-R5 的消融进一步区分了两类贡献。调整 t0 的均值和变异主要改善反应时的位置和宽度；调整 Wong-Wang 与读出参数主要影响决策过程。R5 把两者结合后得到当前最低的综合误差，因此是现阶段最好的基线。不过，模型正确率仍低于人类、不一致试次错误偏多，反应时右尾也明显不足。这说明 R5 的拟合改善并不等于积累机制已经得到验证。

因此，当前最稳妥的结论是：视觉证据包含有用信息，t0 变异能够改善反应时分布，Wong-Wang 读出也有贡献；但目前还不能确定这些改善是否来自正确的证据积累机制。下一步应先用受控输入检验 Wong-Wang 模块能否稳定产生合理的首次越界时间，再判断是否需要增加新的门控、噪声或读出规则。

## 版本地图

| ID | Model | Family | Verdict |
|---|---|---|---|
| V00 | Original VAM: CNN -> LBA/ELBO | 历史基础模型 | 保留为概念和复现基线。 |
| V01 | Static VGG -> Wong-Wang baseline | WW 决策主干 | 保留为 accumulator/readout baseline。 |
| V02 | Variational evidence -> Wong-Wang | 证据不确定性 | 保留为 evidence uncertainty ablation，不作为单独主解释。 |
| V03 | DMC + variational evidence -> Wong-Wang | 早期干扰捕获 | 保留为机制证据，拒绝作为最终模型。 |
| V04 | Premature readout / time-gap stopping variants | 停止规则 | 保留为诊断，不作为主解释。 |
| V05 | Natural layer-to-time evidence | 当前证据主干 | 保留为当前 evidence backbone，但需要独立验证 evidence 的方向和尺度。 |
| V06 | Readout-choice uncertainty: time + evidence-gap | choice readout uncertainty | 保留为候选机制，需更大样本验证。 |
| V07 | WR2 uncertainty schedule fine search | WR2 权重/时程 | 保留为 stage candidate 和受控对照。 |
| V08 | WR2 + evidence-gap gate (G2) | gate / stopping | 拒绝为主模型，保留为消融和负结果。 |
| V09 | WR2 + gate + execution-time variation | 执行时间/非决策尾部 | 仅作为诊断，不能先于 accumulator sanity test 成为主解释。 |
| V10/R0 | R0 fixed current | 代表性子集消融 | 只保留为 ablation anchor。 |
| V11/R1 | R1 group t0_mean | 代表性子集消融 | 保留为 t0_mean ablation，不单独作为模型。 |
| V12/R2 | R2 group t0_mean + t0_sd | 代表性子集消融 | 保留，是当前 R5 的关键模块。 |
| V13/R3 | R3 group WW/readout | 代表性子集消融 | 保留为可合并模块，不能单独胜出。 |
| V14/R4 | R4 variational evidence noise | 代表性子集消融 | 拒绝为 standalone，保留为消融。 |
| V15/R5 | R5 combined best | 当前保留最佳 | 当前保留最佳诊断模型；下一步先做 accumulator/DDM sanity test。 |

## R0-R5 统一比较

| model_name | score_total | score_rt_quantile | score_caf | score_accuracy | score_mechanism |
| --- | --- | --- | --- | --- | --- |
| R5_combined_best | 0.4036 | 0.0316 | 0.1376 | 0.1342 | 0 |
| R2_group_t0_mean_sd | 0.4334 | 0.0471 | 0.1366 | 0.1342 | 0 |
| R3_group_ww_readout | 0.5716 | 0.0927 | 0.168 | 0.1342 | 0 |
| R4_variational_noise | 0.6616 | 0.1413 | 0.1623 | 0.1355 | 0 |
| R1_group_t0_mean | 0.6637 | 0.1418 | 0.164 | 0.1342 | 0 |
| R0_fixed_current | 1.3697 | 0.4947 | 0.164 | 0.1342 | 0 |

## R5 当前关键指标

| analysis_group | human_accuracy | model_accuracy | human_mean_rt | model_mean_rt | human_incongruent_error_rate | model_incongruent_error_rate | caf_binwise_rmse |
| --- | --- | --- | --- | --- | --- | --- | --- |
| older_80_89 | 0.9756 | 0.83 | 0.9409 | 0.9192 | 0.0389 | 0.3412 | 0.1493 |
| young_20_29 | 0.9494 | 0.8266 | 0.603 | 0.6119 | 0.0833 | 0.3471 | 0.1258 |

## R5 结果图与主要问题

R5 是当前最好版本，但它暴露的问题也最值得看清楚：它改善了 RT 位置和分位数，却还没有稳定解决 RT 右尾、错误结构和年龄机制解释。

| 问题 | 说明 |
| --- | --- |
| RT 形状 | R5 的平均 RT 和部分分位数比较接近人类，但 RT 右尾仍偏弱；这说明它还没有充分证明 accumulator/readout 能自然生成 DDM-like 慢反应尾部。 |
| choice/error | 当前 R5 的模型 accuracy 低于人类，incongruent error rate 明显高于人类；问题不是简单“模型太准”，而是错误生成结构不对。 |
| CAF/CRF | 校正后的 CAF 应读作各 RT 分箱上的正确率，CRF 应读作各 RT 分箱上的反应键比例。R5 在这些曲线上仍没有完全贴合人类，说明错误不是只发生在平均水平。 |
| correct/error RT | 正确和错误反应的快慢关系仍不稳定，fast-error 机制没有被稳定解释。 |
| 年龄差异 | older 的 t0_mean、t0_sd、threshold、margin 更高，但这更像拟合出来的描述性差异，还不能证明老年组的真实机制就是边界更保守或执行时间更分散。 |
| 机制定位 | R5 是当前最好诊断版本，但它把 t0 variability 和 WW/readout 合在一起；下一步必须拆开验证，否则不知道改善来自真正积累机制，还是来自非决策时间补偿。 |

### R5 CAF + CRF 校正版

![R5 CAF + CRF 校正版](overview/figures/r5_embedded/r5_caf_crf_corrected.svg)

CAF 的纵轴是各 RT 分箱里的正确率；CRF 的纵轴是 incongruent trials 中各反应键类型的比例。Human 使用实线和空心圆，Model 使用虚线和实心方块。

### R5 四图总览

![R5 四图总览](overview/figures/r5_embedded/r5_results_contact_sheet.png)

| 图 | 这张图说明什么 |
| --- | --- |
| R5 CAF + CRF 校正版 | CAF 现在画的是各 RT 分箱上的正确率；CRF 画的是 incongruent trials 中 target、flanker、other 反应键比例随 RT 分箱的变化。 |
| R5 RT 分布：人类 vs 模型 | 关键问题是 RT 形状：模型有右偏，但慢反应尾部仍不像人类那样强。 |
| R5 RT 分位数对比 | 分位数显示 R5 比早期版本更接近人类，但这主要说明描述性拟合变好，不等于生成机制已经成立。 |
| R5 正确/错误 RT 与年龄组对比 | 这张图暴露 choice/error 关系仍不稳：正确和错误反应的快慢关系、年龄组差异还不是一个清楚的机制解释。 |

## RT 偏度诊断

| analysis_group | source | n_trials | mean_rt | median_rt | sd_rt | q10 | q25 | q50 | q75 | q90 | q95 | q90_minus_q10 | q95_minus_median | pearson_skewness | fisher_pearson_skewness | trimmed_pearson_skewness_1pct | trimmed_pearson_skewness_5pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| young | human | 5000 | 0.603 | 0.58 | 0.1402 | 0.472 | 0.518 | 0.58 | 0.656 | 0.747 | 0.826 | 0.275 | 0.246 | 4.1598 | 4.1623 | 1.0604 | 0.5265 |
| young | model | 5000 | 0.6119 | 0.605 | 0.136 | 0.4512 | 0.5244 | 0.605 | 0.692 | 0.7721 | 0.8285 | 0.3209 | 0.2235 | 0.8454 | 0.8459 | 0.1435 | 0.0809 |
| older | human | 5000 | 0.9409 | 0.879 | 0.333 | 0.6819 | 0.756 | 0.879 | 1.051 | 1.232 | 1.3791 | 0.5501 | 0.5001 | 6.8513 | 6.8554 | 1.0572 | 0.5931 |
| older | model | 5000 | 0.9192 | 0.8861 | 0.2746 | 0.6033 | 0.7334 | 0.8861 | 1.0568 | 1.2966 | 1.4631 | 0.6933 | 0.5771 | 0.7859 | 0.7864 | 0.6768 | 0.4806 |

## DiffDecisionMultiClass 运作机制

这一节补充当前 WW 模型里最容易被忽略的一层：它不是新的视觉模型，也不是完整 DDM，而是把 WW 的多类别轨迹读成 decision time 的可微读出器。

| 问题 | 说明 |
| --- | --- |
| 放在哪里 | 当前代码里有 DiffDecisionMultiClass，位于 code/scripts/vgg_wongwang_lim.py。它嵌在 WongWangMultiClassDecision 的 forward 和 inference 中。 |
| 输入是什么 | 每个时间点先有外部证据 I(t)，这个证据来自 VGG/layer-to-time。WW 再把 I(t)、上一时刻状态 S(t-1)、自激励、互抑制和噪声合在一起，递推出当前状态 S(t)。 |
| S(t) 是什么 | 单个 S(t) 是证据积累过程在时刻 t 的内部状态。它由上一时刻的 S(t-1) 递推得到，因此既反映当前输入，也保留此前证据的影响。完整的 S(t) 轨迹才是证据随时间积累和竞争的过程。这里不是把证据简单相加，而是同时包含状态衰减、自激励、通道间抑制和噪声。 |
| DiffDecision 看到什么 | DiffDecisionMultiClass 看到的是 WW 已经生成好的 S(t) 轨迹。代码把 S(t) 减去 threshold，得到“离边界还差多少/是否过界”的轨迹。 |
| 它怎么读时间 | 对每个方向分别找第一次超过 0 的时间点。换句话说，它问的是：左、右、上、下四个通道各自在什么时候第一次越过决策边界。 |
| 最终 RT 怎么来 | 每个方向都有一个 crossing time；最早过阈值的方向给出初始 decision time。当前 R5 流程还会在后面叠加 readout 规则和 t0，因此最终 RT 不是只由这个类单独决定。 |
| 为什么叫 Diff | 普通“第一次过阈值”是硬选择，本身不适合梯度训练。DiffDecisionMultiClass 在反向传播时用过阈值瞬间的斜率近似梯度，让 decision time 可以参与训练。 |
| 它解决什么 | 让 WW 不只是一个事后模拟器，而能把“轨迹何时过界”这个反应时信号接入训练目标或参数优化。 |
| 它没解决什么 | 它只负责把轨迹读成 crossing time；它不会自动保证 RT 分布足够右偏，也不会自动产生人类式错误率。这些仍取决于证据输入、WW 参数、噪声、readout 和 t0。 |

### 如果没有 DiffDecisionMultiClass，原本 WW 会怎样

| 情况 | 含义 |
| --- | --- |
| 有 DiffDecisionMultiClass 的 WW | WW 轨迹 -> 每个类别首次过阈值时间 -> 可微 decision time -> 可用于梯度训练和后续 readout。 |
| 没有它的 WW | WW 仍然可以模拟竞争积累轨迹，但过阈值时间通常只能作为硬规则/后处理读出，梯度很难从 RT 回传到 WW 参数。 |
| 没有它时的常见读法 | 可以取最终时刻最大激活作为 choice，或用不可微的 first crossing 作为分析指标；这更像“跑完再看结果”。 |
| 科学含义差别 | 有它时，模型更接近“以首次过界生成 RT”的机制模型；没有它时，WW 主要是动态状态生成器，RT 读出更依赖外部规则。 |
| 当前模型判断 | 当前模型有这个可微首次过阈值模块，但 R5 的最终表现说明：仅有这个模块还不够，后续仍需要检查 accumulator/readout 是否能生成 DDM-like 右偏 RT。 |

## 版本卡片

### V00 Original VAM: CNN -> LBA/ELBO

- 类别：历史基础模型
- 架构概括：图像进入 CNN，CNN 输出每个反应方向的 drift rate；LBA 用边界、起点范围、t0 和漂移噪声生成 choice 与 RT；训练目标是 ELBO。
- 试图解决的问题：需要一个能同时解释选择和反应时的原始认知模型，而不是只做图像分类。
- 实际结果：提供了项目最早的概率建模框架和 LBA 参考实现。
- 主要不足：后续 Flanker fast-error 和时间化冲突机制不容易直接从这个路径展开。
- 当前判断：保留为概念和复现基线。
- 主要证据：code/vam/vam/models.py; code/vam/vam/lba.py; docs/project/REPRODUCE_VAM.md

### V01 Static VGG -> Wong-Wang baseline

- 类别：WW 决策主干
- 架构概括：VGG 输出四方向证据；证据经 softplus/relu 变换后进入四群体 Wong-Wang 竞争网络；通过 threshold crossing 与 soft-index readout 读出 RT 和 choice。
- 试图解决的问题：原始 CNN/LBA 不够突出神经竞争动力学，需要一个可解释的 recurrent decision layer。
- 实际结果：早期 B3 配置能接近人类 RT 均值和若干分位数。
- 主要不足：模型几乎不自然犯错；error RT 方向错误，fast-error 机制不足。
- 当前判断：保留为 accumulator/readout baseline。
- 主要证据：code/scripts/vgg_wongwang_lim.py; docs/architecture/best_model_architecture_and_results.md

### V02 Variational evidence -> Wong-Wang

- 类别：证据不确定性
- 架构概括：Stage-1 输出随时间采样的 variational evidence；证据序列重采样到 WW 时间网格；WW noise 和 threshold 共同影响 crossing。
- 试图解决的问题：静态证据缺少 trial-to-trial variability，GRU 类 accumulator 又容易丢失证据信息。
- 实际结果：提高了证据保留能力，并能产生一定右偏 RT。
- 主要不足：系统扫参显示 symmetric noise 的 error-correct ΔRT 很难稳定变成负值。
- 当前判断：保留为 evidence uncertainty ablation，不作为单独主解释。
- 主要证据：artifacts/results/rt_model_variational_ww_synthesis/var_ww_mechanism_memo.md

### V03 DMC + variational evidence -> Wong-Wang

- 类别：早期干扰捕获
- 架构概括：在 variational evidence 基础上加入 DMC-like early flanker capture，让早期证据偏向 flanker，后期逐步转向 target recovery。
- 试图解决的问题：纯噪声不能解释 fast errors，需要方向性的早期错误证据。
- 实际结果：smoke run 中出现右偏和负的 error-correct RT，说明方向性冲突机制有价值。
- 主要不足：RT scale hard gates 未通过，不能直接扩展为主模型。
- 当前判断：保留为机制证据，拒绝作为最终模型。
- 主要证据：artifacts/results/rt_model_dmc_var_ww/summary_smoke.md

### V04 Premature readout / time-gap stopping variants

- 类别：停止规则
- 架构概括：测试 time-only、gap-only、time+gap、urgency、stochastic readout 等规则，让模型在证据尚未充分分离时提前承诺。
- 试图解决的问题：WW attractor 太稳定，晚期状态过度确定，难以产生早期错误。
- 实际结果：部分候选改善 fast-error 或局部 RT 指标。
- 主要不足：最佳 readout 候选仍出现 CAF failed 或 excessive conflict errors。
- 当前判断：保留为诊断，不作为主解释。
- 主要证据：artifacts/results/premature_readout_evidence_schedule_optimization/summaries/00_overall_summary.md

### V05 Natural layer-to-time evidence

- 类别：当前证据主干
- 架构概括：把 VGG conv3、conv4、conv5、pooled、final evidence 映射到不同时间段，形成自然的 layer-to-time evidence sequence。
- 试图解决的问题：单一 final logits 无法自然表达早期 flanker 与后期 target 的时间差。
- 实际结果：支撑了代表性极端年龄组分析、target recovery、WW trajectory 等机制诊断。
- 主要不足：证据时间化本身没有解决 choice/error 与 RT right-tail 问题。
- 当前判断：保留为当前 evidence backbone，但需要独立验证 evidence 的方向和尺度。
- 主要证据：best_model_R5_combined_best/summaries/current_model_training_architecture_testing_summary.md

### V06 Readout-choice uncertainty: time + evidence-gap

- 类别：choice readout uncertainty
- 架构概括：在内部证据状态到最终反应的映射中加入不确定性；不确定性由 readout 时间和 winner-runner-up gap 共同决定。
- 试图解决的问题：deterministic readout 一旦某方向领先，就几乎不会产生自然 congruent errors。
- 实际结果：M3 time+gap 优于 time-only 和 gap-only；年轻组 congruent error 更接近人类。
- 主要不足：老年组 congruent error 仍不稳定，age-specific 解释不能过度外推。
- 当前判断：保留为候选机制，需更大样本验证。
- 主要证据：readout_choice_uncertainty_mechanism_comparison_summary.md

### V07 WR2 uncertainty schedule fine search

- 类别：WR2 权重/时程
- 架构概括：在 Word-compatible WR2 backbone 上搜索 uncertainty schedule，调整证据权重随时间和冲突状态的变化。
- 试图解决的问题：当前 seed 未达到 strict matching，需要更好的 uncertainty schedule。
- 实际结果：找到 main survivor，并降低 young incongruent error。
- 主要不足：没有 strict survivor，不能称为最终稳定模型。
- 当前判断：保留为 stage candidate 和受控对照。
- 主要证据：wr2_uncertainty_schedule_fine_search/summaries/wr2_fine_search_summary.md

### V08 WR2 + evidence-gap gate (G2)

- 类别：gate / stopping
- 架构概括：使用早期冲突和当前领先证据差距决定是否 gate readout；正式门控不使用真实 target 身份。
- 试图解决的问题：需要一个不作弊的 gate 来延迟低可靠性决策。
- 实际结果：最佳 G2 候选 CAF 方向匹配率为 0.78。
- 主要不足：重复通过率 0.00，未达到主模型升级标准。
- 当前判断：拒绝为主模型，保留为消融和负结果。
- 主要证据：wr2_evidence_gate_and_execution_validation/summaries/wr2_evidence_gate_and_execution_summary.md

### V09 WR2 + gate + execution-time variation

- 类别：执行时间/非决策尾部
- 架构概括：在决策后加入 lognormal execution-time variation 或 tail component，用于解释观察到的 RT 长尾。
- 试图解决的问题：当前 accumulator/gate 不足以产生人类右尾。
- 实际结果：某些候选改善 older tail。
- 主要不足：简单 RT variability grid 未明确超过原 WR2；可能掩盖 accumulator 问题。
- 当前判断：仅作为诊断，不能先于 accumulator sanity test 成为主解释。
- 主要证据：wr2_rt_variability_extension_summary.md; wr2_evidence_gate_and_execution_summary.md

### V10/R0 R0 fixed current

- 类别：代表性子集消融
- 架构概括：固定 evidence_gain、threshold、sustained crossing、margin 和全局 t0=0.25。
- 试图解决的问题：作为代表性子集上的可比基线。
- 实际结果：总分 1.3697，RT 位置严重偏早。
- 主要不足：不能解释 RT center 或 spread。
- 当前判断：只保留为 ablation anchor。
- 主要证据：fitting/representative_model_comparison.csv

### V11/R1 R1 group t0_mean

- 类别：代表性子集消融
- 架构概括：允许 young 和 older 有不同 t0_mean。
- 试图解决的问题：修正 R0 的 RT 位置错误。
- 实际结果：总分从 1.3697 降至 0.6637，主要改善均值/中位数位置。
- 主要不足：RT spread 和 CAF 没有根本改善；choice/error 不变。
- 当前判断：保留为 t0_mean ablation，不单独作为模型。
- 主要证据：fitting/representative_parameter_estimates.csv

### V12/R2 R2 group t0_mean + t0_sd

- 类别：代表性子集消融
- 架构概括：在 group t0_mean 基础上加入 group-specific t0_sd；young=0.12，older=0.20。
- 试图解决的问题：R1 修正位置但不能修正分布宽度。
- 实际结果：总分 0.4334，RT quantile score 0.0471，是 R5 之前最强贡献。
- 主要不足：错误率和 choice pattern 没有随之改善；机制可能偏执行/描述性。
- 当前判断：保留，是当前 R5 的关键模块。
- 主要证据：fitting/representative_model_comparison.csv

### V13/R3 R3 group WW/readout

- 类别：代表性子集消融
- 架构概括：允许每个年龄组使用不同 WW/readout 参数，包括 threshold、sustained_k、margin、min_decision_time。
- 试图解决的问题：测试年龄差异是否位于 decision/readout 层。
- 实际结果：总分 0.5716，优于 R1，但不如 R2。
- 主要不足：CAF 分数不如 R2，accuracy score 基本不变。
- 当前判断：保留为可合并模块，不能单独胜出。
- 主要证据：fitting/representative_parameter_estimates.csv

### V14/R4 R4 variational evidence noise

- 类别：代表性子集消融
- 架构概括：在代表性子集上加入 variational evidence noise；最佳为 conflict-dependent sigma。
- 试图解决的问题：测试 evidence noise alone 是否能带来 human-like variability。
- 实际结果：总分 0.6616，没有超过 R2/R3。
- 主要不足：noise alone 没有解决主要拟合问题，accuracy score 还略差。
- 当前判断：拒绝为 standalone，保留为消融。
- 主要证据：fitting/representative_model_comparison.csv

### V15/R5 R5 combined best

- 类别：当前保留最佳
- 架构概括：组合 R2 的 group-specific t0_mean+t0_sd 与 R3 的 group-specific WW/readout；最终未采用 R4 noise。
- 试图解决的问题：单独 t0 variability 和单独 WW/readout 都不够，需要合并真正有贡献的模块。
- 实际结果：总分 0.4036，RT quantile score 0.0316；young mean RT 0.603/0.612，older mean RT 0.941/0.919。
- 主要不足：模型右偏仍远弱于人类；当前 CSV 显示模型 accuracy 低于人类，incongruent error 偏高。
- 当前判断：当前保留最佳诊断模型；下一步先做 accumulator/DDM sanity test。
- 主要证据：best_model_R5_combined_best/README_best_model_R5_combined_best.md; rt_skewness_by_group.csv
