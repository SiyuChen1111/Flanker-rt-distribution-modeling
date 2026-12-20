# RTANN Result Audit

审计日期：2026-10-14。本文档只整理仓库中已经生成并通过现有检查的结果。没有把旧 R5、当前 C0v2、七年龄组扩展和 M1-C 当作同一个模型。

所有数字都附有来源文件。时间单位统一使用秒；毫秒会明确写成 ms。`Not available in current implementation.` 表示当前仓库没有可核对的数值或公平比较。

## 1. 总体结论

**研究问题。** 视觉刺激中的目标方向和干扰方向，如何经过视觉表征、时间变化的证据输入和竞争性累积，形成选择与反应时间？

**计算解决方案。** 当前正式基线 C0v2 将图像送入固定 VGG16，在 `conv3`、`conv4`、`conv5`、`pooled` 和 `final` 提取四方向证据；每层证据先做 `per_layer_gap_scale`，再由五阶段平滑时间权重生成 80 个、每步 10 ms 的四方向输入；四个 Wong–Wang 通道循环竞争；最早满足持续窗口的通道在窗口完成时锁定选择和决定时间。实现链见 `configs/canonical_baseline_manifest.json`、`code/scripts/analyze_layerwise_feature_probe.py`、`code/scripts/run_natural_layer_to_time_var_ww_diagnostic.py`、`code/scripts/vgg_wongwang_lim.py` 和 `code/scripts/canonical_choice_rt.py`。

**已经支持的行为现象。** 人类数据确认了六个目标：一致条件仍有少量错误，冲突试次更慢且更不准确，不一致 CAF 随 RT 回升，delta 曲线随 RT 上升，正确 RT 分布右偏并有长尾，错误反应通常比正确反应快且不一致条件更明显。人类目标来自 75 名参与者、3,208,423 条清洗后试次，见 `artifacts/results/human/signatures/human_signature_summary.csv` 和 `artifacts/results/human/signatures/human_signature_audit.md`。

C0v2 在核心 10,000 条代表性试次上通过了选择—时间的因果一致性审计，并复现了不一致 CAF 的上升方向；七年龄组扩展把条件平均 RT 误差降到约 0.0032 s 的平均绝对误差，但这些时标参数是在同一批代表性试次上选择的。C0v2 仍然没有产生一致错误，正确 RT 的强右偏和长尾没有被复现，delta 幅度和各年龄组 CAF 幅度也不完全吻合。C0v2 的这些数值来自 `artifacts/results/current/c0v2/audits/h1_h6/`、`artifacts/results/current/all_age/model/data/` 和本审计的只读复核表。

M1-C 是单独的观察输出层诊断：在一致条件以 λ=0.019 加入 IID 输出失误，用固定非均匀混淆矩阵选择错误方向。它把一致错误率从 0.0000 提高到 0.01857，并保持所有不一致内部选择、决定时间和 RT 不变；它不解释内部错误机制，也没有独立验证。来源：`artifacts/results/congruent_only_lapse/02_comparison/model_comparison.csv`、`artifacts/results/congruent_only_lapse/00_integrity/integrity_manifest.json`。

**当前限制。** 没有完整的独立被试或刺激留出验证；七年龄组是代表性样本内诊断；40–49 和 80–89 年龄组各只有 4 名参与者；C0v2 的一致错误仍为 0；RT 长尾、H4 delta 幅度、H6 正式一致错误比较和跨试次历史机制仍未解决。没有证据支持“已经证明人类使用相同的 VGG—Wong–Wang 机制”。

## 2. 模型架构审计

整体变换为：

`Visual stimulus → VGG representation → directional evidence → time-dependent evidence input → WW recurrent competition → choice → reaction time`

| Component | Function | Input | Output | Key parameters | Supporting files |
|---|---|---|---|---|---|
| VGG visual encoder | 把 LIM 图像转为分层视觉表示 | 640×480 任务图像；重建后 Resize 为 128×128×3，并做图像标准化 | VGG 特征图、512 维 pooled 表示、4 维 final logits | 固定 Stage-1 checkpoint；四方向输出 | `code/scripts/vgg_wongwang_lim.py::VGGFeatureExtractor`；`code/scripts/cache_vgg_stage2_features.py`；`artifacts/checkpoints/test/stage1/best_model.pth` |
| Layer-wise evidence extraction | 把中间层表示转为四个方向的可比较分数 | `conv3`、`conv4`、`conv5`、`pooled`、`final` 表示 | 每层一个四方向向量 | 前四层使用固定质心探针；final 使用 4 维 logits | `code/scripts/analyze_layerwise_feature_probe.py::LayerwiseFeatureTap`；`code/scripts/build_global_vgg_evidence_cache.py`；`artifacts/results/model/r5/evidence/layerwise_evidence_summary.csv` |
| Temporal evidence weighting | 把五个层级向量排到时间轴上 | 五层四方向证据 | 80×4 的时变输入 | 原始 `natural_smooth_5stage`；每步 10 ms；C0 核心 evidence gain=0.8；校正 R5 的 schedule 见 `configs/canonical_baseline_manifest.json` | `code/scripts/run_natural_layer_to_time_var_ww_diagnostic.py::normalize_layers`、`build_mu_schedule`；`code/scripts/run_r5_choice_coupled_schedule_optimization.py::compressed_schedule` |
| Wong–Wang decision network | 让四个方向相互促进和抑制，保留早期干扰—后期目标竞争 | 80×4 时变证据 | 80×4 状态轨迹 `s(t)` | 4 通道；初始状态 0.1；dt=10 ms；`a=270`、`b=108`、`d=0.154`、`gamma=0.641`、`tau_s=100 ms`、对角连接 0.2609、交叉连接 −0.0497、`J_ext=0.0156`、`I0=0.3255`；C0 当前 AMPA noise=0 | `code/scripts/vgg_wongwang_lim.py::WongWangMultiClassDecision`；`code/scripts/analyze_layerwise_evidence_ww.py::run_ww` |
| Decision commitment rule | 把连续状态变成不可逆的 choice 和 decision time | 状态轨迹、threshold、margin | `window_start_step`、`commitment_step`、choice、crossing flag | 同一赢家连续 2 步；赢家状态严格高于 threshold；领先 runner 至少达到 margin；choice 是窗口完成时赢家 | `code/scripts/canonical_choice_rt.py::apply_canonical_readout`；`configs/canonical_baseline_manifest.json`；`artifacts/results/current/c0v2/baseline/config/qa.json` |
| RT generation | 将决定时间加到非决策时间 | commitment step、dt、年龄组 t0 | `pred_rt`；未 crossing 的试次为删失 | 核心 dt=0.01 s；七年龄组先乘 shared scale=0.27，再加年龄组 t0 和 t0 SD | `code/scripts/run_c0_canonical_h1_h6_audit.py`；`code/scripts/run_all_age_time_scale_refinement.py`；`artifacts/results/current/all_age/model/data/updated_model_parameters_by_age.csv` |
| Output lapse mechanism | 只改变观察到的 response，用于诊断稀少的一致错误 | C0v2 内部 choice、condition、crossing | observed choice、observed correctness、error source | M1-C：一致 trial、crossed 且 U<0.019；错误方向按固定 Q 抽样；RT 和内部状态不变 | `code/scripts/run_congruent_only_lapse_revision.py::apply_m1c`；`artifacts/results/congruent_only_lapse/02_comparison/model_comparison.csv` |

### 2.1 视觉证据的实际动态

真实 VGG 检查只使用 4,989 个不一致试次。`conv3` 偏向 flanker 的试次比例为 1.000，`final` 偏向 target 的试次比例为 1.000；时间映射后仍为 1.000。WW 状态保留早负晚正反转的试次比例为 0.822；正确试次为 0.969，flanker 错误试次为 0.542。来源：`artifacts/results/model/r5/evidence/summary.md`、`layerwise_evidence_summary.csv`。

在核心 C0v2 轨迹中，一致试次共 5,011 条，其中错误方向在承诺前领先的比例为 0.000；不一致试次共 4,989 条，早期错误方向领先比例为 0.96893，在早期错误方向领先后最终正确的比例为 0.93815。来源：`artifacts/results/current/c0v2/audits/h1_h6/c0v2_trajectory_summary.csv`，并由本审计脚本复核。

这些结果支持“当前实现中存在早期干扰、后期目标恢复，并且累积状态会影响最终承诺”的程序性描述。它们不证明人类心理过程一定采用这一机制，也不证明循环竞争是必要机制；公平的同输入 LBA/WW 消融仍是 `Not available in current implementation.`。

## 3. 人类行为目标与模型结果

### 3.1 RT 分布

**人类数据。** 75 名参与者、3,208,423 条有效试次；RT 低于 250 ms 或非有限值去除 9,491 条，参与者内 10-MAD 规则去除 11,502 条。来源：`artifacts/results/human/signatures/human_signature_audit.md`、`analysis_config.json`。

**模型数据。** C0v2 七年龄组使用 35,000 条代表性试次，其中 34,999 条完成决定；70–79 组的 1 条未 crossing 试次作为删失，未作为观察 RT。来源：`artifacts/results/current/c0v2/baseline/config/qa.json`、`artifacts/results/current/all_age/model/qa.json`、`artifacts/results/current/all_age/model/data/updated_model_trial_level_predictions.csv`。

| 指标 | 人类 | C0v2 / M1-C | 差异或状态 | 来源 |
|---|---:|---:|---:|---|
| 七组条件平均 RT 误差的平均绝对值 | — | 0.00320 s | 描述性对齐；同数据校准 | `artifacts/results/current/all_age/model/data/shared_timing_metrics.csv` |
| 20–29 一致平均 RT | 0.58116 s | 0.56561 s | −0.01555 s | `artifacts/results/current/all_age/model/data/updated_model_rt_distribution_summary.csv` |
| 20–29 不一致平均 RT | 0.62490 s | 0.62500 s | +0.00010 s | 同上 |
| 七组平均正确 RT 标准差 | 0.16248 s（一致）、0.17953 s（不一致） | 0.13076 s（一致）、0.13372 s（不一致） | 模型更窄 | 同上，按 7 组条件汇总 |
| 核心 16 人 participant-balanced Wasserstein 距离 | — | 0.12264 s（一致）、0.10691 s（不一致） | 仍有明显分布差异 | `artifacts/results/current/c0v2/audits/h1_h6/c0v2_h5_distribution_metrics.csv` |
| 核心正确 RT 偏度 | 2.75863（一致）、2.62580（不一致） | −0.08449（一致）、0.08816（不一致） | 长尾方向未复现 | 同上 |
| 分布相关、RMSE、likelihood | Not available in current implementation. | Not available in current implementation. | 当前保存结果没有同一口径的这些统计量 | 结果目录与审计表 |

**Finding.** 七年龄组的条件均值可以被样内校准到接近人类，但模型分布的宽度和右尾明显不足。这个结果支持“平均 RT 对齐已实现”，不支持“RT 分布整体已解释”。

**Supporting figures.** `artifacts/results/current/all_age/model/figures/all_age_rt_distribution_updated_model.pdf`；`artifacts/results/model/r5/evaluation/rt/observed_vs_model_rt_kde.pdf`；核心诊断图 `artifacts/results/current/c0v2/audits/h1_h6/04_h5_rt_distributions.png`。

### 3.2 Congruency effect

人类全量 H2 目标为正确 trial RT 的不一致—一致差 0.07543 s，准确率的一致—不一致差 0.05750；95% bootstrap 区间分别为 [0.07039, 0.08065] s 和 [0.05038, 0.06517]。来源：`artifacts/results/human/signatures/human_H2_summary.csv`。

七年龄组同一代表性试次上的模型比较如下。M1-C 只增加观察层一致错误，因此 RT 与 C0v2 相同。

| Measure | Human | C0v2 | M1-C | Human–model difference | Source |
|---|---:|---:|---:|---:|---|
| RT congruency effect | 0.07697 s | 0.07533 s | 0.07529 s | C0v2 −0.00164 s；M1-C −0.00167 s | `artifacts/thesis_consolidation/Derived_All_Age_Comparison.csv` |
| Accuracy congruency effect | 0.06073 | 0.06885 | 0.05029 | C0v2 +0.00812；M1-C −0.01045 | 同上 |
| Congruent error rate | 0.01761 | 0.00000 | 0.01857 | C0v2 −0.01761；M1-C +0.00096 | 同上 |

**Manuscript interpretation.** C0v2 reproduces the aggregate RT cost after the seven-group timing calibration, but its zero congruent error rate exposes a separate H1 failure. M1-C fills that observation-level gap while leaving the conflict-sensitive incongruent decision process unchanged. The lapse layer is an observation model, not evidence that all human congruent errors are motor slips.

### 3.3 Conditional Accuracy Function

人类 H3 使用每位参与者内的不一致 RT 五等分，横轴为每个实际 RT bin 的平均 RT，纵轴为 accuracy。人类全量 CAF slope 为 0.44861 accuracy/s，最快 bin accuracy 为 0.81590，最慢 bin accuracy 为 0.97592，慢—快差为 0.16002；slope 95% CI 为 [0.38039, 0.51890]。来源：`artifacts/results/human/signatures/human_H3_summary.csv`。

| Condition | Human pattern | Model pattern | Quantitative comparison | Source |
|---|---|---|---|---|
| Core C0v2, 16-person matched subset | 随 RT 上升而准确率回升 | 同方向回升；slope=0.35451 accuracy/s，fast=0.83244，slow=0.99750，slow−fast=0.16506 | curve RMSE=0.01234；slope difference=0.03701 accuracy/s | `artifacts/results/current/c0v2/audits/h1_h6/c0v2_h1_h6_metrics.csv`；`c0v2_h1_h6_distances.csv` |
| Seven-group C0v2 | 全部年龄组保持上升方向，但幅度较小 | slope=0.20942 accuracy/s，fast=0.89265，slow=0.96661，slow−fast=0.07396 | same-bin value RMSE=0.03873；incongruent CAF RMSE across age groups=0.03564 | `artifacts/thesis_consolidation/Derived_All_Age_Comparison.csv`；`artifacts/results/current/all_age/model/data/shared_timing_metrics.csv` |
| Seven-group M1-C | 与 C0v2 的不一致 CAF 完全相同 | slope=0.20942 accuracy/s，slow−fast=0.07396 | maximum internal CAF change=0；10 seeds 的不一致 identity exact | `artifacts/results/congruent_only_lapse/FINAL_REPORT.md`；`artifacts/results/congruent_only_lapse/qa.json` |
| Age groups | 20–29 至 80–89 人类 slow−fast=0.15372、0.22720、0.16925、0.12928、0.17259、0.17360、0.08013 | C0v2 slow−fast=0.08610、0.05844、0.09061、0.07463、0.08733、0.06109、0.02745 | 七组均保留方向；80–89 人类样本为 4 人 | `artifacts/results/current/c0v2/audits/h1_h6/c0v2_age_group_h1_h6_metrics.csv` |

**CAF recovery.** 模型已经恢复“快的不一致反应准确率较低、慢反应准确率回升”的方向，核心两组的 slow−fast 数值接近人类匹配子集；七年龄组的回升幅度普遍更小。C0v2 不产生一致错误，因此一致条件 CAF 不能用于完整 H1/H6 解释；M1-C 只改变观察错误，不改变不一致 CAF。

**Supporting figures.** `artifacts/results/current/c0v2/audits/h1_h6/02_h3_curve.png`；`artifacts/results/current/all_age/model/figures/all_age_caf_updated_model.pdf`；`artifacts/results/model/r5/evaluation/caf/current_model_caf_human_vs_model.pdf`。

### 3.4 ACC–RT relationship

当前实现中 ACC–RT 关系主要由 CAF 和 H6 表示；没有一个独立、预注册的全模型 accuracy–RT regression coefficient 或 confidence interval 文件。直接可核对的统计如下：

- 人类不一致 CAF slope 为 0.44861 accuracy/s，95% CI [0.38039, 0.51890]；来源 `human_H3_summary.csv`。
- 核心 C0v2 slope 为 0.35451 accuracy/s；来源 `c0v2_h1_h6_metrics.csv`。
- 七组 C0v2 slope 为 0.20942 accuracy/s；来源 `Derived_All_Age_Comparison.csv`。
- 人类 H6：一致错误−正确 RT = −0.02242 s，不一致 = −0.09120 s，交互 = −0.06878 s；来源 `human_H6_summary.csv`。
- 核心 C0v2：不一致错误−正确 RT = −0.23833 s；一致和交互项无法正式估计，因为模型没有一致错误；来源 `c0v2_h1_h6_metrics.csv`。
- 七组 C0v2：不一致辅助差 = −0.05692 s；正式 H6 至少每条件 20 个错误的合格人数为 0；来源 `Derived_All_Age_Comparison.csv`。
- M1-C：不一致辅助差 = −0.05692 s，一致辅助差 = −0.00158 s；10 个 seed 的一致错误可估计参与者数约为 66–71，但正式 H6 门槛不满足；来源 `model_comparison.csv`、`m1c_condition_rt_contrasts.csv`。

因此，模型支持速度—准确率权衡的方向，但没有完整复现人类错误—正确 RT 差异，尤其是正式的一致条件 H6。置信区间或独立 regression coefficient 的缺失项为 `Not available in current implementation.`。

## 4. 机制解释：按 Marr 层级组织

### Algorithmic level

| Mechanism | Implemented by | Evidence supporting it | Current uncertainty |
|---|---|---|---|
| 分层视觉证据 | 固定 VGG16 与五层四方向探针 | `layerwise_evidence_summary.csv` 显示 conv3 到 final 的 flanker→target reversal | checkpoint 的完整训练来源和 ImageNet 初始化链没有完全保留；不能把人工探针当作神经来源分离 |
| 时间变换 | 五个层级证据的平滑高斯权重；80×10 ms 输入 | 原始和有效 WW 输入都保留早 flanker、晚 target 的反转；来源 `artifacts/results/model/r5/evidence/summary.md` | 时间 schedule 是人为设定或同批诊断选择，非端到端学习；选择与评估未分离 |
| 证据积累 | WW 的 recurrent state update | 轨迹审计显示不一致试次早期错误方向占优，部分 trial 在承诺前恢复 | 同输入的无回馈累积器公平消融缺失，因此必要性未建立 |
| 循环竞争 | 自激励和交叉抑制的四通道状态 | 4,989 条不一致试次中早 wrong leader 比例 0.96893，早 wrong 后正确率 0.93815 | 这是模型内部机制的可追踪性证据，不是人类机制证据 |
| 决策承诺 | 首个连续两步合格窗口完成时锁定 | 10,000 条 core trial 通过 prefix sufficiency、post-commitment mutation 和 event consistency，均为 1.000 | 只证明程序因果性；不证明人脑使用同样的 commitment rule |
| RT 生成 | commitment time + t0；未 crossing 作为删失 | 35,000 all-age trial 中 34,999 crossing；1 条 70–79 trial 被正确标记为删失 | t0 和 0.27 scale 是样内诊断校准，不能解释为年龄机制 |
| 输出层噪声 | M1-C 的一致专用 IID lapse | congruent error rate 0.01857 与 human 0.01879 接近；不一致内部输出完全保持 | 混淆矩阵和 λ 是同数据校准；不能证明运动失误或反馈机制 |

### Computational level

本项目实际解决的是一个较窄的问题：在四方向 Flanker 中，把层级视觉信息按时间展开后，能否通过竞争性累积产生与 RT 相关的不一致错误结构。结果支持一个**部分成功**的答案：CAF 方向和目标恢复结构已经在实现中出现；平均 RT 和 H2 经诊断性校准后接近人类；RT 长尾、完整 H6、个体/年龄泛化和历史效应还没有解决。

### Implementational level

VGG16 表示和 Wong–Wang 状态具有可检查的工程对应关系，但当前没有证据把 VGG 层直接对应到特定脑区，也没有证据说明人工 schedule 是神经时间尺度。生物学映射属于 `Not available in current implementation.`。

## 5. 与 Jaffe et al. (2025) VAM 的比较

比较依据是本地保存的论文：`docs/papers/Jaffe et al. - 2025 - An image-computable model of speeded decision-making.pdf`；项目自身对照见 `docs/model_evaluation_criteria.md`、`docs/human_m0_audit_final_report_20260812.md` 和 `artifacts/thesis_consolidation/Evidence_Data.json`。

| Aspect | Jaffe VAM | Our current C0v2 / M1-C | Evidence boundary |
|---|---|---|---|
| Visual representation | CNN 从像素直接产生每个 response 的 drift-rate mean；论文采用逐参与者联合模型 | 固定 VGG16 五层表示；前三层/pooled 使用四方向探针，final 使用 logits | 本项目表示方式由 manifest 与代码确认；不宣称与 VAM 在同一训练设置下公平比较 |
| Decision mechanism | 四个 LBA accumulator；阈值、non-decision time 和初始值离散度 | 四通道 Wong–Wang recurrent competition；choice/time 绑定持续窗口完成 | 论文和 `vgg_wongwang_lim.py` |
| Temporal dynamics | 论文指出 VAM 缺少动态视觉处理；drift rate 在试次内作为输入给 LBA | 五层证据按时间权重输入 WW；早 flanker、晚 target | Jaffe PDF 结果段；本项目 `evidence/summary.md` |
| Conflict processing | VAM 能捕获平均 RT、accuracy、congruency effects 和 delta 上升趋势，但论文报告不一致 CAF 方向与人类相反 | C0v2 在 core 和七组中都产生不一致 CAF 上升方向 | VAM 是论文报告；C0v2 是本项目结果；缺少同口径 VAM 重跑 |
| RT generation | LBA 生成 choice/RT，并在论文使用 holdout stimuli 评估逐参与者行为 | WW commitment time 加 t0；七组 t0/scale 在代表性试次上校准 | C0v2 没有 VAM 式独立参与者 holdout |
| CAF explanation | 论文把 CAF mismatch 与动态视觉处理不足联系起来 | 当前模型把层级证据的时间反转传给 recurrent state；方向恢复，但幅度和长尾仍失配 | 支持计算可行性，不支持唯一机制 |
| Quantitative comparison | 论文报告模型与参与者的若干 summary correlation >0.75，具体 Figure 2 metrics 在论文第 4 页 | 本项目没有对同一输入、同一预处理、同一留出协议重跑 VAM | “优于 VAM”是 `Not available in current implementation.` |

**已有增加之处。** 当前模型明确把视觉信息从多层静态表征变成时间证据，并把 choice 绑定到一个可审计的 recurrent commitment event；这使 early capture、pre-commitment recovery 和 post-commitment internal recovery 可以被分别记录。它是计算结构上的扩展，不是已完成的模型优越性证明。

## 6. 已完成分析登记（不等于正式模型成功）

| 分析 | 已实现内容 | 已核对结果 | 科学地位 | 主要来源 |
|---|---|---|---|---|
| Wong–Wang / DiffDecision 核心审计 | 两选项、四选项、未 crossing 哨兵和竞争归一化对照 | 四选项决策时间单调性通过；归一化在弱证据下把 crossing 从 0.537 提到 1.000，但目标选择率从 0.890 降到 0.590；内部噪声 0.006 的受控模拟 crossing=1.000、目标选择率=1.000、中位决策时间=2.234 s | 核心机制检查，不是行为拟合 | `artifacts/results/model/r5/audits/ww_core/summary.md` |
| R5 choice/readout audit | 比较 full-trajectory choice 与 RT 时点 choice | 2,653/10,000 trial 的 choice 不同，比例 0.265；差异全部来自不一致试次；说明旧 R5 的 choice 使用了 RT 后信息 | 历史问题诊断；促成 C0v2 | `artifacts/results/model/r5/readout/choice_audit/summary.md` |
| Choice-coupled representative refit | 统一 choice 和 RT 时点并加 crossing gate | gate 通过的 refit 年轻组 accuracy=0.633、老年组=0.687；CAF RMSE=0.333 和 0.303；不能替换基线 | 失败的校正分支 | `artifacts/results/model/r5/readout/refit/summary.md` |
| Choice/condition history | 跨试次 choice、condition 与 RT 诊断 | A_choice 在 validation 的 RT MAE gain=0.00814 s，status=passed；A_condition status=failed | 探索性 history candidate | `artifacts/results/serial/choice_condition/tables/primary_gates.csv` |
| SD1 persistent recovery vulnerability | 试次内 target-channel vulnerability 与跨试次状态 | core 新增不一致错误 4 次，其中 2 次进入最快错误区；正确 RT 增加 20.01 ms，恢复延迟增加 3.04 ms；连续状态 stage2 未重现选择改变 | SD1-F2，未 promoted | `artifacts/results/serial/recovery/tables/final_summary.csv` |
| SA1 spatial attention | conv3 后空间收拢并跨试次保持 | slow−fast conflict error change=−0.04670；correct RT 增加 0.04216 s；但机制 gate passed=false，spatial specificity=false | 已实现但失败 | `artifacts/results/serial/spatial_attention/runs/core_assessment/mechanism_gate.json`；`slow_vs_fast_paired_mechanism.csv` |
| Low-rank history holdout | rank-1/rank-2 history 与真实/打乱顺序 | 16,881 evaluation trials；ordered/shuffled error rate=0.02281/0.02269；lag 1–5 差异没有稳定人类式衰减；promotion=false | 未保留 | `artifacts/results/serial/low_rank/runs/holdout/model_run/status.json` |
| Evidence variability / reachability screen | 20 noise candidates、3 reachability candidates | 未达到预先要求的 CAF 与 error–correct RT 双重改善 gate | 负结果诊断 | `artifacts/results/serial/history_analysis/tables/candidate_gates.csv` |
| Relative evidence | 四方向压缩为 target–flanker 相对竞争 | crossing=0.49913，accuracy=0.99065；不能替代四通道模型 | 诊断性失败 | `artifacts/results/serial/relative_evidence/tables/model_summary.csv` |
| Outcome history | slow vulnerability + awareness state | 在时间限制下中断；所有已完成 slow-state configurations 不满足预注册可评估条件 | incomplete；不得用于模型选择 | `artifacts/results/serial/outcome_history/config/status.json` |

以上分析共同表明：项目已完成多条机制诊断和负结果筛选，但目前只有 C0v2 作为正式父基线；候选分支不能合并为一个“已经验证的最终模型”。

## 7. 已支持的限制与未解决问题

| Category | Problem | Evidence | Current status | Possible future direction |
|---|---|---|---|---|
| Behavioral | C0v2 没有一致错误 | human congruent error=0.01879；C0v2=0；来源 `human_H1_summary.csv`、`c0v2_h1_h6_metrics.csv` | 直接失败；M1-C 只能作为观察层诊断 | 用独立数据检验输出层和内部错误的区分 |
| Behavioral | RT 分布右尾过短 | 人类正确偏度 2.75863/2.62580；C0v2 −0.08449/0.08816；来源 `c0v2_h5_distribution_metrics.csv` | 未解决 | 右偏 t0 候选 M3 在 30–69 岁总体筛选有改善，但 M3b 参与者级验证不稳定，不能升级 |
| Behavioral | H4 delta 幅度太小或核心范围不稳定 | 人类 H4 late−early=0.05609 s；核心 C0v2=0.08114 s，但七组复算 C0v2=0.00590 s；来源 `c0v2_h1_h6_metrics.csv`、`Derived_All_Age_Comparison.csv` | 口径依赖样本与时标；不能拼接成一个结论 | 需要固定同一估计对象后做独立验证 |
| Behavioral | 正式 H6 不能完整评估 | 人类 75 人达到每条件至少 20 个错误；C0v2 0 人；M1-C 平均仅约 0.2 人 | 未解决 | 先解决错误覆盖，再评估 error RT structure |
| Behavioral | 年龄组代表性不均衡 | 40–49 与 80–89 各 4 人；来源 `human_signature_audit.md` | 年龄结果只能描述 | 参与者平衡的独立评估或分层模型 |
| Algorithmic | schedule、t0 和 0.27 scale 用同一代表性试次选择 | `configs/c0_all_age_diagnostic_extension.json` 明确 held_out_validation=false | 样内诊断 | 固定 procedure 后做 held-out participant/stimulus evaluation |
| Algorithmic | WW 必要性未测试 | 没有同证据输入的 LBA/非循环公平消融 | 未解决 | one-factor accumulator ablation，并同时复测 H1–H6 |
| Algorithmic | choice 与 RT 的历史定义曾不一致 | 旧 R5 用 whole-trajectory choice；C0v2 已修正 | C0v2 程序语义已通过；旧图需谨慎使用 | 只用 canonical readout 生成新比较 |
| Algorithmic | 序列机制未成功替代 C0v2 | SD1、SA1、低秩历史、gain/inhibition、relative evidence 等均未成为正式父模型 | 负结果已记录；不能概括为“历史效应不存在” | 人类历史效应与模型历史状态需分开验证 |
| Biological | VGG 层与脑区的对应关系 | 当前只有人工网络层和行为输出 | 未建立 | 需要神经数据或表征相似性证据 |
| Biological | 输出 lapse 是否等于运动失误 | M1-C 只在观察层补足一致错误 | 未建立 | 独立反馈、运动和 response-confusion 数据 |
| Provenance | checkpoint 完整训练目标和 ImageNet 初始化链 | checkpoint 可加载，但训练配置和完整 loss provenance 不全 | 未解决 | 补齐 checkpoint provenance 与训练日志 |

### 已完成但未提升为正式模型的候选

- M3 右偏非决策时间：30–69 岁四个年龄组的总体 screen 中 RT RMSE 均下降，模型偏度约 0.59–0.70；但 M3b 参与者级验证的 35 个年龄×seed 单元并非全部改善，平均改善约 0.00060，不能替代 C0v2。来源：`artifacts/results/model/rt/nondecision/m3/main/final_report.md`、`artifacts/results/model/rt/nondecision/m3b/runs/participant/status.json`。
- HLA1 参与者速度校准：75 人中 56 人改善，年龄组均改善，participant MSE gain 95% CI=[0.00411,0.00802]；但校准使用真人 RT，full pipeline heldout=false，不能作为无监督验证。来源：`artifacts/results/model/rt/latency/cross_validation/status.json`。
- LVA1 late visual acceleration：发现样本 RT RMSE improvement fraction 最高约 0.06966，但 all-age holdout validation 的 RT improvement group 数为 0/4，不能提升。来源：`artifacts/results/model/evidence/lva/main/discovery_summary.csv`、`runs/all_age/validation_status.json`。
- Serial history：人类完整数据中上一错误后的 RT/错误风险关联更强；真实减段内打乱的 lag 1 outcome error delta=0.03280、RT delta=0.12000 s，95% CI 分别为 [0.02522,0.04020] 和 [0.10798,0.13344]；这些是观察性关联，不是模型机制证据。来源：`artifacts/results/serial/history_analysis/data/human_recomputed/real_minus_shuffled_summary.csv`。
- Relative evidence：两通道模型 crossing=0.49913，accuracy=0.99065，说明它不能替代四通道模型。来源：`artifacts/results/serial/relative_evidence/tables/model_summary.csv`。
- SDNet flanker v001：multilayer 验证 joint cross-entropy=5.610、commitment=0.689、已承诺准确率=0.858、删失=0.311；属于试点，尚未达到合格 P2。来源：`artifacts/results/serial/sdnet_flanker_v001_verified/report_zh.md`。

## 8. 结果、图和文件索引

完整图目录已经存在：`artifacts/thesis_consolidation/Repository_Figure_Collection/Figure_Catalog.csv`，共 65 个已整理的图文件；本次三文件交付的精选图见 `RTANN_Figure_Index.csv`。

核心证据入口：

- 当前基线身份：`configs/canonical_baseline_manifest.json`。
- 七组扩展身份：`configs/c0_all_age_diagnostic_extension.json`。
- 人类目标：`artifacts/results/human/signatures/human_signature_audit.md`。
- C0v2 身份 QA：`artifacts/results/current/c0v2/baseline/config/qa.json`。
- C0v2 H1–H6：`artifacts/results/current/c0v2/audits/h1_h6/c0v2_canonical_audit_report.md`。
- 真实 VGG—WW 证据链：`artifacts/results/model/r5/evidence/summary.md`。
- 七年龄组 RT/CAF：`artifacts/results/current/all_age/model/data/`。
- M1-C：`artifacts/results/congruent_only_lapse/FINAL_REPORT.md`。
- 历史分析：`artifacts/results/serial/README.md`。

本审计新增的只读核验文件：

- `artifacts/results/model/diagnostics/rtann_result_audit_20261014/verification/raw_result_verification.json`
- `artifacts/results/model/diagnostics/rtann_result_audit_20261014/supporting_tables/recomputed_behavior_summary.csv`
- `artifacts/results/model/diagnostics/rtann_result_audit_20261014/supporting_tables/recomputed_CAF_delta_coordinates.csv`
- `artifacts/results/model/diagnostics/rtann_result_audit_20261014/supporting_tables/age_condition_RT_raw_verification.csv`
- `artifacts/results/model/diagnostics/rtann_result_audit_20261014/scripts/verify_saved_results.py`

核验结果：人类 CAF/delta 与原始行复算的最大差均小于 2.3×10⁻¹⁶；C0v2 core 曲线与保存表一致；M1-C 不一致身份、RT 和 CAF 检查通过；源文件 SHA-256 未改变。完整记录见 `raw_result_verification.json`。
