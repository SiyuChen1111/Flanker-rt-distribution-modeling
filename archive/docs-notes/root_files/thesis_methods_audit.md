# RT+ANN Methods audit（source-grounded）

审计范围：当前仓库中的 C0v2 causal commitment baseline、其七年龄组诊断扩展，以及单独的 M1-C observation-layer revision。本文不把旧 R5/M0、C0v2 和 M1-C 合并成一个“端到端最终模型”。没有运行昂贵模拟；以下判断来自源码、配置和已保存结果。

## 1. 结论先行

- 人类数据是 Lumosity 的 Lost in Migration（flanker）行为数据：75 名参与者、7 个十年年龄组。完整 H1–H6 审计保留 3,208,423 条试次；原始 3,229,416 条。
- 视觉输入不是由 C0v2 端到端从 RT 学出来的。图像由行为记录中的方向、布局和坐标重建；固定 Stage-1 VGG16 checkpoint 提供层级特征；conv3/conv4/conv5/pooled 的方向证据由独立的 CentroidProbe 得到，final 层直接使用四类 logits。
- 最终 C0v2 的决策部分是固定证据映射 + 手工指定的四通道 Wong–Wang 动力学 + 代表性试次上的时间参数选择。最终重放的 QA 明确写出 `parameters_refit=false`、`optimization_run=false`，因此不能称为整网端到端训练。
- C0v2 核心结果使用两个代表年龄组、每组 5,000 条试次（10,000 条）；七年龄组扩展使用 7×5,000=35,000 条代表性试次。它们都是样本内诊断，不是独立参与者或刺激留出验证。
- M1-C 读取冻结的 C0v2 结果，在一致且已 crossing 的试次上以 λ=0.019 加 IID 输出失误，并用冻结的人类混淆矩阵抽取错误方向。它保留内部 choice、commitment、RT 和轨迹；因此是观察层诊断，不是新的内部决策网络。

## 2. Training Data audit（2.2.1 的证据基础）

### 2.1 数据身份、参与者和年龄组

**Verified from source code**

- `code/vam/README.md` 将数据标为 Lumosity cognitive-training platform 的 Lost in Migration 变体，说明每个参与者一个 trial CSV，`metadata.csv` 提供 `user_id`、性别和 `binned_age`。
- `code/scripts/run_human_signature_audit.py::AGE_GROUPS` 固定七组：20–29、30–39、40–49、50–59、60–69、70–79、80–89；`load_human_data()` 读取 `data/vam_data/metadata.csv` 和全部 `user*df.csv`。
- `code/scripts/run_human_signature_audit.py::clean_participant()` 要求字段：`anon_id`, `nth_play`, `trial`, `xpos`, `ypos`, `flanker_direction`, `response_direction`, `response_time`, `stimulus_layout`, `target_direction`。
- `code/scripts/build_all_age_group_subsets.py` 的默认抽样种子为 20260530；每年龄组目标 5,000 条，按参与者、congruency、正确性和 RT 分位层进行确定性分层抽样。
- 模型代表性子集脚本的模型输入有效性规则是 RT 在 0.15–10 s 且 L/R/U/D 标签有效（`build_all_age_group_subsets.py` 和 `build_representative_extreme_age_subset.py`）；这与人类 H1–H6 的 250 ms + 10-MAD 清洗规则不同，不能在论文中混写。

**Verified from saved results**

| 年龄组 | 参与者数 | C0v2/all-age 代表试次 |
|---|---:|---:|
| 20–29 | 12 | 5,000 |
| 30–39 | 7 | 5,000 |
| 40–49 | 4 | 5,000 |
| 50–59 | 11 | 5,000 |
| 60–69 | 21 | 5,000 |
| 70–79 | 16 | 5,000 |
| 80–89 | 4 | 5,000 |
| 合计 | 75 | 35,000 |

来源：`data/vam_data/metadata.csv`；`artifacts/results/human/signatures/human_signature_audit.md`；`artifacts/results/current/all_age/config/current_run_config.json`；`artifacts/results/current/all_age/model/qa.json`。40–49 和 80–89 各只有 4 名参与者，项目文档要求在解释年龄效应时明确这一点。

### 2.2 清洗规则和试次数量

**Verified from source code**

`clean_participant()` 依次：删除重复记录或重复 `(anon_id, nth_play, trial)`；删除缺失 response 或其他必要字段；保留 L/R/U/D 响应和方向；保留 `stimulus_layout` 为 0–6；删除非有限或 RT<250 ms；再在参与者内删除绝对 RT 偏离中位数至少 10×MAD 的试次。准确性由 `response_direction == target_direction` 重新计算；congruency 由 `target_direction == flanker_direction` 重新计算。代码没有 practice flag，因此没有按 practice/block 删除。

**Verified from saved results**

- 原始试次：3,229,416；最终有效试次：3,208,423。
- RT<250 ms 或非有限值删除 9,491；参与者内 10-MAD 删除 11,502；重复、缺失和非法编码删除均为 0。
- RT 源单位为 ms，分析中转为 s；保留 RT 范围为 0.250–2.248 s。

来源：`artifacts/results/human/signatures/human_signature_audit.md`、`artifacts/results/human/signatures/analysis_config.json`、`code/scripts/run_human_signature_audit.py::clean_participant`。

### 2.3 刺激配置和图像重建

**Verified from source code**

- 原始行为行含 target/flanker 方向、`stimulus_layout`、`xpos`、`ypos`。布局 0–6 分别为水平线、垂直线、十字、V-left、V-right、V-down、V-up；`code/vam/manuscript/make_model_inputs.py::_get_distractor_pos` 和 `code/scripts/build_full_age_group_vgg_evidence_cache.py::distractor_positions` 给出四个 flanker 的相对位置。
- `code/vam/manuscript/make_model_inputs.py::_make_lim_stimulus` 用 `bkgrnd.png`、`bird0.png`–`bird3.png` 和 Psychopy 640×480 窗口重建鸟群；target 置于中心化后的 `(xpos, ypos)`，四个 flanker 使用对应布局间距（水平/垂直/十字为 51 px，V 形为 34 px）。
- `code/scripts/build_full_age_group_vgg_evidence_cache.py::StimulusRenderer` 以同一坐标规则在 PIL 画布上合成 RGBA 图像，转 RGB 后 resize 到 128×128，随后执行 ImageNet 标准化 `mean=[.485,.456,.406]`, `std=[.229,.224,.225]`。
- 全量原始数据没有保存完整图像路径；`build_full_age_group_vgg_evidence_cache.py` 明确写出要从 trial fields 和 bird/background assets 重建。年龄不会改变图像；同一个 `image_id/stimulus_key` 的视觉证据可跨年龄组复用。

**Verified from saved results**

`artifacts/results/current/all_age/config/presentation_model_fingerprint.json`、`artifacts/results/current/all_age/config/manifests/all_age_group_unique_stimuli.csv` 和 evidence-cache metadata 保存了重建后 stimulus key、方向、布局及 evidence coverage。当前结果使用 stimulus-level cache，而不是每个参与者单独训练一个视觉网络。

**Described in project documentation only / human confirmation needed**

- 本仓库保存了素材文件和重建代码，但没有在本次审计中核验原始 Lumosity 发布版本、图片素材版本或正式数据集 DOI/引用信息。论文需由研究者确认正式数据集引用。
- 早期 `StimulusDataset` 也支持读取预生成 `stimulus_image_path`；这与全量 cache 的“从字段重建”路径并存。论文应确认最终使用的是 `StimulusRenderer` 重建结果，而不是旧的预生成路径。

## 3. Model Architecture audit（2.2.2 的证据基础）

### 3.1 完整计算链

最终 C0v2 的可复现链为：

`trial fields → 128×128 RGB stimulus → fixed Stage-1 VGG16 → conv3/conv4/conv5/pooled/final evidence → per-layer gap normalization → five-layer temporal schedule (80×10 ms) → four-channel Wong–Wang state update → first sustained crossing → commitment-completion winner → decision time + non-decision time → observed choice/RT`。

主要来源：`configs/canonical_baseline_manifest.json`；`code/scripts/build_full_age_group_vgg_evidence_cache.py`；`code/scripts/run_natural_layer_to_time_var_ww_diagnostic.py`；`code/scripts/run_r5_choice_coupled_schedule_optimization.py`；`code/scripts/vgg_wongwang_lim.py`；`code/scripts/canonical_choice_rt.py`。

### 3.2 VGG16、视觉层和方向证据

**Verified from source code**

- `code/scripts/cache_vgg_stage2_features.py::load_stage1_model_with_metadata` 从 `checkpoints_test/stage1/best_model.pth` 加载 VGGFeatureTap，调用 `model.eval()`；它不是在 C0v2 replay 时重新训练 VGG。
- `VGGFeatureTap.forward_layerwise()` 在 VGG `features` 的索引 15、22、29 取 conv3、conv4、conv5；再取 adaptive average pooled 特征和分类器 final logits。
- `build_full_age_group_vgg_evidence_cache.py::fit_layer_probes` 对 conv3/conv4/conv5/pooled 的特征拟合 `CentroidProbe`：先按特征均值/标准差标准化，再按 target direction 计算四类 centroid。`four_class_scores()` 把 centroid 距离分数放回 L/R/U/D 四列。final 层直接使用四类 classifier logits。
- 代表性 cache 默认用 `--probe-max-train=2000`；全年龄 cache 默认值为 3000。最终论文必须确认采用的 cache/metadata 及 probe 行数。
- C0v2 使用 `per_layer_gap_scale`：每层每试次先减去四类均值，再除以该层跨类别标准差的总体均值。此函数在 `run_natural_layer_to_time_var_ww_diagnostic.py::normalize_layers`。

**Status**

- VGG feature extractor 在最终提取/评估阶段是冻结的（checkpoint + `eval()` + `torch.no_grad()`）。
- CentroidProbe 是“校准/拟合”的方向读出器，不是与 Wong–Wang 联合反向传播的端到端层。
- VGG checkpoint 原始训练数据、训练轮数、优化器和是否曾更新 VGG convolution 参数，没有在当前可审计源码中完整给出；这些属于未核实项。

### 3.3 时间证据映射

**Verified from source code**

`code/scripts/run_r5_choice_coupled_schedule_optimization.py::compressed_schedule` 将 5 个层级中心设为 `[0.10, 0.30, 0.50, 0.70, 0.90]×duration`，其中 `duration=80×0.01=0.8 s`；中心乘以 compression，最后两个中心再加 late shift；高斯宽度为 `max(0.12×duration×width_scale, dt)`；每个时间点的五个权重归一化后加权五层 evidence，再乘 `evidence_gain=0.8`。因此输入是每试次、每时间点、四方向的 `mu[t,4]`，不是静态四类 logits。

C0v2 核心冻结设置：

| 组 | compression | late shift | width scale | evidence gain | threshold | sustained k | margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20–29 | 0.275 | +0.04 s | 0.8 | 0.8 | 0.12 | 2 | 0.00 |
| 80–89 | 0.475 | −0.04 s | 0.8 | 0.8 | 0.14 | 2 | 0.02 |

来源：`configs/canonical_baseline_manifest.json`、`artifacts/results/model/r5/schedule/selected_model_metrics.csv`。七年龄组参数见 `artifacts/results/current/all_age/data/all_age_group_parameters.csv`；中间组 threshold 和 margin 在 20–29 到 80–89 anchors 之间线性插值，schedule/t0 按该结果表选择。

### 3.4 四通道 Wong–Wang 方程和参数

`code/scripts/vgg_wongwang_lim.py::WongWangMultiClassDecision` 对 4 个方向通道循环更新。每个时间步（dt=10 ms）为：

\[
x_i=\sum_j s_jJ_{ji}+I_0+J_{ext}u_i(t)+I_{noise,i}(t),
\]
\[
H(x_i)=\mathrm{ReLU}\left(\frac{a x_i-b}{1-e^{-d(a x_i-b)}+10^{-6}}\right),
\]
\[
\frac{ds_i}{dt}=-\frac{s_i}{\tau_s}+(1-s_i)\frac{\gamma H(x_i)}{1000},\qquad s_i(t+dt)=s_i(t)+dt\frac{ds_i}{dt}.
\]

代码默认参数：`a=270`, `b=108`, `d=0.154`, `gamma=0.641`, `tau_s=100 ms`, diagonal `J=0.2609`, off-diagonal `J=-0.0497`, `J_ext=0.0156`, `I0=0.3255`, `tau_ampa=2 ms`, threshold 0.5。C0v2 的 `run_ww()` 另外把 threshold 设为组参数、把 `noise_ampa` 设为 0.0，并使用 `t_stimulus=80`。

**Initial state and stochastic components**

- `s_i(0)=0.1`；`I_noise` 按高斯随机数初始化并按 AMPA 衰减更新。
- C0v2 replay 中 noise amplitude 为 0，因此随机噪声不进入状态；仍固定 `torch.manual_seed(20260530)`。非决策时间另用 NumPy 正态抽样，截断 z 到 [-2.5,2.5]，并取 RT 至少 0.05 s。
- 因此“随机”主要来自固定 seed 下的非决策时间抽样；不是训练期间的随机梯度估计。

### 3.5 因果承诺、未 crossing 和 RT

**Verified from source code and saved QA**

- `canonical_choice_rt.py::apply_canonical_readout` 要求 sustained crossing/margin；第一个满足“winner state 严格大于 threshold、winner−runner 大于等于 margin、同一 winner 连续 sustained_k 步”的窗口被记录。
- `vgg_wongwang_lim.py::DiffDecisionMultiClass` 提供 crossing-time 的可微辅助函数；C0v2 的正式 choice/RT 语义仍由 `apply_canonical_readout` 绑定到 sustained-window completion，而不是由整个轨迹的最大值决定。
- 窗口开始为 `window_start_step`；真正 commitment 是 `window_start_step+sustained_k−1`。choice 是该 commitment step 的 winner；`decision_time=commitment_step×0.01 s`；`pred_rt=decision_time+t0`。
- no-crossing 使用 deadline sentinel/censored 语义，不能当作观察 RT。核心 10,000 条和七年龄组扩展的 QA 分别报告 100% crossing，以及 35,000 条中 34,999 crossing、1 条 70–79 censored，未把该 trial 放入模型 RT 汇总。
- `artifacts/results/current/c0v2/baseline/config/qa.json` 验证 10,000 条试次的 event consistency、choice-at-commitment、prefix sufficiency、post-commitment mutation invariance 和 sustained-window validity 全部通过；`whole_trajectory_choice_used=false`。

### 3.6 M1-C 输出 lapse

**Verified from source code and saved results**

`code/scripts/run_congruent_only_lapse_revision.py::apply_m1c` 读取冻结 C0v2 表。对 `congruent AND crossed` 试次，以 `np.random.default_rng(seed)` 抽取 `event_u`; 当 `event_u<0.019` 时触发 lapse。若触发，用 `human_congruent_output_confusion_matrix.csv` 按 intended choice 行抽取非对角 observed response；uniform sensitivity 版本则在其他三个方向中等概率抽取。该层不重新运行 VGG 或 Wong–Wang，并原样保留 `commitment_step`, `decision_rt_s`, `observed_rt_s`, `crossed` 和内部正确性。

保存结果显示：10 个 seed（`2026091701`–`2026091710`）共 700,000 trial rows；M1-C 一致错误率 0.01857，human 0.01879；不一致错误率 0.06885，与 C0v2 完全相同；不一致 CAF 精确不变；confusion-matrix RMSE 0.05256，uniform sensitivity RMSE 0.09191。

## 4. Parameter and training-status table

| 组件/参数 | 当前值或规则 | 状态 | 证据与边界 |
|---|---|---|---|
| VGG16 convolution + classifier checkpoint | `checkpoints_test/stage1/best_model.pth` | 预训练/已保存 checkpoint；C0v2 replay 冻结 | `cache_vgg_stage2_features.py`; 原始 Stage-1 训练细节未核实 |
| 输入图像 | 640×480 合成后 resize 128×128；ImageNet mean/std | 手工指定预处理 | `StimulusRenderer`, `StimulusDataset` |
| conv3/4/5/pooled directional probes | CentroidProbe，按 target direction 拟合四类 centroid；代表 cache 默认 2,000 probe rows | 校准/拟合 | `fit_layer_probes`; 未与 RT 联合训练 |
| final evidence | VGG classifier 的四类 logits | checkpoint 输出 | `LayerwiseFeatureTap.forward_layerwise` |
| 层间归一化 | `per_layer_gap_scale` | 手工指定 | `normalize_layers` |
| temporal schedule | 80 steps×10 ms；Gaussian five-stage；组别 compression/late shift/width | 代表性数据上选择后冻结 | `compressed_schedule`; `selected_model_metrics.csv` |
| evidence gain | 0.8 | 选择后冻结 | manifest/parameter table |
| WW `a,b,d,gamma,tau_s` | 270,108,0.154,0.641,100 ms | 手工/默认固定 | `WongWangMultiClassDecision` |
| WW `J` matrix | diagonal 0.2609；off-diagonal −0.0497 | 默认固定；最终 replay 无 optimizer | 同上；`qa.json::parameters_refit=false` |
| `J_ext`, `I0` | 0.0156, 0.3255 | 固定 | 同上 |
| `noise_ampa` | C0v2=0.0；`tau_ampa`=2 ms | 噪声关闭但代码保留随机项 | `run_ww`, `WongWangMultiClassDecision` |
| threshold / sustained k / margin | 年龄组参数；k=2；20–29: .12/.00；80–89: .14/.02 | 选择后冻结；中间组插值 | manifest, all-age parameter table |
| initial state | `s_i(0)=0.1` | 手工指定 | `inference()` |
| decision readout | first qualifying sustained window completion | 冻结 canonical semantics | `apply_canonical_readout` |
| non-decision time | age-specific mean/SD；固定 seed 的 clipped normal draw | 校准/模拟，不是神经网络权重 | schedule result; all-age refinement |
| shared all-age scale | 0.27；grid 0.15–0.40 step .01 | same-data diagnostic calibration | `run_all_age_time_scale_refinement.py`; `shared_timing_metrics.csv` |
| M1-C lapse | λ=.019；congruent-only；frozen non-uniform confusion matrix | 观察层诊断 | `apply_m1c`; `congruent_only_lapse` results |

## 5. Training Framework and Procedure audit（2.2.3 的证据基础）

### 5.1 实际发生的“训练/拟合/模拟”

1. **视觉 checkpoint 阶段**：当前源码只显示从已存在的 Stage-1 checkpoint 加载 VGG，并在提取时 `eval()`；没有足够证据重建其原始训练过程。不能把该阶段写成当前 C0v2 的端到端联合训练。
2. **方向 probe 拟合**：对指定 probe CSV 的 target labels 计算每层四类 centroid。它是小型监督校准，不更新 VGG 或 Wong–Wang。
3. **代表性 schedule 搜索**：`run_r5_choice_coupled_schedule_optimization.py` 固定 VGG evidence 和 WW 参数，逐组测试 171 个 schedule（compression 0.25–0.70，步长 .025；late shift −.04/0/.04；width .8/1/1.2）。crossing rate<.95 的候选无资格；每个候选以 5 个 t0 SD 候选（0,.06,.12,.18,.24）和围绕中位数的 t0 mean 网格评分。
4. **选择目标**：候选 score 为 `accuracy_abs_error + 1.5*incongruent_accuracy_abs_error + rt_component_score`；`rt_component_score = 2*RT-quantile-MAE + .5*CAF-RMSE + 1*incongruent-CAF-RMSE + .5*error-RT-gap error`。保存结果同时记录 response agreement、input/state reversal 和 recovery-before-readout。
5. **七年龄组时间校准**：`run_all_age_time_scale_refinement.py` 在已有 trial-level predictions 上扫描 shared decision-time scale 0.15–0.40（步长 .01）和 t0 SD 0–.24（步长 .03），选择 score 最小的 shared scale；最终为 0.27。它保持 VGG evidence、WW trajectory、choice、readout_step、crossing 不变，是同一代表性试次上的诊断校准。
6. **C0v2 replay/evaluation**：`run_c0v2_causal_commitment_audit.py`/`canonical_choice_rt.py` 重新读缓存和固定参数，未拟合参数；QA 的 `parameters_refit=false`, `optimization_run=false` 指向冻结评估。
7. **M1-C simulation**：从冻结 C0v2 表生成 10 个固定 seed 的观察层 lapse 版本；没有梯度训练。

### 5.2 样本、split 和随机种子

- 人类 H1–H6：全 75 人、3,208,423 条清洗后试次；参与者 bootstrap seed 20260812，5,000 次；H6 每个条件至少 20 个 error。
- C0v2 core：20–29 与 80–89，各 5,000，合计 10,000；manifest/replay seed 20260530；结果目录 `artifacts/results/model/r5/schedule/` 和 `artifacts/results/current/c0v2/`。
- C0v2 all-age：七组各 5,000，合计 35,000；subset seed 20260530；1 条 no-crossing censored。
- M1-C：seed 2026091701–2026091710；λ sensitivity 源脚本还记录 .016/.019/.022，但论文主结果为 .019。
- 当前结果中没有完整独立参与者、独立刺激或 full-pipeline held-out split；`current_run_config.json` 明确写出 `not a full-cohort or held-out fit`。

### 5.3 H1–H6 指标定义

| 指标 | 人类审计定义 | 模型对应计算 | 当前状态 |
|---|---|---|---|
| H1 | congruent error rate；同一重建 stimulus 的重复响应不一致 | congruent/internal error；M1-C 另加 observation lapse | C0v2 无一致错误；M1-C 只补观察层 |
| H2 | correct-trial RT(incongruent−congruent)；accuracy(congruent−incongruent) | 同样按 condition 汇总 | C0v2 方向可复现 |
| H3 | 每参与者不一致 trial 按实际 RT 五等分，报告 bin accuracy 和 slope | 模型按 pred RT 五等分；按参与者后聚合 | 不一致 CAF 上升方向部分支持 |
| H4 | 每参与者、每 condition 的 correct trial 按实际 RT 五等分，delta=I−C | 模型同口径；必须使用实际 RT 坐标 | 幅度未完全解决 |
| H5 | correct RT 分布的均值/分位数/偏度/长尾 | C0v2/M1-C trial-level RT summaries | 右尾不足仍未解决 |
| H6 | 每参与者 error−correct RT，congruent/incongruent 分开；主阈值每格≥20 errors | 同样计算；模型一致 error 覆盖不足 | C0v2 无法正式估计 congruent H6；M1-C 门槛仍不足 |

人类冻结目标来自 `artifacts/results/human/signatures/human_signature_audit.md`；C0v2 core 数值来自 `artifacts/results/current/c0v2/audits/h1_h6/`；M1-C 数值来自 `artifacts/results/congruent_only_lapse/02_comparison/model_comparison.csv`。

## 6. Reproducible simulation/evaluation workflow

以下是可复现顺序；本次审计没有执行它们：

1. **数据和素材确认**：确认 `data/vam_data/metadata.csv`、75 个 user CSV、`code/vam/graphics/` 的背景和 bird assets；运行 `code/scripts/audit_all_age_group_data.py` 做字段和年龄组审计。
2. **代表性抽样**：运行 `code/scripts/build_all_age_group_subsets.py --n-trials-per-group 5000 --seed 20260530`；保留生成的 trial manifest 和 subset config。
3. **视觉证据 cache**：使用 `code/scripts/build_representative_extreme_age_vgg_cache.py` 或 `build_full_age_group_vgg_evidence_cache.py`，确认 Stage-1 checkpoint、probe CSV/行数、image reconstruction 和 evidence coverage。此步通常昂贵，不应在论文复核时盲目重跑。
4. **核心 C0v2 replay**：运行 `code/scripts/run_c0v2_causal_commitment_audit.py`；检查 `artifacts/results/current/c0v2/baseline/config/qa.json` 中 crossing、choice-at-commitment、prefix sufficiency、mutation invariance 和 `whole_trajectory_choice_used=false`。
5. **七年龄组诊断**：使用现有 `artifacts/results/current/all_age/model/data/updated_model_trial_level_predictions.csv`；检查 `qa.json` 的 35,000 行、34,999 crossing 和 1 条 censored；不要把该结果称为 held-out fit。
6. **H1–H6**：读取人类 signature tables 和 C0v2 trial-level predictions；逐参与者构造 CAF/H4 delta，再按参与者聚合；横轴使用每个 RT bin 的实际 RT，不使用 bin index 当 RT。
7. **M1-C**：运行 `code/scripts/run_congruent_only_lapse_revision.py` 的等价冻结流程，检查 `00_integrity/implementation_audit.md`、`qa.json` 和 `incongruent_exact_identity_check.csv`；确认 C0v2 内部轨迹和 RT 未被改变。

## 7. Source verification matrix

### Verified from source code

`run_human_signature_audit.py` 的清洗、年龄组和 H1–H6；`make_model_inputs.py` 和 `StimulusRenderer` 的图像重建；`cache_vgg_stage2_features.py`/`build_full_age_group_vgg_evidence_cache.py` 的 VGG layer taps、probe 和标准化；`run_natural_layer_to_time_var_ww_diagnostic.py` 的 evidence normalization 和 schedule；`vgg_wongwang_lim.py` 的 WW 方程、初始值和噪声；`canonical_choice_rt.py` 的因果 commitment；`run_congruent_only_lapse_revision.py::apply_m1c` 的 observation lapse。

### Verified from saved results

人类计数和清洗：`artifacts/results/human/signatures/human_signature_audit.md`, `analysis_config.json`；C0v2 core QA：`artifacts/results/current/c0v2/baseline/config/qa.json`；C0v2 H1–H6：`artifacts/results/current/c0v2/audits/h1_h6/c0v2_h1_h6_metrics.csv`, `c0v2_trajectory_summary.csv`；schedule selection：`artifacts/results/model/r5/schedule/qa.json`, `selected_model_metrics.csv`, `summary.md`；all-age calibration：`artifacts/results/current/all_age/model/qa.json`, `data/shared_timing_metrics.csv`, `data/all_age_group_parameters.csv`；M1-C：`artifacts/results/congruent_only_lapse/FINAL_REPORT.md`, `qa.json`, `02_comparison/model_comparison.csv`, `00_integrity/implementation_audit.md`。

### Described in project documentation only

项目 README 和结果说明把当前工作称为 LIM/VAM 延伸，并把 C0v2 作为固定父模型；这些文件帮助定位结果，但不能替代源码对方程、参数和数据清洗的核验。正式数据集的外部引用信息也只在项目历史说明中出现，未由本审计独立验证。

### Unverified or missing

- Stage-1 VGG checkpoint 的原始训练集、epoch、optimizer、loss、早停规则和是否解冻 convolution 参数。
- 最终论文究竟引用代表性 core C0v2，还是七年龄组 C0v2 diagnostic extension；两者样本范围和时间校准不同。
- 最终 evidence cache 的 probe 行数（代表性默认 2,000、全年龄默认 3,000）及其 checkpoint/hash 是否与论文提交版本完全一致。
- 原始素材版本、Psychopy/PIL 渲染是否逐像素一致，以及是否存在旧的预生成图像路径被用于某个结果包。
- C0v2 全年龄中间组的 schedule、t0 和 threshold 是否全部来自当前 `all_age_group_parameters.csv`，还是另有未提交的候选表。
- M1-C 的混淆矩阵应被视为 nuisance calibration 还是正式观察模型；它不能被写成内部认知错误机制。
- 论文是否需要报告所有 H1–H6 的数值容差；当前人类审计明确写出 numerical pass tolerance 尚未冻结。

## 8. Concise Chinese Methods draft（仅此处使用三个小节标题）

### 2.2.1 Training Data

本研究使用 Lumosity 平台 Lost in Migration 任务的 flanker 行为数据。数据包含 75 名参与者，按年龄分为 20–29、30–39、40–49、50–59、60–69、70–79 和 80–89 岁七组。每条记录包含目标方向、flanker 方向、鸟群布局、目标坐标、反应方向和反应时。人类 H1–H6 审计删除重复记录、缺失或非法方向/布局、非有限反应时和低于 250 ms 的反应，并在参与者内删除绝对反应时偏离中位数至少 10×MAD 的试次；最终保留 3,208,423 条行为试次。模型代表性子集另按模型输入规则保留 RT 0.15–10 s 和有效方向标签，再以每个年龄组 5,000 条按参与者、条件、正确性和反应时分层抽取。原始行为记录中的方向、布局和坐标被用于重建 640×480 鸟群图像，再合成为 RGB 图像并缩放到 128×128；输入使用 ImageNet 均值和标准差标准化。人类行为数据与模型生成的 choice/RT simulation 分开保存和分析。

### 2.2.2 Model Architecture

重建图像首先输入已保存的 VGG16 Stage-1 checkpoint。提取 conv3、conv4、conv5、pooled 和 final 五个层级；conv3/conv4/conv5/pooled 的方向证据由独立的四类 centroid probes 计算，final 层使用分类器 logits。VGG 在证据提取和最终评估阶段保持冻结。每层证据先进行按试次的四方向 gap normalization，再由五个平滑高斯时间权重映射为 80 个、每步 10 ms 的四方向输入。该输入驱动四个相互竞争的 Wong–Wang 神经群体，状态初值为 0.1，使用固定的神经增益、时间常数、连接矩阵和基线电流；C0v2 关闭 accumulator noise，并用固定随机种子产生非决策时间变异。模型在第一个满足阈值、winner margin 和连续两步同一 winner 条件的窗口完成时提交决定；choice 是完成时的 winner，RT 为该时刻乘以 10 ms 后加年龄组非决策时间。未 crossing 的试次作为删失记录，不作为观察 RT。M1-C 是单独的观察层，在一致且已 crossing 的 trial 上以 0.019 的概率随机改变观察回答，并使用固定的非均匀混淆矩阵；它不改变 C0v2 的内部状态、choice 或 RT。

### 2.2.3 Training Framework and Procedure

本研究没有对 VGG、时间证据映射和 Wong–Wang 网络进行联合端到端训练。VGG 表示来自已保存 checkpoint；方向 probes 单独校准；随后在代表性试次上固定视觉证据和 Wong–Wang 参数，搜索时间压缩、晚期平移、时间宽度和非决策时间参数。核心搜索每个年龄组测试 171 个时间 schedule，并要求至少 95% 的试次 crossing；年龄组扩展再在同一批代表性试次上选择共享决定时间尺度，最终为 0.27。选定参数被冻结后，使用 20260530 seed 进行 C0v2 replay 和 H1–H6 诊断；M1-C 使用 10 个固定 seed 进行观察层模拟。H1–H6 分别评估一致错误、congruency effect、incongruent CAF、delta 曲线、正确反应时分布和 error–correct RT 对比。所有当前模型结果均为代表性试次的样本内诊断，仓库没有独立参与者或刺激的最终 held-out 验证。

