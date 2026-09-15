#!/usr/bin/env python3
"""Readable SA1 implementation/results report with raw-audited visualizations."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare_spatial_attention_experiment import OUT,ROOT,dump,sha
from spatial_attention_ww import SpatialAttentionConfig,spatial_gate
from build_full_age_group_vgg_evidence_cache import StimulusRenderer


def illustrate(out):
    cfg=SpatialAttentionConfig(**json.loads((out/'predeclared_protocol.json').read_text())['spatial_config'])
    renderer=StimulusRenderer()
    row=pd.Series(dict(xpos=320,ypos=240,stimulus_layout=0,target_label=2,flanker_label=0))
    image=renderer.render_tensor(row).numpy().transpose(1,2,0)
    image=np.clip(image*np.array([.229,.224,.225])+np.array([.485,.456,.406]),0,1)
    xy=torch.tensor([[320.,240.]])
    broad=spatial_gate(xy,torch.tensor([160.]),32,32,cfg)[0,0].numpy()
    narrow=spatial_gate(xy,torch.tensor([32.]),32,32,cfg)[0,0].numpy()
    fig,axes=plt.subplots(1,4,figsize=(13,3.4))
    axes[0].imshow(image,extent=[0,640,480,0]);axes[0].set_title('Original full stimulus')
    for ax,mask,title in [(axes[1],broad,'Initial spatial weights'),(axes[2],narrow,'Narrow spatial weights')]:
        ax.imshow(image,extent=[0,640,480,0]);ax.imshow(mask,extent=[0,640,480,0],alpha=.7,cmap='magma',vmin=.95,vmax=narrow.max())
        ax.scatter([320],[240],s=30,facecolors='none',edgecolors='cyan');ax.set_title(title)
    for ax in axes[:3]:ax.set(xticks=[],yticks=[])
    for rate,label,color in [(cfg.fast_rate_per_s,'Fast focusing','#0072B2'),(cfg.slow_rate_per_s,'Slow focusing','#D55E00')]:
        axes[3].plot(np.arange(80)*10,cfg.widths(rate),label=label,color=color)
    axes[3].set(xlabel='Within-trial time (ms)',ylabel='Attention width (original pixels)',title='Two fixed focusing speeds')
    axes[3].legend(frameon=False,fontsize=8)
    fig.suptitle('Frozen VGG spatial features → spatial selection → frozen visual suffix → original Wong–Wang',fontsize=11)
    fig.text(.5,.01,'The target position is supplied by task geometry. Its direction never enters the attention controller.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.9]);fig.savefig(out/'fig_spatial_attention_architecture.png',dpi=180);plt.close(fig)
    seq=pd.read_csv(out/'sequence_integration_smoke.csv')
    fig,ax=plt.subplots(figsize=(9,2.5));ax.step(seq.trial,seq.attention_state,where='post',color='#0072B2')
    ax.set(xlabel='Actual trial number',yticks=[0,1],yticklabels=['Fast focusing','Slow focusing'],ylim=(-.15,1.15),title='Autonomous state sequence: integration example, not a serial-effect result')
    fig.tight_layout();fig.savefig(out/'fig_attention_state_example.png',dpi=180);plt.close(fig)


def finish(out):
    folder=out/'core_assessment';gate=json.loads((folder/'mechanism_gate.json').read_text())
    summary=pd.read_csv(folder/'static_profile_summary.csv');comparison=pd.read_csv(folder/'slow_vs_fast_paired_mechanism.csv')
    guards=pd.read_csv(folder/'H2_H6_guardrails.csv');caf=pd.read_csv(folder/'caf_by_participant.csv')
    delta=pd.read_csv(folder/'delta_curves_correct_within_participant.csv')
    source=pd.read_csv(out/'source_spatial_audit/source_sensitivity_summary.csv')
    integrity=json.loads((folder/'integrity_and_completion.json').read_text())
    colors={'human':'#222222','neutral':'#999999','fast':'#0072B2','slow':'#D55E00','fixed':'#009E73'}
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex='col')
    for row,age in enumerate(['young_20_29','older_80_89']):
        for label,color in colors.items():
            c=caf[caf.arm.eq(label)&caf.analysis_group.eq(age)&caf.congruency.eq(1)].groupby('bin')[['rt_s','accuracy']].mean()
            axes[row,0].plot(c.rt_s*1000,c.accuracy,'o-',label=label,color=color,ms=3)
            d=delta[delta.profile.eq(label)&delta.analysis_group.eq(age)].groupby('bin')[['rt_s','delta_s']].mean()
            axes[row,1].plot(d.rt_s*1000,d.delta_s*1000,'o-',label=label,color=color,ms=3)
        axes[row,0].set(ylabel='Incongruent accuracy',title=age,ylim=(0,1.03))
        axes[row,1].set(ylabel='Correct-trial I − C RT (ms)',title=age)
    axes[1,0].set_xlabel('Actual mean RT (ms)');axes[1,1].set_xlabel('Actual mean RT (ms)')
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle(f'Raw-trial audited curves; older group: {integrity["older_participants"]} participants; descriptive subset evaluation')
    fig.tight_layout();fig.savefig(out/'fig_SA1_CAF_delta.png',dpi=180);plt.close(fig)
    p=comparison.iloc[0];s=summary[summary.analysis_group.eq('ALL')].set_index('profile');g=guards[guards.analysis_group.eq('ALL')].set_index('profile')
    strict_fail=[k for k,v in gate['checks'].items() if not v]
    cells=source.set_index(['profile','layer'])
    trace=pd.read_csv(out/'posthoc_error_trace/trace_summary.csv')
    tr=trace[trace.profile.eq('fast')&trace.kind.eq('new_I_error')&trace.analysis_group.eq('ALL')].iloc[0]
    outcomes=[]
    for label in ['human','neutral','fast','slow','fixed','shifted_fast','global_matched_fast']:
        r=g.loc[label]
        outcomes.append(f'| {label} | {100*r.I_error_rate:.2f}% | {1000*r.H2_RT_cost_s:.1f} | {100*r.H3_I_fastest_accuracy:.2f}% | {1000*r.H6_I_error_minus_correct_s:.1f} | {r.H5_RT_skew:.2f} |')
    text=f'''# SA1：持续空间注意架构的实现与检验

## 结论

架构已实现：完整图片进入冻结 VGG，在仍保留空间位置的层上施加逐渐收拢的注意权重，再经过剩余冻结视觉层、原 Wong–Wang 和正式因果决定规则。内部状态可连续多个试验保持收拢较快或较慢。

本次固定方案的机制联合检验：**{"通过" if gate["passed"] else "未通过"}**。没有证明它比 C0v2 更好，没有替换原模型。{"后续持续性验证须按独立场次执行。" if gate["passed"] else "按事先规定停止正式持续性和独立验证阶段；没有事后扩展参数范围或将两个状态倒置以追求通过。"}

## 实际实现

![空间注意架构示意]({out/'fig_spatial_attention_architecture.png'})

- 图片空间权重插在 conv3_3 激活之后；中心使用任务记录中的目标位置，注意控制器不读取方向答案。
- 初始范围 160 像素，最小范围 32 像素；两种收拢速度固定为 16/秒和 4/秒；空间强度固定为 0.05。
- 二状态过程只使用自身上一状态和独立随机来源。在参与者、场次或连续试验中断处重置。
- VGG、原方向读出、标准化、层到时间安排、Wong–Wang 方程、门槛和决定规则均保持原样。
- 每 10 毫秒精确重算非线性视觉证据。只跳过决定完成后的计算；没有插值、时间降采样或替代累积器。
- 仍假设目标位置可作为任务信息获得；尚未实现从未知图片自主定位目标，不能声称已解决这一问题。

## 检查完成情况

- 3,072 张真实刺激的无注意分支，所有视觉特征与原视觉运算逐项一致。与历史证据缓存的归一化最大数值差为 {json.loads((out/'preparation_complete.json').read_text())["max_normalized_evidence_difference"]:.3g}。
- 原始缓存路径的 10,000 次 C0v2 选择、决定时刻、是否决定及 RT 全部复现。
- 从原图片重新计算的无注意分支，10,000 次选择、决定时刻、是否决定及 RT 也全部一致。
- 六种条件共 60,000 次核心模拟；所有决定均通过决定前缀及决定后轨迹篡改检查。
- 64 张刺激、六种条件的完整 80 步计算，与决定后停止计算的选择和时刻全部一致；最大决定前状态误差见 `full_vs_stopped_audit.csv`。
- 64 次真实连续记录完成完整图片到持续状态到选择/RT 的整合检查；删除未来记录或修改人的正误、反应、RT、答案标签，都不改变当前预测。这是程序验证，不是序列效应的效果证据。
- {integrity["raw_CAF_cells_verified"]} 个 CAF 单元逐一与原始试验核对；图的横轴使用真实 RT。delta 先在每名参与者的正确试验中计算，再聚合。80–89 岁只有 {integrity["older_participants"]} 人。
- 原始输入文件哈希全部保持不变。所有新文件保存在本目录，原结果未被覆盖。

## 空间机制发生了什么

在 1,008 张受控完整图片中，分别改变目标和干扰方向，覆盖全部 16 个方向组合、7 种布局、3 个位置和3种间距。没有将单独目标与单独干扰的证据相加。

收窄注意后，conv3 的目标/干扰敏感性比由 {cells.loc[('neutral','conv3'),'target_flanker_sensitivity_ratio']:.3f} 增至 {cells.loc[('narrow','conv3'),'target_flanker_sensitivity_ratio']:.3f}；conv4 也增强了目标的相对区分。这说明空间权重确实改变了中间视觉表示。

但是最终输出的同一比例由 {cells.loc[('neutral','final'),'target_flanker_sensitivity_ratio']:.3f} 变为 {cells.loc[('narrow','final'),'target_flanker_sensitivity_ratio']:.3f}，对干扰方向的绝对敏感性同时增加。最终目标减干扰分数虽改善，却没有通过更保守的“相对来源敏感性与方向优势同时改善”检查。保留这一失败，不将其改写为空间注意已成功抑制干扰。

中心移位和实际特征激活总量匹配两个对照均已运行。后者的实际总量误差已核对，见 `source_spatial_audit/activation_mass_match_audit.csv`。这些结果不能支持将整个效应简单解释为整体增益，但也不能证明末端来源选择已经正确。

## 同一刺激：慢收拢相对快收拢

| 指标 | 慢减快 |
|---|---:|
| 冲突错误概率 | {100*p.I_error_probability_change:+.3f} 个百分点 |
| 快速冲突错误概率（固定无注意快速界限） | {100*p.fast_I_error_probability_change:+.3f} 个百分点 |
| 两种状态均答对的 RT | {1000*p.paired_correct_RT_shift_s:+.2f} ms |
| 两种状态均在决定前恢复的恢复时间 | {1000*p.paired_precommit_recovery_shift_s:+.2f} ms |
| 早期受干扰后成功纠正的概率 | {100*p.correction_probability_change:+.3f} 个百分点 |
| 慢状态新产生的冲突错误 | {int(p.new_I_errors)} 次、{int(p.new_error_participants)} 名参与者 |

这五项必须联合出现预期方向，不能只根据反应速度、总正确率或少量新错误宣称成功。未通过的检查：{', '.join(strict_fail) or '无'}。

作为看到结果后的解释性检查，快收拢相对无注意基线新增 {int(tr.n)} 次冲突错误，其中 {100*tr.choice_is_flanker:.1f}% 选择干扰方向；同一图片的决定平均提前 {-1000*tr.commitment_shift_s:.1f} ms。在新错误发生时，干扰通道输入相对基线同一时刻平均变化 {tr.flanker_mu_change_at_same_time:+.3f}，目标通道变化 {tr.target_mu_change_at_same_time:+.3f}。这一轨迹检查用于解释失败，未用于改参数或替换事先的判断标准。原始逐试验对照见 `posthoc_error_trace/paired_trial_trace.csv.gz`。

## 与同批人类记录的描述性比较

以下仅为原代表性子样本的诊断，未重新拟合，也不是独立测试。错误率、RT 代价、错误减正确 RT 和偏度按试验汇总；最快组正确率先在参与者内分组，再平均。因此部分数值与旧报告中按参与者等权平均的口径不同，不代表基线发生变化。

| 条件 | 冲突错误率 | 冲突 RT 代价（ms） | 最快冲突组正确率 | 冲突错误减正确 RT（ms） | 总 RT 偏度 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(outcomes)}

不能因某一项更接近人类，就忽略其他指标退步。完整年龄分组数据见 `core_assessment/H2_H6_guardrails.csv`。

![原始记录核对后的 CAF 与 delta 曲线]({out/'fig_SA1_CAF_delta.png'})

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
'''
    (out/'final_report.md').write_text(text)
    dump(out/'final_status.json',dict(implementation_complete=True,original_model_preserved=True,
         mechanism_pass=gate['passed'],formal_serial_reached=False,held_out_superiority_established=False,
         promoted_to_baseline=False,raw_trial_count=10000,profiles=6,frozen_inputs_unchanged=True,
         report_sha256=sha(out/'final_report.md'),classification='SA1_MECHANISM_PASS_PENDING_SERIAL' if gate['passed'] else 'SA1_FIXED_MECHANISM_NOT_SUPPORTED'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,default=OUT);ap.add_argument('--illustration-only',action='store_true')
    args=ap.parse_args();out=args.output_dir.resolve();illustrate(out)
    if not args.illustration_only:finish(out)


if __name__=='__main__':main()
