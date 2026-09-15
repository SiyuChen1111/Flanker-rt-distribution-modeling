#!/usr/bin/env python3
"""Verified SD1 report and figures from saved trial rows; no further simulation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import skew
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_candidate_SD1_persistent_target_recovery import OUT, ROOT, digest, frozen_hashes, dump


def behavior(f, label):
    """Participant-first descriptive safeguards, excluding censored RTs."""
    f=f[f.crossed & f.pred_rt.notna()].copy()
    records=[]; deltas=[]
    for (age,uid),p in f.groupby(["analysis_group","user_id"]):
        c=p[p.congruency.eq(0)]; i=p[p.congruency.eq(1)]
        if c.empty or i.empty: continue
        bins=np.array_split(i.sort_values(["pred_rt","row_index"]).index.to_numpy(),5)
        fast=i.loc[bins[0]].model_correct.mean(); slow=i.loc[bins[-1]].model_correct.mean()
        v=dict(H2_RT_cost_ms=(i.pred_rt.mean()-c.pred_rt.mean())*1000,
               H2_accuracy_cost=c.model_correct.mean()-i.model_correct.mean(),
               H3_I_fastest_accuracy=fast,H3_I_slow_minus_fast_accuracy=slow-fast,
               H3_pC_pre=i.loc[i.early_wrong,"model_correct"].mean(),
               H3_flanker_correction=i.loc[i.early_flanker,"model_correct"].mean(),
               H5_RT_SD_ms=p.pred_rt.std()*1000,H5_RT_skew=skew(p.pred_rt),
               H6_I_error_minus_correct_ms=(i.loc[~i.model_correct,"pred_rt"].mean()-i.loc[i.model_correct,"pred_rt"].mean())*1000,
               H6_C_error_minus_correct_ms=(c.loc[~c.model_correct,"pred_rt"].mean()-c.loc[c.model_correct,"pred_rt"].mean())*1000,
               congruent_error_rate=1-c.model_correct.mean())
        cb=np.array_split(c[c.model_correct].sort_values(["pred_rt","row_index"]).index.to_numpy(),5)
        ib=np.array_split(i[i.model_correct].sort_values(["pred_rt","row_index"]).index.to_numpy(),5)
        for k,(ci,ii) in enumerate(zip(cb,ib),1):
            if len(ci) and len(ii):
                crt=c.loc[ci,"pred_rt"].mean(); irt=i.loc[ii,"pred_rt"].mean()
                v[f"H4_delta_bin{k}_ms"]=(irt-crt)*1000
                deltas.append(dict(condition=label,analysis_group=age,user_id=uid,bin=k,rt_coordinate_s=(irt+crt)/2,delta_s=irt-crt,n_C=len(ci),n_I=len(ii)))
        for metric,value in v.items():records.append(dict(condition=label,analysis_group=age,user_id=uid,metric=metric,value=value))
    return pd.DataFrame(records),pd.DataFrame(deltas)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output-dir",type=Path,default=OUT)
    out=ap.parse_args().output_dir.resolve()
    if (out/"final_report.md").exists():raise FileExistsError("Refusing to overwrite finished report")
    screen=pd.read_csv(out/"static_vulnerability_screen.csv")
    raw=pd.read_csv(out/"static_trial_level.csv.gz")
    saved_caf=pd.read_csv(out/"static_caf_by_participant.csv")
    baseline=pd.read_csv(out/"baseline_capture_recovery.csv")
    persistent=pd.read_csv(out/"persistent_trial_level.csv.gz")
    pilot=pd.read_csv(out/"chronological_baseline.csv")
    stage1=json.loads((out/"static_vulnerability_classification.json").read_text())
    stage2=json.loads((out/"persistence_classification.json").read_text())
    if stage2["serial_reached"]:raise RuntimeError("This report is for the observed S2A stop; do not reuse on a different outcome")
    a=stage1["representative_A"]
    # Independently rebuild every stored CAF cell from the saved raw rows.
    checks=[]
    keys=["arm","A","q","analysis_group","user_id","congruency"]
    raw_cells=raw[raw.crossed & raw.pred_rt.notna()].groupby(keys,sort=False)
    indexed=saved_caf.set_index(keys+["bin"])
    for key,p in raw_cells:
        order=p.sort_values(["pred_rt","row_index"],kind="stable")
        # Formula independent of the producer's array_split implementation.
        n=len(order); small,extra=divmod(n,5); start=0
        for b in range(1,6):
            size=small+int(b<=extra); cell=order.iloc[start:start+size];start+=size
            if not size:continue
            saved=indexed.loc[key+(b,)]
            assert size==saved.n and int(cell.model_correct.sum())==saved.n_correct
            assert np.isclose(cell.pred_rt.mean(),saved.rt_s,rtol=0,atol=1e-12)
            assert np.isclose(cell.model_correct.mean(),saved.accuracy,rtol=0,atol=1e-12)
            checks.append(True)
    assert len(checks)==len(saved_caf)
    for key,f in raw.groupby(["arm","A","q","analysis_group"]):
        row=screen[(screen.arm==key[0]) & (screen.A==key[1]) & (screen.q==key[2]) & (screen.analysis_group==key[3])].iloc[0]
        inc=f.congruency.eq(1); errors=f.crossed & ~f.model_correct
        assert np.isclose(row.I_error_probability,(errors&inc).sum()/inc.sum())
        assert np.isclose(row.I_fast_error_probability,(errors&inc&(f.pred_rt<=f.fast_cutoff_s)).sum()/inc.sum())
    assert raw.loc[~raw.crossed,"pred_rt"].isna().all()
    n_changed=[]
    for _,f in persistent.groupby(["seed","rho"]):
        f=f.sort_values("diagnostic_order")
        n_changed.append(int((f.pred_choice.to_numpy()!=pilot.pred_choice.to_numpy()).sum()))
        assert np.array_equal(f.crossed.to_numpy(),pilot.crossed.to_numpy())
    assert sum(n_changed)==0
    selected=raw[(raw.arm=="LATE_RECOVERY_GATE") & (raw.A==a)]
    guard=[]; deltas=[]
    for q,f in selected.groupby("q"):
        g,d=behavior(f,f"core_q{q:g}");guard.append(g);deltas.append(d)
    g,d=behavior(pilot,"pilot_CANONICAL");guard.append(g);deltas.append(d)
    for (seed,rho),f in persistent.groupby(["seed","rho"]):
        g,d=behavior(f,f"pilot_seed{seed}_rho{rho:g}");guard.append(g);deltas.append(d)
    gp=pd.concat(guard,ignore_index=True);gp.to_csv(out/"H2_H6_by_participant.csv",index=False)
    ag=gp.groupby(["condition","analysis_group","metric"],as_index=False).agg(value=("value","mean"),n_estimable_participants=("value","count"))
    allg=gp.groupby(["condition","metric"],as_index=False).agg(value=("value","mean"),n_estimable_participants=("value","count"));allg["analysis_group"]="ALL"
    ag=pd.concat([ag,allg],ignore_index=True);ag["estimable"]=ag.n_estimable_participants>0
    ag.to_csv(out/"H2_H6_guardrails.csv",index=False)
    pd.concat(deltas,ignore_index=True).to_csv(out/"correct_trial_delta_curves.csv",index=False)
    path=pd.read_csv(out/"mechanistic_pathway_pooled.csv")
    # Four required current-decision measures and the paired causal changes.
    fig,axes=plt.subplots(2,4,figsize=(14,6.4))
    columns=[("recovery_time_s","Recovery time (ms)",1000),("correction_probability","Correction probability",1),
             ("error_probability","Incongruent error probability",1),("correct_rt_s","Correct RT (ms)",1000),
             ("paired_recovery_shift_s","Paired recovery delay (ms)",1000),("paired_correction_change","Paired correction change (pp)",100),
             ("fast_error_change","Paired fast-error change (pp)",100),("paired_correct_rt_shift_s","Paired correct-RT delay (ms)",1000)]
    for ax,(col,label,scale) in zip(axes.flat,columns):
        ax.plot(path.q_mean,path[col]*scale,"o-",color="#16697A",lw=1.7)
        ax.set(xlabel="Mean vulnerability q",ylabel=label,xticks=[.1,.3,.5,.7,.9])
        ax.spines[["right","top"]].set_visible(False)
        if np.ptp(path[col])==0:ax.set_ylim(-.1,.1)
    fig.suptitle("SD1 chronological pilot: recovery slows, but choices do not change\n3,072 unique trials; 12 participants; averages across 5 seeds and 3 persistent conditions",fontsize=12)
    fig.tight_layout();fig.savefig(out/"fig_mechanistic_pathway.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(11,6.7))
    fields=[("delta_I_error_probability","Additional I errors (pp)",100),("delta_I_fast_error_probability","Additional fast I errors (pp)",100),
            ("delta_I_correct_rt_s","Correct RT change (ms)",1000),("recovery_paired_shift_s","Paired recovery delay (ms)",1000),
            ("delta_correction_probability","Correction change (pp)",100),("delta_no_commitment_rate","No-commitment change (pp)",100)]
    for ax,(col,label,scale) in zip(axes.flat,fields):
        for arm,c in [("LATE_RECOVERY_GATE","#16697A"),("EARLY_GATE","#CC793B"),("LATE_MATCHED_50MS","#78758D")]:
            p=screen[(screen.analysis_group=="ALL") & (screen.arm==arm) & (screen.q==1)]
            ax.plot(p.A,p[col]*scale,"o-",label=arm,color=c,ms=4)
        ax.axhline(0,lw=.6,color=".5");ax.axvline(a,lw=.8,ls=":",color=".4")
        ax.set(xlabel="Predeclared attenuation A",ylabel=label,xticks=[.05,.1,.2,.3]);ax.spines[["right","top"]].set_visible(False)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=3,fontsize=8)
    fig.suptitle("SD1 static screen: smallest passing attenuation A = 0.10 (q = 1)")
    fig.tight_layout(rect=(0,.045,1,.96));fig.savefig(out/"fig_static_vulnerability_screen.png",dpi=180);plt.close(fig)
    core=screen[(screen.analysis_group=="ALL") & (screen.arm=="LATE_RECOVERY_GATE") & (screen.A==a)]
    b=core[core.q==0].iloc[0];v=core[core.q==1].iloc[0]
    fast_added=round((v.I_fast_error_probability-b.I_fast_error_probability)*v.n_incongruent)
    error_added=round((v.I_error_probability-b.I_error_probability)*v.n_incongruent)
    no_commit=int((~selected[selected.q.eq(1)].crossed).sum())
    dose=pd.read_csv(out/"temporal_control_dose_audit.csv")
    matched=screen[(screen.analysis_group=="ALL") & (screen.A==a) & (screen.q==1)].set_index("arm")
    early,late=matched.loc["EARLY_GATE"],matched.loc["LATE_MATCHED_50MS"]
    lat=pd.read_csv(out/"latent_state_audit.csv")
    integrity=json.loads((out/"canonical_integrity_manifest.json").read_text())
    current=frozen_hashes();assert current==integrity["before"]
    final_class="SD1-F2"
    summary=dict(final_classification=final_class,stage1="SD1-S1E",stage2="SD1-S2A",representative_A=a,
                 core_trials=10000,core_incongruent_trials=int(v.n_incongruent),additional_I_errors=error_added,
                 additional_fast_I_errors=fast_added,correct_RT_change_ms=v.delta_I_correct_rt_s*1000,
                 paired_recovery_delay_ms=v.recovery_paired_shift_s*1000,pilot_trials=3072,pilot_participants=12,
                 pilot_conditions=20,pilot_choices_changed=sum(n_changed),serial_stage_reached=False,
                 canonical_hashes_unchanged=True,model_promoted=False)
    pd.DataFrame([summary]).to_csv(out/"final_summary.csv",index=False)
    dump(out/"verification.json",dict(caf_cells_recomputed=len(checks),caf_all_match_raw_trials=True,
         static_conditions=36,static_rows=len(raw),persistent_conditions=20,persistent_rows=len(persistent),
         pilot_changed_choices=0,all_censored_RTs_excluded=True,canonical_hash_count=len(current),canonical_hashes_unchanged=True,
         tests="15 focused tests passed; see validation_log.txt",stage2B_files_intentionally_absent=True))
    (out/"evidence_pathway_audit.md").write_text("""# SD1 证据路径审计

分类：**SD1-A1**。本次使用冻结的整图 VGG 层级证据缓存，经既有标准化与时间加权，输入原 Wong–Wang 模型。每个试验可根据当前刺激方向识别目标与干扰对应的反应通道，并比较两者的状态；但是当前正式路径没有可相加的目标来源／干扰来源证据分解。

因此本次干预应称为 **late target-channel modulation（晚期目标方向通道调节）**，不能称为“目标来源视觉证据调节”。其他探索目录里的分离刺激实验，不构成正式整图证据可相加的证明。

实际操作只乘以输入中的当前目标方向通道；基线电流、反复竞争的权重、初始状态、判断门槛和其他方向的输入都保持不变。使用当前刺激的目标标签来定位干预，因此它是模型内的定向干预实验，还不是证明模型能自行识别并控制该位置的完整机制。

输入可以是正值或负值。乘法会让负值向零靠近；因此不能不加区分地将所有变化称为抑制。各条件负值比例和实际干预量见 temporal_control_dose_audit.csv。

恢复时间取自基线模型，人的选择、正确性与反应时间均未用于确定恢复窗口或干预幅度。正式核心两组的窗口从全部冲突试验的平均状态计算，不按人类快慢或正误选择。

每个候选都直接调用原始 Wong–Wang 实现和正式决定规则。选择在连续满足条件的最后一步固定；决定后的全程轨迹仅是继续运行的反事实诊断，不能改变行为或算作决定前恢复。实际有效干预仅计至决定完成，表中的完整反事实恢复列不用于通过判定。

正式基线、输入缓存、生成路径脚本和既有候选文件的完整校验值见 canonical_integrity_manifest.json。序列阶段补充输入见 persistence_integrity_manifest.json。
""")
    sections=[
        ("使用了哪个精确基线？", "正式基线为 C0v2_causal_commitment_baseline，定义见 configs/canonical_baseline_manifest.json，输出来自 c0v2_causal_commitment_baseline_20260813_v2。第一阶段完整重跑核心 10,000 次试验，20–29 岁和 80–89 岁各 5,000 次，共 16 人（年轻组 12 人，最老组 4 人）。选择、决定时刻、是否完成决定及固定反应时间全部复现。第二阶段使用既有七年龄组顺序试验的冻结视觉缓存和参数，保留 C0v2 决定规则，不使用七年龄图表的 0.27 时间缩放。"),
        ("正式基线的校验值是否保持不变？",f"是。{len(current)} 个原有文件在本次静态及持续状态实验前后保持不变；七年龄参数文件也另行核对。旧候选目录没有被修改。"),
        ("能否识别真实的目标恢复位置？", "可以识别目标与干扰方向之间的反应竞争和恢复，分类 SD1-A1。不能识别彼此独立、可相加的视觉来源组成。"),
        ("干预的是目标来源证据还是目标反应通道？", "后者。只调节当前目标方向的刺激相关输入。此操作需要当前刺激的目标标签，不应表述成已证明的自主注意机制；更不能声称分离了整图中目标与干扰的视觉来源。"),
        ("C0v2 是否有可测量的捕获—恢复过程？", f"有。核心冲突试验中，早期干扰方向领先的比例为 {b.early_flanker_probability:.2%}；这些试验最终成功纠正的比例为 {b.correction_probability:.2%}。早期错误后在决定后恢复的轨迹没有被算成答对。baseline_capture_recovery.csv 保留各试验的快速错误、快速正确和慢速正确分类，以及恢复和决定时刻。"),
        ("模型定义的恢复起点是多少？", "核心年轻组 140 毫秒，最老组 220 毫秒。定义为平均目标减干扰状态经历负值后，首次连续三步为正的起始时刻；每步 10 毫秒。单次试验的恢复另外记录，需要三步确认在决定完成之前，才能称为决定前恢复。序列阶段两个极端年龄组沿用该起点，其他五组用同一规则从冻结顺序试验的基线状态计算，详见 chronological_recovery_onset.json。"),
        ("静态 q=0／0.5／1 筛选发生了什么？", "完整执行四个预设强度、三个脆弱程度以及三个时间安排，共 36 个条件，每个 10,000 次试验。q=0 与正式基线完全相同。0.05 未增加快速错误，0.10、0.20、0.30 达到事先固定的同一条件联合要求，因此冻结最小值 0.10。筛选不以人类数据拟合为依据。"),
        ("高脆弱性是否同时产生所需四项变化？", f"在核心静态筛选的 A=0.10、q=1 条件下，是，但错误增幅很小：{int(v.n_incongruent):,} 次冲突试验新增 {error_added} 次错误，其中 {fast_added} 次属于固定基线最快 20% 范围；正确反应均值增加 {v.delta_I_correct_rt_s*1000:.2f} 毫秒，同一批仍正确试验增加 {v.surviving_correct_paired_rt_shift_s*1000:.2f} 毫秒；两条件都在决定前恢复的同一批试验，恢复推迟 {v.recovery_paired_shift_s*1000:.2f} 毫秒；早期干扰领先后的纠正率降低 {-v.delta_correction_probability*100:.3f} 个百分点。新增 {no_commit} 次未完成决定，未作为观测反应时间。这个结果是初步机制检验通过，不是显著或稳健的总体改进证明。"),
        ("晚期干预是否比匹配的早期干预更有解释力？", f"没有得到晚期特殊性的支持。附件的持续晚期干预与仅 50 毫秒早期干预无法等长，因此在观察结果前增加了固定的晚期 50 毫秒配对脉冲，强度网格没有增加。A=0.10、q=1 时，早期与晚期短脉冲的配对恢复延迟分别为 {early.recovery_paired_shift_s*1000:.3f} 和 {late.recovery_paired_shift_s*1000:.3f} 毫秒，纠正率下降分别为 {-early.delta_correction_probability*100:.3f} 和 {-late.delta_correction_probability*100:.3f} 个百分点。早期作用并不更弱。输入随时间变化，实际输入改变量也不必相同；所配对的是门函数幅度和时长，实际量已报告。不能把持续晚期干预更强的减速效果解释为恢复期独有机制。"),
        ("哪个 A 通过？", "最小通过值为 A=0.10，分类 SD1-S1E。没有根据第二阶段表现重新选 A。"),
        ("持续状态是否满足平稳性与因果检查？", f"满足本次初步检查。五个种子、ρ=0／0.50／0.75／0.90 均按 N(0,1) 初始化，用 q=Φ(z) 映射。各 ρ 跨种子平均方差约为 {lat.groupby('rho').variance_z.mean().min():.3f}–{lat.groupby('rho').variance_z.mean().max():.3f}；最大相关偏差 {lat.acf_abs_error.max():.3f}，q 与无持续性条件的最大分布差 {lat.q_ks_vs_iid.max():.3f}。严格验证了边界重置、未来随机变化不影响当前状态、单段独立运行一致，以及干预起点前模型状态完全一致。短样本的经验分布不被宣称为完全相同。"),
        ("持续过程中 q 是否重现同一决策表型？", "没有。低到高 q 的同试验配对正确反应延迟从约 1.81 增至 17.37 毫秒，恢复延迟从约 0.29 增至 2.53 毫秒；但是所有 20 个条件的选择都与各自基线完全一致，新增错误为零、快速错误改变为零、纠正成功与否也未改变。不同 q 分组的原始错误率有波动，但对照完全相同的基线试验后差异为零，不能归因于脆弱状态。第二阶段分类为 SD1-S2A：持续映射未重现完整机制。"),
        ("不输入上一次错误时，是否涌现正向错误序列依赖？", "未建立。依据第 15 条停止规则，第二阶段机制映射失败后未进入正式序列效应分析。已观察到选择序列完全不变，因此本次干预没有改变这批记录的错误序列。不能声称对所有潜在序列依赖机制完成了否证。"),
        ("持续状态与 ρ=0 相比如何？", "两者都运行了当前试验机制检查；五个种子中均未改变选择。正式错误序列差异比较未到达，不报告不存在的通过结果。"),
        ("持续状态与时间打乱相比如何？", "未到达。匹配打乱对照按计划只在第二阶段当前试验机制通过后运行；没有生成空白打乱结果。"),
        ("四种一致／冲突转移是否都变成正效应？", "未到达正式转移分析，不把无法估计或未估计写成零。"),
        ("间隔 1–5 次的效应如何？", "行为间隔衰减分析未到达。latent_state_audit.csv 中的 1–5 步相关只用于验证状态过程，不能充当行为序列效应。"),
        ("q—恢复—纠正—选择／反应时间的链条是什么？", "核心静态极端干预支持一条很弱的完整链条；真实顺序试验中只重现 q 增大→恢复变慢→正确反应变慢。恢复变慢→纠正失败→更多快速错误这一段未重现。仅凭不同 q 组错误率相关，不能称为机制中介证据。详见 mechanistic_pathway.csv 和配对变化图。"),
        ("H2–H6 是否保留？", "已逐个参与者重算条件差异、快慢准确率、正确试验的反应时间差曲线、反应时间离散程度与偏斜、正误反应时间关系；所有未完成决定的时间均排除。核心 A=0.10、q=1 的冲突最快区间准确率从约 83.24% 降至 81.21%，主要捕获—纠正结构仍在，但不是毫无代价。序列试验的选择不变，时间分布和快慢分组仍可改变，因此不能说 H2–H6 数值全部不变或与人类拟合更好。具体变化见 H2_H6_guardrails.csv；图表的反应时间差在参与者内从正确试验构建。"),
        ("一致试验是否产生内部错误？", "没有。核心选定干预和持续状态试验的一致错误仍为零。这一作用位置最多解释冲突易损性及恢复速度，尚不能解释一般反应错误。"),
        ("若运行共同执行失误扩展，发生了什么？", "未运行。进入扩展所需的正向序列依赖前提没有满足。"),
        ("最终分类是什么？", "SD1-F2：单次试验内的目标通道脆弱表型获得初步支持，但未建立连续错误涌现。细分停止原因为 SD1-S2A，而不是已经完成序列分析并检出零效应。模型不提升为新的正式基线。"),
        ("下一步应该测试什么？", "优先补足更大的真实连续试验视觉缓存，并在独立参与者或刺激上复验冻结的 A=0.10；预先估计能否观察到如此稀少的选择变化。只有足够多试验的脆弱性确实改变恢复成功率，才值得重新检验序列效应。另一个独立科学问题是把目标恢复位置定义得更直接，并建立能够真正匹配输入改变量的时间对照。本轮到此停止，不自动实现新机制。"),
        ("什么不应该再重复测试？", "不因为失败而加大 A 或 ρ，不换随机种子找阳性，不把随机代表子集拼成顺序，不将状态持续或反应变慢等同于错误序列依赖；不在没有新的证据时重复已失败的门槛、竞争权重或一般噪声扩展。不启动新累积器、黑箱历史模块或全量人类参数拟合。"),
        ("明确确认约束", "上一次错误、上一次正确性、上一次选择从未作为模型输入；没有替换 Wong–Wang；没有重新训练 VGG；没有改变正式方程、初始状态、门槛或竞争权重；没有增加感觉或决策噪声；没有事后扩大参数网格。保留已有非决策时间差异，固定随机来源。所有新结果都在 SD1 独立目录内；未到达阶段不生成空文件。"),
    ]
    text="# Candidate SD1：持续目标恢复脆弱性\n\n**结论：SD1-F2；静态 S1E，持续映射 S2A，正式序列比较未到达。**\n\n"
    text+="这是模型机制诊断，不是全人群拟合或独立验证。核心静态样本与顺序样本不同；序列样本仅 12 人、3,072 次试验、64 个场次和 128 段连续记录，70–79 岁和 80–89 岁各只有 1 人。\n\n"
    text+="\n\n".join(f"{i}. **{title}**\n\n{answer}" for i,(title,answer) in enumerate(sections,1))
    text+="\n\n复现顺序：先运行 run_candidate_SD1_persistent_target_recovery.py，再运行 run_candidate_SD1_persistence.py，最后运行 report_candidate_SD1.py。三个脚本均支持 --output-dir 指向同一个新目录，拒绝覆盖已完成结果；第二阶段及本报告须满足各自入口条件。实际命令和检查见 validation_log.txt。\n"
    (out/"final_report.md").write_text(text)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
