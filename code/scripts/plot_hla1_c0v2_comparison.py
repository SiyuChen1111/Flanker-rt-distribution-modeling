import argparse, gzip, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.stats import gaussian_kde

OUT=Path('artifacts/results/hla1_c0v2_visual_comparison_202609_v1')
SRC=Path('artifacts/results/hla1_raw_session_validation_20260910_v1/predictions.csv.gz')
plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'figure.dpi':140,'savefig.dpi':220,'svg.fonttype':'none','pdf.fonttype':42})
COL={'Human':'#20252b','C0v2':'#8b9198','HLA1':'#138a8a'}

def save(fig,name):
    for ext in ['png','svg','pdf']: fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)

def dens(x,grid):
    x=np.asarray(x); x=x[np.isfinite(x)]
    if len(x)<2:return np.zeros(len(grid))
    return gaussian_kde(x,bw_method=0.12)(grid)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(SRC,compression='gzip')
    ev=d[d.is_training==False].copy(); ev['Human']=ev.human_rt; ev['C0v2']=ev.pred_rt; ev['HLA1']=ev.candidate_rt
    # architecture
    fig,ax=plt.subplots(figsize=(14,3.2)); ax.axis('off'); ax.set_xlim(0,14); ax.set_ylim(0,3)
    boxes=[(0.3,'刺激图像','#dce8f5'),(2.5,'冻结 VGG\n视觉证据','#dce8f5'),(5.0,'按年龄换算\n证据时间','#dce8f5'),(7.5,'Wong–Wang\n四选一竞争','#dce8f5'),(10.0,'持续越界\n因果承诺','#dce8f5'),(12.1,'选择 + RT','#dce8f5')]
    for x,t,c in boxes:
      ax.add_patch(FancyBboxPatch((x,.9),1.65,1.1,boxstyle='round,pad=.04',fc=c,ec='#4c6a85',lw=1.4)); ax.text(x+.825,1.45,t,ha='center',va='center',fontsize=12)
    for a,b in zip(boxes[:-1],boxes[1:]): ax.add_patch(FancyArrowPatch((a[0]+1.7,1.45),(b[0]-.08,1.45),arrowstyle='-|>',mutation_scale=15,lw=1.5,color='#4c6a85'))
    ax.add_patch(FancyBboxPatch((9.72,2.25),2.0,.45,boxstyle='round,pad=.03',fc='#d9f0e9',ec=COL['HLA1'])); ax.text(10.72,2.48,'HLA1：个人 RT 校准',ha='center',va='center',fontsize=11,color='#08706f')
    ax.add_patch(FancyArrowPatch((10.72,2.25),(11.2,2.02),arrowstyle='-|>',mutation_scale=12,lw=1.2,color=COL['HLA1']))
    ax.text(7,.25,'HLA1 只调整最终时间的个人偏移；视觉证据、竞争方程、选择规则保持 C0v2 不变',ha='center',fontsize=11)
    save(fig,'01_architecture')
    ages=list(ev.age_group.unique()); ages=sorted(ages,key=lambda x:int(str(x).split('-')[0]))
    # RT distributions
    grid=np.linspace(0,2.5,500); fig,axs=plt.subplots(2,4,figsize=(15,7),sharex=True,sharey=True); axs=axs.ravel()
    for i,age in enumerate(ages):
      ax=axs[i]; sub=ev[ev.age_group==age];
      for k in ['Human','C0v2','HLA1']: ax.plot(grid*1000,dens(sub[k],grid),label=k,color=COL[k],lw=2,ls='--' if k=='C0v2' else '-')
      ax.set_title(f'{age}岁（n={sub.user_id.nunique()}）'); ax.grid(alpha=.2)
      ax.text(.98,.92,f'N={len(sub):,}',transform=ax.transAxes,ha='right',fontsize=8)
    axs[0].set_ylabel('密度'); axs[4].set_ylabel('密度'); axs[4].set_xlabel('反应时（ms）'); axs[5].set_xlabel('反应时（ms）'); axs[6].set_xlabel('反应时（ms）'); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper right',frameon=False,fontsize=10)
    fig.suptitle('评估试次的 RT 分布：HLA1 改变时间位置，形状仍由 C0v2 决定',fontsize=15); save(fig,'02_rt_distribution_eval')
    # CAF incongruent
    fig,axs=plt.subplots(2,4,figsize=(15,7),sharey=True); axs=axs.ravel(); qlabels=['最快','较快','中间','较慢','最慢']
    rows=[]
    for i,age in enumerate(ages):
      ax=axs[i]; sub=ev[(ev.age_group==age)&(ev.congruency==1)]
      for k in ['Human','C0v2','HLA1']:
        z=sub[['user_id',k,'model_correct','human_correct']].copy(); z=z.dropna(subset=[k]); z['ok']=z.human_correct if k=='Human' else z.model_correct; ranks=z.groupby('user_id')[k].rank(method='first',pct=True); z['bin']=np.minimum((ranks*5).astype(int),4)
        sm=z.groupby('bin').ok.mean(); ax.plot(np.arange(5)+1,sm.reindex(range(5)).values,'o-',color=COL[k],label=k)
        for b,v in sm.items(): rows.append({'age_group':age,'source':k,'bin':int(b)+1,'accuracy':v,'n':int((z.bin==b).sum())})
      ax.set_title(str(age)); ax.set_xticks(range(1,6),qlabels,rotation=25); ax.grid(alpha=.2)
    axs[0].set_ylabel('准确率'); axs[4].set_ylabel('准确率'); axs[4].set_xlabel('同一参与者内按 RT 分箱（实际 RT）'); axs[5].set_xlabel(''); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper right',frameon=False)
    fig.suptitle('不一致条件 CAF：最快反应的错误倾向',fontsize=15); save(fig,'03_caf_incongruent_eval'); pd.DataFrame(rows).to_csv(OUT/'caf_summary.csv',index=False)
    # fast errors contrast H6
    rows=[]
    for age in ages:
      sub=ev[ev.age_group==age]
      for uid,g in sub.groupby('user_id'):
       for k in ['Human','C0v2','HLA1']:
        ok=g.human_correct if k=='Human' else g.model_correct; a=g.loc[ok==True,k].mean(); e=g.loc[ok==False,k].mean();
        if pd.notna(a) and pd.notna(e): rows.append({'age_group':age,'user_id':uid,'source':k,'error_minus_correct_ms':(e-a)*1000})
    fd=pd.DataFrame(rows); fig,ax=plt.subplots(figsize=(11,5));
    for k in ['Human','C0v2','HLA1']:
      s=fd[fd.source==k].groupby('age_group').error_minus_correct_ms.mean().reindex(ages); ax.plot(ages,s.values,'o-',label=k,color=COL[k],lw=2)
    ax.axhline(0,color='k',lw=1); ax.set_ylabel('错误 RT − 正确 RT（ms）'); ax.set_xlabel('年龄组'); ax.set_title('错误是否更快：负值表示错误更快'); ax.grid(alpha=.2); ax.legend(frameon=False); save(fig,'04_fast_error_h6'); fd.to_csv(OUT/'fast_error_participant.csv',index=False)
    # delta correct
    rows=[]
    for age in ages:
      sub=ev[ev.age_group==age]
      for uid,g in sub.groupby('user_id'):
       for k in ['Human','C0v2','HLA1']:
        ok=g.human_correct if k=='Human' else g.model_correct; c=g[(g.congruency==0)&ok][k].mean(); inc=g[(g.congruency==1)&ok][k].mean()
        if pd.notna(c) and pd.notna(inc): rows.append({'age_group':age,'user_id':uid,'source':k,'delta_ms':(inc-c)*1000})
    dd=pd.DataFrame(rows); fig,ax=plt.subplots(figsize=(11,5));
    for k in ['Human','C0v2','HLA1']:
      s=dd[dd.source==k].groupby('age_group').delta_ms.mean().reindex(ages); ax.plot(ages,s.values,'o-',label=k,color=COL[k],lw=2)
    ax.axhline(0,color='k',lw=1); ax.set_ylabel('不一致 − 一致正确 RT（ms）'); ax.set_xlabel('年龄组'); ax.set_title('正确试次的 congruency RT 差异'); ax.grid(alpha=.2); ax.legend(frameon=False); save(fig,'05_correct_delta'); dd.to_csv(OUT/'delta_participant.csv',index=False)
    # performance
    ps=pd.read_csv('artifacts/results/hla1_raw_session_validation_20260910_v1/age_summary.csv'); fig,ax=plt.subplots(figsize=(10,4.8)); x=np.arange(len(ps)); ax.bar(x-.18,ps.base_rmse*1000,.36,label='C0v2',color=COL['C0v2']); ax.bar(x+.18,ps.candidate_rmse*1000,.36,label='HLA1',color=COL['HLA1']); ax.set_xticks(x,ps.age_group); ax.set_ylabel('RT RMSE（ms）'); ax.set_title('评估试次 RT 误差：HLA1 的收益具有年龄差异'); ax.legend(frameon=False); ax.grid(axis='y',alpha=.2); save(fig,'06_age_rmse')
    report='''# HLA1 与 C0v2 可视化说明\n\n数据为后半段评估试次（17,762 行，75 人）。Human 是真实 RT，C0v2 是先前模型，HLA1 在 C0v2 的最终 RT 上加入训练半段估计的个人校准偏移。选择和竞争轨迹相同，因此 CAF、错误—正确 RT 差异保持不变；主要变化是 RT 分布的位置。40–49 岁组误差上升，说明收益不是普遍的。\n'''
    (OUT/'README.md').write_text(report)
    print('generated',len(list(OUT.glob('*.png'))),'figures')
if __name__=='__main__': main()
