from pathlib import Path
import pandas as pd, matplotlib.pyplot as plt
p=Path('artifacts/results/candidate_M3_all_age_validation_20260910/summary.csv'); out=Path('artifacts/results/candidate_M3_exgaussian_nondecision_20260910')
d=pd.read_csv(p); ages=list(d.age_group.unique()); colors={'C0v2':'#8b9198','M3':'#c46a2b'}
fig,axs=plt.subplots(1,3,figsize=(14,4.5))
for prof in ['C0v2','M3']:
 z=d[d.profile==prof].set_index('age_group'); aa=list(z.index)
 axs[0].plot(aa,z['rt_rmse']*1000,'o-',label=prof,color=colors[prof]); axs[1].plot(aa,z['skew'],'o-',label=prof,color=colors[prof]); axs[2].plot(aa,z['I_correct_error_gap']*1000,'o-',label=prof,color=colors[prof])
axs[0].set_title('RT 分布误差'); axs[0].set_ylabel('RMSE（ms）'); axs[1].set_title('RT 偏度'); axs[1].axhline(0,color='k',lw=.8); axs[2].set_title('错误 − 正确 RT'); axs[2].set_ylabel('差值（ms）'); axs[2].axhline(0,color='k',lw=.8)
for ax in axs: ax.grid(alpha=.2); ax.set_xlabel('年龄组'); ax.tick_params(axis='x',rotation=35)
axs[0].legend(frameon=False); fig.suptitle('M3：右偏非决策时间候选（全年龄诊断）',fontsize=14); fig.tight_layout(); fig.savefig(out/'fig_M3_rt_shape_summary.png',dpi=220,bbox_inches='tight'); fig.savefig(out/'fig_M3_rt_shape_summary.pdf',bbox_inches='tight'); print('ok')
