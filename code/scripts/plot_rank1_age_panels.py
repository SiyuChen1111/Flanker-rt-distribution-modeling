#!/usr/bin/env python3
"""Age-group RT distributions and CAF panels for the held-out rank-1 run."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d


AGES = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
BLUE, ORANGE = "#1677b8", "#e69f00"


def density(df, rt, bins):
    vals=[]
    for _,g in df.groupby("user_id", sort=False):
        x=pd.to_numeric(g[rt],errors="coerce").dropna().to_numpy(float)
        if len(x): vals.append(np.histogram(x,bins=bins,density=True)[0])
    y=np.nanmean(vals,axis=0) if vals else np.zeros(len(bins)-1)
    return gaussian_filter1d(y, 1.2), (bins[:-1]+bins[1:])/2


def caf(df, rt, correct, n=5):
    rows=[]
    for _,g in df.groupby("user_id",sort=False):
        g=g[np.isfinite(pd.to_numeric(g[rt],errors="coerce"))].copy()
        if len(g)<n: continue
        order=np.argsort(g[rt].to_numpy(float)); chunks=np.array_split(order,n)
        for b,ix in enumerate(chunks):
            z=g.iloc[ix]; rows.append((b,float(z[rt].median()),float(z[correct].mean())))
    if not rows: return np.full(n,np.nan),np.full(n,np.nan)
    q=pd.DataFrame(rows,columns=["bin","rt","acc"])
    return q.groupby("bin").rt.mean().to_numpy(),q.groupby("bin").acc.mean().to_numpy()


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--result-dir",type=Path,required=True);a=ap.parse_args();root=a.result_dir.resolve()
    h=pd.read_csv(root/"rank1_ordered_trial_level.csv.gz",low_memory=False);m=h[~h.is_training.astype(bool)&h.crossed.astype(bool)].copy()
    bins=np.linspace(0,2.2,70)
    plt.rcParams.update({"figure.dpi":150,"savefig.dpi":280,"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axs=plt.subplots(2,4,figsize=(15,7),sharex=True,sharey=True)
    for j,age in enumerate(AGES):
        ax=axs.flat[j];g=m[m.age_group.astype(str).eq(age)]
        for cong,color in [(0,BLUE),(1,ORANGE)]:
            for source,rt,ls,label in [("human","human_rt","-","Human"),("model","pred_rt","--","Rank-1")]:
                z=g[g.congruency.astype(int).eq(cong)];y,x=density(z,rt,bins)
                ax.plot(x*1000,y,color=color,ls=ls,lw=2,label=f"{'Congruent' if cong==0 else 'Incongruent'} — {label}")
        ax.set_title(age);ax.grid(alpha=.15)
        if j%4==0: ax.set_ylabel("Density")
        if j>=4: ax.set_xlabel("RT (ms)")
    axs.flat[-1].axis("off");handles,labels=axs.flat[0].get_legend_handles_labels();axs.flat[-1].legend(handles,labels,frameon=False,fontsize=8,loc="center")
    fig.suptitle("Held-out RT distributions by age group",fontsize=14);fig.tight_layout();fig.savefig(root/"fig_rank1_rt_by_age.png",bbox_inches="tight");fig.savefig(root/"fig_rank1_rt_by_age.pdf",bbox_inches="tight");plt.close(fig)

    fig,axs=plt.subplots(2,4,figsize=(15,7),sharey=True)
    for j,age in enumerate(AGES):
        ax=axs.flat[j];g=m[m.age_group.astype(str).eq(age)]
        for cong,color in [(0,BLUE),(1,ORANGE)]:
            for source,rt,correct,ls,label in [("human","human_rt","human_correct","-","Human"),("model","pred_rt","model_correct","--","Rank-1")]:
                z=g[g.congruency.astype(int).eq(cong)];x,y=caf(z,rt,correct);ax.plot(x,y,color=color,ls=ls,lw=1.8,marker="o",ms=3,label=f"{'Congruent' if cong==0 else 'Incongruent'} — {label}")
        ax.set_title(age);ax.set_ylim(0,1.03);ax.grid(alpha=.15)
        if j%4==0:ax.set_ylabel("Accuracy")
        if j>=4:ax.set_xlabel("Median RT in bin (s)")
    axs.flat[-1].axis("off");handles,labels=axs.flat[0].get_legend_handles_labels();axs.flat[-1].legend(handles,labels,frameon=False,fontsize=8,loc="center")
    fig.suptitle("Held-out CAF by age group",fontsize=14);fig.tight_layout();fig.savefig(root/"fig_rank1_caf_by_age.png",bbox_inches="tight");fig.savefig(root/"fig_rank1_caf_by_age.pdf",bbox_inches="tight");plt.close(fig)
    print(root/"fig_rank1_rt_by_age.png");print(root/"fig_rank1_caf_by_age.png")

if __name__=="__main__":main()
