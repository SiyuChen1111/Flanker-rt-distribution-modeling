#!/usr/bin/env python3
"""Create a schematic archive of the serial-dependence mechanisms tested."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

TARGET = "#5b171e"
TARGET_MID = "#8a3f27"
TARGET_LIGHT = "#b9805d"
OUTPUT = "#13245c"
OUTPUT_MID = "#345789"
OUTPUT_LIGHT = "#8ea9c2"
INK = "#202020"
NEUTRAL = "#5c5c5c"


def box(ax, xy, text, color="white", width=.28, height=.20, fontsize=10, edgecolor=NEUTRAL):
    x,y=xy; p=FancyBboxPatch((x,y),width,height,boxstyle="round,pad=.012",facecolor=color,edgecolor=edgecolor,lw=1.1)
    ax.add_patch(p); ax.text(x+width/2,y+height/2,text,ha="center",va="center",fontsize=fontsize,wrap=True)


def arrow(ax, a, b): ax.add_patch(FancyArrowPatch(a,b,arrowstyle="->",mutation_scale=13,lw=1.2,color=NEUTRAL))


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output-dir",type=Path,required=True);a=ap.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"figure.dpi":160,"savefig.dpi":260,"font.family":"DejaVu Sans"})
    fig,ax=plt.subplots(figsize=(15,10));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off")
    ax.text(.5,.965,"Serial-dependence mechanisms tested around the frozen Wong–Wang model",ha="center",fontsize=16,weight="bold")
    ax.text(.5,.925,"All candidates preserve VGG evidence, Wong–Wang recurrence, and sustained-crossing readout",ha="center",fontsize=10,color="#555")
    box(ax,(.06,.84),"VGG visual evidence",width=.19,height=.055,color="white",edgecolor=OUTPUT_MID,fontsize=10);box(ax,(.405,.84),"History module\nprevious output → next input",width=.19,height=.055,color="white",edgecolor=TARGET_MID,fontsize=9);box(ax,(.75,.84),"Wong–Wang\n+ causal readout",width=.19,height=.055,color="white",edgecolor=OUTPUT,fontsize=10)
    arrow(ax,(.25,.867),(.405,.867));arrow(ax,(.595,.867),(.75,.867))
    specs=[
        ("SD1: AR vulnerability", "zₜ₊₁ = ρzₜ + √(1−ρ²)εₜ;  qₜ = Φ(zₜ)\nI′ₜ,k = Iₜ,k[1 − a qₜ gₜ]\n\nThe autonomous latent state q is\nstationary and persistent within a\nsequence.  gₜ is zero before the\nrecovery onset, then ramps to 1.","white"),
        ("SA1: spatial attention", "bₜ ∈ {fast, slow};  σₜ = σ_f +\n(σ_i−σ_f)exp(−r_b τ)\nwₜ(x) = 1 + λ[mₜ(x)−1]\nX′ₜ(x) = wₜ(x)Xₜ(x)\n\nA persistent fast/slow state chooses\nthe focusing rate.  The normalized\nspatial mask changes distractor\nsuppression before the frozen suffix.","white"),
        ("Candidate B: initial state", "bₜ₊₁ = βbₜ + αmₜv(winnerₜ)\ns₀,t = 0.1·1 + bₜ\nv(w) = onehot(w) − ¼·1\n\nThe previous winner biases the\nstarting state of Wong–Wang.\nIt does not change incoming evidence.","white"),
        ("CR1: persistent recovery", "rₜ₊₁ = rₜ with prob. ρ; otherwise\nrₜ₊₁ ~ Bernoulli(p_bad)\ngₜ(τ) = clip[(τ−τ_rec)/5, 0, 1]\nδₜ(τ) = .08 rₜ gₜ(τ) tanh(|I_T−I_F|+.05)\nI′_T = I_T + δₜ;  I′_F = I_F − δₜ\n\nA binary enhancement state helps\ntarget recovery after the fixed onset;\ncongruent trials are unchanged.","white"),
        ("Rank-1: continuous state", "eₜ₊₁ = ρeₜ + (1−ρ)dₜ\ndₜ = .75·model_error\n   + .25·conflict·slow_score\nI′ₜ,T = Iₜ,T − a eₜ|Iₜ,T−Iₜ,F|\nI′ₜ,F = Iₜ,F + a eₜ|Iₜ,T−Iₜ,F|\n\nA scalar vulnerability changes\ncurrent target–flanker competition.","white"),
        ("Rank-2: add direction", "cₜ₊₁ = ρcₜ + (1−ρ)v(winnerₜ)\nI′ₜ,k = Iₜ,k + a_c sₜ cₜ,k\n\nRank-2 = rank-1 + a small\nprevious-choice direction bias.\nIt adds a second interpretable state.","white"),
    ]
    coords=[(.05,.57),(.365,.57),(.68,.57),(.05,.25),(.365,.25),(.68,.25)]
    for (title,text,color),(x,y) in zip(specs,coords):
        box(ax,(x,y),title+"\n\n"+text,color=color,width=.27,height=.25,fontsize=9)
    ax.text(.5,.16,"Interpretation: each mechanism carries information from trial t to t+1, but it enters at a different biological locus.",ha="center",fontsize=10,color="#444")
    ax.text(.5,.125,"starting state  ← Candidate B     |     evidence competition  ← rank-1/rank-2     |     recovery gate  ← SD1/CR1     |     spatial filtering  ← SA1",ha="center",fontsize=9,color="#555")
    fig.savefig(a.output_dir/"serial_dependence_mechanism_map.png",bbox_inches="tight");fig.savefig(a.output_dir/"serial_dependence_mechanism_map.pdf",bbox_inches="tight");fig.savefig(a.output_dir/"serial_dependence_mechanism_map.svg",bbox_inches="tight");plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(12,4.8))
    lags=np.arange(0,6)
    for rho,col in [(0.5,OUTPUT_LIGHT),(0.75,TARGET_MID),(0.9,TARGET)]: axs[0].plot(lags,rho**lags,"o-",color=col,label=f"ρ={rho}")
    axs[0].set(xlabel="Lag (trials)",ylabel="Remaining state fraction",title="How the recurrent state decays");axs[0].legend(frameon=False);axs[0].grid(False)
    base=np.array([.55,.30,.10,.05]);rank=np.array([.50,.35,.10,.05]);direction=np.array([.50,.30,.15,.05]);x=np.arange(4)
    axs[1].bar(x-.18,base,.35,color=OUTPUT_LIGHT,label="Original evidence");axs[1].bar(x+.18,rank,.35,color=TARGET_MID,label="Rank-1: target/flanker shifted");axs[1].set(xticks=x,xticklabels=["T","F","3","4"],xlabel="Four WW channels",ylabel="Relative input",title="Where rank-1 changes evidence");axs[1].legend(frameon=False,fontsize=8);axs[1].grid(False)
    fig.suptitle("State persistence and intervention locus",fontsize=14);fig.tight_layout();fig.savefig(a.output_dir/"serial_dependence_state_effects.png",bbox_inches="tight");fig.savefig(a.output_dir/"serial_dependence_state_effects.pdf",bbox_inches="tight");plt.close(fig)
    (a.output_dir/"README.md").write_text("""# Serial-dependence mechanism schematics

These figures archive the common notation used for the tested mechanisms. All candidates branch from the frozen VGG → Wong–Wang → sustained-crossing pipeline. The formulas describe the implemented intervention loci; amplitudes are bounded and do not replace the Wong–Wang recurrence.

- `serial_dependence_mechanism_map`: state update and intervention location for SD1, SA1, Candidate B, CR1, rank-1, and rank-2.
- `serial_dependence_state_effects`: example recurrent decay and rank-1 evidence intervention.
""",encoding="utf-8")
    print(a.output_dir)

if __name__=="__main__":main()
