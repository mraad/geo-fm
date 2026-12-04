"""Build report figures from saved inner validation and outer test results."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parent
colors = ["#b35324","#187c76","#43649c"]
names = ["South","Middle","North"]
fig, ax = plt.subplots(figsize=(7.4,2.8),layout="constrained")
ax.set(xlim=(0,3),ylim=(0,3))
for i,labels in enumerate([["Test","Fit","Validate"],["Test","Validate","Fit"],["Score","Fit","Fit"]]):
  for j,label in enumerate(labels):
    ax.add_patch(Rectangle((j,2-i),1,1,fc=colors[j],ec="white",lw=3,alpha=.88))
    ax.text(j+.5,2.5-i,label,ha="center",va="center",color="white",weight="bold")
ax.set_xticks([.5,1.5,2.5],names);ax.xaxis.tick_top()
ax.set_yticks([2.5,1.5,.5],["Inner fit 1","Inner fit 2","Outer evaluation"])
ax.tick_params(length=0)
for spine in ax.spines.values(): spine.set_visible(False)
fig.savefig(root/"nested-split.png",dpi=160);plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(8,3.1),layout="constrained")
for ax,case in zip(axs,["ecuador_binary","chicago_binary"]):
  for f,name in enumerate(names):
    rec=json.loads((root/"inner"/f"{case}_s0-outer{f}.json").read_text())
    curve=np.array(rec["log_loss_by_percent"])
    ax.plot(np.arange(101),curve,color=colors[f],label=name)
    k=round(rec["weight"]*100);ax.scatter(k,curve[k],color=colors[f],s=23,zorder=3)
  ax.axvline(90,color="0.35",ls=":",lw=1)
  ax.set(title=case.split("_")[0].title(),xlabel="Local logistic weight (%)")
  ax.grid(axis="y",alpha=.2)
axs[0].set_ylabel("Inner validation log loss")
axs[1].legend(title="Outer test region",fontsize=8)
fig.savefig(root/"validation.png",dpi=160);plt.close(fig)

scores=pd.read_csv(root/"scores.csv")
fig,axs=plt.subplots(1,2,figsize=(8,2.8),layout="constrained")
for ax,case in zip(axs,["ecuador_binary","chicago_binary"]):
  rows=scores[scores.case==case].set_index("region").loc[names+["Pooled"]]
  ax.barh(rows.index,rows.delta_fixed,color=colors+["#454545"])
  ax.invert_yaxis();ax.axvline(0,color="black",lw=.8);ax.grid(axis="x",alpha=.2)
  ax.set(title=case.split("_")[0].title(),xlabel="Learned minus fixed log loss")
fig.savefig(root/"outer-loss.png",dpi=160);plt.close(fig)
