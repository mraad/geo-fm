"""Plot region-level errors and the correction applied at each location."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
data=pd.read_csv(root/"scores.csv")
fig,axes=plt.subplots(1,2,figsize=(8.4,3.4),layout="constrained",sharey=True)
for ax,(scheme,title) in zip(axes,[("external","Grid folds"),("contiguous","Contiguous regions")]):
  g=data[(data.scheme==scheme)&(data.fold!="Pooled")]
  x=np.arange(len(g))
  for key,offset,label,color in [("gwr",-.22,"ArcPy GWR","#737373"),("frozen",0,"Frozen","#197376"),("prediction",.22,"Corrected","#ac572e")]:
    ax.bar(x+offset,g[key]/1000,.22,label=label,color=color)
  ax.set_xticks(x,g.fold if scheme=="external" else ["South","Middle","North"])
  ax.set_title(title);ax.grid(axis="y",alpha=.2)
axes[0].set_ylabel("Mean absolute error ($1,000)")
axes[1].legend(fontsize=8)
fig.savefig(root/"fold-errors.png",dpi=160)
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(7.4,3.5),layout="constrained")
for ax,(scheme,title) in zip(axes,[("external","Grid folds"),("contiguous","Contiguous regions")]):
  case="california_continuous_s0.csv"
  xy=pd.read_csv(root.parent/(scheme+"-tabdpt")/"cases"/case)
  d=xy.merge(pd.read_csv(root/scheme/case)[["row","fold","adjustment"]],on=["row","fold"],validate="one_to_one")
  dots=ax.scatter(d.x,d.y,c=d.adjustment/1000,s=2,linewidths=0,cmap="RdBu_r",vmin=-100,vmax=100)
  ax.set_aspect("equal");ax.set_axis_off();ax.set_title(title)
fig.colorbar(dots,ax=list(axes),shrink=.72,label="Adjustment ($1,000)",extend="both")
fig.savefig(root/"adjustments.png",dpi=160)
