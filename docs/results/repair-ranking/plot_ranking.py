"""Render the paired ranking contrasts from results.json. Requires Matplotlib."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


folder = Path(__file__).resolve().parent
data = json.loads((folder/"results.json").read_text())
labels = ["Flow variation vs boundary", "Flow distance vs boundary",
          "Flow distance vs visible edge", "Flow variation vs boundary",
          "Visible edge vs boundary"]
fig, ax = plt.subplots(figsize=(10.6,5.05))
fig.subplots_adjust(left=0.32,right=0.965,top=0.78,bottom=0.17)
ink = "#172638"
fig.text(0.025,0.91,"Ranking repairs at 80% retention",size=18,weight="bold",color=ink)
fig.text(0.025,0.85,"Mean RGB8 RMS error of the first rule minus the second. Positive values favor the second rule.",
         size=11,color=ink)
ax.set_axisbelow(True)
ax.grid(axis="x",color="#E3E6EA")
ax.axvline(0,color=ink,linewidth=1)
ax.axhline(1.25,color="#CAD1D9",linewidth=1)
for name,label,yoff,color,marker in (("DTD","DTD",0.14,"#036860","o"),
                                      ("Pet","Pet",-0.14,"#A43E19","s")):
    a,b,c = [data[k][name] for k in ("selective_risk","boundary_control","flow_risk")]
    mean = [-a["control_minus_flow"][2],*c["proxy_minus_control"],*b["centered_control_minus_seam"]]
    ci = np.column_stack((-np.array(a["ci_lower_upper"])[::-1,2],c["ci_lower_upper"],b["ci_lower_upper"]))
    y = np.array([4,3,2,0.5,-0.5])+yoff
    ax.errorbar(mean,y,xerr=np.abs(ci-mean),fmt=marker,ms=6,color=color,capsize=3,lw=1.7,label=label)
ax.set_yticks([4,3,2,0.5,-0.5],labels,size=10.5)
ax.set(xlim=(-0.6,5.1),ylim=(-1,4.8))
ax.set_xticks(np.arange(6))
ax.tick_params(length=0,pad=9,colors=ink)
for spine in ax.spines.values():
    spine.set_visible(False)
for y,label in ((4.55,"FULL PATCH"),(1.03,"CENTERED CORE")):
    ax.text(-0.455,y,label,transform=ax.get_yaxis_transform(),color=ink,fontsize=9,weight="bold")
ax.legend(loc="upper right",ncol=2,frameon=False,bbox_to_anchor=(1.01,1.065),columnspacing=1)
fig.text(0.025,0.035,"Paired photo bootstrap intervals, adjusted within each study. Fixed fits and masks; previously examined photos.",
         fontsize=9.5,color="#45566A")
fig.savefig(folder/"ranking.png",dpi=150)
