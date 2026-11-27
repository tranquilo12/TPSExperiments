import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
s=json.loads((root/"summary.json").read_text())
fig,(a,b)=plt.subplots(2,1,figsize=(7.0,5.3),gridspec_kw={"height_ratios":[.85,1.65]})
fig.set_facecolor("#ffffff")
auto,policy="#356a9d","#b4562a"
for i,(key,color) in enumerate([("automatic",auto),("policy",policy)]):
    rate=s[key]["pooled_tps"]
    a.barh(i,rate,height=.48,color=color)
    a.text(rate+.6,i,f"{rate:.2f}",ha="left",va="center",color="#17212b",fontsize=12,weight="bold")
a.set_yticks([0,1],["macOS automatic","60% policy"])
a.set_xlim(0,max(s[k]["pooled_tps"] for k in ["automatic","policy"])*1.15)
a.invert_yaxis()
a.set_xlabel("Output tokens per second")
a.set_title("Sustained throughput",loc="left",fontsize=13,weight="bold")

for folder,block,label,color in [(root,1,"macOS automatic",auto),(root/"prearmed",5,"60% policy",policy)]:
    phase=json.loads((folder/"blocks.json").read_text())
    start=next(r["t_start_mono"] for r in phase if r["block"]==block and r["phase"]=="settle")
    end=next(r["t_end_mono"] for r in phase if r["block"]==block and r["phase"]=="measured")
    data=[json.loads(line) for line in (folder/"fan.jsonl").read_text().splitlines()]
    data=[r for r in data if "fans" in r and start-2.1 <= r["t"] <= end]
    t=[(r["t"]-start)/60 for r in data]
    y=[100*np.mean([f["actual_rpm"]/f["max_rpm"] for f in r["fans"]]) for r in data]
    b.plot(t,y,color=color,linewidth=2,label=label)
b.axhline(60,ls=":",color="#666666",lw=.9,zorder=0)
b.set_ylim(-4,105)
b.set_xlim(left=0)
b.set_yticks([0,30,60,90,100])
b.set_ylabel("Fan speed (% of maximum)")
b.set_xlabel("Minutes from first request")
b.set_title("Fan speed after an idle start",loc="left",fontsize=13,weight="bold")
b.legend(frameon=False,ncol=2,loc="lower right",fontsize=9)
for ax in [a,b]:
    for side in ["top","right","left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#9fa9b0")
    ax.tick_params(length=0,pad=6,labelcolor="#37444c")
    ax.set_axisbelow(True)
a.grid(axis="x",color="#e8eced")
b.grid(axis="y",color="#e8eced")
fig.tight_layout(h_pad=1.5,pad=1.15)
fig.savefig(root/"fan-benchmark.png",dpi=165)
