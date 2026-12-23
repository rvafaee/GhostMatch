#!/usr/bin/env python3
"""Generate the efficiency comparison (Figure 1).

Phi-2 scoring times are read from naive_timing.json, ghost_timing.json,
and zeroorder_phi2.csv. End-to-end optimizer-step times are read from
end_to_end_step_times.csv.
"""
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"Regular":"#7A7A7A","GREATS":"#D95F4A","GhostMatch":"#168C83",
          "ZeroOrder":"#D9A62E","Naive":"#8E6C8A"}

def scoring_points(path):
    with open(path) as f:
        records=json.load(f)["results"]
    return [(r["N"],1000*r["scoring_time_mean"]) for r in records
            if not r.get("oom") and r["scoring_time_mean"] is not None]

def main():
    naive=scoring_points("naive_timing.json")
    ghost=scoring_points("ghost_timing.json")
    with open("zeroorder_phi2.csv",newline="") as f:
        colm=[(int(r["candidate_pool"]),1000*float(r["scoring_time_s"])) for r in csv.DictReader(f)]
    with open("end_to_end_step_times.csv",newline="") as f:
        measured={(r["model"],r["method"]):float(r["mean_step_time_s"]) for r in csv.DictReader(f)}
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.7))
    ax=axes[0]
    for label,points,color in [("Naive",naive,COLORS["Naive"]),
                              ("GhostMatch",ghost,COLORS["GhostMatch"]),
                              ("CoLM-style ZO",colm,COLORS["ZeroOrder"])]:
        x,y=zip(*points)
        ax.plot(x,y,"o-",color=color,linewidth=2,markersize=5)
        ax.annotate(label,(x[-1],y[-1]),xytext=(8,3),textcoords="offset points",
                    color=color,fontsize=9,weight="bold")
    ax.set_xlabel("Candidate-pool size $b$")
    ax.set_ylabel("Scoring time (ms)")
    ax.set_xlim(0,100)
    ax.set_ylim(0,1550)
    ax.grid(True,color="#E4E7EA",linewidth=0.7)
    ax.set_axisbelow(True)

    ax=axes[1]
    models=["TinyLlama-1.1B","Llama-2-7B"]
    x=np.arange(len(models))
    width=0.28
    for offset,method in zip([-width,0,width],["Regular","GREATS","GhostMatch"]):
        vals=[measured[(m,method)] for m in models]
        bars=ax.bar(x+offset,vals,width=width-0.02,color=COLORS[method],label=method,
                    edgecolor="black" if method=="GhostMatch" else "none",
                    linewidth=1.2 if method=="GhostMatch" else 0)
        for bar,v in zip(bars,vals):
            cx=bar.get_x()+bar.get_width()/2
            ax.text(cx,v+0.028,f"{v:.2f}",ha="center",va="bottom",fontsize=8)
        if method=="GhostMatch":
            for i,v in enumerate(vals):
                reduction=100*(v/measured[(models[i],"GREATS")]-1)
                ax.text(x[i]+offset,v*0.56,f"{reduction:.1f}%",color="white",
                        ha="center",va="center",fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Mean optimizer-step time (s)")
    ax.set_ylim(0,1.70)
    ax.legend(loc="upper left",fontsize=8,frameon=False)
    ax.grid(axis="y",color="#E4E7EA",linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("figure4_efficiency_FINAL.pdf",bbox_inches="tight")
    fig.savefig("figure4_efficiency_FINAL.png",bbox_inches="tight",dpi=250)
    print("Generated efficiency comparison (Figure 1).")

if __name__=="__main__":
    main()
