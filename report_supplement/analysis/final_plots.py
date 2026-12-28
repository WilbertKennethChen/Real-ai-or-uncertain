"""Rebuild figures 07 and 08 from aggregate CSVs with Matplotlib."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parents[1]
ink, teal, red, blue = "#16344D", "#08796F", "#B64825", "#3267A0"
plt.rcParams.update({"font.size":10, "text.color":ink, "axes.labelcolor":ink,
                     "xtick.color":ink, "ytick.color":ink, "pdf.fonttype":42})
sets = [("internal", "Internal", teal), ("fresh","External photos",red)]

def read(name, cohort):
    with (root / "evidence" / (name + ".csv")).open(encoding="utf8") as f:
        return [row for row in csv.DictReader(f) if row["cohort"] == cohort]

def panels():
    fig, axes = plt.subplots(1,2,figsize=(9.4,4.35))
    fig.subplots_adjust(left=.085,right=.978,top=.87,bottom=.235,wspace=.26)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.grid(color="#DEE6EA", lw=.75)
        ax.tick_params(length=0,pad=5)
        ax.set_axisbelow(True)
        ax.set_xticks(range(0,101,20))
    return fig,axes

def save(fig,name,handles):
    fig.legend(handles=handles,loc="lower center",ncol=len(handles),frameon=False,
               bbox_to_anchor=(.5,.006),fontsize=9.5)
    for fmt in ("pdf","png"):
        fig.savefig(root/"figures"/(name+"."+fmt),dpi=220)
    plt.close(fig)

fig, axes = panels()
for ax,(key,title,color) in zip(axes,sets):
    rows = read("risk_coverage",key)
    d, = [x for x in read("decisions",key) if x["policy"]=="research"]
    ax.set_title(title,loc="left",fontweight="bold",pad=10,color=ink)
    ax.axhline(100*float(rows[0]["random_expected_risk"]),ls="--",color=ink,lw=1.3)
    ax.plot([100*float(x["coverage"]) for x in rows],[100*float(x["risk"]) for x in rows],
            color=blue,lw=2)
    ax.scatter(100*float(d["coverage"]),100*float(d["selective_error"]),marker="D",
               s=75,facecolor=ink,edgecolor="white",linewidth=1.1,zorder=5)
    ax.set_xlim(0,101)
    ax.set_ylim((-.065,1.72) if key=="internal" else (-2,60))
    ax.set_xlabel("Automatic coverage (%)",labelpad=6)
axes[0].set_ylabel("Errors among automatic decisions (%)",fontsize=9)
save(fig,"07_risk_coverage",[
    Line2D([],[],color=blue,lw=2,label="Ranked by distance from 0.50"),
    Line2D([],[],ls="--",color=ink,label="Random review expectation"),
    Line2D([],[],marker="D",ls="",color=ink,label="Fixed 0.07 / 0.96 policy")])

fig,axes=panels()
for ax,(key,title,color) in zip(axes,sets):
    q, = read("score_quality",key)
    ax.set_title(f"{title}    |    ECE {100*float(q['ece_10']):.2f}%",loc="left",
                 fontweight="bold",pad=10,color=ink)
    ax.plot([0,100],[0,100],ls="--",color=ink,lw=1.3)
    for r in read("reliability",key):
        n = int(r["n"])
        if n:
            ax.scatter(float(r["mean_score"])*100,float(r["observed_ai_fraction"])*100,
                       s=50,facecolor=color if n>=10 else "white",edgecolor=color,
                       linewidth=1.5,zorder=4)
    ax.set(xlim=(-4,104),ylim=(-5,105))
    ax.set_xlabel("Mean AI score in bin (%)",labelpad=6)
axes[0].set_ylabel("Observed AI fraction in bin (%)")
save(fig,"08_reliability",[
    Line2D([],[],ls="--",color=ink,label="Perfect calibration"),
    Line2D([],[],marker="o",ls="",color=ink,label="10 or more images"),
    Line2D([],[],marker="o",ls="",color=ink,mfc="white",label="Fewer than 10 images")])
