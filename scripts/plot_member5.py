"""Render the validation figure from aggregate tables. Requires Matplotlib only."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


def render(folder):
    def read(name):
        with (folder / name).open(encoding="utf-8") as file:
            return list(csv.DictReader(file))

    ink, muted, rule = "#122B40", "#455E70", "#D6E1E7"
    teal, rust, blue = "#00786C", "#B04823", "#275CAD"
    plt.rcParams.update({"font.size": 12, "text.color": ink, "xtick.color": muted,
                         "ytick.color": muted, "axes.labelcolor": muted,
                         "axes.spines.top": False, "axes.spines.left": False,
                         "axes.spines.right": False, "axes.edgecolor": rule})
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(.048, .93, "MEMBER 5     /     PAIRED VALIDATION", weight="bold", color=teal)
    fig.text(.954, .93, "MOBILENETV3-SMALL     •     58 ORIGINAL–EDIT PAIRS",
             ha="right", weight="bold", color=teal)
    fig.text(.046, .842, "More patches raised the false-positive rate", fontsize=32, weight="bold")
    fig.text(.048, .79, "The same local crop won on both images in 36 of 58 pairs. "
             "All 36 winning crops were pixel-identical.", fontsize=17)

    left = fig.add_axes([.093, .323, .36, .294])
    right = fig.add_axes([.683, .323, .26, .294])
    fig.text(.048, .691, "Genuine images classified as AI", fontsize=18, weight="bold")
    fig.text(.54, .691, "Predicted score vs. observed edit rate", fontsize=18, weight="bold")
    for ax, axis in ((left, "y"), (right, "x")):
        ax.grid(axis=axis, color=rule, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=8)
    data = read("patch_sensitivity.csv")
    for subtype, name, color, marker in [
        ("genuine_photo", "Photos", teal, "o"), ("genuine_scan", "Scans", rust, "s")
    ]:
        group = [r for r in data if r["subtype"] == subtype]
        x = [int(r["patches"]) for r in group]
        y = [float(r["expected_binary_rate"]) for r in group]
        left.plot(x, y, color=color, lw=3, marker=marker, ms=7, mfc="white", mew=2,
                  label=f"{name}  (n = {group[0]['images']})")
        for j in (0, -1):
            left.annotate(f"{y[j]:.1%}", (x[j], y[j]), xytext=(0, 11 if marker == "s" else -22),
                          textcoords="offset points", ha="center", weight="bold", color=color,
                          bbox=dict(facecolor="white", edgecolor="none", pad=.7))
    left.set(xlim=(-.45, 9.45), ylim=(.55, 1.044), xticks=range(10),
             yticks=[.6, .7, .8, .9, 1], xlabel="Local patches included alongside the global view")
    left.yaxis.set_major_formatter(PercentFormatter(1, 0))
    left.xaxis.labelpad = 10
    left.legend(loc="lower left", bbox_to_anchor=(-.01, .994), ncol=2, frameon=False,
                borderaxespad=0, handlelength=1.7)

    bins = [r for r in read("reliability.csv") if int(r["count"]) and r["method"] != "prevalence_oof"]
    positions = [4.3, 3.3, 2.3, 1, 0]
    right.set(xlim=(.425, .659), ylim=(-.52, 4.88), xticks=[.45, .50, .55, .60, .65])
    right.xaxis.set_major_formatter(PercentFormatter(1, 0))
    right.set_yticks(positions, labels=[""] * len(bins))
    right.axhline(1.65, color=rule)
    for y, r in zip(positions, bins, strict=True):
        label = "Raw" if r["method"] == "raw" else "Platt"
        right.text(-.20, y, f"{label}    {r['lower']}–{r['upper']}", transform=right.get_yaxis_transform(),
                   ha="right", va="center", color=ink)
        right.text(-.04, y, f"n={r['count']}", transform=right.get_yaxis_transform(),
                   ha="right", va="center", color=muted, fontsize=11)
        mean, actual = float(r["mean_score"]), float(r["observed_fraction"])
        right.plot([mean, actual], [y, y], color="#AABECC", lw=3)
        right.plot(mean, y, "o", ms=13, mfc="white", mec=blue, mew=2.2)
        right.plot(actual, y, "o", ms=6.5, color=ink)
    right.legend([Line2D([], [], marker="o", ls="", ms=12, mfc="white", mec=blue, mew=2),
                  Line2D([], [], marker="o", ls="", ms=7, color=ink)],
                 ["Mean score", "Observed edits"], loc="lower left", bbox_to_anchor=(-.06, .994),
                 borderaxespad=0, frameon=False, ncol=2, columnspacing=1, handletextpad=.3)
    right.set_xlabel("Score bins with at least one validation image", labelpad=10)
    fig.text(.048, .183, "At 0.50, each point averages every subset of that size\n"
             "on the same 57 genuine images with a nine-patch grid.", color=muted, linespacing=1.45)
    fig.text(.54, .183, "Platt scaling used five folds grouped by original image.\n"
             "The fitted scores clustered near the 50% edit rate.", color=muted, linespacing=1.45)
    fig.add_artist(Line2D([.048, .954], [.144, .144], color=rule, lw=1.4))
    scores = {r["method"]: float(r["brier"]) for r in read("comparison.csv")}
    fig.text(.048, .074, "Brier score   /   lower is better", fontsize=15, weight="bold")
    for x, method, label in [(.39, "maximum", "Raw"), (.565, "maximum_platt_oof", "Platt"),
                             (.74, "prevalence_oof", "Constant 0.50")]:
        fig.text(x, .074, f"{label}   {scores[method]:.6f}", color=ink, fontsize=15)
    fig.savefig(folder / "validation.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("outputs/member5/results"))
    render(parser.parse_args().results)
