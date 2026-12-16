"""Export a CSV and one matched-workload figure per split from a Member 6 report."""

import argparse
import csv
import json
from pathlib import Path

from .evaluate import COMPARISON_METRICS


PANELS = (
    ("false_ai_accusation_rate", "Genuine images flagged", "Lower is better"),
    ("ai_recall", "AI images flagged", "Higher is better"),
    ("selective_error", "Errors among answers", "Lower is better"),
)


def table_rows(result):
    points = sorted([result, *result["additional_points"]], key=lambda p: p["with_abstention"]["review_count"])
    for index, point in enumerate(points):
        actual = point["with_abstention"]
        control = point["random_review"]
        for method in ("forced", "confidence", "random_mean"):
            if method == "forced" and index:
                continue
            data = result["forced_choice"] if method == "forced" else actual
            row = {"method": method, "primary": point is result and method != "forced"}
            row["target"] = point["review_budget"] if method != "forced" else None
            row["seed"] = control["seed"] if method == "random_mean" else None
            row["repeats"] = control["repeats"] if method == "random_mean" else None
            for key in ("t_pass", "t_flag"):
                row[key] = point[key] if method == "confidence" else None
            for key in ("total", "genuine_count", "ai_count", "review_count", "review_rate",
                        "answered", "coverage"):
                row[key] = data[key]
            for key in COMPARISON_METRICS:
                row[key] = control[key]["mean"] if method == "random_mean" else data.get(key)
                for bound in ("p025", "p975"):
                    row[f"{key}_{bound}"] = control[key][bound] if method == "random_mean" else None
            yield row


def plot(rows, split, result, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    blue, gray, orange, ink = "#0068AE", "#617389", "#D65316", "#172D46"
    fig = Figure(figsize=(13.8, 5.4), dpi=135)
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=.055, bottom=.24, top=.71, right=.98, wspace=.27)
    name = {"val": "Exploratory validation", "test": "Internal test", "external": "External"}[split]
    fig.text(.055, .91, "What changes when we send more images to review?",
             fontsize=19, weight="bold", color=ink)
    primary = result["with_abstention"]
    summary = (f"{name}   /   {primary['total']} images   /   "
               f"Primary policy reviewed {primary['review_count']} of {primary['total']} images")
    fig.text(.055, .845, summary, fontsize=11, color=gray)
    confidence = [r for r in rows if r["method"] == "confidence"]
    control = [r for r in rows if r["method"] == "random_mean"]
    baseline = next(r for r in rows if r["method"] == "forced")
    x = [r["review_rate"] for r in confidence]
    right = max(.10, max(x))
    for ax, (key, title, note) in zip(axes, PANELS, strict=True):
        ax.set_title(title, fontsize=12, weight="bold", color=ink, loc="left", pad=21)
        ax.text(0, 1.035, note, transform=ax.transAxes, color=gray, fontsize=9)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=gray, labelsize=9)
        ax.grid(axis="y", color="#E3EAF1")
        ax.set_xlim(-right * .04, right * 1.05)
        ax.set_ylim(-.035, 1.04)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Actual review workload", color=ink, labelpad=8)
        # Missing denominators stay undefined, including when every row is reviewed.
        def series(records, field):
            return [r[field] if r[field] is not None else float("nan") for r in records]

        band = ax.fill_between(x, series(control, key + "_p025"), series(control, key + "_p975"),
                               color="#DCE4EB", label="Random 2.5th–97.5th percentiles")
        rand, = ax.plot(x, series(control, key), "--s", color=gray, ms=4, label="Random mean")
        conf, = ax.plot(x, series(confidence, key), "-o", color=blue, lw=2.3, ms=5, label="Confidence")
        forced = ax.scatter([0], series([baseline], key), marker="D", color=orange, zorder=5,
                            label="Forced choice")
        if baseline[key] is None:
            ax.text(.5, .5, "No eligible examples", transform=ax.transAxes, ha="center", color=gray)
    fig.legend(handles=[conf, rand, band, forced], loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, .025), fontsize=10)
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, result in report["splits"].items():
        if split not in ("val", "test", "external"):
            parser.error("expected a val, test or external comparison")
        rows = list(table_rows(result))
        with (args.output_dir / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        plot(rows, split, result, args.output_dir / f"{split}.png")


if __name__ == "__main__":
    main()
