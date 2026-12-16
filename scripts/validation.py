"""Reproduce the four paired validation comparisons without Git or private images."""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

from src.calibrate import sigmoid
from src.evaluate import compare_split, load_samples, select_thresholds

DOCS = Path(__file__).resolve().parents[1] / "docs"
BUDGETS = [.20, 0, .05, .10, .30, .50]


def compare():
    reference = load_samples(DOCS / "member3/results/scores.jsonl", ("val",))["val"]
    with (DOCS / "member4/results/validation_areas.csv").open(encoding="utf-8-sig") as f:
        areas = {r["image_id"]: r for r in csv.DictReader(f)}
    if len(areas) != 116 or len({r["group_id"] for r in areas.values()}) != 58:
        raise ValueError("Unexpected validation cohort")
    whole = [replace(s, score=sigmoid(s.row["global_only_logit"]),
                     row=dict(s.row, aggregation_rule="global_only")) for s in reference]
    methods = {"whole": whole, "patches": reference}
    for name in ("grid", "mixture"):
        methods[name] = load_samples(DOCS / f"member4/results/{name}.jsonl", ("val",))["val"]
    results = {}
    for name, samples in methods.items():
        if {s.row["image_id"] for s in samples} != areas.keys():
            raise ValueError("Validation populations differ")
        for sample in samples:
            area = areas[sample.row["image_id"]]
            if any(sample.row[k] != area[k] for k in ("group_id", "subtype")):
                raise ValueError("Prediction metadata mismatch")
            sample.row["area_bucket"] = area["area_bucket"]
        policy = select_thresholds(samples, BUDGETS)
        results[name], _ = compare_split(samples, policy, 1000, 42)
    return {"split": "val", "exploratory": True, "methods": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/validation.json"))
    args = parser.parse_args()
    report = compare()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Method       Balanced acc.  AUROC    F1     Reviews  Errors  Random mean")
    for name, row in report["methods"].items():
        m, v = row["binary"], row["with_abstention"]
        print(f"{name:12} {m['balanced_accuracy']:12.2%}   {m['auroc']:.3f}  "
              f"{m['macro_f1']:.3f}  {v['review_count']:7} {v['errors']:7}  "
              f"{row['random_review']['errors']['mean']:11.3f}")
