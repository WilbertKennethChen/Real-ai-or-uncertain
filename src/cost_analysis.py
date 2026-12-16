"""Export illustrative validation costs from the verified, aggregate FrameCheck study."""

import argparse
import csv
import json
import math
from pathlib import Path


STUDY = Path(__file__).resolve().parents[1] / "demo/study.js"
PRESETS = {
    "equal": (1, 1, 0),
    "false_flag_x5": (5, 1, 0),
    "miss_x5": (1, 5, 0),
    "paid_review": (1, 1, 0.5),
}


def weighted_cost(false_flags, passed_edits, reviews, weights):
    """Charge only automated mistakes plus review workload. Human outcomes are unobserved."""
    totals = (false_flags, passed_edits, reviews)
    if len(weights) != 3 or any(not math.isfinite(x) or x < 0 for x in (*totals, *weights)):
        raise ValueError("Expected three finite nonnegative weights and counts")
    return sum(n * w for n, w in zip(totals, weights, strict=True))


def scenarios(study, presets=PRESETS):
    if "methods" in study:
        methods = study["methods"]
    else:
        # Preserve the order of the original offline replay for existing CSV consumers.
        methods = dict(study["variants"])
        methods = {"whole": methods.pop("whole"), "patches": study, **methods}
    for name, method in methods.items():
        for point in method["points"]:
            for policy in ("confidence", "random", "forced"):
                forced = policy == "forced"
                row = method["baseline"] if forced else point[policy]
                reviews = 0 if forced else point["reviews"]
                fp, fn = row["false_ai_accusations"], row["ai_passed"]
                for scenario, weights in presets.items():
                    yield {
                        "split": study.get("split", "val"), "method": name, "target_pct": point["budget"],
                        "policy": policy, "scenario": scenario, "images": method["total"],
                        "false_flags": fp, "passed_edits": fn, "reviews": reviews,
                        "flag_weight": weights[0], "miss_weight": weights[1], "review_weight": weights[2],
                        "cost": round(weighted_cost(fp, fn, reviews, weights), 9),
                    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, help="Aggregate policy sweep JSON from src.benchmark")
    parser.add_argument("--output", type=Path, default=Path("outputs/validation_costs.csv"))
    parser.add_argument("--weights", type=float, nargs=3, metavar=("FLAG", "MISS", "REVIEW"))
    args = parser.parse_args()
    if args.study:
        study = json.loads(args.study.read_text(encoding="utf8"))
    else:
        study = json.loads(STUDY.read_text(encoding="utf8").split("const study = ")[1].strip().removesuffix(";"))
    try:
        rows = list(scenarios(study, {"custom": args.weights} if args.weights else PRESETS))
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} validation scenarios to {args.output}")
