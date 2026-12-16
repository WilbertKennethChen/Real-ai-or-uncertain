"""Reproducible decision benchmarks. Only val may fit policies. No model training."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import re
from statistics import fmean

from .cost_analysis import scenarios, weighted_cost
from .decision_policy import Thresholds, MIN_SHORT_SIDE
from .evaluate import (apply_policy, budget_thresholds, compare_split, evaluate_holdouts,
                       load_samples, policy_metrics, policy_version, score_source, select_thresholds)
from .policy_optimizer import Infeasible, fit, freeze
from .statistical_analysis import bootstrap, diagnostics, grouped_folds

BUDGETS = [.20, 0, .05, .10, .30, .50]
WEIGHTS = {"equal": [1, 1, .25], "false_flag": [5, 1, .25], "miss": [1, 5, .25]}
NAMES = {"whole": "M3 whole", "patches": "M3 patches", "grid": "M4 grid", "mixture": "M4 grid + native"}


def summarize_policy(rows, verdicts, weights):
    losses = [weighted_cost(d == "flag" and s.row["label"] == 0,
                            d == "pass" and s.row["label"] == 1, d == "review", weights)
              for s, (d, _) in zip(rows, verdicts, strict=True)]
    m = policy_metrics(rows, verdicts)
    # Permute discretionary decisions among eligible images. Preserve every
    # action count and mandatory review, then compute expected cost exactly.
    eligible = [(s.row["label"], d) for s,(d,reason) in zip(rows, verdicts, strict=True)
                if d != "review" or reason == "in_review_band"]
    prevalence = fmean(y for y,_ in eligible) if eligible else 0
    shuffled = weighted_cost((1-prevalence)*sum(d=="flag" for _,d in eligible),
                             prevalence*sum(d=="pass" for _,d in eligible),
                             m["review_count"], weights)
    return dict(cost=sum(losses), shuffled=shuffled, flags=m["false_ai_accusations"], missed=m["ai_passed"],
                recall=m["ai_recall"], reviews=m["review_count"]), losses


def experiment(rows, settings, seed, frozen=None):
    """Validation compares predictions made outside each threshold-fitting fold."""
    weights = settings["weights"]
    if frozen is None:
        fitted = freeze(rows, **settings)
        folds = grouped_folds(rows, seed)
    else:
        fitted = frozen["optimized"]
        folds = [(None, rows)]
    predictions, controls, cuts = {}, {}, []
    for train, held in folds:
        if train is not None:
            if not train or len({s.row["label"] for s in train}) != 2:
                raise Infeasible("a training fold lacks one class")
            opt = fit(train, **settings)
            base = budget_thresholds(train, settings["budget"])
        else:
            opt = Thresholds(fitted["t_pass"], fitted["t_flag"])
            base = Thresholds(frozen["confidence"]["t_pass"], frozen["confidence"]["t_flag"])
        cuts.append(asdict(opt))
        for store, rule in [(predictions, opt), (controls, base)]:
            for s, verdict in zip(held, apply_policy(held, rule), strict=True):
                store[s.row["image_id"]] = verdict

    def evaluate(mapping):
        return summarize_policy(rows, [mapping[s.row["image_id"]] for s in rows], weights)

    optimized, a = evaluate(predictions)
    confidence, b = evaluate(controls)
    delta = [x-y for x, y in zip(a, b, strict=True)]
    return (dict(optimized=optimized, confidence=confidence, delta=fmean(delta),
                 weights=weights, folds=cuts, final=[fitted["t_pass"], fitted["t_flag"]]),
            delta, fitted)


def policy_sweep(report):
    base = report["forced_choice"]
    points = []
    for p in [report, *report["additional_points"]]:
        random = p["random_review"]
        points.append(dict(budget=round(100*p["review_budget"], 9), reviews=random["review_count"],
                           confidence=p["with_abstention"],
                           random={k: random[k]["mean"] for k in ("false_ai_accusations", "ai_passed")}))
    return dict(total=base["total"], baseline=base, points=points)


def compare_method(rows, split, options, saved=None):
    seed, draws = options["seed"], options["draws"]
    budgets = list(dict.fromkeys([options["budget"], *BUDGETS]))
    confidence = select_thresholds(rows, budgets) if saved is None else saved["confidence"]
    if saved is None:
        report, _ = compare_split(rows, confidence, draws, seed)
    else:
        result, _ = evaluate_holdouts({split: rows}, confidence, draws, seed)
        report = result["splits"][split]
        validation_ids = set(saved["validation_ids"])
        if any(s.row["image_id"] in validation_ids for s in rows):
            raise ValueError("image_id shared with val")
        # A small or low-resolution cohort may legitimately have no local crops.
        if saved["whole_only"] and any(s.row["local_logits"] for s in rows):
            raise ValueError("unexpected local views for a whole-image policy")
    policies = dict(confidence=confidence, optimized={}, whole_only=all(not s.row["local_logits"] for s in rows),
                    validation_ids=sorted(s.row["image_id"] for s in rows))
    datasets = {"all": rows, "photos": [s for s in rows if s.row["subtype"].endswith("_photo")],
                "documents": [s for s in rows if not s.row["subtype"].endswith("_photo")]}
    domains = {k: diagnostics(v, split == "val") for k,v in datasets.items() if v}
    experiments, differences = {}, {}
    for key, weights in options["weights"].items():
        settings = dict(weights=weights, budget=options["budget"], min_recall=options["min_recall"],
                        max_fpr=options["max_fpr"])
        if saved is not None and key not in saved["optimized"]:
            experiments[key] = {"unavailable": "No feasible validation policy"}
            continue
        pair = None if saved is None else dict(optimized=saved["optimized"][key], confidence=confidence)
        try:
            result, delta, policy = experiment(rows, settings, seed, pair)
        except Infeasible as exc:
            experiments[key] = {"unavailable": str(exc)}
            continue
        policies["optimized"][key] = policy
        experiments[key] = result
        differences[key] = delta
    intervals = bootstrap(rows, differences, draws, seed)
    return (dict(domains=domains, experiments=experiments, intervals=intervals,
                 groups=len({s.row["group_id"] for s in rows}), calibration=score_source(rows)["calibration_status"]),
            policies, policy_sweep(report))


def build(methods, options, split="val", frozen=None):
    if (split == "val") != (frozen is None) or split not in ("val", "test", "external"):
        raise ValueError("holdouts require frozen policies and validation requires fresh fitting")
    if frozen is not None:
        if frozen["policy_version"] != policy_version(frozen) or options != frozen["options"]:
            raise ValueError("frozen settings or policies changed")
        if set(methods) != set(frozen["methods"]):
            raise ValueError("method list differs from validation")
    if not methods or options["draws"] < 1:
        raise ValueError("provide at least one method and one draw")
    data = dict(schema="framecheck-3", split=split, options=options, methods={})
    policies = dict(options=options, methods={})
    sweep = dict(split=split, methods={})
    cohort = None
    for key, rows in methods.items():
        if not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,47}", key):
            raise ValueError("method names use letters, digits, _ and -")
        identities = {s.row["image_id"]: (s.row["group_id"], s.row["label"], s.row["subtype"],
                                           s.known_out_of_scope, s.short_side is not None and s.short_side < MIN_SHORT_SIDE)
                      for s in rows}
        if (len(identities) != len(rows) or (cohort is not None and cohort != identities)
                or any(s.row["split"] != split for s in rows)):
            raise ValueError("expected identical image cohorts, labels, groups and overrides")
        cohort = identities
        result, policy, summary = compare_method(rows, split, options, frozen and frozen["methods"][key])
        data["methods"][key] = dict(name=NAMES.get(key, key), **result)
        policies["methods"][key] = policy
        sweep["methods"][key] = summary
    policies["policy_version"] = policy_version(policies)
    return data, policies, sweep


def public_payload(data):
    """Keep private frozen policies and source rows out of the browser package."""
    def compact(item):
        if isinstance(item, dict):
            if item.keys() & {"image_id", "group_id", "validation_ids", "validation_group_ids", "local_logits"}:
                raise ValueError("private data in benchmark export")
            return {key: compact(value) for key, value in item.items()}
        if isinstance(item, list):
            return [compact(v) for v in item]
        return round(item, 8) if isinstance(item, float) else item
    return json.dumps(compact(data), separators=(",", ":"), allow_nan=False)


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n", encoding="utf8")


def write_csv(path, rows):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(output, data, policies, sweep):
    output.mkdir(parents=True, exist_ok=False)
    if data["split"] == "val":
        write_json(output / "frozen.json", policies)
    write_json(output / "website_data.json", data)
    write_json(output / "sweep.json", sweep)
    write_csv(output / "costs.csv", scenarios(sweep))
    summary, comparisons = [], []
    for name, method in data["methods"].items():
        for domain, d in method["domains"].items():
            metrics = {k:v for k,v in d.items() if not isinstance(v, (list, dict))}
            low, high = method["intervals"].get("auroc", [None, None]) if domain == "all" else (None, None)
            summary.append(dict(split=data["split"], method=name, domain=domain, **metrics,
                                auroc_low=low, auroc_high=high))
        for key, result in method["experiments"].items():
            ci = method["intervals"].get(key, [None, None])
            comparisons.append(dict(split=data["split"], method=name, scenario=key,
                                    unavailable=result.get("unavailable"), delta_per_image=result.get("delta"),
                                    low=ci[0], high=ci[1],
                                    confidence_cost=result.get("confidence", {}).get("cost"),
                                    optimized_cost=result.get("optimized", {}).get("cost"),
                                    shuffled_actions_cost=result.get("optimized", {}).get("shuffled")))
    write_csv(output / "leaderboard.csv", summary)
    write_csv(output / "comparisons.csv", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--include-team", action="store_true", help="add the four pinned validation methods")
    parser.add_argument("--split", default="val", choices=["val", "test", "external"])
    parser.add_argument("--frozen", type=Path, help="required for holdouts")
    parser.add_argument("--output", type=Path, required=True, help="a fresh directory")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=float, default=.20)
    parser.add_argument("--min-recall", type=float, default=.5)
    parser.add_argument("--max-fpr", type=float, default=1.)
    parser.add_argument("--weights", type=float, nargs=3, metavar=("FLAG", "MISS", "REVIEW"))
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("use a new output directory to protect earlier runs")
        if args.split != "val" and (args.include_team or not args.frozen or not args.scores):
            raise ValueError("holdouts require --scores and --frozen only")
        methods = {}
        if args.include_team or not args.scores:
            from scripts.export_demo import pinned_samples
            methods = pinned_samples()
        for item in args.scores:
            name, sep, path = item.partition("=")
            if not sep or name in methods:
                raise ValueError("expected a unique NAME=PATH")
            methods[name] = load_samples(Path(path), (args.split,))[args.split]
        weights = dict(WEIGHTS)
        if args.weights:
            weights["custom"] = args.weights
        options = dict(draws=args.draws, seed=args.seed, budget=args.budget, min_recall=args.min_recall,
                       max_fpr=args.max_fpr, weights=weights)
        frozen = json.loads(args.frozen.read_text(encoding="utf8")) if args.frozen else None
        if frozen:
            options = frozen["options"]
        data, policies, sweep = build(methods, options, args.split, frozen)
        export(args.output, data, policies, sweep)
        print(f"{len(methods)} methods on {args.split} written to {args.output}")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
