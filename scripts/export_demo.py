"""Build a standalone, aggregate-only validation replay and score the two demo photos."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from src.decision_policy import Thresholds, decide
from src.evaluate import BASELINE_THRESHOLD, compare_split, image_score, load_samples, select_thresholds

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "095f4fdc3e1fc427c2523544dc08c22ebd9d5dd71acb40d397e3ea15f8dc86c6"
M3 = "da204a1e680f6c9eb5438acde9f66f9f0cf5545a"
M4 = "2a5ae8bd17affac96619ccfb7f59b06b3a56a390"
BUDGETS = [0.20, 0, 0.05, 0.10, 0.30, 0.50]


def demo_photos():
    photos = json.loads((ROOT / "docs/member6/demo_logits.json").read_text())
    if [photo["file"] for photo in photos] != ["moraine.jpg", "moraine-edit.png"]:
        raise ValueError("Unexpected challenge image order")
    for photo in photos:
        asset = ROOT / "demo/assets" / photo["file"]
        if hashlib.sha256(asset.read_bytes()).hexdigest() != photo["sha256"]:
            raise ValueError(f"Re-score the changed demo asset {asset.name}")
    return photos


def evidence(photo):
    def score(logit):
        return image_score({"global_logit": logit, "local_logits": []})[0]

    if len(photo["local_boxes"]) != 9:
        raise ValueError("Expected nine local views")
    crops = []
    for logit, box in zip(photo["local_logits"], photo["local_boxes"], strict=True):
        x, y, right, bottom = box
        if not (0 <= x < right <= 1 and 0 <= y < bottom <= 1):
            raise ValueError("Invalid normalized crop")
        crops.append({"score": score(logit), "box": box})
    return {"global": score(photo["global_logit"]), "patches": crops}


def challenge(point):
    thresholds = Thresholds(point["t_pass"], point["t_flag"])
    results = []
    for photo in demo_photos():
        score, _ = image_score(photo)
        outcome = decide(score, thresholds)
        results.append({
            "score": score, "forced": "flag" if score >= BASELINE_THRESHOLD else "pass",
            "decision": outcome.decision, "reason": outcome.reason,
        })
    return results


def pair_counts(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    counts = {"photos": Counter(), "documents": Counter()}
    for pair in groups.values():
        if len(pair) != 2 or {s["label"] for s in pair} != {0, 1}:
            raise ValueError("Expected one original and one edit per group")
        original, edit = sorted(pair, key=lambda s: s["label"])
        domain = {("genuine_photo", "edited_photo"): "photos",
                  ("genuine_scan", "edited_document"): "documents"}[original["subtype"], edit["subtype"]]
        a, b = original["policy_score"], edit["policy_score"]
        counts[domain]["tie" if a == b else "edited" if b > a else "original"] += 1
        counts[domain]["same"] += original["forced_choice"] == edit["forced_choice"]
    return counts


def build(report, rows):
    if not report.get("exploratory") or set(report["splits"]) != {"val"}:
        raise ValueError("Only the exploratory validation report is supported")
    val = report["splits"]["val"]
    if (val["forced_choice"]["total"] != 116 or val["random_review"]["repeats"] != 1000
            or val["random_review"]["seed"] != 42 or len({r["image_id"] for r in rows}) != 116):
        raise ValueError("Expected 116 unique validation images and 1,000 draws with seed 42")
    if (val["source"]["model_version"] != CHECKPOINT or val["source"]["calibration_status"] != "uncalibrated"
            or report["baseline_threshold"] != BASELINE_THRESHOLD or val["review_budget"] != 0.2):
        raise ValueError("Expected the original uncalibrated 20% demonstration policy")
    if len(rows) != val["forced_choice"]["total"] or any(
        row["split"] != "val" or row["policy_version"] != report["policy"]["policy_version"]
        or row["model_version"] != CHECKPOINT for row in rows
    ):
        raise ValueError("Validation decisions do not match the report")
    return summarize(val, rows, include_demo=True)


def summarize(val, rows, include_demo=False):
    counts = pair_counts(rows)
    if sum(c["tie"] for c in counts.values()) != val["paired_diagnostics"]["equal"]:
        raise ValueError("Pair counts differ from the report")
    metrics = ("false_ai_accusations", "ai_flagged", "ai_passed", "errors", "selective_error")
    points = []
    for point in sorted([val, *val["additional_points"]], key=lambda p: p["review_budget"]):
        actual, control = point["with_abstention"], point["random_review"]
        if actual["review_count"] != control["review_count"]:
            raise ValueError("Unmatched review workload")
        points.append({
            "budget": round(point["review_budget"] * 100), "reviews": actual["review_count"],
            "pass": point["t_pass"], "flag": point["t_flag"],
            "confidence": {k: actual[k] for k in metrics},
            "random": {k: control[k]["mean"] for k in metrics},
            "range": [control["selective_error"][k] for k in ("p025", "p975")],
            **({"demo": challenge(point)} if include_demo else {}),
        })
    base = val["forced_choice"]
    return {
        "total": base["total"], "genuine": base["genuine_count"], "edited": base["ai_count"],
        "seed": val["random_review"]["seed"], "repeats": val["random_review"]["repeats"],
        "baseline": {k: base[k] for k in metrics}, "pairs": counts, "points": points,
    }


def pinned(commit, path):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT).decode("utf8")


def identities(rows):
    return {r["image_id"]: (r["split"], r["group_id"], r["subtype"], r["label"]) for r in rows}


def validate_comparison(methods):
    """Check every threshold, workload, error rate and matched control against M3."""
    reference = csv.DictReader(pinned(M3, "docs/member3/comparison/review_budgets.csv").splitlines())
    expected = {(r["method"], float(r["target"])): r for r in reference}
    for name, method in methods.items():
        for point in method["points"]:
            target = point["budget"] / 100
            row = expected.pop((name, target))
            values = {
                "reviews": point["reviews"], "answers": method["total"] - point["reviews"],
                "t_pass": point["pass"], "t_flag": point["flag"],
                "confidence_errors": point["confidence"]["errors"],
                "confidence_error_rate": point["confidence"]["selective_error"],
                "random_errors_mean": point["random"]["errors"],
                "random_error_rate": point["random"]["selective_error"],
                "random_rate_p025": point["range"][0], "random_rate_p975": point["range"][1],
            }
            for key, value in values.items():
                if not math.isclose(value, float(row[key]), abs_tol=1e-12, rel_tol=0):
                    raise ValueError(f"{name} {target} differs from published {key}")
    if expected:
        raise ValueError("Missing published comparison rows")
    primary = csv.DictReader(pinned(M3, "docs/member3/comparison/primary.csv").splitlines())
    for row in primary:
        method = methods[row["method"]]
        primary_point = next(p for p in method["points"] if p["budget"] == 20)
        pairs = method["pairs"].values()
        values = {
            "confidence_false_flags": primary_point["confidence"]["false_ai_accusations"],
            "confidence_edits_passed": primary_point["confidence"]["ai_passed"],
            "genuine_flagged": method["baseline"]["false_ai_accusations"],
            "edits_flagged": method["baseline"]["ai_flagged"],
            "raw_logit_ties": sum(group["tie"] for group in pairs),
            "same_verdict": sum(group["same"] for group in pairs),
        }
        for key, value in values.items():
            if value != int(row[key]):
                raise ValueError(f"{row['method']} differs from published {key}")


def pinned_samples():
    original = [json.loads(line) for line in pinned(M3, "docs/member3/results/scores.jsonl").splitlines()]
    # M3 also recorded a separate single-view inference for this checkpoint.
    whole = [{**r, "global_logit": r["global_only_logit"], "local_logits": []} for r in original]
    for row in whole:
        for key in ("image_logit", "local_boxes_original", "patch_count"):
            row.pop(key)
    methods = {}
    for name in ("whole", "patches", "grid", "mixture"):
        if name in ("whole", "patches"):
            rows = whole if name == "whole" else original
        else:
            source = pinned(M4, f"docs/member4/results/{name}.jsonl")
            rows = [json.loads(line) for line in source.splitlines()]
        if (len(rows) != 116 or any(r["split"] != "val" for r in rows)
                or identities(rows) != identities(original)):
            raise ValueError(f"Unmatched validation cohort for {name}")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "val.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
            samples = load_samples(path, ("val",))["val"]
        methods[name] = samples
    return methods


def build_study(results=None):
    methods = {}
    inputs = pinned_samples()
    original = [s.row for s in inputs["patches"]]
    for name, samples in inputs.items():
        policy = select_thresholds(samples, BUDGETS)
        val, decisions = compare_split(samples, policy, 1000, 42)
        methods[name] = summarize(val, decisions, include_demo=name == "patches")
    validate_comparison(methods)
    data = methods.pop("patches")
    if results:
        report = json.loads((results / "report.json").read_text(encoding="utf8"))
        rows = [json.loads(r) for r in (results / "decisions.jsonl").read_text(encoding="utf8").splitlines()]
        if identities(rows) != identities(original) or build(report, rows) != data:
            raise ValueError("Local M3 patch replay differs from pinned validation results")
    return {**data, "variants": methods, "evidence": [evidence(p) for p in demo_photos()]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", help="Optional local M3 report to cross-check")
    parser.add_argument("--benchmark", type=Path, help="Validation website_data.json for Benchmark Lab")
    args = parser.parse_args()
    data = build_study(args.results)
    if args.benchmark:
        lab = json.loads(args.benchmark.read_text(encoding="utf8"))
        if lab.get("schema") != "framecheck-3" or lab.get("split") != "val":
            parser.error("bundle only validation benchmark exports")
        from src.benchmark import public_payload
        (ROOT / "demo/benchmark-data.js").write_text(
            "const benchmarkData = " + public_payload(lab) + ";\n", encoding="utf8")
    (ROOT / "demo/study.js").write_text(
        "// Generated by python -m scripts.export_demo\nconst study = " +
        json.dumps(data, allow_nan=False, indent=2) + ";\n", encoding="utf8"
    )
