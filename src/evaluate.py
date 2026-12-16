"""Freeze a policy on val and evaluate canonical scores.jsonl on test and external."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from statistics import fmean

from .metrics import binary_metrics, breakdown
from .decision_policy import Decision, Thresholds, decide, is_probability
from .scores import SUBTYPES, aggregate_image_logit, validate_score_dict, write_scores_jsonl


HOLDOUT_SPLITS = ("test", "external")
SPLITS = ("train", "val", *HOLDOUT_SPLITS)
DECISIONS = ("pass", "review", "flag", "error")
BASELINE_THRESHOLD = 0.50


@dataclass(frozen=True)
class Sample:
    row: dict
    score: float
    calibration_status: str
    short_side: int | None
    known_out_of_scope: bool


def image_score(row: dict) -> tuple[float, str]:
    status = row.get("calibration_status", "uncalibrated")
    if status not in ("calibrated", "uncalibrated"):
        raise ValueError("invalid calibration_status")
    if "score_calibrated" in row:
        if "calibration_status" not in row:
            raise ValueError("score_calibrated requires calibration_status")
        score = row["score_calibrated"]
    elif status == "calibrated":
        raise ValueError("calibrated scores require score_calibrated")
    elif "manipulation_score" in row:
        score = row["manipulation_score"]
    else:
        logit = aggregate_image_logit(row["global_logit"], row["local_logits"])
        exponential = math.exp(-abs(logit))
        score = (1 if logit >= 0 else exponential) / (1 + exponential)
    if not is_probability(score):
        raise ValueError("the selected score must be a number in [0, 1]")
    return float(score), status


def load_dimensions(path: Path) -> dict[str, tuple[int, int]]:
    dimensions = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"image_id", "width", "height"}.issubset(reader.fieldnames or ()):
            raise ValueError("manifest requires image_id, width, and height")
        for row in reader:
            image_id = row["image_id"]
            if not image_id or image_id in dimensions:
                raise ValueError(f"manifest line {reader.line_num}: missing or duplicate image_id")
            # Excluded rows can lack dimensions. A scored image needs both.
            dimensions[image_id] = (int(row["width"] or 0), int(row["height"] or 0))
    return dimensions


def load_samples(
    path: Path, splits: tuple[str, ...], manifest: Path | None = None
) -> dict[str, list[Sample]]:
    samples: dict[str, list[Sample]] = {split: [] for split in splits}
    dimensions = load_dimensions(manifest) if manifest else None
    image_ids = set()
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("split") not in SPLITS:
                    raise ValueError("expected a score object with a canonical split")
                split = row["split"]
                if split not in samples:
                    continue
                validate_score_dict(row)
                if type(row["label"]) is not int or row["subtype"] not in SUBTYPES:
                    raise ValueError("expected an integer label and a canonical subtype")
                if row["label"] != int(not row["subtype"].startswith("genuine_")):
                    raise ValueError("label and subtype disagree")
                image_id = row["image_id"]
                if image_id in image_ids:
                    raise ValueError(f"duplicate image_id {image_id!r}")
                image_ids.add(image_id)
                if dimensions is not None:
                    if image_id not in dimensions:
                        raise ValueError(f"manifest has no dimensions for {image_id!r}")
                    size = dimensions[image_id]
                else:
                    size = (row.get("width"), row.get("height"))
                short_side = None
                if size != (None, None):
                    if any(type(side) is not int or side <= 0 for side in size):
                        raise ValueError("width and height must both be positive integers")
                    short_side = min(size)
                out_of_scope = row.get("known_out_of_scope", False)
                if type(row.get("flat_map", False)) is not bool:
                    raise ValueError("flat_map must be a boolean")
                if type(out_of_scope) is not bool:
                    raise ValueError("known_out_of_scope must be a boolean")
                score, status = image_score(row)
                samples[split].append(Sample(row, score, status, short_side, out_of_scope))
            except (ValueError, OverflowError) as error:
                raise ValueError(f"{path}, line {line_number}: {error}") from error

    for split, rows in samples.items():
        if not rows:
            raise ValueError(f"no scores found for {split}")
    return samples


def score_source(samples: list[Sample]) -> dict:
    fields = ("run_id", "model_version", "manifest_version")
    sources = {tuple(sample.row[key] for key in fields) for sample in samples}
    statuses = {sample.calibration_status for sample in samples}
    if len(sources) != 1 or len(statuses) != 1:
        raise ValueError("use one scoring run and calibration status per split")
    source = {**dict(zip(fields, sources.pop())), "calibration_status": statuses.pop()}
    for field in ("aggregation_rule", "calibrator_a", "calibrator_b"):
        value = samples[0].row.get(field)
        if any(s.row.get(field) != value for s in samples):
            raise ValueError(f"inconsistent {field} within split")
        if value is not None:
            source[field] = value
    return source


def group_ids(samples: list[Sample]) -> set[str]:
    return {sample.row["group_id"] for sample in samples}


def check_group_overlap(samples: dict[str, list[Sample]], policy: dict) -> list[str]:
    groups = {}
    if "validation_group_ids" in policy:
        validation_groups = policy["validation_group_ids"]
        if not isinstance(validation_groups, list) or not validation_groups or any(
            not isinstance(group, str) or not group.strip() for group in validation_groups
        ):
            raise ValueError("frozen policy has invalid validation_group_ids")
        groups["val"] = set(validation_groups)
    groups.update((split, group_ids(rows)) for split, rows in samples.items())
    for first, second in combinations(groups, 2):
        if overlap := groups[first] & groups[second]:
            raise ValueError(f"group_id {min(overlap)!r} occurs in both {first} and {second}")
    return list(groups)


def verdict_metrics(fp: int, tp: int, fn: int, genuine: int, ai: int, answered: int) -> dict:
    return {
        "false_ai_accusations": fp,
        "false_ai_accusation_rate": fp / genuine if genuine else None,
        "ai_flagged": tp,
        "ai_recall": tp / ai if ai else None,
        "ai_passed": fn,
        "ai_pass_rate": fn / ai if ai else None,
        "errors": fp + fn,
        "selective_error": (fp + fn) / answered if answered else None,
    }


def count_metrics(labels_and_decisions: list[tuple[int, Decision]]) -> dict:
    counts = {label: dict.fromkeys(DECISIONS, 0) for label in ("genuine", "ai")}
    for label, decision in labels_and_decisions:
        counts["ai" if label == 1 else "genuine"][decision] += 1
    genuine, ai = counts["genuine"], counts["ai"]
    genuine_count, ai_count = sum(genuine.values()), sum(ai.values())
    review_count = genuine["review"] + ai["review"]
    answered = genuine["pass"] + genuine["flag"] + ai["pass"] + ai["flag"]
    return {
        "total": len(labels_and_decisions),
        "genuine_count": genuine_count,
        "ai_count": ai_count,
        "counts_by_true_label": counts,
        **verdict_metrics(genuine["flag"], ai["flag"], ai["pass"], genuine_count, ai_count, answered),
        "review_count": review_count,
        "review_rate": review_count / len(labels_and_decisions),
        "answered": answered,
        "coverage": answered / len(labels_and_decisions),
    }


def apply_policy(samples: list[Sample], thresholds: Thresholds) -> list[tuple[Decision, str]]:
    verdicts = []
    for sample in samples:
        result = decide(
            sample.score,
            thresholds,
            short_side=sample.short_side,
            known_out_of_scope=sample.known_out_of_scope,
            flat_map=sample.row.get("flat_map", False),
        )
        verdicts.append((result.decision, result.reason))
    return verdicts


def policy_metrics(samples: list[Sample], verdicts: list[tuple[Decision, str]]) -> dict:
    return count_metrics([
        (sample.row["label"], decision)
        for sample, (decision, _) in zip(samples, verdicts, strict=True)
    ])


def conservative_thresholds(samples: list[Sample]) -> Thresholds:
    candidates = []
    for lower in range(10):
        for upper in range(10, 21):
            thresholds = Thresholds(lower / 20, upper / 20)
            metrics = policy_metrics(samples, apply_policy(samples, thresholds))
            ai = metrics["counts_by_true_label"]["ai"]
            rank = (
                metrics["false_ai_accusations"], -ai["flag"], ai["pass"],
                metrics["review_count"], lower, -upper,
            )
            candidates.append((rank, thresholds))
    return min(candidates, key=lambda candidate: candidate[0])[1]


# The smallest legal band preserves the baseline verdict even at exactly 0.5.
NO_BAND = Thresholds(math.nextafter(BASELINE_THRESHOLD, 0), BASELINE_THRESHOLD)


def budget_thresholds(samples: list[Sample], budget: float) -> Thresholds:
    """Choose the nearest achievable workload, with fewer reviews on ties."""
    if not is_probability(budget):
        raise ValueError("review budget must be in [0, 1]")
    # Apply the real overrides before allocating discretionary reviews.
    eligible = [s for s, (d, _) in zip(samples, apply_policy(samples, NO_BAND), strict=True)
                if d != "review"]
    mandatory = len(samples) - len(eligible)
    # Group equal margins (including e.g. 0.4 and 0.6) before cutting.
    margins = Counter(round(abs(s.score - BASELINE_THRESHOLD), 15) for s in eligible)
    distances = sorted(margins)
    target = budget * len(samples)
    count = best_count = mandatory
    best = NO_BAND
    for i, distance in enumerate(distances):
        if distance == 0.5:  # Inclusive pass/flag boundaries cannot defer 0 or 1.
            break
        count += margins[distance]
        if abs(count - target) < abs(best_count - target):
            next_distance = distances[i + 1] if i + 1 < len(distances) else 0.5
            radius = (distance + next_distance) / 2
            best = Thresholds(BASELINE_THRESHOLD - radius, BASELINE_THRESHOLD + radius)
            best_count = count
    return best


def select_thresholds(samples: list[Sample], budgets: list[float] | None = None) -> dict:
    if any(s.row["split"] != "val" for s in samples):
        raise ValueError("threshold selection requires val rows only")
    if {sample.row["label"] for sample in samples} != {0, 1}:
        raise ValueError("val must contain both genuine and AI images")
    source = score_source(samples)
    if budgets and len(set(budgets)) != len(budgets):
        raise ValueError("duplicate review budget")
    thresholds = budget_thresholds(samples, budgets[0]) if budgets else conservative_thresholds(samples)
    frozen = {
        **asdict(thresholds),
        "selected_on": "val",
        "source": source,
        "validation_group_ids": sorted(group_ids(samples)),
        "validation_metrics": policy_metrics(samples, apply_policy(samples, thresholds)),
    }
    if budgets:
        frozen["review_budget"] = budgets[0]
        frozen["additional_points"] = [
            {"review_budget": b, **asdict(budget_thresholds(samples, b))} for b in budgets[1:]
        ]
    return {"policy_version": policy_version(frozen), **frozen}


def policy_version(settings: dict) -> str:
    data = {k: v for k, v in settings.items() if k != "policy_version"}
    fingerprint = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]
    return f"policy_v1.0_{fingerprint}"


COMPARISON_METRICS = (
    "false_ai_accusations", "false_ai_accusation_rate", "ai_flagged", "ai_recall",
    "ai_passed", "ai_pass_rate", "errors", "selective_error", "review_effectiveness",
)


def summarize(values: list[float]) -> dict:
    """Empirical randomization range, not a confidence interval for generalization."""
    if not values:
        return {"mean": None, "p025": None, "p975": None}
    values.sort()
    return {
        "mean": fmean(values),
        "p025": values[math.ceil(0.025 * len(values)) - 1],
        "p975": values[math.ceil(0.975 * len(values)) - 1],
    }


def matched_review(rows: list[Sample], verdicts: list[tuple[Decision, str]],
                   repeats: int, seed: int) -> tuple[dict, dict]:
    if repeats < 1:
        raise ValueError("random repeats must be positive")
    # Canonical order makes the same seed reproducible after shuffling JSONL rows.
    eligible = []
    ordered = sorted(zip(rows, verdicts, strict=True), key=lambda pair: pair[0].row["image_id"])
    for sample, (decision, reason) in ordered:
        if decision != "review" or reason == "in_review_band":
            eligible.append((sample.row["label"], sample.score >= BASELINE_THRESHOLD))
    mandatory = len(rows) - len(eligible)
    actual = policy_metrics(rows, verdicts)
    actual["review_reasons"] = dict(Counter(r for d, r in verdicts if d == "review"))
    k = actual["review_count"] - mandatory
    # Four baseline cells are sufficient. Sampling positions preserves equal
    # probability per image even when many images share a cell or score.
    cells = Counter(eligible)
    fp, tp, fn = cells[0, True], cells[1, True], cells[1, False]
    actual["review_effectiveness"] = (fp + fn - actual["errors"]) / k if k else None
    random_summary = {
        "mandatory_count": mandatory, "discretionary_count": k,
        "review_count": actual["review_count"], "repeats": repeats, "seed": seed,
    }
    draws = {key: [] for key in COMPARISON_METRICS}
    rng = random.Random(seed)
    for _ in range(repeats):
        deferred = Counter(rng.sample(eligible, k))
        draw = verdict_metrics(
            fp - deferred[0, True], tp - deferred[1, True], fn - deferred[1, False],
            actual["genuine_count"], actual["ai_count"], actual["answered"],
        )
        draw["review_effectiveness"] = (fp + fn - draw["errors"]) / k if k else None
        for key, value in draw.items():
            if value is not None:
                draws[key].append(value)
    random_summary.update({key: summarize(values) for key, values in draws.items()})
    return actual, random_summary


def paired_diagnostics(rows: list[Sample]) -> dict:
    groups = defaultdict(list)
    for sample in rows:
        groups[sample.row["group_id"]].append(sample)
    counts = dict.fromkeys(("pairs", "edited_higher", "genuine_higher", "equal", "same_verdict"), 0)
    for group in groups.values():
        if len(group) != 2 or {s.row["label"] for s in group} != {0, 1}:
            continue
        genuine, edited = sorted(group, key=lambda s: s.row["label"])
        if not edited.row["subtype"].startswith("edited_"):
            continue
        counts["pairs"] += 1
        if edited.score == genuine.score:
            counts["equal"] += 1
        elif edited.score > genuine.score:
            counts["edited_higher"] += 1
        else:
            counts["genuine_higher"] += 1
        counts["same_verdict"] += (edited.score >= BASELINE_THRESHOLD) == (genuine.score >= BASELINE_THRESHOLD)
    return counts


def compare_split(rows: list[Sample], policy: dict, repeats: int, seed: int) -> tuple[dict, list[dict]]:
    source = score_source(rows)
    for field in ("model_version", "calibration_status", "aggregation_rule", "calibrator_a", "calibrator_b"):
        if source.get(field) != policy["source"].get(field):
            raise ValueError(f"{rows[0].row['split']} {field} differs from the frozen validation policy")
    baseline = ["flag" if row.score >= BASELINE_THRESHOLD else "pass" for row in rows]
    result = {
        "source": source,
        "forced_choice": count_metrics([(s.row["label"], d) for s, d in zip(rows, baseline, strict=True)]),
        "binary": binary_metrics(rows),
        "paired_diagnostics": paired_diagnostics(rows),
        "additional_points": [],
    }
    decisions = []
    for index, point in enumerate([policy, *policy.get("additional_points", [])]):
        thresholds = Thresholds(point["t_pass"], point["t_flag"])
        if not thresholds.t_pass < BASELINE_THRESHOLD <= thresholds.t_flag:
            raise ValueError("review thresholds must preserve the 0.50 binary verdict")
        verdicts = apply_policy(rows, thresholds)
        actual, random_summary = matched_review(rows, verdicts, repeats, seed)
        comparison = {
            "review_budget": point.get("review_budget"), **asdict(thresholds),
            "with_abstention": actual, "random_review": random_summary,
        }
        if index:
            result["additional_points"].append(comparison)
            continue
        result.update(comparison)
        result["by_group"] = breakdown(rows, verdicts)
        for sample, binary, (decision, reason) in zip(rows, baseline, verdicts, strict=True):
            decisions.append({
                **sample.row, "policy_version": policy["policy_version"],
                "decision": decision, "reason": reason, "policy_score": sample.score,
                "forced_choice": binary,
            })
    return result, decisions


def report_header(policy: dict) -> dict:
    return {
        "policy": {key: value for key, value in policy.items() if key != "validation_group_ids"},
        "baseline_threshold": BASELINE_THRESHOLD,
    }


def evaluate_holdouts(samples: dict[str, list[Sample]], policy: dict,
                      repeats: int = 1000, seed: int = 42) -> tuple[dict, list[dict]]:
    if not samples or not samples.keys() <= set(HOLDOUT_SPLITS):
        raise ValueError("expected test and/or external only")
    version = policy["policy_version"]
    if policy["selected_on"] != "val" or not isinstance(version, str) or not version.strip():
        raise ValueError("expected a frozen policy selected on val")
    if ("review_budget" in policy or "validation_group_ids" in policy) and version != policy_version(policy):
        raise ValueError("frozen policy changed after selection")
    checked_splits = check_group_overlap(samples, policy)
    splits = {}
    decision_rows = []
    for split, rows in samples.items():
        if not rows or any(sample.row["split"] != split for sample in rows):
            raise ValueError(f"expected only {split} rows")
        splits[split], decisions = compare_split(rows, policy, repeats, seed)
        decision_rows.extend(decisions)
    return {
        **report_header(policy),
        "group_overlap_checked_splits": checked_splits,
        "splits": splits,
    }, decision_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select", help="select thresholds using only val and save a new policy")
    select.add_argument("--review-budget", nargs="+", type=float, metavar="FRACTION",
                        help="primary target followed by optional additional targets in [0,1]")
    evaluate = commands.add_parser("evaluate", help="apply a frozen policy to test and/or external")
    evaluate.add_argument("--split", choices=HOLDOUT_SPLITS, help="default: require both holdouts")
    for command in (select, evaluate):
        command.add_argument("scores", type=Path)
        command.add_argument("--policy", type=Path, required=True)
        command.add_argument("--manifest", type=Path, help="optional CSV with image_id, width and height")
        command.add_argument("--report", type=Path, help="comparison JSON (exploratory for select)")
        command.add_argument("--decisions", type=Path, help="primary decisions as JSONL")
        command.add_argument("--random-repeats", type=int, default=1000)
        command.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        if args.random_repeats < 1:
            raise ValueError("random repeats must be positive")
        inputs = {path.resolve() for path in (args.scores, args.policy, args.manifest) if path}
        outputs = [path.resolve() for path in (args.report, args.decisions) if path]
        if inputs.intersection(outputs) or len(outputs) != len(set(outputs)):
            raise ValueError("report and decisions must each use a separate output path")
        if args.command == "select":
            rows = load_samples(args.scores, ("val",), args.manifest)["val"]
            policy = select_thresholds(rows, args.review_budget)
            args.policy.parent.mkdir(parents=True, exist_ok=True)
            with args.policy.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(policy, indent=2, allow_nan=False) + "\n")
            if not args.report and not args.decisions:
                return
            result, decisions = compare_split(rows, policy, args.random_repeats, args.seed)
            report = {**report_header(policy), "exploratory": True, "splits": {"val": result}}
        else:
            policy = json.loads(args.policy.read_text(encoding="utf-8"))
            if not isinstance(policy, dict) or not isinstance(policy.get("source"), dict):
                raise ValueError("expected a frozen policy JSON object with score source metadata")
            splits = (args.split,) if args.split else HOLDOUT_SPLITS
            report, decisions = evaluate_holdouts(
                load_samples(args.scores, splits, args.manifest), policy, args.random_repeats, args.seed
            )
        payload = json.dumps(report, indent=2, allow_nan=False)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
        if args.decisions:
            write_scores_jsonl(decisions, args.decisions)
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
