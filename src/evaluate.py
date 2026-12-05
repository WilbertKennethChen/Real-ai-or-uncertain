"""Freeze a policy on val and evaluate canonical scores.jsonl on test and external."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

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


def score_source(samples: list[Sample]) -> dict[str, str]:
    fields = ("run_id", "model_version", "manifest_version")
    sources = {tuple(sample.row[key] for key in fields) for sample in samples}
    statuses = {sample.calibration_status for sample in samples}
    if len(sources) != 1 or len(statuses) != 1:
        raise ValueError("use one scoring run and calibration status per split")
    return {**dict(zip(fields, sources.pop())), "calibration_status": statuses.pop()}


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
    groups.update((split, group_ids(samples[split])) for split in HOLDOUT_SPLITS)
    for first, second in combinations(groups, 2):
        if overlap := groups[first] & groups[second]:
            raise ValueError(f"group_id {min(overlap)!r} occurs in both {first} and {second}")
    return list(groups)


def count_metrics(labels_and_decisions: list[tuple[int, Decision]]) -> dict:
    counts = {label: dict.fromkeys(DECISIONS, 0) for label in ("genuine", "ai")}
    for label, decision in labels_and_decisions:
        counts["ai" if label == 1 else "genuine"][decision] += 1
    genuine, ai = counts["genuine"], counts["ai"]
    genuine_count, ai_count = sum(genuine.values()), sum(ai.values())
    review_count = genuine["review"] + ai["review"]
    return {
        "total": len(labels_and_decisions),
        "counts_by_true_label": counts,
        "false_ai_accusations": genuine["flag"],
        "false_ai_accusation_rate": genuine["flag"] / genuine_count if genuine_count else None,
        "ai_recall": ai["flag"] / ai_count if ai_count else None,
        "review_count": review_count,
        "review_rate": review_count / len(labels_and_decisions),
    }


def apply_policy(samples: list[Sample], thresholds: Thresholds) -> list[tuple[Decision, str]]:
    verdicts = []
    for sample in samples:
        result = decide(
            sample.score,
            thresholds,
            short_side=sample.short_side,
            known_out_of_scope=sample.known_out_of_scope,
        )
        verdicts.append((result.decision, result.reason))
    return verdicts


def policy_metrics(samples: list[Sample], verdicts: list[tuple[Decision, str]]) -> dict:
    return count_metrics([
        (sample.row["label"], decision)
        for sample, (decision, _) in zip(samples, verdicts, strict=True)
    ])


def select_thresholds(samples: list[Sample]) -> dict:
    if {sample.row["label"] for sample in samples} != {0, 1}:
        raise ValueError("val must contain both genuine and AI images")
    source = score_source(samples)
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
            candidates.append((rank, thresholds, metrics))
    _, thresholds, metrics = min(candidates, key=lambda candidate: candidate[0])
    frozen = {
        **asdict(thresholds),
        "selected_on": "val",
        "source": source,
        "validation_group_ids": sorted(group_ids(samples)),
        "validation_metrics": metrics,
    }
    fingerprint = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()[:12]
    return {"policy_version": f"policy_v1.0_{fingerprint}", **frozen}


def evaluate_holdouts(samples: dict[str, list[Sample]], policy: dict) -> tuple[dict, list[dict]]:
    thresholds = Thresholds(policy["t_pass"], policy["t_flag"])
    version = policy["policy_version"]
    if policy["selected_on"] != "val" or not isinstance(version, str) or not version.strip():
        raise ValueError("expected a frozen policy selected on val")
    checked_splits = check_group_overlap(samples, policy)
    splits = {}
    decision_rows = []
    for split in HOLDOUT_SPLITS:
        rows = samples[split]
        source = score_source(rows)
        for field in ("model_version", "calibration_status"):
            if source[field] != policy["source"][field]:
                raise ValueError(f"{split} {field} differs from the frozen validation policy")
        verdicts = apply_policy(rows, thresholds)
        metrics = policy_metrics(rows, verdicts)
        metrics["review_reasons"] = dict(Counter(
            reason for decision, reason in verdicts if decision == "review"
        ))
        splits[split] = {
            "source": source,
            "forced_choice": count_metrics([
                (sample.row["label"], "flag" if sample.score >= BASELINE_THRESHOLD else "pass")
                for sample in rows
            ]),
            "with_abstention": metrics,
        }
        for sample, (decision, reason) in zip(rows, verdicts, strict=True):
            decision_rows.append({
                **sample.row, "policy_version": version, "decision": decision, "reason": reason,
            })
    report_policy = {key: value for key, value in policy.items() if key != "validation_group_ids"}
    return {
        "policy": report_policy,
        "group_overlap_checked_splits": checked_splits,
        "baseline_threshold": BASELINE_THRESHOLD,
        "splits": splits,
    }, decision_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select", help="select thresholds using only val and save a new policy")
    evaluate = commands.add_parser("evaluate", help="apply a frozen policy to test and external")
    for command in (select, evaluate):
        command.add_argument("scores", type=Path)
        command.add_argument("--policy", type=Path, required=True)
        command.add_argument("--manifest", type=Path, help="optional CSV with image_id, width and height")
    evaluate.add_argument("--report", type=Path, help="write metrics to this file instead of stdout")
    evaluate.add_argument("--decisions", type=Path, help="write holdout rows with policy fields to JSONL")
    args = parser.parse_args()

    try:
        if args.command == "select":
            policy = select_thresholds(load_samples(args.scores, ("val",), args.manifest)["val"])
            args.policy.parent.mkdir(parents=True, exist_ok=True)
            with args.policy.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(policy, indent=2, allow_nan=False) + "\n")
            return

        inputs = {path.resolve() for path in (args.scores, args.policy, args.manifest) if path}
        outputs = [path.resolve() for path in (args.report, args.decisions) if path]
        if inputs.intersection(outputs) or len(outputs) != len(set(outputs)):
            raise ValueError("report and decisions must each use a separate output path")
        policy = json.loads(args.policy.read_text(encoding="utf-8"))
        if not isinstance(policy, dict) or not isinstance(policy.get("source"), dict):
            raise ValueError("expected a frozen policy JSON object with score source metadata")
        report, decisions = evaluate_holdouts(
            load_samples(args.scores, HOLDOUT_SPLITS, args.manifest), policy
        )
        payload = json.dumps(report, indent=2, allow_nan=False)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
        if args.decisions:
            write_scores_jsonl(decisions, args.decisions)
    except (ValueError, OSError, KeyError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
