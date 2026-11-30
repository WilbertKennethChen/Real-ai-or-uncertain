"""Evaluate the baseline on a labeled subject manifest."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from PIL import Image

from .predict import Classifier, add_crop_arguments, add_model_arguments, load_policy, parse_box, read_rgb

LABELS = ("physical", "depicted")
SPLITS = ("train", "pilot", "validation", "internal_test", "acceptance")
MANIFEST_FIELDS = (
    "subject_id", "image_id", "image_path", "source", "license", "x1", "y1", "x2", "y2",
    "label", "subtype", "group_id", "split", "review_status", "occluded", "truncated", "mixed_scene",
)
REALISTIC = {"print", "screen", "flat_cutout"}


@dataclass(frozen=True)
class Subject:
    subject_id: str
    path: Path
    box: tuple[float, float, float, float]
    label: str
    subtype: str
    mixed_scene: str
    occluded: str
    truncated: str


def load_manifest(path, split):
    subjects = []
    subject_ids = set()
    split_by_key = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(MANIFEST_FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing manifest fields: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, 2):
            if row["review_status"] != "verified":
                continue
            row_split = row["split"]
            values_needed = ("subject_id", "image_id", "image_path", "source", "license", "subtype", "group_id")
            if row_split not in SPLITS or row["label"] not in LABELS:
                raise ValueError(f"Line {line}: invalid split or binary label")
            if any(not (row[field] or "").strip() for field in values_needed):
                raise ValueError(f"Line {line}: missing subject metadata")
            if row["subject_id"] in subject_ids:
                raise ValueError(f"Line {line}: duplicate subject_id")
            subject_ids.add(row["subject_id"])
            image_path = (path.parent / row["image_path"]).resolve()
            keys = (
                ("image_id", row["image_id"]), ("image_path", image_path), ("group_id", row["group_id"])
            )
            for key in keys:
                if split_by_key.setdefault(key, row_split) != row_split:
                    raise ValueError(f"Line {line}: {key[0]} appears in multiple splits")
            box = parse_box([row[field] for field in ("x1", "y1", "x2", "y2")])
            if box is None or box[0] >= box[2] or box[1] >= box[3]:
                raise ValueError(f"Line {line}: invalid bbox")
            flags = [row[field] or "unknown" for field in ("mixed_scene", "occluded", "truncated")]
            if any(flag not in {"0", "1", "unknown"} for flag in flags):
                raise ValueError(f"Line {line}: flags must be 0, 1 or unknown")
            if row_split == split:
                subjects.append(Subject(
                    row["subject_id"], image_path, box, row["label"], row["subtype"], *flags,
                ))
    if {subject.label for subject in subjects} != set(LABELS):
        raise ValueError(f"{split} needs verified subjects from both classes")
    return sorted(subjects, key=lambda subject: subject.path)


def score_subjects(classifier, subjects):
    last_path = None
    rows = []
    for subject in subjects:
        if subject.path != last_path:
            try:
                image = read_rgb(subject.path)
            except (OSError, Image.DecompressionBombError):
                image = None
            last_path = subject.path
        result = classifier.predict(image, subject.box)
        rows.append((subject, result["p_depicted"], result["reason"]))
    return rows


def ratio(count, total):
    return count / total if total else None


def wilson_interval(count, total):
    if not total:
        return None
    p = count / total
    z = 1.96
    correction = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / correction
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / correction
    return [max(0, center - half), min(1, center + half)]


def decision_metrics(rows, policy):
    counts = {label: dict.fromkeys((*LABELS, "uncertain"), 0) for label in LABELS}
    for subject, score, _ in rows:
        prediction = "uncertain" if score is None else policy.decision(score)
        counts[subject.label][prediction] += 1
    physical, depicted = (counts[label] for label in LABELS)
    totals = {label: sum(counts[label].values()) for label in LABELS}
    unresolved = physical["uncertain"] + depicted["uncertain"]
    accepted = len(rows) - unresolved
    misclassified = physical["depicted"] + depicted["physical"]
    physical_total = totals["physical"]
    return {
        "n": len(rows),
        "counts": counts,
        "coverage": ratio(accepted, len(rows)),
        "uncertain_rate": ratio(unresolved, len(rows)),
        "uncertain_rate_by_label": {label: ratio(counts[label]["uncertain"], totals[label]) for label in LABELS},
        "definitive_recall": {label: ratio(counts[label][label], totals[label]) for label in LABELS},
        "error_among_verdicts": ratio(misclassified, accepted),
        "unsafe_exemption_rate": ratio(physical["depicted"], physical_total),
        "unsafe_exemption_wilson_95_subject_level": wilson_interval(physical["depicted"], physical_total),
    }


def binary_metrics(rows):
    counts = {label: dict.fromkeys(LABELS, 0) for label in LABELS}
    for subject, score, _ in rows:
        if score is not None:
            counts[subject.label]["depicted" if score >= 0.5 else "physical"] += 1
    evaluated = sum(sum(row.values()) for row in counts.values())
    recall, f1 = [], []
    if all(sum(row.values()) for row in counts.values()):
        for label, other in (LABELS, LABELS[::-1]):
            correct = counts[label][label]
            recall.append(correct / sum(counts[label].values()))
            f1.append(2 * correct / (2 * correct + counts[label][other] + counts[other][label]))
    return {
        "counts_with_valid_scores": counts,
        "n_scored": evaluated,
        "n_without_score": len(rows) - evaluated,
        "balanced_accuracy": sum(recall) / 2 if recall else None,
        "macro_f1": sum(f1) / 2 if f1 else None,
    }


def calibration_metrics(rows):
    bins = [[] for _ in range(10)]
    errors = []
    for subject, score, _ in rows:
        if score is None:
            continue
        actual = int(subject.label == "depicted")
        bins[min(9, int(score * 10))].append((score, actual))
        errors.append((score - actual) ** 2)
    return {
        "n_scored": len(errors),
        "brier_score": ratio(sum(errors), len(errors)),
        "reliability_bins": [
            {"range": [i / 10, (i + 1) / 10], "n": len(values),
             "mean_score": ratio(sum(score for score, _ in values), len(values)),
             "depiction_frequency": ratio(sum(actual for _, actual in values), len(values))}
            for i, values in enumerate(bins)
        ],
    }


def build_report(rows, policy):
    groups = defaultdict(list)
    realistic = []
    for item in rows:
        subject = item[0]
        groups[f"subtype/{subject.subtype}"].append(item)
        for field in ("mixed_scene", "occluded", "truncated"):
            groups[f"{field}/{getattr(subject, field)}"].append(item)
        if subject.label == "depicted" and subject.subtype in REALISTIC:
            realistic.append(item)
    return {
        "three_way": decision_metrics(rows, policy),
        "forced_binary": binary_metrics(rows),
        "realistic_depiction_recall": decision_metrics(realistic, policy)["definitive_recall"]["depicted"],
        "n_realistic_depictions": len(realistic),
        "score_calibration": calibration_metrics(rows),
        "unscored_reasons": dict(Counter(reason for _, score, reason in rows if score is None)),
        "subgroups": {name: decision_metrics(group, policy) for name, group in sorted(groups.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    add_crop_arguments(parser)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--split", choices=SPLITS[1:], required=True)
    parser.add_argument("--output", type=Path, help="Write the report and subject results as JSON")
    parser.add_argument("--sweep", action="store_true", help="Compare provisional thresholds on development data")
    args = parser.parse_args()
    if args.output is not None and args.output.resolve() == args.manifest.resolve():
        parser.error("Report output must be separate from the manifest")
    if args.split not in {"pilot", "validation"} and (args.sweep or args.resize or args.expansion is not None):
        parser.error("Threshold sweeps and crop overrides require a development split")
    try:
        policy = load_policy(args.config, resize=args.resize, expansion=args.expansion)
        subjects = load_manifest(args.manifest, args.split)
        classifier = Classifier(args.model, policy, args.threads, args.metadata)
        rows = score_subjects(classifier, subjects)
        report = dict(
            split=args.split, policy=asdict(policy), model_version=classifier.metadata["model_version"],
            model_sha256=classifier.metadata["sha256"],
            manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            **build_report(rows, policy),
        )
        if args.sweep:
            report["threshold_sweep"] = [
                dict(physical_threshold=low, depicted_threshold=high,
                     **decision_metrics(rows, replace(policy, physical_threshold=low, depicted_threshold=high)))
                for low in (0.10, 0.20, 0.30, 0.40) for high in (0.70, 0.80, 0.90, 0.95, 0.99)
            ]
        if args.output:
            report["subjects"] = [
                {"subject_id": subject.subject_id, "true_label": subject.label, "p_depicted": score,
                 "label": "uncertain" if score is None else policy.decision(score), "reason": reason}
                for subject, score, reason in rows
            ]
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(args.output)
        else:
            print(json.dumps(report, indent=2))
    except (OSError, ImportError, KeyError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
