"""Evaluate abstention on precomputed image detector scores."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path


SPLITS = ("validation_seen", "test_seen", "test_unseen")
COLUMNS = {"image_id", "split", "label", "generator", "ai_score"}


@dataclass(frozen=True)
class Example:
    label: str
    generator: str
    score: float


def load_scores(path: Path, splits: tuple[str, ...]) -> dict[str, list[Example]]:
    examples = {split: [] for split in splits}
    image_ids = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not COLUMNS.issubset(reader.fieldnames or ()):
            raise ValueError("Expected CSV columns: " + ", ".join(sorted(COLUMNS)))
        for line, row in enumerate(reader, start=2):
            split = row["split"]
            if split not in SPLITS:
                raise ValueError(f"Line {line}: invalid split {split!r}")
            if split not in examples:
                continue
            if any(row[column] is None for column in COLUMNS):
                raise ValueError(f"Line {line}: incomplete row")
            image_id = row["image_id"].strip()
            label = row["label"].strip()
            generator = row["generator"].strip()
            if not image_id or image_id in image_ids:
                raise ValueError(f"Line {line}: missing or duplicate image_id")
            if label not in {"ai", "real"} or (label == "ai") != bool(generator):
                raise ValueError(f"Line {line}: expected real with no generator, or ai with a generator")
            try:
                score = float(row["ai_score"])
            except ValueError as error:
                raise ValueError(f"Line {line}: ai_score must be numeric") from error
            if not 0 <= score <= 1:
                raise ValueError(f"Line {line}: ai_score must be between 0 and 1")
            image_ids.add(image_id)
            examples[split].append(Example(label, generator, score))

    for split, rows in examples.items():
        if {example.label for example in rows} != {"ai", "real"}:
            raise ValueError(f"{split} must contain both AI and real images")
    if "test_unseen" in examples:
        seen = {
            example.generator
            for split in ("validation_seen", "test_seen")
            for example in examples[split]
            if example.label == "ai"
        }
        unseen = {
            example.generator for example in examples["test_unseen"] if example.label == "ai"
        }
        if shared := seen & unseen:
            raise ValueError("Unseen generators also appear in a seen split: " + ", ".join(sorted(shared)))
    return examples


def rate(count: int, total: int) -> float | None:
    return count / total if total else None


def decisions(examples: list[Example], thresholds: tuple[float, float] | None) -> dict:
    counts = {
        label: {prediction: 0 for prediction in ("real", "ai", "uncertain")}
        for label in ("real", "ai")
    }
    for example in examples:
        score = example.score
        if thresholds is None:
            prediction = "ai" if score >= 0.5 else "real"
        elif score <= thresholds[0]:
            prediction = "real"
        elif score >= thresholds[1]:
            prediction = "ai"
        else:
            prediction = "uncertain"
        counts[example.label][prediction] += 1

    real, ai = counts["real"], counts["ai"]
    unresolved = real["uncertain"] + ai["uncertain"]
    verdicts = len(examples) - unresolved
    return {
        "counts_by_true_label": counts,
        "coverage": rate(verdicts, len(examples)),
        "unresolved_rate": rate(unresolved, len(examples)),
        "false_ai_accusation_rate": rate(real["ai"], sum(real.values())),
        "ai_recall": rate(ai["ai"], sum(ai.values())),
        "ai_mislabeled_real_rate": rate(ai["real"], sum(ai.values())),
        "error_among_verdicts": rate(real["ai"] + ai["real"], verdicts),
    }


def calibration(examples: list[Example]) -> dict:
    bins = [[] for _ in range(10)]
    for example in examples:
        bins[min(int(example.score * 10), 9)].append(example)
    return {
        "brier_score": sum((e.score - (e.label == "ai")) ** 2 for e in examples) / len(examples),
        "reliability_bins": [
            {
                "lower": index / 10,
                "upper": (index + 1) / 10,
                "count": len(bucket),
                "mean_ai_score": sum(e.score for e in bucket) / len(bucket) if bucket else None,
                "observed_ai_fraction": rate(sum(e.label == "ai" for e in bucket), len(bucket)),
            }
            for index, bucket in enumerate(bins)
        ],
    }


def compare_policies(examples: list[Example], thresholds: tuple[float, float]) -> dict:
    return {
        "forced_choice": decisions(examples, None),
        "with_abstention": decisions(examples, thresholds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("--real-threshold", type=float)
    parser.add_argument("--ai-threshold", type=float)
    args = parser.parse_args()

    lower, upper = args.real_threshold, args.ai_threshold
    try:
        if lower is None and upper is None:
            validation = load_scores(args.scores, (SPLITS[0],))[SPLITS[0]]
            result = {
                "split": SPLITS[0],
                "forced_choice": decisions(validation, None),
                "threshold_sweep": [
                    {
                        "real_threshold": low,
                        "ai_threshold": high,
                        "metrics": decisions(validation, (low, high)),
                    }
                    for low in (0.1, 0.2, 0.3, 0.4)
                    for high in (0.5, 0.6, 0.7, 0.8, 0.9)
                ],
            }
        else:
            if lower is None or upper is None or not 0 <= lower < 0.5 <= upper <= 1:
                parser.error("provide both thresholds with 0 <= real threshold < 0.50 <= AI threshold <= 1")
            thresholds = (lower, upper)
            splits = load_scores(args.scores, SPLITS)
            unseen_by_generator: dict[str, list[Example]] = {}
            for example in splits["test_unseen"]:
                if example.label == "ai":
                    unseen_by_generator.setdefault(example.generator, []).append(example)
            result = {
                "real_threshold": lower,
                "ai_threshold": upper,
                "splits": {
                    split: {"calibration": calibration(rows), **compare_policies(rows, thresholds)}
                    for split, rows in splits.items()
                },
                "unseen_ai_by_generator": {
                    generator: compare_policies(examples, thresholds)
                    for generator, examples in sorted(unseen_by_generator.items())
                },
            }
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
