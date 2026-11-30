"""Audit human-box candidates in the original Open Images bounding-box CSV."""

import argparse
import csv
import itertools
import json
import math
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

HUMAN_CLASSES = {"person", "man", "woman", "boy", "girl"}
COLUMNS = {
    "ImageID", "Source", "LabelName", "XMin", "YMin", "XMax", "YMax",
    "IsDepiction", "IsGroupOf", "IsOccluded", "IsTruncated",
}
OUTPUT_FIELDS = (
    "image_id", "label_id", "class_name", "x1_normalized", "y1_normalized",
    "x2_normalized", "y2_normalized", "candidate_label", "occluded", "truncated",
    "annotation_source", "open_images_split", "review_status",
)
ORDER = ("XMin", "YMin", "XMax", "YMax")


def human_classes(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        ids = {row[0]: row[1] for row in csv.reader(file) if len(row) >= 2 and row[1].strip().lower() in HUMAN_CLASSES}
    if not ids:
        raise ValueError("No human classes found in the official class description CSV")
    return ids


def matching_candidates(path, classes, counts):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not COLUMNS.issubset(reader.fieldnames or ()):
            raise ValueError("Use original Open Images box annotations with depiction flags")
        for row in reader:
            if row["LabelName"] not in classes:
                continue
            counts["human_class_rows"] += 1
            if row["IsGroupOf"] != "0":
                counts["group_or_unknown_group"] += 1
                continue
            if row["IsDepiction"] not in {"0", "1"}:
                counts["unknown_depiction"] += 1
                continue
            try:
                box = tuple(float(row[key]) for key in ORDER)
            except (ValueError, TypeError):
                counts["invalid_box"] += 1
                continue
            if not all(math.isfinite(x) and 0 <= x <= 1 for x in box) or box[0] >= box[2] or box[1] >= box[3]:
                counts["invalid_box"] += 1
                continue
            if not row["ImageID"]:
                counts["missing_image_id"] += 1
                continue
            label = "depicted" if row["IsDepiction"] == "1" else "physical"
            yield (row["ImageID"], row["LabelName"], *box, label,
                   row["IsOccluded"], row["IsTruncated"], row["Source"])


def overlap(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    intersect = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    return intersect / ((x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersect)


def deduplicate(rows, counts):
    conflicts = set()
    for i, j in itertools.combinations(range(len(rows)), 2):
        if rows[i][6] != rows[j][6] and overlap(rows[i][2:6], rows[j][2:6]) >= 0.85:
            conflicts.update((i, j))
    counts["label_conflict_rows"] += len(conflicts)
    kept = []
    for i, row in enumerate(rows):
        if i in conflicts:
            continue
        if any(other[6] == row[6] and overlap(other[2:6], row[2:6]) >= 0.85 for other in kept):
            counts["duplicate_rows"] += 1
        else:
            kept.append(row)
    return kept


def audit(annotations, classes, origin_split, output, sample_path, sample_per_label, seed):
    counts = Counter(dict.fromkeys((
        "human_class_rows", "group_or_unknown_group", "unknown_depiction", "invalid_box",
        "missing_image_id", "label_conflict_rows", "duplicate_rows", "images_with_candidates",
    ), 0))
    by_label = Counter({"physical": 0, "depicted": 0})
    by_class_name = defaultdict(Counter)
    samples = defaultdict(list)
    rng = random.Random(seed)
    with TemporaryDirectory() as directory:
        connection = sqlite3.connect(Path(directory) / "candidates.sqlite")
        try:
            connection.execute(
                "CREATE TABLE candidates (image_id, label_id, x1, y1, x2, y2, label, occluded, truncated, source)"
            )
            connection.executemany("INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                   matching_candidates(annotations, classes, counts))
            rows = connection.execute("SELECT * FROM candidates ORDER BY image_id, rowid")
            with output.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(OUTPUT_FIELDS)
                for _, image_rows in itertools.groupby(rows, key=lambda row: row[0]):
                    kept = deduplicate(list(image_rows), counts)
                    counts["images_with_candidates"] += bool(kept)
                    for image, label_id, x1, y1, x2, y2, label, occluded, truncated, source in kept:
                        class_name = classes[label_id]
                        row = (image, label_id, class_name, x1, y1, x2, y2, label, occluded,
                               truncated, source, origin_split, "pending")
                        writer.writerow(row)
                        by_label[label] += 1
                        by_class_name[class_name][label] += 1
                        if sample_path:
                            sample = samples[label]
                            index = rng.randrange(by_label[label])
                            if len(sample) < sample_per_label:
                                sample.append(row)
                            elif index < sample_per_label:
                                sample[index] = row
        finally:
            connection.close()
    if sample_path:
        with sample_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(OUTPUT_FIELDS)
            writer.writerows(itertools.chain.from_iterable(samples.values()))
    return {
        "open_images_split": origin_split, "resolved_classes": classes, "counts": dict(counts),
        "candidate_labels": dict(by_label), "candidates_by_class": dict(by_class_name),
        "review_sample_by_label": {label: len(rows) for label, rows in samples.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("class_descriptions", type=Path)
    parser.add_argument("--open-images-split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-sample", type=Path)
    parser.add_argument("--sample-per-label", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = [args.annotations, args.class_descriptions, args.output, args.review_sample]
    paths = [path.resolve() for path in paths if path is not None]
    if len(set(paths)) != len(paths) or args.sample_per_label < 1:
        parser.error("Use distinct input/output paths and a positive sample size")
    try:
        report = audit(args.annotations, human_classes(args.class_descriptions), args.open_images_split,
                       args.output, args.review_sample, args.sample_per_label, args.seed)
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
