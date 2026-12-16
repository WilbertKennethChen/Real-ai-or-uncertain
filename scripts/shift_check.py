"""Exploratory format-confounding check on unreviewed Semi-Truths candidates.

No fitting, no split reassignment, no official holdout data or scores.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

from src.detail_model import DetailModel
from src.evaluate import Sample
from src.metrics import binary_metrics
from src.preprocessing import MAX_BYTES


def run(archive, directory, out, variant):
    model = DetailModel(directory, variant=variant)
    with Path("data/development/manifest.csv").open(encoding="utf-8-sig") as f:
        development = list(csv.DictReader(f))
    samples, encodings, pairs = [], Counter(), defaultdict(list)
    with zipfile.ZipFile(archive) as z:
        with z.open("reports/member2_final/approval_ready/manifest_with_audit.csv") as f:
            rows = [r for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                    if r["source"] == "semi-truths/Semi-Truths" and r["proposed_split"] == "val"]
        for key in ("group_id", "image_id", "sha256"):
            if {r[key] for r in development} & {r[key] for r in rows}:
                raise ValueError("Development overlap")
        if len(rows) != 442 or any(len({r[k] for r in rows}) != len(rows) for k in ("image_id", "sha256")):
            raise ValueError("Unexpected candidate set")
        for row in rows:
            pairs[row["group_id"]].append(row)
        for group in pairs.values():
            if len(group) != 2:
                raise ValueError("Missing partner")
            original, edit = sorted(group, key=lambda r: r["label"])
            if (edit["original_image_id"] != original["image_id"] or edit["generator"] != "OpenJourney"
                    or (original["label"], edit["label"]) != ("0", "1")):
                raise ValueError("Invalid candidate pair")
        for row in rows:
            path = row["relative_path"]
            if z.getinfo(path).file_size > MAX_BYTES:
                raise ValueError("Image too large")
            data = z.read(path)
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("Bad digest")
            fmt = "jpeg" if data.startswith(b"\xff\xd8") else "png" if data.startswith(b"\x89PNG") else "other"
            encodings[row["subtype"] + "_" + fmt] += 1
            result = model.predict(data)
            samples.append(Sample({"label": int(row["label"])}, result["raw_score"],
                                  "uncalibrated", None, False))
    report = {"scope": "Unaudited proposed validation candidates only. Format and class are confounded.",
              "source": "Semi-Truths", "generator": "OpenJourney", "pairs": len(pairs),
              "encodings": dict(encodings), "model_sha256": model.version, "binary": binary_metrics(samples)}
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report["encodings"], report["binary"]["confusion"], report["binary"]["balanced_accuracy"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--directory", type=Path, default=Path("outputs/detail"))
    parser.add_argument("--out", type=Path, default=Path("outputs/detail/shift.json"))
    parser.add_argument("--variant", choices=["fp32", "mixed", "int8"], default="fp32")
    args = parser.parse_args()
    run(args.archive, args.directory, args.out, args.variant)
