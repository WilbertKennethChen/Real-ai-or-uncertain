"""Paired original, JPEG and half-size validation with fixed per-model thresholds."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.benchmark import cpu_name, transform
from src.calibrate import assess
from src.detail import density_map
from src.detail_model import DetailModel
from src.evaluate import compare_split, load_samples, select_thresholds
from src.preprocessing import decode_image
from src.scores import write_scores_jsonl


def run(manifest, out):
    models = {k: DetailModel(out, variant=k) for k in ("fp32", "int8", "mixed")}
    with manifest.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val" and r["audit_status"] == "accepted"]
    version = hashlib.sha256(manifest.read_bytes()).hexdigest()
    reference = {s.row["image_id"]: s for s in load_samples(out / "scores.jsonl", ("val",))["val"]}
    if len(rows) != 116 or len(reference) != 116:
        raise ValueError("Expected 116 validation images")
    with Path("docs/member4/results/validation_areas.csv").open(encoding="utf-8-sig") as f:
        areas = {r["image_id"]: r["area_bucket"] for r in csv.DictReader(f)}
    for row in rows:
        base = reference[row["image_id"]].row
        if (version != base["manifest_version"] or row["group_id"] != base["group_id"]
                or row["subtype"] != base["subtype"] or int(row["label"]) != base["label"]):
            raise ValueError("Validation cohort mismatch")
    report = {"cpu": cpu_name(), "threads": 4, "split": "val", "manifest_version": version,
              "timing": "20 warmups, FP32 path through decode, native map and ONNX score"}
    policies = {}
    times = []
    for condition in ("original", "jpeg75", "half_size"):
        data = {k: [] for k in models}
        flat = 0
        if condition == "original":
            for row in rows[:20]:
                path = (manifest.parent / row["relative_path"]).resolve()
                if not path.is_relative_to(manifest.parent.resolve()):
                    raise ValueError("Invalid path")
                models["fp32"].predict(path)
        for row in rows:
            path = (manifest.parent / row["relative_path"]).resolve()
            if (not path.is_relative_to(manifest.parent.resolve())
                    or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]):
                raise ValueError("Invalid validation file")
            source = transform(path, condition)
            start = perf_counter()
            image = decode_image(source)
            density = density_map(image)
            for name, model in models.items():
                z = model.score_map(density)
                if name == "fp32" and condition == "original":
                    times.append((perf_counter()-start)*1000)
                data[name].append(dict(reference[row["image_id"]].row, condition=condition,
                                       model_version=model.version, run_id=name+"_"+condition,
                                       width=image.width, height=image.height, global_logit=z,
                                       flat_map=bool(density.max() == density.min()),
                                       area_bucket=areas[row["image_id"]]))
            flat += int(density.max() == density.min())
        for name, records in data.items():
            path = write_scores_jsonl(records, out / f"{name}_{condition}.jsonl")
            samples = load_samples(path, ("val",))["val"]
            if condition == "original":
                policy = policies[name] = select_thresholds(samples, [.20, 0., .05, .10, .30, .50])
                (out / f"{name}_policy.json").write_text(json.dumps(policy, indent=2))
                calibration, _ = assess(records, [r["global_logit"] for r in records])
                ref = [reference[s.row["image_id"]].score for s in samples]
                report[name] = {
                    "calibration": calibration, "model_sha256": models[name].version,
                    "max_score_gap_vs_torch": max(abs(s.score-p) for s, p in zip(samples, ref)),
                    "binary_changes_vs_torch": sum((s.score >= .5) != (p >= .5)
                                                    for s, p in zip(samples, ref))}
            result, _ = compare_split(samples, policies[name], 1000, 42)
            result["flat_maps"] = flat
            report[name][condition] = result
            print(name, condition, result["binary"]["confusion"], result["binary"]["balanced_accuracy"],
                  "flat", flat, flush=True)
    report["fp32"]["p50_ms"], report["fp32"]["p95_ms"] = np.percentile(times, [50, 95]).tolist()
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/development/manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/detail"))
    args = parser.parse_args()
    run(args.manifest, args.out)
