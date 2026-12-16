"""Member 5/6. Replay the actual frozen API without fitting on holdouts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import onnxruntime as ort
import psutil
from PIL import Image

from scripts.benchmark import cpu_name, peak_bytes
from scripts.screen_features import (CONDITIONS, ROOT, checked_image, checked_bytes,
                                     reviewed_development, transform)
from src.acceptance import quality_checks
from src.evaluate import Sample, count_metrics
from src.inference import DEFAULT_MODEL, Predictor
from src.metrics import binary_metrics, breakdown
from src.preprocessing import MAX_BYTES
from src.scores import SUBTYPES, write_scores_jsonl

EXTERNAL = Path("data/external_pairs")
# AI-assisted scope review of 215 pairs. Remove ambiguous artwork, screen
# and document-like pairs before scoring, symmetrically across labels.
OMIT = {"external_r09dc6407t", "external_r1ced1907t", "external_r0dd60980t",
        "external_r192ae577t", "external_r18990432t", "external_r141669e5t"}
# Even indices are the first image in each reviewed pair in fresh.csv.
OMIT_FRESH = {0, 24, 42, 46, 64, 84, 96, 104, 112, 120, 124, 128, 138, 140,
              148, 160, 178, 192, 200, 240, 248, 264, 268, 274, 280, 292, 312,
              316, 318, 324, 336, 338, 368, 376, 384, 386, 396, 412, 424, 428,
              436, 448, 468}


def check_similarity(rows, prior, root, *, quarantine=False):
    """Keep entire pairs together when removing cross-split near matches."""
    known = [int(r["dhash"], 16) for r in prior]

    def check(row):
        if row.get("dhash"):
            h = int(row["dhash"], 16)
        else:
            image = checked_image(root, row)
            small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
            h = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
        if any((h ^ other).bit_count() <= 4 for other in known):
            return row["group_id"]

    with ThreadPoolExecutor(5) as pool:
        overlap = set(filter(None, pool.map(check, rows)))
    if overlap and not quarantine:
        raise ValueError("Potential holdout overlap for groups " + str(sorted(overlap)))
    if overlap:
        print("Quarantined near-match groups before scoring", sorted(overlap), flush=True)
    return [r for r in rows if r["group_id"] not in overlap]


def read_cohort(split, model):
    policy = json.loads(model.with_name("policy.json").read_text())
    meta = policy["artifacts"][sha256(model.read_bytes()).hexdigest()]
    dev, digest, origins = reviewed_development(meta)
    if split == "val":
        return [(origins.get(r["image_id"], ROOT), r)
                for r in dev if r["split"] == "val"], digest
    root = ROOT if split == "test" else EXTERNAL
    path = root / {"test": "test.csv", "external": "inventory.csv", "fresh": "fresh.csv"}[split]
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    if split in ("external", "fresh"):
        if split == "fresh":
            if digest != "da90e2ed6c06566cf241cc36624fd9ad9e4def01e557a244857cf66bb771e0aa":
                raise ValueError("Unreviewed fresh inventory revision")
            with (root / "inventory.csv").open(encoding="utf-8") as stream:
                previous = {r["group_id"] for r in csv.DictReader(stream)}
            if any(r["group_id"] in previous for r in rows):
                raise ValueError("Overlapping external prompts")
            rows = [r for i, r in enumerate(rows) if i-i%2 not in OMIT_FRESH]
            expected = 245-len(OMIT_FRESH)
        else:
            if digest != "495231cb5f2f2e05630d8499a8fce3e9c191c0070db7184f14241b44a2250b26":
                raise ValueError("Unreviewed external inventory revision")
            rows = [r for r in rows if r["group_id"] not in OMIT]
            expected = 209
        groups = {}
        for row in rows:
            groups.setdefault(row["group_id"], []).append(row["label"])
        if len(groups) != expected or any(sorted(y) != ["0", "1"] for y in groups.values()):
            raise ValueError("Incomplete external pairs")
        with (ROOT / "test.csv").open(encoding="utf-8-sig") as stream:
            dev.extend(csv.DictReader(stream))
    elif (digest != "3ca1253e3050305bc866fd65f4fc5e0103942505a3cd98f451e0450fbbad67cb"
          or any(r["audit_status"] != "accepted" for r in rows)):
        raise ValueError("Unreviewed internal holdout")
    for field in ("image_id", "group_id", "sha256"):
        keys = {r[field] for r in rows}
        if (not rows or "" in keys or keys.intersection(r[field] for r in dev)
                or (field != "group_id" and len(keys) != len(rows))):
            raise ValueError("Missing, duplicate or overlapping " + field)
    for r in rows:
        if (r["split"] != ("external" if split == "fresh" else split) or r["subtype"] not in SUBTYPES
                or int(r["label"]) != int(not r["subtype"].startswith("genuine_"))):
            raise ValueError("Bad split or label")
    rows = check_similarity(rows, dev, root, quarantine=split == "fresh")
    return [(root, r) for r in rows], digest


def benchmark(model, cohort):
    p = Predictor(model)
    order = sorted(cohort, key=lambda item: sha256(item[1]["image_id"].encode()).digest())
    if len(order) < 140:
        raise ValueError("Benchmark needs at least 140 unique submissions")
    times = []
    for i, (root, row) in enumerate(order[:140]):
        path = root / row["relative_path"]
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Path escape")
        start = perf_counter()
        result = p.predict(path)
        elapsed = (perf_counter()-start)*1000
        if result["status"] != "ok":
            raise RuntimeError(result["reason"])
        if i >= 20:
            times.append(elapsed)
    print(json.dumps(dict(cpu=cpu_name(), cores=psutil.cpu_count(logical=False), logical=os.cpu_count(),
                          python=platform.python_version(), os=platform.platform(), threads=4,
                          runtime=ort.__version__, warmup=20, measured=len(times), sha256=p.version,
                          size_bytes=model.stat().st_size, peak_bytes=peak_bytes(),
                          p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))))


def run(model, split, conditions, destination, workers):
    cohort, digest = read_cohort(split, model)
    destination.mkdir(parents=True, exist_ok=False)
    p = Predictor(model, threads=1)
    def predict(item):
        root, row = item
        w, h = int(row["width"]), int(row["height"])
        if condition == "original":
            source = checked_bytes(root, row)
        else:
            image = checked_image(root, row)
            if image.size != (w, h):
                raise ValueError("Unexpected dimensions")
            buf = io.BytesIO()
            if condition == "half_size":
                transform(image, condition).save(buf, "PNG")
            elif condition == "jpeg75":
                image.save(buf, "JPEG", quality=75)
            elif condition == "webp85":
                image.save(buf, "WEBP", quality=85)
            else:
                raise ValueError("Unknown condition")
            source = buf.getvalue()
            if len(source) > MAX_BYTES:
                raise ValueError("Oversized transformed input")
        result = p.predict(source, debug=True)
        if result["status"] != "ok" or result["manipulation_score"] is None:
            raise ValueError("No score for "+row["image_id"]+": "+result["reason"])
        if condition == "half_size":
            w, h = max(1, w//2), max(1, h//2)
        record = {k: row.get(k, "") for k in ("image_id", "group_id", "subtype", "source", "edit_operation",
                                              "generator", "generator_family", "device", "area_bucket")}
        record.update(split=row["split"], label=int(row["label"]), condition=condition, width=w, height=h,
                      view_count=str(1+len(result["local_logits"])),
                      domain="photo" if row["subtype"].endswith("_photo") else "document",
                      manifest_version=digest, run_id=f"screen_{split}_{condition}",
                      model_version=p.version, policy_version=p.policy_version,
                      global_logit=result["global_logit"], local_logits=result["local_logits"],
                      aggregation_rule="max", calibration_status=p.calibration.calibration_status,
                      calibrator_a=p.calibration.calibrator_a, calibrator_b=p.calibration.calibrator_b,
                      score_calibrated=result["manipulation_score"], decision=result["decision"],
                      reason=result["reason"])
        return record

    for condition in conditions:
        with ThreadPoolExecutor(workers) as pool:
            records = list(pool.map(predict, cohort))
        write_scores_jsonl(records, destination / (condition+".jsonl"))
        samples = [Sample(r, r["score_calibrated"], r["calibration_status"],
                          min(r["width"], r["height"]), False) for r in records]
        decisions = [(r["decision"], r["reason"]) for r in records]
        metrics = dict(binary=binary_metrics(samples), by_group=breakdown(samples, decisions),
                       screening=count_metrics([(r["label"], r["decision"]) for r in records]),
                       targets=quality_checks(samples, decisions, external=split in ("external", "fresh")))
        (destination / (condition+".json")).write_text(json.dumps(metrics, indent=2, allow_nan=False))
        print(split, condition, len(records), metrics["binary"]["balanced_accuracy"],
              metrics["targets"]["means"], metrics["screening"]["counts_by_true_label"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--split", choices=["val", "test", "external", "fresh"], default="val")
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["original"])
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args()
    if args.benchmark:
        benchmark(args.model, read_cohort("val", args.model)[0])
    elif not args.out:
        p.error("--out required for evaluation")
    else:
        run(args.model, args.split, args.conditions, args.out, args.workers)
