"""Measure end-to-end CPU inference on the same development images per export."""
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime
import psutil
from PIL import Image

from src.benchmark_views import load_validation_manifest
from src.evaluate import compare_split, load_samples, select_thresholds
from src.inference import MODELS, Predictor
from src.preprocessing import decode_image
from src.scores import write_scores_jsonl


def cpu_name():
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def peak_bytes():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def transform(source, condition):
    if condition == "original":
        return source
    image = decode_image(source)
    buf = io.BytesIO()
    if condition == "jpeg75":
        image.save(buf, "JPEG", quality=75)
    else:
        size = tuple(max(1, d // 2) for d in image.size)
        image.resize(size, Image.Resampling.BILINEAR).save(buf, "PNG")
    return buf.getvalue()


def run(args):
    model = MODELS / args.artifact
    predictor = Predictor(model)
    manifest = args.manifest
    samples = load_validation_manifest(manifest, manifest.parent)
    if len(samples) != 116:
        raise ValueError("Expected the paired 116-image validation set")
    with manifest.open(encoding="utf-8-sig") as f:
        metadata = {r["image_id"]: r for r in csv.DictReader(f) if r["split"] == "val"}
    reference = {s.row["image_id"]: s for s in load_samples(
        Path("docs/member3/results/scores.jsonl"), ("val",))["val"]}
    for sample in samples:
        if any(sample.metadata[k] != reference[sample.image_id].row[k]
               for k in ("group_id", "label", "subtype")):
            raise ValueError("Unexpected validation cohort")
    args.out.mkdir(exist_ok=True, parents=True)
    for sample in samples[:20]:
        if predictor.predict(sample.source)["status"] != "ok":
            raise RuntimeError("Warmup failed")
    version = hashlib.sha256(manifest.read_bytes()).hexdigest()
    report = {"model_sha256": predictor.version, "size_bytes": model.stat().st_size,
              "runtime": onnxruntime.__version__, "provider": "CPUExecutionProvider",
              "cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False),
              "logical_cores": os.cpu_count(), "os": platform.platform(),
              "python": platform.python_version(), "threads": 4, "warmup": 20,
              "manifest_sha256": version, "split": "val", "conditions": {}}
    policy = None
    conditions = ["original", "jpeg75", "half_size"] if args.robustness else ["original"]
    for condition in conditions:
        times, records, outcomes = [], [], Counter()
        for sample in samples:
            source = transform(sample.source, condition)
            result = predictor.predict(source, debug=True)
            if result["status"] != "ok":
                raise ValueError(result["reason"])
            times.append(result["elapsed_ms"])
            outcomes[result["decision"]] += 1
            item = metadata[sample.image_id]
            w, h = int(item["width"]), int(item["height"])
            if condition == "half_size":
                w, h = max(1, w//2), max(1, h//2)
            records.append(dict(sample.metadata, image_id=sample.image_id, condition=condition,
                                run_id=model.stem + "_" + condition, width=w, height=h,
                                model_version=predictor.version, manifest_version=version,
                                global_logit=result["global_logit"], local_logits=result["local_logits"],
                                source=item["source"], generator=item.get("generator", "")))
        if condition == "original":
            report.update(images=len(times), p50_ms=float(np.percentile(times, 50)),
                          p95_ms=float(np.percentile(times, 95)), peak_process_bytes=peak_bytes())
        scores = write_scores_jsonl(records, args.out / f"{model.stem}_{condition}.jsonl")
        rows = load_samples(scores, ("val",))["val"]
        if policy is None:
            policy = select_thresholds(rows, [.2])
            (args.out / f"{model.stem}_policy.json").write_text(json.dumps(policy, indent=2))
            report["vs_pytorch"] = {
                "max_abs_score_gap": max(abs(s.score-reference[s.row["image_id"]].score) for s in rows),
                "binary_changes": sum((s.score >= .5) != (reference[s.row["image_id"]].score >= .5)
                                      for s in rows)}
        stats, _ = compare_split(rows, policy, 1000, 42)
        report["conditions"][condition] = {
            "advisory_decisions": dict(outcomes), "binary": stats["binary"],
            "t_pass": policy["t_pass"], "t_flag": policy["t_flag"],
            "confidence": stats["with_abstention"], "random_errors": stats["random_review"]["errors"],
            "pairs": stats["paired_diagnostics"], "by_group": stats["by_group"]["subtype"]}
        print(model.name, condition, stats["binary"]["balanced_accuracy"], outcomes, flush=True)
    (args.out / f"{model.stem}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/development/manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/benchmark"))
    parser.add_argument("--robustness", action="store_true")
    parser.add_argument("--artifact", choices=["model_fp32.onnx", "model_int8_qdq.onnx"])
    args = parser.parse_args()
    if args.artifact:
        run(args)
    else:
        # Independent processes give each model a separate peak working set.
        for artifact in ("model_fp32.onnx", "model_int8_qdq.onnx"):
            subprocess.run([sys.executable, "-m", "scripts.benchmark", *sys.argv[1:],
                            "--artifact", artifact], check=True)
