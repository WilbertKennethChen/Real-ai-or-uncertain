"""Benchmark one detail export per isolated CPU process, including image decoding."""
import argparse
import csv
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import onnxruntime as ort

from scripts.benchmark import cpu_name, peak_bytes
from src.detail_model import DetailModel


def measure(manifest, variant):
    model = DetailModel(variant=variant)
    with manifest.open(encoding="utf-8-sig") as f:
        paths = [(manifest.parent / r["relative_path"]).resolve() for r in csv.DictReader(f)
                 if r["split"] == "val" and r["audit_status"] == "accepted"]
    if len(paths) != 116 or any(not p.is_relative_to(manifest.parent.resolve()) for p in paths):
        raise ValueError("Expected 116 local validation images")
    for path in paths[:20]:
        model.predict(path)
    elapsed = []
    for path in paths:
        start = perf_counter()
        model.predict(path)
        elapsed.append((perf_counter()-start)*1000)
    return dict(cpu=cpu_name(), os=platform.platform(), runtime=ort.__version__, threads=4,
                variant=variant, sha256=model.version, images=len(paths), warmup=20,
                p50_ms=float(np.percentile(elapsed, 50)), p95_ms=float(np.percentile(elapsed, 95)),
                peak_process_bytes=peak_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/development/manifest.csv"))
    parser.add_argument("--variant", choices=["fp32", "mixed", "int8"], default="mixed")
    args = parser.parse_args()
    report = measure(args.manifest, args.variant)
    dest = Path("outputs/detail") / f"timing_{args.variant}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report)
