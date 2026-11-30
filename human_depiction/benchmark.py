"""Measure cold startup and warm single-box CPU latency."""

import argparse
import json
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .predict import Classifier, add_model_arguments, load_policy, read_rgb


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition(":")
            if name.strip() == "model name":
                return value.strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--bbox", nargs=4, type=float)
    args = parser.parse_args()
    if args.runs < 1 or (args.bbox is not None and args.image is None):
        parser.error("Use a positive run count and pass an image if supplying a box")
    try:
        image = read_rgb(args.image) if args.image else np.full((480, 640, 3), 128, dtype=np.uint8)
        height, width = image.shape[:2]
        box = args.bbox or (width // 4, height // 5, width * 3 // 4, height * 4 // 5)
        policy = load_policy(args.config)
        start = time.perf_counter()
        classifier = Classifier(args.model, policy, args.threads, args.metadata)
        ready = time.perf_counter()
        result = classifier.predict(image, box)
        cold = time.perf_counter()
        if result["p_depicted"] is None:
            raise ValueError(f"Benchmark prediction failed: {result['reason']}")
        samples = []
        for _ in range(args.runs):
            start_run = time.perf_counter()
            result = classifier.predict(image, box)
            if result["p_depicted"] is None:
                raise ValueError(f"Benchmark prediction failed: {result['reason']}")
            samples.append((time.perf_counter() - start_run) * 1000)
        print(json.dumps({
            "model_version": classifier.metadata["model_version"], "model_file_bytes": args.model.stat().st_size,
            "device_cpu": cpu_name(), "os": platform.platform(), "python": platform.python_version(),
            "litert": version("ai-edge-litert"), "threads": args.threads, "batch": 1,
            "runs": args.runs, "image_dimensions": [width, height], "synthetic_input": args.image is None,
            "resize": policy.resize, "expansion": policy.expansion,
            "interpreter_setup_ms": (ready - start) * 1000, "cold_first_crop_ms": (cold - ready) * 1000,
            "warm_median_ms": statistics.median(samples), "warm_p95_ms": float(np.percentile(samples, 95)),
        }, indent=2))
    except (OSError, ImportError, KeyError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
