"""Build a separate INT8 QDQ candidate from 512 training-only detail views."""
import argparse
import json
import random
from pathlib import Path
import numpy as np

from src.dataset import read_manifest
from src.detail import detail_view
from src.export import quantize_static_int8_qdq
from src.train import compute_file_sha256


def run(manifest, out):
    metadata = json.loads((out / "detail_metadata.json").read_text())
    if metadata["config"]["manifest_version"] != compute_file_sha256(manifest):
        raise ValueError("Manifest does not match the fitted model")
    rows = [r for r in read_manifest(manifest) if r["split"] == "train"]
    groups = sorted({r["group_id"] for r in rows})
    selected = set(random.Random(42).sample(groups, 256))
    images = [r for r in rows if r["group_id"] in selected]
    if len(images) != 512:
        raise ValueError("Expected 256 complete training pairs")

    def batches():
        for i in range(0, len(images), 16):
            yield np.stack([detail_view(np.load(out / "maps" / (r["sha256"] + ".npy")))
                            for r in images[i:i+16]])

    result = quantize_static_int8_qdq(out / "detail.onnx", out / "detail_int8.onnx", batches())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/development/manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/detail"))
    args = parser.parse_args()
    run(args.manifest, args.out)
