"""Cache small native-resolution maps for train/val only, without storing RGB copies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import hashlib
import numpy as np

from src.detail import density_map
from src.preprocessing import decode_image


def extract(manifest, out):
    with manifest.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f)
                if r["audit_status"] == "accepted" and r["split"] in ("train", "val")]
    out.mkdir(parents=True, exist_ok=True)
    def process(row):
        path = (manifest.parent / row["relative_path"]).resolve()
        if not path.is_relative_to(manifest.parent.resolve()):
            raise ValueError("Invalid image path")
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != row["sha256"]:
            raise ValueError("Image digest mismatch")
        target = out / (digest + ".npy")
        density = density_map(decode_image(content))
        np.save(target, density)
        return float(density.max()-np.median(density))
    stats = {}
    with ThreadPoolExecutor(3) as pool:
        for i, (r, peak) in enumerate(zip(rows, pool.map(process, rows), strict=True), 1):
            if r["split"] == "train":
                stats.setdefault(r["subtype"], []).append(peak)
            if i % 100 == 0:
                print(i, flush=True)
    for subtype, values in stats.items():
        print(subtype, len(values), np.percentile(values, [0, 10, 50, 90, 100]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/development/manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/detail/maps"))
    args = parser.parse_args()
    extract(args.manifest, args.out)
