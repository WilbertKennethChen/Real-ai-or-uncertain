"""Member 2. Genuine camera PNG controls for training only (CLIC mobile)."""
import argparse
import csv
import hashlib
import struct
from pathlib import Path
from zlib import crc32

import requests
import numpy as np
from PIL import Image

from src.preprocessing import MAX_BYTES, decode_image

URL = "https://downloads.compression.cc/clic2020_mobile_train.zip"
ETAG = '"699c8f8948f6f5c5298c43cedbf2cf6b-41"'
ROOT = Path("data/mobile")


def fetch(limit):
    """Read only the prefix we need. This specific ZIP uses stored local members."""
    ROOT.mkdir(exist_ok=True, parents=True)
    with requests.get(URL, stream=True, timeout=60) as res:
        res.raise_for_status()
        if res.headers.get("etag") != ETAG:
            raise ValueError("Changed CLIC archive version")
        stream = res.raw
        for i in range(limit):
            sig, version, flags, method, _, _, checksum, size, raw, n, extra = struct.unpack(
                "<4s5H3I2H", stream.read(30))
            if sig != b"PK\x03\x04" or flags or method or size != raw or size > MAX_BYTES:
                raise ValueError("Unexpected ZIP member")
            name = stream.read(n).decode()
            stream.read(extra)
            data = stream.read(size)
            if not name.endswith(".png") or crc32(data) != checksum or len(data) != size:
                raise ValueError("Invalid mobile image")
            decode_image(data)
            digest = hashlib.sha256(data).hexdigest()
            path = ROOT / f"{i:04d}-{digest}.png"
            if not path.exists():
                path.write_bytes(data)
            if i%50 == 49:
                print(i+1, flush=True)


def prepare():
    """Split at a scene boundary. Keep nearby burst images on one side."""
    rows = []
    files = sorted(ROOT.glob("*.png"))
    if len(files) != 260:
        raise ValueError("Expected the reviewed 260-file prefix")
    exclude = {9, 30, 54, 56, 104, 154, 196, 205, 258}
    for index, path in enumerate(files):
        if index in exclude:
            continue
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if path.name != f"{index:04d}-{digest}.png":
            raise ValueError("Unexpected training image")
        im = decode_image(data)
        small = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
        dhash = np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()
        rows.append(dict(image_id=f"mobile_{index}", relative_path=path.name, width=im.width,
                         height=im.height, group_id=f"mobile_{index//10}", sha256=digest,
                         dhash=dhash, subtype="genuine_photo", source="CLIC mobile",
                         split="train" if index < 200 else "val", label=0, audit_status="accepted",
                         provenance=URL, source_revision=ETAG, license="CLIC academic training",
                         generator="", generator_family="", review_method="AI-assisted"))
    with (ROOT / "development.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        fetch(args.count)
