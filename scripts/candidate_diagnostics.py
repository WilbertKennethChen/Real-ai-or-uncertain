"""Member 2/5. Frozen-model diagnostics only. Never train or open test images."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from src.detail_model import DetailModel
from src.inference import MODELS, Predictor
from src.preprocessing import decode_image, MAX_BYTES

MANIFEST = "reports/member2_final/approval_ready/manifest_with_audit.csv"


def validation_rows(rows):
    groups, hashes, ids = {}, set(), set()
    selected = []
    for row in rows:
        group, split = row["group_id"], row["proposed_split"]
        digest, iid = row["sha256"], row["image_id"]
        if not group or groups.setdefault(group, split) != split:
            raise ValueError("Group leakage or missing group")
        if not iid or iid in ids or not digest or digest in hashes:
            raise ValueError("Duplicate or absent ID/hash")
        hashes.add(digest)
        ids.add(iid)
        if split == "val" and row["audit_status"] != "excluded":
            selected.append(row)
    if not selected:
        raise ValueError("Empty candidate validation set")
    return selected


def run(archive, destination):
    detail = DetailModel(variant="mixed")
    rgb = Predictor(MODELS / "model_fp32.onnx")
    with ZipFile(archive) as z:
        raw = z.read(MANIFEST)
        manifest = hashlib.sha256(raw).hexdigest()
        rows = validation_rows(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8") as out:
            for i, row in enumerate(rows, 1):
                path = row["relative_path"]
                if z.getinfo(path).file_size > MAX_BYTES:
                    raise ValueError("Oversized file")
                data = z.read(path)
                if hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise ValueError("Image hash mismatch")
                image = decode_image(data)
                result = detail.predict_rgb(image)
                logits = rgb.logits(image)
                record = dict(candidate_only=True, manifest=manifest,
                              group_id=row["group_id"], image_id=row["image_id"],
                              subtype=row["subtype"], label=int(row["label"]),
                              source=row["source"], generator=row["generator"],
                              short_side=min(image.size), rgb_version=rgb.version,
                              rgb_logits=logits, detail_version=detail.version,
                              detail_score=result["raw_score"], flat_map=result["flat_map"])
                print(json.dumps(record, allow_nan=False), file=out)
                if i % 100 == 0:
                    out.flush()
                    print(i, "/", len(rows), flush=True)
    print("Candidate validation only:", len(rows), "images. No training or holdout use.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.out)
