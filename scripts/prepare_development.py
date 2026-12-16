"""Recover the team's development pairs from the private candidate inventory."""
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "docs/member4/results/mask_checks.csv"
COLUMNS = ("image_id relative_path width height label subtype source source_revision "
           "group_id sha256 provenance license split audit_status generator generator_family "
           "device original_image_id source_dataset asset_rights_status").split()


def select_pairs(rows, checks):
    by_id = {r["image_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate candidate ID")
    groups, hashes, selected = set(), set(), []
    for pair in checks:
        original, edit = (by_id[pair[key]] for key in ("original_id", "image_id"))
        group = edit["group_id"]
        if (not group or group in groups or group != original["group_id"]
                or edit["original_image_id"] != original["image_id"]
                or pair["split"] not in ("train", "val")
                or pair["aligned"] != "1"
                or (original["subtype"], edit["subtype"]) not in {
                    ("genuine_photo", "edited_photo"), ("genuine_scan", "edited_document")}):
            raise ValueError(f"Inconsistent pair {group}")
        groups.add(group)
        for label, row in enumerate((original, edit)):
            if (row["proposed_split"] != pair["split"] or row["label"] != str(label)
                    or row["sha256"] in hashes or not re.fullmatch("[0-9a-f]{64}", row["sha256"])):
                raise ValueError(f"Invalid split, label or duplicate digest in {group}")
            hashes.add(row["sha256"])
            # 'accepted' here denotes local experiment membership only.
            selected.append(dict(row, split=pair["split"], audit_status="accepted",
                                 inventory_audit_status=row["audit_status"]))
    return selected


def prepare(archive, destination):
    with zipfile.ZipFile(archive) as z, CHECKS.open(encoding="utf-8-sig") as checks:
        with z.open("reports/member2_final/approval_ready/manifest_with_audit.csv") as f:
            raw = f.read()
            review = json.loads((ROOT / "scripts/scope_review.json").read_text())
            if hashlib.sha256(raw).hexdigest() != review["inventory_sha256"]:
                raise ValueError("Unexpected legacy development inventory")
            inventory = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        rows = select_pairs(inventory, csv.DictReader(checks))
        if Counter(r["split"] for r in rows) != {"train": 550, "val": 116}:
            raise ValueError("Unexpected development split counts")
        destination.mkdir(parents=True, exist_ok=True)
        for row in rows:
            name = row["relative_path"]
            if z.getinfo(name).file_size > 20_000_000:
                raise ValueError("Oversized image")
            path = destination / (row["sha256"] + ".img")
            data = path.read_bytes() if path.exists() else z.read(name)
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Digest mismatch for {row['image_id']}")
            if not path.exists():
                path.write_bytes(data)
            row["relative_path"] = path.name
        with (destination / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS + ["inventory_audit_status"],
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print("Verified 550 training and 116 validation images in 333 pairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "data/development")
    args = parser.parse_args()
    prepare(args.archive, args.out)
