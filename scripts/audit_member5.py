"""Read-only Member 5 inventory and winning-patch checks. Only aggregates are public."""

from __future__ import annotations

import argparse
import io
from collections import Counter, defaultdict
from math import ceil, floor
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageChops, ImageOps

from scripts.check_member5_export import read_inventory, verified_bytes, view_module
from scripts.reproduce_member5 import M3, blob, require, table
from src.calibrate import load_scores, write_json


def rgb(archive, row):
    with Image.open(io.BytesIO(verified_bytes(archive, row))) as image:
        result = ImageOps.exif_transpose(image).convert("RGB")
    require(result.size == (int(row["width"]), int(row["height"])), "size mismatch")
    return result


def assignment(archive, inventory):
    selected = sorted((r for r in inventory.values() if r["human_reviewer"] == "member_5"),
                      key=lambda r: (r["group_id"], r["label"]))
    members = set(archive.namelist())
    records = []
    for r in selected:
        fields = ("image_id", "group_id", "label", "subtype", "source", "source_revision",
                  "provenance", "generator", "original_image_id", "proposed_split", "license",
                  "asset_rights_status", "human_visual_status", "audit_status")
        record = {k: r[k] for k in fields}
        record.update(mask_referenced=bool(r["mask_path"]), mask_in_zip=r["mask_path"] in members,
                      pixel_check="metadata_only", change_box=None)
        if r["proposed_split"] in ("train", "val"):
            image = rgb(archive, r)
            record["pixel_check"] = "sha256_and_size_match"
            if r["original_image_id"]:
                original = inventory[r["original_image_id"]]
                require(original["group_id"] == r["group_id"] and original["label"] == "0"
                        and original["proposed_split"] == r["proposed_split"], "bad pair")
                other = rgb(archive, original)
                require(other.size == image.size, "unaligned pair")
                record["change_box"] = ImageChops.difference(image, other).getbbox()
                require(record["change_box"], "identical edit")
        records.append(record)
    return records


def winning_patches(archive, inventory, rows, build_local_views):
    """Compare the exact RGB inputs after M3 resizing and cropping, without edit masks."""
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["group_id"]].append(row)
    tied = []
    for group, pair in sorted(pairs.items()):
        genuine, edited = sorted(pair, key=lambda r: r["label"])
        if genuine["image_logit"] != edited["image_logit"]:
            continue
        patches, images = [], []
        for r in (genuine, edited):
            source = inventory[r["image_id"]]
            require(source["proposed_split"] == r["split"] == "val"
                    and source["group_id"] == group and source["label"] == str(r["label"]),
                    "bad validation ID")
            i = r["local_logits"].index(r["image_logit"])
            images.append(rgb(archive, source))
            patch = build_local_views(images[-1])[i]
            require(list(patch.original_box) == r["local_boxes_original"][i], "crop mismatch")
            patches.append((i, patch.image.tobytes()))
        difference = ImageChops.difference(*images)
        box = patch.original_box
        # Half-open original coordinates. Expand fractional edges outwards.
        extent = (floor(box[0]), floor(box[1]), ceil(box[2]), ceil(box[3]))
        tied.append(dict(group_id=group, subtype=genuine["subtype"], patch=patches[0][0] + 1,
                         same_index=patches[0][0] == patches[1][0], equal_rgb=patches[0][1] == patches[1][1],
                         change_box=difference.getbbox(), winning_box=box,
                         changes_in_box=difference.crop(extent).getbbox() is not None))
    return tied


def audit(path: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    reference = out / "reference.jsonl"
    reference.write_bytes(blob(M3, "docs/member3/results/scores.jsonl"))
    with ZipFile(path) as archive:
        inventory, digest = read_inventory(archive)
        records = assignment(archive, inventory)
        ties = winning_patches(archive, inventory, load_scores(reference, "val"),
                               view_module().build_local_views)
    table(out / "assigned.csv", records)
    table(out / "ties.csv", ties)
    summary = dict(
        inventory_sha256=digest, assigned=len(records), groups=len({r["group_id"] for r in records}),
        proposed_splits=dict(Counter(r["proposed_split"] for r in records)),
        subtypes=dict(Counter(r["subtype"] for r in records)),
        checks=dict(Counter(r["pixel_check"] for r in records)),
        nonidentical_development_pairs=sum(bool(r["change_box"]) for r in records),
        missing_revision=sum(not r["source_revision"] for r in records),
        masks_referenced=sum(r["mask_referenced"] for r in records),
        masks_present=sum(r["mask_in_zip"] for r in records),
        tied_validation_pairs=dict(Counter(r["subtype"] for r in ties)),
        identical_winning_crops=sum(r["equal_rgb"] and r["same_index"] for r in ties),
        ties_with_changes_in_winning_box=sum(r["changes_in_box"] for r in ties),
    )
    write_json(out / "audit_summary.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", default=Path("outputs/member5/audit"), type=Path)
    args = parser.parse_args()
    audit(args.archive, args.out)
