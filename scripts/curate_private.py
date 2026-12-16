"""Member 2/4. Reproduce the local AI-assisted scope review without altering the ZIP.

The review is pinned to one inventory. For CF and Semi-Truths, strings encode the
accepted contact-sheet columns per row (0..9,a..j, width 20 or 10). Sheets follow
CSV order within source, selecting positives only. TGIF exclusions index positive
rows and Open Images exclusions index all its rows. Partner decisions travel
together. No pixels, prompts or personal identifiers are stored in the review.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.candidate_diagnostics import MANIFEST, validation_rows
from src.preprocessing import MAX_BYTES, decode_image
from src.scores import SUBTYPES

REVIEW = Path(__file__).with_name("scope_review.json")
WORK = Path("data/supervised")
FIELDS = ("image_id relative_path width height label subtype source source_revision group_id "
          "sha256 provenance license split audit_status inventory_audit_status asset_rights_status "
          "generator generator_family original_image_id edit_operation device area_bucket "
          "review_method dhash").split()


def positions(lines, width):
    return {i*width+int(c, 36) for i, line in enumerate(lines) for c in line}


def select(rows, review, test):
    validation_rows(rows)  # Check ID, hash and group isolation over the entire inventory.
    lookup = {r["image_id"]: r for r in rows}
    permitted = {"test"} if test else {"train", "val"}
    rows = [r for r in rows if r["proposed_split"] in permitted]
    chosen = set()
    photos = positions(review["photographic_cf"], 20)
    edits = positions(review["material_st"], 10)
    offsets = Counter()
    for r in rows:
        source, subtype = r["source"], r["subtype"]
        i = offsets[source, subtype]
        offsets[source, subtype] += 1
        if subtype not in SUBTYPES or int(r["label"]) != int(not subtype.startswith("genuine_")):
            raise ValueError("Label/subtype conflict")
        if subtype.startswith("edited_"):
            original = lookup[r["original_image_id"]]
            if (original["subtype"] != ("genuine_scan" if subtype == "edited_document" else "genuine_photo")
                    or any(original[k] != r[k] for k in ("group_id", "proposed_split", "width", "height"))):
                raise ValueError("Invalid original/edit pairing")
            if source == "semi-truths/Semi-Truths":
                if i not in edits or r["provider_qc"] != "True":
                    continue
            elif source == "TGIF2":
                if i in review["omit_tg"]:
                    continue
            elif source != "Scam-AI/AIForge-Doc-v2" or not r["edit_operation"]:
                continue
            chosen.add(original["image_id"])
        elif subtype == "generated_photo":
            if source != "OwensLab/CommunityForensics-Small" or i not in photos:
                continue
        elif subtype == "generated_document":
            if r["nano_ai_scope_status"] != "visually_in_scope":
                continue
        elif subtype == "genuine_photo":
            if source != "Open Images" or i in review["omit_oi"] or r["ai_visual_status"] == "needs_review":
                continue
        elif source not in ("Scam-AI/AIForge-Doc-v2", "FUNSD"):
            continue
        chosen.add(r["image_id"])
    selected = []
    for r in rows:
        if r["image_id"] not in chosen:
            continue
        if (r["audit_status"] == "excluded" or r["license_hold"] != "False"
                or r["technical_status"] != "pass" or r["cross_group_duplicate_hold"] != "False"
                or not r["license"] or r["provenance"] in ("", "original_source_missing")
                or (r["label"] == "1" and not r["generator"])):
            raise ValueError("Conflicting review evidence for " + r["image_id"])
        selected.append(r)
    return selected


def curate(archive, root, test=False):
    cfg = json.loads(REVIEW.read_text())
    phase = "test" if test else "development"
    if test and not Path("models/screen/policy.json").is_file():
        raise ValueError("Freeze the development policy before preparing the holdout")
    section = cfg[phase]
    root.mkdir(parents=True, exist_ok=True)
    images = root / "images"
    images.mkdir(exist_ok=True)
    with ZipFile(archive) as z:
        raw = z.read(MANIFEST)
        if hashlib.sha256(raw).hexdigest() != cfg["inventory_sha256"]:
            raise ValueError("Review belongs to a different inventory")
        rows = select(list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))), section, test)

        def process(row):
            path = row["relative_path"]
            if z.getinfo(path).file_size > MAX_BYTES:
                raise ValueError("Oversized archive member")
            data = z.read(path)
            digest = hashlib.sha256(data).hexdigest()
            if digest != row["sha256"]:
                raise ValueError("Image hash mismatch")
            im = decode_image(data)
            small = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
            dhash = np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()
            target = images / (digest + ".img")
            if not target.exists():
                target.write_bytes(data)
            elif hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError("Cached image changed")
            return dict(row, relative_path=target.relative_to(root).as_posix(),
                        width=im.width, height=im.height, dhash=dhash,
                        inventory_audit_status=row["audit_status"], audit_status="accepted",
                        split=row["proposed_split"], area_bucket="unknown",
                        review_method=cfg["reviewer"],
                        generator_family=row["generator_family_evidence"] or row["generator_family"])

        with ThreadPoolExecutor(5) as pool:
            checked = list(pool.map(process, rows))
    if test:
        with (root / "development.csv").open(encoding="utf-8") as f:
            previous = list(csv.DictReader(f))
    else:
        previous = []
    # Quarantine entire later groups with near matches across split boundaries.
    groups = set()
    seen = []
    for split in ("train", "val", "test"):
        batch = [r for r in previous + checked if r["split"] == split]
        for r in batch:
            h = int(r["dhash"], 16)
            if any((h ^ prev).bit_count() <= 4 for prev in seen):
                groups.add(r["group_id"])
        seen.extend(int(r["dhash"], 16) for r in batch if r["group_id"] not in groups)
    final = [r for r in checked if r["group_id"] not in groups]
    with (root / (phase + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(final)
    print("Quarantined groups:", len(groups))
    print(Counter((r["split"], r["subtype"]) for r in final))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--root", type=Path, default=WORK)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    curate(a.archive, a.root, a.test)
