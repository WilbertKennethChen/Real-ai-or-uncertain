"""Member 2: manifest-backed training and evaluation datasets."""

from pathlib import Path
import csv
import hashlib

import torch
from torch.utils.data import Dataset

from .preprocessing import (
    decode_image,
    build_global_view,
    normalize_view,
)
from .patch_extraction import build_local_views


SEED = 42

SUBTYPE_LABELS = {
    "genuine_photo": 0,
    "generated_photo": 1,
    "edited_photo": 1,
    "genuine_scan": 0,
    "generated_document": 1,
    "edited_document": 1,
}

EDITED_SUBTYPES = {
    "edited_photo",
    "edited_document",
}

SPLITS = {"train", "val", "test", "external"}

REQUIRED_COLUMNS = {
    "image_id",
    "relative_path",
    "width",
    "height",
    "label",
    "subtype",
    "source",
    "source_revision",
    "group_id",
    "sha256",
    "provenance",
    "license",
    "split",
    "audit_status",
}


def read_manifest(manifest_path):
    with open(manifest_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        missing = REQUIRED_COLUMNS - set(
            reader.fieldnames or []
        )

        if missing:
            raise ValueError(
                f"Missing manifest columns: {sorted(missing)}"
            )

        rows = list(reader)

    seen_ids = set()
    hashes = set()
    group_splits = {}
    accepted = []

    for row in rows:
        iid = row["image_id"]

        if not iid or iid in seen_ids:
            raise ValueError(f"Invalid image ID: {iid}")

        seen_ids.add(iid)

        if row["audit_status"] not in {
            "accepted", "excluded", "needs_review"
        }:
            raise ValueError(f"Invalid audit status: {iid}")

        if row["audit_status"] != "accepted":
            continue

        if not (row.get("provenance") or "").strip() or row["provenance"] in {
            "unknown", "original_source_missing"
        }:
            raise ValueError(f"Missing provenance: {iid}")

        subtype = row["subtype"]
        label = int(row["label"])
        split = row["split"]
        group = row["group_id"]

        if SUBTYPE_LABELS.get(subtype) != label:
            raise ValueError(f"Invalid label: {iid}")

        if split not in SPLITS:
            raise ValueError(f"Invalid split: {iid}")

        if not group:
            raise ValueError(f"Missing group ID: {iid}")

        if group in group_splits:
            if group_splits[group] != split:
                raise ValueError(
                    f"Group leakage detected: {group}"
                )

        digest = row["sha256"].strip().lower()
        if digest and (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError(f"Invalid image digest: {iid}")
        if digest and digest in hashes:
            raise ValueError(f"Duplicate image digest: {iid}")
        hashes.add(digest)
        group_splits[group] = split
        row["label"] = label
        accepted.append(row)

    return accepted


def resolve_path(root, relative_path):
    root = Path(root).resolve()
    path = (root / relative_path).resolve()

    if Path(relative_path).is_absolute():
        raise ValueError("Absolute paths are not allowed")

    if not path.is_relative_to(root):
        raise ValueError("Path outside dataset root")

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


def view_tensor(view):
    return torch.from_numpy(normalize_view(view))


def load_image(root, row):
    path = resolve_path(root, row["relative_path"])
    if row.get("sha256"):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"].strip().lower():
                raise ValueError("Image does not match manifest")
    return decode_image(path)


class ViewDataset(Dataset):
    """Training dataset yielding (view_tensor, float_label)."""

    def __init__(
        self,
        manifest_path,
        root=".",
        include_local=True,
        local_labeler=None,
    ):
        self.root = Path(root).resolve()

        self.rows = [
            r for r in read_manifest(manifest_path)
            if r["split"] == "train"
        ]

        if not self.rows:
            raise ValueError("No accepted training images")

        self.records = []

        for i, row in enumerate(self.rows):
            self.records.append({
                "row_index": i,
                "view_type": "global",
                "local_index": None,
                "label": row["label"],
            })

            if not include_local:
                continue

            edited = row["subtype"] in EDITED_SUBTYPES

            if edited and local_labeler is None:
                continue

            image = load_image(self.root, row)

            for j, view in enumerate(build_local_views(image)):
                label = (
                    local_labeler(row, view)
                    if edited else row["label"]
                )

                if label is None:
                    continue

                if label not in (0, 1):
                    raise ValueError("Invalid local label")

                self.records.append({
                    "row_index": i,
                    "view_type": "local",
                    "local_index": j,
                    "label": label,
                })

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        row = self.rows[record["row_index"]]

        image = load_image(self.root, row)

        if record["view_type"] == "global":
            view = build_global_view(image)
        else:
            view = build_local_views(image)[
                record["local_index"]
            ]

        label = torch.tensor(
            float(record["label"]),
            dtype=torch.float32,
        )

        return view_tensor(view), label


def build_eval_samples(
    manifest_path,
    root=".",
    split="val",
):
    """Build Member 1's image-level evaluation samples."""

    from .train import ImageViewsSample

    if split not in {"val", "test", "external"}:
        raise ValueError("Invalid evaluation split")

    samples = []

    for row in read_manifest(manifest_path):
        if row["split"] != split:
            continue

        image = load_image(root, row)

        samples.append(ImageViewsSample(
            image_id=row["image_id"],
            group_id=row["group_id"],
            split=row["split"],
            label=row["label"],
            subtype=row["subtype"],
            global_view=view_tensor(
                build_global_view(image)
            ),
            local_views=[
                view_tensor(v)
                for v in build_local_views(image)
            ],
        ))

    return samples
