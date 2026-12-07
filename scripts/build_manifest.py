"""Member 2: canonical manifest preparation."""

from pathlib import Path
import pandas as pd

df = pd.read_csv(
    "reports/consolidated_audit.csv",
    dtype=str,
    keep_default_na=False
)

licenses = pd.read_csv(
    "data/licenses.csv",
    dtype=str,
    keep_default_na=False
)

license_map = dict(zip(
    licenses["dataset"],
    licenses["license"]
))

SUBTYPE_LABELS = {
    "genuine_photo": 0,
    "generated_photo": 1,
    "edited_photo": 1,
    "genuine_scan": 0,
    "generated_document": 1,
    "edited_document": 1,
}

rows = []

for _, r in df.iterrows():
    subtype = r["candidate_subtype"]
    label = int(r["label"])

    assert SUBTYPE_LABELS[subtype] == label

    source = r["dataset"]

    revision = (
        r.get("dataset_revision", "")
        or r.get("revision", "")
    )

    provenance = (
        r.get("provenance_status", "")
        or "paired_original_source_recorded"
    )

    original_id = ""

    if subtype in {"edited_photo", "edited_document"}:
        original_id = r["image_id"] + "_original"

    rows.append({
        "image_id": r["image_id"],
        "relative_path": r["path"],
        "width": int(r["width"]),
        "height": int(r["height"]),
        "label": label,
        "subtype": subtype,
        "source": source,
        "source_revision": revision,
        "group_id": r["leakage_group_id"],
        "sha256": r["sha256"],
        "provenance": provenance,
        "license": license_map.get(source, ""),
        "split": "unassigned",
        "audit_status": r["audit_status"],
        "generator_family": "",
        "generator": r.get("generator", ""),
        "device": "",
        "template": "",
        "mask_path": r.get("mask_path", ""),
        "edit_operation": r.get("edit_operation", ""),
        "original_image_id": original_id,
        "edited_area_fraction": "",
        "source_asset_id": r.get("source_asset_id", ""),
        "source_dataset": r.get("source_dataset", ""),
        "human_visual_status": r["human_visual_status"],
        "human_reviewer": r.get("human_reviewer", ""),
        "edit_materiality": r.get("edit_materiality", ""),
        "license_hold": r["license_hold"],
        "asset_rights_status": "needs_review",
        "training_ready": False,
    })

manifest = pd.DataFrame(rows)

assert len(manifest) == 400
assert manifest["image_id"].is_unique
assert manifest["group_id"].ne("").all()

groups = manifest.set_index("image_id")["group_id"]

paired = manifest[
    manifest["original_image_id"] != ""
]

for _, r in paired.iterrows():
    assert r["original_image_id"] in groups.index
    assert (
        r["group_id"]
        == groups[r["original_image_id"]]
    )

output = Path("reports/canonical_manifest_draft.csv")
manifest.to_csv(output, index=False)

print("=== CANONICAL MANIFEST ===")
print("Candidates:", len(manifest))
print("Columns:", len(manifest.columns))
print("Unique groups:", manifest["group_id"].nunique())
print("Verified paired groups:", len(paired))

print("\nSubtype distribution:")
print(manifest["subtype"].value_counts())

print("\nAudit status:")
print(manifest["audit_status"].value_counts())

print("\nMissing dataset-level license:",
      manifest["license"].eq("").sum())

print("Training ready:", manifest["training_ready"].sum())
print("Saved:", output)
