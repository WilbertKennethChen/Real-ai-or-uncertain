from pathlib import Path
import pandas as pd

root = Path("data/audit")
assignments = root / "team_assignments_v2"
returns = root / "team_returns"
returns.mkdir(exist_ok=True)

initial = pd.read_csv(
    "reports/grouped_preliminary_manifest.csv",
    dtype=str,
    keep_default_na=False
)

originals = pd.read_csv(
    "reports/paired_original_candidates.csv",
    dtype=str,
    keep_default_na=False
)

originals["audit_category"] = originals["candidate_subtype"]

frames = []

valid_statuses = {
    "pending", "eligible", "excluded", "needs_review"
}

valid_materiality = {
    "pending", "material",
    "content_preserving", "uncertain"
}

for member in [1, 3, 4, 5, 6]:
    name = f"member_{member}_audit.csv"

    assigned = pd.read_csv(
        assignments / name,
        dtype=str,
        keep_default_na=False
    )

    path = returns / name
    if not path.exists():
        path = assignments / name

    df = pd.read_csv(
        path, dtype=str, keep_default_na=False
    )

    assert len(df) == 40
    assert df["image_id"].is_unique
    assert set(df["image_id"]) == set(assigned["image_id"])
    assert set(df["human_visual_status"]) <= valid_statuses

    expected = assigned.set_index("image_id")

    for _, r in df.iterrows():
        assert r["category"] == expected.loc[
            r["image_id"], "category"
        ]
        assert r["human_reviewer"] == f"member_{member}"

        if r["category"] in {
            "edited_photo", "edited_document"
        }:
            assert r["original_visual_status"] in valid_statuses
            assert r["edit_materiality"] in valid_materiality
        else:
            assert r["original_visual_status"] == "not_applicable"
            assert r["edit_materiality"] == "not_applicable"

    frames.append(df)

team = pd.concat(frames, ignore_index=True)

assert len(team) == 200
assert team["image_id"].is_unique

team = team.set_index("image_id")

for i, r in initial.iterrows():
    iid = r["image_id"]

    if iid in team.index:
        for col in [
            "human_visual_status",
            "human_reviewer",
            "human_reason",
            "edit_materiality"
        ]:
            initial.loc[i, col] = team.loc[iid, col]

for i, r in originals.iterrows():
    parent = team.loc[r["paired_edited_id"]]

    originals.loc[i, "human_visual_status"] = (
        parent["original_visual_status"]
    )

    originals.loc[i, "human_reviewer"] = (
        parent["human_reviewer"]
    )

    originals.loc[i, "human_reason"] = (
        parent["original_review_reason"]
    )

result = pd.concat(
    [initial, originals],
    ignore_index=True
).fillna("")

assert len(result) == 400
assert result["image_id"].is_unique

result["audit_status"] = "needs_review"

excluded = (
    result["human_visual_status"] == "excluded"
) | (
    result["status"] == "excluded"
)

result.loc[excluded, "audit_status"] = "excluded"

coco = pd.read_csv(
    "reports/coco_license_screened.csv",
    dtype=str,
    keep_default_na=False
)

hold = coco[
    coco["pilot_license_status"] == "hold_no_derivatives"
]

hold_ids = set(hold["image_id"]) | set(hold["paired_edited_id"])

result["license_hold"] = result["image_id"].isin(hold_ids)

result["training_ready"] = False
result["split"] = "unassigned"

result.to_csv(
    "reports/consolidated_audit.csv",
    index=False
)

print("\n=== CONSOLIDATED AUDIT ===")
print("Total candidates:", len(result))

print("\nHuman visual status:")
print(result["human_visual_status"].value_counts())

print("\nBy subtype:")
print(pd.crosstab(
    result["audit_category"],
    result["human_visual_status"]
))

print("\nLicense hold:", result["license_hold"].sum())
print("Training ready:", result["training_ready"].sum())

print("\nSaved: reports/consolidated_audit.csv")
