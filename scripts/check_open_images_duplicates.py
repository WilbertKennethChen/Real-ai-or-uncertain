from pathlib import Path
from PIL import Image, ImageOps
import pandas as pd
import imagehash
import hashlib
import subprocess

assert subprocess.check_output(
    ["git", "branch", "--show-current"],
    text=True
).strip() == "member-2-data"

old = pd.read_csv(
    "reports/canonical_manifest_draft.csv",
    dtype=str,
    keep_default_na=False
)

new = pd.read_csv(
    "reports/open_images_human_review.csv",
    dtype=str,
    keep_default_na=False
)

assert len(old) == 400
assert len(new) == 100
assert old["image_id"].is_unique
assert new["image_id"].is_unique
assert not set(old["image_id"]) & set(new["image_id"])

root = Path.cwd().resolve()

def fingerprint(path, expected_sha):
    path = Path(path).resolve()

    assert path.is_relative_to(root)
    assert path.is_file(), path

    sha = hashlib.sha256(path.read_bytes()).hexdigest()

    assert sha == expected_sha, f"Hash mismatch: {path}"

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        phash = imagehash.phash(im, hash_size=8)

    return sha, phash

existing = []
incoming = []

for _, r in old.iterrows():
    sha, phash = fingerprint(
        r["relative_path"], r["sha256"]
    )

    existing.append({
        "id": r["image_id"],
        "sha": sha,
        "phash": phash
    })

print("Existing assets fingerprinted:", len(existing))

for _, r in new.iterrows():
    sha, phash = fingerprint(
        r["path"], r["sha256"]
    )

    incoming.append({
        "id": r["image_id"],
        "sha": sha,
        "phash": phash
    })

print("New assets fingerprinted:", len(incoming))

matches = []
comparisons = 0

for i, a in enumerate(incoming):
    for b in existing + incoming[:i]:

        comparisons += 1
        distance = a["phash"] - b["phash"]

        exact = a["sha"] == b["sha"]

        if exact or distance <= 6:
            matches.append({
                "image_id": a["id"],
                "matched_image_id": b["id"],
                "exact_duplicate": exact,
                "phash_distance": distance,
                "decision": "needs_review"
            })

result = pd.DataFrame(matches, columns=[
    "image_id",
    "matched_image_id",
    "exact_duplicate",
    "phash_distance",
    "decision"
])

path = "reports/open_images_duplicate_review.csv"

result.to_csv(path, index=False, mode="x")

print("\n=== DUPLICATE SCREENING ===")
print("Existing images:", len(existing))
print("New images:", len(incoming))
print("Total images:", len(existing) + len(incoming))
print("Comparisons:", comparisons)
print("Exact duplicate pairs:", result["exact_duplicate"].eq(True).sum())
print("Potential duplicate pairs:", len(result))
print("Saved:", path)

if len(result):
    print(result.to_string(index=False))
