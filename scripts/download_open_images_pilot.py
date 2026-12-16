from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from PIL import Image, ImageOps, ImageDraw
import pandas as pd
import hashlib
import subprocess
import re
import io
import time

assert subprocess.check_output(
    ["git", "branch", "--show-current"],
    text=True
).strip() == "member-2-data"

root = Path("data/audit/open_images")
image_dir = root / "images"
sheet_dir = root / "contact_sheets"

image_dir.mkdir(parents=True, exist_ok=True)
sheet_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    "data/raw/open_images/priority_candidates.csv",
    dtype=str,
    keep_default_na=False
)

def process(row):
    iid = row["ImageID"]

    if not re.fullmatch(r"[0-9a-f]{16}", iid):
        raise ValueError(f"Invalid image ID: {iid}")

    path = image_dir / f"{iid}.jpg"

    url = (
        "https://open-images-dataset.s3.amazonaws.com/"
        f"validation/{iid}.jpg"
    )

    for attempt in range(3):
        try:
            if path.exists():
                raw = path.read_bytes()
            else:
                with urlopen(url, timeout=45) as response:
                    raw = response.read(20_000_001)

            if len(raw) > 20_000_000:
                raise ValueError("Image exceeds size limit")

            with Image.open(io.BytesIO(raw)) as im:
                im.verify()

            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                width, height = ImageOps.exif_transpose(im).size

            if not path.exists():
                path.write_bytes(raw)

            return {
                **row,
                "image_id": f"oi_{iid}",
                "path": str(path),
                "dataset": "Open Images",
                "source_subset": "validation",
                "download_url": url,
                "width": width,
                "height": height,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "download_status": "success",
                "human_visual_status": "pending",
                "audit_status": "needs_review",
                "training_ready": False
            }

        except Exception as exc:
            error = str(exc)
            time.sleep(attempt + 1)

    return {
        **row,
        "image_id": f"oi_{iid}",
        "download_status": "failed",
        "error": error,
        "training_ready": False
    }

records = []

with ThreadPoolExecutor(max_workers=6) as executor:
    for i, result in enumerate(
        executor.map(process, df.to_dict("records")), 1
    ):
        records.append(result)
        print(
            f"[{i}/{len(df)}]",
            result["image_id"],
            result["download_status"]
        )

result = pd.DataFrame(records)
result.to_csv(root / "download_results.csv", index=False)

good = result[
    result["download_status"] == "success"
].copy()

good = good.drop_duplicates("sha256")

good["sheet"] = ""
good["position"] = 0

for start in range(0, len(good), 20):
    batch = good.iloc[start:start + 20]

    canvas = Image.new("RGB", (1200, 1100), "white")
    draw = ImageDraw.Draw(canvas)

    sheet = f"sheet_{start // 20 + 1:02d}.jpg"

    for j, (idx, row) in enumerate(batch.iterrows()):
        x = (j % 4) * 300
        y = (j // 4) * 220

        with Image.open(row["path"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((280, 185))

            canvas.paste(
                im,
                (x + (300 - im.width) // 2, y + 5)
            )

        draw.text(
            (x + 8, y + 192),
            f"{j + 1}. {row['ImageID']}",
            fill="black"
        )

        good.loc[idx, "sheet"] = sheet
        good.loc[idx, "position"] = j + 1

    canvas.save(sheet_dir / sheet, quality=92)

good.to_csv(root / "candidates.csv", index=False)

print("\n=== OPEN IMAGES PILOT ===")
print("Requested:", len(df))
print("Downloaded:", (result["download_status"] == "success").sum())
print("Unique valid images:", len(good))
print("Failed:", (result["download_status"] == "failed").sum())
print("Contact sheets:", (len(good) + 19) // 20)
print("Training ready: 0")
print("Saved:", root / "candidates.csv")
