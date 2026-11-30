"""Fetch only the Open Images validation photos listed in the public review manifest."""

import argparse
import csv
import re
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from PIL import Image

ROOT = Path(__file__).parent
MANIFEST = ROOT / "data" / "open_images_review.csv"
DESTINATION = ROOT / "local" / "oi-images"


def fetch(image_id):
    path = DESTINATION / f"{image_id}.jpg"
    if path.exists():
        with Image.open(path) as image:
            image.verify()
        return
    url = f"https://open-images-dataset.s3.amazonaws.com/validation/{image_id}.jpg"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=25) as response:
                data = response.read(32 * 1024 * 1024)
            break
        except (HTTPError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(1)
    with Image.open(BytesIO(data)) as image:
        image.verify()
    path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    with MANIFEST.open(encoding="utf-8", newline="") as file:
        image_ids = sorted({row["image_id"] for row in csv.DictReader(file)})
    if not image_ids or any(not re.fullmatch(r"[0-9a-f]{16}", image_id) for image_id in image_ids):
        parser.error("Invalid Open Images IDs in the official review manifest")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, image_ids))
    except OSError as error:
        parser.exit(2, f"{error}\n")
    print(f"{len(image_ids)} public validation images ready")


if __name__ == "__main__":
    main()
