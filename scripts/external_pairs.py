"""Member 2. Optional independent academic evaluation data, never training data.

RAISE (Dang-Nguyen et al., MMSys 2015), https://loki.disi.unitn.it/RAISE/
Synthbuster (Bammey, OJSP 2023), https://doi.org/10.5281/zenodo.10066460
Corresponding prompts link the pairs. These are not local edits. Use only for
non-commercial research under the upstream terms. No data is distributed here.
"""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.preprocessing import MAX_BYTES, decode_image

SOURCE = "Irma-5/Synthbuster_compressed"
REVISION = "1700f49972824b70c21eaf32fdb83ebc1989e134"
ROOT = Path("data/external_pairs")


def client():
    http = requests.Session()
    http.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
               status_forcelist=[429, 500, 502, 503, 504])))
    return http


def listing(folder):
    url = f"https://huggingface.co/api/datasets/{SOURCE}/tree/{REVISION}/orig/{folder}"
    with client() as http:
        response = http.get(url, timeout=30)
        response.raise_for_status()
        rows = response.json()
    return {Path(x["path"]).stem: x for x in rows if x["size"] <= MAX_BYTES
            and re.fullmatch(f"orig/{folder}/r[a-z0-9]+[.]png", x["path"])}


def fetch(item):
    group, label, info = item
    model = {"firefly": "Adobe Firefly", "dalle3": "DALL-E 3",
             "midjourney-v5": "Midjourney v5", "real": ""}[info["path"].split("/")[-2]]
    digest = info["lfs"]["oid"]
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid hash")
    path = ROOT / (digest+".png")
    if path.exists():
        data = path.read_bytes()
    else:
        url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REVISION}/" + info["path"]
        with client() as http, http.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            data = response.raw.read(MAX_BYTES+1)
    if len(data) != info["size"] or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum failure {group}")
    im = decode_image(data)
    if not path.exists():
        path.write_bytes(data)
    return dict(image_id=f"{group}_{label}", group_id="external_"+group, relative_path=path.name,
                width=im.width, height=im.height, sha256=digest, split="external", label=label,
                subtype="generated_photo" if label else "genuine_photo",
                source="Synthbuster" if label else "RAISE-1K", source_revision=REVISION,
                generator=("Firefly" if model == "Adobe Firefly" else model), generator_family=model,
                provenance=info["path"], license="academic evaluation only",
                audit_status="needs_review")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fresh", action="store_true",
                        help="Reserve disjoint prompts for two unseen photo generators")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    sources = [listing("real"), listing("fake/dalle3" if args.fresh else "fake/firefly")]
    ids = sorted(sources[0].keys() & sources[1].keys(),
                 key=lambda k: hashlib.sha256(("42:"+k).encode()).digest())
    if args.fresh:
        with (ROOT / "inventory.csv").open(encoding="utf-8") as f:
            seen = {r["group_id"] for r in csv.DictReader(f)}
        mj = listing("fake/midjourney-v5")
        ids = [k for k in ids if "external_"+k not in seen and k in mj]
        sources[1].update({k: mj[k] for k in ids[1::2]})
    if not 0 < args.pairs <= len(ids):
        raise ValueError("Invalid sample size")
    items = [(k, i, listing[k]) for k in ids[:args.pairs] for i, listing in enumerate(sources)]
    print("Pairs:", args.pairs, "total bytes:", sum(t["size"] for _, _, t in items), flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        rows = []
        for i, row in enumerate(pool.map(fetch, items), 1):
            rows.append(row)
            if i % 20 == 0:
                print(i, flush=True)
    name = "fresh.csv" if args.fresh else "inventory.csv"
    with (ROOT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
