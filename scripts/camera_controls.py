"""Member 2. Training-only HDR+ camera controls and text-to-image photographs.

Use the public raw-photo-assets archive at the pinned revision, under the
upstream terms. Only RGB derivatives are eligible for the screening model.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import re
import tarfile

import numpy as np
from PIL import Image

from scripts.external_pairs import client
from src.preprocessing import decode_image

SOURCE = "Liangzhi-Li/raw-photo-assets"
REV = "dbf4c8d9f8aa417ef51de10fea56686fa4fd852f"
BASE = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/"
API = f"https://huggingface.co/api/datasets/{SOURCE}/tree/{REV}/"
ARCHIVE = "f271bdeb3e60de3558969c0f7b2dab1221c8a652fbed88ab52fcafb2da3dbd57"
ROOT = Path("data/camera")
SCENE = r"(?:[a-zA-Z0-9]{4}|IMG)_[0-9]{8}_[0-9]{6}_[0-9]{3}"


def download(name, dest, checksum, limit):
    if not dest.is_file():
        with client() as http, http.get(BASE+name, stream=True, timeout=90) as r:
            r.raise_for_status()
            partial = dest.with_suffix(".partial")
            with partial.open("wb") as stream:
                for chunk in r.iter_content(1024**2):
                    if stream.tell()+len(chunk) > limit:
                        raise ValueError("Unexpected download size")
                    stream.write(chunk)
        partial.replace(dest)
    h = sha256()
    with dest.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    if h.hexdigest() != checksum:
        raise ValueError("Unexpected source bytes for " + name)


def listing(path):
    with client() as http:
        r = http.get(API+path, timeout=50)
        r.raise_for_status()
        return r.json()


def acquire():
    ROOT.mkdir(exist_ok=True, parents=True)

    def burst(folder):
        scene = folder["path"].split("/")[-1]
        if not re.fullmatch(SCENE, scene):
            raise ValueError("Unrecognized scene")
        if scene in OMIT:
            return scene
        if all((ROOT/(scene+"_"+f)).exists() for f in ("payload_ref.dng", "final.jpg")):
            return scene
        members = listing("hdrplus_subset/"+scene)
        for key in ("payload_ref.dng", "final.jpg"):
            item = next(i for i in members if i["path"] == f"hdrplus_subset/{scene}/{key}")
            download(item["path"], ROOT/(scene+"_"+key), item["lfs"]["oid"], 35_000_000)
        return scene

    with ThreadPoolExecutor(5) as pool:
        bursts = list(pool.submit(burst, f) for f in listing("hdrplus_subset"))
        path = ROOT / "synthetic.tar"
        download("generated_images/api_images_2026.tar", path, ARCHIVE, 1_180_037_120)
        print("Verified synthetic archive", flush=True)
        with tarfile.open(path, "r|") as tar:
            for member in tar:
                match = re.fullmatch(r"matched_fakes/("+SCENE+r")/(gen[01]|gptimg0)\.png", member.name)
                if not member.isfile() or not match:
                    continue
                dest = ROOT / ("_".join(match.groups())+".png")
                if not 0 < member.size <= 20_000_000:
                    raise ValueError("Invalid synthetic image size")
                data = tar.extractfile(member).read()
                if dest.exists() and dest.read_bytes() == data:
                    continue
                decode_image(data)
                dest.write_bytes(data)
        for i, work in enumerate(bursts, 1):
            work.result()
            if i % 20 == 0:
                print(i, "camera scenes", flush=True)


def render(path):
    import rawpy
    if path.with_suffix(".png").is_file():
        return
    with rawpy.imread(str(path)) as raw:
        camera = Image.fromarray(raw.postprocess(use_camera_wb=True, output_bps=8))
    # A native-resolution centre crop bounds encoded bytes without resampling.
    w, h = camera.size
    dx, dy = max(0, (w-2560+1)//2), max(0, (h-2048+1)//2)
    dest = path.with_suffix(".png")
    camera.crop((dx, dy, w-dx, h-dy)).save(dest, compress_level=1)


# Remove ambiguous, digital, document-like or uninformative content along
# with all related derivatives. Review used scene IDs before any scoring.
OMIT = {
    "0043_20161031_200342_877", "0272_20151216_001344_428", "1125_20151222_132529_652",
    "5a9e_20141008_114756_961", "6G7M_20150325_113322_882",
    "0009_20160702_114557_029", "0043_20160919_140427_359", "0158_20160702_164017_136",
    "0158_20160702_164245_275", "62CL_20150124_185418_341", "c483_20150901_211258_521",
    "c483_20150901_211303_855", "33TJ_20150820_164541_181",
}


def prepare():
    candidates = sorted([*ROOT.glob("*.jpg"), *ROOT.glob("*.png")])
    def record(file):
        scene = "_".join(file.name.split("_")[:4])
        if not re.fullmatch(SCENE, scene):
            raise ValueError("Unexpected scene")
        if scene in OMIT:
            return None
        device = scene.split("_")[0]
        val = sha256(("42:"+device).encode()).digest()[0] < 42
        synthetic = file.name.endswith(("gen0.png", "gen1.png", "gptimg0.png"))
        raw = file.name.endswith("payload_ref.png")
        # Retain exactly one rendering of each validation capture.
        if not synthetic and val and raw != bool(sha256(scene.encode()).digest()[0] % 2):
            return None
        data = file.read_bytes()
        im = decode_image(data)
        small = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
        h = np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()
        digest = sha256(data).hexdigest()
        return dict(image_id="camera_"+digest[:24], relative_path=file.name,
                    width=im.width, height=im.height, group_id="hdr_"+scene, sha256=digest,
                    dhash=h, subtype="generated_photo" if synthetic else "genuine_photo",
                    source="HDR+ scene generations" if synthetic else "HDR+ Burst",
                    split="val" if val else "train", label=int(synthetic), audit_status="accepted",
                    provenance=SOURCE, source_revision=REV, license="CC BY 4.0" if synthetic else "CC BY-SA",
                    generator=("GPT Image 2" if file.name.endswith("gptimg0.png") else "Gemini 2.5 Flash Image")
                              if synthetic else "",
                    generator_family=("GPT-Image" if file.name.endswith("gptimg0.png") else "Gemini")
                                     if synthetic else "",
                    review_method="AI-assisted", rendering="native RGB crop" if raw else "original")

    with ThreadPoolExecutor(4) as pool:
        rows = [r for r in pool.map(record, candidates) if r]
    if len({r["group_id"] for r in rows if not r["label"]}) != 144:
        raise ValueError("Incomplete camera cohort")
    if sum(r["label"] for r in rows) != 606:
        raise ValueError("Incomplete text-to-image cohort")
    with (ROOT/"development.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Camera records", len(rows), "validation", sum(r["split"] == "val" for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--render", action="store_true")
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    if args.prepare:
        prepare()
    elif args.render:
        with ThreadPoolExecutor(3) as executor:
            list(executor.map(render, sorted(ROOT.glob("*.dng"))))
    else:
        acquire()
