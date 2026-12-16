"""Members 1/3. Cache training/validation activations for a frozen shared backbone."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

from src.preprocessing import build_global_view, normalize_view, decode_image, MAX_BYTES
from src.patch_extraction import build_local_views

ROOT = Path("data/supervised")
CACHE = Path("outputs/screen")
BASES = {"fp32": Path("models/model_fp32.onnx"), "int8": Path("models/model_int8_qdq.onnx")}
CONDITIONS = ("original", "jpeg75", "half_size", "webp85")
# Quarantine the new groups with cross-split near matches. Apply before
# fitting, calibrating or evaluating. The feature cache still indexes all rows.
QUARANTINE = {"hdr_1125_20151225_165419_371", "hdr_0132_20161016_151514_409"}
CONTROLS = {"mobile": Path("data/mobile"), "camera": Path("data/camera")}


def development(root):
    manifest = root / "development.csv"
    with manifest.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(r["split"] not in ("train", "val") or r["audit_status"] != "accepted"
                       for r in rows):
        raise ValueError("Expected reviewed development images only")
    return rows, hashlib.sha256(manifest.read_bytes()).hexdigest()


def reviewed_development(meta):
    dev, digest = development(ROOT)
    if meta["development_sha256"] != digest:
        raise ValueError("Development manifest changed")
    origins = {}
    for name, folder in CONTROLS.items():
        if not meta.get(name+"_sha256"):
            continue
        controls, other = development(folder)
        if other != meta[name+"_sha256"]:
            raise ValueError("Control manifest changed")
        origins.update({r["image_id"]: folder for r in controls})
        dev += [r for r in controls if r["group_id"] not in meta.get("excluded_groups", [])]
        digest = hashlib.sha256((digest + ":" + other).encode()).hexdigest()
    return dev, digest, origins


def backbone(variant):
    path = BASES[variant]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != path.with_suffix(".onnx.sha256").read_text().split()[0]:
        raise ValueError("Backbone checksum mismatch")
    model = onnx.load_from_string(data)
    hidden = [node for node in model.graph.node if node.op_type == "Gemm"][-1].input[0]
    return onnx.utils.Extractor(onnx.shape_inference.infer_shapes(model)).extract_model(["views"], [hidden])


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def checked_bytes(root, row):
    path = (root / row["relative_path"]).resolve()
    if not path.is_relative_to(root.resolve()) or path.stat().st_size > MAX_BYTES:
        raise ValueError("Invalid image path or size")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Image changed")
    return data


def checked_image(root, row):
    return decode_image(checked_bytes(root, row))


def transform(image, condition, *, jpeg_quality=75):
    if condition == "original":
        return image
    if condition == "half_size":
        return image.resize(tuple(max(1, x//2) for x in image.size), Image.Resampling.BILINEAR)
    fmt, quality = {"jpeg75": ("JPEG", jpeg_quality), "webp85": ("WEBP", 85)}[condition]
    stream = io.BytesIO()
    image.save(stream, fmt, quality=quality)
    return decode_image(stream.getvalue())


def cache(root, out, kinds, conditions, workers):
    rows, digest = development(root)
    out.mkdir(exist_ok=True, parents=True)
    sessions = {k: session(backbone(k)) for k in kinds if k in BASES}
    if "native" in kinds:
        from src.forensics import context
        kinds = [*kinds, "edges"]
    for condition in conditions:
        dest = {k: out / f"{k}-{condition}.npz" for k in kinds}
        if any(p.exists() for p in dest.values()):
            raise FileExistsError("Use a new directory or select uncached variants")
        start = time.monotonic()

        def process(row):
            # Match high-quality JPEG histories across camera and generated
            # training images. Validation and test always use the fixed quality.
            quality = 75
            if row["split"] == "train" and row["source"].startswith("HDR+"):
                quality = (85, 90, 95, 98)[int(row["sha256"][:2], 16) % 4]
            image = transform(checked_image(root, row), condition, jpeg_quality=quality)
            result = {}
            if sessions:
                views = [build_global_view(image), *build_local_views(image)]
                batch = np.stack([normalize_view(v) for v in views])
                for kind, runtime in sessions.items():
                    result[kind] = runtime.run(None, {"views": batch})[0]
            if "native" in kinds:
                features = context(image)
                result["native"] = features[None, :-5]
                result["edges"] = features[None, -5:]
            return result

        data = {k: [] for k in kinds}
        with ThreadPoolExecutor(workers) as pool:
            for i, result in enumerate(pool.map(process, rows), 1):
                for kind, arr in result.items():
                    data[kind].append(arr)
                if i % 500 == 0:
                    print(condition, i, round(time.monotonic()-start, 1), flush=True)
        for kind, path in dest.items():
            np.savez(path, x=np.vstack(data[kind]), counts=[len(a) for a in data[kind]], manifest=digest)
            print(path, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=CACHE)
    p.add_argument("--kinds", nargs="+", choices=[*BASES, "native"], default=["int8", "native"])
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    cache(a.root, a.out, a.kinds, a.conditions, a.workers)
