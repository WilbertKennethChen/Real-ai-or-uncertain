"""Compare whole-image and whole-image-plus-patches CPU inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

from .patch_extraction import build_local_views
from .preprocessing import build_global_view, decode_image, normalize_view

Scorer = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Submission:
    image_id: str
    source: Path | bytes
    metadata: dict = field(default_factory=dict)


def score_image(source: Path | bytes, scorer: Scorer, *, local: bool) -> dict:
    start = perf_counter()
    image = decode_image(source)
    patches = build_local_views(image) if local else []
    views = [build_global_view(image), *patches]
    inputs = np.stack([normalize_view(view) for view in views])
    logits = np.asarray(scorer(inputs))
    if logits.shape not in ((len(views),), (len(views), 1)) or not np.isfinite(logits).all():
        raise ValueError("The model must return one finite logit per view")
    global_logit, *local_logits = logits.reshape(-1).tolist()
    image_logit = max([global_logit, *local_logits])
    elapsed_ms = (perf_counter() - start) * 1000
    return {
        "global_logit": global_logit,
        "local_logits": local_logits,
        "image_logit": image_logit,
        "patch_count": len(patches),
        "local_boxes_original": [patch.original_box for patch in patches],
        "elapsed_ms": elapsed_ms,
    }


def run_comparison(samples: list[Submission], scorer: Scorer, *, warmup: int) -> tuple[list[dict], dict]:
    if not samples or warmup < 0:
        raise ValueError("Provide at least one image and a nonnegative warm-up count")
    for sample in samples[:warmup]:
        score_image(sample.source, scorer, local=False)
        score_image(sample.source, scorer, local=True)

    rows = []
    for index, sample in enumerate(samples):
        try:
            modes = (False, True) if index % 2 == 0 else (True, False)
            results = {mode: score_image(sample.source, scorer, local=mode) for mode in modes}
        except ValueError as exc:
            raise ValueError(f"{sample.image_id}: {exc}") from exc
        whole_only, with_patches = results[False], results[True]
        rows.append({
            **sample.metadata,
            "image_id": sample.image_id,
            **with_patches,
            "global_only_logit": whole_only["image_logit"],
            "global_only_elapsed_ms": whole_only["elapsed_ms"],
        })

    summary = {"timed_images": len(rows), "warmup_images": min(warmup, len(samples))}
    for mode, field_name in (("whole_image", "global_only_elapsed_ms"), ("whole_image_plus_patches", "elapsed_ms")):
        p50, p95 = np.percentile([row[field_name] for row in rows], [50, 95]).tolist()
        summary[mode] = {"p50_ms": p50, "p95_ms": p95}
    return rows, summary


def load_validation_manifest(path: Path, data_root: Path) -> list[Submission]:
    return load_manifest(path, data_root, "val")


def load_manifest(path: Path, data_root: Path, split: str) -> list[Submission]:
    if split not in ("val", "test", "external"):
        raise ValueError("Choose val, test or external")
    selected = split
    group_splits = {}
    id_splits = {}
    digests = set()
    samples = []
    seen_ids = set()
    data_root = data_root.resolve()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or ())
        required = {"image_id", "group_id", "split", "label", "subtype"}
        if "relative_path" in columns or "image_path" not in columns:
            path_column = "relative_path"
            required.add("audit_status")
        else:
            if split != "val":
                raise ValueError("Holdouts require relative_path and audit_status")
            path_column, selected = "image_path", "validation"
        required.add(path_column)
        missing = required - columns
        if missing:
            raise ValueError(f"Missing manifest columns: {', '.join(sorted(missing))}")
        for row in reader:
            if row.get("audit_status", "accepted") != "accepted":
                continue
            if path_column == "relative_path":
                digest = row.get("sha256", "").strip().lower()
                if digest and digest in digests:
                    raise ValueError("Repeated image hash in accepted manifest rows")
                digests.add(digest)
                for field, index in (("group_id", group_splits), ("image_id", id_splits)):
                    key = (row[field] or "").strip()
                    if not key or index.setdefault(key, row["split"]) != row["split"]:
                        raise ValueError(f"Missing {field} or overlap across splits: {key!r}")
            if row["split"] != selected:
                continue
            image_id = row["image_id"]
            if not image_id or image_id in seen_ids:
                raise ValueError(f"Missing or repeated {selected} image_id: {image_id!r}")
            if row["label"] not in ("0", "1"):
                raise ValueError(f"{image_id}: {selected} label must be 0 or 1")
            relative_path = Path(row[path_column] or "")
            if not relative_path.parts or relative_path.anchor or ".." in relative_path.parts:
                raise ValueError(f"{image_id}: expected a path relative to the dataset root")
            image_path = (data_root / relative_path).resolve()
            if not image_path.is_relative_to(data_root):
                raise ValueError(f"{image_id}: image path resolves outside the dataset root")
            if path_column == "relative_path" and digest:
                with image_path.open("rb") as f:
                    actual = hashlib.file_digest(f, "sha256").hexdigest()
                if actual != digest:
                    raise ValueError(f"{image_id}: image digest mismatch")
            seen_ids.add(image_id)
            samples.append(Submission(image_id, image_path, {
                "group_id": row["group_id"],
                "split": row["split"],
                "label": int(row["label"]),
                "subtype": row["subtype"],
                **{k: row[k] for k in ("generator", "generator_family", "source", "device",
                                       "area_bucket", "condition") if row.get(k)},
                **{k: int(row[k]) for k in ("width", "height") if row.get(k)},
            }))
    if not samples:
        raise ValueError(f"The manifest contains no accepted {selected} images")
    return samples


def fixture_images() -> list[Submission]:
    samples = []
    for index, size in enumerate(((620, 240), (240, 620), (560, 560), (224, 224), (120, 85))):
        image = Image.new("RGB", size, (210, 210, 200))
        width, height = image.size
        ImageDraw.Draw(image).rectangle((width - 30, height - 24, width - 1, height - 1), fill=(240, 20, 20))
        with BytesIO() as stream:
            image.save(stream, "PNG")
            samples.append(Submission(f"fixture-{index + 1}", stream.getvalue()))
    return samples


def _model_weights(checkpoint: dict) -> dict:
    """Read Member 1's wrapper and map its backbone keys to TorchVision keys."""
    weights = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
    if not isinstance(weights, dict) or not weights or not all(isinstance(key, str) for key in weights):
        raise ValueError("Expected a non-empty model state dict with string keys")
    if all(key.startswith("backbone.") for key in weights):
        return {key.removeprefix("backbone."): value for key, value in weights.items()}
    return weights


def load_cpu_checkpoint(path: Path, threads: int) -> tuple[Scorer, str]:
    import torch
    from torchvision.models import mobilenet_v3_small

    torch.set_num_threads(threads)
    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a PyTorch state-dict checkpoint")
    model.load_state_dict(_model_weights(checkpoint))
    model.eval()

    @torch.inference_mode()
    def score(inputs: np.ndarray) -> np.ndarray:
        return model(torch.from_numpy(inputs)).numpy()

    return score, str(torch.__version__)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Run generated images through a fixture scorer")
    mode.add_argument("--manifest", type=Path, help="CSV manifest for one selected split")
    parser.add_argument("--split", choices=("val", "test", "external"), default="val")
    parser.add_argument("--expected-images", type=int, help="Check the accepted count before inference")
    parser.add_argument("--checkpoint", type=Path, help="MobileNetV3-Small checkpoint or ONNX export")
    parser.add_argument("--data-root", type=Path, help="Defaults to the manifest directory")
    parser.add_argument("--warmup", type=int, help="Defaults to 2 for smoke mode and 20 otherwise")
    parser.add_argument("--threads", type=int, default=1, help="CPU inference threads")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/member3"))
    args = parser.parse_args()
    if args.smoke and (args.split != "val" or args.expected_images is not None):
        parser.error("Smoke mode uses fixtures only")
    if args.expected_images is not None and args.expected_images <= 0:
        parser.error("--expected-images must be positive")
    run_type = "smoke" if args.smoke else ("validation" if args.split == "val" else args.split)
    report_dir = args.output_dir / run_type
    if run_type in ("test", "external") and report_dir.exists():
        parser.error("Choose a fresh --output-dir to preserve earlier holdout runs")
    if args.threads <= 0:
        parser.error("--threads must be positive")
    warmup = args.warmup if args.warmup is not None else (2 if args.smoke else 20)
    if warmup < 0:
        parser.error("--warmup must be nonnegative")

    metadata = {
        "run_id": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "run_type": run_type,
        "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER") or platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
    }
    if args.smoke:
        samples = fixture_images()

        def scorer(inputs: np.ndarray) -> np.ndarray:
            return inputs.mean(axis=(1, 2, 3))
    else:
        if args.checkpoint is None:
            parser.error("--manifest requires --checkpoint")
        if args.checkpoint.stem in {"detail", "detail_int8", "detail_mixed"}:
            parser.error("Detail models require native preprocessing. Use scripts.score_detail")
        samples = load_manifest(args.manifest, args.data_root or args.manifest.parent, args.split)
        if args.expected_images is not None and len(samples) != args.expected_images:
            parser.error(f"Expected {args.expected_images} accepted images, found {len(samples)}")
        if args.checkpoint.suffix.lower() == ".onnx":
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = args.threads
            session = ort.InferenceSession(str(args.checkpoint), options, providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name

            def scorer(inputs):
                return session.run(None, {input_name: inputs})[0]

            metadata["onnxruntime"] = ort.__version__
        else:
            scorer, version = load_cpu_checkpoint(args.checkpoint, args.threads)
            metadata["pytorch"] = version
        metadata.update({
            "threads": args.threads,
            "manifest_version": file_sha256(args.manifest),
            "model_version": file_sha256(args.checkpoint),
        })

    rows, summary = run_comparison(samples, scorer, warmup=warmup)
    report_dir.mkdir(parents=True, exist_ok=run_type in ("validation", "smoke"))
    output_rows = report_dir / "scores.jsonl"
    with output_rows.open("w", encoding="utf-8") as stream:
        for row in rows:
            row.update({key: metadata[key] for key in ("run_id", "manifest_version", "model_version") if key in metadata})
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summary.update(metadata)
    summary["timed_stages"] = "decode, views, normalization, inference, max aggregation"
    report = json.dumps(summary, indent=2, allow_nan=False)
    (report_dir / "benchmark.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"Saved scores and timing report to {report_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
