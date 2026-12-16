"""FP32 ONNX export, PyTorch/ONNXRuntime parity check, and static INT8 QDQ quantization scaffold."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

from src.model import AuthenticityDetector, build_model
from src.train import compute_file_sha256, load_checkpoint


logger = logging.getLogger(__name__)

INPUT_NAME = "views"
OUTPUT_NAME = "logits"
DEFAULT_OPSET_VERSION = 17
IMAGE_SIZE = 224


def export_fp32_onnx(
    model: AuthenticityDetector,
    output_path: Path | str,
    opset_version: int = DEFAULT_OPSET_VERSION,
) -> dict[str, Any]:
    """Export ``AuthenticityDetector`` to FP32 ONNX with dynamic batch axis and fixed 224x224 spatial dims."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = model.to("cpu").eval()
    dummy_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": [INPUT_NAME],
        "output_names": [OUTPUT_NAME],
        "dynamic_axes": {
            INPUT_NAME: {0: "batch_size"},
            OUTPUT_NAME: {0: "batch_size"},
        },
    }
    # Force the stable TorchScript ONNX exporter when PyTorch defaults to dynamo=True
    try:
        torch.onnx.export(cpu_model, dummy_input, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(cpu_model, dummy_input, str(out_path), **export_kwargs)

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    sha256 = compute_file_sha256(out_path)
    sha_path = out_path.with_suffix(out_path.suffix + ".sha256")
    sha_path.write_text(f"{sha256}  {out_path.name}\n", encoding="utf-8")

    size_bytes = out_path.stat().st_size
    return {
        "onnx_path": str(out_path),
        "opset_version": opset_version,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "size_mb_decimal": round(size_bytes / 1_000_000, 4),
    }


@torch.no_grad()
def verify_onnx_parity(
    model: AuthenticityDetector,
    onnx_path: Path | str,
    batch_sizes: Sequence[int] = (1, 4),
    atol: float = 1e-5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run identical dummy batches through PyTorch and ONNX Runtime and assert parity."""
    cpu_model = model.to("cpu").eval()
    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    generator = torch.Generator().manual_seed(seed)

    per_batch: dict[str, dict[str, float]] = {}
    worst_max_diff = 0.0

    for batch_size in batch_sizes:
        dummy = torch.randn(
            batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32, generator=generator
        )
        pt_logits = cpu_model(dummy).cpu().numpy()
        ort_logits = session.run([OUTPUT_NAME], {INPUT_NAME: dummy.numpy()})[0]

        if pt_logits.shape != ort_logits.shape:
            raise AssertionError(
                f"Shape mismatch for batch_size={batch_size}: PyTorch {pt_logits.shape} vs ORT {ort_logits.shape}"
            )
        diff = np.abs(pt_logits - ort_logits)
        max_diff = float(diff.max())
        mean_diff = float(diff.mean())
        worst_max_diff = max(worst_max_diff, max_diff)
        per_batch[str(batch_size)] = {
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
        }
        if max_diff > atol:
            raise AssertionError(
                f"ONNX parity failed for batch_size={batch_size}: max_abs_diff={max_diff:.3e} > atol={atol:.3e}"
            )

    return {
        "passed": True,
        "atol": atol,
        "worst_max_abs_diff": worst_max_diff,
        "per_batch": per_batch,
    }


class ViewCalibrationDataReader(CalibrationDataReader):
    """CalibrationDataReader feeding representative ``(B, 3, 224, 224)`` float32 views for static INT8 QDQ."""

    def __init__(
        self,
        views: Iterable[torch.Tensor | np.ndarray],
        input_name: str = INPUT_NAME,
        max_views: int = 512,
    ) -> None:
        self.input_name = input_name
        self._batches: list[np.ndarray] = []

        collected = 0
        for item in views:
            arr = item.detach().cpu().numpy() if isinstance(item, torch.Tensor) else np.asarray(item)
            arr = arr.astype(np.float32, copy=False)
            if arr.ndim == 3:
                arr = arr[np.newaxis, ...]
            if arr.ndim != 4 or arr.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(
                    f"Expected view tensor of shape (3, {IMAGE_SIZE}, {IMAGE_SIZE}) or (B, 3, {IMAGE_SIZE}, {IMAGE_SIZE}), got {arr.shape}"
                )
            remaining = max_views - collected
            if remaining <= 0:
                break
            if arr.shape[0] > remaining:
                arr = arr[:remaining]
            self._batches.append(arr)
            collected += arr.shape[0]

        if not self._batches:
            raise ValueError("Calibration data reader received zero views")

        self.num_views = collected
        self._iter = iter(self._batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        batch = next(self._iter, None)
        if batch is None:
            return None
        return {self.input_name: batch}

    def rewind(self) -> None:
        self._iter = iter(self._batches)


def build_dummy_calibration_views(
    num_views: int = 512,
    batch_size: int = 16,
    seed: int = 42,
) -> list[np.ndarray]:
    """Generate synthetic calibration views for dry-running the INT8 QDQ quantization scaffold."""
    rng = np.random.default_rng(seed)
    batches: list[np.ndarray] = []
    remaining = num_views
    while remaining > 0:
        cur = min(batch_size, remaining)
        batches.append(
            rng.standard_normal((cur, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        )
        remaining -= cur
    return batches


def representative_views(manifest: Path, root: Path, count: int, seed: int):
    """Round-robin over training subtypes and alternate global and local views."""
    from collections import defaultdict
    import random
    from .dataset import read_manifest, resolve_path
    from .preprocessing import decode_image, build_global_view, normalize_view
    from .patch_extraction import build_local_views

    groups = defaultdict(list)
    for row in read_manifest(manifest):
        if row["split"] == "train":
            groups[row["subtype"]].append(row)
    if not groups or count <= 0:
        raise ValueError("Expected training data and a positive view count")
    rng = random.Random(seed)
    for rows in groups.values():
        rng.shuffle(rows)
    names = sorted(groups)
    batch = []
    for i in range(count):
        turn, position = divmod(i, len(names))
        rows = groups[names[position]]
        row = rows[(turn // 2) % len(rows)]
        image = decode_image(resolve_path(root, row["relative_path"]))
        patches = build_local_views(image) if turn % 2 else []
        view = rng.choice(patches) if patches else build_global_view(image)
        batch.append(normalize_view(view))
        if len(batch) == 16 or i == count - 1:
            yield np.stack(batch)
            batch.clear()


def quantize_static_int8_qdq(
    fp32_onnx_path: Path | str,
    int8_onnx_path: Path | str,
    calibration_views: Iterable[torch.Tensor | np.ndarray],
    max_views: int = 512,
    per_channel: bool = True,
) -> dict[str, Any]:
    """Quantize an FP32 ONNX model to static INT8 QDQ using representative calibration views."""
    fp32_path = Path(fp32_onnx_path)
    int8_path = Path(int8_onnx_path)
    int8_path.parent.mkdir(parents=True, exist_ok=True)

    reader = ViewCalibrationDataReader(
        calibration_views, input_name=INPUT_NAME, max_views=max_views
    )

    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
    )

    # Smoke-test the quantized model in ONNX Runtime with dynamic batch sizes
    session = ort.InferenceSession(
        str(int8_path), providers=["CPUExecutionProvider"]
    )
    for batch_size in (1, 4):
        dummy = np.zeros((batch_size, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        out = session.run([OUTPUT_NAME], {INPUT_NAME: dummy})[0]
        if out.shape != (batch_size, 1) or not np.all(np.isfinite(out)):
            raise RuntimeError(
                f"Quantized model produced invalid output for batch_size={batch_size}: shape={out.shape}"
            )

    sha256 = compute_file_sha256(int8_path)
    sha_path = int8_path.with_suffix(int8_path.suffix + ".sha256")
    sha_path.write_text(f"{sha256}  {int8_path.name}\n", encoding="utf-8")

    size_bytes = int8_path.stat().st_size
    size_mb_decimal = round(size_bytes / 1_000_000, 4)
    return {
        "int8_onnx_path": str(int8_path),
        "quant_format": "QDQ",
        "calibration_views_used": reader.num_views,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "size_mb_decimal": size_mb_decimal,
        "within_3mb_target": size_mb_decimal <= 3.0,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export AuthenticityDetector to FP32 ONNX, verify parity, and scaffold static INT8 QDQ."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to a trained .pth checkpoint. If omitted, uses a fresh model for dry-run testing.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Skip downloading IMAGENET1K_V1 weights when --checkpoint is omitted.",
    )
    parser.add_argument(
        "--fp32-out",
        type=Path,
        default=Path("outputs/export/model_fp32.onnx"),
    )
    parser.add_argument(
        "--int8-out",
        type=Path,
        default=None,
        help="Optional output path for static INT8 QDQ ONNX model.",
    )
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET_VERSION)
    parser.add_argument("--atol", type=float, default=1e-5)
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--calibration-manifest", type=Path)
    parser.add_argument("--data-root", type=Path)
    calibration.add_argument(
        "--dry-run-calibration",
        action="store_true",
        help="Use synthetic calibration views to test the INT8 QDQ scaffold.",
    )
    parser.add_argument("--num-calibration-views", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    args = parse_args(argv)

    if args.int8_out and not (args.dry_run_calibration or args.calibration_manifest):
        raise SystemExit("INT8 requires --calibration-manifest or --dry-run-calibration")
    if args.int8_out and args.int8_out.resolve() == args.fp32_out.resolve():
        raise SystemExit("Choose separate FP32 and INT8 output paths")
    if args.checkpoint is not None:
        model, _ = load_checkpoint(args.checkpoint, map_location="cpu", pretrained=False)
    else:
        model = build_model(pretrained=not args.no_pretrained, stage="head_only")

    fp32_info = export_fp32_onnx(model, args.fp32_out, opset_version=args.opset)
    parity_info = verify_onnx_parity(
        model, args.fp32_out, batch_sizes=(1, 4), atol=args.atol, seed=args.seed
    )

    summary: dict[str, Any] = {
        "fp32_export": fp32_info,
        "parity": parity_info,
    }

    if args.int8_out is not None:
        if args.calibration_manifest:
            summary["calibration_manifest_sha256"] = compute_file_sha256(args.calibration_manifest)
            calib_views = representative_views(
                args.calibration_manifest, args.data_root or args.calibration_manifest.parent,
                args.num_calibration_views, args.seed)
        else:
            summary["synthetic_calibration"] = True
            calib_views = build_dummy_calibration_views(
                num_views=args.num_calibration_views, seed=args.seed)
        summary["int8_qdq"] = quantize_static_int8_qdq(
            fp32_onnx_path=args.fp32_out,
            int8_onnx_path=args.int8_out,
            calibration_views=calib_views,
            max_views=args.num_calibration_views,
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
