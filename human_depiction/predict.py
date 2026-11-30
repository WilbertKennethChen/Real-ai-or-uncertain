"""Classify a supplied human-like subject box in an RGB image."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

from .model import DEFAULT_MODEL, METADATA, QuantizedClassifier, download_model

SIZE = METADATA["input_shape"][1]
CONFIG = Path(__file__).with_name("config.json")


@dataclass(frozen=True)
class CropPolicy:
    expansion: float = 1.5
    resize: str = "letterbox"
    padding_rgb: tuple[int, int, int] = (128, 128, 128)
    physical_threshold: float = 0.30
    depicted_threshold: float = 0.90
    min_target_side: float | None = None

    def __post_init__(self):
        if not math.isfinite(self.expansion) or self.expansion < 1:
            raise ValueError("expansion must be finite and at least 1")
        if self.resize not in {"letterbox", "official-center"}:
            raise ValueError("Unknown resize method")
        if len(self.padding_rgb) != 3 or any(type(x) is not int or not 0 <= x <= 255 for x in self.padding_rgb):
            raise ValueError("padding_rgb must contain three RGB integers")
        object.__setattr__(self, "padding_rgb", tuple(self.padding_rgb))
        if not 0 <= self.physical_threshold < 0.5 <= self.depicted_threshold <= 1:
            raise ValueError("Expected 0 <= physical threshold < 0.5 <= depicted threshold <= 1")
        if self.min_target_side is not None and (
            not math.isfinite(self.min_target_side) or self.min_target_side <= 0
        ):
            raise ValueError("min_target_side must be positive and finite")

    def decision(self, score):
        if score <= self.physical_threshold:
            return "physical"
        if score >= self.depicted_threshold:
            return "depicted"
        return "uncertain"


def load_policy(path=CONFIG, **overrides):
    values = json.loads(path.read_text(encoding="utf-8"))
    values.update({key: value for key, value in overrides.items() if value is not None})
    return CropPolicy(**values)


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def parse_box(box):
    if isinstance(box, (str, bytes, dict)):
        return None
    try:
        values = tuple(float(value) for value in box)
    except (TypeError, ValueError, OverflowError):
        return None
    if len(values) != 4 or not all(map(math.isfinite, values)):
        return None
    return values


def crop_subject(image, box, policy):
    if box is None:
        return None, "invalid_box"
    height, width = image.shape[:2]
    x1, y1, x2, y2 = np.clip(box, 0, [width, height, width, height])
    if x1 >= x2 or y1 >= y2:
        return None, "invalid_box"
    if policy.min_target_side is not None and min(x2 - x1, y2 - y1) < policy.min_target_side:
        return None, "low_input_quality"
    margin_x = (x2 - x1) * ((policy.expansion - 1) / 2)
    margin_y = (y2 - y1) * ((policy.expansion - 1) / 2)
    left = math.floor(max(0, x1 - margin_x))
    top = math.floor(max(0, y1 - margin_y))
    right = math.ceil(min(width, x2 + margin_x))
    bottom = math.ceil(min(height, y2 + margin_y))
    return image[top:bottom, left:right], None


def area_resize_axis(pixels, size, axis, offset=0, count=None):
    """Average source pixel areas, optionally keeping just a window of output pixels."""
    count = size if count is None else count
    pixels = np.moveaxis(pixels, axis, 0)
    original = len(pixels)
    if original == size:
        return np.moveaxis(pixels[offset:offset + count], 0, axis)
    edges = np.arange(offset, offset + count + 1, dtype=np.float64) * (original / size)
    edges = np.clip(edges, 0, original)
    start, stop = math.floor(edges[0]), math.ceil(edges[-1])
    window = pixels[start:stop]
    edges -= start
    indices = np.minimum(edges.astype(int), len(window) - 1)
    integral = np.concatenate((np.zeros_like(window[:1]), np.cumsum(window, axis=0, dtype=np.float64)))
    boundaries = integral[indices] + window[indices] * (edges - indices)[:, None, None]
    return np.moveaxis(np.diff(boundaries, axis=0) * (size / original), 0, axis)


def resize_crop(crop, policy):
    height, width = crop.shape[:2]
    if policy.resize == "official-center":
        scale = SIZE / min(height, width)
        # Only the central window is kept, as in the Wake Vision evaluation recipe.
        new_height, new_width = round(height * scale), round(width * scale)
        long_axis = int(width >= height)
        long_side = (new_height, new_width)[long_axis]
        central = area_resize_axis(crop, long_side, long_axis, (long_side - SIZE) // 2, SIZE)
        return area_resize_axis(central, SIZE, 1 - long_axis)
    scale = SIZE / max(height, width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = Image.fromarray(crop).resize((new_width, new_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (SIZE, SIZE), policy.padding_rgb)
    canvas.paste(resized, ((SIZE - new_width) // 2, (SIZE - new_height) // 2))
    return np.asarray(canvas)


class Classifier:
    def __init__(self, path=DEFAULT_MODEL, policy=None, threads=1, metadata_path=None):
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be a positive integer")
        self.policy = load_policy() if policy is None else policy
        self.metadata = METADATA if metadata_path is None else json.loads(
            Path(metadata_path).read_text(encoding="utf-8")
        )
        model_crop = self.metadata.get("crop")
        if model_crop and (
            self.policy.expansion != model_crop["expansion"]
            or self.policy.resize != model_crop["resize"]
            or tuple(self.policy.padding_rgb) != tuple(model_crop["padding_rgb"])
        ):
            raise ValueError("Use the crop geometry recorded in the adapted model metadata")
        self.model = QuantizedClassifier(Path(path), threads, self.metadata)
        self.lock = Lock()

    def predict(self, image, bbox, *, known_out_of_scope=False):
        """Accept uint8 RGB. The box is in the oriented image's pixel coordinates."""
        box = parse_box(bbox)
        result = {
            "bbox_xyxy": list(box) if box is not None else None,
            "label": "uncertain",
            "p_depicted": None,
            "model_version": self.metadata["model_version"],
            "reason": None,
        }
        if not (
            isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3
            and image.shape[2] == 3 and all(image.shape[:2])
        ):
            return dict(result, reason="invalid_image")
        crop, reason = crop_subject(image, box, self.policy)
        if reason:
            return dict(result, reason=reason)
        if known_out_of_scope:
            return dict(result, reason="out_of_scope")
        try:
            prepared = resize_crop(crop, self.policy)
            with self.lock:
                score = self.model.depiction_score(prepared)
        except (RuntimeError, ValueError):
            return dict(result, reason="inference_error")
        label = self.policy.decision(score)
        return dict(result, label=label, p_depicted=score,
                    reason="low_confidence" if label == "uncertain" else None)


def add_model_arguments(parser):
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metadata", type=Path, help="Tensor metadata for an adapted model")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--threads", type=int, default=1)


def add_crop_arguments(parser):
    parser.add_argument("--resize", choices=("letterbox", "official-center"))
    parser.add_argument("--expansion", type=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    add_crop_arguments(parser)
    parser.add_argument("--fetch-model", action="store_true")
    parser.add_argument("--image", type=Path)
    boxes = parser.add_mutually_exclusive_group()
    boxes.add_argument("--bbox", nargs=4, type=float, action="append")
    boxes.add_argument("--whole-image", action="store_true", help="Image-level baseline control")
    args = parser.parse_args()
    try:
        if args.fetch_model:
            if args.metadata is not None:
                parser.error("--fetch-model fetches only the official baseline")
            download_model(args.model)
            if args.image is None:
                print(args.model)
                return
        if args.image is None or not (args.bbox or args.whole_image):
            parser.error("Provide --image with --bbox or --whole-image")
        try:
            image = read_rgb(args.image)
        except (OSError, Image.DecompressionBombError):
            image = None
        if args.whole_image:
            height, width = image.shape[:2] if image is not None else (0, 0)
            args.bbox = [(0, 0, width, height)]
        policy = load_policy(args.config, resize=args.resize, expansion=args.expansion)
        classifier = Classifier(args.model, policy, args.threads, args.metadata)
        results = [classifier.predict(image, box) for box in args.bbox]
        print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
    except (OSError, ImportError, KeyError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
