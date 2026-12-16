"""Decode submissions and construct the shared whole-image model input."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

VIEW_SIZE = 224
NEUTRAL_RGB = (128, 128, 128)
SUPPORTED_FORMATS = ("JPEG", "PNG", "WEBP")
MAX_BYTES = 20_000_000
MAX_PIXELS = 25_000_000
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

Box = tuple[int, int, int, int]
Size = tuple[int, int]


class InvalidImage(ValueError):
    """The input cannot be decoded as a supported submission."""


@dataclass(frozen=True)
class ImageView:
    image: Image.Image
    working_box: Box
    original_size: Size
    resized_size: Size
    padding: Box  # Left, top, right, bottom.

    @property
    def original_box(self) -> tuple[float, float, float, float]:
        """Map half-open crop edges to the oriented original, excluding padding."""
        left, top, right, bottom = self.working_box
        pad_left, pad_top, _, _ = self.padding
        resized_width, resized_height = self.resized_size
        width, height = self.original_size
        return (
            min(max(left - pad_left, 0), resized_width) * width / resized_width,
            min(max(top - pad_top, 0), resized_height) * height / resized_height,
            min(max(right - pad_left, 0), resized_width) * width / resized_width,
            min(max(bottom - pad_top, 0), resized_height) * height / resized_height,
        )


def decode_image(
    source: str | Path | bytes,
    *,
    max_bytes: int = MAX_BYTES,
    max_pixels: int = MAX_PIXELS,
) -> Image.Image:
    """Read a single-frame JPEG, PNG or WebP as EXIF-oriented RGB pixels."""
    if max_bytes <= 0 or max_pixels <= 0:
        raise ValueError("Image limits must be positive")

    try:
        if isinstance(source, bytes):
            data = source
        else:
            with Path(source).open("rb") as stream:
                data = stream.read(max_bytes + 1)
        if not data or len(data) > max_bytes:
            raise InvalidImage("Image is empty or exceeds the byte limit")

        with Image.open(BytesIO(data), formats=SUPPORTED_FORMATS) as image:
            if image.width * image.height > max_pixels:
                raise InvalidImage("Image exceeds the pixel limit")
            if getattr(image, "n_frames", 1) != 1 or getattr(image, "is_animated", False):
                raise InvalidImage("Image must contain exactly one frame")

            ImageOps.exif_transpose(image, in_place=True)
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (*NEUTRAL_RGB, 255))
                return Image.alpha_composite(background, rgba).convert("RGB")
            if image.mode == "RGB":
                image.load()
                return image
            return image.convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Could not decode a supported still image") from exc


def size_with_longest_side(size: Size, longest_side: int) -> Size:
    width, height = size
    scale = longest_side / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def resize_and_pad(image: Image.Image, resized_size: Size) -> tuple[Image.Image, Box]:
    """Resize a decoded RGB image, then pad each short axis to VIEW_SIZE."""
    if image.size != resized_size:
        image = image.resize(resized_size, Image.Resampling.BILINEAR)
    width, height = resized_size
    horizontal = max(VIEW_SIZE - width, 0)
    vertical = max(VIEW_SIZE - height, 0)
    left, top = horizontal // 2, vertical // 2
    padding = (left, top, horizontal - left, vertical - top)
    if horizontal or vertical:
        image = ImageOps.expand(image, border=padding, fill=NEUTRAL_RGB)
    return image, padding


def build_global_view(image: Image.Image) -> ImageView:
    resized_size = size_with_longest_side(image.size, VIEW_SIZE)
    working, padding = resize_and_pad(image, resized_size)
    return ImageView(working, (0, 0, VIEW_SIZE, VIEW_SIZE), image.size, resized_size, padding)


def normalize_view(view: ImageView) -> np.ndarray:
    """Return a contiguous float32 ImageNet-normalized CHW array."""
    pixels = np.asarray(view.image, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)
    return np.ascontiguousarray((pixels - IMAGENET_MEAN) / IMAGENET_STD)
