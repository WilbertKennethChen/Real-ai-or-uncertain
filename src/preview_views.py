"""Draw the exact whole-image and local views used by Member 3."""

from __future__ import annotations

import argparse
from math import ceil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .benchmark_views import fixture_images
from .patch_extraction import build_local_views
from .preprocessing import VIEW_SIZE, build_global_view, decode_image

PATCH_COLORS = (
    "#A51B36", "#12604B", "#254FB1", "#8A3D00", "#60388A",
    "#006373", "#9B2C70", "#5F640F", "#503E32",
)


def draw_preview(image: Image.Image) -> Image.Image:
    """Mark crop positions on the source and show the model inputs below."""
    whole = build_global_view(image)
    patches = build_local_views(image)
    patch_rows = ceil(len(patches) / 3)
    sheet = Image.new("RGB", (960, 385 + patch_rows * 268), "#F1F4F8")
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.load_default(size=28)
    label = ImageFont.load_default(size=17)
    badge = ImageFont.load_default(size=15)
    ink = "#17283D"

    draw.text((24, 21), "Whole-image and local views", font=title, fill=ink)
    draw.text((24, 82), f"Source image · {image.width} x {image.height}", font=label, fill=ink)
    draw.text((712, 82), f"Whole image · {VIEW_SIZE} x {VIEW_SIZE}", font=label, fill=ink)
    draw.rectangle((24, 108, 663, 331), fill="#E2E8F0")
    sheet.paste(whole.image, (712, 108))

    scale = min(640 / image.width, VIEW_SIZE / image.height)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    offset_x = 24 + (640 - width) // 2
    offset_y = 108 + (VIEW_SIZE - height) // 2
    sheet.paste(image.resize((width, height), Image.Resampling.LANCZOS), (offset_x, offset_y))

    boxes = []
    for patch, color in zip(patches, PATCH_COLORS):
        left, top, right, bottom = patch.original_box
        x0 = offset_x + min(round(left * width / image.width), width - 1)
        y0 = offset_y + min(round(top * height / image.height), height - 1)
        x1 = max(x0, offset_x + round(right * width / image.width) - 1)
        y1 = max(y0, offset_y + round(bottom * height / image.height) - 1)
        draw.rectangle((x0, y0, x1, y1), outline=color, width=3)
        boxes.append((x0, y0))

    if not patches:
        draw.text((24, 353), "The local view duplicates the whole-image view.", font=label, fill=ink)
    for index, ((x0, y0), patch, color) in enumerate(zip(boxes, patches, PATCH_COLORS), start=1):
        draw.rectangle((x0, y0, x0 + 21, y0 + 21), fill=color)
        draw.text((x0 + 11, y0 + 11), str(index), font=badge, anchor="mm", fill="white")
        row, column = divmod(index - 1, 3)
        x, y = 24 + column * 344, 353 + row * 268
        draw.text((x, y), f"Patch {index}", font=label, fill=color)
        sheet.paste(patch.image, (x, y + 27))

    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="A still JPEG, PNG or WebP to preview")
    source.add_argument("--fixture", type=int, choices=range(1, 6), help="Show a test image, default: 3")
    parser.add_argument("--output", type=Path, default=Path("outputs/member3/patch-preview.png"))
    args = parser.parse_args()
    image_source = args.image if args.image is not None else fixture_images()[(args.fixture or 3) - 1].source
    preview = draw_preview(decode_image(image_source))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    preview.save(args.output)
    print(f"Saved patch preview to {args.output}")


if __name__ == "__main__":
    main()
