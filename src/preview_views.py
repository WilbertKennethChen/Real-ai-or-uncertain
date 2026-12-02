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


def demo_document() -> Image.Image:
    """Make a fictional checkout sheet with one colored reference digit."""
    image = Image.new("RGB", (640, 480), "#DCE4EC")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((16, 14, 624, 466), radius=6, fill="#FAFAF5", outline="#BAC4CD")
    ink, muted, accent = "#17283D", "#526379", "#176553"
    small = ImageFont.load_default(size=15)
    regular = ImageFont.load_default(size=21)

    draw.text((39, 37), "CHECKOUT SHEET", font=ImageFont.load_default(size=33), fill=ink)
    draw.text((39, 82), "Fictional equipment checkout", font=regular, fill=muted)
    draw.rounded_rectangle((38, 135, 602, 176), radius=5, fill="#ECF3EE")
    draw.text((51, 143), "Equipment", font=regular, fill=accent)
    draw.text((588, 143), "Quantity", font=regular, fill=accent, anchor="ra")

    items = (("USB-C charger", "1"), ("HDMI cable", "2"), ("Camera stand", "1"), ("Portable light", "1"))
    for index, (name, count) in enumerate(items):
        y = 192 + 48 * index
        draw.text((51, y), name, font=regular, fill=ink)
        draw.text((588, y), count, font=regular, fill=ink, anchor="ra")
        draw.line((38, y + 32, 602, y + 32), fill="#D7DFE5")

    draw.text((39, 432), "DEMO DOCUMENT", font=small, fill=muted)
    reference_font = ImageFont.load_default(size=20)
    digit_right = 593
    digit_width = draw.textlength("8", font=reference_font)
    draw.text((digit_right - digit_width, 426), "Ref. 731", font=reference_font, fill=ink, anchor="ra")
    draw.text((digit_right, 426), "8", font=reference_font, fill="#BE182D", anchor="ra")
    return image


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
    source.add_argument("--fixture", type=int, choices=range(1, 6), help="Use a blank crop-test image instead of the demo document")
    parser.add_argument("--output", type=Path, default=Path("outputs/member3/patch-preview.png"))
    args = parser.parse_args()
    if args.image is not None:
        image = decode_image(args.image)
    elif args.fixture is not None:
        image = decode_image(fixture_images()[args.fixture - 1].source)
    else:
        image = demo_document()
    preview = draw_preview(image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    preview.save(args.output)
    print(f"Saved patch preview to {args.output}")


if __name__ == "__main__":
    main()
