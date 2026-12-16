"""Build the deterministic local grid alongside the whole-image view."""

from math import ceil

from PIL import Image

from .preprocessing import ImageView, VIEW_SIZE, resize_and_pad, size_with_longest_side

MAX_LOCAL_SIDE = 560


def _axis_starts(length: int) -> tuple[int, ...]:
    span = length - VIEW_SIZE
    if span == 0:
        return (0,)
    count = min(3, ceil(length / VIEW_SIZE) + 1)
    return tuple(dict.fromkeys(round(index * span / (count - 1)) for index in range(count)))


def build_local_views(image: Image.Image) -> list[ImageView]:
    """Return unique local views in top-to-bottom, left-to-right order."""
    resized_size = image.size
    if max(resized_size) > MAX_LOCAL_SIDE:
        resized_size = size_with_longest_side(resized_size, MAX_LOCAL_SIDE)
    if max(resized_size) == VIEW_SIZE:
        # The sole crop would have the same resize and padding as the global view.
        return []

    working, padding = resize_and_pad(image, resized_size)
    width, height = working.size
    views = []
    for top in _axis_starts(height):
        for left in _axis_starts(width):
            box = (left, top, left + VIEW_SIZE, top + VIEW_SIZE)
            views.append(ImageView(working.crop(box), box, image.size, resized_size, padding))
    return views
