"""Experimental native-resolution chroma consistency maps.

The signal is a possible processing-history shortcut. It does not identify AI.
Never mix these inputs with the RGB checkpoint or its score calibration.
"""
from functools import lru_cache

import numpy as np
from PIL import Image

from .preprocessing import build_global_view, normalize_view


@lru_cache(maxsize=1)
def chroma_lattice():
    """RGB differences obtainable from a common 8-bit YCbCr decoder before clipping."""
    cb, cr = np.mgrid[-128:128, -128:128]
    # Fixed-point inverse transform used by common JPEG decoders. Luma cancels.
    red = (91881 * cr + 32768) >> 16
    green = (-22554 * cb - 46802 * cr + 32768) >> 16
    blue = (116130 * cb + 32768) >> 16
    rg, bg = red - green, blue - green
    valid = (abs(rg) <= 255) & (abs(bg) <= 255)
    table = np.zeros((511, 511), dtype=bool)
    table[rg[valid] + 255, bg[valid] + 255] = True
    table.flags.writeable = False
    return table


def density_map(image, block=16):
    """Fraction of off-lattice, unclipped pixels per native block, including edges."""
    table = chroma_lattice()
    width, height = image.size
    pixels = np.asarray(image)
    cols = np.arange(0, width, block)
    rows = np.arange(0, height, block)
    hits = np.empty((len(rows), len(cols)), dtype=np.float32)
    # Limit intermediate memory even for large document scans.
    for i in range(0, len(rows), 32):
        rgb = pixels[i*block:(i+32)*block].astype(np.int16)
        r, g, b = rgb.transpose(2, 0, 1)
        bad = ~table[r-g+255, b-g+255]
        bad &= (r > 0) & (r < 255) & (g > 0) & (g < 255) & (b > 0) & (b < 255)
        counts = np.add.reduceat(bad, cols, axis=1, dtype=np.int32)
        hits[i:i+32] = np.add.reduceat(counts, rows[i:i+32]-i*block, axis=0)
    # Normalizing by the full area suppresses spurious maxima at thin borders.
    return hits / (block * block)


def detail_view(density):
    """One 224px MobileNet input, emphasizing local departures from the median."""
    deviation = np.maximum(density - np.median(density), 0)
    pixels = np.clip(deviation * 510, 0, 255).astype(np.uint8)
    return normalize_view(build_global_view(Image.fromarray(pixels).convert("RGB")))
