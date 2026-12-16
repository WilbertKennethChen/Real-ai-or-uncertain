"""Pixel-only context for the shared RGB classifier. No file or EXIF features."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .detail import chroma_lattice, density_map

VERSION = "native_rgb_v2"


def _tiles(image):
    # Four phase-aligned windows keep texture costs independent of scan resolution.
    w, h = image.size
    side = min(160, min(w, h) // 16 * 16)
    if side < 16:
        side = 16
    xs, ys = ([(max(0, n-side)*p//32)*8 for p in (1, 3)] for n in (w, h))
    return np.stack([np.asarray(image.crop((x, y, x+side, y+side)), dtype=np.float32)
                     for y in ys for x in xs])


def _phase_stats(delta, out):
    # Compare differences at 2/4/8-pixel intervals with the average gradient.
    energy = np.abs(delta).clip(max=32)
    by_column = energy.mean(axis=(0, 1))
    phase = by_column[:len(by_column)//8*8].reshape(-1, 8).mean(axis=0)
    mean = phase.mean()
    out.extend((np.log1p(mean), (energy < .5).mean(), (energy < 2).mean()))
    for n in (2, 4, 8):
        profile = phase.reshape(-1, n).mean(axis=0) / (mean + .05)
        out.extend((profile.std(), profile[-1] - profile[0]))


def _texture(channel, out):
    dx = np.diff(channel, axis=-1)
    dy = np.diff(channel, axis=1)
    _phase_stats(dx, out)
    _phase_stats(dy.transpose(0, 2, 1), out)
    # Diagonal high-pass residuals and local noise dispersion.
    hh = np.diff(dx, axis=1)
    a = np.abs(hh)
    out.extend((np.log1p(a.mean()), np.log1p(a.std()), (a < .5).mean(), (a < 2).mean()))
    window = a[:, :-7, :-7]
    blocks = window.reshape(len(a), window.shape[1]//8, 8, -1, 8).mean(axis=(2, 4))
    out.extend(np.log1p(np.percentile(blocks, [5, 25, 50, 75, 95, 99])))
    # Adjacent and periodic correlations in horizontal and vertical residuals.
    residual = hh.clip(-12, 12)
    scale = (residual*residual).mean() + .01
    for step in (1, 2, 3, 4, 8):
        out.extend(((residual[:, :, step:]*residual[:, :, :-step]).mean()/scale,
                    (residual[:, step:]*residual[:, :-step]).mean()/scale))


def native_features(image, density=None):
    """One compact context vector computed before downsampling the RGB views."""
    if density is None:
        density = density_map(image)
    q = np.percentile(density, [0, 10, 50, 90, 99, 99.9, 100])
    excess = np.maximum(0., density-q[2])
    out = [*q, density.mean(), density.std(), (density == 0).mean(),
           (density > .1).mean(), (density > .5).mean(), q[-1]-q[2],
           np.log1p(1e5*density.mean()), np.log1p(1e5*excess.mean()),
           np.log1p(1e5*excess.std())]
    for axis in (0, 1):
        d = np.abs(np.diff(density, axis=axis))
        out.extend((d.mean(), d.max()) if d.size else (0., 0.))
    rgb = _tiles(image)
    r, g, b = rgb.transpose(3, 0, 1, 2)
    lum = .299*r + .587*g + .114*b
    chroma = np.abs(r-g) + np.abs(b-g)
    out.extend((lum.mean(), lum.std(), chroma.mean(), chroma.std(),
                (chroma == 0).mean(), (chroma <= 3).mean(),
                (lum < 5).mean(), (lum > 250).mean()))
    _texture(lum, out)
    _texture(b-g, out)
    _texture(r-g, out)
    return np.array(out, dtype=np.float32)


def needs_edge_check(features):
    # Shared by training and inference. A partial change on an otherwise
    # consistent page can be either a benign smooth redaction or sharp text.
    return features[6] > 0 and features[9] > .5


def edge_features(image, features):
    """Measure local contrast at inconsistent pixels, including tiny fields."""
    if not needs_edge_check(features):
        return np.zeros(5, dtype=np.float32)
    table = chroma_lattice()
    counts = np.zeros(256, dtype=np.int64)
    pixels = np.asarray(image)
    for y in range(1, image.height-1, 256):
        strip = pixels[y-1:y+257].astype(np.int16)
        r, g, b = strip[1:-1].transpose(2, 0, 1)
        bad = ~table[r-g+255, b-g+255]
        bad &= (r > 0) & (r < 255) & (g > 0) & (g < 255) & (b > 0) & (b < 255)
        # The minimum rejects one-sided edges of otherwise smooth filled areas.
        if bad.any():
            center = g[bad]
            delta = np.minimum(abs(strip[:-2, :, 1][bad]-center),
                               abs(strip[2:, :, 1][bad]-center))
            counts += np.bincount(delta, minlength=256)
    tail = counts[::-1].cumsum()[::-1]
    return np.log1p(tail[[4, 8, 16, 32, 64]]).astype(np.float32)


def _strip(pixels, y):
    """Build densities and retain the mask so sparse edges need no second RGB scan."""
    table = chroma_lattice()
    r, g, b = pixels[y:y+256].transpose(2, 0, 1).astype(np.int16, order="C")
    mask = ~table[r-g+255, b-g+255]
    mask &= (r > 0) & (r < 255) & (g > 0) & (g < 255) & (b > 0) & (b < 255)
    h, w = mask.shape
    sums = np.add.reduceat(mask, np.arange(0, w, 16), axis=1, dtype=np.int32)
    hits = np.add.reduceat(sums, np.arange(0, h, 16), axis=0, dtype=np.int32)
    return hits, mask


def context(image):
    pixels = np.asarray(image)
    starts = range(0, image.height, 256)
    if image.width*image.height >= 2_000_000 and image.height >= 512:
        with ThreadPoolExecutor(4) as pool:
            strips = list(pool.map(lambda y: _strip(pixels, y), starts))
    else:
        strips = [_strip(pixels, y) for y in starts]
    density = np.vstack([s for s, _ in strips]).astype(np.float32)/256
    base = native_features(image, density)
    counts = np.zeros(256, dtype=np.int64)
    if needs_edge_check(base):
        green = pixels[:, :, 1]
        for y, (_, mask) in zip(starts, strips, strict=True):
            if y == 0:
                mask[0] = False
            if y+len(mask) == image.height:
                mask[-1] = False
            if mask.any():
                i, j = np.nonzero(mask)
                i += y
                center = green[i, j].astype(np.int16)
                delta = np.minimum(abs(green[i-1, j]-center), abs(green[i+1, j]-center))
                counts += np.bincount(delta, minlength=256)
    tail = counts[::-1].cumsum()[::-1]
    edges = np.log1p(tail[[4, 8, 16, 32, 64]]).astype(np.float32)
    return np.concatenate((base, edges))
