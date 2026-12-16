"""Generate CPU parity controls from the exact main-branch image transforms."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

out = Path("outputs/detail-reference")
source = out / "src"
source.mkdir(parents=True, exist_ok=True)
revision = "b966c586a56a4d0931d24d0600540b323bf6c460"
for filename in ("detail.py", "preprocessing.py"):
    (source / filename).write_bytes(subprocess.check_output(
        ["git", "show", f"{revision}:src/{filename}"]))
(source / "__init__.py").touch()
sys.path.insert(0, str(out.resolve()))
from src.detail import density_map, detail_view
from src.preprocessing import decode_image

rng = np.random.default_rng(42)
cases = []
for i, size in enumerate([0, 43, 86, 129, 172, 215, 258, 2, 4, 6, 8, 10, 12, 16]):
    pixels = np.full((385, 623, 3), 125, dtype="uint8")
    if size:
        pixels[72:72+size, 80:80+size] = rng.integers(5, 245, size=(size,size,3), dtype="uint8")
    name = f"control{i}" + (".jpg" if i == 6 else ".webp" if i == 5 else ".png")
    Image.fromarray(pixels).save(out / name)
    x = detail_view(density_map(decode_image(out / name)))
    (out / (name + ".bin")).write_bytes(x.tobytes())
    cases.append(dict(file=name))
(out / "cases.json").write_text(json.dumps(cases))
