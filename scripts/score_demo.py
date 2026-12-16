"""Optional CPU reproduction of the two challenge photos from the pinned training files."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DIGESTS = {
    "models/model_fp32.onnx": "7869a33876f02735d8de7c85d4f839342e24d988aaa59d5cc2de164f7f195e45",
    "src/preprocessing.py": "457ee5adfa091b4927df344b069d5a566301f2f46da37c699d2e3f31449a77c3",
    "src/patch_extraction.py": "3b6cbba5ac6b8abab0287aafb76e9ee79a8ae5a5c2a98f86c0b6f47503eeccab",
}
INFER = """
const ort = require('onnxruntime-node');
const batch = require('fs').readFileSync(0);
(async () => {
  const session = await ort.InferenceSession.create('models/model_fp32.onnx', {executionProviders:['cpu']});
  const data = new Float32Array(batch.buffer, batch.byteOffset, batch.length / 4);
  const views = new ort.Tensor('float32', data, [data.length/(3*224*224),3,224,224]);
  const result = await session.run({views});
  console.log(JSON.stringify(Array.from(result.logits.data)));
})();
"""


def score(training):
    for file, digest in DIGESTS.items():
        data = (training / file).read_bytes()
        if file.endswith(".py"):
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Expected training commit bd93eed for {file}")

    sys.path.insert(0, str(training))
    from src.preprocessing import decode_image, build_global_view, normalize_view
    from src.patch_extraction import build_local_views

    results = []
    for name in ("moraine.jpg", "moraine-edit.png"):
        photo = ROOT / "demo/assets" / name
        image = decode_image(photo)
        views = [build_global_view(image), *build_local_views(image)]
        data = np.stack([normalize_view(view) for view in views]).tobytes()
        logits = json.loads(subprocess.check_output(["node", "-e", INFER], input=data, cwd=training))
        box = views[logits.index(max(logits))].original_box
        results.append({
            "file": name, "sha256": hashlib.sha256(photo.read_bytes()).hexdigest(),
            "global_logit": logits[0], "local_logits": logits[1:],
            "local_boxes": [
                [round(value / image.size[i % 2], 8) for i, value in enumerate(view.original_box)]
                for view in views[1:]
            ],
            "winning_box": [round(v / image.size[i % 2], 6) for i, v in enumerate(box)],
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path, help="Extracted training snapshot with onnxruntime-node installed")
    args = parser.parse_args()
    print(json.dumps(score(args.training.resolve()), indent=2, allow_nan=False))
