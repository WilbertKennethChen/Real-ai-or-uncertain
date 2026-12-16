"""Experimental processing-history model. Separate from the RGB screening API."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .calibrate import sigmoid
from .detail import density_map, detail_view
from .preprocessing import decode_image

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "models/detail"


class DetailModel:
    def __init__(self, directory=DEFAULT_DIR, *, variant="fp32"):
        name = {"fp32": "detail.onnx", "int8": "detail_int8.onnx",
                "mixed": "detail_mixed.onnx"}[variant]
        path = Path(directory) / name
        data = path.read_bytes()
        self.version = hashlib.sha256(data).hexdigest()
        if self.version != path.with_suffix(".onnx.sha256").read_text().split()[0]:
            raise ValueError("Wrong detail model checksum")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])

    def score_map(self, density):
        x = detail_view(density)[None, ...]
        logits = self.session.run(["logits"], {"views": x})[0]
        if logits.shape != (1, 1) or not np.isfinite(logits).all():
            raise ValueError("Invalid model output")
        return float(logits[0, 0])

    def predict(self, source):
        return self.predict_rgb(decode_image(source))

    def predict_rgb(self, image):
        density = density_map(image)
        logit = self.score_map(density)
        return {"model_version": self.version, "preprocessing": "chroma16_v1",
                "logit": logit, "raw_score": sigmoid(logit), "calibrated": False,
                "flat_map": bool(density.max() == density.min()),
                "scope": "research only, sensitive to recompression and resizing"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--variant", choices=("fp32", "mixed", "int8"), default="fp32")
    args = parser.parse_args()
    print(json.dumps(DetailModel(variant=args.variant).predict(args.image), indent=2))
