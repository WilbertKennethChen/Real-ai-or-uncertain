"""Load and run the pinned Wake Vision CPU baseline."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np

MODELS = Path(__file__).with_name("models")
METADATA = json.loads((MODELS / "metadata.json").read_text(encoding="utf-8"))
DEFAULT_MODEL = MODELS / METADATA["filename"]


def verify_model(path):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != METADATA["sha256"]:
        raise ValueError(f"Model checksum mismatch: {path}")
    return content


def download_model(path):
    """Fetch explicitly during setup; inference never calls this function."""
    if path.exists():
        verify_model(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(METADATA["source_url"], timeout=30) as response:
        content = response.read(2 * 1024 * 1024)
    if hashlib.sha256(content).hexdigest() != METADATA["sha256"]:
        raise ValueError("Downloaded model checksum mismatch")
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary_path = Path(file.name)
    try:
        temporary_path.write_bytes(content)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def tensor_contract(details):
    return (
        list(map(int, details["shape"])),
        np.dtype(details["dtype"]).name,
        list(details["quantization"]),
    )


class WakeVision:
    def __init__(self, path, threads):
        from ai_edge_litert.interpreter import Interpreter

        self.interpreter = Interpreter(model_content=verify_model(path), num_threads=threads)
        self.interpreter.allocate_tensors()
        self.input, = self.interpreter.get_input_details()
        self.output, = self.interpreter.get_output_details()
        for direction, details in (("input", self.input), ("output", self.output)):
            expected = tuple(
                METADATA[f"{direction}_{field}"] for field in ("shape", "dtype", "quantization")
            )
            if tensor_contract(details) != expected:
                raise ValueError(f"Unexpected Wake Vision {direction} tensor format")

    def depiction_score(self, image):
        # This graph embeds MobileNetV2 normalization. Its public tensor is raw RGB.
        scale, zero = self.input["quantization"]
        dtype = np.dtype(self.input["dtype"])
        limits = np.iinfo(dtype)
        quantized = np.clip(np.rint(image / scale + zero), limits.min, limits.max).astype(dtype)
        self.interpreter.set_tensor(self.input["index"], quantized[None])
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output["index"])[0]
        scale, zero = self.output["quantization"]
        scores = (output.astype(np.float32) - zero) * scale
        if not np.isfinite(scores).all() or abs(float(scores.sum()) - 1) > 2 * scale:
            raise ValueError("Invalid Wake Vision softmax output")
        return float(scores[METADATA["no_person_index"]])
