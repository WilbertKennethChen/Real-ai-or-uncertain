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


def verify_model(path, metadata=METADATA):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != metadata["sha256"]:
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


class QuantizedClassifier:
    def __init__(self, path, threads, metadata=METADATA):
        from ai_edge_litert.interpreter import Interpreter

        self.metadata = metadata
        self.output_kind = metadata["output_kind"]
        if metadata["input_domain"] != "rgb_0_255" or metadata["input_shape"] != METADATA["input_shape"]:
            raise ValueError("Expected a 224 × 224 model with raw RGB input")
        if self.output_kind == "softmax":
            if sorted((metadata["no_person_index"], metadata["person_index"])) != [0, 1]:
                raise ValueError("Invalid Wake Vision class order")
            expected_output = [1, 2]
        elif self.output_kind == "sigmoid":
            expected_output = [1, 1]
        else:
            raise ValueError("Unsupported output kind")
        if metadata["output_shape"] != expected_output:
            raise ValueError("Output tensor shape does not match the output kind")
        self.interpreter = Interpreter(model_content=verify_model(path, metadata), num_threads=threads)
        self.interpreter.allocate_tensors()
        self.input, = self.interpreter.get_input_details()
        self.output, = self.interpreter.get_output_details()
        for direction, details in (("input", self.input), ("output", self.output)):
            expected = tuple(
                metadata[f"{direction}_{field}"] for field in ("shape", "dtype", "quantization")
            )
            scale, _ = details["quantization"]
            if tensor_contract(details) != expected or details["dtype"] not in (np.uint8, np.int8) or scale <= 0:
                raise ValueError(f"Unexpected {direction} tensor format")

    def depiction_score(self, image):
        # The deployed tensor accepts raw RGB. Float checkpoint preprocessing stays inside the exported graph.
        scale, zero = self.input["quantization"]
        dtype = np.dtype(self.input["dtype"])
        if image.dtype == dtype and scale == 1 and zero == 0:
            quantized = image
        else:
            limits = np.iinfo(dtype)
            quantized = np.clip(np.rint(image / scale + zero), limits.min, limits.max).astype(dtype)
        self.interpreter.set_tensor(self.input["index"], quantized[None])
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output["index"])[0]
        scale, zero = self.output["quantization"]
        scores = (output.astype(np.float32) - zero) * scale
        if self.output_kind == "softmax":
            if abs(float(scores.sum()) - 1) > 2 * scale:
                raise ValueError("Invalid Wake Vision softmax output")
            index = self.metadata["no_person_index"]
        else:
            index = 0
        score = float(scores[index])
        if not np.isfinite(score) or score < -scale or score > 1 + scale:
            raise ValueError("Invalid depiction score")
        return min(1.0, max(0.0, score))
