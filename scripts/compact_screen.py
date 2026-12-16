"""Members 1/5. Quantize large weights, then recalibrate on actual ONNX outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from scripts.screen_features import (ROOT, checked_image, reviewed_development, session,
                                      transform)
from scripts.train_screen import assess_export, validation_rows, check_development
from src.forensics import VERSION, context
from src.patch_extraction import build_local_views
from src.preprocessing import build_global_view, normalize_view


def compact(blob):
    """Per-output-channel signed weights. Activations stay FP32 on the CPU."""
    model = onnx.load_from_string(blob)
    graph = model.graph
    dequantizers = []
    for w in list(graph.initializer):
        if len(w.dims) not in (2, 4) or np.prod(w.dims) < 30_000:
            continue
        users = [node for node in graph.node if w.name in node.input]
        if any(node.op_type not in {"Conv", "Gemm"} or node.input[1] != w.name for node in users):
            raise ValueError("Unexpected weight consumer")
        a = numpy_helper.to_array(w)
        scale = np.maximum(np.max(abs(a.reshape(len(a), -1)), axis=1)/127., 1e-10)
        q = np.rint(a.reshape(len(a), -1)/scale[:, None]).clip(-127, 127).astype(np.int8)
        names = [w.name + s for s in (".int8", ".scale", ".zero")]
        for tensor, name in zip((q.reshape(a.shape), scale, np.zeros(len(a), np.int8)), names):
            graph.initializer.append(numpy_helper.from_array(tensor, name))
        dequantizers.append(helper.make_node("DequantizeLinear", names, [w.name], axis=0))
        graph.initializer.remove(w)
    for node in reversed(dequantizers):
        graph.node.insert(0, node)
    onnx.checker.check_model(model)
    return model


def run(folder, workers):
    ref = json.loads((folder / "fp32.json").read_text())
    meta = ref["metadata"]
    raw = (folder / "fp32.onnx").read_bytes()
    rows, _, origins = reviewed_development(meta)
    if (meta["feature_version"] != VERSION or sha256(raw).hexdigest() != meta["model_sha256"]
            or meta["variant"] != "fp32"):
        raise ValueError("Reference or development data changed")
    check_development(rows)
    val = validation_rows(rows)
    model = compact(raw)
    export = model.SerializeToString()
    stem = folder / "weight8.onnx"
    if stem.exists():
        raise FileExistsError(stem)
    stem.write_bytes(export)
    meta.update(variant="weight8", quantization="INT8 weights only, FP32 activations",
                transferred_from=meta["model_sha256"], model_sha256=sha256(export).hexdigest())
    ort = session(model)
    print("Compact model bytes", len(export), flush=True)

    def score(row):
        root = origins.get(row["image_id"], ROOT)
        image = checked_image(root, row)
        logits = []
        for condition in meta["conditions"]:
            im = transform(image, condition)
            batch = [build_global_view(im), *build_local_views(im)]
            feeds = {"views": np.stack([normalize_view(v) for v in batch]), "native": context(im)[None]}
            logits.append(ort.run(["logits"], feeds)[0].max())
        return logits

    with ThreadPoolExecutor(workers) as pool:
        results = []
        for i, values in enumerate(pool.map(score, val), 1):
            results.append(values)
            if i % 100 == 0:
                print(i, flush=True)
    assess_export(folder, meta, val, np.asarray(results).T.flatten().tolist(), ref["history"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    run(args.run, args.workers)
