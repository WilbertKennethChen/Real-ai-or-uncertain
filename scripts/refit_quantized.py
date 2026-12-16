"""Refit a float32 linear head using the frozen INT8 backbone's actual activations."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression

from src.dataset import read_manifest
from src.detail import detail_view
from src.train import compute_file_sha256


def run(manifest, out):
    meta = json.loads((out / "detail_metadata.json").read_text())
    if meta["config"]["manifest_version"] != compute_file_sha256(manifest):
        raise ValueError("Manifest changed since training")
    rows = [r for r in read_manifest(manifest) if r["split"] == "train"]
    model = onnx.load(out / "detail_int8.onnx")
    final = [node for node in model.graph.node if node.op_type == "Gemm"][-1]
    hidden = final.input[0]
    backbone = onnx.utils.Extractor(onnx.shape_inference.infer_shapes(model)).extract_model(
        ["views"], [hidden])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(backbone.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    batches = []
    for start in range(0, len(rows), 16):
        x = np.stack([detail_view(np.load(out / "maps" / (r["sha256"] + ".npy")))
                      for r in rows[start:start+16]])
        batches.append(session.run(None, {"views": x})[0])
    features = np.concatenate(batches)
    y = np.array([r["label"] for r in rows])
    head = LogisticRegression(alpha=1., max_iter=1000).fit(features, y)
    graph = backbone.graph
    graph.initializer.extend([
        onnx.numpy_helper.from_array(head.coef_.T.astype(np.float32), "refit_weight"),
        onnx.numpy_helper.from_array(head.intercept_.astype(np.float32), "refit_bias")])
    graph.node.append(onnx.helper.make_node("Gemm", [hidden, "refit_weight", "refit_bias"], ["logits"]))
    graph.output[0].CopyFrom(model.graph.output[0])
    onnx.checker.check_model(backbone)
    blob = backbone.SerializeToString()
    check = ort.InferenceSession(blob, opts, providers=["CPUExecutionProvider"])
    pred = check.run(None, {"views": x})[0].ravel()
    np.testing.assert_allclose(pred, head.decision_function(batches[-1]), atol=1e-4, rtol=1e-4)
    target = out / "detail_mixed.onnx"
    target.write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()
    target.with_suffix(".onnx.sha256").write_text(f"{sha}  {target.name}\n")
    print(len(rows), "training images,", len(blob), "bytes,", sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/development/manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/detail"))
    args = parser.parse_args()
    run(args.manifest, args.out)
