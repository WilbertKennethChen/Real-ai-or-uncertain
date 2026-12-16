"""Train MobileNet on native chroma residual maps and compare a peak-only control."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch

from src.dataset import read_manifest
from src.detail import detail_view
from src.export import export_fp32_onnx
from src.scores import write_scores_jsonl
from src.train import TrainConfig, compute_file_sha256, load_checkpoint, save_checkpoint

FEATURE_VERSION = "chroma16_v1"


def records(rows, logits, version, manifest_version, condition="original"):
    return [dict(run_id=FEATURE_VERSION+"_"+condition, model_version=version,
                 manifest_version=manifest_version, split="val", image_id=row["image_id"],
                 label=row["label"], group_id=row["group_id"], subtype=row["subtype"],
                 source=row["source"], generator=row.get("generator", ""),
                 condition=condition, global_logit=float(z), local_logits=[],
                 width=int(row["width"]), height=int(row["height"]))
            for row, z in zip(rows, logits, strict=True)]


def run(manifest, out):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rows = [r for r in read_manifest(manifest) if r["split"] in ("train", "val")]
    train = np.array([r["split"] == "train" for r in rows])
    val = [r for r in rows if r["split"] == "val"]
    y = np.array([r["label"] for r in rows])
    version = compute_file_sha256(manifest)
    source = Path("models/head_only.pth")
    digest = compute_file_sha256(source)
    if digest != source.with_suffix(".pth.sha256").read_text().split()[0]:
        raise ValueError("Checkpoint digest mismatch")
    model, _ = load_checkpoint(source)
    model.eval()
    features, peaks = [], []
    with torch.no_grad():
        for start in range(0, len(rows), 16):
            maps = [np.load(out / "maps" / (r["sha256"] + ".npy")) for r in rows[start:start+16]]
            batch = torch.from_numpy(np.stack([detail_view(m) for m in maps]))
            hidden = model.avgpool(model.features(batch)).flatten(1)
            features.append(model.classifier[:3](hidden).numpy())
            peaks.extend(float(m.max() - np.median(m)) for m in maps)
    features = np.concatenate(features)
    peaks = np.array(peaks).reshape(-1, 1)
    control = LogisticRegression(alpha=1., max_iter=1000).fit(peaks[train], y[train])
    write_scores_jsonl(records(val, control.decision_function(peaks[~train]),
                               "peak_only_v1", version), out / "control.jsonl")
    # Only the training rows enter the fit. The pretrained projection is frozen.
    classifier = LogisticRegression(alpha=1., max_iter=1000).fit(features[train], y[train])
    head = model.classifier[-1]
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(classifier.coef_))
        head.bias.copy_(torch.from_numpy(classifier.intercept_))
        scores = head(torch.from_numpy(features[~train])).flatten().numpy()
    config = TrainConfig(run_id=FEATURE_VERSION, model_version=FEATURE_VERSION,
                         manifest_version=version, output_dir=str(out), stage2_max_epochs=0,
                         stage1_max_epochs=0)
    metrics = {"input": FEATURE_VERSION, "fit": "L2 logistic regression, C=1, LBFGS",
               "iterations": int(classifier.n_iter_[0]), "train_images": int(train.sum()),
               "val_images": len(val), "backbone_sha256": digest,
               "peak_control_coef": float(control.coef_[0, 0]),
               "peak_control_intercept": float(control.intercept_[0])}
    info = save_checkpoint(model, out / "detail.pth", config, metrics, "head_only")
    write_scores_jsonl(records(val, scores, info["sha256"], version), out / "scores.jsonl")
    export = export_fp32_onnx(model, out / "detail.onnx")
    print(json.dumps({**metrics, **export}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/development/manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/detail"))
    args = parser.parse_args()
    run(args.manifest, args.out)
