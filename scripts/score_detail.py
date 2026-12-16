"""Score an audited manifest with the frozen mixed model, one image at a time."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from src.benchmark_views import load_manifest
from src.detail_model import DEFAULT_DIR, DetailModel
from src.scores import write_scores_jsonl


def score(manifest, root, split, expected, destination):
    samples = load_manifest(manifest, root, split)
    if len(samples) != expected:
        raise ValueError(f"Expected {expected} accepted images, found {len(samples)}")
    if destination.exists():
        raise FileExistsError("Select a new destination to preserve earlier predictions")
    model = DetailModel(variant="mixed")
    policy = json.loads((DEFAULT_DIR / "mixed_policy.json").read_text())
    if model.version != policy["source"]["model_version"]:
        raise ValueError("Policy and model differ")
    if split != "val" and set(policy["validation_group_ids"]) & {s.metadata["group_id"] for s in samples}:
        raise ValueError("Validation group found in holdout")
    digest = sha256(manifest.read_bytes()).hexdigest()
    rows = []
    for sample in samples:
        if not all(sample.metadata.get(key, 0) > 0 for key in ("width", "height")):
            raise ValueError("Dimensions required for the frozen review rule")
        result = model.predict(sample.source)
        rows.append(dict(sample.metadata, run_id="mixed_"+split, model_version=model.version,
                         manifest_version=digest, image_id=sample.image_id, flat_map=result["flat_map"],
                         global_logit=result["logit"], local_logits=[]))
    write_scores_jsonl(rows, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", choices=["val", "test", "external"], required=True)
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    score(args.manifest, args.root or args.manifest.parent, args.split, args.expected, args.out)
