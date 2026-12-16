"""Train a paired ranking head on cached MobileNet features with no test access."""
import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from src.dataset import read_manifest, resolve_path, view_tensor
from src.patch_extraction import build_local_views
from src.preprocessing import build_global_view, decode_image
from src.scores import ScoreRecord, write_scores_jsonl
from src.train import TrainConfig, compute_file_sha256, load_checkpoint, save_checkpoint


def pairs(rows, split):
    groups = defaultdict(list)
    for row in rows:
        if row["split"] == split:
            groups[row["group_id"]].append(row)
    if not groups:
        raise ValueError(f"No {split} pairs")
    for group in sorted(groups):
        pair = sorted(groups[group], key=lambda row: row["label"])
        if ([r["label"] for r in pair] != [0, 1]
                or pair[1]["original_image_id"] != pair[0]["image_id"]):
            raise ValueError(f"Expected a single matched pair in {group}")
        yield pair


@torch.no_grad()
def features(model, rows, root, split):
    result = []
    for i, pair in enumerate(pairs(rows, split), 1):
        images = [decode_image(resolve_path(root, r["relative_path"])) for r in pair]
        if images[0].size != images[1].size:
            raise ValueError("Misaligned pair")
        views = [view_tensor(v) for im in images
                 for v in [build_global_view(im), *build_local_views(im)]]
        hidden = model.avgpool(model.features(torch.stack(views))).flatten(1)
        result.append((pair, model.classifier[:3](hidden).reshape(2, -1, 1024)))
        if i % 25 == 0:
            print(split, i, "pairs encoded", flush=True)
    return result


def objective(head, x):
    # Score images exactly as in inference. Training alone sees the aligned partner.
    scores = head(x).squeeze(-1)
    binary = F.binary_cross_entropy_with_logits(scores.amax(1), x.new_tensor([0., 1.]))
    # Rank the edit over its original at the most changed feature location.
    # Normalization limits the leverage of large edits. No patch is relabeled.
    delta = x[1] - x[0]
    norms = delta.norm(dim=1)
    j = norms.argmax()
    direction = delta[j] / norms[j].clamp_min(1e-5)
    rank = F.softplus(-F.linear(direction, head.weight).squeeze())
    return binary + rank


@torch.no_grad()
def evaluate(head, data, version, manifest_hash):
    records = []
    hits = 0
    for pair, x in data:
        for row, logits in zip(pair, head(x).squeeze(-1).tolist(), strict=True):
            hits += (max(logits) >= 0) == row["label"]
            records.append(ScoreRecord("paired_rank_v1", version, manifest_hash, row["image_id"],
                                       row["group_id"], "val", row["label"], row["subtype"],
                                       logits[0], logits[1:]))
    return hits / len(records), records  # Every group contains exactly one of each class.


def run(manifest, out):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    checkpoint = Path("models/head_only.pth")
    digest = compute_file_sha256(checkpoint)
    if digest != checkpoint.with_suffix(".pth.sha256").read_text().split()[0]:
        raise ValueError("Head-only checkpoint failed verification")
    model, _ = load_checkpoint(checkpoint, map_location="cpu")
    model.eval()
    head = model.classifier[-1]
    head.reset_parameters()
    rows = read_manifest(manifest)
    training = features(model, rows, manifest.parent, "train")
    validation = features(model, rows, manifest.parent, "val")
    version = compute_file_sha256(manifest)
    config = TrainConfig(seed=42, batch_size=16, stage2_max_epochs=0,
                         run_id="paired_rank_v1", manifest_version=version, output_dir=str(out))
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.stage1_lr,
                                  weight_decay=config.stage1_weight_decay)
    best, history = -1, []
    for epoch in range(1, config.stage1_max_epochs + 1):
        total = 0.
        for indices in torch.randperm(len(training)).split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.stack([objective(head, training[i][1]) for i in indices]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        accuracy, _ = evaluate(head, validation, "candidate", version)
        history.append(dict(epoch=epoch, loss=total / len(training), balanced_accuracy=accuracy))
        print(history[-1], flush=True)
        if accuracy > best:
            best, best_epoch, state = accuracy, epoch, copy.deepcopy(head.state_dict())
    head.load_state_dict(state)
    metrics = dict(history=history, best_epoch=best_epoch, train_pairs=len(training),
                   validation_pairs=len(validation), backbone_checkpoint=digest,
                   torch=str(torch.__version__), threads=4, batch_unit="pairs")
    info = save_checkpoint(model, out / "paired.pth", config, metrics, "head_only")
    _, records = evaluate(head, validation, info["sha256"], version)
    write_scores_jsonl(records, out / "scores.jsonl")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/development/manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/paired"))
    args = parser.parse_args()
    run(args.manifest, args.out)
