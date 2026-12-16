"""Members 1/5/6. Fit an image-level classifier on the shared MobileNet views.

The max reduction is inside the loss. Edited images provide a bag label only:
no patch inherits an edit label without evidence. The same native context is
broadcast to every view. Both the standardization and weights use train only.
"""
import argparse
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
from collections import Counter

import numpy as np
import onnx
import torch
from torch import nn

from scripts.screen_features import (BASES, CACHE, CONDITIONS, QUARANTINE, ROOT,
                                     backbone, development, session)
from src.calibrate import Calibration, assess
from src.acceptance import quality_checks
from src.decision_policy import Thresholds
from src.evaluate import Sample, apply_policy, count_metrics
from src.forensics import VERSION
from src.metrics import binary_metrics, breakdown
from src.scores import SUBTYPES


class ScreenHead(nn.Module):
    """One logit per RGB view with a shared image-context bias."""
    def __init__(self, train_features):
        super().__init__()
        self.register_buffer("center", train_features.mean(0))
        self.register_buffer("spread", train_features.std(0).clamp_min(1e-5))
        self.rgb = nn.Linear(1024, 1, bias=False)
        self.context = nn.Sequential(nn.Linear(len(self.center), 128), nn.ReLU(),
                                     nn.Dropout(.1), nn.Linear(128, 48), nn.ReLU(),
                                     nn.Linear(48, 1))
        nn.init.zeros_(self.rgb.weight)

    def forward(self, embedding, native):
        z = ((native - self.center) / self.spread).clamp(-6., 6.)
        bias = self.context(z)
        if embedding.ndim == 3:
            bias = bias.unsqueeze(1)
        return self.rgb(embedding * .05) + bias


def read_cache(folder, kind, condition, digest, n):
    with np.load(folder / f"{kind}-{condition}.npz", allow_pickle=False) as data:
        x, counts = data["x"], data["counts"]
        if (str(data["manifest"]) != digest or counts.shape != (n,) or sum(counts) != len(x)
                or min(counts) < 1 or max(counts) > (1 if kind in ("native", "edges") else 10)
                or x.shape != (sum(counts), {"native": 142, "edges": 5}.get(kind, 1024))
                or not np.isfinite(x).all()):
            raise ValueError("Invalid or stale feature cache")
    return torch.from_numpy(x), torch.from_numpy(counts)


def tensors(folder, variant, conditions, digest, rows):
    n = len(rows)
    data = []
    for cond in conditions:
        native, _ = read_cache(folder, "native", cond, digest, n)
        extras, _ = read_cache(folder, "edges", cond, digest, n)
        native = torch.cat([native, extras], dim=1)
        hidden, counts = read_cache(folder, variant, cond, digest, n)
        valid = torch.arange(10)[None, :] < counts[:, None]
        views = torch.zeros(n, 10, 1024)
        views[valid] = hidden
        data.append((views, native, valid))
    return tuple(torch.cat(xs) for xs in zip(*data))


def image_logits(model, x, native, valid):
    views = model(x, native).squeeze(-1)
    return views.masked_fill(~valid, -torch.inf).max(dim=1).values


def fit(rows, data, conditions, epochs, seed):
    x, native, valid = data
    train = torch.tensor([r["split"] == "train" for r in rows]*len(conditions))
    y = torch.tensor([int(r["label"]) for r in rows]*len(conditions), dtype=torch.float32)
    indices = torch.where(train)[0]
    model = ScreenHead(native[train])
    counts = Counter(r["subtype"] for r in rows if r["split"] == "train")
    if set(counts) != set(SUBTYPES):
        raise ValueError("All six training subtypes required")
    # Temper the subtype imbalance. Each source image contributes one loss per
    # condition, independent of patch count. Originals receive half the weight.
    weight = torch.tensor([(max(counts.values())/counts[r["subtype"]])**.5
                           for r in rows]*len(conditions))
    weight[:len(rows)] *= max(1, len(conditions)-1)
    weight /= weight[train].mean()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.001)
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    best, history, state = None, [], None
    val = torch.where(~train)[0]
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        for i in indices[torch.randperm(len(indices), generator=gen)].split(128):
            optimizer.zero_grad(set_to_none=True)
            z = image_logits(model, x[i], native[i], valid[i])
            loss = (weight[i]*criterion(z, y[i])).mean()
            if not torch.isfinite(loss):
                raise ValueError("Training diverged")
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([image_logits(model, x[i], native[i], valid[i])
                                for i in val.split(256)])
            correct = ((logits >= 0) == y[val]).float()
            recalls = [correct[y[val] == c].reshape(len(conditions), -1).mean(1) for c in (0, 1)]
            ba = (recalls[0]+recalls[1])/2
            brier = (torch.sigmoid(logits)-y[val]).square().mean().item()
            objective = .5*(ba[0]+ba.mean()).item()
            history.append(dict(epoch=epoch+1, balanced_accuracy=ba.tolist(), brier=brier))
            if best is None or (objective, -brier) > best:
                best, state = (objective, -brier), copy.deepcopy(model.state_dict())
                selected = epoch+1
            elif epoch+1-selected >= 5:
                break
    model.load_state_dict(state)
    return model, selected, history


def export(model, variant, path, x, native):
    base = backbone(variant)
    hidden = base.graph.output[0].name
    buf = io.BytesIO()
    torch.onnx.export(model, (x, native), buf, opset_version=17, dynamo=False,
                      input_names=["embedding", "native"], output_names=["logits"],
                      dynamic_axes={"embedding": {0: "batch_size"}, "logits": {0: "batch_size"}})
    head = onnx.load_from_string(buf.getvalue())
    # Exporters differ in IR version even for identical opsets.
    head.ir_version = base.ir_version
    merged = onnx.compose.merge_models(base, head, io_map=[(hidden, "embedding")])
    onnx.checker.check_model(merged)
    rgb = np.random.default_rng(42).normal(size=(4, 3, 224, 224)).astype("float32")
    before = session(base)
    after = session(merged)
    for n in (1, 4):
        expected = model(torch.from_numpy(before.run(None, {"views": rgb[:n]})[0]), native)
        actual = after.run(None, {"views": rgb[:n], "native": native.numpy()})[0]
        np.testing.assert_allclose(actual, expected.detach().numpy(), atol=1e-4, rtol=1e-4)
    blob = merged.SerializeToString()
    path.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def evaluate(samples, thresholds):
    verdicts = apply_policy(samples, thresholds)
    counts = count_metrics([(s.row["label"], d) for s, (d, _) in zip(samples, verdicts, strict=True)])
    return dict(binary=binary_metrics(samples), decisions=counts, by_group=breakdown(samples, verdicts),
                targets=quality_checks(samples, verdicts))


def choose_thresholds(samples):
    # Never auto-pass or flag in the middle 80% of the score range. Tighten
    # each cutoff independently to protect the worst validation subtype.
    def limit(label, cutoff, decision, budget):
        def domain(s):
            return s.row["subtype"], s.row.get("condition", "original")
        for sub in {domain(s) for s in samples if s.row["label"] == label}:
            part = [s for s in samples if domain(s) == sub]
            if sum(d == decision for d, _ in apply_policy(part, cutoff)) > budget*len(part):
                return False
        return True
    candidates = [.1, .09, .08, .07, .06, .05, .04, .03, .025, .02, .015,
                  .01, .005, .001, .0001, .00001, .000001, 0.]
    low = next((t for t in candidates if limit(1, Thresholds(t, 1.), "pass", .1)), 0.)
    high = next((1-t for t in candidates if limit(0, Thresholds(0., 1-t), "flag", .01)), 1.)
    return Thresholds(low, high)


def check_development(rows):
    groups, ids, hashes = {}, set(), set()
    for r in rows:
        label, group = int(r["label"]), r["group_id"]
        if (r["split"] not in ("train", "val") or not r["image_id"] or not r["sha256"]
                or r["subtype"] not in SUBTYPES or label != int(not r["subtype"].startswith("genuine_"))):
            raise ValueError("Invalid subtype or binary label")
        if not group or groups.setdefault(group, r["split"]) != r["split"]:
            raise ValueError("Conflicting development groups")
        if r["image_id"] in ids or r["sha256"] in hashes:
            raise ValueError("Duplicate development image")
        ids.add(r["image_id"])
        hashes.add(r["sha256"])


def run(root, folder, out, variant, conditions, epochs, seed=42, mobile=None, camera=None):
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    rows, digest = development(root)
    if conditions[0] != "original" or len(set(conditions)) != len(conditions):
        raise ValueError("Original must be first, each condition once")
    data = tensors(folder, variant, conditions, digest, rows)
    hashes = {}
    for name, path in (("mobile", mobile), ("camera", camera)):
        if not path:
            continue
        controls, key = development(path)
        hashes[name+"_sha256"] = key
        extra = tensors(folder / name, variant, conditions, key, controls)
        keep = torch.tensor([r["group_id"] not in QUARANTINE for r in controls])
        data = tuple(torch.cat((a.unflatten(0, (len(conditions), -1)),
                                b.unflatten(0, (len(conditions), -1))[:, keep]), dim=1).flatten(0, 1)
                     for a, b in zip(data, extra, strict=True))
        rows += [r for r, retain in zip(controls, keep) if retain]
    check_development(rows)
    val = validation_rows(rows)
    model, selected, history = fit(rows, data, conditions, epochs, seed)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f"{variant}.{suffix}").exists() for suffix in ("pth", "onnx", "json")):
        raise FileExistsError("Use a fresh output directory to preserve the previous run")
    x, native, valid = data
    model.eval()
    sha = export(model, variant, out / f"{variant}.onnx", x[0, :2], native[:1])
    torch.save(model.state_dict(), out / f"{variant}.pth")
    metadata = dict(model_sha256=sha, variant=variant, feature_version=VERSION,
                    parent_sha256=hashlib.sha256(BASES[variant].read_bytes()).hexdigest(),
                    development_sha256=digest, **hashes,
                    excluded_groups=sorted(QUARANTINE) if camera else [],
                    selected_epoch=selected, seed=seed,
                    conditions=conditions, training_images=len(rows)-len(val), validation_images=len(val))
    idx = torch.tensor([i for i, row in enumerate(rows) if row["split"] == "val"])
    with torch.no_grad():
        logits = torch.cat([image_logits(model, x[i], native[i], valid[i])
                            for j in range(len(conditions))
                            for i in (idx+j*len(rows)).split(256)]).tolist()
    assess_export(out, metadata, val, logits, history)


def validation_rows(rows):
    with Path("docs/member4/results/validation_areas.csv").open(encoding="utf-8-sig") as stream:
        bands = {r["image_id"]: r["area_bucket"] for r in csv.DictReader(stream)}
    val = [dict(r, label=int(r["label"]), area_bucket=bands.get(r["image_id"], "unknown"))
           for r in rows if r["split"] == "val"]
    if {r["subtype"] for r in val} != set(SUBTYPES):
        raise ValueError("All six validation subtypes required")
    return val


def assess_export(out, metadata, val, logits, history):
    variant, conditions = metadata["variant"], metadata["conditions"]
    results, cohorts = {}, {}
    if len(logits) != len(conditions)*len(val) or not np.isfinite(logits).all():
        raise ValueError("Invalid validation scores")
    # All upload variants share the original group and therefore the same fold.
    assessment, _ = assess(val*len(conditions), logits)
    cal = Calibration(**assessment["selected"])
    metadata.update(assessment["selected"])
    for j, condition in enumerate(conditions):
        z = logits[j*len(val):(j+1)*len(val)]
        cohorts[condition] = [Sample(dict(r, condition=condition), cal.probability(v), cal.calibration_status,
                          min(int(r["width"]), int(r["height"]))//(2 if condition == "half_size" else 1),
                          False) for r, v in zip(val, z, strict=True)]
    thresholds = choose_thresholds([s for samples in cohorts.values() for s in samples])
    metadata["thresholds"] = dict(pass_score=thresholds.t_pass, flag_score=thresholds.t_flag)
    for condition, samples in cohorts.items():
        result = results[condition] = evaluate(samples, thresholds)
        binary = result["binary"]
        print(variant, condition, binary["balanced_accuracy"], binary["mean_ai_score"],
              result["decisions"]["counts_by_true_label"], flush=True)
    (out / f"{variant}.json").write_text(json.dumps(dict(metadata=metadata, history=history,
            calibration=assessment, validation=results), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variant", choices=BASES, required=True)
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--mobile", type=Path)
    p.add_argument("--camera", type=Path)
    args = p.parse_args()
    run(args.root, args.cache, args.out, args.variant, list(args.conditions), args.epochs,
        mobile=args.mobile, camera=args.camera)
