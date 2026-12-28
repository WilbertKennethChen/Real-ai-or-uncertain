"""Four-way ablation of Screen v2 (Table 16 of the report).

    python -m scripts.four_way_ablation

A  Global RGB      one whole-image embedding
B  RGB with crops  maximum over the RGB views
C  Native only     147 native features
D  Full model      RGB maximum plus the native term

Run it from the repository root in the training environment, with the private data and the
feature caches described in models/screen/USAGE.md. Every version uses fit() from
scripts/train_screen.py, so the splits, loss, weights, optimizer, epoch limit and checkpoint
rule are the ones used for Screen v2. Each fit is calibrated on validation data and read at
0.50. The test sets are scored once per fit and never choose anything.

Totals only go to outputs/ablation/. The packaged model and its cutoffs do not change.
"""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
import torch

import scripts.train_screen as ts
from scripts.screen_features import (CACHE, CONDITIONS, CONTROLS, QUARANTINE, ROOT,
                                     backbone, development, session)
from src.calibrate import fit_platt
from src.forensics import context
from src.patch_extraction import build_local_views
from src.preprocessing import build_global_view, decode_image, normalize_view

SCORES = Path("outputs/screen/revised")
TESTS = {"internal": (ROOT, "test.csv", "internal"),
         "external": (Path("data/external_pairs"), "fresh.csv", "fresh")}
# name: (keep the crops, keep the RGB branch, keep the native branch)
VERSIONS = {"A": (False, True, False), "B": (True, True, False),
            "C": (True, False, True), "D": (True, True, True)}
LABELS = {"A": "Global RGB", "B": "RGB with crops", "C": "Native only", "D": "Full model"}
PAIRS = (("B", "A"), ("C", "A"), ("D", "B"))


class Head(ts.ScreenHead):
    """The Screen v2 head with one branch optionally held at zero."""
    use_rgb = use_native = True

    def forward(self, embedding, native):
        z = ((native - self.center) / self.spread).clamp(-6., 6.) * float(self.use_native)
        bias = self.context(z)
        if embedding.ndim == 3:
            bias = bias.unsqueeze(1)
        return self.rgb(embedding * .05) * float(self.use_rgb) + bias


def development_data():
    """Same rows and tensors as train_screen.run with both control sets."""
    rows, digest = development(ROOT)
    data = ts.tensors(CACHE, "fp32", CONDITIONS, digest, rows)
    for name, folder in CONTROLS.items():
        controls, key = development(folder)
        extra = ts.tensors(CACHE / name, "fp32", CONDITIONS, key, controls)
        keep = torch.tensor([r["group_id"] not in QUARANTINE for r in controls])
        data = tuple(torch.cat((a.unflatten(0, (len(CONDITIONS), -1)),
                                b.unflatten(0, (len(CONDITIONS), -1))[:, keep]), dim=1).flatten(0, 1)
                     for a, b in zip(data, extra, strict=True))
        rows += [r for r, retain in zip(controls, keep) if retain]
    ts.check_development(rows)
    return rows, data


def test_data(name, cnn, workers):
    """Views and native features for the images scored in the final evaluation."""
    root, manifest, folder = TESTS[name]
    with (root / manifest).open(encoding="utf-8-sig", newline="") as f:
        paths = {r["image_id"]: root / r["relative_path"] for r in csv.DictReader(f)}
    rows = [json.loads(s) for s in (SCORES / folder / "original.jsonl").read_text(encoding="utf-8").splitlines()]

    def features(row):
        image = decode_image(paths[row["image_id"]])
        views = np.stack([normalize_view(v) for v in (build_global_view(image), *build_local_views(image))])
        return cnn.run(None, {"views": views})[0], context(image)

    with ThreadPoolExecutor(workers) as pool:
        found = list(pool.map(features, rows))
    x, valid = torch.zeros(len(rows), 10, 1024), torch.zeros(len(rows), 10, dtype=torch.bool)
    for i, (embedding, _) in enumerate(found):
        x[i, :len(embedding)] = torch.from_numpy(embedding)
        valid[i, :len(embedding)] = True
    native = torch.from_numpy(np.stack([n for _, n in found]))
    return (x, native, valid), np.array([r["label"] for r in rows]), np.array([r["group_id"] for r in rows])


def views(data, crops):
    """The global view is always first. Dropping the crops keeps only that view."""
    x, native, valid = data
    if not crops:
        x, valid = x[:, :1], valid[:, :1]
    return x, native, valid


def logits(model, data):
    with torch.no_grad():
        return torch.cat([ts.image_logits(model, *(t[i] for t in data))
                          for i in torch.arange(len(data[0])).split(256)]).numpy()


def balanced(correct, y):
    return 50 * (correct[y == 0].mean() + correct[y == 1].mean())


def interval(change, y, groups, draws, seed):
    """95% interval for a paired difference, resampling whole groups."""
    names, index = np.unique(groups, return_inverse=True)
    table = np.stack([np.bincount(index, weights=w, minlength=len(names)) for w in
                      (change * (y == 0), y == 0, change * (y == 1), y == 1)], axis=1)
    rng = np.random.default_rng(seed)
    total = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=draws) @ table
    total = total[(total[:, 1] > 0) & (total[:, 3] > 0)]
    return np.percentile(50 * (total[:, 0] / total[:, 1] + total[:, 2] / total[:, 3]), (2.5, 97.5))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("outputs/ablation"))
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Use a fresh output directory to preserve the previous run")
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)

    rows, data = development_data()
    held = [r["split"] == "val" for r in rows]
    val = torch.tensor(held * len(CONDITIONS)).nonzero().squeeze(1)
    y_val = [int(r["label"]) for r in rows if r["split"] == "val"] * len(CONDITIONS)
    print(f"{len(rows) - sum(held)} training and {sum(held)} validation images", flush=True)
    cnn = session(backbone("fp32"))
    tests = {}
    for name in TESTS:
        tests[name] = test_data(name, cnn, args.workers)
        print(f"Prepared {len(tests[name][1])} {name} images", flush=True)

    fits, correct, original = [], {}, ts.ScreenHead
    try:
        for version, (crops, use_rgb, use_native) in VERSIONS.items():
            ts.ScreenHead = type("Head", (Head,), dict(use_rgb=use_rgb, use_native=use_native))
            inputs = views(data, crops)
            for seed in args.seeds:
                torch.manual_seed(seed)
                model, epoch, _ = ts.fit(rows, inputs, CONDITIONS, 25, seed)
                model.eval()
                platt = fit_platt([float(v) for v in logits(model, [t[val] for t in inputs])], y_val)
                cutoff = -platt.calibrator_b / platt.calibrator_a
                for name, (features, y, _) in tests.items():
                    right = (logits(model, views(features, crops)) >= cutoff) == (y == 1)
                    correct.setdefault((version, name), []).append(right.astype(float))
                    fits.append(dict(version=version, inputs=LABELS[version], seed=seed, epoch=epoch, test=name,
                                     genuine_correct=int(right[y == 0].sum()), genuine=int((y == 0).sum()),
                                     ai_correct=int(right[y == 1].sum()), ai=int((y == 1).sum()),
                                     balanced_accuracy=round(balanced(right, y), 4)))
                print(version, LABELS[version], "seed", seed, "epoch", epoch,
                      *(f"{f['test']} {f['balanced_accuracy']:.2f}%" for f in fits[-2:]), flush=True)
    finally:
        ts.ScreenHead = original

    differences = []
    for first, second in PAIRS:
        for name, (_, y, groups) in tests.items():
            change = np.array(correct[first, name]) - np.array(correct[second, name])
            by_seed = [balanced(c, y) for c in change]
            low, high = interval(change.mean(0), y, groups, args.draws, 42)
            differences.append(dict(comparison=f"{first} - {second}", test=name, seeds=len(by_seed),
                                    difference=round(fmean(by_seed), 4), lower95=round(low, 4), upper95=round(high, 4),
                                    sd_over_seeds=round(stdev(by_seed), 4) if len(by_seed) > 1 else ""))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "fits.csv", fits)
    write(args.out / "differences.csv", differences)
    print("\nPaired differences in balanced accuracy, in percentage points")
    for d in differences:
        print(f"  {d['comparison']}  {d['test']:9}{d['difference']:+7.2f}  [{d['lower95']:+.2f}, {d['upper95']:+.2f}]")
    print("\nVersion D with seed 42 repeats the Screen v2 fit. The report gives 98.54% internal and 45.75% external.")


if __name__ == "__main__":
    main()
