"""Check M1 ONNX exports on M3 fixtures or the exact approved validation manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import platform
import struct
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

from scripts.reproduce_member5 import M1, M3, M6, blob, require
from src.calibrate import fit_validation, load_scores, sigmoid, write_json
from src.scores import write_scores_jsonl

VIEWS = "da204a1e680f6c9eb5438acde9f66f9f0cf5545a"
INVENTORY = "reports/member2_final/approval_ready/manifest_with_audit.csv"


def read_inventory(archive: ZipFile):
    data = archive.read(INVENTORY)
    rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    by_id = {}
    for row in rows:
        require(row["image_id"] not in by_id, "duplicate inventory ID")
        by_id[row["image_id"]] = row
    return by_id, hashlib.sha256(data).hexdigest()


def verified_bytes(archive: ZipFile, record: dict) -> bytes:
    require(record["proposed_split"] in ("train", "val") and
            record["split"] in ("unassigned", record["proposed_split"]), "blocked non-development row")
    data = archive.read(record["relative_path"])
    require(hashlib.sha256(data).hexdigest() == record["sha256"], "image hash mismatch")
    return data


def validation_images(archive: ZipFile, index: dict, reference: list[dict], submission):
    """Use published validation IDs only. The inventory is a byte source, never a new split."""
    for r in reference:
        source = index[r["image_id"]]
        require(r["split"] == source["proposed_split"] == "val" and
                all(str(r[k]) == source[k] for k in ("label", "group_id", "subtype")),
                "validation cohort mismatch")
        yield submission(r["image_id"], verified_bytes(archive, source),
                         {k: r[k] for k in ("group_id", "split", "label", "subtype")})


@contextmanager
def cpu_model(path: Path, backend: str):
    if backend == "onnxruntime":
        import onnxruntime
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        yield lambda views: session.run(["logits"], {"views": views})[0]
        return

    # Keep one CPU session alive. Only normalized tensors cross the local pipe.
    import numpy as np
    script = Path(__file__).with_name("member5_winml.ps1")
    command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(script), str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def predict(views):
            proc.stdin.write(struct.pack("<i", len(views)))
            proc.stdin.write(views.astype("<f4", copy=False).tobytes())
            proc.stdin.flush()
            output = proc.stdout.read(4 * len(views))
            if len(output) != 4 * len(views):
                raise RuntimeError("Windows ML did not return a logit for every view")
            return np.frombuffer(output, dtype="<f4")

        try:
            yield predict
        finally:
            if proc.poll() is None:
                proc.stdin.write(struct.pack("<i", 0))
                proc.stdin.flush()
    if proc.returncode:
        raise RuntimeError("Windows ML failed")


def compare(reference, exported):
    """Require matching IDs, metadata and crop order before measuring drift."""
    gaps, scores, flips = [], [], 0
    for left, right in zip(reference, exported, strict=True):
        for key in ("image_id", "group_id", "label", "split", "subtype", "manifest_version"):
            require(left.get(key) == right.get(key), f"export mismatch in {key}")
        require(left["local_boxes_original"] == right["local_boxes_original"], "view geometry changed")
        a = [left["global_logit"], *left["local_logits"]]
        b = [right["global_logit"], *right["local_logits"]]
        gaps.extend(abs(x - y) for x, y in zip(a, b, strict=True))
        scores.append(abs(sigmoid(max(a)) - sigmoid(max(b))))
        flips += (max(a) >= 0) != (max(b) >= 0)
    return dict(images=len(scores), views=len(gaps), max_view_logit_gap=max(gaps),
                view_gaps_above_1e_5=sum(x > 1e-5 for x in gaps),
                mean_score_gap=fmean(scores), max_score_gap=max(scores), binary_changes=flips)


def decision_check(rows, thresholds, reference):
    """Stress-test the original validation boundaries without selecting new ones."""
    raw = [(r["label"], sigmoid(r["image_logit"])) for r in rows]
    low, high = thresholds
    flags = [sum(y == label and p >= 0.5 for y, p in raw) for label in (0, 1)]
    totals = [sum(y == label for y, _ in raw) for label in (0, 1)]
    def verdict(score):
        return "pass" if score <= low else "flag" if score >= high else "review"
    changes = sum(verdict(score) != verdict(sigmoid(r["image_logit"]))
                  for (_, score), r in zip(raw, reference, strict=True))
    return dict(genuine_ge_050=flags[0], edits_ge_050=flags[1],
                balanced_accuracy=(1 - flags[0] / totals[0] + flags[1] / totals[1]) / 2,
                fixed_band_changes=changes,
                fixed_band_reviews=sum(low < p < high for _, p in raw),
                fixed_band_genuine_flags=sum(y == 0 and p >= high for y, p in raw),
                fixed_band_edit_passes=sum(y == 1 and p <= low for y, p in raw))


def view_module():
    """Load the pinned Member 3 geometry without switching or merging branches."""
    with tempfile.TemporaryDirectory() as tmp:
        views = Path(tmp) / "member3_views"
        views.mkdir()
        (views / "__init__.py").touch()
        for filename in ("benchmark_views.py", "preprocessing.py", "patch_extraction.py"):
            (views / filename).write_bytes(blob(VIEWS, "src/" + filename))
        sys.path.insert(0, tmp)
        try:
            from member3_views import benchmark_views
            return benchmark_views
        finally:
            sys.path.pop(0)


def check(out: Path, backend: str, archive: Path | None):
    import PIL
    import numpy

    views = view_module()
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        report = dict(backend=backend, scope="val" if archive else "synthetic_fixtures",
                      python=platform.python_version(), pillow=PIL.__version__, numpy=numpy.__version__)
        if archive:
            source = out / "reference.jsonl"
            source.write_bytes(blob(M3, "docs/member3/results/scores.jsonl"))
            reference = load_scores(source, "val")
            version = reference[0]["manifest_version"]
            report["validation_manifest_version"] = version
            with ZipFile(archive) as z:
                index, report["inventory_sha256"] = read_inventory(z)
                samples = list(validation_images(z, index, reference, views.Submission))
            require(len(samples) == 116, "expected all 116 published images")
            # M6's full precision primary point recorded in M3's policy replay.
            budgets = blob(VIEWS, "docs/member3/comparison/review_budgets.csv").decode()
            point = next(p for p in csv.DictReader(budgets.splitlines())
                         if p["method"] == "patches" and float(p["target"]) == 0.2)
            thresholds = (float(point["t_pass"]), float(point["t_flag"]))
            report["fixed_band"] = dict(policy_commit=M6, t_pass=thresholds[0], t_flag=thresholds[1])
            report["checkpoint"] = decision_check(reference, thresholds, reference)
        else:
            samples = views.fixture_images()
        exports = {}
        for name in ("model_fp32.onnx", "model_int8_qdq.onnx"):
            model = Path(tmp) / name
            model.write_bytes(blob(M1, "models/" + name))
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            require(digest == blob(M1, f"models/{name}.sha256").decode().split()[0], name)
            rows = []
            with cpu_model(model, backend) as predict:
                for sample in samples:
                    result = views.score_image(sample.source, predict, local=True)
                    result["local_boxes_original"] = [list(b) for b in result["local_boxes_original"]]
                    row = dict(image_id=sample.image_id, **sample.metadata, **result)
                    if archive:
                        row.update(model_version=digest, manifest_version=version, run_id=model.stem + "_val")
                    rows.append(row)
            exports[model.stem] = rows
            stats = {"sha256": digest}
            if archive:
                stats["vs_checkpoint"] = compare(reference, rows)
                run = out / model.stem
                path = write_scores_jsonl(rows, run / "views.jsonl")
                fit, _ = fit_validation(load_scores(path, "val"), digest, run)
                stats.update(brier=fit["brier"], selected=fit["selected"], reason=fit["reason"],
                             **decision_check(rows, thresholds, reference))
            else:
                stats["fixture_maxima"] = [r["image_logit"] for r in rows]
            report[model.stem] = stats
        report["int8_vs_fp32"] = compare(exports["model_fp32"], exports["model_int8_qdq"])
        write_json(out / "export_check.json", report)
        print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("winml", "onnxruntime"),
                        default="winml" if os.name == "nt" else "onnxruntime")
    parser.add_argument("--archive", type=Path, help="private Member 2 ZIP, omit for synthetic fixtures")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    check(args.out, args.backend, args.archive)
