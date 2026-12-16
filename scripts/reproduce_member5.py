"""Reproduce Member 5 from pinned Git objects. No training images or holdouts needed."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean

from src.calibrate import (
    assess, brier, fit_validation, load_scores, model_hash, sigmoid, write_json,
)


M1 = "bd93eed3d8795cd4e7fb660af8e867f08827dc79"
M2 = "bc173a4137f515eaa65f34971bea4c989e2ac4ad"
M3 = "a7575c2b7ca126854b80087f06142dd6338e8ecc"
M4 = "2a5ae8bd17affac96619ccfb7f59b06b3a56a390"
M6 = "30b6016ba9f9db63ed0f5d3022def78e16c35c4b"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def blob(revision: str, path: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{revision}:{path}"])


def table(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def inputs(out: Path) -> tuple[dict, dict]:
    """Verify file hashes and the common population before comparing runs."""
    files = {}
    for name in ("best_model.pth", "model_fp32.onnx", "model_int8_qdq.onnx"):
        data = blob(M1, f"models/{name}")
        digest = hashlib.sha256(data).hexdigest()
        require(digest == blob(M1, f"models/{name}.sha256").decode().split()[0], name)
        files[name] = dict(sha256=digest, bytes=len(data))
    data = blob(M3, "docs/member3/results/scores.jsonl")
    source = json.loads(blob(M4, "docs/member4/results/input.json"))
    require(source["sha256"] == hashlib.sha256(data).hexdigest(), "M3 score checksum")
    require(source["model_version"] == files["best_model.pth"]["sha256"], "checkpoint")
    audit = json.loads(blob(M2, "docs/member2/data_integrity_summary.json"))
    require(source["manifest_version"] == audit["manifest_sha256"], "manifest")
    (out / "reference.jsonl").write_bytes(data)
    base = load_scores(out / "reference.jsonl", "val")
    require(len(base) == 116 and all(base[0][k] == source[k] for k in
            ("run_id", "model_version", "manifest_version")), "M3 validation source")
    runs = {"reference": base}
    replay = json.loads(blob(M4, "docs/member4/results/fit_replay.json"))
    for arm in ("grid", "mixture"):
        data = blob(M4, f"docs/member4/results/{arm}.jsonl")
        # M4 hashed the original Windows line endings before Git normalization.
        digest = hashlib.sha256(data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
        require(digest == replay[arm]["scores_sha256"], f"{arm} score checksum")
        path = out / f"{arm}.jsonl"
        path.write_bytes(data)
        rows = load_scores(path, "val")
        require(model_hash(rows) == replay[arm]["checkpoint_sha256"] and
                rows[0]["manifest_version"] == replay[arm]["manifest_sha256"], f"{arm} model")
        for left, right in zip(base, rows, strict=True):
            require(all(left[k] == right[k] for k in ("image_id", "group_id", "label", "subtype"))
                    and len(left["local_logits"]) == len(right["local_logits"]), f"{arm} IDs/views")
        runs[arm] = rows
    return runs, files


def pair_audit(rows: list[dict]) -> list[dict]:
    """Technical checks of published records only, with no pixel or rights sign-off."""
    def ledger(name):
        text = blob(M4, f"docs/member4/results/{name}.csv").decode("utf-8-sig")
        records = [r for r in csv.DictReader(text.splitlines()) if r["split"] == "val"]
        by_id = {r["image_id"]: r for r in records}
        require(len(records) == len(by_id) == 58, name)
        return by_id

    checks, sources = ledger("mask_checks"), ledger("mask_decisions")
    groups = defaultdict(list)
    for r in rows:
        groups[r["group_id"]].append(r)
    require(len(groups) == 58, "expected 58 original-edit groups")
    pairs = []
    for group, pair in sorted(groups.items()):
        genuine, edit = sorted(pair, key=lambda r: r["label"])
        check, source = checks[edit["image_id"]], sources[edit["image_id"]]
        require((genuine["label"], edit["label"]) == (0, 1)
                and genuine["image_id"] == check["original_id"] == source["original_id"]
                and check["kind"] == source["mask_type"], f"unmatched pair {group}")
        boxes = genuine["local_boxes_original"]
        require(boxes == edit["local_boxes_original"], f"view mismatch {group}")
        # These complete M3 grids span the oriented image. Cross-check their extent.
        width, height = (round(max(b[axis] for b in boxes)) for axis in (2, 3))
        require(width * height == int(check["total"]) and check["aligned"] == "1"
                and int(check["changed_inside"]) > 0 and int(check["changed_outside"]) == 0,
                f"geometry or mask ledger mismatch {group}")
        fields = dict(group_id=group, original_id=genuine["image_id"], edited_id=edit["image_id"],
                      source=source["source"], subset=check["dataset"], mask=check["kind"],
                      grid_width=width, grid_height=height, patch_count=len(boxes))
        for name, record in (("original", genuine), ("edit", edit)):
            local = record["local_logits"]
            fields.update({
                f"{name}_global": record["global_logit"],
                f"{name}_strongest_local": max(local),
                f"{name}_patch_1based": local.index(max(local)) + 1,
                f"{name}_maximum": record["image_logit"],
            })
        fields["tied_max"] = genuine["image_logit"] == edit["image_logit"]
        fields["shared_winning_patch"] = (
            fields["tied_max"] and fields["original_patch_1based"] == fields["edit_patch_1based"]
            and all(r["image_logit"] > r["global_logit"] for r in pair)
        )
        pairs.append(fields)
    return pairs


def policy_check(out: Path) -> dict:
    """Run the pinned M6 CLI on the actual M5 handoff, isolated from the working tree."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "src").mkdir()
        for name in ("scores.py", "decision_policy.py", "evaluate.py"):
            (folder / "src" / name).write_bytes(blob(M6, "src/" + name))
        subprocess.run([
            sys.executable, "-m", "src.evaluate", "select", str(out / "scores.jsonl"),
            "--review-budget", "0.20", "0", "0.05", "0.10", "0.30", "0.50",
            "--seed", "42", "--random-repeats", "1000",
            "--policy", "policy.json", "--report", "report.json",
            "--decisions", str(out / "decisions.jsonl"),
        ], cwd=folder, check=True)
        result = json.loads((folder / "report.json").read_text(encoding="utf-8"))["splits"]["val"]
    actual, control = result["with_abstention"], result["random_review"]
    require((actual["review_count"], actual["false_ai_accusations"], actual["ai_flagged"],
             actual["ai_passed"], actual["answered"], control["review_count"]) ==
            (23, 46, 47, 0, 93, 23), "M6 policy counts changed")
    require(control["errors"]["mean"] == 46.585, "M6 random review mismatch")
    return dict(t_pass=result["t_pass"], t_flag=result["t_flag"], reviews=actual["review_count"],
                answered=actual["answered"], genuine_flags=actual["false_ai_accusations"],
                edits_flagged=actual["ai_flagged"], edits_passed=actual["ai_passed"],
                errors=actual["errors"], random_mean_errors=control["errors"]["mean"])


def comparison_row(name: str, rows: list[dict], scores: list[float]) -> dict:
    labels = [r["label"] for r in rows]
    pairs = defaultdict(dict)
    for r, p in zip(rows, scores, strict=True):
        pairs[r["group_id"]][r["label"]] = p
    fp = sum(pair[0] >= 0.50 for pair in pairs.values())
    tp = sum(pair[1] >= 0.50 for pair in pairs.values())
    return dict(method=name, images=len(rows), pairs=len(pairs), brier=brier(scores, labels),
                min_score=min(scores), max_score=max(scores), genuine_ge_050=fp, edits_ge_050=tp,
                balanced_accuracy=(tp + len(pairs) - fp) / (2 * len(pairs)),
                equal_pairs=sum(p[0] == p[1] for p in pairs.values()),
                reviews_020_090=sum(0.20 < p < 0.90 for p in scores))


def patch_tables(rows: list[dict], predictions: list[dict], t_flag: float) -> tuple[list, list]:
    """Separate natural patch counts from a within-image sensitivity analysis."""
    natural, sensitivity = [], []
    for kind in ("genuine_photo", "genuine_scan"):
        groups = defaultdict(list)
        for r, p in zip(rows, predictions, strict=True):
            require(r["image_id"] == p["image_id"], "prediction order")
            if r["subtype"] == kind:
                groups[len(r["local_logits"])].append((r, p))
        for count, group in sorted(groups.items()):
            for key in ("raw", "platt_oof"):
                scores = [p[key] for _, p in group]
                flags = sum(s >= 0.90 for s in scores)
                binary = sum(s >= 0.50 for s in scores)
                policy = sum(s >= t_flag for s in scores) if key == "raw" else None
                natural.append(dict(subtype=kind, patches=count, method=key, n=len(group),
                                    mean=fmean(scores), maximum=max(scores), binary_positives=binary,
                                    binary_rate=binary / len(group), demo_flags=flags,
                                    demo_rate=flags / len(group), m6_flags=policy,
                                    m6_rate=policy / len(group) if policy is not None else None))
        # Average over ALL k-subsets of each 3x3 grid. The denominator stays images.
        grid = groups[9]
        for k in range(10):
            means, rates = [], []
            for r, _ in grid:
                scores = [sigmoid(max((r["global_logit"], *subset)))
                          for subset in combinations(r["local_logits"], k)]
                means.append(fmean(scores))
                rates.append(fmean(s >= 0.50 for s in scores))
            sensitivity.append(dict(subtype=kind, patches=k, images=len(grid),
                                    mean_score=fmean(means), expected_binary_rate=fmean(rates)))
    return natural, sensitivity


def reproduce(out: Path) -> None:
    out = out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    summary = out / "results"
    summary.mkdir(exist_ok=True)
    runs, files = inputs(out)
    rows = runs["reference"]
    pairs = pair_audit(rows)
    table(out / "pair_audit.csv", pairs)
    report, predictions = fit_validation(rows, model_hash(rows), out)
    policy = policy_check(out)
    (summary / "calibration.json").write_bytes((out / "calibration.json").read_bytes())
    table(summary / "folds.csv", report["folds"])
    table(summary / "reliability.csv", [
        dict(method=name, **bucket)
        for name, bins in report["reliability"].items() for bucket in bins
    ])
    natural, sensitivity = patch_tables(rows, predictions, policy["t_flag"])
    table(summary / "genuine_patches.csv", natural)
    table(summary / "patch_sensitivity.csv", sensitivity)
    comparison = [
        comparison_row(name, rows, [p[key] for p in predictions])
        for name, key in (("maximum", "raw"), ("maximum_platt_oof", "platt_oof"),
                          ("prevalence_oof", "prevalence_oof"))
    ]
    comparison.append(comparison_row("whole", rows, [sigmoid(r["global_only_logit"]) for r in rows]))
    # The maximum failed the v1.0 validation goal. Test one fixed alternative.
    top = [fmean(sorted([r["global_logit"], *r["local_logits"]])[-3:]) for r in rows]
    top_report, top_predictions = assess(rows, top)
    write_json(out / "top3_report.json", top_report)
    for key in ("raw", "platt_oof"):
        comparison.append(comparison_row("top3_" + key, rows, [p[key] for p in top_predictions]))
    for arm in ("grid", "mixture"):
        other = runs[arm]
        result, scores = fit_validation(other, model_hash(other), out / arm)
        for key in ("raw", "platt_oof"):
            if key in result["brier"]:
                comparison.append(comparison_row("m4_" + arm + "_" + key, other, [p[key] for p in scores]))
    table(summary / "comparison.csv", comparison)
    checks = dict(
        files=files, matched_pairs=len(pairs),
        mask_ledger_counts=dict(Counter(p["mask"] for p in pairs)),
        source_counts=dict(Counter(p["subset"] for p in pairs)),
        tied_maxima=sum(p["tied_max"] for p in pairs),
        shared_winning_patches=sum(p["shared_winning_patch"] for p in pairs),
        member6_validation=policy,
    )
    write_json(summary / "checks.json", checks)
    print(f"{len(pairs)} validation pairs. Brier: {report['brier']}")
    print(f"Selected: {report['selected']}. {report['reason']}.")
    print(f"Member 6: {policy}")
    print(f"Aggregates: {summary}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/member5"))
    args = parser.parse_args()
    try:
        reproduce(args.out)
    except subprocess.CalledProcessError as exc:
        parser.error(f"{exc}. Check the pinned commits are available in the clone.")
