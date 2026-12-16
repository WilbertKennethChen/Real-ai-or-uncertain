"""Fit on grouped validation logits or apply one frozen image scorer (Python 3.10+)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import Sequence

from .scores import SUBTYPES, aggregate_image_logit, validate_score_dict, write_scores_jsonl


def sigmoid(x: float) -> float:
    z = math.exp(-abs(x))
    return (1.0 if x >= 0 else z) / (1.0 + z)


def _finite(x: object) -> bool:
    return type(x) in (float, int) and math.isfinite(x)


@dataclass(frozen=True)
class Calibration:
    calibrator_a: float = 1.0
    calibrator_b: float = 0.0
    calibration_status: str = "uncalibrated"

    def __post_init__(self):
        a, b = self.calibrator_a, self.calibrator_b
        if not _finite(a) or not _finite(b) or a <= 0:
            raise ValueError("expected finite coefficients and calibrator_a > 0")
        if self.calibration_status not in ("calibrated", "uncalibrated"):
            raise ValueError("invalid calibration_status")
        if self.calibration_status == "uncalibrated" and (a, b) != (1, 0):
            raise ValueError("uncalibrated scores must use the identity transform")

    def probability(self, x: float) -> float:
        return sigmoid(self.calibrator_a * x + self.calibrator_b)

    @classmethod
    def from_metadata(cls, metadata: dict, model_sha256: str) -> Calibration:
        if metadata["aggregation_rule"] != "max":
            raise ValueError("expected max aggregation")
        if not re.fullmatch("[0-9a-f]{64}", model_sha256) or metadata["model_sha256"] != model_sha256:
            raise ValueError("calibration belongs to a different model")
        return cls(metadata["calibrator_a"], metadata["calibrator_b"], metadata["calibration_status"])


def score_image(global_logit: float, local_logits: Sequence[float],
                calibration: Calibration = Calibration()) -> dict:
    """Member 6 uses score_calibrated. It equals manipulation_score on raw fallback."""
    if len(local_logits) > 9 or not all(_finite(x) for x in (global_logit, *local_logits)):
        raise ValueError("expected a finite global logit and up to nine finite local logits")
    x = aggregate_image_logit(global_logit, local_logits)
    return {
        "image_logit": x, "patch_count": len(local_logits), "aggregation_rule": "max",
        "global_score": sigmoid(global_logit), "local_scores": [sigmoid(v) for v in local_logits],
        "manipulation_score": sigmoid(x), "score_calibrated": calibration.probability(x),
        **asdict(calibration),
    }


class UnsupportedFit(ValueError):
    """No stable, finite, strictly increasing logistic fit is available."""


def fit_platt(logits: Sequence[float], labels: Sequence[int]) -> Calibration:
    """Maximum-likelihood logistic regression with intercept, in standardized units."""
    if len(logits) != len(labels) or not all(_finite(x) for x in logits):
        raise ValueError("expected equally many finite logits and labels")
    if any(type(y) is not int or y not in (0, 1) for y in labels):
        raise ValueError("expected binary integer labels")
    if len(set(labels)) < 2:
        raise UnsupportedFit("missing class")
    center = fmean(logits)
    scale = math.hypot(*(x - center for x in logits)) / math.sqrt(len(logits))
    if not math.isfinite(scale) or scale < 1e-12:
        raise UnsupportedFit("constant or ill-conditioned logits")
    x = [(v - center) / scale for v in logits]
    positive = [v for v, y in zip(x, labels) if y]
    negative = [v for v, y in zip(x, labels) if not y]
    # Convex loss has its constrained optimum at slope zero in this case.
    if fmean(positive) <= fmean(negative):
        raise UnsupportedFit("nonpositive slope")
    if min(positive) >= max(negative):
        raise UnsupportedFit("complete or quasi separation")

    a, b = 0.0, math.log(len(positive) / len(negative))
    for _ in range(80):
        ga = gb = haa = hab = hbb = 0.0
        for v, y in zip(x, labels):
            p = sigmoid(a * v + b)
            w = p * (1 - p)
            ga += v * (p - y)
            gb += p - y
            haa += v * v * w
            hab += v * w
            hbb += w
        det = haa * hbb - hab * hab
        if det <= 1e-14:
            raise UnsupportedFit("singular curvature")
        da, db = (ga * hbb - gb * hab) / det, (gb * haa - ga * hab) / det
        # Bound each Newton step in standardized coordinates.
        damping = max(1.0, abs(da), abs(db))
        a -= da / damping
        b -= db / damping
        if max(abs(da), abs(db)) < 1e-10 and a > 0:
            return Calibration(a / scale, b - a * center / scale, "calibrated")
    raise UnsupportedFit("did not converge")


def load_scores(path: Path, split: str) -> list[dict]:
    """Read a single raw run, preserving view order, boxes and any dimensions."""
    rows, seen = [], set()
    with path.open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                validate_score_dict(r)
                if r["split"] != split:
                    raise ValueError(f"expected only {split} rows")
                if r["subtype"] not in SUBTYPES or type(r["label"]) is not int or (
                    r["label"] != int(not r["subtype"].startswith("genuine_"))
                ):
                    raise ValueError("invalid label/subtype")
                if r["image_id"] in seen:
                    raise ValueError("duplicate image_id")
                seen.add(r["image_id"])
                if {"decision", "policy_version", "score_calibrated", "calibration_status",
                    "calibrator_a", "calibrator_b", "policy_score"} & r.keys():
                    raise ValueError("supply the original per-view predictions")
                if r.get("aggregation_rule", "max") != "max":
                    raise ValueError("expected max aggregation")
                expected = score_image(r["global_logit"], r["local_logits"])
                for key in ("patch_count", "image_logit"):
                    if key in r and r[key] != expected[key]:
                        raise ValueError(f"{key} disagrees with raw views")
                if "local_boxes_original" in r and len(r["local_boxes_original"]) != expected["patch_count"]:
                    raise ValueError("patch coordinates disagree with patch count")
                rows.append(r)
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"{path}:{i}: {exc}") from exc
    if len({(r["run_id"], r["manifest_version"], r["model_version"]) for r in rows}) != 1:
        raise ValueError("expected one nonempty run, model and manifest")
    return sorted(rows, key=lambda r: r["image_id"])


def model_hash(rows: list[dict], model: Path | None = None) -> str:
    """M3 uses the SHA-256 as model_version. M1 may use a symbolic version."""
    version = rows[0]["model_version"]
    recorded = {r["model_sha256"] for r in rows if "model_sha256" in r}
    if recorded and any("model_sha256" not in r for r in rows):
        raise ValueError("missing model SHA-256 on part of run")
    if re.fullmatch("[0-9a-f]{64}", version):
        recorded.add(version)
    if model is not None:
        recorded.add(hashlib.sha256(model.read_bytes()).hexdigest())
    if len(recorded) != 1 or not re.fullmatch("[0-9a-f]{64}", next(iter(recorded))):
        raise ValueError("missing or conflicting model SHA-256, supply the matching --model")
    return recorded.pop()


def group_folds(rows: list[dict], seed: int = 42) -> dict[str, int]:
    """Round-robin within subtype compositions. Keep an original and all edits together."""
    strata = defaultdict(list)
    for r in rows:
        strata[r["group_id"]].append(r["subtype"])
    ordered = sorted(strata, key=lambda g: (
        sorted(strata[g]), hashlib.sha256(f"{seed}:{g}".encode()).digest()
    ))
    return {g: i % min(5, len(ordered)) for i, g in enumerate(ordered)}


def brier(scores, labels) -> float:
    return fmean((p - y) ** 2 for p, y in zip(scores, labels, strict=True))


def reliability_bins(scores, labels) -> list[dict]:
    bins = [[] for _ in range(10)]
    for p, y in zip(scores, labels, strict=True):
        bins[min(9, int(p * 10))].append((p, y))
    return [
        dict(lower=i / 10, upper=(i + 1) / 10, count=len(bucket),
             mean_score=fmean(p for p, _ in bucket) if bucket else None,
             observed_fraction=fmean(y for _, y in bucket) if bucket else None)
        for i, bucket in enumerate(bins)
    ]


def assess(rows: list[dict], logits: list[float]) -> tuple[dict, list[dict]]:
    """Cross-fit an experimental candidate. Never use its in-sample fit as evidence."""
    if not rows or any(r["split"] != "val" for r in rows):
        raise ValueError("calibration requires validation rows only")
    labels = [r["label"] for r in rows]
    raw = [sigmoid(x) for x in logits]
    folds = group_folds(rows)
    predictions = [
        dict(image_id=r["image_id"], group_id=r["group_id"], label=r["label"],
             fold=folds[r["group_id"]], raw=p, platt_oof=None, prevalence_oof=None)
        for r, p in zip(rows, raw, strict=True)
    ]
    details = []
    for fold in sorted(set(folds.values())):
        train = [i for i, p in enumerate(predictions) if p["fold"] != fold]
        held = [i for i, p in enumerate(predictions) if p["fold"] == fold]
        y = [labels[i] for i in train]
        detail = dict(fold=fold, fit_images=len(train), held_images=len(held),
                      held_groups=sum(f == fold for f in folds.values()))
        details.append(detail)
        if train:
            prior = fmean(y)
            for i in held:
                predictions[i]["prevalence_oof"] = prior
        try:
            fit = fit_platt([logits[i] for i in train], y)
        except UnsupportedFit as exc:
            detail["unsupported"] = str(exc)
            continue
        detail.update(asdict(fit))
        for i in held:
            predictions[i]["platt_oof"] = fit.probability(logits[i])

    candidate = [p["platt_oof"] for p in predictions]
    prevalence = [p["prevalence_oof"] for p in predictions]
    comparison = {"raw": raw}
    if None not in prevalence:
        comparison["prevalence_oof"] = prevalence
    if None not in candidate:
        comparison["platt_oof"] = candidate
    losses = {name: brier(ps, labels) for name, ps in comparison.items()}
    result = {
        "images": len(rows), "groups": len(folds), "seed": 42, "folds": details,
        "brier": losses,
        "reliability": {name: reliability_bins(ps, labels) for name, ps in comparison.items()},
    }
    try:
        result["candidate_full_fit"] = asdict(fit_platt(logits, labels))
    except UnsupportedFit as exc:
        result["reason"] = str(exc)
    else:
        if len(folds) < 5 or "platt_oof" not in losses:
            result["reason"] = "insufficient groups or unsupported fold"
        elif losses["platt_oof"] >= min(losses["raw"], losses["prevalence_oof"]):
            result["reason"] = "out-of-fold Brier did not beat both raw and prevalence"
        else:
            result["reason"] = "supported fit and lower out-of-fold Brier than both baselines"
            result["selected"] = result["candidate_full_fit"]
    result.setdefault("selected", asdict(Calibration()))
    return result, predictions


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def scored_rows(rows: list[dict], metadata: dict, sha256: str):
    calibration = Calibration.from_metadata(metadata, sha256)
    for r in rows:
        if r["model_version"] != metadata["model_version"]:
            raise ValueError("model_version differs from validation")
        if r["split"] == "val" and r["manifest_version"] != metadata["validation_manifest_version"]:
            raise ValueError("different validation manifest")
        yield {
            **r, **score_image(r["global_logit"], r["local_logits"], calibration),
            "model_sha256": sha256,
            "validation_manifest_version": metadata["validation_manifest_version"],
        }


def fit_validation(rows: list[dict], sha256: str, out: Path) -> tuple[dict, list[dict]]:
    logits = [aggregate_image_logit(r["global_logit"], r["local_logits"]) for r in rows]
    report, predictions = assess(rows, logits)
    metadata = {
        "model_sha256": sha256, "model_version": rows[0]["model_version"],
        "validation_manifest_version": rows[0]["manifest_version"],
        "validation_run_id": rows[0]["run_id"], "aggregation_rule": "max",
        **report["selected"], "selection_reason": report["reason"],
    }
    out.mkdir(exist_ok=True, parents=True)
    write_scores_jsonl(scored_rows(rows, metadata, sha256), out / "scores.jsonl")
    write_json(out / "calibration.json", metadata)
    write_json(out / "report.json", report)
    with (out / "cross_validation.jsonl").open("w", encoding="utf-8") as stream:
        for p in predictions:
            stream.write(json.dumps(p, allow_nan=False) + "\n")
    return report, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="assess and select on val only")
    apply = commands.add_parser("apply", help="score one split without refitting")
    for command in (fit, apply):
        command.add_argument("scores", type=Path)
        command.add_argument("--model", type=Path, help="artifact to hash for symbolic model versions")
        command.add_argument("--out", type=Path, required=True, help="new output directory")
    apply.add_argument("--metadata", type=Path, required=True)
    apply.add_argument("--split", choices=("val", "test", "external"), required=True)
    args = parser.parse_args()
    try:
        rows = load_scores(args.scores, "val" if args.command == "fit" else args.split)
        sha256 = model_hash(rows, args.model)
        if args.out.exists():
            raise ValueError("choose a new output directory to preserve previous runs")
        if args.command == "fit":
            report, _ = fit_validation(rows, sha256, args.out)
            print(report["brier"], report["reason"])
        else:
            metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
            calibrated = list(scored_rows(rows, metadata, sha256))
            write_scores_jsonl(calibrated, args.out / "scores.jsonl")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
