"""Shared scores.jsonl schema, validation, and I/O helpers."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


SUBTYPES: tuple[str, ...] = (
    "genuine_photo",
    "generated_photo",
    "edited_photo",
    "genuine_scan",
    "generated_document",
    "edited_document",
)

REQUIRED_SCORE_FIELDS: tuple[str, ...] = (
    "run_id",
    "model_version",
    "manifest_version",
    "image_id",
    "group_id",
    "split",
    "label",
    "subtype",
    "global_logit",
    "local_logits",
)


@dataclass(frozen=True)
class ScoreRecord:
    """One per-image row in ``scores.jsonl``."""

    run_id: str
    model_version: str
    manifest_version: str
    image_id: str
    group_id: str
    split: str
    label: int
    subtype: str
    global_logit: float
    local_logits: list[float]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        validate_score_dict(payload)
        return payload

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "ScoreRecord":
        validate_score_dict(row)
        return cls(
            run_id=str(row["run_id"]),
            model_version=str(row["model_version"]),
            manifest_version=str(row["manifest_version"]),
            image_id=str(row["image_id"]),
            group_id=str(row["group_id"]),
            split=str(row["split"]),
            label=int(row["label"]),
            subtype=str(row["subtype"]),
            global_logit=float(row["global_logit"]),
            local_logits=[float(v) for v in row["local_logits"]],
        )


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_score_dict(row: dict[str, Any]) -> None:
    """Validate that a score dictionary contains all required fields with valid types."""
    if not isinstance(row, dict):
        raise ValueError(f"Expected dict row, got {type(row).__name__}")

    missing = [field for field in REQUIRED_SCORE_FIELDS if field not in row]
    if missing:
        raise ValueError(f"Missing required scores.jsonl fields: {', '.join(missing)}")

    for str_field in ("run_id", "model_version", "manifest_version", "image_id", "group_id", "split", "subtype"):
        value = row[str_field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Field {str_field!r} must be a non-empty string, got {value!r}")

    label = row["label"]
    if type(label) is not int or label not in (0, 1):
        raise ValueError(f"Field 'label' must be 0 or 1, got {label!r}")

    if not _is_finite_number(row["global_logit"]):
        raise ValueError(f"Field 'global_logit' must be a finite float, got {row['global_logit']!r}")

    local_logits = row["local_logits"]
    if not isinstance(local_logits, list) or len(local_logits) > 9:
        raise ValueError(f"Field 'local_logits' must be a list of floats, got {type(local_logits).__name__}")
    for idx, val in enumerate(local_logits):
        if not _is_finite_number(val):
            raise ValueError(f"Field 'local_logits[{idx}]' must be a finite float, got {val!r}")


def write_scores_jsonl(
    records: Iterable[ScoreRecord | dict[str, Any]],
    output_path: Path | str,
) -> Path:
    """Write per-image predictions to ``scores.jsonl`` (one JSON object per line)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in records:
            row = item.to_dict() if isinstance(item, ScoreRecord) else dict(item)
            validate_score_dict(row)
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    return path


def read_scores_jsonl(input_path: Path | str) -> list[ScoreRecord]:
    """Read and validate all rows from a ``scores.jsonl`` file."""
    path = Path(input_path)
    records: list[ScoreRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_no}: invalid JSON: {exc}") from exc
            try:
                records.append(ScoreRecord.from_dict(parsed))
            except ValueError as exc:
                raise ValueError(f"Line {line_no}: {exc}") from exc
    return records


def aggregate_image_logit(global_logit: float, local_logits: Sequence[float]) -> float:
    """v1.0 reference aggregation rule: ``max([global_logit, *local_logits])``."""
    return float(max([global_logit, *local_logits]))


def generate_dummy_scores_jsonl(
    output_path: Path | str,
    num_images: int = 12,
    seed: int = 42,
    run_id: str = "dummy-smoke-test",
    model_version: str = "mobilenetv3_small_v1_dummy",
    manifest_version: str = "manifest_v0_dummy",
) -> Path:
    """Generate a synthetic ``scores.jsonl`` file covering all 6 subtypes."""
    rng = random.Random(seed)
    records: list[ScoreRecord] = []
    for idx in range(num_images):
        subtype = SUBTYPES[idx % len(SUBTYPES)]
        label = 0 if subtype.startswith("genuine_") else 1
        # Include zero-patch cases (e.g. idx % 3 == 0) to verify empty local_logits handling
        num_locals = 0 if idx % 3 == 0 else rng.randint(1, 9)
        base = -1.5 if label == 0 else 1.5
        global_logit = round(base + rng.uniform(-0.8, 0.8), 6)
        local_logits = [round(base + rng.uniform(-1.0, 1.0), 6) for _ in range(num_locals)]
        records.append(
            ScoreRecord(
                run_id=run_id,
                model_version=model_version,
                manifest_version=manifest_version,
                image_id=f"dummy_img_{idx:04d}",
                group_id=f"dummy_grp_{idx // 2:04d}",
                split="val",
                label=label,
                subtype=subtype,
                global_logit=global_logit,
                local_logits=local_logits,
            )
        )
    return write_scores_jsonl(records, output_path)
