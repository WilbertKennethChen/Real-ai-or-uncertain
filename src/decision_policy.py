"""Apply the shared decision policy to a scored image."""

from dataclasses import dataclass
from typing import Literal


MIN_SHORT_SIDE = 128
Decision = Literal["pass", "review", "flag", "error"]
ErrorReason = Literal["invalid_image", "runtime_error"]


def is_probability(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1


@dataclass(frozen=True)
class Thresholds:
    t_pass: float = 0.20
    t_flag: float = 0.90

    def __post_init__(self) -> None:
        if not (
            is_probability(self.t_pass)
            and is_probability(self.t_flag)
            and self.t_pass < self.t_flag
        ):
            raise ValueError("thresholds must satisfy 0 <= t_pass < t_flag <= 1")


@dataclass(frozen=True)
class PolicyResult:
    decision: Decision
    reason: str
    score: float | None


def decide(
    score: float | None,
    thresholds: Thresholds = Thresholds(),
    *,
    short_side: int | None = None,
    known_out_of_scope: bool = False,
    flat_map: bool = False,
    error: ErrorReason | None = None,
) -> PolicyResult:
    """Apply input overrides before using the inclusive score cutoffs."""
    if error is not None:
        return PolicyResult("error", error, None)
    if score is None or not is_probability(score):
        return PolicyResult("error", "runtime_error", None)
    if known_out_of_scope:
        return PolicyResult("review", "known_out_of_scope", score)
    if short_side is not None and short_side < MIN_SHORT_SIDE:
        return PolicyResult("review", "low_resolution", score)
    if flat_map:
        return PolicyResult("review", "no_chroma_evidence", score)
    if score <= thresholds.t_pass:
        return PolicyResult("pass", "below_t_pass", score)
    if score >= thresholds.t_flag:
        return PolicyResult("flag", "above_t_flag", score)
    return PolicyResult("review", "in_review_band", score)
