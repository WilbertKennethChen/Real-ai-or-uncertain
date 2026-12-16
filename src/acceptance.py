"""Prediction quality checks, separate from data rights and deployment approval."""
from collections import Counter
from statistics import fmean

from .metrics import binary_metrics, breakdown

RECALL = {"genuine_photo": .95, "genuine_scan": .95,
          "generated_photo": .90, "generated_document": .85,
          "edited_photo": .80, "edited_document": .80}


def quality_checks(samples, verdicts, *, external=False):
    """Never count referrals as correct, drop difficult images, or pool upload variants."""
    if not samples or len(samples) != len(verdicts):
        raise ValueError("Expected a decision per submission")
    if len({s.row["image_id"] for s in samples}) != len(samples):
        raise ValueError("Expected unique images within a single condition")
    if len({s.row.get("condition") for s in samples}) != 1:
        raise ValueError("Evaluate each upload condition separately")
    binary = binary_metrics(samples)
    by_group = breakdown(samples, verdicts)
    subtypes = by_group["subtype"]
    means = dict(binary["mean_ai_score"])
    for name in ("edited", "generated"):
        scores = [s.score for s in samples if s.row["subtype"].startswith(name+"_")]
        means[name] = fmean(scores) if scores else None
    checks = {}
    if external:
        ba = binary["balanced_accuracy"]
        checks["external_balanced_accuracy"] = ba >= .8 if ba is not None else None
    else:
        checks["accuracy"] = binary["accuracy"] > .9
        for key in ("balanced_accuracy", "macro_f1"):
            checks[key] = binary[key] >= .90 if binary[key] is not None else None
        for name, target in RECALL.items():
            sub = subtypes.get(name)
            checks["recall_"+name] = sub["binary_accuracy"] >= target if sub else None
    for name, value in means.items():
        checks["score_"+name] = (value < .1 if name == "genuine" else value > .9) if value is not None else None
    for name, stats in subtypes.items():
        if name.startswith("genuine_"):
            checks["false_flags_"+name] = stats["genuine"]["flag"]["rate"] <= .01
        else:
            checks["false_passes_"+name] = stats["ai"]["pass"]["rate"] <= .10
    genuine = Counter(d for s, (d, _) in zip(samples, verdicts, strict=True) if not s.row["label"])
    checks["automatic_genuine_pass"] = genuine["pass"]/sum(genuine.values()) >= .70 if genuine else None
    return dict(means=means, checks=checks,
                failed=[key for key, ok in checks.items() if ok is False],
                unmeasured=[key for key, ok in checks.items() if ok is None])
