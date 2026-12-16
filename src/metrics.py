"""Image-level binary metrics and screening counts. No training dependencies."""
from collections import defaultdict
from itertools import groupby
from math import sqrt
from statistics import fmean

from .calibrate import reliability_bins


def wilson(hits, total):
    """Two-sided 95% Wilson interval for one rate, assuming independent trials."""
    if not total:
        return None
    z = 1.959963984540054
    p = hits / total
    center = p + z*z/(2*total)
    delta = z * sqrt((p*(1-p) + z*z/(4*total)) / total)
    return [max(0., (center-delta)/(1+z*z/total)), min(1., (center+delta)/(1+z*z/total))]


def binary_metrics(samples):
    pairs = sorted((s.score, s.row["label"]) for s in samples)
    pos = sum(y for _, y in pairs)
    neg = len(pairs) - pos
    tp = sum(y for p, y in pairs if p >= .5)
    fp = sum(1-y for p, y in pairs if p >= .5)
    tn, fn = neg - fp, pos - tp
    wins = lower = 0
    for _, group in groupby(pairs, key=lambda x: x[0]):
        labels = [y for _, y in group]
        n = labels.count(0)
        wins += sum(labels) * (lower + n / 2)
        lower += n
    scores, labels = zip(*pairs)
    means = {}
    for label, name in enumerate(("genuine", "ai")):
        values = [p for p, y in pairs if y == label]
        means[name] = fmean(values) if values else None
    return {
        "accuracy": (tp + tn) / len(pairs),
        "mean_ai_score": means,
        "threshold": .5, "confusion": dict(tn=tn, fp=fp, fn=fn, tp=tp),
        "balanced_accuracy": (tn/neg + tp/pos)/2 if pos and neg else None,
        "macro_f1": tn/(2*tn+fp+fn) + tp/(2*tp+fp+fn) if pos and neg else None,
        "auroc": wins/(pos*neg) if pos and neg else None,
        "brier": fmean((p-y)**2 for p, y in pairs),
        "reliability": reliability_bins(scores, labels),
    }


def breakdown(samples, verdicts):
    groups = defaultdict(list)
    for sample, (decision, _) in zip(samples, verdicts, strict=True):
        for key in ("subtype", "source", "generator", "generator_family", "device",
                    "area_bucket", "condition", "view_count", "domain", "edit_operation"):
            if value := sample.row.get(key):
                groups[key, value].append((sample, decision))
    result = {}
    for (key, value), entries in sorted(groups.items()):
        correct = sum((s.score >= .5) == s.row["label"] for s, _ in entries)
        stats = {"n": len(entries), "binary_accuracy": correct/len(entries),
                 "mean_ai_score": fmean(s.score for s, _ in entries),
                 "accuracy_wilson95": wilson(correct, len(entries))}
        for label, name in enumerate(("genuine", "ai")):
            decisions = [d for s, d in entries if s.row["label"] == label]
            if decisions:
                stats[name] = {"n": len(decisions)}
                for d in ("pass", "review", "flag"):
                    hits = decisions.count(d)
                    stats[name][d] = {"count": hits, "rate": hits/len(decisions),
                                     "wilson95": wilson(hits, len(decisions))}
        result.setdefault(key, {})[value] = stats
    return result
