"""Ranking, calibration and paired uncertainty from image-level validation scores."""

from collections import defaultdict
from random import Random
from statistics import fmean

from .decision_policy import Thresholds
from .evaluate import apply_policy


def ranking(rows, curves=True):
    """Group tied scores. AP uses a step function and AUROC uses trapezoids."""
    counts = defaultdict(lambda: [0, 0])
    for s in rows:
        counts[s.score][s.row["label"]] += 1
    pos = sum(a for _, a in counts.values())
    neg = len(rows) - pos
    if not pos or not neg:
        return None, None, [], []
    fp = tp = 0
    area = ap = 0.
    roc, pr = [[0, 0]], [[0, 1]]
    for value in sorted(counts, reverse=True):
        g, a = counts[value]
        area += g * (tp + a / 2)
        tp += a
        fp += g
        ap += a * tp / (tp + fp)
        if curves:
            roc.append([fp / neg, tp / pos])
            pr.append([tp / pos, tp / (tp + fp)])
    return area / (pos * neg), ap / pos, roc, pr


def diagnostics(rows, validation=True):
    auc, ap, roc, pr = ranking(rows)
    bins = defaultdict(list)
    margins = defaultdict(list)
    brier = 0
    for s, (decision, reason) in zip(rows, apply_policy(rows, Thresholds()), strict=True):
        y = s.row["label"]
        brier += (s.score - y) ** 2
        bins[min(int(s.score * 10), 9)].append((s.score, y))
        if decision != "review" or reason == "in_review_band":
            margins[round(abs(s.score - .5), 15)].append(int((s.score >= .5) != y))
    calibration = []
    for key in sorted(bins):
        values, labels = zip(*bins[key])
        calibration.append([fmean(values), fmean(labels), len(values)])
    risk = []
    n = errors = 0
    for gap in sorted(margins, reverse=True):
        n += len(margins[gap])
        errors += sum(margins[gap])
        risk.append([n / len(rows), errors / n])
    # Only aggregate counts leave Python. No individual scores or group IDs.
    matrix = {}
    for cutoff in range(101) if validation else [50]:
        cells = [0, 0, 0, 0]
        for s in rows:
            cells[2 * s.row["label"] + int(s.score >= cutoff / 100)] += 1
        matrix[str(cutoff)] = cells
    tn, fp, fn, tp = matrix["50"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return dict(n=len(rows), accuracy=(tp + tn) / len(rows), precision=precision, recall=recall,
                balanced=(recall + tn/(tn+fp))/2 if tn+fp and tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                auroc=auc, ap=ap, brier=brier / len(rows),
                ece=sum(abs(x-y)*k for x,y,k in calibration) / len(rows),
                matrix=matrix, roc=roc, pr=pr, risk=risk, calibration=calibration)


def grouped_folds(rows, seed, count=5):
    keys = sorted({s.row["group_id"] for s in rows})
    Random(seed).shuffle(keys)
    for i in range(min(count, len(keys))):
        held = set(keys[i::count])
        yield ([s for s in rows if s.row["group_id"] not in held],
               [s for s in rows if s.row["group_id"] in held])


def bootstrap(rows, differences, draws, seed):
    """Resample entire groups together, retaining method and policy pairing."""
    groups = defaultdict(list)
    for i, s in enumerate(rows):
        groups[s.row["group_id"]].append(i)
    indices = [groups[k] for k in sorted(groups)]
    rng = Random(seed)
    values = defaultdict(list)
    for _ in range(draws):
        sample = [i for group in rng.choices(indices, k=len(indices)) for i in group]
        auc = ranking([rows[i] for i in sample], curves=False)[0]
        if auc is not None:
            values["auroc"].append(auc)
        for name, delta in differences.items():
            values[name].append(fmean(delta[i] for i in sample))
    def interval(nums):
        nums.sort()
        return [nums[round(p*(len(nums)-1))] for p in (.025, .975)]
    return {key: interval(nums) for key, nums in values.items() if nums}
