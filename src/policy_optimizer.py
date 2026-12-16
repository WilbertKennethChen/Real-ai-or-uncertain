"""Experimental cost-sensitive cutoffs, independent of the published 0.50 policy."""

from collections import defaultdict
from dataclasses import asdict
import math

from .cost_analysis import weighted_cost
from .decision_policy import Thresholds, is_probability
from .evaluate import apply_policy, group_ids, policy_version, score_source


class Infeasible(ValueError):
    """No threshold pair satisfies all training constraints."""


def fit(rows, weights, budget=.20, min_recall=.50, max_fpr=1.0):
    """Search all attainable contiguous partitions without splitting equal scores."""
    if not rows or any(s.row["split"] != "val" for s in rows):
        raise ValueError("fit requires validation rows only")
    if not all(is_probability(v) for v in (budget, min_recall, max_fpr)):
        raise ValueError("constraints must be fractions in [0, 1]")
    weighted_cost(0, 0, 0, weights)
    positives = sum(s.row["label"] for s in rows)
    negatives = len(rows) - positives
    if not positives or not negatives:
        raise Infeasible("both labels required for fitting")
    bins = defaultdict(lambda: [0, 0])
    for s, (decision, reason) in zip(rows, apply_policy(rows, Thresholds()), strict=True):
        if decision == "error":
            raise ValueError("invalid score")
        if decision != "review" or reason == "in_review_band":
            bins[s.score][s.row["label"]] += 1
    scores = sorted(bins)
    prefix = [(0, 0)]
    for score in scores:
        g, a = prefix[-1]
        prefix.append((g + bins[score][0], a + bins[score][1]))
    g_total, a_total = prefix[-1]
    mandatory = len(rows) - g_total - a_total
    limit = math.floor(budget * len(rows) + 1e-12)
    if mandatory > limit:
        raise Infeasible("mandatory reviews exceed the cap")

    # Pass the first i score groups and flag from j onwards. Extreme scores
    # 0 and 1 cannot be deferred under the shared inclusive decision rule.
    best = None
    for i, (g_pass, fn) in enumerate(prefix):
        if (i == 0 and scores and scores[0] == 0) or (i and scores[i-1] == 1):
            continue
        for j in range(i, len(prefix)):
            g, a = prefix[j]
            reviews = mandatory + g + a - g_pass - fn
            if reviews > limit or (a_total - a) / positives < min_recall:
                break
            fp = g_total - g
            if fp / negatives > max_fpr:
                continue
            left = scores[i-1] if i else 0.0
            right = scores[j] if j < len(scores) else 1.0
            if left >= right or (j and scores[j-1] == 1):
                continue
            if i == j:
                high = max(math.nextafter(left, right), (left + right) / 2)
                low = math.nextafter(high, left)
            else:
                low = min(math.nextafter(scores[i], left), (left + scores[i]) / 2)
                high = max(math.nextafter(scores[j-1], right), (scores[j-1] + right) / 2)
            cost = fp * weights[0] + fn * weights[1] + reviews * weights[2]
            key = (cost, reviews, fp, fn, low, high)
            if best is None or key < best:
                best = key
    if best is None:
        raise Infeasible("no feasible thresholds")
    return Thresholds(*best[-2:])


def freeze(rows, **settings):
    thresholds = fit(rows, **settings)
    policy = dict(selected_on="val", algorithm="cost-v1", settings=settings,
                  source=score_source(rows), validation_group_ids=sorted(group_ids(rows)),
                  **asdict(thresholds))
    return {**policy, "policy_version": policy_version(policy)}
