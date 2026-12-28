"""Compare frozen referrals against equal-size random samples on saved scores."""
import json
from pathlib import Path

from src.evaluate import BASELINE_THRESHOLD, apply_policy, load_samples, matched_review
from src.inference import Predictor


def compare(root):
    model = Predictor()
    report = dict(model_sha256=model.version, policy_version=model.policy_version,
                  binary_threshold=BASELINE_THRESHOLD,
                  pass_max=model.thresholds.t_pass, flag_min=model.thresholds.t_flag)
    groups = set()
    for folder, split in (("internal", "test"), ("fresh", "external")):
        rows = load_samples(root / folder / "original.jsonl", (split,))[split]
        decisions = apply_policy(rows, model.thresholds)
        for sample, verdict in zip(rows, decisions, strict=True):
            row = sample.row
            score = model.calibration.probability(max([row["global_logit"], *row["local_logits"]]))
            if (row["model_version"] != model.version or row["policy_version"] != model.policy_version
                    or row["condition"] != "original" or row["group_id"] in groups
                    or abs(score - sample.score) > 1e-9 or verdict[0] != row["decision"]):
                raise ValueError("Unexpected model, score, group overlap or decision")
        groups.update(s.row["group_id"] for s in rows)
        actual, random = matched_review(rows, decisions, repeats=10000, seed=42)
        if random["mandatory_count"]:
            raise ValueError("Exact reference assumes no mandatory referrals")
        errors = sum((s.score >= BASELINE_THRESHOLD) != s.row["label"] for s in rows)
        k = actual["review_count"]
        report[folder] = dict(n=len(rows), binary_errors=errors, reviews=k,
                              errors_deferred=errors - actual["errors"],
                              expected_random_deferred=k * errors / len(rows),
                              simulated_random_deferred=errors - random["errors"]["mean"],
                              random_deferred_range95=[errors - random["errors"][q]
                                                       for q in ("p975", "p025")],
                              frozen=actual, random=random)
    return report


if __name__ == "__main__":
    print(json.dumps(compare(Path("outputs/screen/revised")), indent=2, allow_nan=False))

