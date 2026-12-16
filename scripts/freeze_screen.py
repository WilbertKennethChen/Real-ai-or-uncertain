"""Select the CPU artifact on development data only. Never promote on test results."""
import argparse
import hashlib
import json
from pathlib import Path

from src.inference import MODELS, screen_version


def choose(reference, candidate):
    """Require comparable cohorts, no material loss and no screening gate breach."""
    for field in ("development_sha256", "mobile_sha256", "camera_sha256", "excluded_groups",
                  "conditions", "feature_version", "seed"):
        if reference["metadata"].get(field) != candidate["metadata"].get(field):
            raise ValueError("Incomparable model runs")
    reasons = []
    gains = {}
    for condition in reference["metadata"]["conditions"]:
        fp = reference["validation"][condition]
        q = candidate["validation"][condition]
        gains[condition] = q["binary"]["balanced_accuracy"] - fp["binary"]["balanced_accuracy"]
        if fp["binary"]["balanced_accuracy"] - q["binary"]["balanced_accuracy"] > .02:
            reasons.append(condition + ": accuracy loss")
        for name, sub in q["by_group"]["subtype"].items():
            if name.startswith("genuine_"):
                if sub["genuine"]["flag"]["rate"] > .01:
                    reasons.append(condition + ": false flags for " + name)
            elif sub["ai"]["pass"]["rate"] > .10:
                reasons.append(condition + ": false passes for " + name)
    # Prefer accuracy over size, even within the two-point quantization tolerance.
    if gains["original"] < 0 or sum(gains.values()) < 0:
        reasons.append("FP32 has better original or mean validation balanced accuracy")
    variant = candidate["metadata"].get("variant", "int8")
    if variant not in ("int8", "weight8"):
        raise ValueError("Unknown quantization format")
    if (variant == "weight8"
            and candidate["metadata"]["transferred_from"] != reference["metadata"]["model_sha256"]):
        raise ValueError("Quantized weights came from a different model")
    return ("fp32" if reasons else variant), reasons


def package(run, destination, variant):
    result = json.loads((run / f"{variant}.json").read_text())
    meta = result["metadata"]
    data = (run / f"{variant}.onnx").read_bytes()
    key = hashlib.sha256(data).hexdigest()
    if key != meta["model_sha256"] or variant != meta["variant"]:
        raise ValueError("Export and metadata do not match")
    policy = json.loads((MODELS / "policy.json").read_text(encoding="utf-8-sig"))
    policy["preprocessing"]["feature_version"] = meta["feature_version"]
    policy["preprocessing"]["native_features"] = 147
    policy["binary_threshold"] = .5
    policy["calibration_data"] = "Grouped validation, all listed conditions"
    policy["thresholds"] = {"pass": meta["thresholds"]["pass_score"],
                            "flag": meta["thresholds"]["flag_score"]}
    policy["artifacts"] = {key: dict(meta, name="MobileNetV3-Small + native context ("+variant+")")}
    policy["scope"] = "Research only. AI-assisted curation. No asset clearance or deployment approval."
    policy["calibration_selection"] = result["calibration"]["reason"]
    policy["validation_brier"] = result["calibration"]["brier"]
    policy["policy_version"] = screen_version(policy)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "screen.onnx").write_bytes(data)
    (destination / "policy.json").write_text(json.dumps(policy, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--candidate", choices=["fp32", "int8", "weight8"], default="weight8")
    p.add_argument("--destination", type=Path, default=MODELS / "screen")
    args = p.parse_args()
    variant, reasons = "fp32", []
    if args.candidate != "fp32":
        variant, reasons = choose(*(json.loads((args.run / f"{v}.json").read_text())
                                    for v in ("fp32", args.candidate)))
    print("Selected", variant, reasons)
    package(args.run, args.destination, variant)
