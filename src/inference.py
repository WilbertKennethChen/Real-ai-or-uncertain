"""Local advisory inference with the two verified ONNX exports."""
from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort

from .calibrate import Calibration, score_image
from .decision_policy import MIN_SHORT_SIDE, Thresholds, decide
from .patch_extraction import MAX_LOCAL_SIDE, build_local_views
from .preprocessing import (IMAGENET_MEAN, IMAGENET_STD, NEUTRAL_RGB, VIEW_SIZE,
                            build_global_view, decode_image, normalize_view)

MODELS = Path(__file__).resolve().parents[1] / "models"
DEFAULT_MODEL = MODELS / "model_fp32.onnx"


class Predictor:
    """Load once, then batch all views of a single image per invocation."""

    def __init__(self, model=DEFAULT_MODEL, threads=4):
        policy = json.loads((MODELS / "policy.json").read_text(encoding="utf-8-sig"))
        content = Path(model).read_bytes()
        self.version = hashlib.sha256(content).hexdigest()
        meta = policy["artifacts"].get(self.version)
        if not meta or not policy["advisory_only"]:
            raise ValueError("Unrecognized model or policy")
        spec = policy["preprocessing"]
        if ((spec["input_size"], spec["max_local_side"], spec["min_short_side"],
             spec["max_patches"], tuple(spec["pad_rgb"])) !=
                (VIEW_SIZE, MAX_LOCAL_SIDE, MIN_SHORT_SIDE, 9, NEUTRAL_RGB)
                or not np.allclose(spec["mean"], IMAGENET_MEAN.ravel())
                or not np.allclose(spec["std"], IMAGENET_STD.ravel())):
            raise ValueError("Preprocessing differs from the model policy")
        self.calibration = Calibration.from_metadata(
            {**meta, "aggregation_rule": policy["aggregation_rule"], "model_sha256": self.version},
            self.version)
        self.name = meta["name"]
        self.policy_version = policy["policy_version"]
        self.thresholds = Thresholds(policy["thresholds"]["pass"], policy["thresholds"]["flag"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(content, options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def logits(self, image):
        views = [build_global_view(image), *build_local_views(image)]
        inputs = np.stack([normalize_view(view) for view in views])
        outputs = self.session.run(None, {self.input_name: inputs})[0]
        if outputs.shape != (len(views), 1) or not np.isfinite(outputs).all():
            raise ValueError("Expected one finite output per view")
        return outputs[:, 0].tolist()

    def predict(self, source, *, known_out_of_scope=False, debug=False):
        start = perf_counter()
        result = {
            "model_version": self.version, "model": self.name,
            "policy_version": self.policy_version, "advisory_only": True,
            "thresholds": {"pass": self.thresholds.t_pass, "flag": self.thresholds.t_flag},
            "score_calibrated": False, "patches_analyzed": 0, "manipulation_score": None,
            "global_score_raw": None, "local_max_score_raw": None,
        }
        try:
            image = decode_image(source)
        except Exception:
            return {**result, **_error(start, "invalid_image")}
        if known_out_of_scope:
            result.update(status="ok", decision="review", reason="known_out_of_scope")
        else:
            try:
                global_logit, *local = self.logits(image)
                scores = score_image(global_logit, local, self.calibration)
                verdict = decide(scores["score_calibrated"], self.thresholds, short_side=min(image.size))
                result.update(status="ok", decision=verdict.decision, reason=verdict.reason,
                              manipulation_score=verdict.score, global_score_raw=scores["global_score"],
                              local_max_score_raw=max(scores["local_scores"], default=None),
                              patches_analyzed=len(local),
                              score_calibrated=self.calibration.calibration_status == "calibrated")
                if debug:
                    result.update(global_logit=global_logit, local_logits=local)
            except Exception:
                return {**result, **_error(start, "inference_failure")}
        return {**result, "elapsed_ms": (perf_counter() - start) * 1000}


def _error(start, reason):
    return {"status": "error", "decision": "error", "reason": reason,
            "manipulation_score": None, "elapsed_ms": (perf_counter() - start) * 1000}


@lru_cache(maxsize=2)
def _predictor(model):
    return Predictor(model)


def predict_image(path_or_bytes: str | Path | bytes, *, known_out_of_scope=False,
                  model=DEFAULT_MODEL) -> dict:
    start = perf_counter()
    try:
        predictor = _predictor(Path(model).resolve())
    except Exception:
        return _error(start, "inference_failure")
    return predictor.predict(path_or_bytes, known_out_of_scope=known_out_of_scope)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--known-out-of-scope", action="store_true")
    args = parser.parse_args()
    result = predict_image(args.image, model=args.model, known_out_of_scope=args.known_out_of_scope)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(result["status"] == "error")


if __name__ == "__main__":
    raise SystemExit(main())
