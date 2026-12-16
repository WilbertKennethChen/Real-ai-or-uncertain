"""Offline advisory screening. The packaged RGB baselines remain selectable."""
from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image

from .calibrate import Calibration, score_image
from .decision_policy import MIN_SHORT_SIDE, Thresholds, decide
from .forensics import VERSION, context
from .patch_extraction import MAX_LOCAL_SIDE, build_local_views
from .preprocessing import (IMAGENET_MEAN, IMAGENET_STD, NEUTRAL_RGB, VIEW_SIZE,
                            build_global_view, decode_image, normalize_view)

MODELS = Path(__file__).resolve().parents[1] / "models"
DEFAULT_MODEL = MODELS / "screen" / "screen.onnx"


def screen_version(policy):
    settings = {k: v for k, v in policy.items() if k != "policy_version"}
    body = json.dumps(settings, sort_keys=True, allow_nan=False).encode()
    return "screen-v2-" + hashlib.sha256(body).hexdigest()[:16]


class Predictor:
    """Load once, then batch all views of a single image per invocation."""

    def __init__(self, model=DEFAULT_MODEL, threads=4):
        model = Path(model).resolve()
        content = model.read_bytes()
        self.version = hashlib.sha256(content).hexdigest()
        self.use_context = model.name == "screen.onnx" or model.parent != MODELS
        path = model.with_name("policy.json") if self.use_context else MODELS / "policy.json"
        policy = json.loads(path.read_text(encoding="utf-8-sig"))
        if self.use_context:
            if (policy["policy_version"] != screen_version(policy)
                    or policy["preprocessing"]["feature_version"] != VERSION
                    or policy["preprocessing"]["native_features"] != 147):
                raise ValueError("Screening policy or preprocessing version changed")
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
        inputs = {item.name for item in self.session.get_inputs()}
        if inputs != ({"views", "native"} if self.use_context else {"views"}):
            raise ValueError("Unexpected ONNX inputs")

    def logits(self, image, *, boxes=None):
        views = [build_global_view(image), *build_local_views(image)]
        if boxes is not None:
            boxes.extend(view.original_box for view in views[1:])
        inputs = np.stack([normalize_view(view) for view in views])
        feeds = {"views": inputs}
        if self.use_context:
            feeds["native"] = context(image)[None, :]
        outputs = self.session.run(["logits"], feeds)[0]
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
        if debug:
            result.update(width=image.width, height=image.height, local_boxes=[])
        if known_out_of_scope:
            result.update(status="ok", decision="review", reason="known_out_of_scope")
        elif self.use_context and max(image.size) > 32768 and min(image.size) < MIN_SHORT_SIDE:
            result.update(status="ok", decision="review", reason="low_resolution")
        elif (self.use_context and image.resize((16, 16), Image.Resampling.NEAREST).getcolors(1)
              and all(lo == hi for lo, hi in image.getextrema())):
            result.update(status="ok", decision="review", reason="uniform_image")
        else:
            try:
                global_logit, *local = self.logits(image, boxes=result.get("local_boxes"))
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
