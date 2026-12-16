"""Cross-branch tests with no downloads, private datasets or test images."""
import csv
import hashlib
import http.client
import json
from http.server import HTTPServer
from pathlib import Path
from threading import Thread

import numpy as np
import pytest

from scripts.validation import DOCS, compare
from src.benchmark_views import fixture_images
from src.demo import handler, screen
from src.patch_extraction import build_local_views
from src.preprocessing import decode_image
from src.evaluate import evaluate_holdouts, load_samples, select_thresholds
from src.inference import MODELS, Predictor, predict_image
from src.metrics import binary_metrics, wilson


@pytest.mark.parametrize("name", ["model_fp32.onnx", "model_int8_qdq.onnx"])
def test_live_exports_and_overrides(name, tmp_path):
    model = MODELS / name
    p = Predictor(model)
    first, *_, square, small = fixture_images()
    result = p.predict(first.source)
    assert result["status"] == "ok" and result["advisory_only"]
    assert result["patches_analyzed"] == 3 and not result["score_calibrated"]
    assert result["manipulation_score"] == max(result["global_score_raw"], result["local_max_score_raw"])
    assert result["model_version"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert p.predict(small.source)["reason"] == "low_resolution"
    assert p.predict(square.source)["local_max_score_raw"] is None
    assert p.predict(b"", known_out_of_scope=True)["decision"] == "error"
    outside = p.predict(first.source, known_out_of_scope=True)
    assert outside["decision"] == "review" and outside["manipulation_score"] is None
    f = tmp_path / "image.png"
    f.write_bytes(first.source)
    assert predict_image(f, model=model)["manipulation_score"] == result["manipulation_score"]
    assert predict_image(f, model=f)["decision"] == "error"


def test_bad_runtime_output(monkeypatch):
    p = Predictor()
    for bad in (np.zeros((1, 1)), np.full((4, 1), np.nan)):
        monkeypatch.setattr(p.session, "run", lambda *_: [bad])
        r = p.predict(fixture_images()[0].source)
        assert r["decision"] == "error" and r["manipulation_score"] is None


@pytest.mark.parametrize("score, expected", [
    (.15, "pass"), (.15001, "review"), (.79999, "review"), (.80, "flag")
])
def test_demo_cutoffs(score, expected):
    class Stub:
        def predict(self, *args, **kwargs):
            return dict(policy_version="test", manipulation_score=score, width=224, height=224,
                        local_logits=[], local_boxes=[], global_logit=0)

    assert screen(Stub(), b"", False)["decision"] == expected


def test_demo_crop_and_overrides():
    predictor = Predictor()
    first, *_, square, small = fixture_images()
    result = screen(predictor, first.source, False)
    raw = predictor.predict(first.source, debug=True)
    assert raw["thresholds"] == {"pass": .07, "flag": .96}
    assert result["manipulation_score"] == raw["manipulation_score"]
    logits = raw["local_logits"]
    best = build_local_views(decode_image(first.source))[logits.index(max(logits))]
    assert result["best_box"] == best.original_box
    crops = result["crops"]
    assert len(crops) == result["patches_analyzed"]
    assert max(crops, key=lambda crop: crop["score"])["box"] == best.original_box
    assert [crop["score"] for crop in crops] == pytest.approx(1 / (1 + np.exp(-np.array(logits))))
    assert screen(predictor, square.source, False)["crops"] == []
    assert "best_box" not in screen(predictor, square.source, False)
    assert screen(predictor, small.source, False)["decision"] == "review"
    assert screen(predictor, b"bad", False)["decision"] == "error"


def test_offline_demo():
    server = HTTPServer(("127.0.0.1", 0), handler(Predictor(), {"split": "val"}))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        c.request("GET", "/")
        assert b"Review queue" in c.getresponse().read()
        for path in ("/screen.js", "/screen.css"):
            c.request("GET", path)
            response = c.getresponse()
            assert response.status == 200 and response.read()
        c.request("GET", "/validation")
        assert json.loads(c.getresponse().read()) == {"split": "val"}
        for headers, expected in [({}, 403), ({"X-Local-Screen": "1", "Origin": "https://example.org"}, 403),
                                  ({"X-Local-Screen": "1"}, 200)]:
            c.request("POST", "/predict", fixture_images()[0].source, headers)
            response = c.getresponse()
            assert response.status == expected
            result = json.loads(response.read())
            if expected == 200:
                assert result["status"] == "ok"
                assert result["thresholds"] == {"pass": .15, "flag": .80}
        c.request("POST", "/predict", fixture_images()[0].source,
                  {"X-Local-Screen": "1", "X-Excluded": "1"})
        excluded = json.loads(c.getresponse().read())
        assert excluded["decision"] == "review" and excluded["manipulation_score"] is None
        c.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_all_published_operating_points():
    results = compare()["methods"]
    with (DOCS / "member3/comparison/review_budgets.csv").open(encoding="utf-8-sig") as f:
        expected = list(csv.DictReader(f))
    assert len(expected) == 24
    for row in expected:
        m = results[row["method"]]
        point = next(p for p in [m, *m["additional_points"]]
                     if p["review_budget"] == float(row["target"]))
        assert point["with_abstention"]["review_count"] == int(row["reviews"])
        assert point["with_abstention"]["errors"] == int(row["confidence_errors"])
        assert point["random_review"]["errors"]["mean"] == pytest.approx(float(row["random_errors_mean"]))
    assert results["patches"]["binary"]["confusion"] == dict(tn=2, fp=56, fn=2, tp=56)
    assert results["patches"]["paired_diagnostics"]["equal"] == 36


def test_auc_ties_and_missing_class():
    from dataclasses import replace
    rows = load_samples(Path("tests/fixtures/member6_scores.jsonl"), ("val",))["val"]
    same = [replace(s, score=.5) for s in rows]
    assert binary_metrics(same)["auroc"] == .5
    assert binary_metrics(same[:1])["balanced_accuracy"] is None
    assert binary_metrics(same[:1])["auroc"] is None
    assert wilson(0, 0) is None
    assert wilson(0, 58)[1] > .01


def test_frozen_policy_integrity():
    rows = load_samples(Path("tests/fixtures/member6_scores.jsonl"), ("val", "test"))
    policy = select_thresholds(rows.pop("val"))
    policy["t_flag"] = .97
    with pytest.raises(ValueError, match="changed"):
        evaluate_holdouts(rows, policy)
