"""Synthetic runtime checks and negative controls for the advisory model."""
from io import BytesIO
import json
from collections import Counter

import numpy as np
from PIL import Image
import pytest
import torch

from scripts.candidate_diagnostics import validation_rows
from scripts.freeze_screen import choose
from scripts.train_screen import ScreenHead, image_logits, check_development, choose_thresholds
from src.acceptance import quality_checks
from src.calibrate import sigmoid
from src.decision_policy import Thresholds, decide
from src.evaluate import Sample, apply_policy
from src.forensics import context, native_features, edge_features
from src.inference import DEFAULT_MODEL, Predictor, predict_image


def encode(image, fmt="PNG"):
    stream = BytesIO()
    image.save(stream, fmt)
    return stream.getvalue()


@pytest.mark.parametrize("size", [(1, 1), (8, 19), (129, 512), (185, 513), (1500, 1450)])
def test_context_matches_training(size):
    rng = np.random.default_rng(42)
    data = rng.integers(5, 243, (size[1], size[0], 3), dtype=np.uint8)
    for sparse in (False, True):
        if sparse:
            data[:, size[0]//4:] = 117
        image = Image.fromarray(data)
        base = native_features(image)
        reference = np.concatenate([base, edge_features(image, base)])
        assert reference.shape == (147,)
        assert np.isfinite(reference).all()
        np.testing.assert_array_equal(context(image), reference)


def test_flat_evidence_guard():
    sample = Sample({"flat_map": True, "label": 0}, .001, "uncalibrated", 800, False)
    assert apply_policy([sample], Thresholds()) == [("review", "no_chroma_evidence")]
    assert decide(.999, flat_map=True).decision == "review"
    assert decide(None, flat_map=True).decision == "error"


def test_image_loss_ignores_padded_patches():
    native = torch.randn(3, 147)
    model = ScreenHead(native).eval()
    with torch.no_grad():
        model.rgb.weight.fill_(.05)
        x = torch.zeros(3, 10, 1024)
        valid = torch.arange(10)[None, :] < torch.tensor([[1], [4], [10]])
        x[~valid] = 100.
        z = image_logits(model, x, native, valid)
        for i in range(3):
            ref = model(x[i, valid[i]], native[i:i+1]).max()
            assert torch.allclose(z[i], ref, atol=1e-6)


def test_real_runtime_and_calibration():
    model = Predictor()
    assert model.use_context
    img = Image.fromarray(np.random.default_rng(9).integers(0, 256, (253, 365, 3), dtype=np.uint8))
    for fmt in ("WEBP", "JPEG", "PNG"):
        out = model.predict(encode(img, fmt), debug=True)
        assert out["status"] == "ok" and out["advisory_only"]
        assert 1 <= out["patches_analyzed"] <= 9
        assert out["manipulation_score"] == pytest.approx(model.calibration.probability(
            max(out["global_logit"], *out["local_logits"])))
        assert out["global_score_raw"] == pytest.approx(sigmoid(out["global_logit"]))
    assert model.predict(encode(img.convert("L")))["status"] == "ok"
    assert model.predict(encode(img.resize((127, 250))))["reason"] == "low_resolution"
    blank = encode(Image.new("RGB", (512, 512), "white"))
    assert model.predict(blank)["reason"] == "uniform_image"
    assert model.predict(blank, known_out_of_scope=True)["reason"] == "known_out_of_scope"
    assert model.predict(b"")["decision"] == "error"


def test_tampered_policy_or_model(tmp_path):
    model = tmp_path / "screen.onnx"
    policy = tmp_path / "policy.json"
    model.write_bytes(DEFAULT_MODEL.read_bytes())
    settings = json.loads(DEFAULT_MODEL.with_name("policy.json").read_text())
    settings["thresholds"]["pass"] = .45
    policy.write_text(json.dumps(settings))
    assert predict_image(b"x", model=model)["decision"] == "error"
    with pytest.raises(ValueError):
        Predictor(model)
    policy.write_bytes(DEFAULT_MODEL.with_name("policy.json").read_bytes())
    model.write_bytes(model.read_bytes()+b"bad")
    with pytest.raises(ValueError):
        Predictor(model)


def test_training_guardrails():
    row = dict(image_id="a", group_id="g", sha256="x", label="0", subtype="genuine_photo",
               split="train", proposed_split="train", audit_status="needs_review")
    test = dict(row, image_id="b", group_id="t", sha256="y", split="test", proposed_split="test")
    val = dict(row, image_id="c", group_id="v", sha256="z", split="val", proposed_split="val")
    assert validation_rows([row, val, test]) == [val]
    with pytest.raises(ValueError):
        validation_rows([row, dict(val, group_id="g"), test])
    with pytest.raises(ValueError):
        check_development([row, dict(val, group_id="g")])
    with pytest.raises(ValueError):
        check_development([row, dict(val, sha256="x")])
    with pytest.raises(ValueError):
        check_development([row, test])


def test_heldout_cohort_and_decoded_bytes(tmp_path):
    from hashlib import sha256
    from scripts.check_screen import check_similarity
    from scripts.screen_features import checked_bytes

    data = encode(Image.new("RGB", (32, 32)))
    path = tmp_path / "a.img"
    path.write_bytes(data)
    entry = dict(relative_path=path.name, sha256=sha256(data).hexdigest(),
                 group_id="held", dhash="0000000000000001")
    assert checked_bytes(tmp_path, entry) == data
    with pytest.raises(ValueError, match="overlap"):
        check_similarity([entry], [{"dhash": "0000000000000000"}], tmp_path)
    path.write_bytes(data + b"extra bytes")
    with pytest.raises(ValueError, match="changed"):
        checked_bytes(tmp_path, entry)


def test_extreme_aspect_ratio_review():
    result = predict_image(encode(Image.new("RGB", (40000, 1))))
    assert result["decision"] == "review" and result["manipulation_score"] is None


def test_acceptance_requires_complete_evidence():
    rows = [Sample(dict(label=y, image_id=str(i), subtype=sub, split="val"), score,
                   "uncalibrated", 400, False) for i, (sub, y, score) in enumerate([
                       ("genuine_photo", 0, .02), ("edited_document", 1, .95),
                       ("generated_photo", 1, .03), ("genuine_scan", 0, .99)])]
    thresholds = choose_thresholds(rows)
    verdicts = apply_policy(rows, thresholds)
    assert Counter(d for d, _ in verdicts)["review"] >= 2
    stats = quality_checks(rows, verdicts)
    assert "recall_generated_document" in stats["unmeasured"]
    assert "accuracy" in stats["failed"] and "score_generated" in stats["failed"]
    assert stats["means"]["edited"] == .95
    with pytest.raises(ValueError):
        quality_checks(rows*2, verdicts*2)


def test_quantization_gate():
    metadata = dict(development_sha256="data", mobile_sha256=None, conditions=["original"],
                    feature_version="a", seed=42)
    def trial(ba, fpr):
        return dict(metadata=metadata, validation={"original": dict(
            binary={"balanced_accuracy": ba}, by_group={"subtype": {
                "genuine_photo": {"genuine": {"flag": {"rate": fpr}}}}})})
    assert choose(trial(.95, 0), trial(.95, 0))[0] == "int8"
    assert choose(trial(.95, 0), trial(.94, 0))[0] == "fp32"
    assert choose(trial(.95, 0), trial(.92, 0))[0] == "fp32"
    assert choose(trial(.95, 0), trial(.96, .02))[0] == "fp32"
