"""Unit and integration tests for Member 1's training, scoring, and export pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import onnx
import pytest
import torch
import torch.nn as nn

from src.export import (
    build_dummy_calibration_views,
    export_fp32_onnx,
    quantize_static_int8_qdq,
    verify_onnx_parity,
)
from src.model import AuthenticityDetector, build_model
from src.scores import (
    REQUIRED_SCORE_FIELDS,
    ScoreRecord,
    aggregate_image_logit,
    generate_dummy_scores_jsonl,
    read_scores_jsonl,
    validate_score_dict,
    write_scores_jsonl,
)
from src.train import (
    SyntheticViewDataset,
    TrainConfig,
    build_synthetic_image_eval_samples,
    compute_balanced_accuracy,
    compute_file_sha256,
    load_checkpoint,
    run_two_stage_training,
)


# ---------------------------------------------------------------------------
# 1. src/model.py tests
# ---------------------------------------------------------------------------


def test_model_head_only_param_count_and_forward_backward() -> None:
    # Exercise the actual pretrained backbone without downloading weights at test time.
    path = Path(__file__).resolve().parents[1] / "models/head_only.pth"
    assert compute_file_sha256(path) == path.with_suffix(".pth.sha256").read_text().split()[0]
    model, _ = load_checkpoint(path)
    assert model.stage == "head_only"
    assert model.count_trainable_parameters() == 1025

    x = torch.randn(4, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (4, 1)
    assert torch.isfinite(logits).all()

    targets = torch.tensor([[0.0], [1.0], [0.0], [1.0]])
    loss = nn.BCEWithLogitsLoss()(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()

    for name, param in model.named_parameters():
        if name.startswith("backbone.classifier.3."):
            assert param.requires_grad
            assert param.grad is not None
            assert torch.isfinite(param.grad).all()
        else:
            assert not param.requires_grad
            assert param.grad is None


def test_model_partial_finetune_unfreezing_and_bn_locking() -> None:
    model = AuthenticityDetector(pretrained=False)
    model.freeze_for_head_only()
    model.train(True)

    # In head-only mode, every BatchNorm2d must stay in eval mode and keep running stats fixed
    bn_modules = [
        m for m in model.backbone.modules() if isinstance(m, nn.BatchNorm2d)
    ]
    assert len(bn_modules) > 0
    initial_means = [m.running_mean.clone() for m in bn_modules]
    for m in bn_modules:
        assert not m.training

    _ = model(torch.randn(4, 3, 224, 224) * 5.0 + 3.0)
    for m, orig_mean in zip(bn_modules, initial_means):
        assert torch.equal(m.running_mean, orig_mean)

    # Switch to partial fine-tuning: features[-3:] and classifier should be trainable
    model.unfreeze_for_partial_finetune()
    model.train(True)
    assert model.count_trainable_parameters() > 1025

    for param in model.features[:-3].parameters():
        assert not param.requires_grad
    for param in model.features[-3:].parameters():
        assert param.requires_grad
    for param in model.classifier.parameters():
        assert param.requires_grad

    frozen_bns = [
        m for m in model.features[:-3].modules() if isinstance(m, nn.BatchNorm2d)
    ]
    unfrozen_bns = [
        m for m in model.features[-3:].modules() if isinstance(m, nn.BatchNorm2d)
    ]
    assert len(frozen_bns) > 0
    assert len(unfrozen_bns) > 0

    frozen_means_before = [m.running_mean.clone() for m in frozen_bns]
    unfrozen_means_before = [m.running_mean.clone() for m in unfrozen_bns]

    for m in frozen_bns:
        assert not m.training
    for m in unfrozen_bns:
        assert m.training

    _ = model(torch.randn(4, 3, 224, 224) * 5.0 + 3.0)

    for m, orig_mean in zip(frozen_bns, frozen_means_before):
        assert torch.equal(m.running_mean, orig_mean)
    assert any(
        not torch.equal(m.running_mean, orig_mean)
        for m, orig_mean in zip(unfrozen_bns, unfrozen_means_before)
    )


# ---------------------------------------------------------------------------
# 2. src/scores.py tests
# ---------------------------------------------------------------------------


def test_scores_jsonl_roundtrip_and_validation(tmp_path: Path) -> None:
    out_file = tmp_path / "scores.jsonl"
    generate_dummy_scores_jsonl(out_file, num_images=12, seed=42)

    raw_lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(raw_lines) == 12
    for line in raw_lines:
        parsed = json.loads(line)
        assert set(REQUIRED_SCORE_FIELDS).issubset(parsed.keys())

    records = read_scores_jsonl(out_file)
    assert len(records) == 12
    assert any(len(r.local_logits) == 0 for r in records)
    assert any(len(r.local_logits) > 0 for r in records)

    # Check v1.0 max aggregation hand-checked examples
    assert aggregate_image_logit(-1.0, [-2.0, 2.0]) == 2.0
    assert aggregate_image_logit(-1.0, []) == -1.0

    # Validation catches bad inputs
    bad_row = records[0].to_dict()
    bad_row["global_logit"] = float("nan")
    with pytest.raises(ValueError):
        validate_score_dict(bad_row)

    bad_row_missing = records[0].to_dict()
    del bad_row_missing["local_logits"]
    with pytest.raises(ValueError):
        validate_score_dict(bad_row_missing)


# ---------------------------------------------------------------------------
# 3. src/train.py dry-run tests
# ---------------------------------------------------------------------------


def test_two_stage_training_dry_run(tmp_path: Path) -> None:
    assert compute_balanced_accuracy([0, 0, 1, 1], [0, 1, 1, 1]) == pytest.approx(0.75)

    config = TrainConfig(
        seed=42,
        batch_size=32,
        stage1_max_epochs=2,
        stage2_max_epochs=6,
        stage2_patience=3,
        pretrained=False,
        output_dir=str(tmp_path / "models"),
    )
    train_ds = SyntheticViewDataset(num_views=64, seed=42)
    val_samples = build_synthetic_image_eval_samples(num_images=12, seed=1042)
    scores_path = tmp_path / "val_scores.jsonl"

    result = run_two_stage_training(
        train_dataset=train_ds,
        val_samples=val_samples,
        config=config,
        scores_output_path=scores_path,
        device=torch.device("cpu"),
    )

    head_ckpt = Path(result["stage1"]["checkpoint"])
    best_ckpt = Path(result["stage2"]["checkpoint"])
    assert head_ckpt.exists()
    assert best_ckpt.exists()
    assert head_ckpt.with_suffix(".pth.sha256").exists()
    assert best_ckpt.with_suffix(".pth.sha256").exists()
    assert compute_file_sha256(head_ckpt) == result["stage1"]["sha256"]
    assert compute_file_sha256(best_ckpt) == result["stage2"]["sha256"]
    assert result["stage1"]["metrics"]["trainable_parameters"] == 1025
    assert result["stage1"]["metrics"]["epochs_trained"] == 2
    assert result["stage2"]["metrics"]["epochs_trained"] <= 6
    assert result["stage2"]["metrics"]["wall_clock_seconds"] >= 0.0

    # Verify exported scores.jsonl parses cleanly
    records = read_scores_jsonl(scores_path)
    assert len(records) == 12

    # Verify Member 3's load_cpu_checkpoint (weights_only=True) loads best_model.pth cleanly
    from src.benchmark_views import load_cpu_checkpoint
    import numpy as np

    scorer, _ = load_cpu_checkpoint(best_ckpt, threads=1)
    dummy_np = np.zeros((2, 3, 224, 224), dtype=np.float32)
    out = scorer(dummy_np)
    assert out.shape == (2, 1)
    assert np.isfinite(out).all()


# ---------------------------------------------------------------------------
# 4. src/export.py tests (FP32 ONNX, parity, INT8 QDQ scaffold)
# ---------------------------------------------------------------------------


def test_onnx_export_parity_and_int8_qdq(tmp_path: Path) -> None:
    model = build_model(pretrained=False, stage="head_only")
    fp32_path = tmp_path / "model_fp32.onnx"
    int8_path = tmp_path / "model_int8_qdq.onnx"

    fp32_info = export_fp32_onnx(model, fp32_path, opset_version=17)
    assert fp32_path.exists()
    assert fp32_info["opset_version"] == 17

    onnx_model = onnx.load(str(fp32_path))
    input_dims = onnx_model.graph.input[0].type.tensor_type.shape.dim
    assert input_dims[0].dim_param == "batch_size"
    assert [d.dim_value for d in input_dims[1:]] == [3, 224, 224]

    parity = verify_onnx_parity(model, fp32_path, batch_sizes=(1, 4), atol=1e-5)
    assert parity["passed"] is True
    assert parity["worst_max_abs_diff"] <= 1e-5

    calib_views = build_dummy_calibration_views(num_views=32, batch_size=8, seed=42)
    int8_info = quantize_static_int8_qdq(
        fp32_onnx_path=fp32_path,
        int8_onnx_path=int8_path,
        calibration_views=calib_views,
        max_views=32,
    )
    assert int8_path.exists()
    assert int8_info["quant_format"] == "QDQ"
    assert int8_info["calibration_views_used"] == 32
    assert int8_info["within_3mb_target"] is True
