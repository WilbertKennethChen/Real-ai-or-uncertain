"""Chroma experiment tests. All images here are synthetic."""
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest
import torch

from src.detail import chroma_lattice, density_map, detail_view
from src.detail_model import DEFAULT_DIR, DetailModel
from src.train import load_checkpoint


def test_lattice_and_edges():
    table = chroma_lattice()
    assert not table.flags.writeable
    assert table[255, 255]
    image = Image.new("RGB", (17, 35), (110, 110, 110))
    assert density_map(image).shape == (3, 2)
    assert not density_map(image).any()
    image.putpixel((16, 34), (111, 110, 110))
    assert density_map(image)[-1, -1] == 1 / 256
    assert density_map(image).sum() == 1 / 256
    image.putpixel((16, 34), (255, 110, 110))
    assert not density_map(image).any()


def test_chroma_map_tiling_and_thin_inputs():
    rgb = np.random.default_rng(42).integers(0, 256, (531, 29, 3), dtype=np.uint8)
    whole = density_map(Image.fromarray(rgb))
    assert np.array_equal(whole, np.vstack([density_map(Image.fromarray(a))
                                          for a in (rgb[:512], rgb[512:])]))
    result = detail_view(density_map(Image.new("RGB", (1, 5))))
    assert result.shape == (3, 224, 224) and np.isfinite(result).all()


def test_fp32_checkpoint_and_export_agree():
    model, data = load_checkpoint(DEFAULT_DIR / "detail.pth")
    assert data["model_version"] == "chroma16_v1"
    model.eval()
    density = np.zeros((24, 36), dtype=np.float32)
    density[3:8, 10:13] = .4
    with torch.no_grad():
        expected = model(torch.from_numpy(detail_view(density))[None]).item()
    assert DetailModel().score_map(density) == pytest.approx(expected, abs=2e-4)


@pytest.mark.parametrize("variant", ["fp32", "int8", "mixed"])
def test_raw_model_reports_feature_loss(variant):
    stream = BytesIO()
    Image.new("RGB", (400, 320), "gray").save(stream, "JPEG")
    output = DetailModel(variant=variant).predict(stream.getvalue())
    assert output["flat_map"] is True
    assert not output["calibrated"] and 0 <= output["raw_score"] <= 1
    assert "decision" not in output
    assert output["model_version"] == json.loads(
        (DEFAULT_DIR / "metadata.json").read_text())[variant]["model_sha256"]
