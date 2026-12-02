"""Synthetic-only checks; no ISIC2018 dataset required."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference import CPUInference


@pytest.fixture(scope="module")
def engine():
    return CPUInference()


def test_strict_loading_and_cpu_fp32(engine):
    assert engine.load_result.missing_keys == []
    assert engine.load_result.unexpected_keys == []
    assert sum(p.numel() for p in engine.model.parameters()) == 315566
    assert all(p.device.type == "cpu" and p.dtype == torch.float32
               for p in engine.model.parameters())
    assert all(not module.training for module in engine.model.modules())
    # A real missing key must fail; no silent partial loading.
    state = dict(engine.model.state_dict())
    state.pop(next(iter(state)))
    with pytest.raises(RuntimeError, match="Missing key"):
        engine.model.load_state_dict(state, strict=True)


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA"])
def test_preprocessing_rgb_conversion(engine, mode):
    image = Image.new(mode, (87, 53), 128)
    tensor = engine.preprocess(image)
    assert tensor.shape == (1, 3, 192, 256)
    assert tensor.dtype == torch.float32
    assert tensor.device.type == "cpu"
    torch.testing.assert_close(tensor, engine.preprocess(image.convert("RGB")))
    rgb = np.array(image.convert("RGB"))[0, 0] / 255.0
    expected = (rgb - engine.config["normalization_mean"]) / engine.config["normalization_std"]
    np.testing.assert_allclose(tensor[0, :, 0, 0].numpy(), expected, atol=1e-6)


@pytest.mark.parametrize("mode,size", [("RGB", (319, 211)), ("L", (53, 87)), ("RGBA", (256, 192))])
def test_synthetic_cpu_inference(engine, mode, size):
    image = Image.new(mode, size, 128)
    model_id = id(engine.model)
    with patch("src.inference.torch.load", side_effect=AssertionError("must not reload")):
        result = engine.predict(image)
    assert id(engine.model) == model_id
    assert result.mask.shape == (size[1], size[0])
    assert result.mask.dtype == np.uint8
    assert set(np.unique(result.mask)) <= {0, 1}
    assert result.probability_map.shape == (192, 256)
    assert result.probability_map.dtype == np.float32
    assert np.isfinite(result.probability_map).all()
    assert ((result.probability_map >= 0) & (result.probability_map <= 1)).all()
    assert np.isfinite(result.inference_ms) and result.inference_ms > 0
    expected = Image.fromarray((result.probability_map >= 0.5).astype(np.uint8))
    np.testing.assert_array_equal(result.mask, np.array(expected.resize(size, Image.Resampling.NEAREST)))


def test_threshold_boundary_and_inference_mode(engine):
    def zero_logits(tensor):
        assert torch.is_inference_mode_enabled()
        return [torch.zeros((1, 1, 192, 256), dtype=torch.float32)]

    with patch.object(engine.model, "forward", side_effect=zero_logits):
        result = engine.predict(Image.new("RGB", (37, 29)))
    assert np.all(result.probability_map == 0.5)
    assert np.all(result.mask == 1)


def test_paths_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    engine = CPUInference()
    assert engine.weights_path.is_absolute() and engine.config_path.is_absolute()
    assert engine.predict(Image.new("RGB", (23, 31))).mask.shape == (31, 23)
