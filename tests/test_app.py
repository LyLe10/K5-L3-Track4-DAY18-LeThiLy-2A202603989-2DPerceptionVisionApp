"""Synthetic integration checks, not evidence of medical segmentation quality."""

from io import BytesIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.app import MAX_UPLOAD_BYTES, decode_image, make_overlay, mask_png
from src.inference import InferenceResult
from src.measurements import measure_mask


def image_bytes(mode="RGB", image_format="PNG", size=(83, 57)):
    buffer = BytesIO()
    Image.new(mode, size, 128).save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.mark.parametrize("mode,format", [("RGB", "JPEG"), ("L", "PNG"), ("RGBA", "PNG")])
def test_decode_valid_images(mode, format):
    image = decode_image(image_bytes(mode, format))
    assert image.mode == "RGB" and image.size == (83, 57)


@pytest.mark.parametrize("data", [b"", b"not an image", b"x" * (MAX_UPLOAD_BYTES + 1),
                                  image_bytes(image_format="GIF"), image_bytes()[:40]])
def test_decode_invalid_uploads(data):
    with pytest.raises(ValueError):
        decode_image(data)


def test_decoded_pixel_limit():
    with patch("src.app.MAX_IMAGE_PIXELS", 100):
        with pytest.raises(ValueError, match="million pixels"):
            decode_image(image_bytes())


def test_export_and_overlay_preserve_mask_and_dimensions():
    image = Image.new("RGB", (19, 13), (30, 60, 90))
    mask = np.zeros((13, 19), dtype=np.uint8)
    mask[2:8, 5:10] = 1
    original_mask = mask.copy()
    exported = Image.open(BytesIO(mask_png(mask)))
    assert exported.size == image.size and exported.format == "PNG"
    assert set(np.unique(exported)) == {0, 255}
    np.testing.assert_array_equal(np.array(exported) // 255, mask)
    np.testing.assert_array_equal(np.array(make_overlay(image, mask, 0)), np.array(image))
    overlay = make_overlay(image, mask, 0.8)
    assert overlay.size == image.size
    np.testing.assert_array_equal(np.array(overlay)[mask == 0], np.array(image)[mask == 0])
    np.testing.assert_array_equal(mask, original_mask)


def test_apptest_real_prediction_cache_rerun_and_new_upload():
    app = AppTest.from_file(str(ROOT / "src/app.py"), default_timeout=120).run()
    assert not app.exception
    assert app.title[0].value == "Skin Lesion Analyzer"
    assert not app.button
    assert any("Model not loaded" in item.value for item in app.info)
    app.file_uploader[0].set_value(("synthetic.png", image_bytes(), "image/png")).run()
    assert not app.exception
    import torch
    real_load = torch.load
    with patch("src.inference.torch.load", wraps=real_load) as loader:
        app.button[0].click().run()
        assert not app.exception and not app.error
        assert loader.call_count == 1
        first = app.session_state["analysis"]
        result = first["result"]
        expected = measure_mask(result.mask)
        assert first["measurements"] == expected
        assert result.mask.shape == (57, 83)
        assert first["pipeline_ms"] >= result.inference_ms > 0
        assert len(app.image) == 3
        assert len(app.get("download_button")) == 1
        metrics = {metric.label: metric.value for metric in app.metric}
        assert metrics["Lesion area (px²)"] == f"{expected.lesion_area_pixels:,}"
        assert metrics["Lesion area ratio"] == f"{expected.lesion_area_ratio_percent:.2f}%"
        assert any("Model Ready" in item.value for item in app.success)
        assert len(app.get("vega_lite_chart")) == 1
        exported = np.array(Image.open(BytesIO(first["exported"])))
        np.testing.assert_array_equal(exported, result.mask * 255)
        saved_mask = result.mask.copy()
        saved_probability = result.probability_map.copy()
        with patch("src.inference.CPUInference.predict",
                   side_effect=AssertionError("opacity must not run inference")):
            app.slider[0].set_value(0.8).run()
        assert not app.exception
        np.testing.assert_array_equal(app.session_state["analysis"]["result"].mask, saved_mask)
        assert app.session_state["analysis"]["result"].inference_ms == result.inference_ms
        np.testing.assert_array_equal(app.session_state["analysis"]["result"].probability_map,
                                      saved_probability)
        assert app.session_state["analysis"]["measurements"] == expected
        assert app.session_state["analysis"]["exported"] == first["exported"]
        app.button[0].click().run()
        assert not app.exception
        assert loader.call_count == 1  # another Analyze reuses the cached model
    saved_metrics = json.loads((ROOT / "docs/test_metrics.json").read_text())
    overview = {metric.label: metric.value for metric in app.metric}
    assert overview["Model parameters"] == f"{saved_metrics['parameters']:,}"
    weight_bytes = (ROOT / "models/final.pt").stat().st_size
    assert overview["Model weight size"] == f"{weight_bytes / (1024 * 1024):.2f} MiB"
    details = " ".join(item.value for item in app.markdown)
    for expected_text in ("MK-UNet", "CPU FP32", "4 CPU threads", "192 × 256",
                          "ISIC2018", "390 images", "IoU", "Fixed threshold 0.5"):
        assert expected_text in details
    assert any(f"{saved_metrics['results']['dice']:.8f}" in item.value for item in app.markdown)
    app.file_uploader[0].set_value(("different.png", image_bytes(size=(17, 11)), "image/png")).run()
    assert "analysis" not in app.session_state
    assert not app.slider and not app.get("download_button")
    app.file_uploader[0].set_value(("broken.png", b"bad PNG", "image/png")).run()
    assert not app.exception and len(app.error) == 1
    assert not app.button


def test_apptest_empty_foreground_message():
    app = AppTest.from_file(str(ROOT / "src/app.py"), default_timeout=120).run()
    app.file_uploader[0].set_value(("synthetic.png", image_bytes(), "image/png")).run()
    result = InferenceResult(np.zeros((57, 83), dtype=np.uint8),
                             np.zeros((192, 256), dtype=np.float32), 1.0)
    with patch("src.inference.CPUInference.predict", return_value=result):
        app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.session_state["analysis"]["measurements"].bounding_box is None
    assert any("No foreground region detected" in item.value for item in app.info)
    assert any("does not establish the absence of disease" in item.value for item in app.info)


@pytest.mark.parametrize("foreground_pixels", [0, 17, 247])
def test_apptest_stacked_distribution_uses_actual_measurements(foreground_pixels):
    import pyarrow as pa

    app = AppTest.from_file(str(ROOT / "src/app.py"), default_timeout=120).run()
    app.file_uploader[0].set_value(
        ("distribution.png", image_bytes(size=(19, 13)), "image/png")
    ).run()
    mask = np.zeros((13, 19), dtype=np.uint8)
    mask.flat[:foreground_pixels] = 1
    result = InferenceResult(mask, np.zeros((192, 256), dtype=np.float32), 1.0)
    expected = measure_mask(mask)
    with patch("src.inference.CPUInference.predict", return_value=result):
        app.button[0].click().run()
    assert not app.exception and not app.error
    chart = app.get("vega_lite_chart")[0]
    spec = json.loads(chart.proto.spec)
    assert spec["mark"]["type"] == "bar"
    assert spec["mark"]["orient"] == "horizontal"
    assert spec["encoding"]["x"]["stack"] == "zero"
    assert spec["encoding"]["x"]["scale"]["domain"] == [0, 100]
    assert spec["encoding"]["color"]["scale"] == {
        "domain": ["Foreground", "Background"], "range": ["#0D766E", "#DCE5ED"]}
    assert spec["autosize"] == {"type": "fit", "contains": "padding"}
    rows = pa.ipc.open_stream(chart.proto.data.data).read_all().to_pylist()
    background_percent = 100.0 * expected.background_pixels / expected.total_image_pixels
    assert [row["Region"] for row in rows] == ["Foreground", "Background"]
    assert [row["Pixels"] for row in rows] == [foreground_pixels, expected.background_pixels]
    assert [row["Share"] for row in rows] == pytest.approx(
        [expected.lesion_area_ratio_percent, background_percent])
    assert sum(row["Share"] for row in rows) == pytest.approx(100)
    captions = [item.value for item in app.caption]
    assert (f"Foreground: {expected.lesion_area_ratio_percent:.2f}% · "
            f"{foreground_pixels:,} px") in captions
    assert f"Background: {background_percent:.2f}% · {expected.background_pixels:,} px" in captions
    assert f"Total: {expected.total_image_pixels:,} px" in captions
    assert app.session_state["analysis"]["measurements"] == expected
    np.testing.assert_array_equal(app.session_state["analysis"]["result"].mask, mask)
    exported = np.array(Image.open(BytesIO(app.session_state["analysis"]["exported"])))
    np.testing.assert_array_equal(exported, mask * 255)


def test_apptest_model_load_failure_has_no_ready_status():
    # AppTest executes app.py in a separate module; clear the shared cache,
    # including the resource created by that script, before simulating a load error.
    st.cache_resource.clear()
    app = AppTest.from_file(str(ROOT / "src/app.py"), default_timeout=120).run()
    app.file_uploader[0].set_value(("synthetic.png", image_bytes(), "image/png")).run()
    with patch("src.inference.CPUInference.__init__", side_effect=RuntimeError("load failed")):
        app.button[0].click().run()
    assert not app.exception
    assert "analysis" not in app.session_state
    assert not app.success
    assert any("Model unavailable" in item.value for item in app.error)
    assert any("load failed" in item.value for item in app.error)
    assert not app.get("download_button")
