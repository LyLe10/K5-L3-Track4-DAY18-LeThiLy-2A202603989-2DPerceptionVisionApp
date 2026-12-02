"""Local app: python -m streamlit run src/app.py --server.headless true."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st

# Streamlit executes this file as a script; resolve imports independently of cwd.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import CPUInference
from src.measurements import measure_mask

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000


def decode_image(data: bytes) -> Image.Image:
    """Validate actual JPEG/PNG content before fully decoding, then convert RGB."""
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Upload a non-empty image no larger than 10 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise ValueError("Only JPEG and PNG image content is supported.")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image must contain at most 20 million pixels.")
                image.verify()
            with Image.open(BytesIO(data)) as image:
                image.load()
                return image.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("Cannot decode this image. Choose a valid JPEG or PNG file.") from exc


def mask_png(mask: np.ndarray) -> bytes:
    """Export original-size binary PNG, with background 0 and foreground 255."""
    measure_mask(mask)  # reject non-binary masks rather than silently rescale them
    buffer = BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(buffer, format="PNG")
    return buffer.getvalue()


def make_overlay(image: Image.Image, mask: np.ndarray, opacity: float) -> Image.Image:
    """Blend foreground only, preserving image size and the predicted mask."""
    if mask.shape != (image.height, image.width) or not 0 <= opacity <= 1:
        raise ValueError("Overlay requires a matching mask and opacity in [0,1].")
    pixels = np.array(image.convert("RGB"), dtype=np.float32)
    foreground = mask == 1
    pixels[foreground] = ((1 - opacity) * pixels[foreground]
                          + opacity * np.array([33, 217, 176], dtype=np.float32))
    return Image.fromarray(np.rint(pixels).astype(np.uint8))


@st.cache_resource(show_spinner="Loading MK-UNet on CPU…")
def get_engine() -> CPUInference:
    return CPUInference(cpu_threads=4)


def main() -> None:
    st.set_page_config(page_title="Skin Lesion Analyzer", page_icon="🔬", layout="wide")
    # Style only our public container keys; no internal Streamlit DOM selectors.
    st.html("""
        <style>
        .st-key-hero {background:#123047; color:#FFFFFF; border-radius:16px;
            padding:clamp(20px, 4vw, 40px); margin-bottom:16px;}
        .st-key-hero h1, .st-key-hero p {color:#FFFFFF;}
        .st-key-hero h1 {letter-spacing:-0.03em;}
        [class*="st-key-card_"] {background:#FFFFFF; border-radius:14px;}
        .dashboard-note {color:#64748B; font-size:0.875rem; margin:0 0 16px;}
        </style>
    """)
    with st.container(key="hero"):
        st.caption("MEDICAL AI · RESEARCH WORKSPACE")
        st.title("Skin Lesion Analyzer")
        st.write("Intelligent Dermatological Image Segmentation")
    status = st.empty()

    def show_model_status() -> None:
        state = st.session_state.get("model_status", "not_loaded")
        if state == "ready":
            status.success("Model Ready · MK-UNet loaded successfully · CPU FP32")
        elif state == "error":
            status.error("Model unavailable · loading failed; retry Analyze Image")
        else:
            status.info("Model not loaded · loads when you select Analyze Image")

    show_model_status()
    st.warning("Educational research prototype, not for clinical diagnosis.")
    st.caption("Images are processed on this local server. No external image API is used.")

    try:
        metrics = json.loads((ROOT / "docs/test_metrics.json").read_text(encoding="utf-8"))
        config = json.loads((ROOT / "models/config.json").read_text(encoding="utf-8"))
        weight_bytes = (ROOT / "models/final.pt").stat().st_size
        dice, parameters, weights = st.columns(3)
        with dice.container(border=True, key="card_dice"):
            st.metric("Test Dice", f"{metrics['results']['dice']:.4f}")
        with parameters.container(border=True, key="card_parameters"):
            st.metric("Model parameters", f"{metrics['parameters']:,}")
        with weights.container(border=True, key="card_weights"):
            st.metric("Model weight size", f"{weight_bytes / (1024 * 1024):.2f} MiB")
        st.html('<p class="dashboard-note">Saved test evaluation and model artifacts · '
                'metrics do not describe the accuracy of an uploaded image.</p>')
        with st.expander("Model information", expanded=False):
            st.write(f"Architecture: {config['model']} · {metrics['parameters']:,} parameters · "
                     f"Input {config['image_height']} × {config['image_width']} (H × W)")
            st.write(f"CPU FP32 · 4 CPU threads · Fixed threshold {config['threshold']} (>=)")
            st.write(f"Weight file: {weight_bytes:,} bytes · models/final.pt")
            st.write("ImageNet normalization from model config. No morphology or component filtering.")
            st.write(f"Previous {metrics['dataset']} test evaluation "
                     f"({metrics['results']['samples']} images): "
                     f"Dice {metrics['results']['dice']:.8f} · IoU {metrics['results']['iou']:.8f}")
            st.caption("These are saved test-set metrics, not the accuracy of your uploaded image. "
                       "Pixel measurements have no physical unit calibration. The original evaluation "
                       "notebook's threshold comparison operator has not been verified. "
                       "Synthetic software checks do not establish medical segmentation quality.")
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Cannot read model information artifacts: {exc}")
        st.stop()

    st.subheader("Image analysis")
    st.write("Upload a dermatoscopic image, then analyze its predicted foreground region.")
    uploaded = st.file_uploader("Upload a JPG, JPEG or PNG image", type=["jpg", "jpeg", "png"])
    st.caption("Maximum 10 MiB per image and 20 million decoded pixels.")
    if uploaded is None:
        st.session_state.pop("analysis", None)
        st.info("Upload an image, then select Analyze Image.")
        return

    data = uploaded.getvalue()
    identity = hashlib.sha256(data).hexdigest()
    previous = st.session_state.get("analysis")
    if previous is not None and previous["identity"] != identity:
        st.session_state.pop("analysis", None)
    decode_start = time.perf_counter()
    try:
        image = decode_image(data)
    except ValueError as exc:
        st.session_state.pop("analysis", None)
        st.error(str(exc))
        return
    decode_ms = (time.perf_counter() - decode_start) * 1000

    if st.button("Analyze Image", type="primary"):
        st.session_state.pop("analysis", None)
        start = time.perf_counter()
        try:
            with st.spinner("Analyzing image on CPU…"):
                try:
                    engine = get_engine()
                except Exception:
                    st.session_state["model_status"] = "error"
                    show_model_status()
                    raise
                st.session_state["model_status"] = "ready"
                show_model_status()
                result = engine.predict(image)
                measurements = measure_mask(result.mask)
                exported = mask_png(result.mask)
            st.session_state["analysis"] = {
                "identity": identity, "result": result, "measurements": measurements,
                "exported": exported,
                "pipeline_ms": decode_ms + (time.perf_counter() - start) * 1000,
            }
        except Exception as exc:
            st.error(f"Analysis could not complete: {exc}")
            return

    analysis = st.session_state.get("analysis")
    if analysis is None:
        st.image(image, caption="Original image", width="stretch")
        return
    result = analysis["result"]
    measurements = analysis["measurements"]
    st.subheader("Segmentation results")
    st.caption("Original-resolution prediction · mint highlights the predicted foreground.")
    opacity = st.slider("Overlay opacity", 0.0, 1.0, 0.4, 0.05)
    original_col, mask_col, overlay_col = st.columns(3)
    for column, visual, caption in (
        (original_col, image, "Original image"),
        (mask_col, analysis["exported"], "Predicted binary mask"),
        (overlay_col, make_overlay(image, result.mask, opacity), "AI segmentation overlay"),
    ):
        with column.container(border=True, key=f"card_panel_{caption.split()[0].lower()}"):
            st.image(visual, caption=caption, width="stretch")

    st.subheader("Quantitative analysis")
    st.caption(f"Measurements describe predicted foreground at threshold {config['threshold']} (>=). "
               "Area is measured in pixels without physical calibration; "
               "area ratio does not indicate disease severity.")
    box = measurements.bounding_box
    area, ratio, bounds = st.columns(3)
    with area.container(border=True, key="card_area"):
        st.metric("Lesion area (px²)", f"{measurements.lesion_area_pixels:,}")
    with ratio.container(border=True, key="card_ratio"):
        st.metric("Lesion area ratio", f"{measurements.lesion_area_ratio_percent:.2f}%")
    with bounds.container(border=True, key="card_bounds"):
        st.metric("Bounding box (W × H)",
                  "No foreground" if box is None else f"{box.width} × {box.height} px")
    model_time, pipeline_time, dimensions = st.columns(3)
    with model_time.container(border=True, key="card_model_time"):
        st.metric("Model-only inference latency", f"{result.inference_ms:.3f} ms")
    with pipeline_time.container(border=True, key="card_pipeline_time"):
        st.metric("Server analysis pipeline latency", f"{analysis['pipeline_ms']:.3f} ms")
    with dimensions.container(border=True, key="card_dimensions"):
        st.metric("Original dimensions (W × H)",
                  f"{measurements.image_width} × {measurements.image_height} px")
    if box is None:
        st.info("No foreground region detected at the current threshold. "
                "This result does not establish the absence of disease.")
    else:
        st.write(f"Foreground bounding box: {box.width} × {box.height} px (W × H); "
                 f"x=[{box.x_min}, {box.x_max}), y=[{box.y_min}, {box.y_max}).")
    with st.container(border=True, key="card_distribution"):
        st.write("**Predicted pixel distribution**")
        foreground_percent = measurements.lesion_area_ratio_percent
        background_percent = 100.0 * measurements.background_pixels / measurements.total_image_pixels
        st.vega_lite_chart(
            spec={
                "data": {"values": [
                    {"Region": "Foreground", "Share": foreground_percent,
                     "Pixels": measurements.lesion_area_pixels, "Order": 0},
                    {"Region": "Background", "Share": background_percent,
                     "Pixels": measurements.background_pixels, "Order": 1},
                ]},
                "mark": {"type": "bar", "orient": "horizontal", "height": 36},
                "encoding": {
                    "x": {"field": "Share", "type": "quantitative", "stack": "zero",
                          "scale": {"domain": [0, 100], "nice": False},
                          "axis": {"title": "Share of image (%)", "values": [0, 50, 100],
                                   "labelExpr": "datum.value + '%'"}},
                    "color": {"field": "Region", "type": "nominal",
                              "scale": {"domain": ["Foreground", "Background"],
                                        "range": ["#0D766E", "#DCE5ED"]},
                              "legend": None},
                    "order": {"field": "Order", "type": "quantitative"},
                    "tooltip": [
                        {"field": "Region", "type": "nominal"},
                        {"field": "Share", "type": "quantitative", "title": "Share (%)",
                         "format": ".2f"},
                        {"field": "Pixels", "type": "quantitative", "format": ",d"},
                    ],
                },
                "height": 56,
                "config": {"view": {"stroke": None}},
            },
            width="stretch",
        )
        st.caption(f"Foreground: {foreground_percent:.2f}% · {measurements.lesion_area_pixels:,} px")
        st.caption(f"Background: {background_percent:.2f}% · {measurements.background_pixels:,} px")
        st.caption(f"Total: {measurements.total_image_pixels:,} px")
    st.caption("Model-only measures the forward pass. Server pipeline includes decoding, model "
               "loading on a cache miss, preprocessing, inference, measurements and PNG encoding. "
               "It excludes upload transfer, overlay rendering and browser display; full end-to-end "
               "application latency is not measured. First inference may include cold-start overhead.")
    st.subheader("Export segmentation")
    st.caption("Original-size binary PNG · background 0 / foreground 255.")
    st.download_button("Download segmentation mask", data=analysis["exported"],
                       file_name="predicted_mask.png", mime="image/png", type="primary")


if __name__ == "__main__":
    main()
