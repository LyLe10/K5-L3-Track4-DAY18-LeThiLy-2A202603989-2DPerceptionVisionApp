"""Reusable CPU FP32 segmentation; instantiate once and call predict repeatedly.

Threshold uses >= 0.5. The original training/evaluation notebook is unavailable,
so consistency with its comparison operator has NOT been verified. CP7-B.3's
synthetic smoke check used >; it is not evidence of the evaluation convention.
Outputs are segmentation data, not a medical diagnosis.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .mkunet_network import MK_UNet


ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.5


def resolve_path(path: str | Path) -> Path:
    """Resolve relative artifact paths against the repository, never the cwd."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


@dataclass(frozen=True)
class InferenceResult:
    """mask: uint8 (original H,W), values 0/1; probability_map: float32 (192,256).

    inference_ms measures only the CPU model forward, excluding preprocessing,
    sigmoid, threshold and resizing. The first call may include cold-start cost.
    """

    mask: np.ndarray
    probability_map: np.ndarray
    inference_ms: float


class CPUInference:
    """Load once; reuse this object (e.g. via a future Streamlit resource cache).

    cpu_threads configures PyTorch's process-wide intra-op thread count.
    Training-only AMP settings in the config are intentionally not applied.
    """

    def __init__(
        self,
        config_path: str | Path = "models/config.json",
        weights_path: str | Path = "models/final.pt",
        cpu_threads: int = 4,
    ) -> None:
        if cpu_threads < 1:
            raise ValueError("cpu_threads must be positive")
        torch.set_num_threads(cpu_threads)
        self.config_path = resolve_path(config_path)
        self.weights_path = resolve_path(weights_path)
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        config = self.config
        if (config["model"], config["image_height"], config["image_width"],
                config["in_channels"], config["num_classes"], config["threshold"]) != (
                "MK-UNet", 192, 256, 3, 1, THRESHOLD):
            raise ValueError("Config does not match the CP7-C inference contract")
        # These optional architecture fields use upstream defaults when absent.
        architecture = {
            key: config[key] for key in (
                "in_channels", "num_classes", "channels", "depths",
                "kernel_sizes", "expansion_factor", "gag_kernel",
            ) if key in config
        }
        self.model = MK_UNet(**architecture).to(device="cpu", dtype=torch.float32)
        state_dict = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        self.load_result = self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
        self._transform = transforms.Compose([
            transforms.Resize((config["image_height"], config["image_width"]),
                              interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(config["normalization_mean"], config["normalization_std"]),
        ])

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """PIL -> RGB -> bilinear resize -> ToTensor -> Normalize -> (1,3,192,256)."""
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")
        return self._transform(image.convert("RGB")).unsqueeze(0).to(
            device="cpu", dtype=torch.float32
        )

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> InferenceResult:
        """Predict without reloading weights; threshold before nearest mask resize."""
        tensor = self.preprocess(image)
        start = time.perf_counter()
        outputs = self.model(tensor)
        inference_ms = (time.perf_counter() - start) * 1000.0
        if not isinstance(outputs, list) or len(outputs) != 1:
            raise RuntimeError("Expected a list containing one logits tensor")
        logits = outputs[0]
        if logits.shape != (1, 1, 192, 256):
            raise RuntimeError(f"Unexpected logits shape: {logits.shape}")
        probability = torch.sigmoid(logits)[0, 0].numpy().copy()
        if not np.isfinite(probability).all():
            raise RuntimeError("Non-finite model probabilities")
        binary = (probability >= THRESHOLD).astype(np.uint8)
        mask = np.array(Image.fromarray(binary).resize(image.size, Image.Resampling.NEAREST))
        return InferenceResult(mask, probability, inference_ms)
