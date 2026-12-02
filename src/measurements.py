"""Pixel measurements of an unchanged, original-resolution binary mask."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    """All foreground, using exclusive x_max/y_max (NumPy slice convention)."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def width(self) -> int:
        return self.x_max - self.x_min

    @property
    def height(self) -> int:
        return self.y_max - self.y_min


@dataclass(frozen=True)
class Measurements:
    image_width: int
    image_height: int
    total_image_pixels: int
    lesion_area_pixels: int
    background_pixels: int
    lesion_area_ratio_percent: float
    bounding_box: BoundingBox | None


def measure_mask(mask: np.ndarray) -> Measurements:
    """Measure every foreground pixel without filtering or modifying the mask.

    Area = count(mask == 1); background = H*W - area; ratio = 100*area/(H*W).
    Accepts numeric/bool 2D arrays of 0/1, with nonzero height and width.
    No physical calibration, component selection or medical interpretation.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or 0 in mask.shape:
        raise ValueError("mask must be a non-empty 2D array")
    if mask.dtype.kind not in "buif" or not np.all((mask == 0) | (mask == 1)):
        raise ValueError("mask must contain only binary values 0 and 1")
    height, width = mask.shape
    area = int(np.count_nonzero(mask))
    box = None
    if area:
        ys, xs = np.nonzero(mask)
        box = BoundingBox(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    total = height * width
    return Measurements(width, height, total, area, total - area, 100.0 * area / total, box)
