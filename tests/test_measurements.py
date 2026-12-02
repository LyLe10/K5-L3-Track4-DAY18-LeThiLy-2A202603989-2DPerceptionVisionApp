from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.measurements import BoundingBox, measure_mask


def test_empty_mask():
    result = measure_mask(np.zeros((7, 11), dtype=np.uint8))
    assert (result.image_width, result.image_height, result.total_image_pixels) == (11, 7, 77)
    assert result.lesion_area_pixels == 0
    assert result.background_pixels == 77
    assert result.lesion_area_ratio_percent == 0
    assert result.bounding_box is None


def test_full_mask():
    result = measure_mask(np.ones((7, 11), dtype=bool))
    assert result.lesion_area_pixels == 77
    assert result.background_pixels == 0
    assert result.lesion_area_ratio_percent == 100
    assert result.bounding_box == BoundingBox(0, 0, 11, 7)
    assert (result.bounding_box.width, result.bounding_box.height) == (11, 7)


def test_rectangle_non_square_and_no_mutation():
    mask = np.zeros((10, 20), dtype=np.uint8)
    mask[2:6, 3:9] = 1
    before = mask.copy()
    mask.flags.writeable = False
    result = measure_mask(mask)
    assert result.lesion_area_pixels == 24
    assert result.background_pixels == 176
    assert result.lesion_area_ratio_percent == 12
    assert result.bounding_box == BoundingBox(3, 2, 9, 6)
    assert (result.bounding_box.width, result.bounding_box.height) == (6, 4)
    np.testing.assert_array_equal(mask, before)


def test_multiple_disconnected_regions_including_single_pixel():
    mask = np.zeros((8, 12), dtype=np.float32)
    mask[0, 11] = 1
    mask[5:8, 0:2] = 1
    result = measure_mask(mask)
    assert result.lesion_area_pixels == 7
    assert result.background_pixels == 89
    assert result.lesion_area_ratio_percent == pytest.approx(700 / 96)
    assert result.bounding_box == BoundingBox(0, 0, 12, 8)


@pytest.mark.parametrize("mask", [np.array(1), np.zeros(5), np.zeros((2, 3, 1)),
                                  np.zeros((0, 4)), np.zeros((3, 0))])
def test_invalid_dimensions(mask):
    with pytest.raises(ValueError, match="2D"):
        measure_mask(mask)


@pytest.mark.parametrize("value", [-1, 2, 255, 0.5, np.nan, np.inf, "1", 1j])
def test_invalid_binary_values(value):
    with pytest.raises(ValueError, match="binary"):
        measure_mask(np.array([[value]]))
