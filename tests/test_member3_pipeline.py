import numpy as np
import pytest

from src.stage3_segmentation.morphology import (
    closing,
    opening,
    structuring_element,
)
from src.stage3_segmentation.pipeline import segment_image


def test_pipeline_keeps_raw_mask_and_returns_cleaned_mask_labels_and_features():
    image = np.zeros((5, 5), dtype=np.uint8)
    image[1:4, 1:4] = 200
    image[2, 2] = 0

    result = segment_image(
        image,
        threshold_method="global",
        foreground="bright",
        threshold_value=100,
        morphology="fill_holes",
        connectivity=8,
    )

    assert not result["raw_mask"][2, 2]
    assert result["cleaned_mask"][2, 2]
    assert result["component_count"] == 1
    assert result["labels"][2, 2] == 1
    assert result["features"][0]["area_px"] == 9


def test_pipeline_adaptive_threshold_records_no_single_threshold_value():
    image = np.array([[0, 0, 0], [0, 10, 0], [0, 0, 0]], dtype=np.uint8)
    result = segment_image(
        image,
        threshold_method="adaptive",
        foreground="bright",
        adaptive_window=3,
        morphology="none",
    )

    assert result["threshold_value"] is None
    assert result["raw_mask"][1, 1]
    assert np.array_equal(result["raw_mask"], result["cleaned_mask"])


def test_pipeline_applies_opening_then_closing_and_preserves_raw_mask():
    image = np.zeros((9, 9), dtype=np.uint8)
    image[2:7, 2:7] = 200
    image[4, 4] = 0
    element = structuring_element("square", 3)
    raw_mask = image > 100

    result = segment_image(
        image,
        threshold_method="global",
        threshold_value=100,
        morphology="opening_closing",
    )

    expected = closing(opening(raw_mask, element), element)
    assert np.array_equal(result["raw_mask"], raw_mask)
    assert np.array_equal(result["cleaned_mask"], expected)
    assert result["labels"].dtype == np.int32
    assert result["labels"].shape == image.shape


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"threshold_method": "invalid"}, "threshold_method"),
        ({"morphology": "invalid"}, "morphology"),
        ({"connectivity": 6}, "connectivity"),
    ],
)
def test_pipeline_rejects_invalid_options(arguments, message):
    with pytest.raises(ValueError, match=message):
        segment_image(np.zeros((2, 2), dtype=np.uint8), **arguments)
