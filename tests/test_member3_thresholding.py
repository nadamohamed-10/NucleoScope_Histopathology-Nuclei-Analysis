import numpy as np
import pytest

from src.stage3_segmentation.thresholding import (
    adaptive_threshold,
    global_threshold,
    otsu_threshold,
    otsu_threshold_value,
)


def test_global_threshold_uses_explicit_bright_and_dark_polarity():
    image = np.array([[0, 10, 20]], dtype=np.uint8)

    assert np.array_equal(
        global_threshold(image, threshold=10, foreground="bright"),
        np.array([[False, False, True]]),
    )
    assert np.array_equal(
        global_threshold(image, threshold=10, foreground="dark"),
        np.array([[True, False, False]]),
    )


def test_otsu_separates_two_intensity_classes_for_both_polarities():
    image = np.array([[0, 0, 255, 255]], dtype=np.uint8)

    assert np.array_equal(
        otsu_threshold(image, foreground="bright"),
        np.array([[False, False, True, True]]),
    )
    assert np.array_equal(
        otsu_threshold(image, foreground="dark"),
        np.array([[True, True, False, False]]),
    )
    assert 0 < otsu_threshold_value(image) < 255


def test_otsu_constant_and_adaptive_constant_masks_are_empty():
    image = np.full((3, 4), 20, dtype=np.uint8)

    assert otsu_threshold_value(image) == 20
    assert not otsu_threshold(image, foreground="bright").any()
    assert not adaptive_threshold(
        image, window_size=3, foreground="bright"
    ).any()


def test_adaptive_threshold_handles_small_images_and_both_polarities():
    image = np.array([[0, 0, 0], [0, 20, 0], [0, 0, 0]], dtype=np.uint8)
    bright = adaptive_threshold(
        image, window_size=3, foreground="bright", offset=0
    )
    dark = adaptive_threshold(
        image, window_size=3, foreground="dark", offset=0
    )

    assert bright.shape == image.shape
    assert bright.dtype == np.bool_
    assert bright[1, 1]
    assert not dark[1, 1]


@pytest.mark.parametrize(
    ("image", "threshold", "foreground"),
    [
        (np.empty((0, 2)), 1, "bright"),
        (np.array([[np.nan]]), 1, "bright"),
        (np.ones((2, 2, 1)), 1, "bright"),
        (np.ones((2, 2)), 1, "unknown"),
        (np.ones((2, 2)), np.inf, "bright"),
    ],
)
def test_global_threshold_rejects_invalid_inputs(image, threshold, foreground):
    with pytest.raises(ValueError):
        global_threshold(image, threshold, foreground)


def test_adaptive_threshold_rejects_even_windows():
    with pytest.raises(ValueError, match="odd"):
        adaptive_threshold(
            np.ones((3, 3)), window_size=2, foreground="bright"
        )
