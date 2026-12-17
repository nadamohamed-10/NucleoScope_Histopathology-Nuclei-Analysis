import numpy as np
import pytest

from src.stage2_filtering.texture_analysis import quantize_image


def test_minimum_maximum_and_intermediate_values():
    image = np.array([[0, 127, 128, 255]], dtype=np.uint8)
    result = quantize_image(image, levels=16)

    assert np.array_equal(result, np.array([[0, 7, 8, 15]]))
    assert result.shape == image.shape
    assert np.issubdtype(result.dtype, np.integer)


def test_values_outside_0_255_are_clipped():
    image = np.array([[-100.0, 0.0, 255.0, 300.0]])
    result = quantize_image(image, levels=16)

    assert np.array_equal(result, np.array([[0, 0, 15, 15]]))


@pytest.mark.parametrize(
    ("image", "levels"),
    [
        ([[0, 255]], 16),
        (np.array([0, 255]), 16),
        (np.empty((0, 2)), 16),
        (np.array([[np.nan]]), 16),
        (np.array([[np.inf]]), 16),
        (np.array([[1.0 + 2.0j]]), 16),
        (np.array([[object()]]), 16),
        (np.ones((2, 2)), 1),
        (np.ones((2, 2)), 0),
        (np.ones((2, 2)), -3),
        (np.ones((2, 2)), True),
        (np.ones((2, 2)), 16.0),
    ],
)
def test_invalid_inputs_are_rejected(image, levels):
    with pytest.raises(ValueError):
        quantize_image(image, levels=levels)
