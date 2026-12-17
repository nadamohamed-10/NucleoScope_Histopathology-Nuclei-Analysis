import numpy as np
import pytest

from src.stage2_filtering.sharpening import unsharp_mask


def test_constant_image_remains_unchanged():
    image = np.full((5, 5), 120.0)
    result = unsharp_mask(image, size=3, sigma=1.0, amount=1.5)
    assert np.allclose(result, image)


def test_amount_zero_returns_original_image():
    image = np.array([[0.0, 10.0], [20.0, 30.0]])
    result = unsharp_mask(image, size=3, sigma=1.0, amount=0)
    assert np.array_equal(result, image)
    assert result.dtype == np.float64


def test_output_shape_and_finite_values():
    image = np.arange(20, dtype=np.uint8).reshape(4, 5)
    result = unsharp_mask(image)
    assert result.shape == image.shape
    assert result.dtype == np.float64
    assert np.all(np.isfinite(result))


def test_impulse_shows_expected_sharpening_effect():
    image = np.zeros((5, 5), dtype=np.float64)
    image[2, 2] = 100.0
    result = unsharp_mask(image, size=3, sigma=1.0, amount=1.5)

    assert result[2, 2] > image[2, 2]
    assert result[1, 2] < image[1, 2]
    assert result[2, 1] < image[2, 1]


@pytest.mark.parametrize(
    ("image", "size", "sigma", "amount"),
    [
        ([[1.0, 2.0]], 3, 1.0, 1.0),
        (np.array([1.0, 2.0]), 3, 1.0, 1.0),
        (np.empty((0, 3)), 3, 1.0, 1.0),
        (np.array([[np.nan]]), 3, 1.0, 1.0),
        (np.array([[1.0 + 2.0j]]), 3, 1.0, 1.0),
        (np.ones((3, 3)), 2, 1.0, 1.0),
        (np.ones((3, 3)), True, 1.0, 1.0),
        (np.ones((3, 3)), 3, 0.0, 1.0),
        (np.ones((3, 3)), 3, np.inf, 1.0),
        (np.ones((3, 3)), 3, True, 1.0),
        (np.ones((3, 3)), 3, 1.0, -1.0),
        (np.ones((3, 3)), 3, 1.0, np.nan),
        (np.ones((3, 3)), 3, 1.0, True),
    ],
)
def test_invalid_inputs_are_rejected(image, size, sigma, amount):
    with pytest.raises(ValueError):
        unsharp_mask(image, size=size, sigma=sigma, amount=amount)
