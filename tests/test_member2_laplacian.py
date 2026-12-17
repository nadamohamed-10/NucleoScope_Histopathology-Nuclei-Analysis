import numpy as np

from src.stage2_filtering.filtering import convolve2d
from src.stage2_filtering.sharpening import (
    laplacian_kernel,
    laplacian_sharpen,
)


def test_laplacian_kernel_is_valid():
    kernel = laplacian_kernel()
    assert kernel.shape == (3, 3)
    assert kernel.dtype == np.float64
    assert np.isclose(kernel.sum(), 0.0)
    assert np.array_equal(
        kernel,
        np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64),
    )


def test_laplacian_sharpen_constant_image_is_unchanged():
    image = np.full((5, 5), 120.0)
    sharpened = laplacian_sharpen(image)
    assert sharpened.shape == image.shape
    assert sharpened.dtype == np.float64
    assert np.allclose(sharpened, image)


def test_laplacian_sharpen_highlights_impulse():
    image = np.zeros((5, 5), dtype=np.float64)
    image[2, 2] = 100.0

    sharpened = laplacian_sharpen(image)

    assert sharpened.shape == image.shape
    assert sharpened[2, 2] > image[2, 2]
    assert sharpened[1, 2] < image[1, 2]
    assert sharpened[2, 1] < image[2, 1]


def test_laplacian_sharpen_one_pixel_and_one_row_dimensions():
    one_pixel = np.array([[42.0]], dtype=np.float64)
    assert laplacian_sharpen(one_pixel).shape == (1, 1)
    assert np.isfinite(laplacian_sharpen(one_pixel)).all()

    one_row = np.array([[10.0, 20.0, 30.0]], dtype=np.float64)
    result = laplacian_sharpen(one_row)
    assert result.shape == one_row.shape
    assert np.isfinite(result).all()


def test_convolve2d_reflect_padding_for_length_one_dimensions():
    identity = np.array([[1.0]], dtype=np.float64)
    assert np.array_equal(convolve2d(np.array([[7.0]]), identity), np.array([[7.0]]))

    image = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    kernel = np.array([[1.0, 0.0, -1.0]], dtype=np.float64)
    result = convolve2d(image, kernel)
    assert result.shape == image.shape
    assert np.isfinite(result).all()
