import numpy as np

from src.stage2_filtering.filtering import convolve2d, gaussian_filter


def laplacian_kernel():
    """Create the standard four-neighbor Laplacian kernel."""
    return np.array([
        [0.0, -1.0, 0.0],
        [-1.0, 4.0, -1.0],
        [0.0, -1.0, 0.0],
    ], dtype=np.float64)


def laplacian_sharpen(image, alpha=1.0):
    """Sharpen a grayscale image using a Laplacian response."""
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a NumPy array")
    if image.ndim != 2:
        raise ValueError("image must be a two-dimensional array")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image dimensions must be positive")
    if not np.issubdtype(image.dtype, np.number) or np.iscomplexobj(image):
        raise ValueError("image must contain numeric values")
    if not np.all(np.isfinite(image)):
        raise ValueError("image must contain only finite values")
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(
        alpha, (int, float, np.integer, np.floating)
    ):
        raise ValueError("alpha must be a finite non-negative number")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be a finite non-negative number")

    laplacian_response = convolve2d(image, laplacian_kernel())
    sharpened = image.astype(np.float64) + float(alpha) * laplacian_response
    return sharpened


def laplacian_sharpening(image, alpha=1.0):
    """Alias for laplacian_sharpen."""
    return laplacian_sharpen(image, alpha)


def unsharp_mask(image, size=5, sigma=1.0, amount=1.0):
    """Sharpen a grayscale image using unsharp masking."""
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a NumPy array")
    if image.ndim != 2:
        raise ValueError("image must be a two-dimensional array")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image dimensions must be positive")
    if not np.issubdtype(image.dtype, np.number) or np.iscomplexobj(image):
        raise ValueError("image must contain finite real numeric values")
    if not np.all(np.isfinite(image)):
        raise ValueError("image must contain finite real numeric values")

    if isinstance(size, (bool, np.bool_)) or not isinstance(
        size, (int, np.integer)
    ):
        raise ValueError("size must be a positive odd integer")
    if size <= 0 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")

    if isinstance(sigma, (bool, np.bool_)) or not isinstance(
        sigma, (int, float, np.integer, np.floating)
    ):
        raise ValueError("sigma must be positive and finite")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")

    if isinstance(amount, (bool, np.bool_)) or not isinstance(
        amount, (int, float, np.integer, np.floating)
    ):
        raise ValueError("amount must be a finite non-negative number")
    if not np.isfinite(amount) or amount < 0:
        raise ValueError("amount must be a finite non-negative number")

    image_float = image.astype(np.float64)
    blurred = gaussian_filter(image_float, size=size, sigma=sigma)
    mask = image_float - blurred
    return image_float + float(amount) * mask