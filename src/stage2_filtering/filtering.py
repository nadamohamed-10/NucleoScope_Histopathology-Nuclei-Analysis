import numpy as np


def gaussian_kernel(size, sigma):
    """Create a normalized two-dimensional Gaussian kernel."""
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)):
        raise ValueError("size must be a positive odd integer")
    if size <= 0 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    if isinstance(sigma, (bool, np.bool_)) or not isinstance(sigma, (int, float, np.integer, np.floating)):
        raise ValueError("sigma must be positive")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive")

    center = size // 2
    kernel = np.empty((size, size), dtype=np.float64)

    for y in range(size):
        dy = y - center
        for x in range(size):
            dx = x - center
            kernel[y, x] = np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))

    total = np.sum(kernel)
    if total <= 0:
        raise ValueError("could not generate a valid Gaussian kernel")
    return kernel / total


def convolve2d(image, kernel):
    """Convolve a two-dimensional image with a kernel using reflect padding."""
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

    if not isinstance(kernel, np.ndarray):
        raise ValueError("kernel must be a NumPy array")
    if kernel.ndim != 2:
        raise ValueError("kernel must be a two-dimensional array")
    if kernel.shape[0] == 0 or kernel.shape[1] == 0:
        raise ValueError("kernel dimensions must be positive")
    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("kernel height and width must be odd")
    if not np.issubdtype(kernel.dtype, np.number) or np.iscomplexobj(kernel):
        raise ValueError("kernel must contain numeric values")
    if not np.all(np.isfinite(kernel)):
        raise ValueError("kernel must contain only finite values")

    height, width = image.shape
    kernel_height, kernel_width = kernel.shape
    pad_y = kernel_height // 2
    pad_x = kernel_width // 2
    output = np.zeros((height, width), dtype=np.float64)

    def reflect_index(index, length):
        if length == 1:
            return 0
        period = 2 * length - 2
        index = index % period
        if index >= length:
            index = period - index
        return index

    for y in range(height):
        for x in range(width):
            total = 0.0
            for ky in range(kernel_height):
                source_y = reflect_index(y + pad_y - ky, height)
                for kx in range(kernel_width):
                    source_x = reflect_index(x + pad_x - kx, width)
                    total += float(image[source_y, source_x]) * float(
                        kernel[ky, kx]
                    )
            output[y, x] = total

    return output


def gaussian_filter(image, size=5, sigma=1.0):
    """Apply Gaussian smoothing to a grayscale image."""
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a NumPy array")

    kernel = gaussian_kernel(size, sigma)
    filtered_image = convolve2d(image, kernel)

    return filtered_image

def median_filter(image, size=3):
    """Apply median filtering to a grayscale image."""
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
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)):
        raise ValueError("size must be a positive odd integer")
    if size <= 0 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")

    height, width = image.shape
    pad = size // 2
    output = np.zeros((height, width), dtype=np.float64)

    def reflect_index(index, length):
        if length == 1:
            return 0
        period = 2 * length - 2
        index = index % period
        if index >= length:
            index = period - index
        return index

    for y in range(height):
        for x in range(width):
            values = []

            for ky in range(-pad, pad + 1):
                source_y = reflect_index(y + ky, height)

                for kx in range(-pad, pad + 1):
                    source_x = reflect_index(x + kx, width)
                    values.append(float(image[source_y, source_x]))

            values.sort()
            output[y, x] = values[len(values) // 2]

    return output
