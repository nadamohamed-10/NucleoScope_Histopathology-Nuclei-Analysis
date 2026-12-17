"""Manual global, Otsu, and adaptive thresholding for grayscale arrays."""

import numpy as np


_FOREGROUND_POLARITIES = ("bright", "dark")


def _validate_image(image):
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a NumPy array")
    if image.ndim != 2:
        raise ValueError("image must be a two-dimensional grayscale array")
    if image.size == 0:
        raise ValueError("image dimensions must be positive")
    if not np.issubdtype(image.dtype, np.number) or np.iscomplexobj(image):
        raise ValueError("image must contain real numeric values")
    if not np.all(np.isfinite(image)):
        raise ValueError("image must contain only finite values")
    return image.astype(np.float64, copy=False)


def _validate_polarity(foreground):
    if foreground not in _FOREGROUND_POLARITIES:
        raise ValueError("foreground must be 'bright' or 'dark'")


def _apply_threshold(image, threshold, foreground):
    _validate_polarity(foreground)
    if foreground == "bright":
        return image > threshold
    return image < threshold


def global_threshold(image, threshold, foreground):
    """Threshold an image using a caller-supplied value and explicit polarity.

    Pixels strictly above ``threshold`` are foreground for bright polarity;
    pixels strictly below it are foreground for dark polarity.
    """
    values = _validate_image(image)
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError("threshold must be a finite number")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be a finite number")
    return _apply_threshold(values, float(threshold), foreground)


def otsu_threshold_value(image):
    """Calculate an Otsu threshold using a manually accumulated 256-bin histogram."""
    values = _validate_image(image)
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if minimum == maximum:
        return minimum

    scaled = (values - minimum) * (255.0 / (maximum - minimum))
    bins = np.clip(scaled.astype(np.int64), 0, 255)
    histogram = np.bincount(bins.ravel(), minlength=256).astype(np.float64)
    indices = np.arange(256, dtype=np.float64)
    cumulative_count = np.cumsum(histogram)
    cumulative_sum = np.cumsum(histogram * indices)
    total_count = cumulative_count[-1]
    total_sum = cumulative_sum[-1]

    valid = (cumulative_count > 0) & (cumulative_count < total_count)
    between_class_variance = np.zeros(256, dtype=np.float64)
    background_count = cumulative_count[valid]
    foreground_count = total_count - background_count
    background_mean = cumulative_sum[valid] / background_count
    foreground_mean = (total_sum - cumulative_sum[valid]) / foreground_count
    between_class_variance[valid] = (
        background_count
        * foreground_count
        * (background_mean - foreground_mean) ** 2
    )

    best_bin = int(np.argmax(between_class_variance))
    step = (maximum - minimum) / 255.0
    return minimum + (best_bin + 0.5) * step


def otsu_threshold(image, foreground):
    """Return a Boolean mask using a manually selected Otsu threshold."""
    values = _validate_image(image)
    _validate_polarity(foreground)
    if float(np.min(values)) == float(np.max(values)):
        return np.zeros(values.shape, dtype=bool)
    threshold = otsu_threshold_value(values)
    return _apply_threshold(values, threshold, foreground)


def adaptive_threshold(image, window_size, foreground, offset=0.0):
    """Threshold against a local mean computed with a summed-area table.

    Windows are odd-sized and clipped at image borders. For bright foreground,
    the comparison is ``pixel > local_mean - offset``; for dark foreground it
    is ``pixel < local_mean + offset``.
    """
    values = _validate_image(image)
    _validate_polarity(foreground)
    if isinstance(window_size, (bool, np.bool_)) or not isinstance(
        window_size, (int, np.integer)
    ):
        raise ValueError("window_size must be a positive odd integer")
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    if isinstance(offset, (bool, np.bool_)) or not isinstance(
        offset, (int, float, np.integer, np.floating)
    ):
        raise ValueError("offset must be finite")
    if not np.isfinite(offset):
        raise ValueError("offset must be finite")

    height, width = values.shape
    radius = window_size // 2
    row_start = np.maximum(np.arange(height) - radius, 0)
    row_end = np.minimum(np.arange(height) + radius + 1, height)
    col_start = np.maximum(np.arange(width) - radius, 0)
    col_end = np.minimum(np.arange(width) + radius + 1, width)

    integral = np.pad(values, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    local_sum = (
        integral[row_end[:, None], col_end[None, :]]
        - integral[row_start[:, None], col_end[None, :]]
        - integral[row_end[:, None], col_start[None, :]]
        + integral[row_start[:, None], col_start[None, :]]
    )
    window_area = (
        (row_end - row_start)[:, None] * (col_end - col_start)[None, :]
    )
    local_mean = local_sum / window_area

    if foreground == "bright":
        return values > local_mean - float(offset)
    return values < local_mean + float(offset)
