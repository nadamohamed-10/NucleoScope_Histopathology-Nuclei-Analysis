"""Manual binary morphology with false-valued padding outside image bounds."""

import numpy as np


def _validate_mask(mask):
    if not isinstance(mask, np.ndarray):
        raise ValueError("mask must be a NumPy array")
    if mask.ndim != 2:
        raise ValueError("mask must be a two-dimensional array")
    if mask.dtype != np.bool_:
        raise ValueError("mask must have Boolean dtype")
    return mask


def structuring_element(shape="square", size=3):
    """Build an odd-sized square, cross, or disk structuring element."""
    if shape not in ("square", "cross", "disk"):
        raise ValueError("shape must be 'square', 'cross', or 'disk'")
    if isinstance(size, (bool, np.bool_)) or not isinstance(
        size, (int, np.integer)
    ):
        raise ValueError("size must be a positive odd integer")
    if size <= 0 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")

    radius = size // 2
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    if shape == "square":
        return np.ones((size, size), dtype=bool)
    if shape == "cross":
        return (xx == 0) | (yy == 0)
    return (xx * xx + yy * yy) <= radius * radius


def _validate_structure(element):
    if not isinstance(element, np.ndarray):
        raise ValueError("element must be a NumPy Boolean array")
    if element.ndim != 2 or element.size == 0:
        raise ValueError("element must be a non-empty two-dimensional array")
    if element.dtype != np.bool_:
        raise ValueError("element must have Boolean dtype")
    if element.shape[0] % 2 == 0 or element.shape[1] % 2 == 0:
        raise ValueError("element dimensions must be odd")
    if not element[element.shape[0] // 2, element.shape[1] // 2]:
        raise ValueError("element center must be true")
    if not np.any(element):
        raise ValueError("element must contain at least one true value")
    return element


def _sample_shift(mask, dy, dx):
    height, width = mask.shape
    shifted = np.zeros_like(mask)
    source_y_start = max(0, dy)
    source_y_end = min(height, height + dy)
    source_x_start = max(0, dx)
    source_x_end = min(width, width + dx)
    target_y_start = max(0, -dy)
    target_y_end = min(height, height - dy)
    target_x_start = max(0, -dx)
    target_x_end = min(width, width - dx)
    if source_y_start < source_y_end and source_x_start < source_x_end:
        shifted[target_y_start:target_y_end, target_x_start:target_x_end] = mask[
            source_y_start:source_y_end, source_x_start:source_x_end
        ]
    return shifted


def erosion(mask, element=None):
    """Keep pixels whose full structuring element is inside the foreground."""
    values = _validate_mask(mask)
    if element is None:
        element = structuring_element()
    element = _validate_structure(element)
    center_y, center_x = element.shape[0] // 2, element.shape[1] // 2
    result = np.ones(values.shape, dtype=bool)
    for row, col in np.argwhere(element):
        result &= _sample_shift(values, int(row - center_y), int(col - center_x))
    return result


def dilation(mask, element=None):
    """Set pixels reached by any true structuring-element location."""
    values = _validate_mask(mask)
    if element is None:
        element = structuring_element()
    element = _validate_structure(element)
    center_y, center_x = element.shape[0] // 2, element.shape[1] // 2
    result = np.zeros(values.shape, dtype=bool)
    for row, col in np.argwhere(element):
        result |= _sample_shift(values, int(row - center_y), int(col - center_x))
    return result


def opening(mask, element=None):
    """Apply erosion followed by dilation."""
    if element is None:
        element = structuring_element()
    return dilation(erosion(mask, element), element)


def closing(mask, element=None):
    """Apply dilation followed by erosion."""
    if element is None:
        element = structuring_element()
    return erosion(dilation(mask, element), element)


def fill_holes(mask, connectivity=4):
    """Fill background regions not reachable from the border.

    Background reachability uses the requested 4- or 8-connectivity.
    """
    values = _validate_mask(mask)
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    height, width = values.shape
    if height == 0 or width == 0:
        return values.copy()

    from .connected_components import connected_components

    background = ~values
    labels, _ = connected_components(background, connectivity=connectivity)
    border_labels = np.concatenate(
        (labels[0], labels[-1], labels[:, 0], labels[:, -1])
    )
    exterior_labels = np.unique(border_labels[border_labels > 0])
    exterior = np.isin(labels, exterior_labels)
    return values | (background & ~exterior)


def boundary_extraction(mask, element=None):
    """Return foreground pixels removed by erosion."""
    values = _validate_mask(mask)
    if element is None:
        element = structuring_element()
    return values & ~erosion(values, element)
