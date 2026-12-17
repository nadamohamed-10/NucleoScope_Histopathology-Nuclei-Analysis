"""Manual pixel-based morphological features for labeled components."""

import numpy as np


def _validate_labels(labels):
    if not isinstance(labels, np.ndarray):
        raise ValueError("labels must be a NumPy array")
    if labels.ndim != 2:
        raise ValueError("labels must be a two-dimensional array")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must contain integers")
    if np.any(labels < 0):
        raise ValueError("labels must be non-negative")
    return labels


def _convex_hull_area(points):
    unique_points = sorted(set(points))
    if len(unique_points) < 3:
        return 0.0

    def cross(origin, first, second):
        return (
            (first[0] - origin[0]) * (second[1] - origin[1])
            - (first[1] - origin[1]) * (second[0] - origin[0])
        )

    lower = []
    for point in unique_points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper = []
    for point in reversed(unique_points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return 0.0
    twice_area = 0.0
    for index, point in enumerate(hull):
        next_point = hull[(index + 1) % len(hull)]
        twice_area += point[0] * next_point[1] - next_point[0] * point[1]
    return abs(twice_area) / 2.0


def _component_hull_area(boundary_positions, width):
    points = []
    for position in boundary_positions:
        y, x = divmod(int(position), width)
        left, right = x - 0.5, x + 0.5
        top, bottom = y - 0.5, y + 0.5
        points.extend(
            (
                (left, top),
                (right, top),
                (right, bottom),
                (left, bottom),
            )
        )
    return _convex_hull_area(points)


def extract_features(labels):
    """Return one feature dictionary per positive label.

    Area is in pixels, perimeter and equivalent diameter in pixels, aspect
    ratio is the longer/shorter bounding-box side, and convex-hull solidity is
    unitless. Perimeter counts exposed pixel edges; ellipse eccentricity uses
    the covariance of pixel-center coordinates.
    """
    values = _validate_labels(labels)
    height, width = values.shape
    flat = values.ravel()
    component_ids, areas = np.unique(flat[flat > 0], return_counts=True)
    if component_ids.size == 0:
        return []

    remapped = np.searchsorted(component_ids, values)
    foreground = values > 0
    component_indices = remapped[foreground]
    y_coordinates, x_coordinates = np.nonzero(foreground)
    component_total = component_ids.size

    x_min = np.full(component_total, width, dtype=np.int64)
    y_min = np.full(component_total, height, dtype=np.int64)
    x_max = np.full(component_total, -1, dtype=np.int64)
    y_max = np.full(component_total, -1, dtype=np.int64)
    np.minimum.at(x_min, component_indices, x_coordinates)
    np.minimum.at(y_min, component_indices, y_coordinates)
    np.maximum.at(x_max, component_indices, x_coordinates)
    np.maximum.at(y_max, component_indices, y_coordinates)

    area_values = areas.astype(np.float64)
    x_values = x_coordinates.astype(np.float64)
    y_values = y_coordinates.astype(np.float64)
    sum_x = np.bincount(component_indices, weights=x_values, minlength=component_total)
    sum_y = np.bincount(component_indices, weights=y_values, minlength=component_total)
    sum_xx = np.bincount(
        component_indices, weights=x_values * x_values, minlength=component_total
    )
    sum_yy = np.bincount(
        component_indices, weights=y_values * y_values, minlength=component_total
    )
    sum_xy = np.bincount(
        component_indices, weights=x_values * y_values, minlength=component_total
    )
    mean_x = sum_x / area_values
    mean_y = sum_y / area_values
    variance_x = np.maximum(sum_xx / area_values - mean_x * mean_x, 0.0)
    variance_y = np.maximum(sum_yy / area_values - mean_y * mean_y, 0.0)
    covariance_xy = sum_xy / area_values - mean_x * mean_y

    half_difference = (variance_x - variance_y) / 2.0
    eigenvalue_offset = np.sqrt(
        half_difference * half_difference + covariance_xy * covariance_xy
    )
    eigenvalue_max = (variance_x + variance_y) / 2.0 + eigenvalue_offset
    eigenvalue_min = np.maximum(
        (variance_x + variance_y) / 2.0 - eigenvalue_offset, 0.0
    )
    eccentricities = np.zeros(component_total, dtype=np.float64)
    nondegenerate = eigenvalue_max > 0
    eccentricities[nondegenerate] = np.sqrt(
        np.maximum(
            0.0,
            1.0 - eigenvalue_min[nondegenerate] / eigenvalue_max[nondegenerate],
        )
    )

    padded = np.pad(values, ((1, 1), (1, 1)), mode="constant")
    center = padded[1:-1, 1:-1]
    edge_differences = (
        center != padded[:-2, 1:-1],
        center != padded[2:, 1:-1],
        center != padded[1:-1, :-2],
        center != padded[1:-1, 2:],
    )
    edge_pixels = foreground & (
        edge_differences[0]
        | edge_differences[1]
        | edge_differences[2]
        | edge_differences[3]
    )
    perimeter = np.zeros(component_total, dtype=np.float64)
    for edge_difference in edge_differences:
        edge = foreground & edge_difference
        edge_components = np.searchsorted(component_ids, values[edge])
        perimeter += np.bincount(
            edge_components, minlength=component_total
        )

    boundary_positions = np.flatnonzero(edge_pixels.ravel())
    boundary_component_indices = np.searchsorted(
        component_ids, flat[boundary_positions]
    )
    boundary_order = np.argsort(boundary_component_indices, kind="stable")
    boundary_positions = boundary_positions[boundary_order]
    sorted_boundary_indices = boundary_component_indices[boundary_order]
    boundary_counts = np.bincount(
        sorted_boundary_indices, minlength=component_total
    )
    boundary_offsets = np.concatenate(([0], np.cumsum(boundary_counts)))

    feature_rows = []
    for component_index, component_id in enumerate(component_ids.tolist()):
        bbox_width = int(x_max[component_index] - x_min[component_index] + 1)
        bbox_height = int(y_max[component_index] - y_min[component_index] + 1)
        long_side = max(bbox_width, bbox_height)
        short_side = min(bbox_width, bbox_height)
        area = int(areas[component_index])
        edge_count = float(perimeter[component_index])
        equivalent_diameter = float(np.sqrt(4.0 * area / np.pi))
        hull_start = int(boundary_offsets[component_index])
        hull_end = int(boundary_offsets[component_index + 1])
        hull_area = _component_hull_area(
            boundary_positions[hull_start:hull_end], width
        )
        solidity = min(1.0, area / hull_area) if hull_area > 0 else 0.0

        feature_rows.append(
            {
                "label": int(component_id),
                "area_px": area,
                "perimeter_px": edge_count,
                "circularity": (
                    float(4.0 * np.pi * area / (edge_count * edge_count))
                    if edge_count > 0
                    else 0.0
                ),
                "equivalent_diameter_px": equivalent_diameter,
                "eccentricity": float(eccentricities[component_index]),
                "aspect_ratio": float(long_side / short_side),
                "solidity": float(solidity),
            }
        )
    return feature_rows
