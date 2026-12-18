"""Unit tests for exact Euclidean distance transform and marker-controlled watershed."""

import numpy as np
import pytest

from src.stage3_segmentation.connected_components import connected_components
from src.stage4_analysis.distance_transform import (
    euclidean_distance_transform,
    squared_euclidean_distance_transform,
)
from src.stage4_analysis.watershed import (
    colorize_instances,
    detect_nuclei_markers,
    watershed_segmentation,
)


def _draw_disk(mask, center_y, center_x, radius):
    yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
    disk = (yy - center_y) ** 2 + (xx - center_x) ** 2 <= radius * radius
    mask |= disk


def test_exact_euclidean_distance_transform_matches_analytical_distances():
    # 5x5 image with a single background pixel at (0, 0).
    mask = np.ones((5, 5), dtype=bool)
    mask[0, 0] = False

    sq_edt = squared_euclidean_distance_transform(mask, pad_border=False)
    edt = euclidean_distance_transform(mask, pad_border=False)

    yy, xx = np.indices((5, 5), dtype=np.float64)
    expected_sq = yy * yy + xx * xx
    assert np.allclose(sq_edt, expected_sq)
    assert np.allclose(edt, np.sqrt(expected_sq))


def test_distance_transform_handles_empty_and_all_foreground_masks():
    empty = np.zeros((8, 10), dtype=bool)
    edt_empty = euclidean_distance_transform(empty)
    assert edt_empty.shape == (8, 10)
    assert edt_empty.dtype == np.float64
    assert np.all(edt_empty == 0.0)

    solid = np.ones((5, 5), dtype=bool)
    edt_solid = euclidean_distance_transform(solid, pad_border=False)
    assert edt_solid.shape == (5, 5)
    assert np.all(np.isfinite(edt_solid))
    assert edt_solid[2, 2] == pytest.approx(3.0)


def test_watershed_separates_two_touching_circular_nuclei():
    mask = np.zeros((44, 68), dtype=bool)
    _draw_disk(mask, center_y=22, center_x=22, radius=11)
    _draw_disk(mask, center_y=22, center_x=38, radius=11)

    # Confirm the two disks form a single merged connected component initially.
    _, cc_count = connected_components(mask, connectivity=8)
    assert cc_count == 1

    result = watershed_segmentation(
        mask,
        min_peak_distance=8,
        min_peak_value=3.0,
        smooth_sigma=0.8,
        min_area_px=0,
    )

    assert result["binary_mask"].shape == mask.shape
    assert result["instance_labels"].shape == mask.shape
    assert result["instance_labels"].dtype == np.int32
    assert result["colored_instances"].shape == (44, 68, 3)
    assert result["colored_instances"].dtype == np.uint8
    assert result["instance_count"] == 2
    assert list(np.unique(result["instance_labels"])) == [0, 1, 2]
    assert np.array_equal(result["binary_mask"], mask)

    # Verify the two separated instances correspond to the left and right nuclei.
    left_label = int(result["instance_labels"][22, 18])
    right_label = int(result["instance_labels"][22, 42])
    assert left_label > 0 and right_label > 0
    assert left_label != right_label

    areas = sorted(f["area_px"] for f in result["features"])
    assert len(areas) == 2
    assert abs(areas[0] - areas[1]) <= 15


def test_watershed_separates_three_touching_nuclei_and_keeps_small_isolated_nucleus():
    mask = np.zeros((64, 72), dtype=bool)
    _draw_disk(mask, 20, 20, 10)
    _draw_disk(mask, 20, 35, 10)
    _draw_disk(mask, 35, 20, 10)
    # Small isolated lymphocyte (radius 2 -> max EDT ~2.0)
    _draw_disk(mask, 52, 58, 2)

    result = watershed_segmentation(
        mask,
        min_peak_distance=8,
        min_peak_value=4.0,
        smooth_sigma=0.8,
        min_area_px=0,
    )

    assert result["instance_count"] == 4
    assert result["instance_labels"][52, 58] > 0


def test_watershed_handles_empty_and_uint8_masks_safely():
    empty_uint8 = np.zeros((15, 19), dtype=np.uint8)
    result = watershed_segmentation(empty_uint8)

    assert result["instance_count"] == 0
    assert result["marker_count"] == 0
    assert result["binary_mask"].shape == (15, 19)
    assert result["binary_mask"].dtype == np.bool_
    assert not result["binary_mask"].any()
    assert result["instance_labels"].shape == (15, 19)
    assert result["instance_labels"].dtype == np.int32
    assert not (result["instance_labels"] > 0).any()
    assert result["colored_instances"].shape == (15, 19, 3)
    assert result["colored_instances"].dtype == np.uint8
    assert not result["colored_instances"].any()
    assert result["features"] == []


def test_colorize_instances_assigns_black_background_and_distinct_colors():
    labels = np.zeros((6, 8), dtype=np.int32)
    labels[1:5, 1:4] = 1
    labels[1:5, 4:7] = 2

    rgb = colorize_instances(labels, draw_boundaries=False)
    assert rgb.shape == (6, 8, 3)
    assert rgb.dtype == np.uint8
    assert np.all(rgb[0, 0] == 0)
    assert not np.array_equal(rgb[2, 2], rgb[2, 5])
