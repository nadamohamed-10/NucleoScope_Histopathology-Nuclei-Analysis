import numpy as np
import pytest

from src.stage3_segmentation.morphology import (
    boundary_extraction,
    closing,
    dilation,
    erosion,
    fill_holes,
    opening,
    structuring_element,
)


def test_structuring_element_shapes_are_boolean_and_centered():
    square = structuring_element("square", 3)
    cross = structuring_element("cross", 3)
    disk = structuring_element("disk", 3)

    assert square.all()
    assert cross.sum() == 5
    assert disk.sum() == 5
    assert square.dtype == cross.dtype == disk.dtype == np.bool_


def test_erosion_and_dilation_use_false_border_padding():
    full = np.ones((3, 3), dtype=bool)
    center = np.zeros((3, 3), dtype=bool)
    center[1, 1] = True

    expected_eroded = np.zeros((3, 3), dtype=bool)
    expected_eroded[1, 1] = True
    assert np.array_equal(erosion(full, structuring_element("square", 3)), expected_eroded)
    assert dilation(center, structuring_element("square", 3)).all()


def test_opening_removes_an_isolated_pixel_and_preserves_a_large_square():
    element = structuring_element("square", 3)
    singleton = np.zeros((5, 5), dtype=bool)
    singleton[2, 2] = True
    square = np.zeros((7, 7), dtype=bool)
    square[1:6, 1:6] = True

    assert not opening(singleton, element).any()
    assert np.array_equal(opening(square, element), square)


def test_closing_fills_a_small_hole_without_changing_the_outer_shape():
    mask = np.zeros((7, 7), dtype=bool)
    mask[1:6, 1:6] = True
    mask[3, 3] = False

    expected = np.zeros((7, 7), dtype=bool)
    expected[1:6, 1:6] = True
    assert np.array_equal(closing(mask, structuring_element("square", 3)), expected)


def test_hole_filling_fills_enclosed_background_but_not_border_background():
    mask = np.ones((5, 5), dtype=bool)
    mask[2, 2] = False
    filled = fill_holes(mask, connectivity=4)

    assert filled.all()
    assert not fill_holes(np.zeros((3, 3), dtype=bool)).any()


def test_hole_filling_connectivity_is_explicit():
    mask = np.array(
        [[True, True, True], [True, False, True], [True, True, False]],
        dtype=bool,
    )
    assert fill_holes(mask, connectivity=4)[1, 1]
    assert not fill_holes(mask, connectivity=8)[1, 1]


def test_boundary_extraction_returns_the_foreground_perimeter():
    mask = np.ones((3, 3), dtype=bool)
    boundary = boundary_extraction(mask, structuring_element("square", 3))

    assert boundary.sum() == 8
    assert not boundary[1, 1]


def test_empty_masks_are_supported_and_invalid_masks_are_rejected():
    empty = np.empty((0, 3), dtype=bool)
    assert erosion(empty).shape == empty.shape
    assert fill_holes(empty).shape == empty.shape

    with pytest.raises(ValueError, match="Boolean"):
        dilation(np.ones((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="odd"):
        erosion(np.ones((3, 3), dtype=bool), np.ones((2, 2), dtype=bool))
