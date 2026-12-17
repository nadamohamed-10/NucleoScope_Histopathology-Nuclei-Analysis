import numpy as np
import pytest

from src.stage3_segmentation.feature_extraction import extract_features


def test_single_pixel_features_have_hand_calculated_values():
    labels = np.array([[1]], dtype=np.int32)
    row = extract_features(labels)[0]

    assert row["area_px"] == 1
    assert row["perimeter_px"] == 4
    assert row["circularity"] == pytest.approx(np.pi / 4)
    assert row["equivalent_diameter_px"] == pytest.approx(
        np.sqrt(4 / np.pi)
    )
    assert row["eccentricity"] == 0
    assert row["aspect_ratio"] == 1
    assert row["solidity"] == 1


def test_rectangle_area_perimeter_bbox_and_solidity():
    labels = np.zeros((4, 5), dtype=np.int32)
    labels[1:3, 1:4] = 7
    row = extract_features(labels)[0]

    assert row["label"] == 7
    assert row["area_px"] == 6
    assert row["perimeter_px"] == 10
    assert row["aspect_ratio"] == 1.5
    assert row["solidity"] == 1
    assert 0 < row["eccentricity"] < 1


def test_concave_component_solidity_is_below_one():
    labels = np.ones((3, 3), dtype=np.int32)
    labels[0, 0] = 0
    row = extract_features(labels)[0]

    assert row["area_px"] == 8
    assert row["solidity"] == pytest.approx(8 / 8.5)


def test_empty_labels_return_no_rows_and_adjacent_labels_keep_separate_perimeters():
    assert extract_features(np.zeros((0, 3), dtype=np.int32)) == []

    labels = np.array([[1, 2]], dtype=np.int32)
    rows = extract_features(labels)
    assert [row["perimeter_px"] for row in rows] == [4.0, 4.0]


def test_invalid_label_arrays_are_rejected():
    with pytest.raises(ValueError, match="integers"):
        extract_features(np.ones((2, 2), dtype=np.float64))
    with pytest.raises(ValueError, match="non-negative"):
        extract_features(np.array([[-1]], dtype=np.int32))
