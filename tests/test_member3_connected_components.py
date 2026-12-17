import numpy as np
import pytest

from src.stage3_segmentation.connected_components import connected_components


def test_diagonal_pixels_differ_between_four_and_eight_connectivity():
    mask = np.array([[True, False], [False, True]], dtype=bool)

    labels4, count4 = connected_components(mask, connectivity=4)
    labels8, count8 = connected_components(mask, connectivity=8)

    assert count4 == 2
    assert labels4[0, 0] != labels4[1, 1]
    assert count8 == 1
    assert labels8[0, 0] == labels8[1, 1] == 1


def test_multiple_components_have_unique_positive_labels_and_zero_background():
    mask = np.array(
        [[True, True, False, False], [False, False, False, True]], dtype=bool
    )

    labels, count = connected_components(mask, connectivity=4)

    assert count == 2
    assert labels[0, 0] == labels[0, 1] == 1
    assert labels[1, 3] == 2
    assert np.all(labels[~mask] == 0)
    assert np.issubdtype(labels.dtype, np.integer)


def test_border_touching_component_and_empty_masks():
    mask = np.array([[True, False], [True, False]], dtype=bool)
    labels, count = connected_components(mask, connectivity=4)
    assert count == 1
    assert np.all(labels[:, 0] == 1)

    empty = np.empty((0, 3), dtype=bool)
    empty_labels, empty_count = connected_components(empty)
    assert empty_labels.shape == empty.shape
    assert empty_count == 0

    no_foreground, no_foreground_count = connected_components(
        np.zeros((3, 3), dtype=bool)
    )
    assert not no_foreground.any()
    assert no_foreground_count == 0


def test_invalid_connectivity_and_non_boolean_masks_are_rejected():
    with pytest.raises(ValueError, match="connectivity"):
        connected_components(np.zeros((2, 2), dtype=bool), connectivity=6)
    with pytest.raises(ValueError, match="Boolean"):
        connected_components(np.zeros((2, 2), dtype=np.uint8))


def _reference_label(mask, connectivity):
    labels = np.zeros(mask.shape, dtype=np.int32)
    if connectivity == 4:
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    else:
        offsets = tuple(
            (dy, dx)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if dy != 0 or dx != 0
        )

    next_label = 0
    for row in range(mask.shape[0]):
        for col in range(mask.shape[1]):
            if not mask[row, col] or labels[row, col] != 0:
                continue
            next_label += 1
            labels[row, col] = next_label
            pending = [(row, col)]
            while pending:
                current_row, current_col = pending.pop()
                for dy, dx in offsets:
                    neighbor_row = current_row + dy
                    neighbor_col = current_col + dx
                    if (
                        0 <= neighbor_row < mask.shape[0]
                        and 0 <= neighbor_col < mask.shape[1]
                        and mask[neighbor_row, neighbor_col]
                        and labels[neighbor_row, neighbor_col] == 0
                    ):
                        labels[neighbor_row, neighbor_col] = next_label
                        pending.append((neighbor_row, neighbor_col))
    return labels, next_label


@pytest.mark.parametrize("connectivity", [4, 8])
def test_run_length_labeling_matches_manual_flood_fill_on_small_masks(connectivity):
    random = np.random.default_rng(2026)
    for _ in range(25):
        mask = random.random((7, 9)) < 0.35
        expected, expected_count = _reference_label(mask, connectivity)
        actual, actual_count = connected_components(mask, connectivity)

        assert actual_count == expected_count
        assert np.array_equal(actual, expected)
