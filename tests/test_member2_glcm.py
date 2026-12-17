import numpy as np
import pytest

from src.stage2_filtering.texture_analysis import calculate_glcm


def test_glcm_angle_zero_counts():
    image = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int64)
    glcm = calculate_glcm(
        image, levels=2, distance=1, angle=0, symmetric=False, normed=False
    )
    expected = np.array([[0.0, 2.0], [2.0, 0.0]], dtype=np.float64)
    assert np.array_equal(glcm, expected)
    assert glcm.shape == (2, 2)
    assert glcm.dtype == np.float64


def test_glcm_angle_ninety_counts():
    image = np.array([[0, 1], [1, 0]], dtype=np.int64)
    glcm = calculate_glcm(
        image, levels=2, distance=1, angle=90, symmetric=False, normed=False
    )
    expected = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    assert np.array_equal(glcm, expected)


def test_glcm_symmetric_behavior():
    image = np.array([[0, 1], [0, 0]], dtype=np.int64)
    asymmetric = calculate_glcm(
        image, levels=2, distance=1, angle=0, symmetric=False, normed=False
    )
    symmetric = calculate_glcm(
        image, levels=2, distance=1, angle=0, symmetric=True, normed=False
    )
    assert asymmetric[0, 1] == 1.0
    assert asymmetric[1, 0] == 0.0
    assert symmetric[0, 1] == symmetric[1, 0]
    assert symmetric[0, 1] == 1.0


def test_glcm_symmetric_doubles_diagonal_counts():
    image = np.array([[1, 1, 1]], dtype=np.int64)
    asymmetric = calculate_glcm(
        image, levels=2, distance=1, angle=0, symmetric=False, normed=False
    )
    symmetric = calculate_glcm(
        image, levels=2, distance=1, angle=0, symmetric=True, normed=False
    )
    assert asymmetric[1, 1] == 2.0
    assert symmetric[1, 1] == 4.0


def test_glcm_normalized_output():
    image = np.array([[0, 1, 1]], dtype=np.int64)
    glcm = calculate_glcm(
        image, levels=2, distance=1, angle=0, symmetric=False, normed=True
    )
    assert np.isclose(glcm.sum(), 1.0)
    assert np.array_equal(glcm, np.array([[0.0, 0.5], [0.0, 0.5]]))


def test_glcm_zero_matrix_when_no_pairs_exist():
    image = np.array([[1]], dtype=np.int64)
    glcm = calculate_glcm(
        image, levels=2, distance=1, angle=0, symmetric=False, normed=True
    )
    assert glcm.shape == (2, 2)
    assert glcm.dtype == np.float64
    assert np.array_equal(glcm, np.zeros((2, 2), dtype=np.float64))


@pytest.mark.parametrize(
    ("image", "levels", "distance", "angle"),
    [
        ([[0, 1]], 2, 1, 0),
        (np.array([[0.0, 1.0]]), 2, 1, 0),
        (np.empty((0, 2), dtype=np.int64), 2, 1, 0),
        (np.array([[2]], dtype=np.int64), 2, 1, 0),
        (np.array([[-1]], dtype=np.int64), 2, 1, 0),
        (np.ones((2, 2), dtype=np.int64), 1, 1, 0),
        (np.ones((2, 2), dtype=np.int64), True, 1, 0),
        (np.ones((2, 2), dtype=np.int64), 2, 0, 0),
        (np.ones((2, 2), dtype=np.int64), 2, True, 0),
        (np.ones((2, 2), dtype=np.int64), 2, 1, 30),
        (np.ones((2, 2), dtype=np.int64), 2, 1, True),
    ],
)
def test_invalid_inputs_are_rejected(image, levels, distance, angle):
    with pytest.raises(ValueError):
        calculate_glcm(
            image,
            levels=levels,
            distance=distance,
            angle=angle,
        )
