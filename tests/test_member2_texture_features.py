import numpy as np
import pytest

from src.stage2_filtering.texture_analysis import (
    calculate_contrast,
    calculate_correlation,
    calculate_energy,
    calculate_homogeneity,
)


def test_normalized_diagonal_glcm():
    glcm = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.float64)

    assert calculate_contrast(glcm) == 0.0
    assert calculate_homogeneity(glcm) == 1.0
    assert calculate_energy(glcm) == 0.5
    assert calculate_correlation(glcm) == 1.0


def test_normalized_uniform_glcm():
    glcm = np.full((2, 2), 0.25, dtype=np.float64)

    assert calculate_contrast(glcm) == 0.5
    assert calculate_homogeneity(glcm) == 0.75
    assert calculate_energy(glcm) == 0.25
    assert calculate_correlation(glcm) == 0.0


def test_manually_calculated_small_glcm():
    glcm = np.array([[0.5, 0.25], [0.25, 0.0]], dtype=np.float64)

    assert np.isclose(calculate_contrast(glcm), 0.5)
    assert np.isclose(calculate_homogeneity(glcm), 0.75)
    assert np.isclose(calculate_energy(glcm), 0.375)
    assert np.isclose(calculate_correlation(glcm), -1.0 / 3.0)


def test_correlation_zero_variance_behavior():
    glcm = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    assert calculate_correlation(glcm) == 1.0

    single_level_glcm = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    assert calculate_correlation(single_level_glcm) == 1.0


def test_correlation_one_zero_and_one_nonzero_marginal_variance():
    glcm = np.array([
        [0.5, 0.5],
        [0.0, 0.0],
    ], dtype=np.float64)
    assert calculate_correlation(glcm) == 0.0


@pytest.mark.parametrize(
    "glcm",
    [
        np.array([1.0, 0.0]),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.empty((0, 0)),
        np.array([[1.0, -0.1], [0.0, 0.1]]),
        np.array([[np.nan]]),
        np.array([[np.inf]]),
        np.array([[1.0 + 0j]]),
        np.zeros((2, 2)),
        np.array([[0.8, 0.1], [0.1, 0.1]]),
    ],
)
def test_invalid_glcm_rejected(glcm):
    functions = (
        calculate_contrast,
        calculate_homogeneity,
        calculate_energy,
        calculate_correlation,
    )
    for function in functions:
        with pytest.raises(ValueError):
            function(glcm)


def test_all_texture_features_return_python_floats():
    glcm = np.full((3, 3), 1.0 / 9.0, dtype=np.float64)
    for result in (
        calculate_contrast(glcm),
        calculate_homogeneity(glcm),
        calculate_energy(glcm),
        calculate_correlation(glcm),
    ):
        assert isinstance(result, float)
