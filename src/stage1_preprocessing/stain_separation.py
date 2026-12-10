import numpy as np
from .color_processing import to_uint8
FIXED_STAIN_MATRIX = np.array([
    [0.650, 0.072],
    [0.704, 0.990],
    [0.286, 0.105]
], dtype=np.float64)


def rgb_to_od(image):
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image.")

    if not np.all(np.isfinite(image)):
        raise ValueError("Image contains invalid values.")

    normalized = image / 255.0

    # Avoid log(0).
    normalized = np.clip(normalized, 1.0 / 255.0, 1.0)
    return -np.log(normalized)


def od_to_rgb(od):
    od = np.asarray(od, dtype=np.float64)
    if od.ndim != 3 or od.shape[2] != 3:
        raise ValueError("Expected an OD image with 3 channels.")

    if not np.all(np.isfinite(od)):
        raise ValueError("OD contains invalid values.")
    return to_uint8(255.0 * np.exp(-od))

def create_tissue_mask(image, threshold=200):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image.")

    background = (
        (image[:, :, 0] > threshold) &
        (image[:, :, 1] > threshold) &
        (image[:, :, 2] > threshold)
    )

    return ~background


def pseudo_inverse(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("Expected a 2D matrix.")

    if matrix.shape[0] < matrix.shape[1]:
        raise ValueError("Matrix must have at least as many rows as columns.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix contains invalid values.")

    if np.linalg.matrix_rank(matrix) < matrix.shape[1]:
        raise ValueError("Matrix must have full column rank.")
    return np.linalg.inv(matrix.T @ matrix) @ matrix.T


def deconvolve(image, stain_matrix=FIXED_STAIN_MATRIX):
    od = rgb_to_od(image)
    inverse = pseudo_inverse(stain_matrix)
    concentrations = od @ inverse.T
    hematoxylin = concentrations[:, :, 0]
    eosin = concentrations[:, :, 1]
    return hematoxylin, eosin
