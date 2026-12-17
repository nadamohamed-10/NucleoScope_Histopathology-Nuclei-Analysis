import numpy as np


def quantize_image(image, levels=16):
    """Map grayscale intensities in the range 0-255 to integer levels."""
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a NumPy array")
    if image.ndim != 2:
        raise ValueError("image must be a two-dimensional array")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image dimensions must be positive")
    if not np.issubdtype(image.dtype, np.number) or np.iscomplexobj(image):
        raise ValueError("image must contain real numeric values")
    if not np.all(np.isfinite(image)):
        raise ValueError("image must contain only finite values")

    if isinstance(levels, (bool, np.bool_)) or not isinstance(
        levels, (int, np.integer)
    ):
        raise ValueError("levels must be an integer greater than 1")
    if levels <= 1:
        raise ValueError("levels must be an integer greater than 1")

    clipped = np.clip(image.astype(np.float64), 0.0, 255.0)
    quantized = np.floor(clipped * float(levels) / 256.0)
    quantized = np.clip(quantized, 0, levels - 1)
    return quantized.astype(np.int64)


def calculate_glcm(
    image,
    levels=16,
    distance=1,
    angle=0,
    symmetric=False,
    normed=True,
):
    """Construct a grayscale co-occurrence matrix manually."""
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a NumPy array")
    if image.ndim != 2:
        raise ValueError("image must be a two-dimensional array")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image dimensions must be positive")
    if not np.issubdtype(image.dtype, np.integer):
        raise ValueError("image must contain integer values")

    if isinstance(levels, (bool, np.bool_)) or not isinstance(
        levels, (int, np.integer)
    ):
        raise ValueError("levels must be an integer greater than 1")
    if levels <= 1:
        raise ValueError("levels must be an integer greater than 1")

    if isinstance(distance, (bool, np.bool_)) or not isinstance(
        distance, (int, np.integer)
    ):
        raise ValueError("distance must be a positive integer")
    if distance <= 0:
        raise ValueError("distance must be a positive integer")

    if isinstance(angle, (bool, np.bool_)) or not isinstance(
        angle, (int, np.integer)
    ):
        raise ValueError("angle must be one of 0, 45, 90, or 135 degrees")
    if angle not in (0, 45, 90, 135):
        raise ValueError("angle must be one of 0, 45, 90, or 135 degrees")

    if not isinstance(symmetric, (bool, np.bool_)):
        raise ValueError("symmetric must be a boolean")
    if not isinstance(normed, (bool, np.bool_)):
        raise ValueError("normed must be a boolean")

    if np.any(image < 0) or np.any(image >= levels):
        raise ValueError("pixel values must be in the range 0 to levels - 1")

    offsets = {
        0: (0, int(distance)),
        45: (-int(distance), int(distance)),
        90: (-int(distance), 0),
        135: (-int(distance), -int(distance)),
    }
    row_offset, col_offset = offsets[int(angle)]

    glcm = np.zeros((levels, levels), dtype=np.float64)
    height, width = image.shape

    for row in range(height):
        for col in range(width):
            neighbor_row = row + row_offset
            neighbor_col = col + col_offset
            if 0 <= neighbor_row < height and 0 <= neighbor_col < width:
                reference = int(image[row, col])
                neighbor = int(image[neighbor_row, neighbor_col])
                glcm[reference, neighbor] += 1.0
                if symmetric:
                    glcm[neighbor, reference] += 1.0

    total = np.sum(glcm)
    if normed and total > 0:
        glcm = glcm / total

    return glcm


def _validate_glcm(glcm):
    """Validate and return a normalized square GLCM as float64."""
    if not isinstance(glcm, np.ndarray):
        raise ValueError("glcm must be a NumPy array")
    if glcm.ndim != 2:
        raise ValueError("glcm must be a two-dimensional square array")
    if glcm.shape[0] == 0 or glcm.shape[0] != glcm.shape[1]:
        raise ValueError("glcm must be a non-empty square array")
    if not np.issubdtype(glcm.dtype, np.number) or np.iscomplexobj(glcm):
        raise ValueError("glcm must contain real numeric values")
    if not np.all(np.isfinite(glcm)):
        raise ValueError("glcm must contain only finite values")
    if np.any(glcm < 0):
        raise ValueError("glcm must contain only non-negative values")

    total = float(np.sum(glcm))
    if total <= 0:
        raise ValueError("glcm must have a positive total")
    if not np.isclose(total, 1.0, rtol=1e-7, atol=1e-10):
        raise ValueError("glcm must be normalized")

    return glcm.astype(np.float64)


def calculate_contrast(glcm):
    """Calculate GLCM contrast."""
    glcm = _validate_glcm(glcm)
    size = glcm.shape[0]
    contrast = 0.0

    for i in range(size):
        for j in range(size):
            contrast += float(glcm[i, j]) * (i - j) ** 2

    return float(contrast)


def calculate_homogeneity(glcm):
    """Calculate GLCM homogeneity."""
    glcm = _validate_glcm(glcm)
    size = glcm.shape[0]
    homogeneity = 0.0

    for i in range(size):
        for j in range(size):
            homogeneity += float(glcm[i, j]) / (1.0 + abs(i - j))

    return float(homogeneity)


def calculate_energy(glcm):
    """Calculate GLCM energy."""
    glcm = _validate_glcm(glcm)
    energy = np.sum(glcm * glcm)
    return float(energy)


def calculate_correlation(glcm):
    """Calculate GLCM correlation using marginal standard deviations."""
    glcm = _validate_glcm(glcm)
    size = glcm.shape[0]
    indices = np.arange(size, dtype=np.float64)

    row_marginal = np.sum(glcm, axis=1)
    column_marginal = np.sum(glcm, axis=0)
    mu_i = float(np.sum(indices * row_marginal))
    mu_j = float(np.sum(indices * column_marginal))
    sigma_i = float(np.sqrt(np.sum(((indices - mu_i) ** 2) * row_marginal)))
    sigma_j = float(np.sqrt(np.sum(((indices - mu_j) ** 2) * column_marginal)))

    if sigma_i == 0.0 or sigma_j == 0.0:
        positive_rows = np.count_nonzero(row_marginal)
        positive_columns = np.count_nonzero(column_marginal)
        if positive_rows == 1 and positive_columns == 1:
            return 1.0
        return 0.0

    correlation = 0.0
    for i in range(size):
        for j in range(size):
            correlation += (
                (i - mu_i)
                * (j - mu_j)
                * float(glcm[i, j])
                / (sigma_i * sigma_j)
            )

    return float(correlation)