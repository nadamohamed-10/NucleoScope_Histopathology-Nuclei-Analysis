import numpy as np

def to_uint8(values):
    return np.clip(np.round(values), 0, 255).astype(np.uint8)

def normalize_intensity(image):
    image = np.asarray(image, dtype=np.float64)
    return image / 255.0

def extract_rgb(image):
    image = np.asarray(image)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image.")

    red = image[:, :, 0]
    green = image[:, :, 1]
    blue = image[:, :, 2]

    return red, green, blue


def to_grayscale(image):
    image = np.asarray(image, dtype=np.float64)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image.")

    gray = (
        0.299 * image[:, :, 0] +
        0.587 * image[:, :, 1] +
        0.114 * image[:, :, 2]
    )

    return to_uint8(gray)
