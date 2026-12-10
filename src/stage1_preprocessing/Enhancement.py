import numpy as np

from .color_processing import to_uint8
from .stain_normalization import percentile
from .config import (
    ENHANCEMENT_METHOD,
    CLAHE_TILES,
    CLAHE_CLIP_LIMIT,
    CONTRAST_LOW_PERCENTILE,
    CONTRAST_HIGH_PERCENTILE
)


def channel_to_uint8(channel, maximum):
    channel = np.asarray(channel, dtype=np.float64)
    if not np.all(np.isfinite(channel)):
        raise ValueError("Channel contains invalid values.")

    if maximum <= 0:
        raise ValueError("Maximum must be positive.")

    channel = np.clip(channel, 0, None)
    return to_uint8(255.0 * channel / maximum)


def histogram(image):
    image = np.asarray(image)
    if image.dtype != np.uint8:
        raise ValueError("Expected a uint8 image.")
    hist = np.zeros(256, dtype=np.int64)
    for value in image.ravel():
        hist[value] += 1
    return hist


def cdf(hist):
    hist = np.asarray(hist)
    if hist.ndim != 1 or hist.size == 0:
        raise ValueError("Expected a non-empty 1D histogram.")

    if np.any(hist < 0) or hist.sum() <= 0:
        raise ValueError("Histogram must contain positive counts.")
    cumulative = np.zeros(len(hist), dtype=np.float64)
    total = 0

    for i in range(len(hist)):
        total += hist[i]
        cumulative[i] = total
    return cumulative / total


def contrast_stretch(
    image,
    low_q=CONTRAST_LOW_PERCENTILE,
    high_q=CONTRAST_HIGH_PERCENTILE
):
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    if not (0 <= low_q < high_q <= 100):
        raise ValueError("Invalid percentile range.")
    low = percentile(image, low_q)
    high = percentile(image, high_q)
    if high <= low:
        return image.copy()

    stretched = (
        (image.astype(np.float64) - low)
        * 255.0 / (high - low)
    )
    return to_uint8(stretched)


def equalize_histogram(image):
    image = np.asarray(image)
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected a grayscale uint8 image.")
    hist = histogram(image)
    cumulative = cdf(hist)
    minimum = cumulative[image.min()]
    if minimum >= 1:
        return image.copy()

    mapping = (255.0 * (cumulative - minimum) / (1.0 - minimum))
    mapping = to_uint8(mapping)
    return mapping[image]


def clipped_mapping(tile, clip_limit):
    if tile.size == 0:
        raise ValueError("CLAHE tile cannot be empty.")

    if clip_limit <= 0:
        raise ValueError("Clip limit must be positive.")

    hist = histogram(tile).astype(np.float64)
    limit = max(1.0, clip_limit * tile.size / 256.0)
    excess = np.maximum(hist - limit, 0).sum()
    hist = np.minimum(hist, limit)
    hist += excess / 256.0
    return 255.0 * cdf(hist)


def tile_positions(length, tiles):
    if tiles < 1 or tiles > length:
        raise ValueError(
            "Number of tiles must be between 1 and image dimension."
        )

    edges = np.linspace(0, length, tiles + 1).astype(int)
    centers = (edges[:-1] + edges[1:] - 1) / 2.0
    return edges, centers


def clahe(image, tiles=CLAHE_TILES, clip_limit=CLAHE_CLIP_LIMIT):
    image = np.asarray(image)
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected a grayscale uint8 image.")

    height, width = image.shape

    if not isinstance(tiles, (int, np.integer)):
        raise ValueError("tiles must be an integer.")

    if tiles < 1 or tiles > min(height, width):
        raise ValueError("Invalid number of tiles.")

    if clip_limit <= 0:
        raise ValueError("Clip limit must be positive.")

    row_edges, row_centers = tile_positions(height, tiles)
    col_edges, col_centers = tile_positions(width, tiles)

    tables = np.zeros(
        (tiles, tiles, 256),
        dtype=np.float64
    )

    for i in range(tiles):
        for j in range(tiles):

            tile = image[
                row_edges[i]:row_edges[i + 1],
                col_edges[j]:col_edges[j + 1]
            ]

            tables[i, j] = clipped_mapping(tile, clip_limit)

    row0 = (
        np.searchsorted(
            row_centers,
            np.arange(height),
            side="right"
        ) - 1
    )

    col0 = (
        np.searchsorted(
            col_centers,
            np.arange(width),
            side="right"
        ) - 1
    )

    row0 = np.clip(row0, 0, tiles - 1)
    col0 = np.clip(col0, 0, tiles - 1)

    row1 = np.minimum(row0 + 1, tiles - 1)
    col1 = np.minimum(col0 + 1, tiles - 1)

    # Calculate interpolation weights
    row_distance = row_centers[row1] - row_centers[row0]
    col_distance = col_centers[col1] - col_centers[col0]

    row_distance[row_distance == 0] = 1
    col_distance[col_distance == 0] = 1

    wr = np.clip((np.arange(height) - row_centers[row0]) / row_distance,0,1)
    wc = np.clip((np.arange(width) - col_centers[col0]) / col_distance,0,1)

    values = image
    top_left = tables[row0[:, None], col0[None, :], values]
    top_right = tables[row0[:, None], col1[None, :], values]

    bottom_left = tables[row1[:, None], col0[None, :], values]
    bottom_right = tables[row1[:, None], col1[None, :], values]

    # Bilinear interpolation
    top = (top_left * (1 - wc[None, :])+ top_right * wc[None, :])
    bottom = (bottom_left * (1 - wc[None, :])+ bottom_right * wc[None, :])
    output = (top * (1 - wr[:, None])+ bottom * wr[:, None])
    return to_uint8(output)


def enhance_hematoxylin(image, method=ENHANCEMENT_METHOD):

    if method == "clahe":
        return clahe(image)

    elif method == "stretch":
        return contrast_stretch(image)

    elif method == "equalization":
        return equalize_histogram(image)

    elif method == "none":
        return image.copy()

    else:
        raise ValueError(f"Unknown enhancement method: {method}")
