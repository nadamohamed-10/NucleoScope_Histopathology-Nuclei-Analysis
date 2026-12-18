"""Exact classical 2D Euclidean Distance Transform (EDT) in pure NumPy."""

import numpy as np


def _validate_binary_mask(binary_mask):
    if not isinstance(binary_mask, np.ndarray):
        raise ValueError("binary_mask must be a NumPy array")
    if binary_mask.ndim != 2:
        raise ValueError("binary_mask must be a 2D array")
    if binary_mask.shape[0] == 0 or binary_mask.shape[1] == 0:
        raise ValueError("binary_mask dimensions must be positive")
    if np.iscomplexobj(binary_mask):
        raise ValueError("binary_mask must contain real values")
    if binary_mask.dtype == np.bool_:
        return binary_mask
    if not np.issubdtype(binary_mask.dtype, np.number):
        raise ValueError("binary_mask must be Boolean or numeric")
    if not np.all(np.isfinite(binary_mask)):
        raise ValueError("binary_mask must contain finite values")
    return binary_mask > 0


def squared_euclidean_distance_transform(binary_mask, pad_border=False):
    """Compute exact squared 2D Euclidean distance to the nearest background pixel.

    Implements a separable two-pass exact transform (Meijster et al., 2000):
    1. Exact 1D vertical distance pass along columns (top-down + bottom-up).
    2. Exact 1D horizontal lower-envelope minimization across rows with
       provable early termination once ``dx^2 >= max(best_sq)``.

    Parameters
    ----------
    binary_mask : numpy.ndarray
        2D Boolean or numeric foreground mask (non-zero = foreground,
        zero = background).
    pad_border : bool, optional
        If ``True``, treat pixels outside the image boundary as background.
        If ``False`` (default) and ``binary_mask`` contains no background
        pixels at all, falls back to ``pad_border=True`` so distances remain
        finite and well-defined.

    Returns
    -------
    numpy.ndarray
        ``float64`` 2D array of exact squared Euclidean distances.
    """
    fg = _validate_binary_mask(binary_mask)
    if not isinstance(pad_border, (bool, np.bool_)):
        raise ValueError("pad_border must be a boolean")

    height, width = fg.shape
    if not np.any(fg):
        return np.zeros((height, width), dtype=np.float64)

    use_border = bool(pad_border) or bool(np.all(fg))
    if use_border:
        working = np.pad(fg, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    else:
        working = fg

    work_h, work_w = working.shape
    inf_dist = work_h + work_w + 1

    # Pass 1: exact 1D vertical distance to nearest background pixel in column.
    dist_y = np.where(working, inf_dist, 0).astype(np.int64)
    for row in range(1, work_h):
        np.minimum(dist_y[row], dist_y[row - 1] + 1, out=dist_y[row])
    for row in range(work_h - 2, -1, -1):
        np.minimum(dist_y[row], dist_y[row + 1] + 1, out=dist_y[row])

    g_sq = dist_y * dist_y
    best_sq = g_sq.copy()

    # Pass 2: exact 1D horizontal minimization D^2(y, x) = min_u ((x - u)^2 + g_sq(y, u)).
    for dx in range(1, work_w):
        dx_sq = dx * dx
        if dx_sq >= int(np.max(best_sq)):
            break
        np.minimum(best_sq[:, dx:], g_sq[:, :-dx] + dx_sq, out=best_sq[:, dx:])
        np.minimum(best_sq[:, :-dx], g_sq[:, dx:] + dx_sq, out=best_sq[:, :-dx])

    if use_border:
        best_sq = best_sq[1:-1, 1:-1]

    return best_sq.astype(np.float64)


def euclidean_distance_transform(binary_mask, pad_border=False):
    """Compute exact 2D Euclidean distance to the nearest background pixel.

    Parameters
    ----------
    binary_mask : numpy.ndarray
        2D Boolean or numeric foreground mask.
    pad_border : bool, optional
        If ``True``, treat out-of-bounds image borders as background.

    Returns
    -------
    numpy.ndarray
        ``float64`` 2D array of exact Euclidean distances (``0.0`` on
        background pixels, positive on foreground pixels).
    """
    sq_dist = squared_euclidean_distance_transform(
        binary_mask, pad_border=pad_border
    )
    return np.sqrt(sq_dist)
