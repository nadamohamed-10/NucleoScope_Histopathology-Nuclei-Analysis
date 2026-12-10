import numpy as np
from .stain_separation import (
    FIXED_STAIN_MATRIX,
    rgb_to_od,
    deconvolve,
    create_tissue_mask
)

from .color_processing import to_uint8

def percentile(values, q):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise ValueError("Cannot calculate percentile of empty values.")

    if not (0 <= q <= 100):
        raise ValueError("Percentile must be between 0 and 100.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Values contain invalid numbers.")

    values = np.sort(values.ravel())
    position = (q / 100.0) * (len(values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return (
        values[lower] * (1 - weight) +
        values[upper] * weight
    )


def stain_maximum(channel, tissue_mask=None):
    channel = np.asarray(channel, dtype=np.float64)
    if channel.ndim != 2:
        raise ValueError("Expected a 2D stain channel.")

    if not np.all(np.isfinite(channel)):
        raise ValueError("Stain channel contains invalid values.")

    channel = np.clip(channel, 0, None)
    if tissue_mask is not None:
        tissue_mask = np.asarray(tissue_mask, dtype=bool)

        if tissue_mask.shape != channel.shape:
            raise ValueError("Tissue mask and channel dimensions must match.")

        values = channel[tissue_mask]
    else:
        values = channel.ravel()

    if values.size == 0:
        raise ValueError("No pixels available for stain maximum.")

    return percentile(values, 99)


def normalize_fixed(
    target_image,
    reference_image,
    stain_matrix=FIXED_STAIN_MATRIX,
    tissue_threshold=200
):

    # Separate target and reference stains
    target_h, target_e = deconvolve(target_image, stain_matrix)
    reference_h, reference_e = deconvolve(reference_image, stain_matrix)

    #Create tissue masks
    target_mask = create_tissue_mask(
        target_image,
        threshold=tissue_threshold
    )

    reference_mask = create_tissue_mask(
        reference_image,
        threshold=tissue_threshold
    )

    #Calculate stain maxima
    target_h_max = stain_maximum(target_h, target_mask)
    target_e_max = stain_maximum(target_e, target_mask)

    reference_h_max = stain_maximum(reference_h, reference_mask)
    reference_e_max = stain_maximum(reference_e, reference_mask)

    if min(
        target_h_max,
        target_e_max,
        reference_h_max,
        reference_e_max
    ) <= 0:
        raise ValueError("Stain maxima must be positive.")

    # Calculate scaling factors
    h_scale = reference_h_max / target_h_max
    e_scale = reference_e_max / target_e_max

    #Preserve the original concentrations
    original = np.stack(
        [target_h, target_e],
        axis=2
    )

    # Use nonnegative concentrations consistently
    nonnegative = np.clip(original, 0, None)
    scaled = nonnegative * np.array(
        [h_scale, e_scale],
        dtype=np.float64
    )

    #Preserve the target's residual OD.
    target_od = rgb_to_od(target_image)
    reconstructed_stains = nonnegative @ stain_matrix.T
    residual = target_od - reconstructed_stains

    #Reconstruct normalized OD
    normalized_od = scaled @ stain_matrix.T + residual

    #Convert back to RGB
    normalized_rgb = to_uint8(
        255.0 * np.exp(-normalized_od)
    )
    return normalized_rgb, h_scale, e_scale
