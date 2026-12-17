"""Reusable in-memory orchestration for Stage 3 segmentation."""

import numpy as np

from .connected_components import connected_components
from .feature_extraction import extract_features
from .morphology import closing, fill_holes, opening, structuring_element
from .thresholding import (
    adaptive_threshold,
    global_threshold,
    otsu_threshold,
    otsu_threshold_value,
)


def segment_image(
    image,
    threshold_method="otsu",
    foreground="bright",
    threshold_value=128.0,
    adaptive_window=31,
    adaptive_offset=8.0,
    morphology="fill_holes",
    connectivity=8,
    hole_connectivity=4,
    structuring_shape="square",
    structuring_size=3,
):
    """Threshold, clean, label, and measure one 2D grayscale image.

    The returned raw mask is kept unchanged alongside the cleaned mask.
    Connected components label connected foreground only; they do not split
    touching nuclei.
    """
    if threshold_method == "global":
        raw_mask = global_threshold(
            image, threshold=threshold_value, foreground=foreground
        )
        selected_threshold = float(threshold_value)
    elif threshold_method == "otsu":
        selected_threshold = otsu_threshold_value(image)
        raw_mask = otsu_threshold(image, foreground=foreground)
    elif threshold_method == "adaptive":
        selected_threshold = None
        raw_mask = adaptive_threshold(
            image,
            window_size=adaptive_window,
            foreground=foreground,
            offset=adaptive_offset,
        )
    else:
        raise ValueError("threshold_method must be global, otsu, or adaptive")

    if morphology == "none":
        cleaned_mask = raw_mask.copy()
    elif morphology == "fill_holes":
        cleaned_mask = fill_holes(raw_mask, connectivity=hole_connectivity)
    elif morphology in ("opening", "closing", "opening_closing"):
        element = structuring_element(structuring_shape, structuring_size)
        if morphology == "opening":
            cleaned_mask = opening(raw_mask, element)
        elif morphology == "closing":
            cleaned_mask = closing(raw_mask, element)
        else:
            cleaned_mask = closing(opening(raw_mask, element), element)
    else:
        raise ValueError(
            "morphology must be none, fill_holes, opening, closing, "
            "or opening_closing"
        )

    labels, component_count = connected_components(
        cleaned_mask, connectivity=connectivity
    )
    return {
        "raw_mask": raw_mask,
        "cleaned_mask": cleaned_mask,
        "labels": labels,
        "component_count": component_count,
        "threshold_value": selected_threshold,
        "features": extract_features(labels),
    }
