import numpy as np
from .config import (REFERENCE_IMAGE_NAME, TISSUE_THRESHOLD, ENHANCEMENT_METHOD, IMAGE_DIR)
from .io_utils import load_image
from .stain_separation import (deconvolve, create_tissue_mask)
from .stain_normalization import (normalize_fixed, stain_maximum)
from .Enhancement import (channel_to_uint8, enhance_hematoxylin)

def load_reference_image():
    reference_path = IMAGE_DIR / REFERENCE_IMAGE_NAME
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Reference image not found: {reference_path}"
        )
    return load_image(reference_path)


def calculate_reference_h_maximum(reference_image):
    reference_mask = create_tissue_mask(
        reference_image,
        threshold=TISSUE_THRESHOLD
    )

    reference_h, reference_e = deconvolve(reference_image)
    return stain_maximum(reference_h, reference_mask)


def preprocess_image(image, reference_image, reference_h_maximum):
    normalized_rgb, h_scale, e_scale = normalize_fixed(
        image,
        reference_image,
        tissue_threshold=TISSUE_THRESHOLD
    )

    hematoxylin, eosin = deconvolve(normalized_rgb)
    hematoxylin_uint8 = channel_to_uint8(
        hematoxylin,
        reference_h_maximum
    )
    enhanced_hematoxylin = enhance_hematoxylin(
        hematoxylin_uint8,
        method=ENHANCEMENT_METHOD
    )

    if normalized_rgb.dtype != np.uint8:
        raise TypeError("Normalized RGB must be uint8.")

    if hematoxylin.shape != image.shape[:2]:
        raise ValueError("Invalid Hematoxylin dimensions.")

    if eosin.shape != image.shape[:2]:
        raise ValueError("Invalid Eosin dimensions.")

    if hematoxylin_uint8.dtype != np.uint8:
        raise TypeError("Hematoxylin image must be uint8.")

    if enhanced_hematoxylin.dtype != np.uint8:
        raise TypeError("Enhanced image must be uint8.")

    return {
        "normalized_rgb": normalized_rgb,
        "hematoxylin": hematoxylin,
        "eosin": eosin,
        "hematoxylin_uint8": hematoxylin_uint8,
        "enhanced_hematoxylin": enhanced_hematoxylin,
        "h_scale": h_scale,
        "e_scale": e_scale
    }
