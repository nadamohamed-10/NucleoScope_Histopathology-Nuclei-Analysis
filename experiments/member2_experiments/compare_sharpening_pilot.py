from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIRECTORY = (
    PROJECT_ROOT / "results" / "stage1_preprocessing" / "enhanced"
)
OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "results" / "member2" / "sharpened" / "pilot"
)
IMAGE_STEM = "TCGA-18-5592-01Z-00-DX1"
ORIGINAL_PATH = INPUT_DIRECTORY / f"{IMAGE_STEM}.png"

SHARPENED_IMAGES = (
    ("Laplacian | alpha=0.5", f"{IMAGE_STEM}_laplacian_alpha0.5.png"),
    ("Laplacian | alpha=1.0", f"{IMAGE_STEM}_laplacian_alpha1.0.png"),
    ("Laplacian | alpha=1.5", f"{IMAGE_STEM}_laplacian_alpha1.5.png"),
    (
        "Unsharp | size=5, sigma=1.0, amount=0.5",
        f"{IMAGE_STEM}_unsharp_size5_sigma1.0_amount0.5.png",
    ),
    (
        "Unsharp | size=5, sigma=1.0, amount=1.0",
        f"{IMAGE_STEM}_unsharp_size5_sigma1.0_amount1.0.png",
    ),
    (
        "Unsharp | size=5, sigma=1.0, amount=1.5",
        f"{IMAGE_STEM}_unsharp_size5_sigma1.0_amount1.5.png",
    ),
)


def load_grayscale(path):
    with Image.open(path) as image:
        return np.array(image.convert("L"))


def central_crop(image, crop_size=300):
    height, width = image.shape
    crop_height = min(crop_size, height)
    crop_width = min(crop_size, width)
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2
    return image[top : top + crop_height, left : left + crop_width]


def main():
    images = [("Original", load_grayscale(ORIGINAL_PATH))]
    for label, filename in SHARPENED_IMAGES:
        images.append((label, load_grayscale(OUTPUT_DIRECTORY / filename)))

    original_shape = images[0][1].shape
    for label, image in images[1:]:
        if image.shape != original_shape:
            raise ValueError(
                f"{label} image has shape {image.shape}; "
                f"expected {original_shape}"
            )

    figure, axes = plt.subplots(
        len(images),
        2,
        figsize=(12, 4 * len(images)),
        squeeze=False,
    )
    for row, (label, image) in enumerate(images):
        axes[row, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_title(f"{label} - full image")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(
            central_crop(image),
            cmap="gray",
            vmin=0,
            vmax=255,
        )
        axes[row, 1].set_title(f"{label} - central crop")
        axes[row, 1].axis("off")

    figure.tight_layout()
    output_path = OUTPUT_DIRECTORY / "sharpening_visual_comparison.png"
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)
    print(f"Comparison figure saved to: {output_path}")


if __name__ == "__main__":
    main()
