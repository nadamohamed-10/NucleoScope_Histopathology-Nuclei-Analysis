from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "member2"
    / "filtered"
    / "parameter_experiment"
)
ORIGINAL_PATH = (
    PROJECT_ROOT
    / "results"
    / "stage1_preprocessing"
    / "enhanced"
    / "TCGA-18-5592-01Z-00-DX1.png"
)


def load_grayscale(path):
    with Image.open(path) as image:
        return np.array(image.convert("L"))


def central_crop(image, crop_size=300):
    height, width = image.shape
    if height < crop_size or width < crop_size:
        raise ValueError(
            f"Image dimensions {image.shape} are too small for a "
            f"{crop_size}x{crop_size} central crop"
        )

    top = (height - crop_size) // 2
    left = (width - crop_size) // 2
    return image[top : top + crop_size, left : left + crop_size]


def main():
    images = [("Original", load_grayscale(ORIGINAL_PATH))]

    for size in (3, 5, 7):
        for sigma in (0.8, 1.0, 1.5):
            sigma_label = f"{sigma:.1f}"
            filename = (
                f"TCGA-18-5592-01Z-00-DX1_gaussian_"
                f"size{size}_sigma{sigma_label}.png"
            )
            images.append(
                (
                    f"Gaussian | kernel size={size}, sigma={sigma_label}",
                    load_grayscale(EXPERIMENT_DIRECTORY / filename),
                )
            )

    for size in (3, 5, 7):
        filename = f"TCGA-18-5592-01Z-00-DX1_median_size{size}.png"
        images.append(
            (
                f"Median | kernel size={size}",
                load_grayscale(EXPERIMENT_DIRECTORY / filename),
            )
        )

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
            central_crop(image, crop_size=300),
            cmap="gray",
            vmin=0,
            vmax=255,
        )
        axes[row, 1].set_title(f"{label} - central 300x300 crop")
        axes[row, 1].axis("off")

    figure.tight_layout()
    output_path = EXPERIMENT_DIRECTORY / "parameter_visual_comparison.png"
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)
    print(f"Comparison figure saved to: {output_path}")


if __name__ == "__main__":
    main()
