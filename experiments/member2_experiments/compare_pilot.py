from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIRECTORY = PROJECT_ROOT / "results" / "member2" / "filtered" / "pilot"

INPUTS = (
    (
        "Original",
        PROJECT_ROOT
        / "results"
        / "stage1_preprocessing"
        / "enhanced"
        / "TCGA-18-5592-01Z-00-DX1.png",
    ),
    (
        "Gaussian",
        PILOT_DIRECTORY
        / "TCGA-18-5592-01Z-00-DX1_gaussian_size3_sigma1.0.png",
    ),
    (
        "Median",
        PILOT_DIRECTORY
        / "TCGA-18-5592-01Z-00-DX1_median_size3.png",
    ),
)


def load_grayscale(path):
    with Image.open(path) as image:
        return np.array(image.convert("L"))


def calculate_metrics(image, original=None):
    metrics = {
        "mean_intensity": float(np.mean(image)),
        "standard_deviation": float(np.std(image)),
        "variance": float(np.var(image)),
        "minimum": int(np.min(image)),
        "maximum": int(np.max(image)),
        "mean_absolute_difference": "",
        "root_mean_squared_difference": "",
    }

    if original is not None:
        difference = image.astype(np.float64) - original.astype(np.float64)
        metrics["mean_absolute_difference"] = float(np.mean(np.abs(difference)))
        metrics["root_mean_squared_difference"] = float(
            np.sqrt(np.mean(difference ** 2))
        )

    return metrics


def main():
    images = [(label, path, load_grayscale(path)) for label, path in INPUTS]
    original = images[0][2]
    if any(image.shape != original.shape for _, _, image in images[1:]):
        shapes = ", ".join(f"{label}: {image.shape}" for label, _, image in images)
        raise ValueError(f"Input images must have identical shapes ({shapes})")

    results = []
    for label, _, image in images:
        reference = None if label == "Original" else original
        metrics = calculate_metrics(image, reference)
        results.append((label, metrics))
        print(f"{label} metrics:")
        for name, value in metrics.items():
            print(f"  {name}: {value}")

    figure_path = PILOT_DIRECTORY / "pilot_comparison.png"
    csv_path = PILOT_DIRECTORY / "pilot_metrics.csv"
    PILOT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, (label, _, image) in zip(axes, images):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(label)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(figure_path, bbox_inches="tight")
    plt.close(figure)

    fieldnames = [
        "image",
        "mean_intensity",
        "standard_deviation",
        "variance",
        "minimum",
        "maximum",
        "mean_absolute_difference",
        "root_mean_squared_difference",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for label, metrics in results:
            writer.writerow({"image": label, **metrics})

    print(f"Comparison figure: {figure_path}")
    print(f"Metrics CSV: {csv_path}")


if __name__ == "__main__":
    main()
