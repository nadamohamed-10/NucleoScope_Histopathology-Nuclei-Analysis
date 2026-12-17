from pathlib import Path
import csv
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage1_preprocessing.io_utils import load_grayscale
from src.stage2_filtering.texture_analysis import (
    calculate_contrast,
    calculate_correlation,
    calculate_energy,
    calculate_glcm,
    calculate_homogeneity,
    quantize_image,
)


IMAGE_NAMES = (
    "TCGA-21-5784-01Z-00-DX1",
    "TCGA-21-5786-01Z-00-DX1",
    "TCGA-38-6178-01Z-00-DX1",
)
METHODS = (
    ("Original", None),
    ("Median 3x3", "median"),
    ("Gaussian 3x3 sigma=0.8", "gaussian"),
)
ANGLES = (0, 45, 90, 135)
LEVELS = 16
DISTANCE = 1


def image_path_for(image_name, method):
    if method is None:
        return (
            PROJECT_ROOT
            / "results"
            / "stage1_preprocessing"
            / "enhanced"
            / f"{image_name}.png"
        )

    validation_directory = (
        PROJECT_ROOT / "results" / "member2" / "filtered" / "validation"
    )
    if method == "median":
        filename = f"{image_name}_median_size3.png"
    else:
        filename = f"{image_name}_gaussian_size3_sigma0.8.png"
    return validation_directory / filename


def main():
    detailed_rows = []
    summary_rows = []

    for image_name in IMAGE_NAMES:
        for method_name, method_key in METHODS:
            input_path = image_path_for(image_name, method_key)
            image = load_grayscale(input_path)
            if (
                not isinstance(image, np.ndarray)
                or image.ndim != 2
                or image.shape[0] == 0
                or image.shape[1] == 0
            ):
                raise ValueError(
                    f"{input_path} must contain a non-empty 2D grayscale image"
                )

            quantized = quantize_image(image, levels=LEVELS)
            feature_values = {
                "Contrast": [],
                "Homogeneity": [],
                "Energy": [],
                "Correlation": [],
            }

            for angle in ANGLES:
                glcm = calculate_glcm(
                    quantized,
                    levels=LEVELS,
                    distance=DISTANCE,
                    angle=angle,
                    symmetric=True,
                    normed=True,
                )
                features = {
                    "Contrast": calculate_contrast(glcm),
                    "Homogeneity": calculate_homogeneity(glcm),
                    "Energy": calculate_energy(glcm),
                    "Correlation": calculate_correlation(glcm),
                }
                detailed_rows.append(
                    {
                        "Image_Name": image_name,
                        "Method": method_name,
                        "Angle": angle,
                        **features,
                    }
                )
                for feature_name, value in features.items():
                    feature_values[feature_name].append(value)

            summary_rows.append(
                {
                    "Image_Name": image_name,
                    "Method": method_name,
                    **{
                        feature_name: float(np.mean(values))
                        for feature_name, values in feature_values.items()
                    },
                }
            )

    output_directory = PROJECT_ROOT / "results" / "member2" / "texture"
    output_directory.mkdir(parents=True, exist_ok=True)
    detailed_path = output_directory / "texture_features_detailed.csv"
    summary_path = output_directory / "texture_features_summary.csv"

    detailed_fields = [
        "Image_Name",
        "Method",
        "Angle",
        "Contrast",
        "Homogeneity",
        "Energy",
        "Correlation",
    ]
    with detailed_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=detailed_fields)
        writer.writeheader()
        writer.writerows(detailed_rows)

    summary_fields = [
        "Image_Name",
        "Method",
        "Contrast",
        "Homogeneity",
        "Energy",
        "Correlation",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Detailed texture metrics: {detailed_path}")
    print(f"Four-angle summary metrics: {summary_path}")


if __name__ == "__main__":
    main()
