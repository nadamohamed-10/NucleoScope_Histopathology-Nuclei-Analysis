from pathlib import Path
import csv
import sys
import time

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage1_preprocessing.io_utils import load_grayscale, save_image
from src.stage2_filtering.filtering import gaussian_filter, median_filter


def calculate_metrics(filtered, original):
    difference = filtered.astype(np.float64) - original.astype(np.float64)
    return {
        "mean_intensity": float(np.mean(filtered)),
        "standard_deviation": float(np.std(filtered)),
        "variance": float(np.var(filtered)),
        "mad": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
    }


def main():
    input_directory = (
        PROJECT_ROOT / "results" / "stage1_preprocessing" / "enhanced"
    )
    image_paths = sorted(input_directory.glob("*.png"))
    selected_paths = image_paths[1:4]
    if len(selected_paths) != 3:
        raise FileNotFoundError(
            "Expected at least four PNG images to select the three after "
            f"the pilot image; found {len(image_paths)}"
        )

    output_directory = (
        PROJECT_ROOT / "results" / "member2" / "filtered" / "validation"
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    csv_path = output_directory / "validation_metrics.csv"

    print("Selected input images:")
    for path in selected_paths:
        print(f"  {path.name}")

    configurations = (
        (
            "median",
            "size3",
            lambda image: median_filter(image, size=3),
        ),
        (
            "gaussian",
            "size3_sigma0.8",
            lambda image: gaussian_filter(image, size=3, sigma=0.8),
        ),
    )
    rows = []

    for input_path in selected_paths:
        original = load_grayscale(input_path)
        if (
            not isinstance(original, np.ndarray)
            or original.ndim != 2
            or original.shape[0] == 0
            or original.shape[1] == 0
        ):
            raise ValueError(
                f"Input {input_path.name} must be a non-empty 2D NumPy array"
            )

        for filter_name, parameters, apply_filter in configurations:
            start_time = time.perf_counter()
            filtered = apply_filter(original)
            elapsed = time.perf_counter() - start_time

            if (
                not isinstance(filtered, np.ndarray)
                or filtered.shape != original.shape
            ):
                raise ValueError(
                    f"{filter_name} ({parameters}) output shape "
                    f"{getattr(filtered, 'shape', None)} does not match "
                    f"input shape {original.shape} for {input_path.name}"
                )

            filtered_uint8 = np.clip(np.rint(filtered), 0, 255).astype(np.uint8)
            output_path = output_directory / (
                f"{input_path.stem}_{filter_name}_{parameters}.png"
            )
            save_image(filtered_uint8, output_path)

            metrics = calculate_metrics(filtered_uint8, original)
            rows.append(
                {
                    "input_image": input_path.name,
                    "filter": filter_name,
                    "parameters": parameters,
                    "execution_seconds": elapsed,
                    **metrics,
                    "output_image": str(output_path),
                }
            )
            print(f"{filter_name} output: {output_path}")

    fieldnames = [
        "input_image",
        "filter",
        "parameters",
        "execution_seconds",
        "mean_intensity",
        "standard_deviation",
        "variance",
        "mad",
        "rmse",
        "output_image",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Metrics CSV: {csv_path}")


if __name__ == "__main__":
    main()
