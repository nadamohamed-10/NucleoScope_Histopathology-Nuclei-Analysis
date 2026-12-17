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
        "minimum": float(np.min(filtered)),
        "maximum": float(np.max(filtered)),
        "mad": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
    }


def main():
    input_directory = (
        PROJECT_ROOT / "results" / "stage1_preprocessing" / "enhanced"
    )
    image_paths = sorted(input_directory.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No PNG images found in {input_directory}")

    input_path = image_paths[0]
    original = load_grayscale(input_path)
    if not isinstance(original, np.ndarray) or original.ndim != 2:
        raise ValueError("Loaded image must be a two-dimensional NumPy array")

    output_directory = (
        PROJECT_ROOT
        / "results"
        / "member2"
        / "filtered"
        / "parameter_experiment"
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    csv_path = output_directory / "parameter_metrics.csv"
    rows = []

    configurations = []
    for size in (3, 5, 7):
        for sigma in (0.8, 1.0, 1.5):
            configurations.append(
                (
                    "gaussian",
                    f"size{size}_sigma{sigma}",
                    size,
                    sigma,
                    lambda size=size, sigma=sigma: gaussian_filter(
                        original, size=size, sigma=sigma
                    ),
                )
            )
    for size in (3, 5, 7):
        configurations.append(
            (
                "median",
                f"size{size}",
                size,
                "",
                lambda size=size: median_filter(original, size=size),
            )
        )

    for filter_name, parameters, size, sigma, apply_filter in configurations:
        start_time = time.perf_counter()
        filtered = apply_filter()
        elapsed = time.perf_counter() - start_time

        if not isinstance(filtered, np.ndarray) or filtered.shape != original.shape:
            raise ValueError(
                f"{filter_name} ({parameters}) output shape must match "
                f"the original image shape {original.shape}"
            )

        output_path = output_directory / (
            f"{input_path.stem}_{filter_name}_{parameters}.png"
        )
        filtered_uint8 = np.clip(np.rint(filtered), 0, 255).astype(np.uint8)
        save_image(filtered_uint8, output_path)

        metrics = calculate_metrics(filtered_uint8, original)
        row = {
            "input_image": input_path.name,
            "filter": filter_name,
            "size": size,
            "sigma": sigma,
            "execution_seconds": elapsed,
            **metrics,
            "output_image": str(output_path),
        }
        rows.append(row)

        print(f"Configuration: {filter_name} {parameters}")
        print(f"Execution time: {elapsed:.6f} seconds")
        print(f"Image output: {output_path}")

    fieldnames = [
        "input_image",
        "filter",
        "size",
        "sigma",
        "execution_seconds",
        "mean_intensity",
        "standard_deviation",
        "variance",
        "minimum",
        "maximum",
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
