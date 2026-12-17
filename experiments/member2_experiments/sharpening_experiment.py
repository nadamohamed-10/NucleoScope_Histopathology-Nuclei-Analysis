from pathlib import Path
import csv
import sys
import time

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage1_preprocessing.io_utils import load_grayscale, save_image
from src.stage2_filtering.sharpening import laplacian_sharpen, unsharp_mask


def calculate_metrics(filtered, original):
    difference = filtered.astype(np.float64) - original.astype(np.float64)
    return {
        "mean_intensity": float(np.mean(filtered)),
        "standard_deviation": float(np.std(filtered)),
        "variance": float(np.var(filtered)),
        "mad": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "minimum": int(np.min(filtered)),
        "maximum": int(np.max(filtered)),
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
    if (
        not isinstance(original, np.ndarray)
        or original.ndim != 2
        or original.shape[0] == 0
        or original.shape[1] == 0
    ):
        raise ValueError("Loaded image must be a non-empty 2D NumPy array")

    output_directory = (
        PROJECT_ROOT / "results" / "member2" / "sharpened" / "pilot"
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    csv_path = output_directory / "sharpening_metrics.csv"
    rows = []

    configurations = []
    for alpha in (0.5, 1.0, 1.5):
        configurations.append(
            (
                "laplacian",
                f"alpha{alpha:.1f}",
                alpha,
                "",
                "",
                "",
                lambda alpha=alpha: laplacian_sharpen(original, alpha=alpha),
            )
        )
    for amount in (0.5, 1.0, 1.5):
        configurations.append(
            (
                "unsharp",
                f"size5_sigma1.0_amount{amount:.1f}",
                "",
                5,
                1.0,
                amount,
                lambda amount=amount: unsharp_mask(
                    original, size=5, sigma=1.0, amount=amount
                ),
            )
        )

    for (
        method,
        parameters,
        alpha,
        size,
        sigma,
        amount,
        apply_sharpening,
    ) in configurations:
        start_time = time.perf_counter()
        sharpened = apply_sharpening()
        elapsed = time.perf_counter() - start_time

        if (
            not isinstance(sharpened, np.ndarray)
            or sharpened.shape != original.shape
        ):
            raise ValueError(
                f"{method} ({parameters}) output shape must match "
                f"the original image shape {original.shape}"
            )

        sharpened_uint8 = np.clip(np.rint(sharpened), 0, 255).astype(np.uint8)
        output_path = output_directory / (
            f"{input_path.stem}_{method}_{parameters}.png"
        )
        save_image(sharpened_uint8, output_path)

        metrics = calculate_metrics(sharpened_uint8, original)
        rows.append(
            {
                "input_image": input_path.name,
                "method": method,
                "alpha": alpha,
                "size": size,
                "sigma": sigma,
                "amount": amount,
                "execution_seconds": elapsed,
                **metrics,
                "output_image": str(output_path),
            }
        )
        print(f"Configuration: {method} {parameters}")
        print(f"Execution time: {elapsed:.6f} seconds")
        print(f"Output image: {output_path}")

    fieldnames = [
        "input_image",
        "method",
        "alpha",
        "size",
        "sigma",
        "amount",
        "execution_seconds",
        "mean_intensity",
        "standard_deviation",
        "variance",
        "mad",
        "rmse",
        "minimum",
        "maximum",
        "output_image",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Metrics CSV: {csv_path}")


if __name__ == "__main__":
    main()
