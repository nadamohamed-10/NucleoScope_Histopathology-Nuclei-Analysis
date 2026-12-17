from pathlib import Path
import sys
import time

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage1_preprocessing.io_utils import load_grayscale, save_image
from src.stage2_filtering.filtering import gaussian_filter, median_filter


def main():
    input_directory = (
        PROJECT_ROOT / "results" / "stage1_preprocessing" / "enhanced"
    )
    image_paths = sorted(input_directory.glob("*.png"))
    print(f"PNG images discovered: {len(image_paths)}")
    if not image_paths:
        raise FileNotFoundError(f"No PNG images found in {input_directory}")

    input_path = image_paths[0]
    image = load_grayscale(input_path)
    if not isinstance(image, np.ndarray) or image.ndim != 2:
        raise ValueError("Loaded image must be a two-dimensional NumPy array")
    output_directory = PROJECT_ROOT / "results" / "member2" / "filtered" / "pilot"
    output_directory.mkdir(parents=True, exist_ok=True)

    filters = (
        (
            "gaussian",
            "size3_sigma1.0",
            lambda: gaussian_filter(image, size=3, sigma=1.0),
        ),
        ("median", "size3", lambda: median_filter(image, size=3)),
    )

    print(f"Input image: {input_path.name}")
    print(f"Input shape: {image.shape}; dtype: {image.dtype}")

    for filter_name, parameters, apply_filter in filters:
        start_time = time.perf_counter()
        filtered = apply_filter()
        elapsed = time.perf_counter() - start_time

        output_path = output_directory / (
            f"{input_path.stem}_{filter_name}_{parameters}.png"
        )
        save_array = np.clip(np.rint(filtered), 0, 255).astype(np.uint8)
        save_image(save_array, output_path)

        print(f"{filter_name} output shape: {filtered.shape}; dtype: {filtered.dtype}")
        print(
            f"{filter_name} range before saving: "
            f"min={np.min(filtered)}, max={np.max(filtered)}"
        )
        print(f"{filter_name} output path: {output_path}")
        print(f"{filter_name} execution time: {elapsed:.6f} seconds")


if __name__ == "__main__":
    main()
