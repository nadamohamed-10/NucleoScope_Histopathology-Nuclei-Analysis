"""Screen Stage 3 choices, compare filters, or process all Stage 1 images."""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage1_preprocessing.color_processing import to_grayscale, to_uint8
from src.stage1_preprocessing.stain_normalization import stain_maximum
from src.stage1_preprocessing.stain_separation import create_tissue_mask
from src.stage2_filtering.filtering import gaussian_filter, median_filter
from src.stage3_segmentation.connected_components import connected_components
from src.stage3_segmentation.morphology import (
    fill_holes,
    opening,
    structuring_element,
)
from src.stage3_segmentation.pipeline import segment_image
from src.stage3_segmentation.thresholding import (
    adaptive_threshold,
    global_threshold,
    otsu_threshold,
    otsu_threshold_value,
)


STAGE1_ROOT = PROJECT_ROOT / "results" / "stage1_preprocessing"
SCREEN_ROOT = PROJECT_ROOT / "results" / "member3" / "screening"
FULL_ROOT = PROJECT_ROOT / "results" / "member3" / "full_dataset"
REPRESENTATIVE_IMAGES = (
    "TCGA-B0-5710-01Z-00-DX1.png",
    "TCGA-KB-A93J-01A-01-TS1.png",
    "TCGA-18-5592-01Z-00-DX1.png",
)
REPRESENTATIONS = ("normalized_rgb_gray", "hematoxylin", "enhanced_hematoxylin")
THRESHOLD_METHODS = ("global", "otsu", "adaptive")
FILTERS = ("none", "gaussian", "median")


def _channel_to_uint8(channel, maximum):
    if not np.isfinite(maximum) or maximum <= 0:
        raise ValueError("reference hematoxylin maximum must be positive")
    if not np.all(np.isfinite(channel)):
        raise ValueError("hematoxylin channel must contain finite values")
    return to_uint8(255.0 * np.clip(channel, 0.0, None) / maximum)


def _read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _read_gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def _load_reference_h_maximum():
    reference_stem = Path("TCGA-18-5592-01Z-00-DX1.png").stem
    rgb = _read_rgb(STAGE1_ROOT / "normalized" / f"{reference_stem}.png")
    with np.load(
        STAGE1_ROOT / "stain_channels" / f"{reference_stem}.npz"
    ) as channels:
        hematoxylin = np.asarray(channels["hematoxylin"], dtype=np.float64)
    tissue_mask = create_tissue_mask(rgb)
    return stain_maximum(hematoxylin, tissue_mask)


def _load_stage1_images():
    image_paths = sorted((STAGE1_ROOT / "normalized").glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No normalized Stage 1 images in {STAGE1_ROOT}")

    reference_h_maximum = _load_reference_h_maximum()
    images = {}
    for path in image_paths:
        enhanced_path = STAGE1_ROOT / "enhanced" / path.name
        channel_path = STAGE1_ROOT / "stain_channels" / f"{path.stem}.npz"
        if not enhanced_path.exists() or not channel_path.exists():
            raise FileNotFoundError(
                f"Missing Stage 1 output for {path.name}: "
                f"{enhanced_path if not enhanced_path.exists() else channel_path}"
            )

        rgb = _read_rgb(path)
        with np.load(channel_path) as channels:
            hematoxylin_float = np.asarray(
                channels["hematoxylin"], dtype=np.float64
            )
        if hematoxylin_float.shape != rgb.shape[:2]:
            raise ValueError(f"Hematoxylin dimensions do not match {path.name}")

        images[path.name] = {
            "normalized_rgb": rgb,
            "normalized_rgb_gray": to_grayscale(rgb),
            "hematoxylin": _channel_to_uint8(
                hematoxylin_float, reference_h_maximum
            ),
            "enhanced_hematoxylin": _read_gray(enhanced_path),
        }
    return images, reference_h_maximum


def _polarity(representation):
    return "dark" if representation == "normalized_rgb_gray" else "bright"


def _threshold(image, method, foreground):
    if method == "global":
        return global_threshold(image, threshold=128, foreground=foreground), 128.0
    if method == "otsu":
        value = otsu_threshold_value(image)
        return otsu_threshold(image, foreground=foreground), value
    if method == "adaptive":
        return (
            adaptive_threshold(
                image, window_size=31, foreground=foreground, offset=8.0
            ),
            "",
        )
    raise ValueError(f"Unknown threshold method: {method}")


def _mask_metrics(mask):
    labels4, count4 = connected_components(mask, connectivity=4)
    labels8, count8 = connected_components(mask, connectivity=8)
    areas = np.bincount(labels8.ravel())[1:]
    return {
        "foreground_fraction": float(np.mean(mask)),
        "components_4": count4,
        "components_8": count8,
        "largest_component_fraction": (
            float(np.max(areas) / mask.size) if areas.size else 0.0
        ),
        "median_component_area_px": (
            float(np.median(areas)) if areas.size else 0.0
        ),
    }


def _write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _save_screening_panels(images, reference_h_maximum):
    rows = []
    selection_rows = []
    for image_name in REPRESENTATIVE_IMAGES:
        if image_name not in images:
            raise FileNotFoundError(
                f"Representative image is absent from Stage 1 outputs: {image_name}"
            )
        image_data = images[image_name]
        rgb = image_data["normalized_rgb"]
        tissue_fraction = float(
            np.mean(create_tissue_mask(rgb))
        )
        h90 = float(np.percentile(image_data["hematoxylin"], 90))
        gray_mean = float(np.mean(image_data["normalized_rgb_gray"]))
        figure, axes = plt.subplots(3, 4, figsize=(16, 11), squeeze=False)
        for row_index, representation in enumerate(REPRESENTATIONS):
            image = image_data[representation]
            foreground = _polarity(representation)
            axes[row_index, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
            axes[row_index, 0].set_title(f"{representation}\n{foreground} foreground")
            for col_index, method in enumerate(THRESHOLD_METHODS, start=1):
                mask, threshold_value = _threshold(image, method, foreground)
                metrics = _mask_metrics(mask)
                rows.append(
                    {
                        "image": image_name,
                        "representation": representation,
                        "filter": "none",
                        "threshold_method": method,
                        "polarity": foreground,
                        "threshold_value": threshold_value,
                        "hematoxylin_mapping_reference_p99": reference_h_maximum,
                        "adaptive_window": 31 if method == "adaptive" else "",
                        "adaptive_offset": 8.0 if method == "adaptive" else "",
                        **metrics,
                    }
                )
                axes[row_index, col_index].imshow(mask, cmap="gray", vmin=0, vmax=1)
                axes[row_index, col_index].set_title(
                    f"{method}; t={threshold_value if threshold_value != '' else 'local'}\n"
                    f"fg={metrics['foreground_fraction']:.3f}, "
                    f"CC8={metrics['components_8']}"
                )
            for axis in axes[row_index]:
                axis.axis("off")

        figure.suptitle(f"Unfiltered representation and threshold screen: {image_name}")
        figure.tight_layout()
        output_path = SCREEN_ROOT / f"{Path(image_name).stem}_threshold_screen.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=120, bbox_inches="tight")
        plt.close(figure)
        selection_rows.append(
            {
                "image": image_name,
                "selection_basis": (
                    "low tissue fraction/background-rich case"
                    if image_name.startswith("TCGA-B0-5710")
                    else "high hematoxylin concentration and crowded nuclei"
                    if image_name.startswith("TCGA-KB-A93J")
                    else "reference image with dense tissue and high nuclei density"
                ),
                "tissue_fraction": tissue_fraction,
                "hematoxylin_uint8_p90": h90,
                "normalized_rgb_gray_mean": gray_mean,
                "hematoxylin_mapping_reference_p99": reference_h_maximum,
                "threshold_panel": output_path.relative_to(PROJECT_ROOT).as_posix(),
            }
        )

    _write_csv(
        SCREEN_ROOT / "threshold_screen_summary.csv",
        rows,
        (
            "image",
            "representation",
            "filter",
            "threshold_method",
            "polarity",
            "threshold_value",
            "hematoxylin_mapping_reference_p99",
            "adaptive_window",
            "adaptive_offset",
            "foreground_fraction",
            "components_4",
            "components_8",
            "largest_component_fraction",
            "median_component_area_px",
        ),
    )
    _write_csv(
        SCREEN_ROOT / "representative_selection.csv",
        selection_rows,
        (
            "image",
            "selection_basis",
            "tissue_fraction",
            "hematoxylin_uint8_p90",
            "normalized_rgb_gray_mean",
            "hematoxylin_mapping_reference_p99",
            "threshold_panel",
        ),
    )
    print(f"Reference-channel mapping maximum: {reference_h_maximum:.8f}")
    print(f"Screened {len(rows)} representation/threshold cases.")
    print(f"Summary: {(SCREEN_ROOT / 'threshold_screen_summary.csv').relative_to(PROJECT_ROOT)}")


def _filter_image(image, filter_name):
    if filter_name == "none":
        return image.copy()
    if filter_name == "gaussian":
        filtered = gaussian_filter(image, size=3, sigma=0.8)
    elif filter_name == "median":
        filtered = median_filter(image, size=3)
    else:
        raise ValueError(f"Unknown filter: {filter_name}")
    return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)


def _run_filter_screen(
    images, representation, threshold_method, reference_h_maximum
):
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation: {representation}")
    if threshold_method not in THRESHOLD_METHODS:
        raise ValueError(f"Unknown threshold method: {threshold_method}")

    rows = []
    for image_name in REPRESENTATIVE_IMAGES:
        image = images[image_name][representation]
        foreground = _polarity(representation)
        figure, axes = plt.subplots(3, 4, figsize=(16, 11), squeeze=False)
        for row_index, filter_name in enumerate(FILTERS):
            filtered = _filter_image(image, filter_name)
            mask, threshold_value = _threshold(
                filtered, threshold_method, foreground
            )
            for morphology_name, candidate in (
                ("raw", mask),
                ("fill_holes", fill_holes(mask, connectivity=4)),
                (
                    "opening_cross_3",
                    opening(mask, element=structuring_element("cross", 3)),
                ),
            ):
                metrics = _mask_metrics(candidate)
                rows.append(
                    {
                        "image": image_name,
                        "representation": representation,
                        "filter": filter_name,
                        "threshold_method": threshold_method,
                        "polarity": foreground,
                        "threshold_value": threshold_value,
                        "morphology": morphology_name,
                        "morphology_element": (
                            "cross_3" if morphology_name == "opening_cross_3" else ""
                        ),
                        "morphology_connectivity": (
                            4 if morphology_name == "fill_holes" else ""
                        ),
                        "hematoxylin_mapping_reference_p99": reference_h_maximum,
                        **metrics,
                    }
                )
                if morphology_name == "raw":
                    axes[row_index, 0].imshow(
                        filtered, cmap="gray", vmin=0, vmax=255
                    )
                    axes[row_index, 0].set_title(f"{filter_name} input")
                    axes[row_index, 1].imshow(
                        candidate, cmap="gray", vmin=0, vmax=1
                    )
                    axes[row_index, 1].set_title(
                        f"raw; fg={metrics['foreground_fraction']:.3f}"
                    )
                elif morphology_name == "fill_holes":
                    axes[row_index, 2].imshow(
                        candidate, cmap="gray", vmin=0, vmax=1
                    )
                    axes[row_index, 2].set_title(
                        f"fill holes; CC8={metrics['components_8']}"
                    )
                else:
                    axes[row_index, 3].imshow(
                        candidate, cmap="gray", vmin=0, vmax=1
                    )
                    axes[row_index, 3].set_title(
                        f"opening cross 3; CC8={metrics['components_8']}"
                    )
            for axis in axes[row_index]:
                axis.axis("off")

        figure.suptitle(
            f"Filter/morphology screen: {image_name} | "
            f"{representation} | {threshold_method} | {foreground} foreground"
        )
        figure.tight_layout()
        output_path = SCREEN_ROOT / f"{Path(image_name).stem}_filter_screen.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=120, bbox_inches="tight")
        plt.close(figure)

    _write_csv(
        SCREEN_ROOT / "filter_morphology_screen_summary.csv",
        rows,
        (
            "image",
            "representation",
            "filter",
            "threshold_method",
            "polarity",
            "threshold_value",
            "morphology",
            "morphology_element",
            "morphology_connectivity",
            "hematoxylin_mapping_reference_p99",
            "foreground_fraction",
            "components_4",
            "components_8",
            "largest_component_fraction",
            "median_component_area_px",
        ),
    )
    print(f"Compared {len(FILTERS)} filters and 3 morphology choices on "
          f"{len(REPRESENTATIVE_IMAGES)} images.")


def _label_visualization(labels):
    label_values = labels.astype(np.uint64, copy=False)
    colors = (label_values * 2654435761 + 2246822519) & 0xFFFFFFFF
    visualization = np.empty((*labels.shape, 3), dtype=np.uint8)
    visualization[:, :, 0] = colors & 0xFF
    visualization[:, :, 1] = (colors >> 8) & 0xFF
    visualization[:, :, 2] = (colors >> 16) & 0xFF
    visualization[labels == 0] = 0
    return visualization


def _save_array_image(array, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _run_full_dataset(
    images,
    representation,
    threshold_method,
    filter_name,
    morphology_name,
    adaptive_window,
    adaptive_offset,
    global_value,
    reference_h_maximum,
):
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation: {representation}")
    if filter_name not in FILTERS:
        raise ValueError(f"Unknown filter: {filter_name}")
    if morphology_name not in ("none", "fill_holes", "opening", "closing"):
        raise ValueError(f"Unknown morphology: {morphology_name}")

    manifest_rows = []
    feature_rows = []
    representative_set = set(REPRESENTATIVE_IMAGES)
    total = len(images)
    for index, (image_name, image_data) in enumerate(images.items(), start=1):
        source = image_data[representation]
        filtered = _filter_image(source, filter_name)
        foreground = _polarity(representation)
        result = segment_image(
            filtered,
            threshold_method=threshold_method,
            foreground=foreground,
            threshold_value=global_value,
            adaptive_window=adaptive_window,
            adaptive_offset=adaptive_offset,
            morphology=morphology_name,
            connectivity=8,
            hole_connectivity=4,
        )
        raw_mask = result["raw_mask"]
        cleaned_mask = result["cleaned_mask"]
        labels = result["labels"]
        component_count = result["component_count"]
        threshold_value = (
            "" if result["threshold_value"] is None else result["threshold_value"]
        )
        _, component_count4 = connected_components(
            cleaned_mask, connectivity=4
        )
        image_stem = Path(image_name).stem
        raw_path = FULL_ROOT / "raw_masks" / f"{image_stem}_raw.png"
        cleaned_path = FULL_ROOT / "masks" / f"{image_stem}_mask.png"
        labels_path = FULL_ROOT / "labels" / f"{image_stem}_labels.npy"
        visualization_path = (
            FULL_ROOT / "label_visualizations" / f"{image_stem}_labels.png"
        )
        _save_array_image((raw_mask.astype(np.uint8) * 255), raw_path)
        _save_array_image((cleaned_mask.astype(np.uint8) * 255), cleaned_path)
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(labels_path, labels)
        _save_array_image(_label_visualization(labels), visualization_path)

        image_features = result["features"]
        for row in image_features:
            feature_rows.append(
                {
                    "source_image": image_name,
                    "representation": representation,
                    "filter": filter_name,
                    "threshold_method": threshold_method,
                    "threshold_value": threshold_value,
                    "polarity": foreground,
                    "morphology": morphology_name,
                    "connectivity": 8,
                    "morphology_element": (
                        "square_3x3"
                        if morphology_name in ("opening", "closing")
                        else ""
                    ),
                    "hole_connectivity": (
                        4 if morphology_name == "fill_holes" else ""
                    ),
                    "hematoxylin_mapping_reference_p99": reference_h_maximum,
                    "adaptive_window": adaptive_window
                    if threshold_method == "adaptive"
                    else "",
                    "adaptive_offset": adaptive_offset
                    if threshold_method == "adaptive"
                    else "",
                    "global_threshold": global_value
                    if threshold_method == "global"
                    else "",
                    **row,
                }
            )

        manifest_rows.append(
            {
                "source_image": image_name,
                "representation": representation,
                "filter": filter_name,
                "threshold_method": threshold_method,
                "threshold_value": threshold_value,
                "polarity": foreground,
                "morphology": morphology_name,
                "morphology_element": (
                    "square_3x3" if morphology_name in ("opening", "closing") else ""
                ),
                "connectivity": 8,
                "hole_connectivity": (
                    4 if morphology_name == "fill_holes" else ""
                ),
                "hematoxylin_mapping_reference_p99": reference_h_maximum,
                "adaptive_window": adaptive_window
                if threshold_method == "adaptive"
                else "",
                "adaptive_offset": adaptive_offset
                if threshold_method == "adaptive"
                else "",
                "global_threshold": global_value
                if threshold_method == "global"
                else "",
                "raw_foreground_fraction": float(raw_mask.mean()),
                "cleaned_foreground_fraction": float(cleaned_mask.mean()),
                "components_4": component_count4,
                "components_8": component_count,
                "raw_mask": raw_path.relative_to(PROJECT_ROOT).as_posix(),
                "mask": cleaned_path.relative_to(PROJECT_ROOT).as_posix(),
                "labels": labels_path.relative_to(PROJECT_ROOT).as_posix(),
                "label_visualization": visualization_path.relative_to(
                    PROJECT_ROOT
                ).as_posix(),
            }
        )

        if image_name in representative_set:
            panel, axes = plt.subplots(1, 4, figsize=(16, 4))
            axes[0].imshow(filtered, cmap="gray", vmin=0, vmax=255)
            axes[0].set_title(f"{representation} / {filter_name}")
            axes[1].imshow(raw_mask, cmap="gray", vmin=0, vmax=1)
            axes[1].set_title("raw threshold")
            axes[2].imshow(cleaned_mask, cmap="gray", vmin=0, vmax=1)
            axes[2].set_title(morphology_name)
            axes[3].imshow(_label_visualization(labels))
            axes[3].set_title(f"8-connected labels: {component_count}")
            for axis in axes:
                axis.axis("off")
            panel.tight_layout()
            diagnostic_path = (
                FULL_ROOT / "diagnostics" / f"{image_stem}_pipeline.png"
            )
            diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
            panel.savefig(diagnostic_path, dpi=120, bbox_inches="tight")
            plt.close(panel)
        print(
            f"[{index}/{total}] {image_name}: "
            f"{component_count} components (8-connectivity)"
        )

    _write_csv(
        FULL_ROOT / "processing_manifest.csv",
        manifest_rows,
        tuple(manifest_rows[0].keys()) if manifest_rows else (),
    )
    _write_csv(
        FULL_ROOT / "features.csv",
        feature_rows,
        (
            "source_image",
            "representation",
            "filter",
            "threshold_method",
            "threshold_value",
            "polarity",
            "morphology",
            "connectivity",
            "morphology_element",
            "hole_connectivity",
            "hematoxylin_mapping_reference_p99",
            "adaptive_window",
            "adaptive_offset",
            "global_threshold",
            "label",
            "area_px",
            "perimeter_px",
            "circularity",
            "equivalent_diameter_px",
            "eccentricity",
            "aspect_ratio",
            "solidity",
        ),
    )
    print(f"Processed {total} Stage 1 images.")
    print(f"Outputs: {FULL_ROOT.relative_to(PROJECT_ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=("screen", "filter", "full"), default="screen"
    )
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="enhanced_hematoxylin")
    parser.add_argument("--threshold", choices=THRESHOLD_METHODS, default="otsu")
    parser.add_argument("--filter", choices=FILTERS, default="none")
    parser.add_argument(
        "--morphology",
        choices=("none", "fill_holes", "opening", "closing"),
        default="fill_holes",
    )
    parser.add_argument("--adaptive-window", type=int, default=31)
    parser.add_argument("--adaptive-offset", type=float, default=8.0)
    parser.add_argument("--global-value", type=float, default=128.0)
    args = parser.parse_args()

    images, reference_h_maximum = _load_stage1_images()
    if args.phase == "screen":
        _save_screening_panels(images, reference_h_maximum)
    elif args.phase == "filter":
        _run_filter_screen(
            images, args.representation, args.threshold, reference_h_maximum
        )
    else:
        _run_full_dataset(
            images,
            args.representation,
            args.threshold,
            args.filter,
            args.morphology,
            args.adaptive_window,
            args.adaptive_offset,
            args.global_value,
            reference_h_maximum,
        )


if __name__ == "__main__":
    main()
