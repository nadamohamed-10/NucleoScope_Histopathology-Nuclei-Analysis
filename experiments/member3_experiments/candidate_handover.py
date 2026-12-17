"""Reproducible Stage 1 loading and isolated Member 3 candidate export."""

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
from PIL import Image

from src.stage1_preprocessing.color_processing import to_grayscale, to_uint8
from src.stage1_preprocessing.stain_normalization import stain_maximum
from src.stage1_preprocessing.stain_separation import create_tissue_mask
from src.stage2_filtering.filtering import gaussian_filter, median_filter
from src.stage3_segmentation.pipeline import segment_image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE1_ROOT = PROJECT_ROOT / "results" / "stage1_preprocessing"
MEMBER3_ROOT = PROJECT_ROOT / "results" / "member3"
REPRESENTATIVE_SELECTION = (
    MEMBER3_ROOT / "screening" / "representative_selection.csv"
)
REFERENCE_IMAGE = "TCGA-18-5592-01Z-00-DX1.tif"


@dataclass(frozen=True)
class CandidateConfiguration:
    candidate_id: str
    input_representation: str
    threshold_method: str
    foreground: str
    filter_method: str = "none"
    filter_size: Optional[int] = None
    gaussian_sigma: Optional[float] = None
    threshold_value: float = 128.0
    adaptive_window: int = 31
    adaptive_offset: float = 8.0
    morphology: str = "none"
    morphology_shape: str = "square"
    morphology_size: int = 3
    hole_connectivity: int = 4
    connectivity: int = 8


CANDIDATES = (
    CandidateConfiguration(
        "h_clahe_otsu_no_filter_no_morphology",
        "enhanced_hematoxylin",
        "otsu",
        "bright",
    ),
    CandidateConfiguration(
        "h_raw_otsu_no_filter_no_morphology",
        "hematoxylin",
        "otsu",
        "bright",
    ),
    CandidateConfiguration(
        "rgb_gray_otsu_no_filter_no_morphology",
        "normalized_rgb_gray",
        "otsu",
        "dark",
    ),
    CandidateConfiguration(
        "h_clahe_global128_no_filter_no_morphology",
        "enhanced_hematoxylin",
        "global",
        "bright",
    ),
    CandidateConfiguration(
        "h_clahe_adaptive31_offset8_no_filter_no_morphology",
        "enhanced_hematoxylin",
        "adaptive",
        "bright",
    ),
    CandidateConfiguration(
        "h_clahe_otsu_median3_no_morphology",
        "enhanced_hematoxylin",
        "otsu",
        "bright",
        filter_method="median",
        filter_size=3,
    ),
    CandidateConfiguration(
        "h_clahe_otsu_gaussian3_sigma0.8_no_morphology",
        "enhanced_hematoxylin",
        "otsu",
        "bright",
        filter_method="gaussian",
        filter_size=3,
        gaussian_sigma=0.8,
    ),
    CandidateConfiguration(
        "h_clahe_otsu_no_filter_fill_holes",
        "enhanced_hematoxylin",
        "otsu",
        "bright",
        morphology="fill_holes",
    ),
    CandidateConfiguration(
        "h_clahe_otsu_no_filter_opening3",
        "enhanced_hematoxylin",
        "otsu",
        "bright",
        morphology="opening",
    ),
    CandidateConfiguration(
        "h_clahe_otsu_no_filter_closing3",
        "enhanced_hematoxylin",
        "otsu",
        "bright",
        morphology="closing",
    ),
    CandidateConfiguration(
        "h_clahe_otsu_no_filter_opening3_closing3",
        "enhanced_hematoxylin",
        "otsu",
        "bright",
        morphology="opening_closing",
    ),
)


def _read_image(path, mode):
    with Image.open(path) as image:
        return np.asarray(image.convert(mode))


def _map_hematoxylin(channel, reference_maximum):
    if not np.isfinite(reference_maximum) or reference_maximum <= 0:
        raise ValueError("Reference hematoxylin maximum must be positive.")
    if not np.all(np.isfinite(channel)):
        raise ValueError("Hematoxylin channel must contain finite values.")
    return to_uint8(
        255.0 * np.clip(channel, 0.0, None) / reference_maximum
    )


def load_stage1_images(
    stage1_root=STAGE1_ROOT,
    selected_images=None,
    selection_csv=REPRESENTATIVE_SELECTION,
):
    """Load Stage 1 outputs, mapping each image to its original TIFF name."""
    stage1_root = Path(stage1_root)
    manifest_path = stage1_root / "processing_manifest.json"
    with manifest_path.open("r", encoding="utf-8") as source:
        manifest = json.load(source)
    if not isinstance(manifest, list):
        raise ValueError("Stage 1 processing manifest must contain a list.")

    successful = {}
    for row in manifest:
        if row.get("status") != "success":
            continue
        image_name = row.get("image")
        if not image_name or image_name in successful:
            raise ValueError("Stage 1 manifest has a missing or duplicate image.")
        successful[image_name] = row

    if selected_images is None:
        with Path(selection_csv).open(
            "r", newline="", encoding="utf-8"
        ) as source:
            selected_images = [
                f"{Path(row['image']).stem}.tif"
                for row in csv.DictReader(source)
            ]
    else:
        selected_images = list(selected_images)

    if not selected_images:
        raise ValueError("At least one Stage 1 image must be selected.")
    if len(set(selected_images)) != len(selected_images):
        raise ValueError("Selected Stage 1 image identifiers must be unique.")

    if REFERENCE_IMAGE not in successful:
        raise FileNotFoundError(
            f"Reference image is not successful in {manifest_path}: "
            f"{REFERENCE_IMAGE}"
        )
    reference_stem = Path(REFERENCE_IMAGE).stem
    reference_rgb = _read_image(
        stage1_root / "normalized" / f"{reference_stem}.png", "RGB"
    )
    with np.load(
        stage1_root / "stain_channels" / f"{reference_stem}.npz"
    ) as channels:
        reference_h = np.asarray(channels["hematoxylin"], dtype=np.float64)
    reference_maximum = stain_maximum(
        reference_h, create_tissue_mask(reference_rgb)
    )

    images = {}
    for image_name in selected_images:
        if image_name not in successful:
            raise FileNotFoundError(
                f"Image is not successful in the Stage 1 manifest: {image_name}"
            )
        stem = Path(image_name).stem
        normalized_path = stage1_root / "normalized" / f"{stem}.png"
        enhanced_path = stage1_root / "enhanced" / f"{stem}.png"
        channels_path = stage1_root / "stain_channels" / f"{stem}.npz"
        for path in (normalized_path, enhanced_path, channels_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing Stage 1 output: {path}")

        normalized_rgb = _read_image(normalized_path, "RGB")
        enhanced_h = _read_image(enhanced_path, "L")
        with np.load(channels_path) as channels:
            hematoxylin = np.asarray(
                channels["hematoxylin"], dtype=np.float64
            )
        if hematoxylin.shape != normalized_rgb.shape[:2]:
            raise ValueError(
                f"Hematoxylin dimensions do not match {image_name}."
            )
        hematoxylin_uint8 = _map_hematoxylin(
            hematoxylin, reference_maximum
        )
        if enhanced_h.shape != normalized_rgb.shape[:2]:
            raise ValueError(
                f"Enhanced H dimensions do not match {image_name}."
            )

        images[image_name] = {
            "source_image": image_name,
            "normalized_rgb": normalized_rgb,
            "normalized_rgb_gray": to_grayscale(normalized_rgb),
            "hematoxylin": hematoxylin_uint8,
            "enhanced_hematoxylin": enhanced_h,
            "source_paths": {
                "normalized_rgb": normalized_path.relative_to(stage1_root).as_posix(),
                "stain_channels": channels_path.relative_to(stage1_root).as_posix(),
                "enhanced_hematoxylin": enhanced_path.relative_to(
                    stage1_root
                ).as_posix(),
            },
            "hematoxylin_mapping_reference_p99": float(reference_maximum),
        }
    return images


def run_candidate(image_data, configuration):
    """Run one staged candidate using the existing manual src algorithms."""
    if configuration.input_representation not in image_data:
        raise ValueError(
            "Input representation is not available: "
            f"{configuration.input_representation}"
        )
    source = np.asarray(image_data[configuration.input_representation])
    if source.ndim != 2 or source.dtype != np.uint8:
        raise ValueError("Candidate input must be a 2D uint8 grayscale image.")

    if configuration.filter_method == "none":
        filtered = source.copy()
    elif configuration.filter_method == "median":
        if configuration.filter_size is None:
            raise ValueError("Median filtering requires a kernel size.")
        filtered = median_filter(source, size=configuration.filter_size)
    elif configuration.filter_method == "gaussian":
        if (
            configuration.filter_size is None
            or configuration.gaussian_sigma is None
        ):
            raise ValueError("Gaussian filtering requires size and sigma.")
        filtered = gaussian_filter(
            source,
            size=configuration.filter_size,
            sigma=configuration.gaussian_sigma,
        )
    else:
        raise ValueError(
            f"Unsupported filter method: {configuration.filter_method}"
        )
    filtered = np.clip(np.rint(filtered), 0, 255).astype(np.uint8)

    result = segment_image(
        filtered,
        threshold_method=configuration.threshold_method,
        foreground=configuration.foreground,
        threshold_value=configuration.threshold_value,
        adaptive_window=configuration.adaptive_window,
        adaptive_offset=configuration.adaptive_offset,
        morphology=configuration.morphology,
        connectivity=configuration.connectivity,
        hole_connectivity=configuration.hole_connectivity,
        structuring_shape=configuration.morphology_shape,
        structuring_size=configuration.morphology_size,
    )
    if (
        result["raw_mask"].shape != source.shape
        or result["cleaned_mask"].shape != source.shape
        or result["labels"].shape != source.shape
    ):
        raise ValueError("Candidate output dimensions do not match its input.")
    if result["labels"].dtype != np.int32:
        raise TypeError("Candidate labels must have int32 dtype.")
    if not np.array_equal(result["labels"] > 0, result["cleaned_mask"]):
        raise ValueError("Candidate labels do not match the cleaned mask.")
    return {"filtered_input": filtered, **result}


def _write_csv(path, rows, fieldnames):
    with Path(path).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_candidate_outputs(
    images: Mapping[str, Mapping[str, object]],
    configurations: Sequence[CandidateConfiguration],
    output_root,
    stage1_manifest=STAGE1_ROOT / "processing_manifest.json",
    results_by_candidate=None,
):
    """Export masks, labels, features, and a manifest without overwriting."""
    output_root = Path(output_root)
    if output_root.exists():
        raise FileExistsError(
            f"Candidate output directory already exists; choose a new path: "
            f"{output_root}"
        )
    if not images or not configurations:
        raise ValueError("At least one image and candidate are required.")
    candidate_ids = [item.candidate_id for item in configurations]
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("Candidate identifiers must be unique.")
    if results_by_candidate is not None:
        if set(results_by_candidate) != set(candidate_ids):
            raise ValueError(
                "Precomputed results must contain every candidate exactly once."
            )
        for candidate_id, candidate_images in results_by_candidate.items():
            if set(candidate_images) != set(images):
                raise ValueError(
                    f"Precomputed image mapping is incomplete for {candidate_id}."
                )

    with Path(stage1_manifest).open("r", encoding="utf-8") as source:
        stage1_rows = json.load(source)
    if not isinstance(stage1_rows, list):
        raise ValueError("Stage 1 processing manifest must contain a list.")

    output_root.mkdir(parents=True, exist_ok=False)
    (output_root / "stage1_processing_manifest.json").write_text(
        json.dumps(stage1_rows, indent=4) + "\n", encoding="utf-8"
    )
    (output_root / "candidate_definitions.json").write_text(
        json.dumps(
            [asdict(item) for item in configurations], indent=4
        )
        + "\n",
        encoding="utf-8",
    )

    manifest_rows = []
    feature_fields = (
        "source_image",
        "image_id",
        "candidate_id",
        "label",
        "area_px",
        "perimeter_px",
        "circularity",
        "equivalent_diameter_px",
        "eccentricity",
        "aspect_ratio",
        "solidity",
    )
    manifest_fields = (
        "source_image",
        "image_id",
        "candidate_id",
        "input_representation",
        "threshold_method",
        "foreground",
        "threshold_value",
        "filter_method",
        "filter_size",
        "gaussian_sigma",
        "adaptive_window",
        "adaptive_offset",
        "global_threshold",
        "morphology",
        "morphology_shape",
        "morphology_size",
        "hole_connectivity",
        "connectivity",
        "height",
        "width",
        "input_dtype",
        "input_min",
        "input_max",
        "source_normalized_rgb",
        "source_stain_channels",
        "source_enhanced_hematoxylin",
        "hematoxylin_mapping_reference_p99",
        "raw_mask",
        "cleaned_mask",
        "labels",
        "features",
    )

    for candidate_index, configuration in enumerate(configurations, start=1):
        candidate_directory = (
            f"{candidate_index:02d}_"
            f"{configuration.input_representation[:4]}_"
            f"{configuration.threshold_method[:3]}_"
            f"{configuration.filter_method[:3]}_"
            f"{configuration.morphology[:4]}"
        )
        candidate_root = output_root / candidate_directory
        candidate_root.mkdir()
        feature_rows = []
        for source_image, image_data in images.items():
            if image_data.get("source_image", source_image) != source_image:
                raise ValueError(
                    f"Image mapping does not match source identifier: "
                    f"{source_image}"
                )
            if results_by_candidate is None:
                result = run_candidate(image_data, configuration)
            else:
                result = results_by_candidate[configuration.candidate_id][
                    source_image
                ]
            image_id = Path(source_image).stem
            image_root = candidate_root / image_id
            image_root.mkdir()
            raw_path = image_root / "raw_mask.png"
            cleaned_path = image_root / "cleaned_mask.png"
            labels_path = image_root / "labels.npy"
            Image.fromarray(
                result["raw_mask"].astype(np.uint8) * 255
            ).save(raw_path)
            Image.fromarray(
                result["cleaned_mask"].astype(np.uint8) * 255
            ).save(cleaned_path)
            np.save(labels_path, result["labels"])

            relative_features = (
                Path(candidate_directory) / "features.csv"
            ).as_posix()
            threshold_value = result["threshold_value"]
            manifest_rows.append(
                {
                    "source_image": source_image,
                    "image_id": image_id,
                    "candidate_id": configuration.candidate_id,
                    "input_representation": configuration.input_representation,
                    "threshold_method": configuration.threshold_method,
                    "foreground": configuration.foreground,
                    "threshold_value": (
                        "" if threshold_value is None else threshold_value
                    ),
                    "filter_method": configuration.filter_method,
                    "filter_size": (
                        "" if configuration.filter_size is None
                        else configuration.filter_size
                    ),
                    "gaussian_sigma": (
                        "" if configuration.gaussian_sigma is None
                        else configuration.gaussian_sigma
                    ),
                    "adaptive_window": (
                        configuration.adaptive_window
                        if configuration.threshold_method == "adaptive"
                        else ""
                    ),
                    "adaptive_offset": (
                        configuration.adaptive_offset
                        if configuration.threshold_method == "adaptive"
                        else ""
                    ),
                    "global_threshold": (
                        configuration.threshold_value
                        if configuration.threshold_method == "global"
                        else ""
                    ),
                    "morphology": configuration.morphology,
                    "morphology_shape": configuration.morphology_shape,
                    "morphology_size": configuration.morphology_size,
                    "hole_connectivity": configuration.hole_connectivity,
                    "connectivity": configuration.connectivity,
                    "height": int(result["cleaned_mask"].shape[0]),
                    "width": int(result["cleaned_mask"].shape[1]),
                    "input_dtype": str(result["filtered_input"].dtype),
                    "input_min": int(result["filtered_input"].min()),
                    "input_max": int(result["filtered_input"].max()),
                    "source_normalized_rgb": image_data.get(
                        "source_paths", {}
                    ).get("normalized_rgb", ""),
                    "source_stain_channels": image_data.get(
                        "source_paths", {}
                    ).get("stain_channels", ""),
                    "source_enhanced_hematoxylin": image_data.get(
                        "source_paths", {}
                    ).get("enhanced_hematoxylin", ""),
                    "hematoxylin_mapping_reference_p99": image_data.get(
                        "hematoxylin_mapping_reference_p99", ""
                    ),
                    "raw_mask": (
                        Path(candidate_directory)
                        / image_id
                        / raw_path.name
                    ).as_posix(),
                    "cleaned_mask": (
                        Path(candidate_directory)
                        / image_id
                        / cleaned_path.name
                    ).as_posix(),
                    "labels": (
                        Path(candidate_directory)
                        / image_id
                        / labels_path.name
                    ).as_posix(),
                    "features": relative_features,
                }
            )
            for feature in result["features"]:
                feature_rows.append(
                    {
                        "source_image": source_image,
                        "image_id": image_id,
                        "candidate_id": configuration.candidate_id,
                        **feature,
                    }
                )
        _write_csv(
            candidate_root / "features.csv",
            feature_rows,
            feature_fields,
        )

    _write_csv(
        output_root / "processing_manifest.csv",
        manifest_rows,
        manifest_fields,
    )
    return manifest_rows
