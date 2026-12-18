"""End-to-end Member 3 -> Member 4 integration, live pipeline, and export."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.stage1_preprocessing.color_processing import to_grayscale, to_uint8
from src.stage1_preprocessing.io_utils import load_image
from src.stage1_preprocessing.stain_normalization import (
    normalize_fixed,
    percentile,
    stain_maximum,
)
from src.stage1_preprocessing.stain_separation import (
    create_tissue_mask,
    deconvolve,
)
from src.stage2_filtering.filtering import gaussian_filter, median_filter
from src.stage3_segmentation.connected_components import connected_components
from src.stage3_segmentation.morphology import (
    closing,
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

from .annotations import (
    find_annotation_xml,
    load_ground_truth_masks,
    save_ground_truth_masks,
)
from .evaluation import evaluate_segmentation
from .visualization import (
    create_contour_overlay,
    create_error_map,
    plot_stage4_report_figure,
)
from .watershed import colorize_instances, watershed_segmentation


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE1_RESULTS_DIR = PROJECT_ROOT / "results" / "stage1_preprocessing"
MEMBER3_HANDOVER_DIR = (
    PROJECT_ROOT / "results" / "member3" / "candidate_handover_v1"
)
MEMBER4_RESULTS_DIR = PROJECT_ROOT / "results" / "member4"
REFERENCE_IMAGE_STEM = "TCGA-18-5592-01Z-00-DX1"


def find_original_tissue_image(image_id, dataset_root=None):
    """Locate the original MoNuSeg ``.tif`` image for ``image_id`` if present."""
    stem = Path(str(image_id)).stem
    candidate_dirs = []
    if dataset_root is not None:
        root = Path(dataset_root)
        candidate_dirs.extend(
            [
                root,
                root / "Tissue Images",
                root / "MoNuSeg 2018 Training Data" / "Tissue Images",
                root
                / "MoNuSeg 2018 Training Data"
                / "MoNuSeg 2018 Training Data"
                / "Tissue Images",
            ]
        )
    candidate_dirs.extend(
        [
            PROJECT_ROOT
            / "Dataset"
            / "MoNuSeg 2018 Training Data"
            / "Tissue Images",
            PROJECT_ROOT
            / "Dataset"
            / "MoNuSeg 2018 Training Data"
            / "MoNuSeg 2018 Training Data"
            / "Tissue Images",
            PROJECT_ROOT / "Dataset" / "Tissue Images",
        ]
    )
    for folder in candidate_dirs:
        for ext in (".tif", ".tiff", ".png"):
            candidate = folder / f"{stem}{ext}"
            if candidate.is_file():
                return candidate
    return None


def list_stage1_image_ids(stage1_root=STAGE1_RESULTS_DIR):
    """List all image stems available in ``results/stage1_preprocessing/normalized``."""
    norm_dir = Path(stage1_root) / "normalized"
    if not norm_dir.is_dir():
        return []
    return sorted(p.stem for p in norm_dir.glob("*.png"))


_REFERENCE_H_MAX_CACHE = {}


def _get_cached_reference_h_max(stage1_root):
    key = str(Path(stage1_root).resolve())
    if key in _REFERENCE_H_MAX_CACHE:
        return _REFERENCE_H_MAX_CACHE[key]
    ref_norm_path = (
        Path(stage1_root) / "normalized" / f"{REFERENCE_IMAGE_STEM}.png"
    )
    ref_npz_path = (
        Path(stage1_root) / "stain_channels" / f"{REFERENCE_IMAGE_STEM}.npz"
    )
    if ref_norm_path.is_file() and ref_npz_path.is_file():
        ref_rgb = np.asarray(Image.open(ref_norm_path).convert("RGB"))
        with np.load(ref_npz_path) as ref_data:
            ref_h = np.asarray(ref_data["hematoxylin"], dtype=np.float64)
        ref_max = float(stain_maximum(ref_h, create_tissue_mask(ref_rgb)))
        _REFERENCE_H_MAX_CACHE[key] = ref_max
        return ref_max
    return None


def load_stage1_case(
    image_id,
    stage1_root=STAGE1_RESULTS_DIR,
    dataset_root=None,
    include_eosin=False,
):
    """Load original H&E (if available) plus Stage 1 normalized/stain/enhanced arrays."""
    stem = Path(str(image_id)).stem
    stage1_root = Path(stage1_root)
    norm_path = stage1_root / "normalized" / f"{stem}.png"
    enh_path = stage1_root / "enhanced" / f"{stem}.png"
    npz_path = stage1_root / "stain_channels" / f"{stem}.npz"

    if not norm_path.is_file() or not enh_path.is_file():
        raise FileNotFoundError(
            f"Missing Stage 1 precomputed files for {stem} in {stage1_root}"
        )

    normalized_rgb = np.asarray(Image.open(norm_path).convert("RGB"))
    enhanced_h = np.asarray(Image.open(enh_path).convert("L"))

    orig_path = find_original_tissue_image(stem, dataset_root=dataset_root)
    if orig_path is not None:
        original_rgb = load_image(orig_path)
        image_source = "original_tif"
    else:
        original_rgb = normalized_rgb.copy()
        image_source = "stage1_normalized_png"

    hematoxylin_uint8 = None
    eosin_uint8 = None
    if npz_path.is_file():
        with np.load(npz_path) as data:
            h_float = np.asarray(data["hematoxylin"], dtype=np.float64)
            e_float = (
                np.asarray(data["eosin"], dtype=np.float64)
                if include_eosin
                else None
            )
        ref_max = _get_cached_reference_h_max(stage1_root)
        if ref_max is None:
            ref_max = max(
                float(percentile(np.clip(h_float, 0, None), 99)), 1e-6
            )
        hematoxylin_uint8 = to_uint8(
            255.0 * np.clip(h_float, 0.0, None) / ref_max
        )
        if e_float is not None:
            e_max = max(float(percentile(np.clip(e_float, 0, None), 99)), 1e-6)
            eosin_uint8 = to_uint8(
                255.0 * np.clip(e_float, 0.0, None) / e_max
            )

    return {
        "image_id": stem,
        "original_rgb": original_rgb,
        "image_source": image_source,
        "normalized_rgb": normalized_rgb,
        "normalized_rgb_gray": to_grayscale(normalized_rgb),
        "hematoxylin_uint8": hematoxylin_uint8,
        "eosin_uint8": eosin_uint8,
        "enhanced_hematoxylin": enhanced_h,
    }


def _standalone_clahe(image, tiles=8, clip_limit=2.0):
    """Dataset-independent fallback matching Stage 1 CLAHE when Dataset/ is absent."""
    try:
        from src.stage1_preprocessing.Enhancement import clahe as stage1_clahe

        return stage1_clahe(image, tiles=tiles, clip_limit=clip_limit)
    except FileNotFoundError:
        # Mirrors Stage 1's manual CLAHE parameters without importing config.py.
        arr = np.asarray(image, dtype=np.uint8)
        height, width = arr.shape
        row_edges = np.linspace(0, height, tiles + 1, dtype=int)
        col_edges = np.linspace(0, width, tiles + 1, dtype=int)
        tables = np.zeros((tiles, tiles, 256), dtype=np.float64)
        for r in range(tiles):
            for c in range(tiles):
                tile = arr[
                    row_edges[r] : row_edges[r + 1],
                    col_edges[c] : col_edges[c + 1],
                ]
                hist = np.bincount(tile.ravel(), minlength=256).astype(
                    np.float64
                )
                limit = max(1.0, clip_limit * tile.size / 256.0)
                excess = np.sum(np.maximum(hist - limit, 0.0))
                hist = np.minimum(hist, limit) + excess / 256.0
                cdf = np.cumsum(hist)
                cdf_min = cdf[cdf > 0][0] if np.any(cdf > 0) else 0.0
                denom = max(tile.size - cdf_min, 1.0)
                tables[r, c] = np.clip(
                    (cdf - cdf_min) / denom * 255.0, 0.0, 255.0
                )
        row_centers = 0.5 * (row_edges[:-1] + row_edges[1:] - 1)
        col_centers = 0.5 * (col_edges[:-1] + col_edges[1:] - 1)
        r1 = np.clip(np.searchsorted(row_centers, np.arange(height)), 0, tiles - 1)
        r0 = np.clip(r1 - 1, 0, tiles - 1)
        c1 = np.clip(np.searchsorted(col_centers, np.arange(width)), 0, tiles - 1)
        c0 = np.clip(c1 - 1, 0, tiles - 1)
        rd = np.where(
            row_centers[r1] - row_centers[r0] == 0,
            1.0,
            row_centers[r1] - row_centers[r0],
        )
        cd = np.where(
            col_centers[c1] - col_centers[c0] == 0,
            1.0,
            col_centers[c1] - col_centers[c0],
        )
        wr = np.clip((np.arange(height) - row_centers[r0]) / rd, 0.0, 1.0)
        wc = np.clip((np.arange(width) - col_centers[c0]) / cd, 0.0, 1.0)
        tl = tables[r0[:, None], c0[None, :], arr]
        tr = tables[r0[:, None], c1[None, :], arr]
        bl = tables[r1[:, None], c0[None, :], arr]
        br = tables[r1[:, None], c1[None, :], arr]
        top = tl * (1.0 - wc[None, :]) + tr * wc[None, :]
        bot = bl * (1.0 - wc[None, :]) + br * wc[None, :]
        return to_uint8(top * (1.0 - wr[:, None]) + bot * wr[:, None])


def preprocess_custom_rgb_image(rgb_image, stage1_root=STAGE1_RESULTS_DIR):
    """Run Stage 1 stain normalization, separation, and CLAHE on any RGB image."""
    rgb = np.asarray(rgb_image, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB uint8 image of shape (H, W, 3)")

    ref_path = (
        Path(stage1_root) / "normalized" / f"{REFERENCE_IMAGE_STEM}.png"
    )
    if ref_path.is_file():
        reference_rgb = np.asarray(Image.open(ref_path).convert("RGB"))
    else:
        reference_rgb = rgb

    normalized_rgb, _, _ = normalize_fixed(rgb, reference_rgb)
    h_chan, e_chan = deconvolve(normalized_rgb)
    ref_h, _ = deconvolve(reference_rgb)
    ref_h_max = stain_maximum(ref_h, create_tissue_mask(reference_rgb))
    h_uint8 = to_uint8(255.0 * np.clip(h_chan, 0.0, None) / ref_h_max)
    e_max = max(float(percentile(np.clip(e_chan, 0.0, None), 99)), 1e-6)
    e_uint8 = to_uint8(255.0 * np.clip(e_chan, 0.0, None) / e_max)
    enhanced_h = _standalone_clahe(h_uint8)

    return {
        "original_rgb": rgb,
        "normalized_rgb": normalized_rgb,
        "normalized_rgb_gray": to_grayscale(normalized_rgb),
        "hematoxylin_uint8": h_uint8,
        "eosin_uint8": e_uint8,
        "enhanced_hematoxylin": enhanced_h,
    }


def load_member3_handover_manifest(handover_root=MEMBER3_HANDOVER_DIR):
    """Read Member 3's ``processing_manifest.csv`` handover table."""
    manifest_csv = Path(handover_root) / "processing_manifest.csv"
    if not manifest_csv.is_file():
        raise FileNotFoundError(
            f"Member 3 handover manifest not found: {manifest_csv}"
        )
    with manifest_csv.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_member3_candidate_run(
    candidate_id,
    image_id,
    handover_root=MEMBER3_HANDOVER_DIR,
    stage1_root=STAGE1_RESULTS_DIR,
    dataset_root=None,
):
    """Load Member 3's saved masks and connected-component labels for a handover run."""
    handover_root = Path(handover_root)
    stem = Path(str(image_id)).stem
    rows = load_member3_handover_manifest(handover_root)

    matched = None
    for row in rows:
        if row["candidate_id"] == candidate_id and row["image_id"] == stem:
            matched = row
            break
    if matched is None:
        raise KeyError(
            f"No Member 3 handover entry for candidate_id={candidate_id!r}, "
            f"image_id={stem!r}"
        )

    raw_mask = np.asarray(Image.open(handover_root / matched["raw_mask"])) > 0
    cleaned_mask = (
        np.asarray(Image.open(handover_root / matched["cleaned_mask"])) > 0
    )
    labels = np.load(handover_root / matched["labels"]).astype(np.int32)
    component_count = int(len(np.unique(labels[labels > 0])))

    stage1_data = load_stage1_case(
        stem, stage1_root=stage1_root, dataset_root=dataset_root
    )

    return {
        "image_id": stem,
        "candidate_id": candidate_id,
        "manifest_row": matched,
        "raw_mask": raw_mask,
        "cleaned_mask": cleaned_mask,
        "member3_labels": labels,
        "member3_component_count": component_count,
        **stage1_data,
    }


def _segment_stage3_without_features(
    image,
    threshold_method="otsu",
    foreground="bright",
    threshold_value=128.0,
    adaptive_window=31,
    adaptive_offset=8.0,
    morphology="fill_holes",
    connectivity=8,
    hole_connectivity=4,
    structuring_shape="square",
    structuring_size=3,
):
    """Fast Stage 3 thresholding + morphology + labeling skipping convex-hull features."""
    if threshold_method == "global":
        raw_mask = global_threshold(
            image, threshold=threshold_value, foreground=foreground
        )
        selected_threshold = float(threshold_value)
    elif threshold_method == "otsu":
        selected_threshold = otsu_threshold_value(image)
        raw_mask = otsu_threshold(image, foreground=foreground)
    elif threshold_method == "adaptive":
        selected_threshold = None
        raw_mask = adaptive_threshold(
            image,
            window_size=adaptive_window,
            foreground=foreground,
            offset=adaptive_offset,
        )
    else:
        raise ValueError("threshold_method must be global, otsu, or adaptive")

    if morphology == "none":
        cleaned_mask = raw_mask.copy()
    elif morphology == "fill_holes":
        cleaned_mask = fill_holes(raw_mask, connectivity=hole_connectivity)
    elif morphology in ("opening", "closing", "opening_closing"):
        element = structuring_element(structuring_shape, structuring_size)
        if morphology == "opening":
            cleaned_mask = opening(raw_mask, element)
        elif morphology == "closing":
            cleaned_mask = closing(raw_mask, element)
        else:
            cleaned_mask = closing(opening(raw_mask, element), element)
    else:
        raise ValueError(
            "morphology must be none, fill_holes, opening, closing, or opening_closing"
        )

    labels, component_count = connected_components(
        cleaned_mask, connectivity=connectivity
    )
    return {
        "raw_mask": raw_mask,
        "cleaned_mask": cleaned_mask,
        "labels": labels,
        "component_count": component_count,
        "threshold_value": selected_threshold,
        "features": [],
    }


def run_stages_2_to_4_on_case(
    stage1_case,
    input_representation="enhanced_hematoxylin",
    filter_method="none",
    filter_size=3,
    gaussian_sigma=0.8,
    threshold_method="otsu",
    threshold_value=128.0,
    adaptive_window=31,
    adaptive_offset=8.0,
    morphology="opening",
    morphology_shape="square",
    morphology_size=3,
    min_peak_distance=9,
    min_peak_value=2.5,
    smooth_sigma=1.2,
    min_area_px=20,
    connectivity=8,
    compute_features=False,
):
    """Run Member 2 filter -> Member 3 segmentation -> Member 4 watershed."""
    rep_map = {
        "enhanced_hematoxylin": stage1_case["enhanced_hematoxylin"],
        "hematoxylin": stage1_case.get("hematoxylin_uint8"),
        "normalized_rgb_gray": stage1_case["normalized_rgb_gray"],
    }
    source = rep_map.get(input_representation)
    if source is None:
        raise ValueError(
            f"Input representation {input_representation!r} is unavailable"
        )

    if filter_method == "none":
        filtered = source.copy()
    elif filter_method == "median":
        filtered = to_uint8(median_filter(source, size=int(filter_size)))
    elif filter_method == "gaussian":
        filtered = to_uint8(
            gaussian_filter(
                source, size=int(filter_size), sigma=float(gaussian_sigma)
            )
        )
    else:
        raise ValueError(f"Unsupported filter_method: {filter_method}")

    foreground = (
        "dark" if input_representation == "normalized_rgb_gray" else "bright"
    )
    seg_fn = segment_image if compute_features else _segment_stage3_without_features
    stage3_out = seg_fn(
        filtered,
        threshold_method=threshold_method,
        foreground=foreground,
        threshold_value=threshold_value,
        adaptive_window=adaptive_window,
        adaptive_offset=adaptive_offset,
        morphology=morphology,
        connectivity=connectivity,
        structuring_shape=morphology_shape,
        structuring_size=morphology_size,
    )

    stage4_out = watershed_segmentation(
        stage3_out["cleaned_mask"],
        intensity_image=stage1_case["enhanced_hematoxylin"],
        min_peak_distance=min_peak_distance,
        min_peak_value=min_peak_value,
        smooth_sigma=smooth_sigma,
        min_area_px=min_area_px,
        connectivity=connectivity,
        compute_features=compute_features,
    )

    return {
        "filtered_image": filtered,
        "stage3": stage3_out,
        "stage4": stage4_out,
    }


def evaluate_handover_candidate(
    candidate_id,
    image_id,
    min_peak_distance=9,
    min_peak_value=2.5,
    smooth_sigma=1.2,
    min_area_px=20,
    iou_threshold=0.5,
    handover_root=MEMBER3_HANDOVER_DIR,
    stage1_root=STAGE1_RESULTS_DIR,
    dataset_root=None,
    gt_cache=None,
):
    """Run Stage 4 watershed on a Member 3 handover case and evaluate against GT XML."""
    case = load_member3_candidate_run(
        candidate_id,
        image_id,
        handover_root=handover_root,
        stage1_root=stage1_root,
        dataset_root=dataset_root,
    )
    ws_result = watershed_segmentation(
        case["cleaned_mask"],
        intensity_image=case["enhanced_hematoxylin"],
        min_peak_distance=min_peak_distance,
        min_peak_value=min_peak_value,
        smooth_sigma=smooth_sigma,
        min_area_px=min_area_px,
    )

    stem = case["image_id"]
    gt_data = None
    if gt_cache is not None and stem in gt_cache:
        gt_data = gt_cache[stem]
    else:
        xml_path = find_annotation_xml(stem, dataset_root=dataset_root)
        if xml_path is not None:
            gt_data = load_ground_truth_masks(
                xml_path, shape=case["cleaned_mask"].shape
            )
            if gt_cache is not None:
                gt_cache[stem] = gt_data

    member3_eval = None
    watershed_eval = None
    if gt_data is not None:
        member3_eval = evaluate_segmentation(
            case["member3_labels"],
            gt_data["instance_labels"],
            iou_threshold=iou_threshold,
        )
        watershed_eval = evaluate_segmentation(
            ws_result["instance_labels"],
            gt_data["instance_labels"],
            iou_threshold=iou_threshold,
        )

    return {
        "case": case,
        "watershed": ws_result,
        "ground_truth": gt_data,
        "member3_evaluation": member3_eval,
        "watershed_evaluation": watershed_eval,
    }


def export_stage4_outputs(
    output_dir,
    image_id,
    original_rgb,
    member3_mask,
    watershed_result,
    gt_data=None,
    evaluation=None,
    member3_component_count=None,
    candidate_id="stage4",
):
    """Export masks, colored nuclei, overlays, report figure, and metrics to disk."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    stem = Path(str(image_id)).stem

    binary_path = destination / f"{stem}_watershed_binary.png"
    Image.fromarray(
        watershed_result["binary_mask"].astype(np.uint8) * 255
    ).save(binary_path)

    labels_int32 = watershed_result["instance_labels"].astype(np.int32)
    labels_npy_path = destination / f"{stem}_watershed_instances.npy"
    np.save(labels_npy_path, labels_int32)

    saved = {
        "watershed_binary_png": binary_path,
        "watershed_instances_npy": labels_npy_path,
    }

    if int(np.max(labels_int32)) <= np.iinfo(np.uint16).max:
        labels_png_path = destination / f"{stem}_watershed_instances.png"
        Image.fromarray(labels_int32.astype(np.uint16)).save(labels_png_path)
        saved["watershed_instances_png"] = labels_png_path

    colored_path = destination / f"{stem}_watershed_colored.png"
    Image.fromarray(watershed_result["colored_instances"]).save(
        colored_path
    )
    saved["watershed_colored_png"] = colored_path

    gt_binary = None
    gt_labels = None
    if gt_data is not None:
        gt_binary = gt_data["binary_mask"]
        gt_labels = gt_data["instance_labels"]
        gt_colored = colorize_instances(gt_labels, draw_boundaries=True)
        gt_saved = save_ground_truth_masks(
            gt_binary,
            gt_labels,
            destination,
            stem,
            colored_instances=gt_colored,
        )
        saved.update({f"gt_{k}": v for k, v in gt_saved.items()})

        overlay = create_contour_overlay(
            original_rgb,
            pred_mask_or_labels=labels_int32,
            gt_mask_or_labels=gt_labels,
        )
        overlay_path = destination / f"{stem}_gt_vs_pred_overlay.png"
        Image.fromarray(overlay, mode="RGB").save(overlay_path)
        saved["overlay_png"] = overlay_path

        error_map = create_error_map(
            watershed_result["binary_mask"], gt_binary, base_rgb=original_rgb
        )
        error_path = destination / f"{stem}_error_map.png"
        Image.fromarray(error_map, mode="RGB").save(error_path)
        saved["error_map_png"] = error_path

    report_path = destination / f"{stem}_stage4_report.png"
    fig = plot_stage4_report_figure(
        original_rgb=original_rgb,
        member3_mask=member3_mask,
        watershed_result=watershed_result,
        gt_binary=gt_binary,
        gt_labels=gt_labels,
        metrics=evaluation,
        member3_component_count=member3_component_count,
        image_id=stem,
        candidate_id=candidate_id,
        save_path=report_path,
    )
    import matplotlib.pyplot as plt

    plt.close(fig)
    saved["report_figure_png"] = report_path

    if evaluation is not None:
        metrics_json_path = destination / f"{stem}_metrics.json"
        serializable = {
            "image_id": stem,
            "candidate_id": candidate_id,
            "pixel_level": evaluation["pixel_level"],
            "instance_level": {
                k: v
                for k, v in evaluation["instance_level"].items()
                if k != "matches"
            },
            "summary": evaluation["summary"],
        }
        metrics_json_path.write_text(
            json.dumps(serializable, indent=4) + "\n", encoding="utf-8"
        )
        saved["metrics_json"] = metrics_json_path

        metrics_csv_path = destination / f"{stem}_metrics.csv"
        row = {"image_id": stem, "candidate_id": candidate_id, **evaluation["summary"]}
        with metrics_csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        saved["metrics_csv"] = metrics_csv_path

    return saved
