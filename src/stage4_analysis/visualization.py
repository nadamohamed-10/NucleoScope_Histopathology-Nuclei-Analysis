"""Report-ready visualizations for ground truth, watershed, overlays, and errors."""

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.stage3_segmentation.morphology import (
    boundary_extraction,
    structuring_element,
)

from .watershed import colorize_instances, find_instance_boundaries


# Distinct, colorblind-aware report palette (RGB uint8).
TP_COLOR = (46, 204, 113)    # Emerald green: True Positive
FP_COLOR = (231, 76, 60)     # Crimson red:   False Positive
FN_COLOR = (52, 152, 219)    # Bright blue:   False Negative
TN_COLOR = (24, 26, 32)      # Dark slate:    True Negative

GT_CONTOUR_COLOR = (50, 255, 90)        # Lime green
PRED_CONTOUR_COLOR = (0, 225, 255)      # Cyan
OVERLAP_CONTOUR_COLOR = (255, 230, 50)  # Gold


def extract_mask_contours(mask_or_labels):
    """Extract 1-pixel boundaries of binary regions and touching instances.

    Uses Member 3's ``boundary_extraction`` for outer foreground contours and
    Stage 4's ``find_instance_boundaries`` when an integer instance-label map
    is supplied so touching nuclei divides are also outlined.
    """
    arr = np.asarray(mask_or_labels)
    if arr.ndim != 2:
        raise ValueError("mask_or_labels must be a 2D array")
    fg = arr > 0
    if not np.any(fg):
        return np.zeros(arr.shape, dtype=bool)

    outer = boundary_extraction(fg, structuring_element("cross", 3))
    if np.issubdtype(arr.dtype, np.integer):
        return outer | find_instance_boundaries(arr)
    return outer


def _ensure_rgb_uint8(image):
    arr = np.asarray(image)
    if arr.ndim == 2:
        clipped = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        return np.stack([clipped, clipped, clipped], axis=2)
    if arr.ndim == 3 and arr.shape[2] == 3:
        if arr.dtype == np.uint8:
            return arr.copy()
        return np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    raise ValueError("image must be a 2D grayscale or 3D RGB array")


def create_contour_overlay(
    rgb_image,
    pred_mask_or_labels=None,
    gt_mask_or_labels=None,
    pred_color=PRED_CONTOUR_COLOR,
    gt_color=GT_CONTOUR_COLOR,
    overlap_color=OVERLAP_CONTOUR_COLOR,
):
    """Overlay predicted and/or ground-truth nucleus boundaries onto an H&E image.

    Parameters
    ----------
    rgb_image : numpy.ndarray
        ``(H, W, 3)`` RGB or ``(H, W)`` grayscale base image.
    pred_mask_or_labels : numpy.ndarray or None, optional
        Predicted binary or integer instance-label mask.
    gt_mask_or_labels : numpy.ndarray or None, optional
        Ground-truth binary or integer instance-label mask.

    Returns
    -------
    numpy.ndarray
        ``(H, W, 3)`` ``uint8`` RGB overlay image.
    """
    canvas = _ensure_rgb_uint8(rgb_image)
    height, width = canvas.shape[:2]

    pred_contour = np.zeros((height, width), dtype=bool)
    gt_contour = np.zeros((height, width), dtype=bool)

    if pred_mask_or_labels is not None:
        pred_arr = np.asarray(pred_mask_or_labels)
        if pred_arr.shape != (height, width):
            raise ValueError("pred_mask_or_labels shape must match rgb_image")
        pred_contour = extract_mask_contours(pred_arr)

    if gt_mask_or_labels is not None:
        gt_arr = np.asarray(gt_mask_or_labels)
        if gt_arr.shape != (height, width):
            raise ValueError("gt_mask_or_labels shape must match rgb_image")
        gt_contour = extract_mask_contours(gt_arr)

    only_gt = gt_contour & ~pred_contour
    only_pred = pred_contour & ~gt_contour
    both = gt_contour & pred_contour

    if np.any(only_gt):
        canvas[only_gt] = np.asarray(gt_color, dtype=np.uint8)
    if np.any(only_pred):
        canvas[only_pred] = np.asarray(pred_color, dtype=np.uint8)
    if np.any(both):
        canvas[both] = np.asarray(overlap_color, dtype=np.uint8)

    return canvas


def create_error_map(pred_mask, gt_mask, base_rgb=None):
    """Build an RGB segmentation error map showing TP, FP, FN, and TN pixels.

    Color legend:
    - Green ``(46, 204, 113)``: True Positive (predicted & GT foreground)
    - Red   ``(231, 76, 60)``:  False Positive (predicted foreground, GT background)
    - Blue  ``(52, 152, 219)``: False Negative (missed GT foreground)
    - Dark background (or dimmed tissue when ``base_rgb`` is provided): True Negative

    Parameters
    ----------
    pred_mask : numpy.ndarray
        2D predicted binary or label mask.
    gt_mask : numpy.ndarray
        2D ground-truth binary or label mask.
    base_rgb : numpy.ndarray or None, optional
        Optional H&E RGB image dimmed into background True Negative pixels.

    Returns
    -------
    numpy.ndarray
        ``(H, W, 3)`` ``uint8`` RGB error map.
    """
    pred = np.asarray(pred_mask) > 0
    gt = np.asarray(gt_mask) > 0
    if pred.ndim != 2 or gt.ndim != 2 or pred.shape != gt.shape:
        raise ValueError("pred_mask and gt_mask must be 2D arrays of equal shape")

    height, width = pred.shape
    if base_rgb is not None:
        rgb_bg = _ensure_rgb_uint8(base_rgb)
        if rgb_bg.shape[:2] != (height, width):
            raise ValueError("base_rgb dimensions must match masks")
        luma = (
            0.299 * rgb_bg[:, :, 0]
            + 0.587 * rgb_bg[:, :, 1]
            + 0.114 * rgb_bg[:, :, 2]
        )
        dimmed = np.clip(np.rint(luma * 0.25), 0, 255).astype(np.uint8)
        error_rgb = np.stack([dimmed, dimmed, dimmed], axis=2)
    else:
        error_rgb = np.empty((height, width, 3), dtype=np.uint8)
        error_rgb[:, :] = np.asarray(TN_COLOR, dtype=np.uint8)

    tp = pred & gt
    fp = pred & ~gt
    fn = ~pred & gt

    error_rgb[tp] = np.asarray(TP_COLOR, dtype=np.uint8)
    error_rgb[fp] = np.asarray(FP_COLOR, dtype=np.uint8)
    error_rgb[fn] = np.asarray(FN_COLOR, dtype=np.uint8)
    return error_rgb


def render_watershed_mask_with_splits(
    binary_mask,
    watershed_lines,
    fg_color=(245, 247, 250),
    split_color=(231, 76, 60),
    bg_color=(15, 17, 22),
):
    """Render binary watershed foreground with highlighted watershed divide lines."""
    fg = np.asarray(binary_mask) > 0
    splits = np.asarray(watershed_lines) > 0
    if fg.ndim != 2 or splits.shape != fg.shape:
        raise ValueError("binary_mask and watershed_lines must have matching 2D shape")

    canvas = np.empty((fg.shape[0], fg.shape[1], 3), dtype=np.uint8)
    canvas[:, :] = np.asarray(bg_color, dtype=np.uint8)
    canvas[fg] = np.asarray(fg_color, dtype=np.uint8)
    canvas[splits] = np.asarray(split_color, dtype=np.uint8)
    return canvas


def _apply_crop(array, crop_box):
    if crop_box is None or array is None:
        return array
    y0, y1, x0, x1 = crop_box
    return array[y0:y1, x0:x1]


def plot_ground_truth_figure(
    original_rgb,
    gt_binary,
    gt_labels,
    image_id="MoNuSeg Sample",
    crop_box=None,
    save_path=None,
):
    """Create a 4-panel figure of Original H&E, GT Binary, GT Instances, and Overlay."""
    rgb_view = _apply_crop(_ensure_rgb_uint8(original_rgb), crop_box)
    bin_view = _apply_crop(np.asarray(gt_binary) > 0, crop_box)
    lbl_view = _apply_crop(np.asarray(gt_labels), crop_box)

    gt_colored = colorize_instances(lbl_view, draw_boundaries=True)
    gt_overlay = create_contour_overlay(rgb_view, gt_mask_or_labels=lbl_view)
    gt_count = int(len(np.unique(lbl_view[lbl_view > 0])))

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
    fig.suptitle(
        f"Ground-Truth Annotation Overview — {image_id}",
        fontsize=14,
        fontweight="bold",
    )

    axes[0].imshow(rgb_view)
    axes[0].set_title("Original H&E Image")

    axes[1].imshow(bin_view, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"GT Binary Mask (FG={bin_view.mean():.1%})")

    axes[2].imshow(gt_colored)
    axes[2].set_title(f"GT Instance Labels (N={gt_count})")

    axes[3].imshow(gt_overlay)
    axes[3].set_title("H&E + GT Contours (Green)")

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_stage4_report_figure(
    original_rgb,
    member3_mask,
    watershed_result,
    gt_binary=None,
    gt_labels=None,
    metrics=None,
    member3_component_count=None,
    image_id="MoNuSeg Slide",
    candidate_id="Member 3 Mask",
    crop_box=None,
    save_path=None,
):
    """Create a publication-quality report figure comparing Stage 3, Stage 4, and GT.

    When ground truth is supplied, renders an 8-panel (2x4) report figure:
    1. Original H&E Image
    2. Member 3 Binary Mask
    3. Ground-Truth Nuclei Mask
    4. Distance Transform + Seed Markers
    5. Watershed Segmentation (Binary + Split Lines)
    6. Colored Individual Nuclei (Watershed Instances)
    7. GT vs. Predicted Contour Overlay
    8. Segmentation Error Map (TP / FP / FN)

    When ground truth is unavailable, renders a 4-panel (1x4) figure of
    Original H&E, Member 3 Mask, Distance + Markers, and Colored Watershed Nuclei.
    """
    rgb_view = _apply_crop(_ensure_rgb_uint8(original_rgb), crop_box)
    m3_view = _apply_crop(np.asarray(member3_mask) > 0, crop_box)
    dist_view = _apply_crop(watershed_result["distance_map"], crop_box)
    markers_view = _apply_crop(watershed_result["markers"], crop_box)
    ws_bin_view = _apply_crop(watershed_result["binary_mask"], crop_box)
    ws_lines_view = _apply_crop(watershed_result["watershed_lines"], crop_box)
    ws_lbl_view = _apply_crop(watershed_result["instance_labels"], crop_box)

    ws_colored = colorize_instances(ws_lbl_view, draw_boundaries=True)
    ws_split_vis = render_watershed_mask_with_splits(ws_bin_view, ws_lines_view)
    ws_count = int(len(np.unique(ws_lbl_view[ws_lbl_view > 0])))
    marker_ys, marker_xs = np.nonzero(markers_view > 0)

    has_gt = gt_binary is not None and gt_labels is not None

    if not has_gt:
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
        fig.suptitle(
            f"NucleoScope Stage 4 Watershed — {image_id} ({candidate_id})",
            fontsize=13,
            fontweight="bold",
        )
        axes[0].imshow(rgb_view)
        axes[0].set_title("Original H&E Image")

        m3_title = "Member 3 Binary Mask"
        if member3_component_count is not None and crop_box is None:
            m3_title += f" (CCs={member3_component_count})"
        axes[1].imshow(m3_view, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title(m3_title)

        axes[2].imshow(dist_view, cmap="magma")
        if marker_xs.size > 0 and marker_xs.size <= 2500:
            axes[2].scatter(
                marker_xs, marker_ys, s=6, c="cyan", marker="o", linewidths=0
            )
        axes[2].set_title(f"Distance Transform + Seeds ({marker_xs.size})")

        axes[3].imshow(ws_colored)
        axes[3].set_title(f"Watershed Colored Nuclei (N={ws_count})")

        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150, bbox_inches="tight")
        return fig

    gt_bin_view = _apply_crop(np.asarray(gt_binary) > 0, crop_box)
    gt_lbl_view = _apply_crop(np.asarray(gt_labels), crop_box)
    gt_count = int(len(np.unique(gt_lbl_view[gt_lbl_view > 0])))

    overlay_view = create_contour_overlay(
        rgb_view,
        pred_mask_or_labels=ws_lbl_view,
        gt_mask_or_labels=gt_lbl_view,
    )
    error_view = create_error_map(ws_bin_view, gt_bin_view, base_rgb=rgb_view)

    fig, axes = plt.subplots(
        2, 4, figsize=(19, 10.8), layout="constrained"
    )
    subtitle = f"{image_id} | Recipe: {candidate_id}"
    if metrics is not None and "summary" in metrics:
        s = metrics["summary"]
        subtitle += (
            f"\nPixel Dice={s['pixel_dice']:.3f}, IoU={s['pixel_iou']:.3f}, "
            f"Prec={s['pixel_precision']:.3f}, Rec={s['pixel_recall']:.3f}  |  "
            f"Instance AJI={s['aji']:.3f}, Inst F1={s['instance_f1']:.3f} "
            f"(Pred={s['pred_instances']} vs GT={s['gt_instances']})"
        )
    fig.suptitle(subtitle, fontsize=12.5, fontweight="bold")

    axes[0, 0].imshow(rgb_view)
    axes[0, 0].set_title("1. Original H&E Image")

    m3_title = "2. Member 3 Binary Mask"
    if member3_component_count is not None and crop_box is None:
        m3_title += f" (CCs={member3_component_count})"
    axes[0, 1].imshow(m3_view, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title(m3_title)

    axes[0, 2].imshow(gt_bin_view, cmap="gray", vmin=0, vmax=1)
    axes[0, 2].set_title(f"3. Ground-Truth Nuclei Mask (GT={gt_count})")

    axes[0, 3].imshow(dist_view, cmap="magma")
    if marker_xs.size > 0 and marker_xs.size <= 2500:
        axes[0, 3].scatter(
            marker_xs, marker_ys, s=5, c="cyan", marker="o", linewidths=0
        )
    axes[0, 3].set_title(f"4. Euclidean Distance + Seeds ({marker_xs.size})")

    axes[1, 0].imshow(ws_split_vis)
    axes[1, 0].set_title("5. Watershed Segmentation (Red = Splits)")

    axes[1, 1].imshow(ws_colored)
    axes[1, 1].set_title(f"6. Colored Individual Nuclei (N={ws_count})")

    axes[1, 2].imshow(overlay_view)
    axes[1, 2].set_title("7. Overlay (Green=GT, Cyan=Pred, Gold=Both)")

    axes[1, 3].imshow(error_view)
    axes[1, 3].set_title("8. Error Map (Green=TP, Red=FP, Blue=FN)")
    legend_handles = [
        mpatches.Patch(color=np.array(TP_COLOR) / 255.0, label="TP"),
        mpatches.Patch(color=np.array(FP_COLOR) / 255.0, label="FP"),
        mpatches.Patch(color=np.array(FN_COLOR) / 255.0, label="FN"),
    ]
    axes[1, 3].legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=8,
        framealpha=0.85,
    )

    for ax in axes.flat:
        ax.axis("off")

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig
