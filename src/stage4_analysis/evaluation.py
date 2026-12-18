"""Pixel-level and instance-level nuclei segmentation evaluation metrics."""

import numpy as np


def _validate_pair_shapes(pred, gt, pred_name="pred", gt_name="gt"):
    if not isinstance(pred, np.ndarray) or not isinstance(gt, np.ndarray):
        raise ValueError(f"{pred_name} and {gt_name} must be NumPy arrays")
    if pred.ndim != 2 or gt.ndim != 2:
        raise ValueError(f"{pred_name} and {gt_name} must be 2D arrays")
    if pred.shape != gt.shape:
        raise ValueError(
            f"Shape mismatch: {pred_name} has shape {pred.shape}, "
            f"but {gt_name} has shape {gt.shape}"
        )
    if pred.size == 0:
        raise ValueError("Mask dimensions must be positive")
    if np.iscomplexobj(pred) or np.iscomplexobj(gt):
        raise ValueError("Masks must contain real values")


def _to_bool(mask, name):
    if mask.dtype == np.bool_:
        return mask
    if not np.issubdtype(mask.dtype, np.number) or not np.all(np.isfinite(mask)):
        raise ValueError(f"{name} must contain finite numeric or Boolean values")
    return mask > 0


def _validate_label_map(labels, name):
    if not isinstance(labels, np.ndarray) or labels.ndim != 2:
        raise ValueError(f"{name} must be a 2D NumPy array")
    if labels.dtype == np.bool_:
        raise ValueError(
            f"{name} must be an integer instance-label map, not Boolean"
        )
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype")
    if np.any(labels < 0):
        raise ValueError(f"{name} must contain non-negative integer labels")
    return labels


def evaluate_pixel_level(pred_mask, gt_mask):
    """Compute pixel-level binary segmentation metrics.

    Metrics
    -------
    - Dice coefficient: ``2*TP / (2*TP + FP + FN)``
    - IoU (Jaccard): ``TP / (TP + FP + FN)``
    - Precision: ``TP / (TP + FP)``
    - Recall: ``TP / (TP + FN)``
    - F1-score: ``2 * Precision * Recall / (Precision + Recall)``

    Convention for two completely empty masks (``TP = FP = FN = 0``):
    all five overlap/agreement scores evaluate to ``1.0`` (perfect agreement on
    absence of nuclei). If only one mask is empty, scores evaluate to ``0.0``.

    Parameters
    ----------
    pred_mask : numpy.ndarray
        2D predicted binary or label mask (non-zero treated as foreground).
    gt_mask : numpy.ndarray
        2D ground-truth binary or label mask (non-zero treated as foreground).

    Returns
    -------
    dict
        Structured pixel-level counts and metrics.
    """
    _validate_pair_shapes(pred_mask, gt_mask, "pred_mask", "gt_mask")
    pred = _to_bool(pred_mask, "pred_mask")
    gt = _to_bool(gt_mask, "gt_mask")

    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    tn = int(pred.size - tp - fp - fn)

    if tp == 0 and fp == 0 and fn == 0:
        dice = 1.0
        iou = 1.0
        precision = 1.0
        recall = 1.0
        f1 = 1.0
    else:
        denom_dice = 2 * tp + fp + fn
        denom_iou = tp + fp + fn
        denom_prec = tp + fp
        denom_rec = tp + fn

        dice = float(2.0 * tp / denom_dice) if denom_dice > 0 else 0.0
        iou = float(tp / denom_iou) if denom_iou > 0 else 0.0
        precision = float(tp / denom_prec) if denom_prec > 0 else 0.0
        recall = float(tp / denom_rec) if denom_rec > 0 else 0.0
        f1 = (
            float(2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0.0
            else 0.0
        )

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp_pixels": tp,
        "fp_pixels": fp,
        "fn_pixels": fn,
        "tn_pixels": tn,
        "pred_foreground_pixels": tp + fp,
        "gt_foreground_pixels": tp + fn,
    }


def dice_coefficient(pred_mask, gt_mask):
    """Return pixel-level Dice similarity coefficient."""
    return evaluate_pixel_level(pred_mask, gt_mask)["dice"]


def intersection_over_union(pred_mask, gt_mask):
    """Return pixel-level Intersection over Union (Jaccard index)."""
    return evaluate_pixel_level(pred_mask, gt_mask)["iou"]


def pixel_precision_recall_f1(pred_mask, gt_mask):
    """Return ``(precision, recall, f1)`` at the pixel level."""
    res = evaluate_pixel_level(pred_mask, gt_mask)
    return res["precision"], res["recall"], res["f1"]


def _compute_sparse_instance_overlaps(pred_labels, gt_labels):
    """Build compact instance area vectors and sparse pairwise intersections."""
    _validate_pair_shapes(pred_labels, gt_labels, "pred_labels", "gt_labels")
    pred = _validate_label_map(pred_labels, "pred_labels")
    gt = _validate_label_map(gt_labels, "gt_labels")

    gt_ids = np.unique(gt)
    gt_ids = gt_ids[gt_ids > 0]
    pred_ids = np.unique(pred)
    pred_ids = pred_ids[pred_ids > 0]

    gt_count = int(gt_ids.size)
    pred_count = int(pred_ids.size)

    if gt_count == 0 or pred_count == 0:
        gt_areas = (
            np.bincount(np.searchsorted(gt_ids, gt[gt > 0]), minlength=gt_count)
            if gt_count > 0
            else np.zeros(0, dtype=np.int64)
        )
        pred_areas = (
            np.bincount(
                np.searchsorted(pred_ids, pred[pred > 0]), minlength=pred_count
            )
            if pred_count > 0
            else np.zeros(0, dtype=np.int64)
        )
        return (
            gt_ids,
            pred_ids,
            gt_areas.astype(np.int64),
            pred_areas.astype(np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )

    gt_lut = np.full(int(gt_ids[-1]) + 1, -1, dtype=np.int32)
    gt_lut[gt_ids] = np.arange(gt_count, dtype=np.int32)
    pred_lut = np.full(int(pred_ids[-1]) + 1, -1, dtype=np.int32)
    pred_lut[pred_ids] = np.arange(pred_count, dtype=np.int32)

    gt_idx_map = gt_lut[gt]
    pred_idx_map = pred_lut[pred]

    gt_areas = np.bincount(
        gt_idx_map[gt_idx_map >= 0], minlength=gt_count
    ).astype(np.int64)
    pred_areas = np.bincount(
        pred_idx_map[pred_idx_map >= 0], minlength=pred_count
    ).astype(np.int64)

    both_fg = (gt_idx_map >= 0) & (pred_idx_map >= 0)
    if not np.any(both_fg):
        return (
            gt_ids,
            pred_ids,
            gt_areas,
            pred_areas,
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )

    g_overlap = gt_idx_map[both_fg].astype(np.int64)
    p_overlap = pred_idx_map[both_fg].astype(np.int64)
    packed_keys = g_overlap * pred_count + p_overlap
    unique_keys, inter_counts = np.unique(packed_keys, return_counts=True)

    pair_g = unique_keys // pred_count
    pair_p = unique_keys % pred_count
    return (
        gt_ids,
        pred_ids,
        gt_areas,
        pred_areas,
        pair_g.astype(np.int64),
        pair_p.astype(np.int64),
        inter_counts.astype(np.int64),
    )


def match_instances(pred_labels, gt_labels, iou_threshold=0.5):
    """Perform one-to-one nucleus instance matching between prediction and GT.

    Pairs with ``IoU >= iou_threshold`` (and strictly positive intersection)
    are matched one-to-one in descending IoU order (for ``iou_threshold >= 0.5``,
    pairwise ``IoU > 0.5`` mathematically guarantees unique assignments).

    Parameters
    ----------
    pred_labels : numpy.ndarray
        2D integer predicted instance-label map (``0`` = background).
    gt_labels : numpy.ndarray
        2D integer ground-truth instance-label map (``0`` = background).
    iou_threshold : float, optional
        Minimum instance IoU required for a true-positive match (default ``0.5``).

    Returns
    -------
    dict
        Instance-level counts, precision, recall, F1, mean matched IoU, and
        matched/unmatched instance ID lists.
    """
    if isinstance(iou_threshold, (bool, np.bool_)) or not isinstance(
        iou_threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError("iou_threshold must be a finite number in (0, 1]")
    if not np.isfinite(iou_threshold) or iou_threshold <= 0.0 or iou_threshold > 1.0:
        raise ValueError("iou_threshold must be in the interval (0, 1]")

    (
        gt_ids,
        pred_ids,
        gt_areas,
        pred_areas,
        pair_g,
        pair_p,
        inter_counts,
    ) = _compute_sparse_instance_overlaps(pred_labels, gt_labels)

    gt_count = int(gt_ids.size)
    pred_count = int(pred_ids.size)

    if gt_count == 0 and pred_count == 0:
        return {
            "iou_threshold": float(iou_threshold),
            "gt_instances": 0,
            "pred_instances": 0,
            "tp_instances": 0,
            "fp_instances": 0,
            "fn_instances": 0,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "mean_matched_iou": 1.0,
            "matches": [],
            "unmatched_gt_ids": [],
            "unmatched_pred_ids": [],
        }

    matches = []
    matched_gt = np.zeros(gt_count, dtype=bool)
    matched_pred = np.zeros(pred_count, dtype=bool)

    if inter_counts.size > 0:
        unions = gt_areas[pair_g] + pred_areas[pair_p] - inter_counts
        ious = inter_counts.astype(np.float64) / unions.astype(np.float64)
        eligible = np.flatnonzero(ious >= float(iou_threshold))

        if eligible.size > 0:
            # Sort by descending IoU, descending intersection, ascending IDs.
            order = np.lexsort(
                (
                    pred_ids[pair_p[eligible]],
                    gt_ids[pair_g[eligible]],
                    -inter_counts[eligible],
                    -ious[eligible],
                )
            )
            for idx in eligible[order].tolist():
                g_i = int(pair_g[idx])
                p_i = int(pair_p[idx])
                if matched_gt[g_i] or matched_pred[p_i]:
                    continue
                matched_gt[g_i] = True
                matched_pred[p_i] = True
                matches.append(
                    {
                        "gt_id": int(gt_ids[g_i]),
                        "pred_id": int(pred_ids[p_i]),
                        "iou": float(ious[idx]),
                        "intersection_px": int(inter_counts[idx]),
                        "union_px": int(unions[idx]),
                    }
                )

    tp = len(matches)
    fp = pred_count - tp
    fn = gt_count - tp

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    mean_iou = (
        float(np.mean([item["iou"] for item in matches])) if matches else 0.0
    )

    unmatched_gt_ids = [
        int(gt_ids[i]) for i in range(gt_count) if not matched_gt[i]
    ]
    unmatched_pred_ids = [
        int(pred_ids[i]) for i in range(pred_count) if not matched_pred[i]
    ]

    return {
        "iou_threshold": float(iou_threshold),
        "gt_instances": gt_count,
        "pred_instances": pred_count,
        "tp_instances": tp,
        "fp_instances": fp,
        "fn_instances": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": mean_iou,
        "matches": matches,
        "unmatched_gt_ids": unmatched_gt_ids,
        "unmatched_pred_ids": unmatched_pred_ids,
    }


def compute_aji(pred_labels, gt_labels):
    """Compute the Aggregated Jaccard Index (AJI) of Kumar et al. (2017).

    Follows Algorithm 1 of Kumar et al., *"A Dataset and a Technique for
    Generalized Nuclear Segmentation for Computational Pathology"* (IEEE TMI,
    2017):
    - For each ground-truth nucleus ``G_i``, find the predicted instance ``S_j``
      with maximum ``IoU(G_i, S_j)``.
    - If ``max IoU > 0``, add ``|G_i ∩ S_j|`` to numerator ``C``, add
      ``|G_i ∪ S_j|`` to denominator ``U``, and mark ``S_j`` as used.
      (If ``G_i`` has zero overlap with all predictions, add ``|G_i|`` to ``U``.)
    - Add the pixel area ``|S_k|`` of every unused predicted nucleus ``S_k`` to
      denominator ``U``.
    - Return ``C / U`` (``1.0`` when both masks have zero nuclei; ``0.0`` when
      only one mask is empty).

    Parameters
    ----------
    pred_labels : numpy.ndarray
        2D integer predicted instance-label map (``0`` = background).
    gt_labels : numpy.ndarray
        2D integer ground-truth instance-label map (``0`` = background).

    Returns
    -------
    float
        Aggregated Jaccard Index in ``[0.0, 1.0]``.
    """
    (
        gt_ids,
        pred_ids,
        gt_areas,
        pred_areas,
        pair_g,
        pair_p,
        inter_counts,
    ) = _compute_sparse_instance_overlaps(pred_labels, gt_labels)

    gt_count = int(gt_ids.size)
    pred_count = int(pred_ids.size)

    if gt_count == 0 and pred_count == 0:
        return 1.0
    if gt_count == 0 or pred_count == 0:
        return 0.0

    # Group sparse candidate pairs by GT index.
    unions = gt_areas[pair_g] + pred_areas[pair_p] - inter_counts
    ious = inter_counts.astype(np.float64) / unions.astype(np.float64)

    order = np.argsort(pair_g, kind="stable")
    sorted_g = pair_g[order]
    sorted_p = pair_p[order]
    sorted_inter = inter_counts[order]
    sorted_union = unions[order]
    sorted_iou = ious[order]

    counts_per_gt = np.bincount(sorted_g, minlength=gt_count)
    offsets = np.concatenate(([0], np.cumsum(counts_per_gt)))

    total_inter = 0
    total_union = 0
    used_pred = np.zeros(pred_count, dtype=bool)

    for g_idx in range(gt_count):
        start = int(offsets[g_idx])
        end = int(offsets[g_idx + 1])
        if start == end:
            # Ground-truth nucleus has zero overlap with any prediction.
            total_union += int(gt_areas[g_idx])
            continue

        cand_p = sorted_p[start:end]
        cand_iou = sorted_iou[start:end]
        cand_inter = sorted_inter[start:end]
        cand_union = sorted_union[start:end]

        # Pick argmax IoU; break ties deterministically by smallest pred_id.
        best_local = int(np.lexsort((pred_ids[cand_p], -cand_iou))[0])
        if cand_inter[best_local] <= 0:
            total_union += int(gt_areas[g_idx])
            continue

        chosen_p = int(cand_p[best_local])
        total_inter += int(cand_inter[best_local])
        total_union += int(cand_union[best_local])
        used_pred[chosen_p] = True

    unused_area = int(np.sum(pred_areas[~used_pred]))
    total_union += unused_area

    if total_union <= 0:
        return 0.0
    return float(total_inter / total_union)


def evaluate_instance_level(pred_labels, gt_labels, iou_threshold=0.5):
    """Compute instance-level matching metrics and AJI."""
    matching = match_instances(
        pred_labels, gt_labels, iou_threshold=iou_threshold
    )
    aji_score = compute_aji(pred_labels, gt_labels)
    return {
        "aji": aji_score,
        **matching,
    }


def evaluate_segmentation(pred_labels, gt_labels, iou_threshold=0.5):
    """Evaluate predicted vs. ground-truth segmentation at pixel and instance levels.

    Clearly separates pixel-level binary foreground overlap metrics from
    instance-level nucleus detection/separation metrics.

    Parameters
    ----------
    pred_labels : numpy.ndarray
        2D integer predicted instance-label map (``0`` = background, ``> 0`` =
        individual nucleus IDs).
    gt_labels : numpy.ndarray
        2D integer ground-truth instance-label map (``0`` = background, ``> 0`` =
        individual nucleus IDs).
    iou_threshold : float, optional
        Instance matching IoU threshold (default ``0.5``).

    Returns
    -------
    dict
        ``{
            "pixel_level": {dice, iou, precision, recall, f1, ...},
            "instance_level": {aji, precision, recall, f1, gt_instances, pred_instances, ...},
            "summary": flat dict of key numerical metrics for tables/CSVs,
        }``
    """
    _validate_pair_shapes(pred_labels, gt_labels, "pred_labels", "gt_labels")
    pred = _validate_label_map(pred_labels, "pred_labels")
    gt = _validate_label_map(gt_labels, "gt_labels")

    pixel_metrics = evaluate_pixel_level(pred > 0, gt > 0)
    instance_metrics = evaluate_instance_level(
        pred, gt, iou_threshold=iou_threshold
    )

    summary = {
        "pixel_dice": pixel_metrics["dice"],
        "pixel_iou": pixel_metrics["iou"],
        "pixel_precision": pixel_metrics["precision"],
        "pixel_recall": pixel_metrics["recall"],
        "pixel_f1": pixel_metrics["f1"],
        "aji": instance_metrics["aji"],
        "instance_precision": instance_metrics["precision"],
        "instance_recall": instance_metrics["recall"],
        "instance_f1": instance_metrics["f1"],
        "mean_matched_iou": instance_metrics["mean_matched_iou"],
        "gt_instances": instance_metrics["gt_instances"],
        "pred_instances": instance_metrics["pred_instances"],
        "tp_instances": instance_metrics["tp_instances"],
        "fp_instances": instance_metrics["fp_instances"],
        "fn_instances": instance_metrics["fn_instances"],
    }

    return {
        "pixel_level": pixel_metrics,
        "instance_level": instance_metrics,
        "summary": summary,
    }
