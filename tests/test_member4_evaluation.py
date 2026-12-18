"""Unit tests for pixel-level metrics, instance matching, and AJI."""

import numpy as np
import pytest

from src.stage4_analysis.evaluation import (
    compute_aji,
    dice_coefficient,
    evaluate_pixel_level,
    evaluate_segmentation,
    intersection_over_union,
    match_instances,
    pixel_precision_recall_f1,
)


def test_pixel_level_dice_iou_precision_recall_f1_hand_calculated():
    # GT has 4 pixels, Pred has 3 pixels, overlap TP = 2, FP = 1, FN = 2.
    gt = np.array(
        [
            [1, 1, 0],
            [1, 1, 0],
            [0, 0, 0],
        ],
        dtype=np.int32,
    )
    pred = np.array(
        [
            [1, 1, 0],
            [0, 0, 1],
            [0, 0, 0],
        ],
        dtype=np.int32,
    )

    metrics = evaluate_pixel_level(pred, gt)
    assert metrics["tp_pixels"] == 2
    assert metrics["fp_pixels"] == 1
    assert metrics["fn_pixels"] == 2
    assert metrics["tn_pixels"] == 4

    # Dice = 2*2 / (4 + 1 + 2) = 4/7
    # IoU  = 2 / (2 + 1 + 2) = 2/5 = 0.4
    # Prec = 2 / 3
    # Rec  = 2 / 4 = 0.5
    # F1   = 2*(2/3)*0.5 / (2/3 + 0.5) = (2/3) / (7/6) = 4/7
    assert metrics["dice"] == pytest.approx(4.0 / 7.0)
    assert dice_coefficient(pred, gt) == pytest.approx(4.0 / 7.0)
    assert metrics["iou"] == pytest.approx(0.4)
    assert intersection_over_union(pred, gt) == pytest.approx(0.4)
    prec, rec, f1 = pixel_precision_recall_f1(pred, gt)
    assert prec == pytest.approx(2.0 / 3.0)
    assert rec == pytest.approx(0.5)
    assert f1 == pytest.approx(4.0 / 7.0)


def test_pixel_and_instance_metrics_handle_empty_masks_without_zero_division():
    empty_a = np.zeros((6, 6), dtype=np.int32)
    empty_b = np.zeros((6, 6), dtype=np.int32)
    non_empty = np.zeros((6, 6), dtype=np.int32)
    non_empty[2:4, 2:4] = 1

    both_empty = evaluate_segmentation(empty_a, empty_b)
    assert both_empty["pixel_level"]["dice"] == 1.0
    assert both_empty["pixel_level"]["iou"] == 1.0
    assert both_empty["pixel_level"]["precision"] == 1.0
    assert both_empty["pixel_level"]["recall"] == 1.0
    assert both_empty["pixel_level"]["f1"] == 1.0
    assert both_empty["instance_level"]["aji"] == 1.0
    assert both_empty["instance_level"]["f1"] == 1.0

    pred_empty = evaluate_segmentation(empty_a, non_empty)
    assert pred_empty["pixel_level"]["dice"] == 0.0
    assert pred_empty["pixel_level"]["precision"] == 0.0
    assert pred_empty["pixel_level"]["recall"] == 0.0
    assert pred_empty["pixel_level"]["f1"] == 0.0
    assert pred_empty["instance_level"]["aji"] == 0.0
    assert pred_empty["instance_level"]["fn_instances"] == 1
    assert pred_empty["instance_level"]["fp_instances"] == 0

    gt_empty = evaluate_segmentation(non_empty, empty_b)
    assert gt_empty["pixel_level"]["dice"] == 0.0
    assert gt_empty["pixel_level"]["precision"] == 0.0
    assert gt_empty["pixel_level"]["recall"] == 0.0
    assert gt_empty["instance_level"]["aji"] == 0.0
    assert gt_empty["instance_level"]["fp_instances"] == 1
    assert gt_empty["instance_level"]["fn_instances"] == 0


def test_instance_matching_and_aji_penalize_merged_and_spurious_instances():
    gt = np.zeros((8, 12), dtype=np.int32)
    gt[1:5, 1:5] = 1   # Area = 16
    gt[1:5, 5:9] = 2   # Area = 16 (touching GT nucleus 1)

    # Case A: Perfect separation -> AJI = 1.0, Instance F1 = 1.0.
    perfect = gt.copy()
    assert compute_aji(perfect, gt) == pytest.approx(1.0)
    match_perfect = match_instances(perfect, gt, iou_threshold=0.5)
    assert match_perfect["tp_instances"] == 2
    assert match_perfect["fp_instances"] == 0
    assert match_perfect["fn_instances"] == 0
    assert match_perfect["f1"] == pytest.approx(1.0)

    # Case B: Merged prediction (1 component covering both GT nuclei, area = 32)
    # plus 1 false-positive prediction of area = 4 at bottom-right.
    merged_plus_fp = np.zeros((8, 12), dtype=np.int32)
    merged_plus_fp[1:5, 1:9] = 1    # Area = 32; IoU with GT 1 is 16/32 = 0.5, with GT 2 is 16/32 = 0.5
    merged_plus_fp[6:8, 10:12] = 2  # Area = 4; unused false positive

    # Hand-calculated AJI:
    # GT 1 matches Pred 1: C += 16, U += 32 (Pred 1 marked used)
    # GT 2 matches Pred 1: C += 16, U += 32 (Pred 1 already used; merged penalty!)
    # Unused Pred 2 adds area 4 to U -> C = 32, U = 32 + 32 + 4 = 68 -> AJI = 32 / 68.
    assert compute_aji(merged_plus_fp, gt) == pytest.approx(32.0 / 68.0)

    # 1-to-1 matching at IoU >= 0.5 can match Pred 1 to at most ONE GT nucleus!
    # So TP = 1, FP = 1 (Pred 2), FN = 1 (the other GT nucleus) -> Prec = 0.5, Rec = 0.5, F1 = 0.5.
    match_merged = match_instances(merged_plus_fp, gt, iou_threshold=0.5)
    assert match_merged["tp_instances"] == 1
    assert match_merged["fp_instances"] == 1
    assert match_merged["fn_instances"] == 1
    assert match_merged["precision"] == pytest.approx(0.5)
    assert match_merged["recall"] == pytest.approx(0.5)
    assert match_merged["f1"] == pytest.approx(0.5)


def test_aji_handles_unmatched_gt_nucleus_with_zero_overlap():
    gt = np.zeros((6, 8), dtype=np.int32)
    gt[0:2, 0:2] = 1  # Area = 4 (matched perfectly)
    gt[4:6, 6:8] = 2  # Area = 4 (completely missed)

    pred = np.zeros((6, 8), dtype=np.int32)
    pred[0:2, 0:2] = 1  # Area = 4

    # C = 4, U = 4 (for GT 1) + 4 (for missed GT 2) = 8 -> AJI = 0.5
    assert compute_aji(pred, gt) == pytest.approx(0.5)
