"""End-to-end integration tests connecting Member 3 outputs, Stage 4, and GUI controller."""

import numpy as np
import pytest

from src.gui.app import NucleoScopeController
from src.stage4_analysis.pipeline import (
    evaluate_handover_candidate,
    export_stage4_outputs,
    load_member3_candidate_run,
    load_member3_handover_manifest,
    preprocess_custom_rgb_image,
    run_stages_2_to_4_on_case,
)
from src.stage4_analysis.watershed import watershed_segmentation


def test_member3_handover_manifest_loads_all_33_runs():
    rows = load_member3_handover_manifest()
    assert len(rows) == 33
    candidates = {r["candidate_id"] for r in rows}
    images = {r["image_id"] for r in rows}
    assert len(candidates) == 11
    assert images == {
        "TCGA-18-5592-01Z-00-DX1",
        "TCGA-B0-5710-01Z-00-DX1",
        "TCGA-KB-A93J-01A-01-TS1",
    }


def test_stage4_integrates_with_member3_handover_and_splits_touching_nuclei(tmp_path):
    case = load_member3_candidate_run(
        candidate_id="h_clahe_otsu_no_filter_opening3",
        image_id="TCGA-KB-A93J-01A-01-TS1",
    )
    assert case["cleaned_mask"].shape == (1000, 1000)
    assert case["cleaned_mask"].dtype == np.bool_
    assert case["member3_labels"].shape == (1000, 1000)
    assert case["member3_labels"].dtype == np.int32

    ws = watershed_segmentation(
        case["cleaned_mask"],
        intensity_image=case["enhanced_hematoxylin"],
        min_peak_distance=9,
        min_peak_value=2.5,
        smooth_sigma=1.2,
        min_area_px=20,
        compute_features=False,
    )
    assert ws["instance_labels"].shape == (1000, 1000)
    assert ws["instance_labels"].dtype == np.int32
    assert ws["colored_instances"].shape == (1000, 1000, 3)
    # Crowded slide has many merged touching nuclei in Member 3 (730 CCs) that watershed splits (>1100).
    assert ws["instance_count"] > case["member3_component_count"]

    outcome = evaluate_handover_candidate(
        candidate_id="h_clahe_otsu_no_filter_opening3",
        image_id="TCGA-KB-A93J-01A-01-TS1",
        min_peak_distance=9,
        min_peak_value=2.5,
        smooth_sigma=1.2,
        min_area_px=20,
    )
    if outcome["ground_truth"] is not None:
        m3_aji = outcome["member3_evaluation"]["summary"]["aji"]
        ws_aji = outcome["watershed_evaluation"]["summary"]["aji"]
        assert ws_aji > m3_aji + 0.25

    saved = export_stage4_outputs(
        output_dir=tmp_path / "exported",
        image_id=case["image_id"],
        original_rgb=case["original_rgb"],
        member3_mask=case["cleaned_mask"],
        watershed_result=ws,
        gt_data=outcome["ground_truth"],
        evaluation=outcome["watershed_evaluation"],
        member3_component_count=case["member3_component_count"],
        candidate_id="h_clahe_otsu_no_filter_opening3",
    )
    assert saved["watershed_binary_png"].is_file()
    assert saved["watershed_instances_png"].is_file()
    assert saved["watershed_colored_png"].is_file()
    assert saved["report_figure_png"].is_file()


def test_custom_rgb_live_pipeline_and_gui_controller(tmp_path):
    # Create a synthetic H&E-like RGB image (pale pink background, two dark purple touching nuclei).
    rgb = np.full((64, 80, 3), (235, 210, 225), dtype=np.uint8)
    yy, xx = np.ogrid[:64, :80]
    n1 = (yy - 32) ** 2 + (xx - 28) ** 2 <= 10 ** 2
    n2 = (yy - 32) ** 2 + (xx - 43) ** 2 <= 10 ** 2
    rgb[n1 | n2] = (75, 45, 130)

    s1 = preprocess_custom_rgb_image(rgb)
    out = run_stages_2_to_4_on_case(
        s1,
        filter_method="none",
        threshold_method="otsu",
        morphology="fill_holes",
        min_peak_distance=7,
        min_peak_value=2.0,
        smooth_sigma=0.8,
        min_area_px=10,
    )
    assert out["stage3"]["component_count"] == 1
    assert out["stage4"]["instance_count"] == 2

    controller = NucleoScopeController()
    state = controller.run_from_handover(
        candidate_id="h_clahe_otsu_no_filter_opening3",
        image_id="TCGA-18-5592-01Z-00-DX1",
    )
    assert state["watershed"]["instance_count"] > 0
    rows = controller.build_metrics_table_rows()
    assert len(rows) >= 2
    exported = controller.export_current_results(tmp_path / "gui_export")
    assert exported["watershed_colored_png"].is_file()
