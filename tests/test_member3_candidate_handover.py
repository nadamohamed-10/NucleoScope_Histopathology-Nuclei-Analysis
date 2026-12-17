import csv
import json

import numpy as np
import pytest
from PIL import Image

from experiments.member3_experiments.candidate_handover import (
    CandidateConfiguration,
    export_candidate_outputs,
    run_candidate,
)


def _image_case():
    image = np.zeros((7, 9), dtype=np.uint8)
    image[2:5, 3:6] = 220
    return {
        "source_image": "case-01.tif",
        "normalized_rgb_gray": image,
        "hematoxylin": image,
        "enhanced_hematoxylin": image,
    }


def _configuration():
    return CandidateConfiguration(
        candidate_id="h_otsu_control",
        input_representation="enhanced_hematoxylin",
        threshold_method="otsu",
        foreground="bright",
    )


def test_candidate_outputs_are_reproducible_with_expected_shape_and_polarity():
    image_case = _image_case()
    configuration = _configuration()

    first = run_candidate(image_case, configuration)
    second = run_candidate(image_case, configuration)

    assert first["raw_mask"].shape == image_case["enhanced_hematoxylin"].shape
    assert first["raw_mask"].dtype == np.bool_
    assert first["raw_mask"][3, 4]
    assert not first["raw_mask"][0, 0]
    assert first["labels"].dtype == np.int32
    assert np.array_equal(first["labels"] > 0, first["cleaned_mask"])
    assert np.array_equal(first["raw_mask"], second["raw_mask"])
    assert np.array_equal(first["cleaned_mask"], second["cleaned_mask"])
    assert np.array_equal(first["labels"], second["labels"])


def test_export_maps_source_image_to_masks_labels_and_manifest(tmp_path):
    source_manifest = tmp_path / "stage1.json"
    source_manifest.write_text(
        json.dumps([{"image": "case-01.tif", "status": "success"}]),
        encoding="utf-8",
    )
    output_root = tmp_path / "candidate_handover"
    rows = export_candidate_outputs(
        {"case-01.tif": _image_case()},
        [_configuration()],
        output_root,
        stage1_manifest=source_manifest,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["source_image"] == "case-01.tif"
    assert row["image_id"] == "case-01"
    assert row["candidate_id"] == "h_otsu_control"
    assert row["input_representation"] == "enhanced_hematoxylin"
    assert row["threshold_method"] == "otsu"
    assert row["foreground"] == "bright"

    raw_path = output_root / row["raw_mask"]
    cleaned_path = output_root / row["cleaned_mask"]
    labels_path = output_root / row["labels"]
    raw = np.asarray(Image.open(raw_path))
    cleaned = np.asarray(Image.open(cleaned_path))
    labels = np.load(labels_path)
    assert raw.shape == cleaned.shape == labels.shape == (7, 9)
    assert set(np.unique(raw)).issubset({0, 255})
    assert set(np.unique(cleaned)).issubset({0, 255})
    assert labels.dtype == np.int32
    assert np.array_equal(labels > 0, cleaned > 0)
    assert (output_root / "stage1_processing_manifest.json").is_file()
    assert (output_root / "candidate_definitions.json").is_file()

    with (output_root / "processing_manifest.csv").open(
        "r", newline="", encoding="utf-8"
    ) as source:
        manifest_rows = list(csv.DictReader(source))
    assert manifest_rows[0]["source_image"] == "case-01.tif"
    assert manifest_rows[0]["labels"] == row["labels"]


def test_export_refuses_to_overwrite_an_existing_candidate_directory(tmp_path):
    output_root = tmp_path / "existing"
    output_root.mkdir()
    sentinel = output_root / "keep.txt"
    sentinel.write_text("unchanged", encoding="utf-8")

    with pytest.raises(FileExistsError, match="choose a new path"):
        export_candidate_outputs(
            {"case-01.tif": _image_case()},
            [_configuration()],
            output_root,
            stage1_manifest=tmp_path / "missing-stage1.json",
        )

    assert sentinel.read_text(encoding="utf-8") == "unchanged"


def test_adaptive_export_records_its_local_threshold_parameters(tmp_path):
    source_manifest = tmp_path / "stage1.json"
    source_manifest.write_text("[]", encoding="utf-8")
    configuration = CandidateConfiguration(
        candidate_id="h_adaptive_control",
        input_representation="enhanced_hematoxylin",
        threshold_method="adaptive",
        foreground="bright",
        adaptive_window=3,
        adaptive_offset=2.5,
    )

    rows = export_candidate_outputs(
        {"case-01.tif": _image_case()},
        [configuration],
        tmp_path / "adaptive_handover",
        stage1_manifest=source_manifest,
    )

    assert rows[0]["threshold_value"] == ""
    assert rows[0]["adaptive_window"] == 3
    assert rows[0]["adaptive_offset"] == 2.5
    assert rows[0]["global_threshold"] == ""
    assert rows[0]["input_dtype"] == "uint8"
