"""Unit and real-data tests for MoNuSeg XML annotation parsing and GT masks."""

import numpy as np
from PIL import Image
import pytest

from src.stage4_analysis.annotations import (
    annotations_to_masks,
    find_annotation_xml,
    load_ground_truth_masks,
    parse_monuseg_xml,
    rasterize_polygon,
    save_ground_truth_masks,
)


SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Annotations MicronsPerPixel="0.252000">
  <Annotation Id="1" Type="4" Visible="1">
    <Regions>
      <Region Id="1" Type="1" NegativeROA="0">
        <Vertices>
          <Vertex X="2" Y="2"/>
          <Vertex X="6" Y="2"/>
          <Vertex X="6" Y="6"/>
          <Vertex X="2" Y="6"/>
        </Vertices>
      </Region>
      <Region Id="2" Type="1" NegativeROA="0">
        <Vertices>
          <Vertex X="10" Y="3"/>
          <Vertex X="14" Y="3"/>
          <Vertex X="14" Y="7"/>
          <Vertex X="10" Y="7"/>
        </Vertices>
      </Region>
      <Region Id="3" Type="1" NegativeROA="1">
        <Vertices>
          <Vertex X="0" Y="0"/>
          <Vertex X="3" Y="0"/>
          <Vertex X="3" Y="3"/>
        </Vertices>
      </Region>
      <Region Id="4" Type="1" NegativeROA="0">
        <Vertices>
          <Vertex X="1" Y="1"/>
          <Vertex X="2" Y="2"/>
        </Vertices>
      </Region>
    </Regions>
  </Annotation>
</Annotations>
"""


def test_parse_monuseg_xml_extracts_valid_polygons_and_skips_invalid(tmp_path):
    xml_file = tmp_path / "sample.xml"
    xml_file.write_text(SAMPLE_XML, encoding="utf-8")

    polygons = parse_monuseg_xml(xml_file)

    assert len(polygons) == 2
    assert polygons[0].shape == (4, 2)
    assert polygons[0].dtype == np.float64
    assert np.array_equal(polygons[0][0], np.array([2.0, 2.0]))


def test_parse_monuseg_xml_raises_on_missing_or_malformed_xml(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_monuseg_xml(tmp_path / "missing.xml")

    bad_xml = tmp_path / "corrupt.xml"
    bad_xml.write_text("<Annotations><Unclosed>", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid XML"):
        parse_monuseg_xml(bad_xml)


def test_rasterize_polygon_fills_square_and_clips_to_image_bounds():
    square = np.array([[2, 3], [5, 3], [5, 6], [2, 6]], dtype=np.float64)
    mask = rasterize_polygon(square, (10, 12))

    assert mask.shape == (10, 12)
    assert mask.dtype == np.bool_
    assert mask[3:7, 2:6].all()
    assert int(np.count_nonzero(mask)) == 16

    # Partially out-of-bounds polygon should clip cleanly without crashing.
    clipped = rasterize_polygon(
        np.array([[-4, -4], [2, -4], [2, 2], [-4, 2]]), (8, 8)
    )
    assert clipped.shape == (8, 8)
    assert clipped[:3, :3].all()
    assert not clipped[4:, 4:].any()


def test_annotations_to_masks_handles_touching_and_overlapping_polygons():
    poly1 = np.array([[1, 1], [4, 1], [4, 5], [1, 5]], dtype=np.float64)
    poly2_touching = np.array([[4, 1], [7, 1], [7, 5], [4, 5]], dtype=np.float64)
    poly3_overlapping = np.array([[6, 2], [9, 2], [9, 6], [6, 6]], dtype=np.float64)

    result = annotations_to_masks(
        [poly1, poly2_touching, poly3_overlapping], shape=(10, 12)
    )

    binary = result["binary_mask"]
    labels = result["instance_labels"]
    assert binary.shape == (10, 12)
    assert labels.shape == (10, 12)
    assert binary.dtype == np.bool_
    assert labels.dtype == np.int32
    assert result["instance_count"] == 3
    assert list(np.unique(labels)) == [0, 1, 2, 3]
    assert np.array_equal(binary, labels > 0)


def test_annotations_to_masks_handles_empty_polygon_list():
    result = annotations_to_masks([], shape=(16, 20))
    assert result["instance_count"] == 0
    assert result["binary_mask"].shape == (16, 20)
    assert result["binary_mask"].dtype == np.bool_
    assert not result["binary_mask"].any()
    assert result["instance_labels"].dtype == np.int32
    assert not (result["instance_labels"] > 0).any()


def test_save_ground_truth_masks_preserves_ids_above_255(tmp_path):
    labels = np.zeros((12, 12), dtype=np.int32)
    labels[1:4, 1:4] = 1
    labels[6:10, 6:10] = 512  # Exceeds 8-bit PNG limit (255)
    binary = labels > 0
    colored = np.zeros((12, 12, 3), dtype=np.uint8)
    colored[binary] = (120, 200, 80)

    saved = save_ground_truth_masks(
        binary, labels, tmp_path, "case_high_id", colored_instances=colored
    )

    reloaded_bin = np.asarray(Image.open(saved["binary_png"]))
    reloaded_inst = np.asarray(Image.open(saved["instance_png"]))
    reloaded_npy = np.load(saved["instance_npy"])
    reloaded_col = np.asarray(Image.open(saved["colored_png"]))

    assert set(np.unique(reloaded_bin)).issubset({0, 255})
    assert np.array_equal(reloaded_bin > 0, binary)
    assert np.array_equal(reloaded_inst, labels)
    assert np.array_equal(reloaded_npy, labels)
    assert reloaded_col.shape == (12, 12, 3)


def test_real_monuseg_xml_ground_truth_loading_if_present():
    xml_path = find_annotation_xml("TCGA-18-5592-01Z-00-DX1")
    if xml_path is None:
        pytest.skip("MoNuSeg Dataset/ folder not present on this machine")

    gt = load_ground_truth_masks(xml_path, shape=(1000, 1000))
    assert gt["polygon_count"] == 480
    assert gt["instance_count"] == 480
    assert gt["binary_mask"].shape == (1000, 1000)
    assert gt["binary_mask"].dtype == np.bool_
    assert gt["instance_labels"].shape == (1000, 1000)
    assert gt["instance_labels"].dtype == np.int32
    assert np.array_equal(gt["binary_mask"], gt["instance_labels"] > 0)
