"""Fast, non-blocking Tkinter desktop GUI for NucleoScope (Stages 1–4)."""

from collections import OrderedDict
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)
from matplotlib.figure import Figure
import numpy as np

from src.stage1_preprocessing.color_processing import to_uint8
from src.stage1_preprocessing.io_utils import load_image
from src.stage2_filtering.filtering import gaussian_filter, median_filter
from src.stage4_analysis.annotations import (
    find_annotation_xml,
    load_ground_truth_masks,
)
from src.stage4_analysis.distance_transform import euclidean_distance_transform
from src.stage4_analysis.evaluation import evaluate_segmentation
from src.stage4_analysis.pipeline import (
    MEMBER3_HANDOVER_DIR,
    MEMBER4_RESULTS_DIR,
    STAGE1_RESULTS_DIR,
    _segment_stage3_without_features,
    export_stage4_outputs,
    list_stage1_image_ids,
    load_member3_candidate_run,
    load_member3_handover_manifest,
    load_stage1_case,
    preprocess_custom_rgb_image,
)
from src.stage4_analysis.visualization import (
    create_contour_overlay,
    create_error_map,
    render_watershed_mask_with_splits,
)
from src.stage4_analysis.watershed import (
    _fill_small_holes,
    _filter_small_components,
    colorize_instances,
    watershed_segmentation,
)


class _LRUCache(OrderedDict):
    def __init__(self, maxsize=8):
        super().__init__()
        self.maxsize = maxsize

    def get_item(self, key):
        if key not in self:
            return None
        self.move_to_end(key)
        return self[key]

    def put_item(self, key, value):
        if key in self:
            self.move_to_end(key)
        self[key] = value
        while len(self) > self.maxsize:
            self.popitem(last=False)


class NucleoScopeController:
    """High-speed, cached controller managing Stage 1–4 pipeline state & export."""

    def __init__(
        self,
        stage1_root=STAGE1_RESULTS_DIR,
        handover_root=MEMBER3_HANDOVER_DIR,
        dataset_root=None,
    ):
        self.stage1_root = Path(stage1_root)
        self.handover_root = Path(handover_root)
        self.dataset_root = dataset_root
        self.gt_disk_cache_dir = MEMBER4_RESULTS_DIR / ".gt_cache"

        self.available_stage1_ids = list_stage1_image_ids(self.stage1_root)
        self.handover_rows = (
            load_member3_handover_manifest(self.handover_root)
            if (self.handover_root / "processing_manifest.csv").is_file()
            else []
        )
        seen_cands = []
        for row in self.handover_rows:
            cid = row["candidate_id"]
            if cid not in seen_cands:
                seen_cands.append(cid)
        self.handover_candidates = seen_cands
        self.handover_images = sorted(
            {row["image_id"] for row in self.handover_rows}
        )

        # Multi-tier RAM caches so parameter tweaks take ~0.2–0.4s instead of 6–12s!
        self._stage1_cache = _LRUCache(maxsize=6)
        self._stage2_filter_cache = _LRUCache(maxsize=8)
        self._stage3_cache = _LRUCache(maxsize=8)
        self._edt_cache = _LRUCache(maxsize=8)
        self._gt_ram_cache = _LRUCache(maxsize=8)
        self._m3_eval_cache = _LRUCache(maxsize=12)

        self.current_state = None

    def _get_stage1_cached(self, image_path_or_id):
        path_candidate = Path(str(image_path_or_id))
        if path_candidate.is_file():
            key = ("file", str(path_candidate.resolve()))
            cached = self._stage1_cache.get_item(key)
            if cached is not None:
                return cached
            stem = path_candidate.stem
            if stem in self.available_stage1_ids:
                s1 = load_stage1_case(
                    stem,
                    stage1_root=self.stage1_root,
                    dataset_root=self.dataset_root,
                )
                s1["original_rgb"] = load_image(path_candidate)
            else:
                rgb = load_image(path_candidate)
                s1 = {
                    "image_id": stem,
                    **preprocess_custom_rgb_image(rgb, self.stage1_root),
                }
            self._stage1_cache.put_item(key, s1)
            return s1

        stem = path_candidate.stem
        key = ("id", stem)
        cached = self._stage1_cache.get_item(key)
        if cached is not None:
            return cached
        s1 = load_stage1_case(
            stem,
            stage1_root=self.stage1_root,
            dataset_root=self.dataset_root,
        )
        self._stage1_cache.put_item(key, s1)
        return s1

    def _get_ground_truth(self, image_id, shape, xml_path=None):
        if xml_path is not None:
            resolved = Path(xml_path)
            if not resolved.is_file():
                return None
            use_disk_cache = False
        else:
            resolved = find_annotation_xml(
                image_id, dataset_root=self.dataset_root
            )
            if resolved is None or not resolved.is_file():
                return None
            use_disk_cache = True

        ram_key = (str(resolved.resolve()), tuple(shape))
        cached = self._gt_ram_cache.get_item(ram_key)
        if cached is not None:
            return cached

        # Fast disk cache (.npz) cuts XML GT loading from ~1.8s down to ~0.015s!
        disk_path = (
            self.gt_disk_cache_dir
            / f"{Path(image_id).stem}_{shape[0]}x{shape[1]}.npz"
        )
        if use_disk_cache and disk_path.is_file():
            try:
                with np.load(disk_path) as z:
                    inst_labels = np.asarray(
                        z["instance_labels"], dtype=np.int32
                    )
                    inst_count = int(z["instance_count"])
                gt_data = {
                    "xml_path": str(resolved),
                    "polygons": [],
                    "polygon_count": inst_count,
                    "binary_mask": inst_labels > 0,
                    "instance_labels": inst_labels,
                    "instance_count": inst_count,
                    "colored_instances": colorize_instances(
                        inst_labels, draw_boundaries=True
                    ),
                }
                self._gt_ram_cache.put_item(ram_key, gt_data)
                return gt_data
            except Exception:
                pass

        gt_data = load_ground_truth_masks(resolved, shape=shape)
        gt_data["colored_instances"] = colorize_instances(
            gt_data["instance_labels"], draw_boundaries=True
        )
        if use_disk_cache:
            try:
                self.gt_disk_cache_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    disk_path,
                    instance_labels=gt_data["instance_labels"],
                    instance_count=np.int32(gt_data["instance_count"]),
                )
            except Exception:
                pass

        self._gt_ram_cache.put_item(ram_key, gt_data)
        return gt_data

    def _get_edt_cached(self, stage3_key, cleaned_mask, min_area_px):
        edt_key = (*stage3_key, int(min_area_px))
        cached = self._edt_cache.get_item(edt_key)
        if cached is not None:
            return cached
        cleaned_fg = _filter_small_components(
            cleaned_mask, min_area_px=int(min_area_px), connectivity=8
        )
        if np.any(cleaned_fg):
            edt_domain = _fill_small_holes(cleaned_fg, max_hole_area=64)
            dist_map = euclidean_distance_transform(
                edt_domain, pad_border=False
            )
        else:
            edt_domain = cleaned_fg
            dist_map = np.zeros(cleaned_mask.shape, dtype=np.float64)
        bundle = (cleaned_fg, edt_domain, dist_map)
        self._edt_cache.put_item(edt_key, bundle)
        return bundle

    def run_from_handover(
        self,
        candidate_id,
        image_id,
        min_peak_distance=9,
        min_peak_value=2.5,
        smooth_sigma=1.2,
        min_area_px=20,
        xml_path=None,
    ):
        """Load a precomputed Member 3 handover candidate and run fast Stage 4."""
        stem = Path(str(image_id)).stem
        s3_key = ("handover", stem, candidate_id)
        case = self._stage3_cache.get_item(s3_key)
        if case is None:
            case = load_member3_candidate_run(
                candidate_id=candidate_id,
                image_id=stem,
                handover_root=self.handover_root,
                stage1_root=self.stage1_root,
                dataset_root=self.dataset_root,
            )
            self._stage3_cache.put_item(s3_key, case)

        cleaned_fg, edt_domain, dist_map = self._get_edt_cached(
            s3_key, case["cleaned_mask"], min_area_px
        )
        ws_out = watershed_segmentation(
            case["cleaned_mask"],
            intensity_image=case["enhanced_hematoxylin"],
            min_peak_distance=int(min_peak_distance),
            min_peak_value=float(min_peak_value),
            smooth_sigma=float(smooth_sigma),
            min_area_px=int(min_area_px),
            compute_features=False,
            precomputed_cleaned_fg=cleaned_fg,
            precomputed_edt_domain=edt_domain,
            precomputed_distance_map=dist_map,
        )
        gt_data = self._get_ground_truth(
            case["image_id"], case["cleaned_mask"].shape, xml_path=xml_path
        )

        m3_eval = None
        ws_eval = None
        if gt_data is not None:
            m3_eval_key = (*s3_key, gt_data["xml_path"])
            m3_eval = self._m3_eval_cache.get_item(m3_eval_key)
            if m3_eval is None:
                m3_eval = evaluate_segmentation(
                    case["member3_labels"], gt_data["instance_labels"]
                )
                self._m3_eval_cache.put_item(m3_eval_key, m3_eval)
            ws_eval = evaluate_segmentation(
                ws_out["instance_labels"], gt_data["instance_labels"]
            )

        self.current_state = {
            "mode": "handover",
            "image_id": case["image_id"],
            "recipe_label": candidate_id,
            "watershed_params": {
                "min_peak_distance": int(min_peak_distance),
                "min_peak_value": float(min_peak_value),
                "smooth_sigma": float(smooth_sigma),
                "min_area_px": int(min_area_px),
            },
            "original_rgb": case["original_rgb"],
            "normalized_rgb": case["normalized_rgb"],
            "hematoxylin_uint8": case["hematoxylin_uint8"],
            "enhanced_hematoxylin": case["enhanced_hematoxylin"],
            "filtered_image": case["enhanced_hematoxylin"],
            "member3_raw_mask": case["raw_mask"],
            "member3_cleaned_mask": case["cleaned_mask"],
            "member3_labels": case["member3_labels"],
            "member3_component_count": case["member3_component_count"],
            "watershed": ws_out,
            "ground_truth": gt_data,
            "member3_evaluation": m3_eval,
            "watershed_evaluation": ws_eval,
        }
        return self.current_state

    def run_live_image(
        self,
        image_path_or_id,
        input_representation="enhanced_hematoxylin",
        filter_method="none",
        threshold_method="otsu",
        threshold_value=128.0,
        morphology="opening",
        min_peak_distance=9,
        min_peak_value=2.5,
        smooth_sigma=1.2,
        min_area_px=20,
        xml_path=None,
    ):
        """Process any of the 37 Stage 1 slides or a custom image with multi-stage caching."""
        s1 = self._get_stage1_cached(image_path_or_id)
        stem = s1["image_id"]
        id_token = (
            str(Path(str(image_path_or_id)).resolve())
            if Path(str(image_path_or_id)).is_file()
            else stem
        )

        # Cache Stage 2 filtering so changing Stage 3 or Stage 4 controls never re-runs slow 2D loops!
        s2_key = (id_token, input_representation, filter_method)
        filtered = self._stage2_filter_cache.get_item(s2_key)
        if filtered is None:
            rep_map = {
                "enhanced_hematoxylin": s1["enhanced_hematoxylin"],
                "hematoxylin": s1.get("hematoxylin_uint8"),
                "normalized_rgb_gray": s1["normalized_rgb_gray"],
            }
            source = rep_map.get(input_representation)
            if source is None:
                raise ValueError(
                    f"Input representation {input_representation!r} unavailable"
                )
            if filter_method == "none":
                filtered = source.copy()
            elif filter_method == "median":
                filtered = to_uint8(median_filter(source, size=3))
            elif filter_method == "gaussian":
                filtered = to_uint8(
                    gaussian_filter(source, size=3, sigma=0.8)
                )
            else:
                raise ValueError(f"Unsupported filter_method: {filter_method}")
            self._stage2_filter_cache.put_item(s2_key, filtered)

        # Cache Stage 3 mask + connected components so changing Watershed sliders skips Stage 3!
        s3_key = (
            *s2_key,
            threshold_method,
            float(threshold_value),
            morphology,
        )
        s3 = self._stage3_cache.get_item(s3_key)
        if s3 is None:
            foreground = (
                "dark"
                if input_representation == "normalized_rgb_gray"
                else "bright"
            )
            s3 = _segment_stage3_without_features(
                filtered,
                threshold_method=threshold_method,
                foreground=foreground,
                threshold_value=float(threshold_value),
                morphology=morphology,
            )
            self._stage3_cache.put_item(s3_key, s3)

        cleaned_fg, edt_domain, dist_map = self._get_edt_cached(
            s3_key, s3["cleaned_mask"], min_area_px
        )
        s4 = watershed_segmentation(
            s3["cleaned_mask"],
            intensity_image=s1["enhanced_hematoxylin"],
            min_peak_distance=int(min_peak_distance),
            min_peak_value=float(min_peak_value),
            smooth_sigma=float(smooth_sigma),
            min_area_px=int(min_area_px),
            compute_features=False,
            precomputed_cleaned_fg=cleaned_fg,
            precomputed_edt_domain=edt_domain,
            precomputed_distance_map=dist_map,
        )

        gt_data = self._get_ground_truth(
            stem, s3["cleaned_mask"].shape, xml_path=xml_path
        )

        m3_eval = None
        ws_eval = None
        if gt_data is not None:
            m3_eval_key = (*s3_key, gt_data["xml_path"])
            m3_eval = self._m3_eval_cache.get_item(m3_eval_key)
            if m3_eval is None:
                m3_eval = evaluate_segmentation(
                    s3["labels"], gt_data["instance_labels"]
                )
                self._m3_eval_cache.put_item(m3_eval_key, m3_eval)
            ws_eval = evaluate_segmentation(
                s4["instance_labels"], gt_data["instance_labels"]
            )

        recipe_label = (
            f"live_{input_representation}_{filter_method}_"
            f"{threshold_method}_{morphology}"
        )
        self.current_state = {
            "mode": "live",
            "image_id": stem,
            "recipe_label": recipe_label,
            "watershed_params": {
                "min_peak_distance": int(min_peak_distance),
                "min_peak_value": float(min_peak_value),
                "smooth_sigma": float(smooth_sigma),
                "min_area_px": int(min_area_px),
            },
            "original_rgb": s1["original_rgb"],
            "normalized_rgb": s1["normalized_rgb"],
            "hematoxylin_uint8": s1.get("hematoxylin_uint8"),
            "enhanced_hematoxylin": s1["enhanced_hematoxylin"],
            "filtered_image": filtered,
            "member3_raw_mask": s3["raw_mask"],
            "member3_cleaned_mask": s3["cleaned_mask"],
            "member3_labels": s3["labels"],
            "member3_component_count": s3["component_count"],
            "watershed": s4,
            "ground_truth": gt_data,
            "member3_evaluation": m3_eval,
            "watershed_evaluation": ws_eval,
        }
        return self.current_state

    def build_metrics_table_rows(self):
        """Format current evaluation metrics into table rows for display."""
        if self.current_state is None:
            return []

        state = self.current_state
        rows = [
            (
                "Count",
                "Detected Components / Nuclei Instances",
                str(state["member3_component_count"]),
                str(state["watershed"]["instance_count"]),
                (
                    f"GT = {state['ground_truth']['instance_count']}"
                    if state["ground_truth"] is not None
                    else "No GT XML"
                ),
            )
        ]

        if state["watershed_evaluation"] is None:
            fg_m3 = float(np.mean(state["member3_cleaned_mask"]))
            fg_ws = float(np.mean(state["watershed"]["binary_mask"]))
            rows.append(
                (
                    "Diagnostic",
                    "Foreground Area Fraction",
                    f"{fg_m3:.4f}",
                    f"{fg_ws:.4f}",
                    "No XML Loaded",
                )
            )
            return rows

        m3_s = state["member3_evaluation"]["summary"]
        ws_s = state["watershed_evaluation"]["summary"]
        metric_specs = (
            ("Pixel-Level", "Dice Coefficient", "pixel_dice"),
            ("Pixel-Level", "Intersection over Union (IoU)", "pixel_iou"),
            ("Pixel-Level", "Pixel Precision", "pixel_precision"),
            ("Pixel-Level", "Pixel Recall", "pixel_recall"),
            ("Pixel-Level", "Pixel F1-Score", "pixel_f1"),
            ("Instance-Level", "Aggregated Jaccard Index (AJI)", "aji"),
            ("Instance-Level", "Instance Precision (IoU>=0.5)", "instance_precision"),
            ("Instance-Level", "Instance Recall (IoU>=0.5)", "instance_recall"),
            ("Instance-Level", "Instance F1-Score (IoU>=0.5)", "instance_f1"),
            ("Instance-Level", "Mean Matched Nucleus IoU", "mean_matched_iou"),
        )
        for level, label, key in metric_specs:
            v3 = m3_s[key]
            v4 = ws_s[key]
            delta = v4 - v3
            rows.append(
                (level, label, f"{v3:.4f}", f"{v4:.4f}", f"{delta:+.4f}")
            )
        return rows

    def export_current_results(self, output_dir=None):
        """Export masks, visualizations, and metrics for the active state."""
        if self.current_state is None:
            raise RuntimeError("No processed image available to export.")

        state = self.current_state
        if output_dir is None:
            output_dir = (
                MEMBER4_RESULTS_DIR
                / "gui_exports"
                / f"{state['image_id']}_{state['recipe_label']}"
            )
        return export_stage4_outputs(
            output_dir=output_dir,
            image_id=state["image_id"],
            original_rgb=state["original_rgb"],
            member3_mask=state["member3_cleaned_mask"],
            watershed_result=state["watershed"],
            gt_data=state["ground_truth"],
            evaluation=state["watershed_evaluation"],
            member3_component_count=state["member3_component_count"],
            candidate_id=state["recipe_label"],
        )


HELP_INSTRUCTIONS = """HOW TO USE THE NUCLEOSCOPE GUI
==================================================

1. SELECT ANY IMAGE (Step 1 Box):
   - Use the dropdown to pick ANY of the 37 MoNuSeg slides!
     (Slides marked [Handover + GT] also have Member 3's 11 pre-saved masks.)
   - Selecting a slide runs automatically in the background without freezing!
   - Or click 'Browse Custom Image...' to load any .tif / .png file from disk.

2. CHOOSE MASK MODE (Step 2 Box):
   - 'Live Pipeline (All 37 Slides)': Change Input Channel, Filter, Threshold,
     and Morphology freely on ANY slide.
   - 'Member 3 Saved Handover (3 Slides)': Loads one of Member 3's 11 exact
     pre-saved masks from results/member3/candidate_handover_v1/.

3. TUNE WATERSHED PARAMETERS (Step 3 Box):
   - Min Peak Distance (px): Minimum spacing between two nuclei centers.
     * Smaller (e.g. 5-7) = splits more clumps (more nuclei detected).
     * Larger  (e.g. 12-18) = fewer splits (merges close peaks).
   - Min Peak Height (px): Minimum radius required to split a clump.
   - EDT Smooth Sigma: Smooths boundary bumps before finding centers.
   - Min Nucleus Area (px): Removes tiny noise specks smaller than N pixels.

4. FAST, NON-BLOCKING UPDATES:
   - Intermediate stages (Stage 1, Stage 2, Stage 3, Distance Transform, and
     XML Ground Truth) are cached automatically, so adjusting Watershed
     parameters updates in ~0.3–0.5 seconds!

5. INSPECTING TABS & EXPORTING:
   - Switch between the 3 tabs at the top-right to view Watershed results,
     Ground-Truth / Error Maps (TP/FP/FN), and Stage 1–2 Preprocessing.
   - Use the magnifying-glass icon above any plot to zoom into nuclei!
   - Click 'Export All Masks, Figures & CSV...' to save everything to disk.
"""


def _seed_overlay_rgb(distance_map, markers):
    """Fast pure-NumPy magma-style distance + cyan marker visualization (avoids slow scatter)."""
    max_d = float(np.max(distance_map))
    norm = distance_map / max_d if max_d > 0 else np.zeros_like(distance_map)
    # Warm magma-inspired perceptual ramp in vectorized uint8 RGB.
    r = np.clip(np.rint(255.0 * np.power(norm, 0.65)), 0, 255).astype(np.uint8)
    g = np.clip(np.rint(210.0 * np.power(norm, 1.55)), 0, 255).astype(np.uint8)
    b = np.clip(
        np.rint(180.0 * np.sin(np.clip(norm, 0.0, 1.0) * np.pi * 0.85)),
        0,
        255,
    ).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=2)

    # Stamp crisp 3x3 cyan dots on marker coordinates in <1 ms (vs 150 ms Matplotlib scatter).
    ys, xs = np.nonzero(markers > 0)
    if ys.size > 0:
        h, w = markers.shape
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy = np.clip(ys + dy, 0, h - 1)
                xx = np.clip(xs + dx, 0, w - 1)
                rgb[yy, xx] = (0, 255, 255)
    return rgb


class NucleoScopeApp:
    """Responsive, non-blocking Tkinter GUI with persistent canvases and lazy tabs."""

    def __init__(self, root, controller=None, async_execution=True):
        self.root = root
        self.root.title(
            "NucleoScope — Histopathology Nuclei Analysis & Evaluation (Stages 1–4)"
        )
        self.root.geometry("1440x900")
        self.root.minsize(1180, 760)

        self.controller = controller or NucleoScopeController()
        self.async_execution = async_execution
        self.custom_image_path = None
        self.custom_xml_path = None
        self._building_ui = True
        self._debounce_after_id = None
        self._job_generation = 0
        self._dirty_tabs = {0: True, 1: True, 2: True}

        self._build_slide_choices()
        self._build_variables()
        self._build_layout()
        self._update_mode_widget_states()
        self._building_ui = False

        if self._slide_display_values:
            if self.async_execution:
                self.root.after(40, self.run_current_selection)
            else:
                self.run_current_selection()

    def _build_slide_choices(self):
        handover_set = set(self.controller.handover_images)
        all_ids = list(self.controller.available_stage1_ids)
        for hid in self.controller.handover_images:
            if hid not in all_ids:
                all_ids.append(hid)

        ordered_ids = sorted(
            all_ids, key=lambda s: (0 if s in handover_set else 1, s)
        )
        self._display_to_id = {}
        self._id_to_display = {}
        self._slide_display_values = []
        for sid in ordered_ids:
            label = (
                f"{sid}  [Handover + GT]"
                if sid in handover_set
                else f"{sid}  [Live + GT]"
            )
            self._display_to_id[label] = sid
            self._id_to_display[sid] = label
            self._slide_display_values.append(label)

    def _selected_slide_id(self):
        disp = self.slide_choice_var.get()
        if disp in self._display_to_id:
            return self._display_to_id[disp]
        return disp.split()[0] if disp else ""

    def _build_variables(self):
        default_id = (
            "TCGA-KB-A93J-01A-01-TS1"
            if "TCGA-KB-A93J-01A-01-TS1" in self._id_to_display
            else (
                next(iter(self._id_to_display))
                if self._id_to_display
                else ""
            )
        )
        self.slide_choice_var = tk.StringVar(
            value=self._id_to_display.get(default_id, "")
        )
        self.pipeline_mode_var = tk.StringVar(value="live")

        default_cand = (
            "h_raw_otsu_no_filter_no_morphology"
            if "h_raw_otsu_no_filter_no_morphology"
            in self.controller.handover_candidates
            else (
                self.controller.handover_candidates[0]
                if self.controller.handover_candidates
                else ""
            )
        )
        self.handover_cand_var = tk.StringVar(value=default_cand)

        self.input_rep_var = tk.StringVar(value="hematoxylin")
        self.filter_var = tk.StringVar(value="none")
        self.threshold_var = tk.StringVar(value="otsu")
        self.global_thresh_val_var = tk.DoubleVar(value=128.0)
        self.morphology_var = tk.StringVar(value="none")

        self.peak_dist_var = tk.IntVar(value=9)
        self.peak_val_var = tk.DoubleVar(value=2.5)
        self.smooth_sigma_var = tk.DoubleVar(value=1.2)
        self.min_area_var = tk.IntVar(value=20)

        self.active_file_var = tk.StringVar(
            value="Source: MoNuSeg Dataset (37 slides)"
        )
        self.status_var = tk.StringVar(value="Initializing...")

    def _build_layout(self):
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        sidebar = ttk.Frame(main_pane, width=370, padding=8)
        main_pane.add(sidebar, weight=0)

        right_pane = ttk.PanedWindow(main_pane, orient=tk.VERTICAL)
        main_pane.add(right_pane, weight=1)

        top_bar = ttk.Frame(sidebar)
        top_bar.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(
            top_bar,
            text="NucleoScope Control Panel",
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT)
        ttk.Button(
            top_bar,
            text="? How to Use",
            command=self._show_help,
            width=13,
        ).pack(side=tk.RIGHT)

        # --- STEP 1 ---
        step1_box = ttk.LabelFrame(
            sidebar,
            text="Step 1: Select Slide (37 MoNuSeg Slides) or Custom File",
            padding=8,
        )
        step1_box.pack(fill=tk.X, pady=(0, 8))

        self.slide_combo = ttk.Combobox(
            step1_box,
            textvariable=self.slide_choice_var,
            values=self._slide_display_values,
            state="readonly",
        )
        self.slide_combo.pack(fill=tk.X, pady=(0, 6))
        self.slide_combo.bind("<<ComboboxSelected>>", self._on_slide_selected)

        browse_row = ttk.Frame(step1_box)
        browse_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(
            browse_row,
            text="Browse Custom Image...",
            command=self._on_browse_image,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        ttk.Button(
            browse_row,
            text="Browse GT XML...",
            command=self._on_browse_xml,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))

        ttk.Label(
            step1_box,
            textvariable=self.active_file_var,
            font=("Segoe UI", 8),
            foreground="#444444",
            wraplength=330,
        ).pack(anchor=tk.W)

        # --- STEP 2 ---
        step2_box = ttk.LabelFrame(
            sidebar, text="Step 2: Stages 1–3 Binary Mask Settings", padding=8
        )
        step2_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Radiobutton(
            step2_box,
            text="Live Pipeline (Works on ALL 37 Slides & Custom Files)",
            variable=self.pipeline_mode_var,
            value="live",
            command=self._on_mode_changed,
        ).pack(anchor=tk.W)

        live_grid = ttk.Frame(step2_box, padding=(16, 4, 0, 6))
        live_grid.pack(fill=tk.X)

        ttk.Label(live_grid, text="Input Channel:").grid(
            row=0, column=0, sticky=tk.W, pady=2
        )
        self.input_rep_combo = ttk.Combobox(
            live_grid,
            textvariable=self.input_rep_var,
            values=("hematoxylin", "enhanced_hematoxylin", "normalized_rgb_gray"),
            state="readonly",
            width=20,
        )
        self.input_rep_combo.grid(row=0, column=1, sticky=tk.EW, pady=2, padx=(6, 0))
        self.input_rep_combo.bind("<<ComboboxSelected>>", lambda _e: self.schedule_update(50))

        ttk.Label(live_grid, text="Stage 2 Filter:").grid(
            row=1, column=0, sticky=tk.W, pady=2
        )
        self.filter_combo = ttk.Combobox(
            live_grid,
            textvariable=self.filter_var,
            values=("none", "gaussian", "median"),
            state="readonly",
            width=20,
        )
        self.filter_combo.grid(row=1, column=1, sticky=tk.EW, pady=2, padx=(6, 0))
        self.filter_combo.bind("<<ComboboxSelected>>", lambda _e: self.schedule_update(50))

        ttk.Label(live_grid, text="Stage 3 Threshold:").grid(
            row=2, column=0, sticky=tk.W, pady=2
        )
        self.threshold_combo = ttk.Combobox(
            live_grid,
            textvariable=self.threshold_var,
            values=("otsu", "global", "adaptive"),
            state="readonly",
            width=20,
        )
        self.threshold_combo.grid(row=2, column=1, sticky=tk.EW, pady=2, padx=(6, 0))
        self.threshold_combo.bind("<<ComboboxSelected>>", lambda _e: self.schedule_update(50))

        ttk.Label(live_grid, text="Stage 3 Morphology:").grid(
            row=3, column=0, sticky=tk.W, pady=2
        )
        self.morph_combo = ttk.Combobox(
            live_grid,
            textvariable=self.morphology_var,
            values=("none", "fill_holes", "opening", "closing", "opening_closing"),
            state="readonly",
            width=20,
        )
        self.morph_combo.grid(row=3, column=1, sticky=tk.EW, pady=2, padx=(6, 0))
        self.morph_combo.bind("<<ComboboxSelected>>", lambda _e: self.schedule_update(50))
        live_grid.columnconfigure(1, weight=1)

        self.handover_radio = ttk.Radiobutton(
            step2_box,
            text="Member 3 Saved Handover Mask (3 Handover Slides Only)",
            variable=self.pipeline_mode_var,
            value="handover",
            command=self._on_mode_changed,
        )
        self.handover_radio.pack(anchor=tk.W, pady=(4, 2))

        handover_sub = ttk.Frame(step2_box, padding=(16, 2, 0, 2))
        handover_sub.pack(fill=tk.X)
        self.handover_cand_combo = ttk.Combobox(
            handover_sub,
            textvariable=self.handover_cand_var,
            values=self.controller.handover_candidates,
            state="readonly",
        )
        self.handover_cand_combo.pack(fill=tk.X)
        self.handover_cand_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self.schedule_update(50)
        )

        # --- STEP 3 ---
        step3_box = ttk.LabelFrame(
            sidebar, text="Step 3: Stage 4 Watershed Parameters", padding=8
        )
        step3_box.pack(fill=tk.X, pady=(0, 8))

        ws_grid = ttk.Frame(step3_box)
        ws_grid.pack(fill=tk.X)

        ttk.Label(ws_grid, text="Min Peak Distance (px) [1–35]:").grid(
            row=0, column=0, sticky=tk.W, pady=2
        )
        sp1 = ttk.Spinbox(
            ws_grid,
            from_=1,
            to=35,
            increment=1,
            textvariable=self.peak_dist_var,
            width=8,
            command=lambda: self.schedule_update(180),
        )
        sp1.grid(row=0, column=1, sticky=tk.E, pady=2)
        sp1.bind("<Return>", lambda _e: self.run_current_selection())

        ttk.Label(ws_grid, text="Min Peak Height (px) [0.5–15]:").grid(
            row=1, column=0, sticky=tk.W, pady=2
        )
        sp2 = ttk.Spinbox(
            ws_grid,
            from_=0.5,
            to=15.0,
            increment=0.5,
            textvariable=self.peak_val_var,
            width=8,
            command=lambda: self.schedule_update(180),
        )
        sp2.grid(row=1, column=1, sticky=tk.E, pady=2)
        sp2.bind("<Return>", lambda _e: self.run_current_selection())

        ttk.Label(ws_grid, text="EDT Smooth Sigma [0.0–5.0]:").grid(
            row=2, column=0, sticky=tk.W, pady=2
        )
        sp3 = ttk.Spinbox(
            ws_grid,
            from_=0.0,
            to=5.0,
            increment=0.2,
            textvariable=self.smooth_sigma_var,
            width=8,
            command=lambda: self.schedule_update(180),
        )
        sp3.grid(row=2, column=1, sticky=tk.E, pady=2)
        sp3.bind("<Return>", lambda _e: self.run_current_selection())

        ttk.Label(ws_grid, text="Min Nucleus Area (px) [0–200]:").grid(
            row=3, column=0, sticky=tk.W, pady=2
        )
        sp4 = ttk.Spinbox(
            ws_grid,
            from_=0,
            to=200,
            increment=5,
            textvariable=self.min_area_var,
            width=8,
            command=lambda: self.schedule_update(180),
        )
        sp4.grid(row=3, column=1, sticky=tk.E, pady=2)
        sp4.bind("<Return>", lambda _e: self.run_current_selection())
        ws_grid.columnconfigure(0, weight=1)

        # --- Actions ---
        action_box = ttk.Frame(sidebar)
        action_box.pack(fill=tk.X, pady=(2, 6))

        self.apply_btn = tk.Button(
            action_box,
            text="▶ APPLY & UPDATE RESULTS",
            command=self.run_current_selection,
            bg="#1b6ca8",
            fg="white",
            activebackground="#145382",
            activeforeground="white",
            font=("Segoe UI", 9, "bold"),
            pady=6,
            relief=tk.RAISED,
        )
        self.apply_btn.pack(fill=tk.X, pady=(0, 6))

        ttk.Button(
            action_box,
            text="Export All Masks, Figures & CSV/JSON...",
            command=self._on_export,
        ).pack(fill=tk.X)

        status_frame = ttk.LabelFrame(sidebar, text="Live Status", padding=6)
        status_frame.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(
            status_frame,
            textvariable=self.status_var,
            wraplength=330,
            foreground="#0f5132",
            font=("Segoe UI", 8, "bold"),
        ).pack(fill=tk.X)

        # --- Right Top: 3 Persistent-Canvas Visual Tabs ---
        self.notebook = ttk.Notebook(right_pane)
        right_pane.add(self.notebook, weight=3)

        self.tab_stages34 = self._create_persistent_4panel_tab(
            "1. Stage 3 Mask vs. Stage 4 Watershed (Main View)"
        )
        self.tab_eval = self._create_persistent_4panel_tab(
            "2. Ground Truth, Contour Overlay & TP/FP/FN Error Map"
        )
        self.tab_stages12 = self._create_persistent_4panel_tab(
            "3. Stages 1–2: Original H&E, Stain Separation & Filtering"
        )
        self._tabs = [self.tab_stages34, self.tab_eval, self.tab_stages12]
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        # --- Right Bottom: Evaluation Table ---
        table_frame = ttk.LabelFrame(
            right_pane,
            text="Quantitative Evaluation Table (Stage 3 Connected Components vs. Stage 4 Watershed)",
            padding=6,
        )
        right_pane.add(table_frame, weight=1)

        columns = ("level", "metric", "member3", "watershed", "delta_or_gt")
        self.metrics_tree = ttk.Treeview(
            table_frame, columns=columns, show="headings", height=9
        )
        self.metrics_tree.heading("level", text="Evaluation Scope")
        self.metrics_tree.heading("metric", text="Metric")
        self.metrics_tree.heading("member3", text="Stage 3 (CCs)")
        self.metrics_tree.heading("watershed", text="Stage 4 (Watershed)")
        self.metrics_tree.heading("delta_or_gt", text="Gain (Δ) / GT Count")

        self.metrics_tree.column("level", width=130, anchor=tk.W)
        self.metrics_tree.column("metric", width=260, anchor=tk.W)
        self.metrics_tree.column("member3", width=130, anchor=tk.CENTER)
        self.metrics_tree.column("watershed", width=140, anchor=tk.CENTER)
        self.metrics_tree.column("delta_or_gt", width=145, anchor=tk.CENTER)

        scrollbar = ttk.Scrollbar(
            table_frame, orient=tk.VERTICAL, command=self.metrics_tree.yview
        )
        self.metrics_tree.configure(yscrollcommand=scrollbar.set)
        self.metrics_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def _create_persistent_4panel_tab(self, title):
        """Create 4 persistent Matplotlib Axes + AxesImage handles once for fast set_data updates."""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=title)
        fig = Figure(figsize=(10.5, 4.8), dpi=96)
        axes = fig.subplots(1, 4)
        blank = np.zeros((16, 16, 3), dtype=np.uint8)
        images = []
        for ax in axes:
            im = ax.imshow(blank, interpolation="nearest")
            ax.axis("off")
            images.append(im)
        fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.86, wspace=0.04)

        canvas = FigureCanvasTkAgg(fig, master=frame)
        toolbar = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.TOP, fill=tk.X)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        return {
            "frame": frame,
            "figure": fig,
            "axes": axes,
            "images": images,
            "canvas": canvas,
            "shape": (16, 16),
        }

    def _update_tab_panels(self, tab, rgb_panels, titles):
        """Fast in-place pixel buffer update via AxesImage.set_data()."""
        new_shape = rgb_panels[0].shape[:2]
        shape_changed = tab["shape"] != new_shape
        tab["shape"] = new_shape
        h, w = new_shape

        for ax, im, arr, title in zip(
            tab["axes"], tab["images"], rgb_panels, titles
        ):
            if arr.ndim == 2:
                u8 = (
                    arr.astype(np.uint8) * 255
                    if arr.dtype == np.bool_
                    else np.asarray(arr, dtype=np.uint8)
                )
                rgb = np.stack([u8, u8, u8], axis=2)
            else:
                rgb = arr
            im.set_data(rgb)
            if shape_changed:
                im.set_extent((-0.5, w - 0.5, h - 0.5, -0.5))
                ax.set_xlim(-0.5, w - 0.5)
                ax.set_ylim(h - 0.5, -0.5)
            ax.set_title(title, fontsize=9.2)

        tab["canvas"].draw_idle()

    def _on_tab_changed(self, _event=None):
        idx = self.notebook.index(self.notebook.select())
        if self._dirty_tabs.get(idx, False):
            self._render_single_tab(idx)

    def _show_help(self):
        messagebox.showinfo("How to Use NucleoScope GUI", HELP_INSTRUCTIONS)

    def _update_mode_widget_states(self):
        slide_id = self._selected_slide_id()
        is_custom = self.custom_image_path is not None
        can_use_handover = (not is_custom) and (
            slide_id in self.controller.handover_images
        )

        if not can_use_handover and self.pipeline_mode_var.get() == "handover":
            self.pipeline_mode_var.set("live")

        self.handover_radio.configure(
            state=tk.NORMAL if can_use_handover else tk.DISABLED
        )

        mode = self.pipeline_mode_var.get()
        live_state = "readonly" if mode == "live" else tk.DISABLED
        handover_state = (
            "readonly"
            if (mode == "handover" and can_use_handover)
            else tk.DISABLED
        )

        for combo in (
            self.input_rep_combo,
            self.filter_combo,
            self.threshold_combo,
            self.morph_combo,
        ):
            combo.configure(state=live_state)
        self.handover_cand_combo.configure(state=handover_state)

    def schedule_update(self, delay_ms=160):
        """Debounce rapid Spinbox/Combobox clicks so only the final setting runs."""
        if self._building_ui:
            return
        if self._debounce_after_id is not None:
            self.root.after_cancel(self._debounce_after_id)
        self._debounce_after_id = self.root.after(
            delay_ms, self.run_current_selection
        )

    def _on_slide_selected(self, _event=None):
        self.custom_image_path = None
        self.custom_xml_path = None
        sid = self._selected_slide_id()
        self.active_file_var.set(f"Active Dataset Slide: {sid}")
        self._update_mode_widget_states()
        self.schedule_update(30)

    def _on_mode_changed(self):
        self._update_mode_widget_states()
        self.schedule_update(30)

    def _on_browse_image(self):
        chosen = filedialog.askopenfilename(
            title="Select Histopathology Image",
            filetypes=[
                ("Image Files", "*.tif *.tiff *.png *.jpg *.jpeg"),
                ("All Files", "*.*"),
            ],
        )
        if chosen:
            self.custom_image_path = Path(chosen)
            self.custom_xml_path = None
            self.pipeline_mode_var.set("live")
            self.active_file_var.set(
                f"Custom Image: {self.custom_image_path.name}"
            )
            self._update_mode_widget_states()
            self.run_current_selection()

    def _on_browse_xml(self):
        chosen = filedialog.askopenfilename(
            title="Select MoNuSeg Ground-Truth XML Annotation",
            filetypes=[("XML Files", "*.xml"), ("All Files", "*.*")],
        )
        if chosen:
            self.custom_xml_path = Path(chosen)
            self.active_file_var.set(
                f"{self.active_file_var.get()} | XML: {self.custom_xml_path.name}"
            )
            self.run_current_selection()

    def run_current_selection(self):
        """Snapshot UI inputs and run pipeline (asynchronously in live GUI, synchronously in tests)."""
        if self._building_ui:
            return
        if self._debounce_after_id is not None:
            self.root.after_cancel(self._debounce_after_id)
            self._debounce_after_id = None

        try:
            peak_dist = max(1, int(self.peak_dist_var.get()))
            peak_val = max(0.0, float(self.peak_val_var.get()))
            smooth_sigma = max(0.0, float(self.smooth_sigma_var.get()))
            min_area = max(0, int(self.min_area_var.get()))
        except (tk.TclError, ValueError) as exc:
            messagebox.showerror(
                "Invalid Parameter",
                f"Please enter valid numeric watershed parameters.\n({exc})",
            )
            return

        job_spec = {
            "mode": self.pipeline_mode_var.get(),
            "custom_image_path": self.custom_image_path,
            "custom_xml_path": self.custom_xml_path,
            "slide_id": self._selected_slide_id(),
            "handover_cand": self.handover_cand_var.get(),
            "input_rep": self.input_rep_var.get(),
            "filter_method": self.filter_var.get(),
            "threshold_method": self.threshold_var.get(),
            "threshold_value": float(self.global_thresh_val_var.get()),
            "morphology": self.morphology_var.get(),
            "peak_dist": peak_dist,
            "peak_val": peak_val,
            "smooth_sigma": smooth_sigma,
            "min_area": min_area,
        }

        target_label = (
            job_spec["custom_image_path"].name
            if job_spec["custom_image_path"] is not None
            else job_spec["slide_id"]
        )
        self._job_generation += 1
        gen = self._job_generation
        self.status_var.set(f"Processing {target_label}...")

        if not self.async_execution:
            t0 = time.perf_counter()
            state = self._execute_job(job_spec)
            self._on_job_finished(gen, state, time.perf_counter() - t0, None)
            return

        def worker():
            t0 = time.perf_counter()
            try:
                state = self._execute_job(job_spec)
                elapsed = time.perf_counter() - t0
                self.root.after(
                    0, lambda: self._on_job_finished(gen, state, elapsed, None)
                )
            except Exception as exc:
                self.root.after(
                    0, lambda e=exc: self._on_job_finished(gen, None, 0.0, e)
                )

        threading.Thread(target=worker, daemon=True).start()

    def _execute_job(self, job):
        if job["mode"] == "handover" and job["custom_image_path"] is None:
            return self.controller.run_from_handover(
                candidate_id=job["handover_cand"],
                image_id=job["slide_id"],
                min_peak_distance=job["peak_dist"],
                min_peak_value=job["peak_val"],
                smooth_sigma=job["smooth_sigma"],
                min_area_px=job["min_area"],
                xml_path=job["custom_xml_path"],
            )
        target = (
            job["custom_image_path"]
            if job["custom_image_path"] is not None
            else job["slide_id"]
        )
        return self.controller.run_live_image(
            image_path_or_id=target,
            input_representation=job["input_rep"],
            filter_method=job["filter_method"],
            threshold_method=job["threshold_method"],
            threshold_value=job["threshold_value"],
            morphology=job["morphology"],
            min_peak_distance=job["peak_dist"],
            min_peak_value=job["peak_val"],
            smooth_sigma=job["smooth_sigma"],
            min_area_px=job["min_area"],
            xml_path=job["custom_xml_path"],
        )

    def _on_job_finished(self, gen, state, elapsed, error):
        # Ignore stale background completions if user already clicked a newer setting.
        if gen != self._job_generation:
            return
        if error is not None:
            messagebox.showerror("Processing Error", str(error))
            self.status_var.set(f"Error: {error}")
            return

        self._refresh_views()
        p = state["watershed_params"]
        ws_n = state["watershed"]["instance_count"]
        cc_n = state["member3_component_count"]
        aji_txt = (
            f" | AJI={state['watershed_evaluation']['summary']['aji']:.4f}"
            if state["watershed_evaluation"] is not None
            else ""
        )
        self.status_var.set(
            f"Ready ({elapsed:.2f}s) — {state['image_id']}: "
            f"CCs={cc_n} → Watershed={ws_n} "
            f"(PeakDist={p['min_peak_distance']}, PeakH={p['min_peak_value']}){aji_txt}"
        )

    def _on_export(self):
        if self.controller.current_state is None:
            messagebox.showinfo("Export", "Run an image first before exporting.")
            return
        chosen_dir = filedialog.askdirectory(
            title="Select Export Folder for Masks, Figures, and Metrics",
            initialdir=str(MEMBER4_RESULTS_DIR),
        )
        if not chosen_dir:
            return
        try:
            saved = self.controller.export_current_results(chosen_dir)
            self.status_var.set(f"Exported {len(saved)} files to {chosen_dir}")
            messagebox.showinfo(
                "Export Complete",
                f"Saved {len(saved)} output files to:\n{chosen_dir}",
            )
        except Exception as exc:
            messagebox.showerror("Export Error", str(exc))

    def _refresh_views(self):
        state = self.controller.current_state
        if state is None:
            return

        # Mark all 3 tabs dirty, then immediately render ONLY the active visible tab!
        self._dirty_tabs = {0: True, 1: True, 2: True}
        active_idx = self.notebook.index(self.notebook.select())
        self._render_single_tab(active_idx)

        # Update metrics table (~2 ms).
        for item in self.metrics_tree.get_children():
            self.metrics_tree.delete(item)
        for row in self.controller.build_metrics_table_rows():
            self.metrics_tree.insert("", tk.END, values=row)

    def _render_single_tab(self, tab_index):
        state = self.controller.current_state
        if state is None:
            return
        ws = state["watershed"]
        params = state["watershed_params"]

        if tab_index == 0:
            panels = [
                state["member3_cleaned_mask"],
                _seed_overlay_rgb(ws["distance_map"], ws["markers"]),
                render_watershed_mask_with_splits(
                    ws["binary_mask"], ws["watershed_lines"]
                ),
                ws["colored_instances"],
            ]
            titles = [
                f"Stage 3 Binary Mask\n(Connected Comps = {state['member3_component_count']})",
                f"Stage 4 Distance + Seeds ({ws['marker_count']})\n(PeakDist={params['min_peak_distance']}, PeakH={params['min_peak_value']})",
                f"Watershed Splits (Red Lines)\n(MinArea={params['min_area_px']} px)",
                f"Separated Colored Nuclei\n(Instances = {ws['instance_count']})",
            ]
            self._update_tab_panels(self.tab_stages34, panels, titles)

        elif tab_index == 1:
            gt = state["ground_truth"]
            if gt is not None:
                gt_col = gt.get("colored_instances")
                if gt_col is None:
                    gt_col = colorize_instances(
                        gt["instance_labels"], draw_boundaries=True
                    )
                panels = [
                    gt["binary_mask"],
                    gt_col,
                    create_contour_overlay(
                        state["original_rgb"],
                        pred_mask_or_labels=ws["instance_labels"],
                        gt_mask_or_labels=gt["instance_labels"],
                    ),
                    create_error_map(
                        ws["binary_mask"],
                        gt["binary_mask"],
                        base_rgb=state["original_rgb"],
                    ),
                ]
                titles = [
                    f"Ground-Truth Binary Mask\n(GT Nuclei = {gt['instance_count']})",
                    "GT Colored Instance Labels",
                    "H&E Overlay\n(Green=GT, Cyan=Pred, Gold=Both)",
                    "Pixel Error Map\n(Green=TP, Red=FP, Blue=FN)",
                ]
            else:
                ov = create_contour_overlay(
                    state["original_rgb"],
                    pred_mask_or_labels=ws["instance_labels"],
                )
                blank = np.zeros_like(ov)
                panels = [ov, ws["colored_instances"], blank, blank]
                titles = [
                    "Predicted Contours Overlay",
                    "Watershed Colored Nuclei",
                    "No GT XML Found",
                    "Use 'Browse GT XML...'",
                ]
            self._update_tab_panels(self.tab_eval, panels, titles)

        elif tab_index == 2:
            h_disp = (
                state["hematoxylin_uint8"]
                if state["hematoxylin_uint8"] is not None
                else state["enhanced_hematoxylin"]
            )
            panels = [
                state["original_rgb"],
                state["normalized_rgb"],
                h_disp,
                state["filtered_image"],
            ]
            titles = [
                f"Original H&E\n({state['image_id']})",
                "Stage 1: Stain-Normalized RGB",
                "Stage 1: Raw Hematoxylin (H)",
                f"Active Stage 1/2 Input\n({state['recipe_label']})",
            ]
            self._update_tab_panels(self.tab_stages12, panels, titles)

        self._dirty_tabs[tab_index] = False


def launch_gui():
    """Launch the NucleoScope Tkinter desktop application."""
    root = tk.Tk()
    NucleoScopeApp(root)
    root.mainloop()


if __name__ == "__main__":
    launch_gui()
