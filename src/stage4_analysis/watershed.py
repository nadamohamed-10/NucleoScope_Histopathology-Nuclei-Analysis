"""Marker-controlled watershed segmentation for separating touching nuclei."""

from collections import deque

import numpy as np

from src.stage2_filtering.filtering import gaussian_kernel
from src.stage3_segmentation.connected_components import connected_components
from src.stage3_segmentation.feature_extraction import extract_features
from src.stage3_segmentation.morphology import fill_holes

from .distance_transform import euclidean_distance_transform


def _to_boolean_mask(mask, name="binary_mask"):
    if not isinstance(mask, np.ndarray):
        raise ValueError(f"{name} must be a NumPy array")
    if mask.ndim != 2:
        raise ValueError(f"{name} must be a 2D array")
    if mask.shape[0] == 0 or mask.shape[1] == 0:
        raise ValueError(f"{name} dimensions must be positive")
    if np.iscomplexobj(mask):
        raise ValueError(f"{name} must contain real values")
    if mask.dtype == np.bool_:
        return mask.copy()
    if not np.issubdtype(mask.dtype, np.number):
        raise ValueError(f"{name} must be Boolean or numeric")
    if not np.all(np.isfinite(mask)):
        raise ValueError(f"{name} must contain only finite values")
    return mask > 0


def _fast_gaussian_smooth(image, sigma):
    """Smooth a 2D float64 array via separable 1D passes of Member 2's gaussian_kernel."""
    if sigma <= 0:
        return image.astype(np.float64, copy=True)
    radius = max(1, int(np.ceil(2.5 * float(sigma))))
    size = 2 * radius + 1
    kernel_2d = gaussian_kernel(size, float(sigma))
    # Marginal sum recovers the exact normalized 1D Gaussian weights.
    kernel_1d = np.sum(kernel_2d, axis=0)

    height, width = image.shape
    pad_x = np.pad(
        image.astype(np.float64, copy=False),
        ((0, 0), (radius, radius)),
        mode="reflect",
    )
    horiz = np.zeros((height, width), dtype=np.float64)
    for kx in range(size):
        horiz += float(kernel_1d[kx]) * pad_x[:, kx : kx + width]

    pad_y = np.pad(horiz, ((radius, radius), (0, 0)), mode="reflect")
    smoothed = np.zeros((height, width), dtype=np.float64)
    for ky in range(size):
        smoothed += float(kernel_1d[ky]) * pad_y[ky : ky + height, :]
    return smoothed


def _fill_small_holes(mask, max_hole_area=64):
    """Fill enclosed internal holes up to ``max_hole_area`` pixels before EDT."""
    if max_hole_area <= 0 or not np.any(mask):
        return mask.copy()
    completely_filled = fill_holes(mask, connectivity=4)
    holes = completely_filled & ~mask
    if not np.any(holes):
        return mask.copy()
    hole_labels, hole_count = connected_components(holes, connectivity=4)
    if hole_count == 0:
        return mask.copy()
    areas = np.bincount(hole_labels.ravel())
    keep_fill = np.zeros(areas.shape[0], dtype=bool)
    keep_fill[1:] = areas[1:] <= int(max_hole_area)
    return mask | keep_fill[hole_labels]


def _filter_small_components(mask, min_area_px, connectivity=8):
    """Remove foreground connected components smaller than ``min_area_px``."""
    if min_area_px <= 1 or not np.any(mask):
        return mask.copy()
    cc_labels, cc_count = connected_components(mask, connectivity=connectivity)
    if cc_count == 0:
        return np.zeros_like(mask, dtype=bool)
    areas = np.bincount(cc_labels.ravel())
    keep = np.zeros(areas.shape[0], dtype=bool)
    keep[1:] = areas[1:] >= int(min_area_px)
    return keep[cc_labels]


def _local_max_3x3(values):
    """Compute the 3x3 neighborhood maximum of a 2D float64 array."""
    padded = np.pad(
        values, ((1, 1), (1, 1)), mode="constant", constant_values=-np.inf
    )
    height, width = values.shape
    local_max = np.full((height, width), -np.inf, dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            np.maximum(
                local_max,
                padded[dy : dy + height, dx : dx + width],
                out=local_max,
            )
    return local_max


def detect_nuclei_markers(
    distance_map,
    foreground_mask,
    min_peak_distance=7,
    min_peak_value=2.0,
    ensure_component_marker=True,
    connectivity=8,
):
    """Identify nuclei center markers from a distance map via disk NMS.

    Local maxima of ``distance_map`` within ``foreground_mask`` at or above
    ``min_peak_value`` are ranked in descending distance order and filtered via
    Euclidean disk non-maximum suppression of radius ``min_peak_distance``.
    When ``ensure_component_marker=True``, any isolated foreground component
    without a peak above ``min_peak_value`` still receives one marker at its
    maximum-distance pixel so small isolated nuclei are preserved.

    Parameters
    ----------
    distance_map : numpy.ndarray
        2D floating-point distance (or smoothed distance) map.
    foreground_mask : numpy.ndarray
        2D Boolean foreground mask.
    min_peak_distance : int, optional
        Minimum Euclidean separation (in pixels) between distinct markers.
    min_peak_value : float, optional
        Minimum distance value required to spawn multiple peaks inside one
        component.
    ensure_component_marker : bool, optional
        Guarantee at least one marker per connected foreground component.
    connectivity : int, optional
        4- or 8-connectivity for foreground component grouping.

    Returns
    -------
    tuple of (numpy.ndarray, int)
        ``(markers, marker_count)`` where ``markers`` is an ``int32`` 2D array
        with ``0`` for non-marker pixels and ``1..marker_count`` for seeds.
    """
    fg = _to_boolean_mask(foreground_mask, name="foreground_mask")
    dist = np.asarray(distance_map, dtype=np.float64)
    if dist.shape != fg.shape:
        raise ValueError("distance_map and foreground_mask shapes must match")
    if not np.all(np.isfinite(dist)):
        raise ValueError("distance_map must contain finite values")
    if isinstance(min_peak_distance, (bool, np.bool_)) or not isinstance(
        min_peak_distance, (int, np.integer)
    ):
        raise ValueError("min_peak_distance must be a positive integer")
    if min_peak_distance < 1:
        raise ValueError("min_peak_distance must be >= 1")
    if isinstance(min_peak_value, (bool, np.bool_)) or not isinstance(
        min_peak_value, (int, float, np.integer, np.floating)
    ):
        raise ValueError("min_peak_value must be a non-negative finite number")
    if not np.isfinite(min_peak_value) or min_peak_value < 0:
        raise ValueError("min_peak_value must be a non-negative finite number")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    height, width = fg.shape
    markers = np.zeros((height, width), dtype=np.int32)
    if not np.any(fg):
        return markers, 0

    masked_dist = np.where(fg, dist, -np.inf)
    max_3x3 = _local_max_3x3(masked_dist)
    peak_candidates = (
        fg
        & (masked_dist >= float(min_peak_value))
        & (masked_dist >= max_3x3 - 1e-12)
    )

    cand_rows, cand_cols = np.nonzero(peak_candidates)
    radius = int(min_peak_distance)
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk_mask = (xx * xx + yy * yy) <= (radius * radius)

    suppressed = np.zeros((height, width), dtype=bool)
    marker_id = 0

    if cand_rows.size > 0:
        cand_vals = masked_dist[cand_rows, cand_cols]
        # Deterministic sort: highest distance first, then row, then col.
        order = np.lexsort((cand_cols, cand_rows, -cand_vals))
        for idx in order:
            r = int(cand_rows[idx])
            c = int(cand_cols[idx])
            if suppressed[r, c]:
                continue
            marker_id += 1
            markers[r, c] = marker_id

            r0 = max(0, r - radius)
            r1 = min(height, r + radius + 1)
            c0 = max(0, c - radius)
            c1 = min(width, c + radius + 1)
            dr0 = r0 - (r - radius)
            dr1 = dr0 + (r1 - r0)
            dc0 = c0 - (c - radius)
            dc1 = dc0 + (c1 - c0)
            suppressed[r0:r1, c0:c1] |= disk_mask[dr0:dr1, dc0:dc1]

    if ensure_component_marker:
        cc_labels, cc_count = connected_components(fg, connectivity=connectivity)
        if cc_count > 0:
            has_marker = np.zeros(cc_count + 1, dtype=bool)
            marked_components = cc_labels[markers > 0]
            has_marker[marked_components] = True
            missing_ids = np.flatnonzero(~has_marker[1:]) + 1

            if missing_ids.size > 0:
                # Find the pixel of maximum distance inside each unmarked component.
                flat_cc = cc_labels.ravel()
                flat_dist = dist.ravel()
                fg_indices = np.flatnonzero(flat_cc > 0)
                fg_cc = flat_cc[fg_indices]
                order_cc = np.argsort(fg_cc, kind="stable")
                sorted_indices = fg_indices[order_cc]
                sorted_cc = fg_cc[order_cc]
                counts = np.bincount(sorted_cc, minlength=cc_count + 1)
                offsets = np.cumsum(counts)

                for comp_id in missing_ids.tolist():
                    start = int(offsets[comp_id - 1])
                    end = int(offsets[comp_id])
                    comp_pixels = sorted_indices[start:end]
                    if comp_pixels.size == 0:
                        continue
                    best_flat = int(
                        comp_pixels[int(np.argmax(flat_dist[comp_pixels]))]
                    )
                    best_r, best_c = divmod(best_flat, width)
                    marker_id += 1
                    markers[best_r, best_c] = marker_id

    return markers, marker_id


def marker_controlled_watershed(
    relief_or_distance,
    markers,
    foreground_mask,
    use_negative_distance=True,
    connectivity=8,
):
    """Apply Meyer's priority-queue marker-controlled watershed algorithm.

    Floods outward from positive integer seeds in ``markers`` across pixels in
    ``foreground_mask`` ordered by ascending topographic elevation (with FIFO
    breadth-first tie-breaking on flat plateaus so symmetric touching basins
    split evenly along their medial divide).

    Parameters
    ----------
    relief_or_distance : numpy.ndarray
        2D floating-point array. When ``use_negative_distance=True`` (default),
        ``-relief_or_distance`` is used as the topographic surface so distance
        peaks act as catchment minima.
    markers : numpy.ndarray
        2D integer seed array (``0`` = unlabeled, ``> 0`` = instance IDs).
    foreground_mask : numpy.ndarray
        2D Boolean mask restricting the flooded foreground domain.
    use_negative_distance : bool, optional
        Negate ``relief_or_distance`` before flooding.
    connectivity : int, optional
        4- or 8-connectivity for basin flooding.

    Returns
    -------
    numpy.ndarray
        ``int32`` 2D instance-label mask of the same shape as ``foreground_mask``.
    """
    fg = _to_boolean_mask(foreground_mask, name="foreground_mask")
    surface = np.asarray(relief_or_distance, dtype=np.float64)
    seed_map = np.asarray(markers)

    if surface.shape != fg.shape or seed_map.shape != fg.shape:
        raise ValueError(
            "relief_or_distance, markers, and foreground_mask shapes must match"
        )
    if not np.all(np.isfinite(surface)):
        raise ValueError("relief_or_distance must contain finite values")
    if not np.issubdtype(seed_map.dtype, np.integer) or np.any(seed_map < 0):
        raise ValueError("markers must contain non-negative integer labels")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    height, width = fg.shape
    clean_seeds = np.where(fg, seed_map, 0).astype(np.int32)
    if not np.any(fg) or not np.any(clean_seeds > 0):
        return np.zeros((height, width), dtype=np.int32)

    # Exact fast-path: any connected component containing only 1 unique marker ID
    # cannot be reached by any other marker across background, so all pixels in
    # that component receive that marker ID directly without priority-queue work.
    cc_labels, cc_count = connected_components(fg, connectivity=connectivity)
    seed_mask = clean_seeds > 0
    seeded_ccs = cc_labels[seed_mask]
    seeded_vals = clean_seeds[seed_mask]

    big_id = int(np.max(seeded_vals)) + 1
    min_seed = np.full(cc_count + 1, big_id, dtype=np.int32)
    max_seed = np.zeros(cc_count + 1, dtype=np.int32)
    np.minimum.at(min_seed, seeded_ccs, seeded_vals)
    np.maximum.at(max_seed, seeded_ccs, seeded_vals)

    has_seed = max_seed > 0
    is_single_seed = has_seed & (min_seed == max_seed)
    single_lut = np.where(is_single_seed, max_seed, 0).astype(np.int32)
    single_lut[0] = 0
    direct_result = single_lut[cc_labels]

    is_multi_seed = has_seed & (min_seed != max_seed)
    is_multi_seed[0] = False
    if not np.any(is_multi_seed):
        return direct_result

    multi_domain = is_multi_seed[cc_labels]
    multi_seeds = np.where(multi_domain, clean_seeds, 0)
    relief = -surface if use_negative_distance else surface.copy()

    # Meyer's Hierarchical Queue (4096 elevation buckets of C-backed FIFO deques):
    # O(1) push/pop without tuple allocations, preserving FIFO plateau tie-breaks.
    num_buckets = 4096
    domain_vals = relief[multi_domain]
    r_min = float(np.min(domain_vals))
    r_max = float(np.max(domain_vals))
    if r_max > r_min:
        scale = (num_buckets - 1) / (r_max - r_min)
        quant_relief = np.clip(
            ((relief - r_min) * scale).astype(np.int32), 0, num_buckets - 1
        )
    else:
        quant_relief = np.zeros((height, width), dtype=np.int32)

    # 1-pixel border padding eliminates per-neighbor bounds checks during flood.
    pad_fg = np.pad(
        multi_domain, ((1, 1), (1, 1)), mode="constant", constant_values=False
    )
    pad_seeds = np.pad(
        multi_seeds,
        ((1, 1), (1, 1)),
        mode="constant",
        constant_values=0,
    )
    pad_q = np.pad(
        quant_relief, ((1, 1), (1, 1)), mode="constant", constant_values=0
    )

    stride = width + 2
    if connectivity == 4:
        neighbor_offsets = (-stride, -1, 1, stride)
    else:
        neighbor_offsets = (
            -stride - 1,
            -stride,
            -stride + 1,
            -1,
            1,
            stride - 1,
            stride,
            stride + 1,
        )

    # visited == 1 for background/single-seed pixels and already-queued pixels.
    visited = bytearray(
        ((~pad_fg) | (pad_seeds > 0)).astype(np.uint8).ravel().tobytes()
    )
    labels_flat = pad_seeds.ravel().tolist()
    q_flat = pad_q.ravel().tolist()
    buckets = [deque() for _ in range(num_buckets)]

    min_level = num_buckets
    for idx in np.flatnonzero(pad_seeds.ravel() > 0).tolist():
        seed_label = labels_flat[idx]
        for offset in neighbor_offsets:
            n_idx = idx + offset
            if not visited[n_idx]:
                visited[n_idx] = 1
                labels_flat[n_idx] = seed_label
                lvl = q_flat[n_idx]
                buckets[lvl].append(n_idx)
                if lvl < min_level:
                    min_level = lvl

    cur_level = min_level
    while cur_level < num_buckets:
        dq = buckets[cur_level]
        if not dq:
            cur_level += 1
            continue
        idx = dq.popleft()
        current_label = labels_flat[idx]
        for offset in neighbor_offsets:
            n_idx = idx + offset
            if not visited[n_idx]:
                visited[n_idx] = 1
                labels_flat[n_idx] = current_label
                lvl = q_flat[n_idx]
                buckets[lvl].append(n_idx)
                if lvl < cur_level:
                    cur_level = lvl

    multi_padded = np.asarray(labels_flat, dtype=np.int32).reshape(
        height + 2, width + 2
    )
    multi_cropped = multi_padded[1:-1, 1:-1]
    return np.where(multi_domain, multi_cropped, direct_result).astype(
        np.int32
    )


def find_instance_boundaries(instance_labels):
    """Identify foreground pixels adjacent (4-connected) to a different positive instance ID."""
    labels = np.asarray(instance_labels)
    if labels.ndim != 2:
        raise ValueError("instance_labels must be a 2D array")
    fg = labels > 0
    if not np.any(fg):
        return np.zeros(labels.shape, dtype=bool)

    boundaries = np.zeros(labels.shape, dtype=bool)
    diff_h = (labels[:, :-1] > 0) & (labels[:, 1:] > 0) & (
        labels[:, :-1] != labels[:, 1:]
    )
    boundaries[:, :-1] |= diff_h
    boundaries[:, 1:] |= diff_h

    diff_v = (labels[:-1, :] > 0) & (labels[1:, :] > 0) & (
        labels[:-1, :] != labels[1:, :]
    )
    boundaries[:-1, :] |= diff_v
    boundaries[1:, :] |= diff_v
    return boundaries


def relabel_contiguous(instance_labels):
    """Remap positive integer labels in ``instance_labels`` to contiguous ``1..N``."""
    labels = np.asarray(instance_labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("instance_labels must be a 2D integer array")
    unique_pos = np.unique(labels)
    unique_pos = unique_pos[unique_pos > 0]
    if unique_pos.size == 0:
        return np.zeros(labels.shape, dtype=np.int32), 0
    remap = np.zeros(int(unique_pos[-1]) + 1, dtype=np.int32)
    remap[unique_pos] = np.arange(1, unique_pos.size + 1, dtype=np.int32)
    return remap[labels], int(unique_pos.size)


def colorize_instances(
    instance_labels,
    background_color=(0, 0, 0),
    draw_boundaries=True,
    boundary_color=(255, 255, 255),
):
    """Render an integer instance-label mask as a high-contrast RGB uint8 image."""
    labels = np.asarray(instance_labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("instance_labels must be a 2D integer array")
    if np.any(labels < 0):
        raise ValueError("instance_labels must be non-negative")

    height, width = labels.shape
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:, :] = np.asarray(background_color, dtype=np.uint8)

    max_label = int(np.max(labels))
    if max_label == 0:
        return rgb

    # Deterministic golden-ratio HSV palette so neighboring IDs get distinct hues.
    ids = np.arange(max_label + 1, dtype=np.float64)
    hues = np.mod(ids * 0.618033988749895, 1.0)
    sats = 0.65 + 0.25 * np.mod(ids * 0.381966011250105, 1.0)
    vals = 0.82 + 0.16 * np.mod(ids * 0.7548776662466927, 1.0)

    h6 = hues * 6.0
    sector = np.floor(h6).astype(np.int32) % 6
    frac = h6 - np.floor(h6)
    p = vals * (1.0 - sats)
    q = vals * (1.0 - sats * frac)
    t = vals * (1.0 - sats * (1.0 - frac))

    r_lut = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4],
        [vals, q, p, p, t],
        default=vals,
    )
    g_lut = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4],
        [t, vals, vals, q, p],
        default=p,
    )
    b_lut = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4],
        [p, p, t, vals, vals],
        default=q,
    )

    palette = np.stack([r_lut, g_lut, b_lut], axis=1)
    palette = np.clip(np.rint(palette * 255.0), 0, 255).astype(np.uint8)
    palette[0] = np.asarray(background_color, dtype=np.uint8)

    rgb = palette[labels]
    if draw_boundaries:
        inter_boundaries = find_instance_boundaries(labels)
        if np.any(inter_boundaries):
            rgb[inter_boundaries] = np.asarray(boundary_color, dtype=np.uint8)

    return rgb


def watershed_segmentation(
    binary_mask,
    intensity_image=None,
    min_peak_distance=7,
    min_peak_value=2.0,
    smooth_sigma=1.0,
    min_area_px=0,
    max_hole_area_for_edt=64,
    intensity_weight=0.0,
    connectivity=8,
    compute_features=True,
    precomputed_cleaned_fg=None,
    precomputed_edt_domain=None,
    precomputed_distance_map=None,
):
    """Separate touching nuclei in Member 3's binary mask via marker-controlled watershed.

    Pipeline steps:
    1. Convert Member 3's mask (Boolean or ``{0, 255}`` ``uint8``) to ``bool``
       and optionally filter tiny noise fragments (``min_area_px``).
    2. Fill small internal chromatin holes (``max_hole_area_for_edt``) before
       computing the exact 2D Euclidean Distance Transform so vesicular nuclei
       produce single central peaks.
    3. Smooth the distance map with Member 2's Gaussian kernel (``smooth_sigma``)
       to suppress 1-pixel contour digitization ripples.
    4. Detect nuclei center markers via Euclidean disk non-maximum suppression.
    5. Run Meyer's priority-queue marker-controlled watershed across the
       foreground mask.
    6. Relabel separated instances contiguously ``1..N``, render a colored
       instance visualization, and optionally extract per-instance shape
       features using Member 3's ``extract_features``.

    Parameters
    ----------
    binary_mask : numpy.ndarray
        2D Boolean or ``{0, 255}`` binary mask from Member 3.
    intensity_image : numpy.ndarray or None, optional
        Optional 2D grayscale image (e.g. Stage 1 enhanced Hematoxylin) used
        when ``intensity_weight > 0``.
    min_peak_distance : int, optional
        Minimum center-to-center pixel distance between separated nuclei.
    min_peak_value : float, optional
        Minimum EDT peak height (in pixels) for multi-seed splitting.
    smooth_sigma : float, optional
        Gaussian smoothing sigma applied to the EDT prior to peak detection.
    min_area_px : int, optional
        Minimum foreground connected-component area in pixels (``0`` keeps all).
    max_hole_area_for_edt : int, optional
        Maximum area of internal holes filled prior to computing EDT.
    intensity_weight : float, optional
        Optional weight blending normalized intensity into the watershed relief.
    connectivity : int, optional
        4- or 8-connectivity for component analysis and watershed flooding.
    compute_features : bool, optional
        Compute per-nucleus morphological features via Member 3's extractor.

    Returns
    -------
    dict
        ``{
            "input_mask": bool (H, W),
            "binary_mask": bool (H, W),
            "distance_map": float64 (H, W),
            "smoothed_distance": float64 (H, W),
            "markers": int32 (H, W),
            "marker_count": int,
            "instance_labels": int32 (H, W),
            "instance_count": int,
            "watershed_lines": bool (H, W),
            "colored_instances": uint8 (H, W, 3),
            "features": list[dict],
        }``
    """
    input_bool = _to_boolean_mask(binary_mask, name="binary_mask")
    height, width = input_bool.shape

    if intensity_image is not None:
        intensity = np.asarray(intensity_image, dtype=np.float64)
        if intensity.ndim != 2 or intensity.shape != (height, width):
            raise ValueError(
                "intensity_image must be a 2D array matching binary_mask shape"
            )
        if not np.all(np.isfinite(intensity)):
            raise ValueError("intensity_image must contain finite values")
    else:
        intensity = None

    if isinstance(smooth_sigma, (bool, np.bool_)) or not isinstance(
        smooth_sigma, (int, float, np.integer, np.floating)
    ):
        raise ValueError("smooth_sigma must be a non-negative finite number")
    if not np.isfinite(smooth_sigma) or smooth_sigma < 0:
        raise ValueError("smooth_sigma must be a non-negative finite number")
    if isinstance(min_area_px, (bool, np.bool_)) or not isinstance(
        min_area_px, (int, np.integer)
    ):
        raise ValueError("min_area_px must be a non-negative integer")
    if min_area_px < 0:
        raise ValueError("min_area_px must be >= 0")

    if precomputed_cleaned_fg is not None:
        cleaned_fg = np.asarray(precomputed_cleaned_fg, dtype=bool)
    else:
        cleaned_fg = _filter_small_components(
            input_bool, min_area_px=int(min_area_px), connectivity=connectivity
        )

    if not np.any(cleaned_fg):
        zeros_f = np.zeros((height, width), dtype=np.float64)
        zeros_i = np.zeros((height, width), dtype=np.int32)
        zeros_b = np.zeros((height, width), dtype=bool)
        return {
            "input_mask": input_bool,
            "binary_mask": zeros_b,
            "distance_map": zeros_f,
            "smoothed_distance": zeros_f,
            "markers": zeros_i,
            "marker_count": 0,
            "instance_labels": zeros_i,
            "instance_count": 0,
            "watershed_lines": zeros_b,
            "colored_instances": np.zeros((height, width, 3), dtype=np.uint8),
            "features": [],
        }

    if (
        precomputed_edt_domain is not None
        and precomputed_distance_map is not None
    ):
        edt_domain = np.asarray(precomputed_edt_domain, dtype=bool)
        distance_map = np.asarray(precomputed_distance_map, dtype=np.float64)
    else:
        edt_domain = _fill_small_holes(
            cleaned_fg, max_hole_area=int(max_hole_area_for_edt)
        )
        distance_map = euclidean_distance_transform(
            edt_domain, pad_border=False
        )
    smoothed_distance = _fast_gaussian_smooth(distance_map, float(smooth_sigma))
    smoothed_distance = np.where(edt_domain, smoothed_distance, 0.0)

    markers, marker_count = detect_nuclei_markers(
        smoothed_distance,
        cleaned_fg,
        min_peak_distance=min_peak_distance,
        min_peak_value=min_peak_value,
        ensure_component_marker=True,
        connectivity=connectivity,
    )

    surface_score = smoothed_distance
    if intensity is not None and float(intensity_weight) > 0.0:
        i_min = float(np.min(intensity))
        i_max = float(np.max(intensity))
        if i_max > i_min:
            norm_intensity = (intensity - i_min) / (i_max - i_min)
            max_dist = max(float(np.max(smoothed_distance)), 1.0)
            surface_score = (
                smoothed_distance
                + float(intensity_weight) * max_dist * norm_intensity
            )

    raw_labels = marker_controlled_watershed(
        surface_score,
        markers,
        cleaned_fg,
        use_negative_distance=True,
        connectivity=connectivity,
    )
    instance_labels, instance_count = relabel_contiguous(raw_labels)
    out_binary = instance_labels > 0
    watershed_lines = find_instance_boundaries(instance_labels)
    colored = colorize_instances(instance_labels, draw_boundaries=True)
    features = extract_features(instance_labels) if compute_features else []

    return {
        "input_mask": input_bool,
        "binary_mask": out_binary,
        "distance_map": distance_map,
        "smoothed_distance": smoothed_distance,
        "markers": markers,
        "marker_count": int(marker_count),
        "instance_labels": instance_labels,
        "instance_count": int(instance_count),
        "watershed_lines": watershed_lines,
        "colored_instances": colored,
        "features": features,
    }
