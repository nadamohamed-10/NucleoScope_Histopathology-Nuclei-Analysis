"""MoNuSeg XML ground-truth annotation parsing, mask generation, and export."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_CANDIDATES = (
    PROJECT_ROOT / "Dataset" / "MoNuSeg 2018 Training Data" / "Annotations",
    PROJECT_ROOT
    / "Dataset"
    / "MoNuSeg 2018 Training Data"
    / "MoNuSeg 2018 Training Data"
    / "Annotations",
    PROJECT_ROOT / "Dataset" / "Annotations",
)


def find_annotation_xml(image_id, dataset_root=None):
    """Locate a MoNuSeg XML annotation file for ``image_id`` if present.

    Parameters
    ----------
    image_id : str or Path
        Image stem or filename (e.g. ``'TCGA-18-5592-01Z-00-DX1'`` or
        ``'TCGA-18-5592-01Z-00-DX1.tif'``).
    dataset_root : str, Path, or None, optional
        Optional custom dataset or annotations folder to search first.

    Returns
    -------
    Path or None
        Path to the matching ``.xml`` file if found, otherwise ``None``.
    """
    stem = Path(str(image_id)).stem
    candidate_dirs = []
    if dataset_root is not None:
        root = Path(dataset_root)
        candidate_dirs.extend(
            [
                root,
                root / "Annotations",
                root / "MoNuSeg 2018 Training Data" / "Annotations",
                root
                / "MoNuSeg 2018 Training Data"
                / "MoNuSeg 2018 Training Data"
                / "Annotations",
            ]
        )
    candidate_dirs.extend(DEFAULT_DATASET_CANDIDATES)

    for directory in candidate_dirs:
        xml_path = directory / f"{stem}.xml"
        if xml_path.is_file():
            return xml_path
    return None


def parse_monuseg_xml(xml_path):
    """Parse nucleus polygon coordinates from a MoNuSeg XML annotation file.

    Supports Aperio/ImageScope MoNuSeg XML files structured as
    ``<Annotations><Annotation><Regions><Region><Vertices><Vertex X="" Y=""/>``.

    Parameters
    ----------
    xml_path : str or Path
        Path to the XML annotation file.

    Returns
    -------
    list of numpy.ndarray
        List of ``(N, 2)`` ``float64`` arrays of ``(x, y)`` vertex coordinates
        for each valid nucleus region with at least 3 vertices.
    """
    path = Path(xml_path)
    if not path.is_file():
        raise FileNotFoundError(f"Annotation XML file not found: {path}")

    try:
        tree = ET.parse(path)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid XML format in {path}: {exc}") from exc

    root = tree.getroot()
    polygons = []

    for region in root.iter("Region"):
        if region.attrib.get("NegativeROA", "0") == "1":
            continue

        vertices_parent = region.find("Vertices")
        vertex_elements = (
            list(vertices_parent.findall("Vertex"))
            if vertices_parent is not None
            else list(region.iter("Vertex"))
        )
        if len(vertex_elements) < 3:
            continue

        coords = []
        for vertex in vertex_elements:
            x_raw = vertex.attrib.get("X", vertex.attrib.get("x"))
            y_raw = vertex.attrib.get("Y", vertex.attrib.get("y"))
            if x_raw is None or y_raw is None:
                continue
            x_val = float(x_raw)
            y_val = float(y_raw)
            if not (np.isfinite(x_val) and np.isfinite(y_val)):
                raise ValueError(f"Non-finite vertex coordinate in {path}")
            coords.append((x_val, y_val))

        if len(coords) < 3:
            continue

        polygon = np.asarray(coords, dtype=np.float64)
        # Drop consecutive duplicate closing vertex if present.
        if polygon.shape[0] > 3 and np.allclose(polygon[0], polygon[-1]):
            polygon = polygon[:-1]

        # Skip collinear / zero-area degenerate polygons.
        x_coords = polygon[:, 0]
        y_coords = polygon[:, 1]
        signed_area = 0.5 * float(
            np.sum(
                x_coords * np.roll(y_coords, -1)
                - np.roll(x_coords, -1) * y_coords
            )
        )
        if abs(signed_area) <= 1e-9:
            continue

        polygons.append(polygon)

    return polygons


def _validate_shape(shape):
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        raise ValueError("shape must be a (height, width) 2-tuple")
    height, width = shape
    if (
        isinstance(height, (bool, np.bool_))
        or isinstance(width, (bool, np.bool_))
        or not isinstance(height, (int, np.integer))
        or not isinstance(width, (int, np.integer))
    ):
        raise ValueError("shape dimensions must be positive integers")
    if height <= 0 or width <= 0:
        raise ValueError("shape dimensions must be positive integers")
    return int(height), int(width)


def rasterize_polygon(vertices, shape, include_boundary=True):
    """Rasterize a 2D polygon ``(x, y)`` onto a Boolean mask of ``shape``.

    Uses classical Jordan ray-casting (even-odd rule) evaluated on pixel grid
    coordinates ``x = col``, ``y = row`` within the clipped polygon bounding
    box, plus exact edge-segment inclusion when ``include_boundary=True``.

    Parameters
    ----------
    vertices : array-like of shape (N, 2)
        Polygon vertices in ``(x, y)`` = ``(col, row)`` image coordinates.
    shape : tuple of (int, int)
        Target mask ``(height, width)``.
    include_boundary : bool, optional
        Include pixels whose grid centers lie directly on polygon edges.

    Returns
    -------
    numpy.ndarray
        Boolean 2D mask of ``shape``.
    """
    height, width = _validate_shape(shape)
    poly = np.asarray(vertices, dtype=np.float64)
    if poly.ndim != 2 or poly.shape[1] != 2 or poly.shape[0] < 3:
        raise ValueError("vertices must have shape (N, 2) with N >= 3")
    if not np.all(np.isfinite(poly)):
        raise ValueError("vertices must contain finite coordinates")

    mask = np.zeros((height, width), dtype=bool)

    x_min = max(0, int(np.floor(np.min(poly[:, 0]))))
    x_max = min(width - 1, int(np.ceil(np.max(poly[:, 0]))))
    y_min = max(0, int(np.floor(np.min(poly[:, 1]))))
    y_max = min(height - 1, int(np.ceil(np.max(poly[:, 1]))))

    if x_min > x_max or y_min > y_max:
        return mask

    local_w = x_max - x_min + 1
    local_h = y_max - y_min + 1
    canvas = Image.new("L", (local_w, local_h), 0)

    shifted_x = (poly[:, 0] - x_min).tolist()
    shifted_y = (poly[:, 1] - y_min).tolist()
    points = list(zip(shifted_x, shifted_y))
    ImageDraw.Draw(canvas).polygon(
        points, fill=1, outline=1 if include_boundary else 0
    )

    mask[y_min : y_max + 1, x_min : x_max + 1] = np.asarray(canvas) > 0
    return mask


def annotations_to_masks(polygons, shape):
    """Convert nucleus polygons into binary and contiguous instance-label masks.

    Parameters
    ----------
    polygons : Sequence[numpy.ndarray]
        Sequence of ``(N, 2)`` ``(x, y)`` polygon arrays.
    shape : tuple of (int, int)
        Output ``(height, width)`` matching the original image.

    Returns
    -------
    dict
        ``{
            "binary_mask": bool (H, W),
            "instance_labels": int32 (H, W),
            "instance_count": int,
        }``
        where ``0`` is background and ``1..instance_count`` are contiguous
        positive nucleus IDs. Touching polygons keep separate integer IDs, and
        overlapping annotations are resolved deterministically while preserving
        ``binary_mask == (instance_labels > 0)``.
    """
    height, width = _validate_shape(shape)
    instance_labels = np.zeros((height, width), dtype=np.int32)

    if not polygons:
        return {
            "binary_mask": np.zeros((height, width), dtype=bool),
            "instance_labels": instance_labels,
            "instance_count": 0,
        }

    raw_id = 0
    for vertices in polygons:
        poly = np.asarray(vertices, dtype=np.float64)
        if poly.ndim != 2 or poly.shape[1] != 2 or poly.shape[0] < 3:
            continue

        x_min = max(0, int(np.floor(np.min(poly[:, 0]))))
        x_max = min(width - 1, int(np.ceil(np.max(poly[:, 0]))))
        y_min = max(0, int(np.floor(np.min(poly[:, 1]))))
        y_max = min(height - 1, int(np.ceil(np.max(poly[:, 1]))))
        if x_min > x_max or y_min > y_max:
            continue

        shifted = poly.copy()
        shifted[:, 0] -= x_min
        shifted[:, 1] -= y_min
        local_shape = (y_max - y_min + 1, x_max - x_min + 1)
        local_mask = rasterize_polygon(shifted, local_shape)
        if not np.any(local_mask):
            continue

        raw_id += 1
        region_view = instance_labels[y_min : y_max + 1, x_min : x_max + 1]
        # Prefer unassigned pixels first so an overlapping later polygon does
        # not erase an earlier smaller nucleus; claim overlap only where free
        # unless the new polygon would otherwise be completely occluded.
        unassigned = local_mask & (region_view == 0)
        if np.any(unassigned):
            region_view[unassigned] = raw_id
        else:
            region_view[local_mask] = raw_id

    # Relabel surviving positive IDs contiguously 1..K.
    unique_positive = np.unique(instance_labels)
    unique_positive = unique_positive[unique_positive > 0]
    if unique_positive.size == 0:
        return {
            "binary_mask": np.zeros((height, width), dtype=bool),
            "instance_labels": np.zeros((height, width), dtype=np.int32),
            "instance_count": 0,
        }

    remap = np.zeros(int(unique_positive[-1]) + 1, dtype=np.int32)
    remap[unique_positive] = np.arange(
        1, unique_positive.size + 1, dtype=np.int32
    )
    instance_labels = remap[instance_labels]
    binary_mask = instance_labels > 0

    return {
        "binary_mask": binary_mask,
        "instance_labels": instance_labels,
        "instance_count": int(unique_positive.size),
    }


def load_ground_truth_masks(xml_path, shape=(1000, 1000)):
    """Parse a MoNuSeg XML annotation file and build ground-truth masks.

    Parameters
    ----------
    xml_path : str or Path
        Path to the MoNuSeg ``.xml`` file.
    shape : tuple of (int, int), optional
        Image ``(height, width)`` (defaults to ``(1000, 1000)`` for MoNuSeg).

    Returns
    -------
    dict
        ``{
            "xml_path": str,
            "polygons": list[ndarray],
            "polygon_count": int,
            "binary_mask": bool (H, W),
            "instance_labels": int32 (H, W),
            "instance_count": int,
        }``
    """
    height, width = _validate_shape(shape)
    polygons = parse_monuseg_xml(xml_path)
    masks = annotations_to_masks(polygons, (height, width))
    return {
        "xml_path": str(Path(xml_path)),
        "polygons": polygons,
        "polygon_count": len(polygons),
        **masks,
    }


def save_ground_truth_masks(
    binary_mask,
    instance_labels,
    output_dir,
    image_id,
    colored_instances=None,
):
    """Save ground-truth binary and instance-label masks as PNG (and NPY) files.

    Because MoNuSeg slides commonly contain >255 nuclei, instance labels are
    saved both as lossless 16-bit integer PNG (``*_gt_instances.png``) and
    ``int32`` ``.npy`` (plus an optional 8-bit RGB colored visualization PNG).

    Parameters
    ----------
    binary_mask : numpy.ndarray
        2D Boolean or ``{0, 255}`` binary ground-truth mask.
    instance_labels : numpy.ndarray
        2D integer instance-label mask (``0`` = background).
    output_dir : str or Path
        Destination directory.
    image_id : str
        Image identifier stem (e.g. ``'TCGA-18-5592-01Z-00-DX1'``).
    colored_instances : numpy.ndarray or None, optional
        Optional ``(H, W, 3)`` ``uint8`` RGB colored visualization.

    Returns
    -------
    dict
        Mapping of output artifact names to saved ``Path`` objects.
    """
    binary = np.asarray(binary_mask)
    labels = np.asarray(instance_labels)
    if binary.ndim != 2 or labels.ndim != 2:
        raise ValueError("binary_mask and instance_labels must be 2D arrays")
    if binary.shape != labels.shape:
        raise ValueError("binary_mask and instance_labels shapes must match")
    if not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
        raise ValueError(
            "instance_labels must contain non-negative integer IDs"
        )
    if int(np.max(labels)) > np.iinfo(np.uint16).max:
        raise ValueError(
            "instance_labels exceed uint16 PNG capacity (65535 instances)"
        )

    stem = Path(str(image_id)).stem
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    binary_uint8 = (binary > 0).astype(np.uint8) * 255
    binary_path = destination / f"{stem}_gt_binary.png"
    Image.fromarray(binary_uint8).save(binary_path)

    instance_png_path = destination / f"{stem}_gt_instances.png"
    Image.fromarray(labels.astype(np.uint16)).save(instance_png_path)

    instance_npy_path = destination / f"{stem}_gt_instances.npy"
    np.save(instance_npy_path, labels.astype(np.int32))

    saved = {
        "binary_png": binary_path,
        "instance_png": instance_png_path,
        "instance_npy": instance_npy_path,
    }

    if colored_instances is not None:
        colored = np.asarray(colored_instances)
        if (
            colored.ndim != 3
            or colored.shape[:2] != labels.shape
            or colored.shape[2] != 3
            or colored.dtype != np.uint8
        ):
            raise ValueError(
                "colored_instances must be a uint8 RGB array matching mask shape"
            )
        color_path = destination / f"{stem}_gt_colored.png"
        Image.fromarray(colored, mode="RGB").save(color_path)
        saved["colored_png"] = color_path

    return saved
