from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "Dataset"
DATASET_CANDIDATES = [
    DATASET_ROOT / "MoNuSeg 2018 Training Data",
    DATASET_ROOT / "MoNuSeg 2018 Training Data" / "MoNuSeg 2018 Training Data",
]

MONUSEG_DIR = next(
    (
        path for path in DATASET_CANDIDATES
        if (path / "Tissue Images").exists()
    ),
    None
)

if MONUSEG_DIR is None:
    raise FileNotFoundError(
        "Could not find the MoNuSeg Tissue Images folder. "
        "Check the dataset location in config.py."
    )

IMAGE_DIR = MONUSEG_DIR / "Tissue Images"
ANNOTATION_DIR = MONUSEG_DIR / "Annotations"


RESULTS_DIR = PROJECT_ROOT / "results" / "stage1_preprocessing"
NORMALIZED_DIR = RESULTS_DIR / "normalized"
STAIN_CHANNELS_DIR = RESULTS_DIR / "stain_channels"
ENHANCED_DIR = RESULTS_DIR / "enhanced"


FIXED_STAIN_MATRIX = np.array([
    [0.650, 0.072],
    [0.704, 0.990],
    [0.286, 0.105]
], dtype=np.float64)


REFERENCE_IMAGE_NAME = "TCGA-18-5592-01Z-00-DX1.tif"
TISSUE_THRESHOLD = 200
STAIN_PERCENTILE = 99


ENHANCEMENT_METHOD = "clahe"

CLAHE_TILES = 8
CLAHE_CLIP_LIMIT = 2.0

CONTRAST_LOW_PERCENTILE = 1
CONTRAST_HIGH_PERCENTILE = 99