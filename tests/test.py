
from src.stage1_preprocessing.config import IMAGE_DIR
from src.stage1_preprocessing.io_utils import load_image

from src.stage1_preprocessing.pipeline import (
    load_reference_image,
    calculate_reference_h_maximum,
    preprocess_image
)
from src.stage1_preprocessing.visualization import (
    display_preprocessing_results
)

reference_image = load_reference_image()
reference_h_maximum = calculate_reference_h_maximum(
    reference_image
)
target_path = IMAGE_DIR / "TCGA-21-5786-01Z-00-DX1.tif"
target_image = load_image(target_path)

# Run complete pipeline
results = preprocess_image(
    target_image,
    reference_image,
    reference_h_maximum
)

# Print output information
for name, value in results.items():

    if hasattr(value, "shape"):
        print(
            name,
            "| Shape:", value.shape,
            "| Dtype:", value.dtype
        )
    else:
        print(name, "| Value:", value)

display_preprocessing_results(
    original_rgb=target_image,
    results=results,
    image_name="MoNuSeg - Stage 1 Preprocessing"
)