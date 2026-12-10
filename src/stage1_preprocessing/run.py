import json
import numpy as np
from .config import (IMAGE_DIR, NORMALIZED_DIR, STAIN_CHANNELS_DIR, ENHANCED_DIR)
from .io_utils import (list_images,load_image,save_image,save_stain_channels)
from .pipeline import (load_reference_image,calculate_reference_h_maximum,preprocess_image)


def create_output_directories():
    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)
    STAIN_CHANNELS_DIR.mkdir(parents=True, exist_ok=True)
    ENHANCED_DIR.mkdir(parents=True, exist_ok=True)


def process_dataset():
    create_output_directories()
    # Load reference image once
    reference_image = load_reference_image()
    reference_h_maximum = calculate_reference_h_maximum(
        reference_image
    )

    # Get all dataset images
    image_paths = list_images(IMAGE_DIR)
    manifest = []
    total = len(image_paths)
    print(f"Starting preprocessing for {total} images...\n")
    for index, image_path in enumerate(image_paths, start=1):
        image_name = image_path.stem
        print(f"[{index}/{total}] Processing: {image_path.name}")
        try:
            original_image = load_image(image_path)
            results = preprocess_image(
                original_image,
                reference_image,
                reference_h_maximum
            )

            # Save normalized RGB
            save_image(results["normalized_rgb"], NORMALIZED_DIR / f"{image_name}.png")

            # Save raw H&E channels
            save_stain_channels(
                 results["hematoxylin"],
                 results["eosin"],
                 STAIN_CHANNELS_DIR / f"{image_name}.npz")

            # Save enhanced hematoxylin
            save_image(results["enhanced_hematoxylin"], ENHANCED_DIR / f"{image_name}.png")
            
            manifest.append({
                "image": image_path.name,
                "status": "success",
                "h_scale": float(results["h_scale"]),
                "e_scale": float(results["e_scale"])
            })

            print("Completed successfully")

        except Exception as error:

            print(f"ERROR: {error}")
            manifest.append({
                "image": image_path.name,
                "status": "failed",
                "error": str(error)
            })

    # Save processing manifest
    manifest_path = (NORMALIZED_DIR.parent / "processing_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    successful = sum(item["status"] == "success" for item in manifest)
    failed = total - successful

    print("\n" + "=" * 45)
    print("BATCH PROCESSING SUMMARY")
    print("=" * 45)

    print(f"Total images: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    print(f"\nOutputs saved in: {NORMALIZED_DIR.parent}")


if __name__ == "__main__":
    process_dataset()
