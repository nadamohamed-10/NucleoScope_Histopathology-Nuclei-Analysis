from pathlib import Path
import numpy as np
from PIL import Image


def load_image(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    return np.array(
        Image.open(path).convert("RGB")
    )


def load_grayscale(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    return np.array(
        Image.open(path).convert("L")
    )


def save_image(image, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.asarray(image)
    if image.dtype != np.uint8:
        raise TypeError("save_image expects a uint8 image.")
    
    if image.ndim not in (2, 3):
        raise ValueError("Expected a grayscale or RGB image.")

    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError("Expected an RGB image with 3 channels.")

    Image.fromarray(image).save(path)


def save_array(array, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)


def save_stain_channels(hematoxylin, eosin, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        hematoxylin=hematoxylin.astype(np.float32),
        eosin=eosin.astype(np.float32)
    )


def list_images(folder):
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    return sorted(
        path for path in folder.iterdir()
        if (
            path.suffix.lower() in (".tif", ".tiff")
            and not path.name.startswith("._")
        )
    )


def create_output_directories(directories):
    for directory in directories:
        Path(directory).mkdir(
            parents=True,
            exist_ok=True
        )