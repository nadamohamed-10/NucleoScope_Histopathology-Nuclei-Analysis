import numpy as np
import matplotlib.pyplot as plt

def display_preprocessing_results(original_rgb, results, image_name="Preprocessing Results"):

    normalized_rgb = results["normalized_rgb"]
    hematoxylin = results["hematoxylin"]
    eosin = results["eosin"]
    hematoxylin_uint8 = results["hematoxylin_uint8"]
    enhanced_hematoxylin = results["enhanced_hematoxylin"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(image_name, fontsize=16, fontweight="bold")

    # Original RGB
    axes[0, 0].imshow(original_rgb)
    axes[0, 0].set_title("Original RGB")

    # Normalized RGB
    axes[0, 1].imshow(normalized_rgb)
    axes[0, 1].set_title("Normalized RGB")

    # Hematoxylin channel
    axes[0, 2].imshow(hematoxylin_uint8, cmap="gray")
    axes[0, 2].set_title("Hematoxylin")

    # Enhanced hematoxylin
    axes[1, 0].imshow(enhanced_hematoxylin, cmap="gray")
    axes[1, 0].set_title("Enhanced Hematoxylin")

    # Eosin channel
    eosin_display = np.clip(eosin, 0, None)
    eosin_display = eosin_display / (eosin_display.max() + 1e-8)

    axes[1, 1].imshow(eosin_display, cmap="gray")
    axes[1, 1].set_title("Eosin")

    # Hematoxylin comparison
    axes[1, 2].hist(
        hematoxylin_uint8.ravel(),
        bins=256,
        range=(0, 255),
        alpha=0.5,
        label="Before enhancement"
    )

    axes[1, 2].hist(
        enhanced_hematoxylin.ravel(),
        bins=256,
        range=(0, 255),
        alpha=0.5,
        label="After enhancement"
    )

    axes[1, 2].set_title("Hematoxylin Histogram")
    axes[1, 2].set_xlabel("Intensity")
    axes[1, 2].set_ylabel("Pixel Count")
    axes[1, 2].legend()

    # Remove axes from image panels
    for ax in axes.flat[:5]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()
