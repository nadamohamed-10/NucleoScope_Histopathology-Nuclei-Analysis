# Member 2 Final Handover

## Implemented functionality

### Filtering

Implemented in `src/stage2_filtering/filtering.py`:

- `gaussian_kernel(size, sigma)` builds and normalizes a Gaussian kernel.
- `convolve2d(image, kernel)` performs manual 2D convolution with reflect padding.
- `gaussian_filter(image, size=5, sigma=1.0)` applies the manual Gaussian convolution.
- `median_filter(image, size=3)` performs manual median filtering with reflect padding.

### Sharpening

Implemented in `src/stage2_filtering/sharpening.py`:

- `laplacian_kernel()` returns the four-neighbor Laplacian kernel.
- `laplacian_sharpen(image, alpha=1.0)` sharpens with the Laplacian response. With the positive-center kernel, the current formula adds the scaled response.
- `laplacian_sharpening(image, alpha=1.0)` is an alias for `laplacian_sharpen`.
- `unsharp_mask(image, size=5, sigma=1.0, amount=1.0)` sharpens using the difference between the image and its Gaussian-filtered version.

### Texture analysis

Implemented in `src/stage2_filtering/texture_analysis.py`:

- `quantize_image(image, levels=16)` maps grayscale intensities in the 0–255 range to integer levels.
- `calculate_glcm(image, levels=16, distance=1, angle=0, symmetric=False, normed=True)` builds a normalized GLCM manually.
- `calculate_contrast(glcm)`, `calculate_homogeneity(glcm)`, `calculate_energy(glcm)`, and `calculate_correlation(glcm)` calculate the four GLCM features.

## Experiments

Experiment scripts are under `experiments/member2_experiments/`:

- `pilot_filtering.py` filters the first sorted enhanced Stage 1 PNG with Gaussian 3x3, sigma 1.0, and median 3x3.
- `compare_pilot.py` compares the original and pilot filtering outputs and records image and difference metrics.
- `parameter_experiment.py` tests Gaussian sizes 3, 5, and 7 with sigma 0.8, 1.0, and 1.5, plus median sizes 3, 5, and 7, on the first sorted image.
- `compare_parameter_experiment.py` creates a full-image and central-crop visual comparison for those parameter outputs.
- `validate_filtering_candidates.py` tests median 3x3 and Gaussian 3x3 sigma 0.8 on the next three sorted enhanced images.
- `sharpening_experiment.py` tests Laplacian alpha 0.5, 1.0, and 1.5 and unsharp amount 0.5, 1.0, and 1.5 (size 5, sigma 1.0) on the first sorted image.
- `compare_sharpening_pilot.py` creates a full-image and central-crop comparison of the original and six sharpening outputs.
- `texture_experiment.py` measures four GLCM features for original, median-filtered, and Gaussian-filtered versions of the three validation images, at angles 0, 45, 90, and 135 degrees.

Filtering and sharpening experiments save rounded, clipped uint8 PNGs. Their recorded metrics are calculated from the saved uint8 result, compared with the original. Texture analysis uses 16 quantization levels and symmetric, normalized GLCMs.

## Preliminary filtering candidates

These are preliminary candidates, not proven best configurations:

- **Gaussian 3x3, sigma 0.8:** In the three-image validation CSV, this configuration had lower RMSE than median 3x3 on each image (about 5.25–6.71 versus 5.86–7.65). It also had lower mean contrast in the angle-averaged texture summaries. This makes it a reasonable candidate when RMSE or reducing local contrast is of interest.
- **Median 3x3:** It had lower MAD than Gaussian 3x3, sigma 0.8 on each validation image (about 3.23–4.46 versus 3.66–4.89). It also had higher angle-averaged homogeneity and energy in all three texture summaries. This makes it a reasonable alternative when lower mean absolute change or those texture statistics are of interest.

These metrics measure differences and texture statistics, not perceptual or task-level image quality. Neither configuration is established as universally superior.

## Texture analysis findings

The existing `results/member2/texture/texture_features_summary.csv` contains the mean across four angles for each method and image. Across all three validation images, compared with the original:

- Both filters reduced contrast and increased homogeneity, energy, and correlation.
- Gaussian 3x3, sigma 0.8 had lower contrast than median 3x3 for all three images.
- Median 3x3 had higher homogeneity and energy than Gaussian 3x3, sigma 0.8 for all three images.
- Gaussian 3x3, sigma 0.8 had higher correlation than median 3x3 for all three images.

These are descriptive results from three images and should not be treated as evidence of improved segmentation or classification.

## Test result

Reported Member 2 test suite result: **68 passed in 0.21 seconds**. This is the supplied result; tests were not rerun as part of preparing this document.

## Generated result files

The following files were present under `results/member2/` at inspection.

### Filtering pilot

- `results/member2/filtered/pilot/TCGA-18-5592-01Z-00-DX1_gaussian_size3_sigma1.0.png`
- `results/member2/filtered/pilot/TCGA-18-5592-01Z-00-DX1_median_size3.png`
- `results/member2/filtered/pilot/pilot_comparison.png`
- `results/member2/filtered/pilot/pilot_metrics.csv`

### Filtering parameter experiment

- `results/member2/filtered/parameter_experiment/TCGA-18-5592-01Z-00-DX1_gaussian_size3_sigma0.8.png`
- `results/member2/filtered/parameter_experiment/TCGA-18-5592-01Z-00-DX1_gaussian_size3_sigma1.0.png`
- `results/member2/filtered/parameter_experiment/TCGA-18-5592-01Z-00-DX1_gaussian_size3_sigma1.5.png`
- `results/member2/filtered/parameter_experiment/TCGA-18-5592-01Z-00-DX1_gaussian_size5_sigma0.8.png`
- `results/member2/filtered/parameter_experiment/TCGA-18-5592-01Z-00-DX1_gaussian_size5_sigma1.0.png`
- `results/member2/filtered/parameter_experiment/TCGA-18-5592-01Z-00-DX1_gaussian_size5_sigma1.5.png`
- `results/member2/filtered/parameter_experiment/TCGA-18-5592-01Z-00-DX1_gaussian_size7_sigma0.8.png`
- `results/member2/filtered/parameter_experiment/TCGA-18-5592-01Z-00-DX1_gaussian_size7_sigma1.0.png`
- `results/member2/filtered/parameter_experiment/TCGA-18-5592-01Z-00-DX1_gaussian_size7_sigma1.5.png`
- `results/member2/filtered/parameter_experiment/TCGA-18-5592-01Z-00-DX1_median_size3.png`
- `results/member2/filtered/parameter_experiment/TCGA-18-5592-01Z-00-DX1_median_size5.png`
- `results/member2/filtered/parameter_experiment/TCGA-18-5592-01Z-00-DX1_median_size7.png`
- `results/member2/filtered/parameter_experiment/parameter_metrics.csv`
- `results/member2/filtered/parameter_experiment/parameter_visual_comparison.png`

### Filtering validation

- `results/member2/filtered/validation/TCGA-21-5784-01Z-00-DX1_gaussian_size3_sigma0.8.png`
- `results/member2/filtered/validation/TCGA-21-5784-01Z-00-DX1_median_size3.png`
- `results/member2/filtered/validation/TCGA-21-5786-01Z-00-DX1_gaussian_size3_sigma0.8.png`
- `results/member2/filtered/validation/TCGA-21-5786-01Z-00-DX1_median_size3.png`
- `results/member2/filtered/validation/TCGA-38-6178-01Z-00-DX1_gaussian_size3_sigma0.8.png`
- `results/member2/filtered/validation/TCGA-38-6178-01Z-00-DX1_median_size3.png`
- `results/member2/filtered/validation/validation_metrics.csv`

### Sharpening pilot

- `results/member2/sharpened/pilot/TCGA-18-5592-01Z-00-DX1_laplacian_alpha0.5.png`
- `results/member2/sharpened/pilot/TCGA-18-5592-01Z-00-DX1_laplacian_alpha1.0.png`
- `results/member2/sharpened/pilot/TCGA-18-5592-01Z-00-DX1_laplacian_alpha1.5.png`
- `results/member2/sharpened/pilot/TCGA-18-5592-01Z-00-DX1_unsharp_size5_sigma1.0_amount0.5.png`
- `results/member2/sharpened/pilot/TCGA-18-5592-01Z-00-DX1_unsharp_size5_sigma1.0_amount1.0.png`
- `results/member2/sharpened/pilot/TCGA-18-5592-01Z-00-DX1_unsharp_size5_sigma1.0_amount1.5.png`
- `results/member2/sharpened/pilot/sharpening_metrics.csv`
- `results/member2/sharpened/pilot/sharpening_visual_comparison.png`

The sharpening experiment and visual comparison were successfully regenerated using the corrected Laplacian implementation, which adds the Laplacian response to the image.

### Texture analysis

- `results/member2/texture/texture_features_detailed.csv`
- `results/member2/texture/texture_features_summary.csv`

## Member 3 handover

The filtered outputs for Member 3's three validation images are available as grayscale PNGs:

- `results/member2/filtered/validation/TCGA-21-5784-01Z-00-DX1_median_size3.png`
- `results/member2/filtered/validation/TCGA-21-5784-01Z-00-DX1_gaussian_size3_sigma0.8.png`
- `results/member2/filtered/validation/TCGA-21-5786-01Z-00-DX1_median_size3.png`
- `results/member2/filtered/validation/TCGA-21-5786-01Z-00-DX1_gaussian_size3_sigma0.8.png`
- `results/member2/filtered/validation/TCGA-38-6178-01Z-00-DX1_median_size3.png`
- `results/member2/filtered/validation/TCGA-38-6178-01Z-00-DX1_gaussian_size3_sigma0.8.png`

The first-image pilot and parameter outputs are also under `results/member2/filtered/pilot/` and `results/member2/filtered/parameter_experiment/`. These files derive from the enhanced Stage 1 Hematoxylin PNGs; originals are under `results/stage1_preprocessing/enhanced/`. The filtered images can be used as candidate inputs for downstream segmentation experiments. They do not establish that segmentation performance will improve.

## Limitations and recommendations

- The filtering and sharpening functions use manual Python loops and can be slow on full-resolution images. Recorded filtering runs on the validation images took approximately 3.5–16.4 seconds per operation; parameter timings vary with kernel size and machine.
- Current quantitative validation covers one image for the parameter sweep and three additional images for shortlisted filters. Extend evaluation to more images before selecting a default.
- MAD and RMSE quantify pixel differences from the original, not denoising quality. Pair them with visual review and downstream task metrics where available.
- Texture results are from only three images and four angles. Treat them as preliminary descriptive statistics.
- Consider regenerating all experiment outputs from a single documented code revision for a fully reproducible handover.
- Do not infer segmentation or classification improvements from these filtering, sharpening, or texture statistics alone.
