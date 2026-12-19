# NucleoScope

NucleoScope is a classical digital image processing framework for
histopathology nuclei analysis. It implements stain separation and
normalization, filtering and texture analysis, threshold-based segmentation,
marker-controlled watershed instance separation, ground-truth evaluation, and
a Tkinter desktop GUI.

## Features

- H&E stain deconvolution and fixed stain normalization
- Contrast stretching, histogram equalization, and manual CLAHE
- Gaussian and median filtering, Laplacian and unsharp sharpening
- GLCM texture features
- Otsu, global, and adaptive thresholding
- Binary morphology and connected-component feature extraction
- Exact 2D Euclidean distance transform and marker-controlled watershed
- MoNuSeg XML ground-truth parsing
- Pixel-level and instance-level evaluation
- Live and saved-candidate GUI workflows

## Quick start

Requires Python 3.10 or newer.

```powershell
git clone https://github.com/nadamohamed-10/NucleoScope_Histopathology-Nuclei-Analysis.git
cd NucleoScope_Histopathology-Nuclei-Analysis
python -m pip install -r requirements.txt
```

The project expects the MoNuSeg 2018 Training Data under:

```text
Dataset/MoNuSeg 2018 Training Data/
  Tissue Images/
  Annotations/
```

Run the Stage 1 batch pipeline:

```powershell
python -m src.stage1_preprocessing.run
```

Launch the end-to-end GUI:

```powershell
python -m src.gui.app
```

Run the tests:

```powershell
python -m pytest -q
```

## Project pipeline

| Stage | Package | Responsibility |
|---|---|---|
| 1 | `src/stage1_preprocessing/` | Load images, normalize H&E stains, separate H and E channels, and enhance hematoxylin |
| 2 | `src/stage2_filtering/` | Filter, sharpen, and calculate GLCM texture features |
| 3 | `src/stage3_segmentation/` | Threshold, clean, label, and describe connected foreground regions |
| 4 | `src/stage4_analysis/` | Separate touching nuclei, load MoNuSeg annotations, evaluate, visualize, and export |
| GUI | `src/gui/app.py` | Non-blocking live processing, saved-candidate evaluation, and export |

The Stage 3 output is a binary mask or connected-component label map; it does
not, by itself, separate every touching nucleus. Stage 4 watershed processing
uses the Stage 3 mask and the enhanced hematoxylin image to create individual
nucleus instance labels.

## Repository layout

```text
src/                         Main implementation
experiments/                 Reproducible filtering and segmentation experiments
notebooks/                   Jupyter notebooks for stages and evaluation
tests/                       Pytest suite
results/                     Generated manifests, masks, labels, figures, and metrics
Dataset/                     MoNuSeg input images and XML annotations
docs/PROJECT_DOCUMENTATION.md
```

## Important outputs

- Stage 1: `results/stage1_preprocessing/`
- Member 2 filtering and texture experiments: `results/member2/`
- Member 3 11-candidate handover: `results/member3/candidate_handover_v1/`
- Member 4 evaluations and figures: `results/member4/`
- Member 4 candidate evaluation summary:
  `results/member4/handover_evaluation_summary.csv`

Saved Stage 3 label maps use `int32`, with `0` for background. Binary mask PNG
files use `0` for background and `255` for foreground. Stage 4 instance labels
use `int32`; when a PNG export is suitable, it is saved with `uint16` to avoid
losing instance IDs in images with more than 255 nuclei.

## Documentation and reports

- [Full project documentation](docs/PROJECT_DOCUMENTATION.md)
- [Member 2 implementation handover](MEMBER2_FINAL_HANDOVER.md)
- [Member 3 candidate handover](MEMBER3_CANDIDATE_HANDOVER.md)
- [Complete benchmark and GUI report](MEMBER4_FINAL_REPORT_AND_GUIDE.md)

## Verified test status

The complete suite was verified in this workspace:

```text
127 passed in 19.71s
```

The result was produced with `python -m pytest -q`.

