# NucleoScope

**A Digital Image Processing Framework for Stain Separation, Nuclei Segmentation, and Morphological Analysis in Histopathology Images.**

## Overview

NucleoScope is a classical Digital Image Processing (DIP) project focused on analyzing H&E-stained histopathology images.

The framework aims to process histopathology images through stain separation, image enhancement, nuclei segmentation, and morphological analysis.

## Project Objectives

- Separate Hematoxylin and Eosin stain components.
- Improve image quality and nuclei visibility.
- Segment nuclei using classical image processing techniques.
- Extract morphological characteristics of nuclei.
- Evaluate segmentation performance using ground-truth annotations.

## Dataset

The project uses the MoNuSeg 2018 Training Dataset.

Original dataset files are not included in this repository. Users should obtain the dataset from its official distribution source and place it inside the `Dataset/` directory.

## Project Structure

- `notebooks/`: Experimental notebooks.
- `experiments/`: Reproducible experiment runners and candidate export helpers.
- `src/`: Main implementation.
- `tests/`: Testing scripts.
- `results/`: Generated processing outputs.

## Technologies

- Python
- NumPy
- Pillow
- Matplotlib
- Jupyter Notebook

## Current Progress

### Stage 1 — Preprocessing, Stain Separation and Enhancement

Implemented:
- Image loading and validation.
- RGB and optical density processing.
- H&E stain separation.
- Stain normalization.
- Hematoxylin enhancement using CLAHE.
- Batch processing of the 37 training images.

### Stage 2 — Filtering and Texture Features

Manual filtering and texture-analysis experiments are available under
`src/stage2_filtering/` and `experiments/member2_experiments/`.

### Stage 3 — Segmentation Experiments (Member 3)

The manual segmentation implementation in `src/stage3_segmentation/` includes
global, Otsu, and adaptive thresholding; morphology; connected-component
labeling; and component feature extraction. The experiment code reuses
Member 2's filtering functions rather than adding duplicate filters.

Run the visual experiment notebook from the repository root:

```bash
jupyter notebook notebooks/Member3_Segmentation_Experiments.ipynb
```

The notebook compares input representations, thresholding, filtering,
morphology, masks, connected-component labels, and extracted features using
the project's actual `src/` functions.

Candidate outputs for Member 4 are in
`results/member3/candidate_handover_v1/`. The accompanying
`processing_manifest.csv` maps each image and candidate to its settings and
output files. The handover contains 11 candidate configurations across three
representative images, with raw and cleaned binary masks, int32 component
label maps, and feature tables.

These are **unvalidated candidates, not a selected best pipeline**. No
ground-truth accuracy metrics were used; component counts and foreground
fractions are diagnostic summaries, not measures of segmentation quality.
Pixel-level evaluation can use the binary masks. Instance-level evaluation
requires individual nucleus labels after the instance-separation stage.

For details on the candidate rationale, manifest fields, and limitations, see
`MEMBER3_CANDIDATE_HANDOVER.md`.

## Installation

```bash
git clone https://github.com/nadamohamed-10/NucleoScope_Histopathology-Nuclei-Analysis.git
cd NucleoScope_Histopathology-Nuclei-Analysis

pip install -r requirements.txt
```

Place the MoNuSeg dataset in the `Dataset/` directory, then run:

```bash
python -m src.stage1_preprocessing.run
```

