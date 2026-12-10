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

## Installation

```bash
git clone <YOUR_REPOSITORY_URL>
cd NucleoScope

pip install -r requirements.txt
```

Place the MoNuSeg dataset in the `Dataset/` directory, then run:

```bash
python -m src.stage1_preprocessing.run
```

## Project Scope

This project is developed for academic and educational purposes. It is not intended for clinical diagnosis.

## Contributors

Developed as a collaborative academic project.
