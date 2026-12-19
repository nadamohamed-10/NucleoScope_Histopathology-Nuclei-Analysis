# NucleoScope
### A Digital Image Processing Framework for Stain Separation, Nuclei Segmentation, and Morphological Analysis in Histopathology Images

NucleoScope is a classical Digital Image Processing (DIP) framework designed to analyze nuclei in H&E-stained histopathology images. It provides an end-to-end pipeline for stain processing, image enhancement, filtering, texture analysis, nuclei segmentation, instance separation, and quantitative evaluation.

The project uses the **MoNuSeg 2018 dataset** and combines traditional image processing techniques with a desktop graphical user interface (GUI) for interactive analysis.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Processing Pipeline](#processing-pipeline)
- [Technologies and Requirements](#technologies-and-requirements)
- [Dataset Setup](#dataset-setup)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Evaluation and Results](#evaluation-and-results)
- [Repository Structure](#repository-structure)
- [Documentation](#documentation)
- [Testing](#testing)
- [Team Contributions](#team-contributions)
- [Limitations and Future Improvements](#limitations-and-future-improvements)

---

## Project Overview

Histopathology images contain important cellular information that can support tissue analysis and disease assessment. However, nuclei may overlap, vary in appearance, and have inconsistent staining intensity, making their analysis challenging.

NucleoScope addresses these challenges through a sequence of classical image processing operations:

1. Preprocessing and H&E stain separation.
2. Image enhancement and normalization.
3. Filtering, sharpening, and texture analysis.
4. Threshold-based nuclei segmentation.
5. Morphological analysis and connected-component labeling.
6. Marker-controlled watershed for separating touching nuclei.
7. Evaluation against manually annotated ground truth.

The framework is designed to make the processing stages modular, interpretable, and reproducible.

## Key Features

### 1. Stain Separation and Preprocessing
- RGB and grayscale image processing.
- Optical Density (OD) conversion.
- H&E stain deconvolution.
- Fixed stain normalization.
- Hematoxylin channel extraction and enhancement.

### 2. Image Enhancement
- Contrast stretching.
- Histogram equalization.
- Manually implemented CLAHE.

### 3. Filtering and Texture Analysis
- Gaussian filtering.
- Median filtering.
- Laplacian sharpening.
- Unsharp masking.
- Gray-Level Co-occurrence Matrix (GLCM) texture features.

### 4. Nuclei Segmentation
- Global thresholding.
- Otsu thresholding.
- Adaptive thresholding.
- Binary morphological operations.
- Connected-component labeling and region measurements.

### 5. Instance Separation and Evaluation
- Euclidean distance transform.
- Marker-controlled watershed segmentation.
- MoNuSeg XML annotation parsing.
- Pixel-level and instance-level evaluation.
- Result visualization and export.

### 6. Graphical User Interface
- Interactive image loading and processing.
- Live processing workflows.
- Saved-candidate evaluation.
- Visualization and export of analysis results.

---

## Processing Pipeline

NucleoScope is organized into four main processing stages, followed by a graphical interface.

| Stage | Module | Main Responsibilities |
|---|---|---|
| Stage 1 | `src/stage1_preprocessing/` | Image loading, H&E stain separation, normalization, and enhancement |
| Stage 2 | `src/stage2_filtering/` | Image filtering, sharpening, and GLCM texture analysis |
| Stage 3 | `src/stage3_segmentation/` | Thresholding, binary morphology, connected components, and region analysis |
| Stage 4 | `src/stage4_analysis/` | Watershed instance separation, ground-truth evaluation, visualization, and export |
| GUI | `src/gui/` | Interactive end-to-end processing interface |

### Pipeline Workflow

```text
Input H&E Histopathology Image
              |
              v
     Stage 1: Preprocessing
              |
     H&E Stain Separation
              |
     Stain Normalization
              |
     Hematoxylin Enhancement
              |
              v
      Stage 2: Filtering
              |
     Noise Reduction
              |
     Image Sharpening
              |
     GLCM Texture Analysis
              |
              v
     Stage 3: Segmentation
              |
     Thresholding
              |
     Binary Morphology
              |
     Connected Components
              |
              v
       Stage 4: Analysis
              |
     Distance Transform
              |
     Marker-Controlled Watershed
              |
     XML Ground-Truth Evaluation
              |
     Visualization and Export
              |
              v
        Final Results
```

## Technologies and Requirements

The project is implemented primarily in Python and uses traditional image processing and scientific computing libraries.

- Python 3.10 or newer
- NumPy
- OpenCV
- SciPy
- scikit-image
- Matplotlib
- Pillow
- pandas
- Tkinter
- pytest

Install the dependencies using the provided `requirements.txt` file.

## Dataset Setup

NucleoScope uses the **MoNuSeg 2018 Training Dataset**, which contains H&E-stained tissue images and corresponding XML annotations.

Expected directory structure:

```text
NucleoScope/
│
├── Dataset/
│   └── MoNuSeg 2018 Training Data/
│       ├── Tissue Images/
│       └── Annotations/
│
├── src/
├── experiments/
├── notebooks/
├── results/
└── tests/
```

The dataset should be downloaded separately and placed in the expected directory.

Each tissue image has a corresponding XML annotation containing manually annotated nuclei boundaries. These annotations are used for ground-truth evaluation.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/nadamohamed-10/NucleoScope_Histopathology-Nuclei-Analysis.git
```

### 2. Navigate to the project directory

```bash
cd NucleoScope_Histopathology-Nuclei-Analysis
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```powershell
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Running the Project

Run the following commands from the repository root directory.

### Stage 1: Preprocessing

```bash
python -m src.stage1_preprocessing.run
```

This executes the preprocessing pipeline, including H&E stain processing and hematoxylin enhancement.

### Launch the GUI

```bash
python -m src.gui.app
```

The desktop interface provides access to the end-to-end processing workflow, visualization, candidate evaluation, and result export.

### Run the tests

```bash
python -m pytest -q
```

### Run individual stages

The processing modules are organized separately under `src/`. Refer to their implementation files and the handover documentation for stage-specific execution instructions.

---

## Evaluation and Results

The framework supports evaluation using the MoNuSeg XML annotations as ground truth.

### Evaluation Levels

**Pixel-level evaluation**

Compares predicted binary segmentation masks with the ground-truth masks.

Supported metrics include:
- Dice Similarity Coefficient (DSC).
- Intersection over Union (IoU).

**Instance-level evaluation**

Evaluates how well individual nuclei are separated and matched to ground-truth instances.

The project includes instance-level evaluation and watershed-based analysis.

### Important Output Locations

| Output | Directory |
|---|---|
| Stage 1 preprocessing results | `results/stage1_preprocessing/` |
| stage 2 filtering and texture experiments | `results/member2/` |
| stage 3 segmentation candidate handover | `results/member3/candidate_handover_v1/` |
| stage 4 evaluation results and figures | `results/member4/` |
| stage 4 candidate evaluation summary | `results/member4/handover_evaluation_summary.csv` |

### Label Representation

- Binary mask PNG: `0` represents background and `255` represents foreground.
- Connected-component label maps: `int32`, with `0` representing background.
- Stage 4 instance labels: `int32`, with a unique label for each detected nucleus instance.
- When exported as PNG, instance labels use `uint16` where appropriate to preserve IDs above 255.

---

## Repository Structure

```text
NucleoScope/
│
├── experiments/
│   └── Filtering and segmentation experiments
│
├── notebooks/
│   └── Stage-specific notebooks and evaluation
│
├── results/
│   ├── stage1_preprocessing/
│   ├── member2/
│   ├── member3/
│   └── member4/
│
├── src/
│   ├── stage1_preprocessing/
│   ├── stage2_filtering/
│   ├── stage3_segmentation/
│   ├── stage4_analysis/
│   └── gui/
│
├── tests/
│   └── Automated project tests
│
├── MEMBER2_FINAL_HANDOVER.md
├── MEMBER3_CANDIDATE_HANDOVER.md
├── MEMBER4_FINAL_REPORT_AND_GUIDE.md
├── requirements.txt
├── README.md
└── .gitignore
```

The MoNuSeg dataset is stored separately and is not assumed to be included in the repository.

---


## Testing

The project includes a pytest test suite covering its processing modules and functionality.

Run:

```bash
python -m pytest -q
```

**Previously reported test result:** 127 tests passed in 19.71 seconds.

For reproducibility, run the test suite in your own environment and refer to the current test output when reporting the verified status.

---

## Team Contributions

The project was developed collaboratively, with responsibilities divided across the processing pipeline.

| Member | Main Responsibilities |
|---|---|
| Member 1 – Nada  | Preprocessing, H&E stain separation, stain normalization, and image enhancement |
| Member 2 – Hagar | Filtering, sharpening, and texture analysis |
| Member 3 – Yousef | Threshold-based segmentation, morphology, connected components, and region analysis |
| Member 4 – Laila | Instance separation, watershed segmentation, ground-truth evaluation, GUI, and integration |

---

## Project Focus

NucleoScope emphasizes **classical Digital Image Processing techniques** and their practical application to histopathology image analysis.

The framework aims to provide an interpretable, modular, and reproducible workflow for nuclei segmentation and morphological analysis.

---

**Repository:** [NucleoScope – Histopathology Nuclei Analysis](https://github.com/nadamohamed-10/NucleoScope_Histopathology-Nuclei-Analysis)
