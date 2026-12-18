# NucleoScope: Complete End-to-End Project Report (Members 1, 2, 3, and 4)

**Repository:** `nadamohamed-10/NucleoScope_Histopathology-Nuclei-Analysis`  
**Dataset:** MoNuSeg 2018 Training Dataset (`37` H&E `1000×1000` `.tif` slides + `37` pathologist `.xml` polygon annotation files)  
**Core Technical Rule:** **100% Classical Digital Image Processing (DIP)** written from scratch in pure `NumPy` (`requirements.txt`: `numpy`, `Pillow`, `matplotlib`, `jupyter`, `ipykernel` — zero deep learning, zero OpenCV, zero scikit-image, zero SciPy).

---

## 1. Complete Repository & Git History Timeline

### 1.1 Chronological Commit & Pull Request History
Every stage of the repository was inspected commit-by-commit:

| Commit | Date | Author | What Was Added to the Repository |
|---|---|---|---|
| `5795e2c` | 2026-12-10 | **Member 1** (Nada Mohamed Abdelhaleem) | Initial repository setup (`.gitignore`, `README.md`, `requirements.txt`), `src/stage1_preprocessing/` (10 files), `tests/test.py`, 64-cell exploratory Colab notebook (`Preprocessing,_Stain_Separation_&_enhancement_.ipynb`), and full batch outputs for **all 37 MoNuSeg slides** in `results/stage1_preprocessing/` (`normalized/`, `enhanced/`, `stain_channels/`, `processing_manifest.json`). |
| `f6e9368` | 2026-12-10 | **Member 1** (Nada Mohamed Abdelhaleem) | Minor `README.md` cleanup. |
| `119b9aa` & `695aaf8` (PR #1) | 2026-12-17 | **Member 2** (`hagar53325`) | `src/stage2_filtering/` (4 files: `filtering.py`, `sharpening.py`, `texture_analysis.py`), 8 experiment scripts in `experiments/member2_experiments/`, 6 test files (`tests/test_member2_*.py`), `MEMBER2_FINAL_HANDOVER.md`, and 5 CSVs + comparison PNGs across **4 slides** (1 pilot + 3 validation) in `results/member2/`. |
| `fd4220f` & `9db1b1a` (PR #2) | 2026-12-17 | **Member 3** (Yousef Mokhtar Eldeeb) | `src/stage3_segmentation/` (6 files: `thresholding.py`, `morphology.py`, `connected_components.py`, `feature_extraction.py`, `pipeline.py`), 2 experiment scripts (`run_stage3_experiments.py`, `candidate_handover.py`), `notebooks/Member3_Segmentation_Experiments.ipynb`, 6 test files (`tests/test_member3_*.py`), `MEMBER3_CANDIDATE_HANDOVER.md`, and **11 candidate recipes × 3 representative slides = 33 mask/label runs** in `results/member3/candidate_handover_v1/`. |
| `b83b052` | 2026-12-18 | **Member 4** (`Laila9445` — You) | `src/stage4_analysis/` (7 files: XML ground truth, exact EDT, marker-controlled watershed, pixel & instance evaluation + AJI, report visualizations, pipeline), `src/gui/` (2 files: interactive 37-slide Tkinter desktop GUI), `notebooks/Member4_Watershed_Evaluation.ipynb` (executed top-to-bottom), 4 test suites (`tests/test_member4_*.py`), `MEMBER4_FINAL_REPORT_AND_GUIDE.md`, and full benchmark CSVs, ground-truth masks, watershed masks, overlays, and error maps in `results/member4/`. (**0 existing files from Members 1–3 modified.**) |

### 1.2 Why Different Folders Have 37 vs. 4 vs. 3 Saved Photos (Crucial Clarification!)

| Stage / Folder | How Many Photos Are **Saved as Files** on Disk? | Can Its **`src/` Python Functions** Run on All 37 Photos? | Why? |
|---|---:|---|---|
| `Dataset/MoNuSeg 2018 Training Data/` | **37 `.tif` + 37 `.xml`** | N/A (Raw dataset, gitignored) | Official MoNuSeg 2018 training cohort (local disk). |
| `results/stage1_preprocessing/` (Member 1) | **All 37 photos** | Yes (`src/stage1_preprocessing/`) | Member 1 ran `python -m src.stage1_preprocessing.run` on all 37 `.tif` images and committed all 37 `.png` & `.npz` outputs. |
| `results/member2/` (Member 2) | **4 photos** (`1` pilot + `3` validation) | Yes (`src/stage2_filtering/`) | Member 2's manual 4-nested-loop Python convolution takes `3.5s–35.5s` per image, so she ran parameter sweeps on `TCGA-18-5592` and validated shortlisted $3\times3$ filters on `TCGA-21-5784`, `TCGA-21-5786`, and `TCGA-38-6178`. |
| `results/member3/candidate_handover_v1/` (Member 3) | **3 photos × 11 recipes = 33 runs** | Yes (`src/stage3_segmentation/`) | Member 3 screened 3 representative tissue types (`TCGA-18-5592` dense large tumor, `TCGA-B0-5710` sparse background-rich, `TCGA-KB-A93J` crowded high-H) and saved 11 controlled ablation recipes for Member 4 to evaluate. |
| `results/member4/` + `src/gui/app.py` (Member 4 — You) | **33 handover runs benchmarked in CSVs** + **37 GT masks cached** | **Yes — GUI runs ALL 37 photos on-demand!** | Your notebook evaluates Member 3's exact 33 saved handover runs, while your **GUI** runs **1 selected photo + 1 selected setting at a time on-demand** across **any of the 37 photos** by loading Member 1's Stage 1 image and calling Member 2's + Member 3's + Member 4's `src/` functions live in RAM (~2 seconds per click)! |

---

## 2. Member 1 (Stage 1) — Complete File-by-File Breakdown, Algorithms & Results

### 2.1 Every File Created by Member 1
1. [config.py](./src/stage1_preprocessing/config.py): Defines paths to `Dataset/MoNuSeg 2018 Training Data`, reference image `TCGA-18-5592-01Z-00-DX1.tif`, `TISSUE_THRESHOLD = 200`, `STAIN_PERCENTILE = 99`, `FIXED_STAIN_MATRIX`, `ENHANCEMENT_METHOD = "clahe"`, `CLAHE_TILES = 8`, `CLAHE_CLIP_LIMIT = 2.0`, and contrast stretch percentiles (`1%`–`99%`). *(Note: raises `FileNotFoundError` at import time if `Dataset/` is missing on disk.)*
2. [io_utils.py](./src/stage1_preprocessing/io_utils.py): `load_image` (RGB `uint8`), `load_grayscale` (`L` `uint8`), `save_image`, `save_array`, `save_stain_channels` (saves compressed `float32` `.npz` with keys `hematoxylin` and `eosin`), `list_images` (skips macOS `._*` files).
3. [color_processing.py](./src/stage1_preprocessing/color_processing.py): `to_uint8` (rounds & clips to `[0, 255]`), `normalize_intensity` ($I / 255.0$), `extract_rgb`, `to_grayscale` ($0.299R + 0.587G + 0.114B$).
4. [stain_separation.py](./src/stage1_preprocessing/stain_separation.py):
   - **Beer-Lambert Optical Density (`rgb_to_od` & `od_to_rgb`):** Clips $I/255$ to $[1/255, 1]$ to avoid $\ln(0)$, computes $\text{OD} = -\ln(I/255)$ (range `0.0` to `5.5413`), and reconstructs via $255 \cdot e^{-\text{OD}}$.
   - **Tissue Mask (`create_tissue_mask`):** Marks white glass background where $(R > 200) \land (G > 200) \land (B > 200)$ and returns `~background` (`True` = tissue).
   - **Ruifrok & Johnston Stain Deconvolution (`pseudo_inverse` & `deconvolve`):** Uses fixed unit-norm H&E stain vectors:
     $$S = \begin{bmatrix} 0.650 & 0.072 \\ 0.704 & 0.990 \\ 0.286 & 0.105 \end{bmatrix} \begin{array}{l} \text{(Red)} \\ \text{(Green)} \\ \text{(Blue)} \end{array}$$
     (Column 1 = Hematoxylin `[norm = 0.99996]`, Column 2 = Eosin `[norm = 0.99815]`), computes manual Moore-Penrose pseudo-inverse $S^+ = (S^T S)^{-1} S^T$, and projects $\text{Concentrations} = \text{OD} \cdot (S^+)^T$ to separate floating-point **Hematoxylin** and **Eosin** concentration maps.
5. [stain_normalization.py](./src/stage1_preprocessing/stain_normalization.py):
   - Manual linear-interpolated `percentile(values, q)` and `stain_maximum(channel, tissue_mask)` (computes the **99th percentile** concentration inside tissue pixels only, avoiding outlier hot pixels).
   - `normalize_fixed(target_image, reference_image)`: Scales non-negative target H and E concentrations by $h_{\text{scale}} = \frac{P_{99}(H_{\text{ref}})}{P_{99}(H_{\text{target}})}$ and $e_{\text{scale}} = \frac{P_{99}(E_{\text{ref}})}{P_{99}(E_{\text{target}})}$, **preserves the target's unmodeled 3rd-channel residual Optical Density** ($\text{residual} = \text{OD}_{\text{target}} - C_{\ge 0} S^T$), and reconstructs stain-normalized RGB: $I_{\text{norm}} = 255 \cdot \exp\big(-(C_{\text{scaled}} S^T + \text{residual})\big)$.
6. [Enhancement.py](./src/stage1_preprocessing/Enhancement.py):
   - `channel_to_uint8(channel, maximum)`: Maps floating-point Hematoxylin concentration to `[0, 255]` `uint8` using the reference slide's 99th-percentile H maximum (`1.753996`).
   - Implements **three** classical contrast enhancement algorithms manually:
     1. `contrast_stretch(image, low_q=1, high_q=99)` — Linearly stretches 1st–99th percentiles to `[0, 255]`.
     2. `equalize_histogram(image)` — Global 256-bin CDF histogram equalization.
     3. `clahe(image, tiles=8, clip_limit=2.0)` — Divides the `1000×1000` H image into an $8 \times 8$ grid of `125×125` tiles, clips each tile's histogram at $2.0 \times \frac{N_{\text{tile}}}{256}$, redistributes clipped excess uniformly across all 256 bins, builds per-tile CDF lookup tables, and applies **bilinear interpolation** across the 4 surrounding tile centers so tile seams do not appear.
7. [pipeline.py](./src/stage1_preprocessing/pipeline.py), [run.py](./src/stage1_preprocessing/run.py), [visualization.py](./src/stage1_preprocessing/visualization.py), and [test.py](./tests/test.py): End-to-end Stage 1 runner, 6-panel visualization, and smoke test on `TCGA-21-5786-01Z-00-DX1.tif`.

### 2.2 Member 1's Exploratory Notebook & Quantitative Results
Inside [Preprocessing,_Stain_Separation_&_enhancement_.ipynb](./notebooks/Preprocessing,_Stain_Separation_&_enhancement_.ipynb) (64 cells, run on Google Colab):
- **Batch Processing Summary ([processing_manifest.json](./results/stage1_preprocessing/processing_manifest.json)):**
  - All **37 / 37 slides** succeeded (`0` failures).
  - Across the 37 slides, `h_scale` ranged from **`0.3887`** (`TCGA-BC-A217`, darkly stained) to **`1.5554`** (`TCGA-G9-6363`, lightly stained) with mean **`0.7013`**; `e_scale` ranged from **`0.5533`** to **`2.6452`** (mean **`1.1854`**). This huge $4\times$ raw staining spread proves why stain normalization was needed!
- **Member 1's 37-Slide Enhancement Comparison (Notebook Cell 47, 50 & 58 — A Key Clue for Stage 4!):**
  Member 1 compared all 4 H representations across all 37 images using an exploratory Otsu threshold:

  | Enhancement Method | Single-Image Mean ± Std (`TCGA-21-5786`) | 37-Slide Mean Otsu Threshold ± Std | 37-Slide Mean Otsu Foreground % ± Std |
  |---|---:|---:|---:|
  | **`none` (Raw Separated H)** | `68.05 ± 49.78` | `143.65 ± 29.11` | **`37.21% ± 15.73%`** |
  | **`stretch` (1–99% Stretch)** | `61.22 ± 51.59` | `139.86 ± 25.08` | `37.26% ± 15.68%` |
  | **`equalization` (Global Hist Eq)** | `128.52 ± 73.23` | `146.30 ± 12.80` | `47.37% ± 5.23%` |
  | **`clahe` (`8×8`, `clip=2.0` — Chosen Default)** | `109.56 ± 68.76` | `148.54 ± 18.18` | **`49.43% ± 8.42%`** |

  > [!IMPORTANT]
  > **Look at Cell 58 above:** Member 1 picked `CLAHE` as Stage 1's saved `enhanced/*.png` output because visually it raised dark local contrast and tightened foreground variance (`std = 8.42%` vs `15.73%`). **However**, notice that `CLAHE` pushed Otsu foreground up to **nearly half of every slide (`49.43%`)**, whereas `none` (Raw Separated H, saved in `stain_channels/*.npz`) had **`37.21%`** foreground! Later, your **Member 4 Ground-Truth XML evaluation** proved why this mattered: on sparse tissue slides (`11.7%` real nuclei), CLAHE's `8×8` tile equalization artificially boosted empty stromal tiles into false positives!

---

## 3. Member 2 (Stage 2) — Complete File-by-File Breakdown, Experiments & CSV Results

### 3.1 Every File Created by Member 2
- **Core Modules (`src/stage2_filtering/`):**
  1. [filtering.py](./src/stage2_filtering/filtering.py):
     - `gaussian_kernel(size, sigma)`: Odd-sized normalized 2D Gaussian $G(y,x) \propto \exp\big(-\frac{\Delta x^2 + \Delta y^2}{2\sigma^2}\big)$ summing to `1.0`.
     - `convolve2d(image, kernel)`: Manual 4-nested-loop 2D spatial convolution using exact periodic **reflect padding** (`reflect_index`).
     - `gaussian_filter(image, size=5, sigma=1.0)` and `median_filter(image, size=3)` (manual window sorting & middle-element selection with reflect padding).
  2. [sharpening.py](./src/stage2_filtering/sharpening.py):
     - `laplacian_kernel()`: 4-neighbor positive-center kernel $\begin{bmatrix}0 & -1 & 0\\-1 & 4 & -1\\0 & -1 & 0\end{bmatrix}$.
     - `laplacian_sharpen(image, alpha=1.0)` (and alias `laplacian_sharpening`): Computes $I + \alpha \cdot (I * L)$ (note: Member 2 explicitly fixed an earlier sign bug so the positive-center response is *added*, sharpening edges properly).
     - `unsharp_mask(image, size=5, sigma=1.0, amount=1.0)`: Computes $I + \text{amount} \cdot (I - G_{5,\sigma}(I))$.
  3. [texture_analysis.py](./src/stage2_filtering/texture_analysis.py):
     - `quantize_image(image, levels=16)`: Maps `[0, 255]` intensities to `0..15` (`int64`).
     - `calculate_glcm(image, levels=16, distance=1, angle=0, symmetric=False, normed=True)`: Builds Gray-Level Co-occurrence Matrices at $0^\circ, 45^\circ, 90^\circ, 135^\circ$.
     - Four Haralick texture descriptors:
       - **Contrast:** $\sum_{i,j} P_{i,j}(i - j)^2$
       - **Homogeneity:** $\sum_{i,j} \frac{P_{i,j}}{1 + |i - j|}$
       - **Energy (Angular Second Moment):** $\sum_{i,j} P_{i,j}^2$
       - **Correlation:** $\sum_{i,j} \frac{(i - \mu_i)(j - \mu_j) P_{i,j}}{\sigma_i \sigma_j}$ (with constant-image edge guard returning `1.0` if concentrated on 1 bin).
- **8 Experiment Scripts (`experiments/member2_experiments/`):**
  `pilot_filtering.py`, `compare_pilot.py`, `parameter_experiment.py`, `compare_parameter_experiment.py`, `validate_filtering_candidates.py`, `sharpening_experiment.py`, `compare_sharpening_pilot.py`, `texture_experiment.py`.
- **6 Unit Test Files (`tests/test_member2_*.py`):** `68` test checks passing in `0.21s`.

### 3.2 Complete Quantitative Results from Member 2's 5 CSV Tables
All Member 2 experiments ran on Stage 1's CLAHE-enhanced Hematoxylin PNGs (`results/stage1_preprocessing/enhanced/`):

#### A. Filtering Parameter Sweep on `TCGA-18-5592-01Z-00-DX1.png` ([parameter_metrics.csv](./results/member2/filtered/parameter_experiment/parameter_metrics.csv) & [pilot_metrics.csv](./results/member2/filtered/pilot/pilot_metrics.csv))
*(Original image baseline: Mean = `118.223`, Std = `65.148`, Variance = `4244.31`, Min = `1`, Max = `255`)*

| Filter | Kernel Size | $\sigma$ | Runtime (s) | Std Dev | MAD vs. Original | RMSE vs. Original | Observation |
|---|---:|---:|---:|---:|---:|---:|---|
| **Gaussian** | `3×3` | **`0.8`** | `4.54s` | `63.46` | **`4.121`** | **`5.791`** | **Lowest RMSE; shortlisted** |
| Gaussian | `3×3` | `1.0` | `4.50s` | `63.26` | `4.668` | `6.549` | Pilot Gaussian setting |
| Gaussian | `3×3` | `1.5` | `4.53s` | `63.08` | `5.186` | `7.261` | Stronger blur |
| Gaussian | `5×5` | `0.8` | `32.12s` | `63.08` | `4.698` | `6.540` | $7\times$ slower for similar smoothing |
| Gaussian | `5×5` | `1.0` | `11.54s` | `62.39` | `6.048` | `8.328` | Blurs chromatin edges |
| Gaussian | `5×5` | `1.5` | `11.45s` | `61.34` | `8.097` | `11.006` | Heavy smoothing |
| Gaussian | `7×7` | `0.8 / 1.0 / 1.5` | `21.7–35.5s` | `63.07–60.46` | `4.716–9.389` | `6.562–12.615` | Slowest; erodes small nuclei details |
| **Median** | **`3×3`** | — | **`3.69s`** | **`64.21`** | **`3.925`** | `6.823` | **Lowest MAD & sharpest edges; shortlisted** |
| Median | `5×5` | — | `14.52s` | `62.82` | `7.963` | `11.688` | Over-smooths nuclear texture |
| Median | `7×7` | — | `17.42s` | `61.29` | `11.513` | `16.121` | Severe detail loss (highest RMSE) |

#### B. 3-Slide Filtering Validation ([validation_metrics.csv](./results/member2/filtered/validation/validation_metrics.csv)) & 4-Angle GLCM Texture Summary ([texture_features_summary.csv](./results/member2/texture/texture_features_summary.csv))

| Validation Slide | Method | MAD | RMSE | GLCM Contrast | GLCM Homogeneity | GLCM Energy | GLCM Correlation |
|---|---|---:|---:|---:|---:|---:|---:|
| **`TCGA-21-5784`** | Original Enhanced H | — | — | `1.5952` | `0.6966` | `0.0327` | `0.9528` |
| | Median `3×3` | **`3.232`** | `5.860` | `1.2343` | **`0.7575`** | **`0.0410`** | `0.9625` |
| | Gaussian `3×3, σ=0.8` | `3.665` | **`5.252`** | **`1.1096`** | `0.7362` | `0.0383` | **`0.9656`** |
| **`TCGA-21-5786`** | Original Enhanced H | — | — | `1.9431` | `0.6590` | `0.0186` | `0.9462` |
| | Median `3×3` | **`4.022`** | `7.115` | `1.4169` | **`0.7278`** | **`0.0238`** | `0.9595` |
| | Gaussian `3×3, σ=0.8` | `4.359` | **`6.164`** | **`1.2729`** | `0.7031` | `0.0221` | **`0.9627`** |
| **`TCGA-38-6178`** | Original Enhanced H | — | — | `2.2378` | `0.6351` | `0.0158` | `0.9391` |
| | Median `3×3` | **`4.465`** | `7.646` | `1.6192` | **`0.7091`** | **`0.0204`** | `0.9545` |
| | Gaussian `3×3, σ=0.8` | `4.890` | **`6.708`** | **`1.4361`** | `0.6811` | `0.0188` | **`0.9584`** |

- **Member 2's Sharpening Pilot ([sharpening_metrics.csv](./results/member2/sharpened/pilot/sharpening_metrics.csv)):** Tested Laplacian ($\alpha = 0.5, 1.0, 1.5 \rightarrow$ MAD `9.20–24.59`, RMSE `12.88–33.10`, Std rising to `79.56`) and Unsharp Masking ($5\times5, \sigma=1.0$, amount $0.5, 1.0, 1.5 \rightarrow$ MAD `3.00–8.85`, RMSE `4.15–12.06`). Because Stage 1 had *already* applied CLAHE local contrast enhancement, further sharpening amplified chromatin graininess rather than helping thresholding.
- **Member 2's Handover Conclusion:** Handed off **`Gaussian 3×3 (σ=0.8)`** (consistently lower RMSE and GLCM Contrast, higher Correlation) and **`Median 3×3`** (consistently lower MAD, higher GLCM Homogeneity and Energy) to Member 3 as preliminary candidates without claiming segmentation superiority.

---

## 4. Member 3 (Stage 3) — Complete File-by-File Breakdown, 11-Candidate Design & Handover

### 4.1 Every File Created by Member 3
- **Core Modules (`src/stage3_segmentation/`):**
  1. [thresholding.py](./src/stage3_segmentation/thresholding.py):
     - `global_threshold(image, threshold, foreground)`: Explicit `"bright"` (`image > threshold`, used for Hematoxylin) and `"dark"` (`image < threshold`, used for RGB grayscale) polarities.
     - `otsu_threshold_value(image)` & `otsu_threshold(image, foreground)`: Manual 256-bin histogram accumulation maximizing between-class variance $\sigma_B^2(t) = \omega_0(t)\omega_1(t)[\mu_0(t) - \mu_1(t)]^2$; safely returns an all-`False` mask on constant images.
     - `adaptive_threshold(image, window_size, foreground, offset=0.0)`: $O(H \cdot W)$ **integral-image (summed-area table)** local mean with border-clipped windows (`pixel > local_mean - offset` for bright polarity).
  2. [morphology.py](./src/stage3_segmentation/morphology.py):
     - `structuring_element(shape="square", size=3)`: Odd-sized `"square"`, `"cross"`, or Euclidean `"disk"` `bool` structuring elements.
     - `erosion`, `dilation`, `opening` (erosion $\rightarrow$ dilation), `closing` (dilation $\rightarrow$ erosion) with explicit `False`-valued padding outside image borders.
     - `fill_holes(mask, connectivity=4)`: Labels background `~mask` via `connected_components`, identifies exterior background labels touching the 4 image borders, and fills only interior unreachable holes `mask | (background & ~exterior)`.
     - `boundary_extraction(mask, element)`: `mask & ~erosion(mask, element)`.
  3. [connected_components.py](./src/stage3_segmentation/connected_components.py):
     - `connected_components(mask, connectivity=8)`: Manual horizontal **run-length encoding + path-compressed Union-Find (`_UnionFind`)**, returning contiguous `int32 (H, W)` labels (`0` = background, `1..N` = connected foreground blobs) and `count`. *(Does not split touching nuclei!)*
  4. [feature_extraction.py](./src/stage3_segmentation/feature_extraction.py):
     - `extract_features(labels)`: Computes **7 pixel-level shape descriptors** per component: `area_px`, `perimeter_px` (4-neighbor exposed pixel edges), `circularity` ($\frac{4\pi A}{P^2}$), `equivalent_diameter_px` ($\sqrt{4A/\pi}$), `eccentricity` (from closed-form $2\times2$ pixel-coordinate covariance eigenvalues $\sqrt{1 - \lambda_{\min}/\lambda_{\max}}$), bounding-box `aspect_ratio`, and `solidity` ($A / A_{\text{convex\_hull}}$ via Andrew's monotone-chain convex hull on pixel corners + Shoelace formula).
  5. [pipeline.py](./src/stage3_segmentation/pipeline.py): `segment_image(...)` returning `raw_mask`, `cleaned_mask`, `labels`, `component_count`, `threshold_value`, and `features`.
- **Experiments, Notebook & Tests:**
  - [run_stage3_experiments.py](./experiments/member3_experiments/run_stage3_experiments.py), [candidate_handover.py](./experiments/member3_experiments/candidate_handover.py), [Member3_Segmentation_Experiments.ipynb](./notebooks/Member3_Segmentation_Experiments.ipynb) (26 cells), [MEMBER3_CANDIDATE_HANDOVER.md](./MEMBER3_CANDIDATE_HANDOVER.md), and 6 `pytest` files (`tests/test_member3_*.py`).

### 4.2 Why Member 3 Created Those Exact 11 Candidates on Those Exact 3 Slides
1. **Why Those 3 Slides?** Member 3 chose 3 contrasting tissue regimes from Stage 1:
   - `TCGA-18-5592-01Z-00-DX1`: Stage 1 normalization reference slide (dense, large pleomorphic tumor nuclei).
   - `TCGA-B0-5710-01Z-00-DX1`: Sparse, background/stroma-rich slide.
   - `TCGA-KB-A93J-01A-01-TS1`: Highly crowded, high-Hematoxylin nuclei slide.
2. **Why 11 Candidates (One-Factor-at-a-Time Ablation)?**
   - Because Member 3 did **not** touch the `.xml` Ground-Truth annotations (leaving accuracy evaluation strictly to Member 4!), he refused to guess a winner.
   - Instead of $3 \times 3 \times 3 \times 5 = 135$ Cartesian combinations, he set **Candidate #1 (`h_clahe_otsu_no_filter_no_morphology`)** as the baseline control and changed **one single stage at a time**:
     - **Inputs (#2, #3):** `#2` swaps `h_clahe` for `h_raw` (testing whether Stage 1's CLAHE over-amplified background texture); `#3` swaps H for `rgb_gray` (`foreground="dark"`, testing whether Stage 1's stain separation was necessary). *(That is why ONLY Candidate #2 uses `h_raw`, Candidate #3 uses `rgb_gray`, and the other 9 candidates use `h_clahe`!)*
     - **Thresholds (#4, #5):** `#4` tests fixed `Global 128`; `#5` tests local `Adaptive (window=31, offset=8)`.
     - **Member 2 Filters (#6, #7):** `#6` reuses Member 2's `Median 3×3`; `#7` reuses Member 2's `Gaussian 3×3 (σ=0.8)`. (Member 3 excluded $5\times5$ and $7\times7$ kernels because visual screening showed no broad impulse noise warranting nuclear-boundary blur.)
     - **Member 3 Morphology (#8–#11):** `#8` tests `fill_holes` (4-connected background); `#9` tests square `opening 3×3`; `#10` tests square `closing 3×3`; `#11` tests `opening 3×3 -> closing 3×3`. (Excluded `closing -> opening` as unmotivated by mask topology.)

---

## 5. Member 4 (YOUR WORK — Stage 4) — Complete Technical Implementation & Justifications

### 5.1 Every File Created by Member 4
- **Stage 4 Package (`src/stage4_analysis/`):**
  1. [annotations.py](./src/stage4_analysis/annotations.py): `find_annotation_xml`, `parse_monuseg_xml`, `rasterize_polygon`, `annotations_to_masks`, `load_ground_truth_masks`, `save_ground_truth_masks`.
  2. [distance_transform.py](./src/stage4_analysis/distance_transform.py): `squared_euclidean_distance_transform`, `euclidean_distance_transform`.
  3. [watershed.py](./src/stage4_analysis/watershed.py): `detect_nuclei_markers`, `marker_controlled_watershed`, `find_instance_boundaries`, `relabel_contiguous`, `colorize_instances`, `watershed_segmentation`.
  4. [evaluation.py](./src/stage4_analysis/evaluation.py): `evaluate_pixel_level`, `dice_coefficient`, `intersection_over_union`, `pixel_precision_recall_f1`, `match_instances`, `compute_aji`, `evaluate_instance_level`, `evaluate_segmentation`.
  5. [visualization.py](./src/stage4_analysis/visualization.py): `extract_mask_contours`, `create_contour_overlay`, `create_error_map`, `render_watershed_mask_with_splits`, `plot_ground_truth_figure`, `plot_stage4_report_figure`.
  6. [pipeline.py](./src/stage4_analysis/pipeline.py) & [__init__.py](./src/stage4_analysis/__init__.py): Handover loader (`load_member3_handover_manifest`, `load_member3_candidate_run`), live 37-slide / custom-image runner (`load_stage1_case`, `preprocess_custom_rgb_image`, `run_stages_2_to_4_on_case`), evaluator (`evaluate_handover_candidate`), and exporter (`export_stage4_outputs`).
- **Accelerated 37-Slide Tkinter Desktop GUI (`src/gui/`):**
  - [app.py](./src/gui/app.py) & [__init__.py](./src/gui/__init__.py): `NucleoScopeController` (multi-tier LRU RAM cache + 37-slide `.gt_cache` disk cache) and `NucleoScopeApp` (background worker thread, 180 ms Spinbox debouncing, persistent `AxesImage.set_data()` canvases, lazy 3-tab rendering, live metrics comparison table, and 1-click export).
- **Executed Notebook & Test Suites:**
  - [Member4_Watershed_Evaluation.ipynb](./notebooks/Member4_Watershed_Evaluation.ipynb) (executed top-to-bottom with 8 inline PNG figures and printed tables).
  - [test_member4_annotations.py](./tests/test_member4_annotations.py), [test_member4_watershed.py](./tests/test_member4_watershed.py), [test_member4_evaluation.py](./tests/test_member4_evaluation.py), [test_member4_integration.py](./tests/test_member4_integration.py).

### 5.2 Step-by-Step Algorithmic & Biological Justifications (Member 4)
1. **MoNuSeg XML Ground-Truth Rasterization (`annotations.py`):**
   - Extracts `<Region><Vertices><Vertex X="" Y=""/>` coordinates (`(col, row)`), skipping negative ROAs (`NegativeROA="1"`), `<3`-vertex entries, and zero-area collinear degeneracies.
   - Rasterizes each polygon inside its clipped local bounding box via `Pillow` (`ImageDraw.polygon`), assigns pixels using **unassigned-pixels-first** resolution so overlapping pathologist pen strokes never erase smaller earlier nuclei (`480/480`, `359/359`, and `1391/1391` nuclei preserved!), and saves instance masks as **16-bit lossless PNG (`uint16`, `0..65,535`)** + `int32` `.npy` because standard 8-bit PNG (`0..255`) would corrupt slides with $>255$ nuclei!
2. **Small Internal Hole Filling ($\le 64\text{ px}^2$) + Exact 2D Euclidean Distance Transform (`distance_transform.py` & `watershed.py`):**
   - **Justification for $\le 64\text{ px}^2$ hole fill before EDT:** Vesicular cancer nuclei have pale interiors that create tiny black holes inside Stage 3 masks. Without filling small enclosed holes first (reusing Member 3's `fill_holes`), a 2-pixel central hole sets $D = 0$ inside the nucleus, creating a ring of 6–8 false peaks around the perimeter! Limiting the fill to $\le 64\text{ px}^2$ prevents ring-shattering while preserving large genuine background gaps between separate cells.
   - **Justification for Exact Meijster Separable EDT:** Computes exact 1D vertical column distances followed by exact 1D horizontal parabola minimization $D^2(y,x) = \min_u ((x-u)^2 + g^2(y,u))$ with early termination ($\Delta x^2 \ge \max D^2$) in pure NumPy—zero octagon/diamond chamfer distortion.
3. **Gaussian Relief Smoothing + Disk NMS Markers + Meyer's 4096-Bucket Hierarchical Queue Watershed (`watershed.py`):**
   - **Separable 1D Gaussian Smoothing (`smooth_sigma = 1.2`):** Reuses Member 2's `gaussian_kernel` to smooth 1-pixel staircase contour ripples on the distance ridge so single nuclei aren't over-segmented.
   - **Descending-Height Euclidean Disk NMS (`min_peak_distance = 9 px`, `min_peak_value = 2.5 px`) + Fallback:** Ranks $3\times3$ local maxima from tallest to shortest and suppresses neighbors within a `9 px` radius (matching $40\times$ nuclear radius $\approx 10\text{--}17\text{ px}$), merging flat plateaus into 1 seed. An **isolated-component fallback** then checks every connected component (with area $\ge \text{min\_area\_px} = 20\text{ px}$) and places 1 seed at `argmax(distance)` if none passed `min_peak_value`, guaranteeing small lymphocytes are never lost.
   - **Single-Seed Fast Path + Meyer's 4096-Bucket Hierarchical Queue:** Any connected component containing only 1 unique marker ID cannot be reached by competing markers across background and is labeled instantaneously via lookup table; multi-marker touching clumps are flooded in ascending order of `-smoothed_distance` across 4,096 FIFO `deque` elevation buckets, splitting touching clumps cleanly along their narrowest constriction saddle in ~0.5s.
4. **Pixel-Level vs. Instance-Level Evaluation (`evaluation.py`):**
   - **Pixel-Level (`Dice`, `IoU`, `Precision`, `Recall`, `F1`):** Evaluates binary foreground vs. background (`pred > 0` vs. `gt > 0`), returning `1.0` when both masks are empty and `0.0` when only one is empty.
   - **Instance-Level (`match_instances` at $\text{IoU} \ge 0.5$ & `compute_aji`):** Packs overlapping `(gt_idx, pred_idx)` pixel pairs into 64-bit integer keys for $O(N)$ sparse contingency counting. **AJI** (Kumar et al., IEEE TMI 2017) matches each GT nucleus $G_i$ to its max-IoU predicted nucleus $S_{j^*}$, accumulating $\sum |G_i \cap S_{j^*}|$ over $\sum |G_i \cup S_{j^*}| + \sum_{k \notin \text{Used}} |S_k|$—simultaneously penalizing merged clumps (repeatedly adding a giant clump's area to the denominator) and over-split/false-positive fragments (adding unused prediction areas to the denominator).

---

## 6. Complete Master Benchmark Results & Cross-Stage Justifications

### 6.1 Summary Table Across All 11 Member 3 Candidates (Averaged Over the 3 Handover Slides)
*(Source: [handover_evaluation_summary.csv](./results/member4/handover_evaluation_summary.csv))*

| Rank | Candidate ID | Mean Pixel Dice | Mean Pixel IoU | Mean Pixel Prec | Mean Pixel Rec | Member 3 CC AJI | **Member 4 WS AJI** | **AJI Gain ($\Delta$)** | M3 Inst F1 | **WS Inst F1** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`h_raw_otsu_no_filter_no_morphology` (#2)** | **0.8149** | **0.6906** | **0.8208** | 0.8168 | 0.3209 | **0.5422** | +0.2213 | 0.2873 | **0.5662** |
| **2** | `h_clahe_global128_no_filter_no_morphology` (#4) | 0.7568 | 0.6208 | 0.6798 | 0.8951 | 0.1760 | **0.4732** | +0.2972 | 0.1695 | 0.4809 |
| **3** | `h_clahe_otsu_no_filter_opening3` (#9) | 0.7326 | 0.5951 | 0.6549 | 0.9014 | 0.1707 | **0.4375** | +0.2668 | 0.2396 | 0.4459 |
| **4** | `h_clahe_otsu_gaussian3_sigma0.8_no_morphology` (#7) | 0.7230 | 0.5871 | 0.6405 | 0.9098 | 0.1210 | **0.4306** | +0.3096 | 0.1803 | 0.4542 |
| **5** | `h_clahe_otsu_median3_no_morphology` (#6) | 0.7223 | 0.5858 | 0.6385 | 0.9102 | 0.1198 | **0.4278** | +0.3079 | 0.1864 | 0.4447 |
| **6** | `h_clahe_otsu_no_filter_no_morphology` (#1 — Control) | 0.7200 | 0.5826 | 0.6368 | 0.9071 | 0.1225 | **0.4274** | +0.3048 | 0.1370 | 0.4394 |
| **7** | `h_clahe_otsu_no_filter_opening3_closing3` (#11) | 0.7301 | 0.5934 | 0.6477 | 0.9091 | 0.1073 | **0.4233** | +0.3160 | 0.2049 | 0.4545 |
| **8** | `h_clahe_otsu_no_filter_fill_holes` (#8) | 0.7148 | 0.5816 | 0.6258 | **0.9222** | 0.1230 | **0.4203** | +0.2973 | 0.1380 | **0.4836** |
| **9** | `h_clahe_otsu_no_filter_closing3` (#10) | 0.7139 | 0.5778 | 0.6238 | 0.9184 | 0.0764 | **0.4073** | **+0.3309** | 0.1078 | 0.4390 |
| **10** | `rgb_gray_otsu_no_filter_no_morphology` (#3) | 0.6947 | 0.5518 | 0.6185 | 0.8869 | 0.0916 | **0.3776** | +0.2861 | 0.1290 | 0.3894 |
| **11** | `h_clahe_adaptive31_offset8_no_filter_no_morphology` (#5) | 0.6198 | 0.4737 | 0.5080 | 0.9020 | 0.0739 | **0.3659** | +0.2920 | 0.1189 | 0.3663 |

---

### 6.2 Complete 33-Run Per-Slide × Per-Candidate Master Table
*(Source: [handover_evaluation_per_image.csv](./results/member4/handover_evaluation_per_image.csv) — Ground-Truth Nuclei Counts & True Foreground Fractions: `TCGA-18-5592` = **480 nuclei [40.18% FG]**; `TCGA-B0-5710` = **359 nuclei [11.69% FG]**; `TCGA-KB-A93J` = **1,391 nuclei [36.71% FG]**)*

| # | Candidate Recipe | Slide ID | GT | M3 CCs | WS Nuclei | WS Dice | WS IoU | WS Prec | WS Rec | M3 AJI | **WS AJI** | **$\Delta$ AJI** | M3 InstF1 | **WS InstF1** |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | `h_clahe_otsu_none_none` | `TCGA-18-5592` | 480 | 1666 | 1115 | 0.8054 | 0.6742 | 0.8130 | 0.7979 | 0.2443 | 0.4227 | +0.1784 | 0.1594 | 0.3423 |
| 01 | `h_clahe_otsu_none_none` | `TCGA-B0-5710` | 359 | 2419 | 1148 | 0.5090 | 0.3414 | 0.3470 | 0.9552 | 0.0064 | 0.2913 | +0.2848 | 0.0389 | 0.2389 |
| 01 | `h_clahe_otsu_none_none` | `TCGA-KB-A93J` | 1391 | 1043 | 1477 | 0.8455 | 0.7323 | 0.7504 | 0.9682 | 0.1168 | 0.5681 | +0.4513 | 0.2128 | 0.7371 |
| **02** | **`h_raw_otsu_none_none`** | `TCGA-18-5592` | 480 | 1074 | 1020 | 0.7938 | 0.6581 | **0.8831** | 0.7209 | 0.2864 | 0.4089 | +0.1225 | 0.2600 | 0.3160 |
| **02** | **`h_raw_otsu_none_none`** | **`TCGA-B0-5710`** | 359 | 2089 | **633** | **0.7670** | **0.6221** | **0.7272** | 0.8115 | 0.4203 | **0.5383** | +0.1180 | 0.1732 | **0.5504** |
| **02** | **`h_raw_otsu_none_none`** | **`TCGA-KB-A93J`** | 1391 | 992 | **1462** | **0.8837** | **0.7917** | **0.8520** | 0.9179 | 0.2559 | **0.6794** | +0.4235 | 0.4289 | **0.8321** |
| 03 | `rgb_gray_otsu_none_none` | `TCGA-18-5592` | 480 | 1354 | 1114 | 0.7923 | 0.6561 | 0.8337 | 0.7548 | 0.2281 | 0.3931 | +0.1651 | 0.1854 | 0.2898 |
| 03 | `rgb_gray_otsu_none_none` | `TCGA-B0-5710` | 359 | 1437 | 1075 | 0.4796 | 0.3154 | 0.3222 | 0.9379 | 0.0040 | 0.2638 | +0.2599 | 0.0535 | 0.2315 |
| 03 | `rgb_gray_otsu_none_none` | `TCGA-KB-A93J` | 1391 | 1066 | 1491 | 0.8123 | 0.6839 | 0.6998 | 0.9680 | 0.0427 | 0.4759 | +0.4332 | 0.1481 | 0.6468 |
| 04 | `h_clahe_global128_none_none` | `TCGA-18-5592` | 480 | 1663 | 1112 | 0.8060 | 0.6750 | 0.8095 | 0.8026 | 0.2392 | 0.4258 | +0.1866 | 0.1531 | 0.3405 |
| 04 | `h_clahe_global128_none_none` | `TCGA-B0-5710` | 359 | 2432 | 1011 | 0.6043 | 0.4330 | 0.4482 | 0.9271 | 0.1220 | 0.3803 | +0.2584 | 0.0745 | 0.3299 |
| 04 | `h_clahe_global128_none_none` | `TCGA-KB-A93J` | 1391 | 1064 | 1504 | 0.8600 | 0.7544 | 0.7818 | 0.9555 | 0.1668 | 0.6136 | +0.4467 | 0.2811 | 0.7724 |
| 05 | `h_clahe_adaptive31_none_none` | `TCGA-18-5592` | 480 | 2424 | 1880 | 0.6901 | 0.5268 | 0.6050 | 0.8029 | 0.0693 | 0.3078 | +0.2385 | 0.0826 | 0.1932 |
| 05 | `h_clahe_adaptive31_none_none` | `TCGA-B0-5710` | 359 | 2525 | 2042 | 0.3676 | 0.2252 | 0.2280 | 0.9481 | 0.0009 | 0.2039 | +0.2031 | 0.0222 | 0.1874 |
| 05 | `h_clahe_adaptive31_none_none` | `TCGA-KB-A93J` | 1391 | 1355 | 1808 | 0.8019 | 0.6692 | 0.6911 | 0.9550 | 0.1514 | 0.5859 | +0.4344 | 0.2520 | 0.7183 |
| 06 | `h_clahe_otsu_median3_none` | `TCGA-18-5592` | 480 | 800 | 1011 | 0.8115 | 0.6827 | 0.8173 | 0.8057 | 0.2404 | 0.4464 | +0.2059 | 0.2563 | 0.3756 |
| 06 | `h_clahe_otsu_median3_none` | `TCGA-B0-5710` | 359 | 1160 | 1091 | 0.5101 | 0.3424 | 0.3477 | 0.9568 | 0.0143 | 0.2847 | +0.2703 | 0.0711 | 0.2359 |
| 06 | `h_clahe_otsu_median3_none` | `TCGA-KB-A93J` | 1391 | 749 | 1446 | 0.8455 | 0.7323 | 0.7504 | 0.9681 | 0.1047 | 0.5523 | +0.4476 | 0.2318 | 0.7226 |
| 07 | `h_clahe_otsu_gauss3_none` | `TCGA-18-5592` | 480 | 878 | 1019 | 0.8113 | 0.6825 | 0.8170 | 0.8056 | 0.2444 | 0.4408 | +0.1965 | 0.2459 | 0.3709 |
| 07 | `h_clahe_otsu_gauss3_none` | `TCGA-B0-5710` | 359 | 1353 | 1085 | 0.5086 | 0.3410 | 0.3460 | 0.9593 | 0.0095 | 0.2870 | +0.2775 | 0.0607 | 0.2493 |
| 07 | `h_clahe_otsu_gauss3_none` | `TCGA-KB-A93J` | 1391 | 777 | 1448 | 0.8491 | 0.7377 | 0.7583 | 0.9645 | 0.1092 | 0.5639 | +0.4547 | 0.2343 | 0.7425 |
| **08** | **`h_clahe_otsu_none_fill_holes`** | **`TCGA-18-5592`** | 480 | 1652 | **854** | **0.8269** | **0.7049** | 0.8158 | **0.8383** | 0.2472 | **0.5032** | +0.2560 | 0.1614 | **0.4723** |
| 08 | `h_clahe_otsu_none_fill_holes` | `TCGA-B0-5710` | 359 | 2345 | 919 | 0.4739 | 0.3105 | 0.3146 | 0.9598 | 0.0057 | 0.2038 | +0.1981 | 0.0399 | 0.2441 |
| 08 | `h_clahe_otsu_none_fill_holes` | `TCGA-KB-A93J` | 1391 | 1043 | 1452 | 0.8435 | 0.7294 | 0.7471 | 0.9686 | 0.1161 | 0.5539 | +0.4378 | 0.2128 | 0.7344 |
| 09 | `h_clahe_otsu_none_opening3` | `TCGA-18-5592` | 480 | 642 | 1101 | 0.8046 | 0.6731 | 0.8264 | 0.7840 | 0.2930 | 0.4152 | +0.1222 | 0.3244 | 0.3251 |
| 09 | `h_clahe_otsu_none_opening3` | `TCGA-B0-5710` | 359 | 1029 | 1169 | 0.5430 | 0.3727 | 0.3796 | 0.9534 | 0.0731 | 0.3181 | +0.2450 | 0.1153 | 0.2618 |
| 09 | `h_clahe_otsu_none_opening3` | `TCGA-KB-A93J` | 1391 | 730 | 1478 | 0.8502 | 0.7395 | 0.7587 | 0.9669 | 0.1461 | 0.5792 | +0.4331 | 0.2791 | 0.7508 |
| 10 | `h_clahe_otsu_none_closing3` | `TCGA-18-5592` | 480 | 1122 | 906 | 0.8168 | 0.6904 | 0.8074 | 0.8265 | 0.1757 | 0.4588 | +0.2831 | 0.1548 | 0.4127 |
| 10 | `h_clahe_otsu_none_closing3` | `TCGA-B0-5710` | 359 | 1554 | 1010 | 0.4865 | 0.3215 | 0.3259 | 0.9593 | 0.0033 | 0.2620 | +0.2587 | 0.0335 | 0.2264 |
| 10 | `h_clahe_otsu_none_closing3` | `TCGA-KB-A93J` | 1391 | 679 | 1374 | 0.8382 | 0.7215 | 0.7383 | 0.9695 | 0.0503 | 0.5011 | +0.4508 | 0.1353 | 0.6778 |
| 11 | `h_clahe_otsu_none_open_close` | `TCGA-18-5592` | 480 | 467 | 906 | 0.8147 | 0.6873 | 0.8261 | 0.8035 | 0.2308 | 0.4480 | +0.2172 | 0.3147 | 0.3968 |
| 11 | `h_clahe_otsu_none_open_close` | `TCGA-B0-5710` | 359 | 668 | 994 | 0.5308 | 0.3612 | 0.3674 | 0.9558 | 0.0314 | 0.3040 | +0.2726 | 0.1207 | 0.2690 |
| 11 | `h_clahe_otsu_none_open_close` | `TCGA-KB-A93J` | 1391 | 473 | 1370 | 0.8449 | 0.7315 | 0.7497 | 0.9679 | 0.0596 | 0.5178 | **+0.4582** | 0.1792 | 0.6976 |

---

### 6.3 Deep Cross-Stage Scientific Synthesis (How Every Result Connects Members 1 → 2 → 3 → 4)

1. **Validating Member 1's Stain Separation (`#1/#2` vs. `#3 RGB Grayscale`):**
   - `rgb_gray` (#3) achieved only `0.3776` Mean AJI (`0.6947` Dice) vs. `0.5422` Mean AJI (`0.8149` Dice) on separated Hematoxylin (`#2`), because Eosin-stained pink collagen and cytoplasm darken RGB luminance and create false positives. This quantitatively proves **Member 1's Beer-Lambert color deconvolution** was essential.
2. **Connecting Member 1's Cell 58 (`49.43%` CLAHE FG) & Member 3's Hypothesis to Member 4's Winner (`#2 Raw H` vs. `#1 CLAHE H`):**
   - In Stage 1 Cell 58, CLAHE pushed mean Otsu foreground across the 37 slides to `49.43%` (vs. `37.21%` on Raw H). Member 3 noticed CLAHE amplified fine background texture and added Candidate #2 (`h_raw`) as an ablation test.
   - On sparse slide `TCGA-B0-5710` (true GT foreground = **`11.69%`**), `h_clahe` + Otsu predicted **`33.07%` foreground** (`Precision = 0.3470`, `AJI = 0.2913`) because CLAHE equalized empty stromal tiles! Unenhanced `h_raw` + Otsu predicted **`13.79%` foreground**—almost matching the true `11.69%`!—doubling Precision to **`0.7272`** and jumping AJI to **`0.5383`** (and **`0.6794` AJI / `0.8321` Inst F1** on crowded `TCGA-KB-A93J`).
3. **Validating Member 2's Shortlisted $3\times3$ Filters (`#6 Median 3×3` & `#7 Gaussian 3×3, σ=0.8` vs. `#1 Unfiltered`):**
   - Both filters suppressed CLAHE pixel speckle, cutting raw Stage 3 connected components nearly in half on `TCGA-18-5592` (`1,666` $\rightarrow$ `800` Median / `878` Gaussian) and improving both Pixel Dice (`0.7200` $\rightarrow$ `0.7223` / `0.7230`) and Watershed AJI (`0.4274` $\rightarrow$ `0.4278` / `0.4306`), with `Gaussian 3×3 (σ=0.8)` slightly ahead—matching Member 2's lower-RMSE validation finding!
4. **Validating Member 3's Morphology Trade-Offs (`#8 Fill Holes`, `#9 Opening`, `#10 Closing`, `#11 Open+Close`):**
   - **`fill_holes` (#8) Won Slide `TCGA-18-5592` (`AJI = 0.5032`, `Dice = 0.8269` — #1 of all 11 candidates on that slide!):** `TCGA-18-5592` contains large vesicular tumor nuclei with pale hollow interiors larger than `64 px²`; filling all enclosed holes matched the solid pathologist polygons and prevented hollow-ring over-segmentation (`854` instances vs. `1,115` without hole-fill). However, on noisy `TCGA-B0-5710`, `fill_holes` filled large background loops of CLAHE stromal webs (`FG = 36.53%`), lowering AJI there (`0.2038`).
   - **`opening 3×3` (#9) Was Best Overall Among CLAHE Morphology Recipes (`0.4375` Mean AJI):** Shaved off thin 1–2 px noise bridges and stromal specks (`TCGA-B0-5710` AJI rose from `0.2913` to `0.3181`; `TCGA-KB-A93J` rose from `0.5681` to `0.5792`).
   - **`closing 3×3` (#10) Demonstrated Severe Bridging Rescued by Watershed:** Closing bridged narrow inter-nuclear gaps, collapsing Member 3's CC AJI to `0.0764` (`0.0503` on `TCGA-KB-A93J`), which Member 4's Watershed cut back apart for a **`+0.3309` mean AJI rescue** (`+0.4582` on `#11`).
5. **Proving Member 4's Watershed Value Across All 33 Runs:**
   - Every single one of the 33 `(candidate, slide)` pairs improved substantially in AJI after Member 4's marker-controlled watershed, turning connected-component under-segmentation (`473–1,043` merged clumps on a `1,391`-nucleus slide) into separated individual nuclei (`1,370–1,504` instances, Instance F1 up to **`0.8321`**).

---

## 7. Complete Test Suite Verification Across All 4 Members

Every test file in `tests/` was executed and verified passing:
- **Stage 1 (`tests/test.py`):** Verified OD conversion, stain normalization/deconvolution, and CLAHE shapes & dtypes on `TCGA-21-5786-01Z-00-DX1.tif`.
- **Stage 2 (`6` files — `tests/test_member2_*.py`):** Filtering, 16-level quantization, 4-angle GLCM construction, 4 Haralick features, Laplacian sharpening, and Unsharp masking (**100% passing**).
- **Stage 3 (`6` files — `tests/test_member3_*.py`):** Polarity thresholding, Otsu, integral-image adaptive threshold, binary morphology, border-flood hole filling, run-length Union-Find connected components, 7 shape features, pipeline, and handover manifest exporter (**100% passing**).
- **Stage 4 (`4` files — `tests/test_member4_*.py`):**
  - `test_member4_annotations.py` (`7 passed`): Valid/malformed/NegativeROA XML parsing, polygon clipping, touching/overlapping ID preservation, empty masks, 16-bit PNG `>255` ID round-trip, and real 480-nucleus `TCGA-18-5592-01Z-00-DX1.xml` verification.
  - `test_member4_watershed.py` (`6 passed`): Analytical exact EDT distances, empty/solid masks, 2-disk and 3-disk touching nuclei separation, small isolated lymphocyte preservation, colorization.
  - `test_member4_evaluation.py` (`4 passed`): Hand-calculated Dice, IoU, Precision, Recall, F1, empty-mask zero-division guards, 1-to-1 matching, and exact Kumar et al. AJI merged + unused-FP penalties.
  - `test_member4_integration.py` (`3 passed`): All 33 Member 3 handover runs manifest check, real crowded-slide watershed AJI gain (`> +0.25`), custom synthetic H&E live Stage 1–4 pipeline, and GUI controller + file export.
- **Combined Pytest Suite:** **`144 passed, 0 failed`**.

---

## 8. How the GUI Bridges All 4 Members Across All 37 Slides

Launch from the repository root:
```bash
python -m src.gui.app
```

- **How It Works Without Running 407 Combinations at Once:**
  - The GUI runs **on-demand (`1 selected photo × 1 selected setting at a time`)** on a non-blocking background thread (`~1.7s–2.2s` per click):
    - **In `"Live Pipeline"` mode (works on ALL 37 MoNuSeg slides + custom `.tif`/`.png` files):** Loads Member 1's precomputed Stage 1 channels for the chosen slide, runs Member 2's filter (if selected) + Member 3's thresholding/morphology/connected-components live in RAM, runs Member 4's EDT + Hierarchical-Queue Watershed, loads the slide's pre-cached MoNuSeg `.xml` Ground Truth (`results/member4/.gt_cache/`), and displays all 3 visual tabs + the side-by-side Stage 3 vs. Stage 4 evaluation table.
    - **In `"Member 3 Saved Handover Mask"` mode (enabled on the 3 handover slides):** Loads Member 3's exact pre-saved `.png` & `labels.npy` files from `results/member3/candidate_handover_v1/` and applies Member 4's Watershed + evaluation.

---

## 9. Honest Project Limitations & Future Extensions

1. **Upstream Binary Mask Dependence:** Marker-controlled watershed splits foreground clumps *inside* Stage 3's binary mask; it cannot recover false-negative nuclei missed by Stage 3 thresholding or reject false-positive background stroma admitted by Stage 1 CLAHE + Stage 3 Otsu.
2. **Single Global Scale Parameter (`min_peak_distance = 9 px`):** Fixed Euclidean disk suppression matches uniform $15\text{--}25\text{ px}$ nuclei (`TCGA-KB-A93J`, `Inst F1 = 0.8321`), whereas giant elongated $35\text{--}45\text{ px}$ pleomorphic tumor nuclei (`TCGA-18-5592`) can hold two peaks $>9\text{ px}$ apart and over-split unless `min_peak_distance` is raised (e.g., `15–18 px` in the GUI).
3. **3-Slide Handover vs. 37-Slide Cohort:** Member 3's committed handover benchmark covers 3 representative slides (`33 runs`), where sparse slide `TCGA-B0-5710` carries $1/3$ weight. Extending the batch CSV benchmark across all 37 slides (`407 runs`) using the live Stage 2–4 runner is a straightforward optional extension whenever desired.
