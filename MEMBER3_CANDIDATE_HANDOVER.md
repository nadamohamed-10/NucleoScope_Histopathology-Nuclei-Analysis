# Member 3 Candidate Handover

## In plain language

A **candidate** is one complete, reproducible segmentation recipe to test later. It is not a winner, a probability, or a pipeline already proven to be best. The 11 recipes below were chosen to compare a small number of scientifically motivated alternatives while changing one factor at a time.

A **manifest** is an index and settings record. The candidate `processing_manifest.csv` has one row per candidate and source image. It says which original image and input representation were used, what threshold/filter/morphology settings were applied, and where that run's masks and labels were saved. It is not a ground-truth file and contains no accuracy score.

## Where the files are

- The visual, executable experiments and the explanations are in [notebooks/Member3_Segmentation_Experiments.ipynb](./notebooks/Member3_Segmentation_Experiments.ipynb). Run its cells to display the input, threshold, filter, morphology, mask, label, and feature comparisons.
- The candidate outputs are in [results/member3/candidate_handover_v1/](./results/member3/candidate_handover_v1/).
- [processing_manifest.csv](./results/member3/candidate_handover_v1/processing_manifest.csv) maps source images and candidate IDs to their settings and output files.
- [candidate_definitions.json](./results/member3/candidate_handover_v1/candidate_definitions.json) records the full candidate settings.
- [stage1_processing_manifest.json](./results/member3/candidate_handover_v1/stage1_processing_manifest.json) is a copy of the input Stage 1 manifest, included for provenance.

This handover covers **three representative 1000x1000 images** selected in the existing screening results: a background-rich case, a crowded/high-H case, and the Stage 1 reference image. It contains 11 candidates x 3 images = 33 candidate/image runs. It is not a 37-image candidate sweep.

Each candidate has its own numbered directory. The directory name is a short Windows-safe storage slug; use the full `candidate_id` column in the CSV to identify the recipe. Each image subdirectory contains:

- `raw_mask.png`: threshold output before morphology.
- `cleaned_mask.png`: output after the candidate's morphology step.
- `labels.npy`: int32 connected-component label map; zero is background.

Each candidate directory also has `features.csv`, with pixel-based descriptors for its connected components. Mask PNG values are 0 for background and 255 for foreground. The relative file paths in the manifest are rooted at `candidate_handover_v1/`.

## Why these candidates were included

The reference configuration is enhanced H + Otsu + no filtering + no morphology. Each alternative changes one stage relative to that reference wherever possible. This is not a full Cartesian combination of all parameters.

| Candidate | What changes | Why include it | Main risk or limitation |
|---|---|---|---|
| `h_clahe_otsu_no_filter_no_morphology` | Reference: Stage 1 enhanced H, Otsu, no filter, no morphology | Keeps the already-CLAHE-enhanced H path and both cleanup controls off | Baseline only; not selected as best |
| `h_raw_otsu_no_filter_no_morphology` | Unenhanced H instead of enhanced H | Ablates the existing Stage 1 CLAHE step | Raw H still needs the recorded reference-p99 mapping to uint8 |
| `rgb_gray_otsu_no_filter_no_morphology` | Normalized RGB converted to grayscale; dark foreground | Reference comparison to stain separation | Grayscale includes non-nuclear tissue structure |
| `h_clahe_global128_no_filter_no_morphology` | Fixed global threshold 128 | Reproducible fixed-threshold baseline on the 0-255 scale | A fixed value may not adapt across image intensity distributions |
| `h_clahe_adaptive31_offset8_no_filter_no_morphology` | Adaptive threshold, window 31, offset 8 | Tests local intensity variation | Local tissue texture can also be classified as foreground |
| `h_clahe_otsu_median3_no_morphology` | Member 2 median 3x3 | Tests the impulse-noise hypothesis with an edge-preserving filter | No convincing widespread salt-and-pepper pattern was seen; small nuclei may change |
| `h_clahe_otsu_gaussian3_sigma0.8_no_morphology` | Member 2 Gaussian 3x3, sigma 0.8 | Tests mild smoothing of distributed intensity variation | Can blur nuclear boundaries and fine chromatin |
| `h_clahe_otsu_no_filter_fill_holes` | Hole filling, background connectivity 4 | Tests whether enclosed holes in the binary mask should be filled | Some enclosed dark regions may be real image structure |
| `h_clahe_otsu_no_filter_opening3` | Square opening, 3x3 | Tests removal of small isolated foreground and thin protrusions | Can remove small nuclei or narrow parts |
| `h_clahe_otsu_no_filter_closing3` | Square closing, 3x3 | Tests filling narrow gaps in foreground | Can bridge neighboring nuclei and merge regions |
| `h_clahe_otsu_no_filter_opening3_closing3` | Square opening then closing, each 3x3 | Tests the requested ordered combination | Can inherit both small-object loss and gap-bridging risks |

**Why keep 3x3?** It is a small local pixel-scale comparison, not a universal biological size. The processing manifest has no physical pixel-spacing calibration.

**Why not closing then opening?** The inspected masks did not show a specific feature that motivated testing the reverse order. **Why no larger filters?** The images did not provide evidence for broad noise that warrants the increased smoothing risk. These are scope decisions, not claims that excluded methods are inferior.

**Why is sharpening excluded?** It was a deliberate scope decision, not an oversight. The requested filtering comparison was no filter versus Member 2's median 3x3 and Gaussian 3x3/sigma 0.8; these test noise-removal hypotheses. Sharpening has a different purpose: it boosts high-frequency edges and texture. The reviewed inputs did not show a specific blurred-boundary problem that justified adding it, while enhanced H already has Stage 1 CLAHE applied. Sharpening could also emphasize chromatin/tissue texture or noise and alter threshold masks. Member 2's existing sharpening pilot applies Laplacian and unsharp filters to one image and reports intensity/change summaries plus visual panels; those are not segmentation or boundary-accuracy measurements. Thus there was no evidence-based reason to add sharpened pipelines to this small candidate set. This means sharpening was **not tested for segmentation here**, not that it was proven harmful or inferior. It could be a separate future ablation if an annotated comparison or a clearly observed boundary-blurring issue motivates it.

## What the actual images and screens showed

The H images emphasize nuclei-related stain signal. Stage 1 has already applied CLAHE to enhanced H; the notebook does not repeat it. In the reviewed images, raw and enhanced H remain broadly similar, with modest local contrast redistribution. CLAHE also makes fine tissue/chromatin texture more prominent. Visual contrast alone does not establish a segmentation improvement.

The saved threshold screen shows that output depends on representation and threshold choice. For example, the existing screen for the reference image (`TCGA-18-5592-01Z-00-DX1`) records:

| Representation | Otsu threshold | Foreground polarity | Foreground fraction | 8-connected components |
|---|---:|---|---:|---:|
| Normalized RGB grayscale | 108.74 | Dark | 0.368 | 1,354 |
| Unenhanced H (reference-p99 uint8 mapping) | 131.47 | Bright | 0.331 | 1,074 |
| Enhanced H (CLAHE already applied) | 129.99 | Bright | 0.399 | 1,666 |

These are **descriptive screen outputs**, not scores. A higher/lower foreground fraction or component count does not indicate better agreement with nuclei annotations. The threshold method's assumptions, polarity, and the actual masks should be reviewed; Member 4's annotation-based evaluation is needed to assess accuracy.

In the saved filter comparisons, median and Gaussian outputs look close to the unfiltered images, with local intensity changes. There is no convincing visible evidence of widespread impulse-like salt-and-pepper noise. Median remains a targeted test because of its standard impulse-noise use; Gaussian remains a mild distributed-smoothing comparison. Neither is presumed helpful.

The binary masks contain irregular edges, enclosed dark spaces, small foreground regions, and crowded/touching structures. These observations motivate the morphology alternatives but do not say which topology is correct. Hole filling can cover real spaces; opening can remove small objects; closing can join neighbors. The saved label maps show connected regions, not necessarily individual nuclei.

## Why feature files exist

`features.csv` is generated by the existing manual Member 3 feature extractor from each candidate's connected-component label map. These measurements describe the regions produced by a recipe; they do not improve the mask or measure mask accuracy.

- **Area** counts foreground pixels; **perimeter** counts exposed pixel edges.
- **Circularity** describes compactness; **equivalent diameter** is the diameter of a circle with the same pixel area.
- **Eccentricity** describes elongation from pixel-coordinate covariance; **aspect ratio** compares bounding-box sides.
- **Solidity** compares component area with its pixel-footprint convex hull.

All dimensions are in pixels (except unitless ratios). If two nuclei touch, connected components can give them one shared label, so that row's features describe the merged component, not each nucleus. Pixel-level comparison should use the binary masks; instance-level scoring needs Member 4's separated individual-nucleus labels.

## Reading the manifest

Each row contains:

- `source_image` / `image_id`: original TIFF identifier from the Stage 1 manifest.
- `candidate_id`: full human-readable recipe ID; use this instead of the short numbered folder name.
- `input_representation`, `foreground`, and `threshold_method`: input and polarity contract.
- `threshold_value`, `global_threshold`, `adaptive_window`, `adaptive_offset`: actual or configured threshold settings. Adaptive threshold has no single global threshold value.
- `filter_method`, `filter_size`, `gaussian_sigma`: filtering choice and parameters; blank fields mean not applicable.
- `morphology`, `morphology_shape`, `morphology_size`, `hole_connectivity`: morphology settings. `connectivity` is used for connected-component labels.
- `height`, `width`, `input_dtype`, `input_min`, `input_max`: input/output integrity context.
- `source_*` fields: paths to the Stage 1 input files, relative to `results/stage1_preprocessing/`.
- `raw_mask`, `cleaned_mask`, `labels`, `features`: paths relative to `results/member3/candidate_handover_v1/`.

The notebook's tables and Matplotlib panels are generated by running its cells. Component counts and foreground fractions are diagnostic summaries only. No ground-truth annotations or metrics were used, and none of these candidates is called a final or best pipeline.
Enhanced H + Otsu + No Filter + No Morphology
1. Input: Enhanced Hematoxylin (H channel)

Why?
- Hematoxylin stains nuclei blue/purple.
- The H channel emphasizes nuclei-related information.
- Stage 1 already applied CLAHE to enhance local contrast.
2. Thresholding: Otsu

Why?
- Automatically determines a global threshold from the image histogram.
- Does not require manually choosing a threshold for every image.
- Provides a simple, reproducible starting point.
3. Filtering: None

Why?
- Copilot did not observe convincing widespread salt-and-pepper noise.
- Median or Gaussian filtering might remove small details or blur nuclear boundaries.
- Therefore, he wanted to preserve the original enhanced H image.
4. Morphology: None

Why?
- Morphological operations can change the shape and connectivity of nuclei.
- Opening may remove small nuclei.
- Closing may connect neighboring nuclei.
- Starting without morphology preserves the original thresholding result as a control.