# Member 4 Complete Study Guide, Scientific Justifications & GUI Manual

This document is written so you can **understand 100% of your work from scratch**, **write your university report**, and **confidently answer any question from your professor or TA** during your defense.

---

## Chapter 1: The Big Picture — What Is NucleoScope & What Is Member 4's Job?

### 1.1 What Are We Looking At? (H&E Histopathology Slides)
When doctors biopsy tissue to check for cancer, they stain a thin slice of tissue with two dyes called **H&E**:
- **Hematoxylin (H) — Dark Purple/Blue:** Binds to DNA/RNA inside **cell nuclei**.
- **Eosin (E) — Pink:** Binds to proteins in cytoplasm, muscle, and background connective tissue (**stroma**).

Doctors care deeply about **counting and measuring individual cell nuclei** because cancer cells often have crowded, enlarged, or irregularly shaped nuclei. Our dataset (**MoNuSeg 2018**) contains **37 `1000×1000` H&E microscope slides** from The Cancer Genome Atlas (`TCGA-...`) plus **37 `.xml` files** where pathologists manually traced the outline of every single nucleus (over 21,000 nuclei total).

### 1.2 How the 4 Team Members Connect (The Relay Race)

```mermaid
flowchart TD
    A["Member 1 (Stage 1: Preprocessing)\nSeparates Purple (H) from Pink (E)\n& boosts local contrast with CLAHE"] --> B["Member 2 (Stage 2: Filtering)\nTests Gaussian & Median smoothing\nto reduce small pixel noise"]
    A --> C["Member 3 (Stage 3: Binary Segmentation)\nThresholds bright H pixels into White=Nuclei, Black=Background,\napplies Morphology & Connected Components.\nHands over 11 Candidate Recipes (untested!)"]
    B --> C
    C --> D["Member 4 (Stage 4 — YOUR WORK)\n1. Reads real Pathologist XML files -> Ground-Truth Masks\n2. Splits touching nuclei blobs using Distance Transform + Watershed\n3. Scores everything (Dice, IoU, Precision, Recall, F1, AJI)\n4. Builds Error Maps & the Interactive 37-Slide Desktop GUI"]
```

### 1.3 Why Could the Project NOT Stop at Member 3? (Your Two Big Problems to Solve)

1. **Problem 1 — The "Touching Nuclei" Problem (Under-Segmentation):**
   Member 3 used **Connected Components** (`connected_components.py`), which simply checks which white pixels touch each other. In real tissue, 3, 5, or even 10 nuclei press tightly against one another. Because their white pixels touch, Member 3 gave the entire clump **one single ID**—counting 6 cells as 1 giant cell!
2. **Problem 2 — No Ground Truth & No Winner Yet:**
   Member 3 handed over **11 different candidate recipes** (raw H vs. CLAHE H vs. RGB grayscale, Otsu vs. Global 128 vs. Adaptive, Median vs. Gaussian, Opening vs. Closing vs. Fill Holes) across 3 representative slides (`33 runs`), explicitly writing in `MEMBER3_CANDIDATE_HANDOVER.md`: *"These are unvalidated candidates, not a selected best pipeline. Member 4's annotation-based evaluation is needed to assess accuracy."*

**Your mission as Member 4** was to build the **Ground-Truth XML engine**, split touching clumps using **Classical Marker-Controlled Watershed**, **prove mathematically** which pipeline actually works best, and integrate all 4 stages into a **Desktop GUI**.

---

## Chapter 2: Step-by-Step Justification Behind Every Algorithm You Implemented

Below is **what** each step in `src/stage4_analysis/` does and **why** (the exact engineering & DIP justification you can put in your report).

---

### Step 2.1: Ground-Truth XML Annotation Processing ([annotations.py](./src/stage4_analysis/annotations.py))

#### What happens inside an XML file?
A MoNuSeg `.xml` file is **not** an image—it is a text file listing polygon corner coordinates `(X, Y)` for every nucleus:
```xml
<Region Id="1">
  <Vertices>
    <Vertex X="124.5" Y="310.2"/>
    <Vertex X="126.0" Y="313.8"/>
    ...
  </Vertices>
</Region>
```
We convert these polygon lists into **two `1000×1000` masks**:
1. **Ground-Truth Binary Mask (`bool` / `{0, 255}` PNG):** `White (255)` = any nucleus pixel, `Black (0)` = background. Used for **pixel-level** evaluation.
2. **Ground-Truth Instance-Label Mask (`int32` / 16-bit PNG):** `0` = background, `1` = all pixels inside Nucleus #1, `2` = all pixels inside Nucleus #2, ..., `1391` = all pixels inside Nucleus #1391. Used for **instance-level** evaluation.

#### Justifications for Our Design Decisions
- **Why Jordan Horizontal Ray-Casting (Even-Odd Rule) inside Local Bounding Boxes?**
  - *Concept:* To check if a pixel `(x, y)` lies inside a closed polygon, imagine shooting a horizontal laser beam from `(x, y)` to the right edge of the image. If the beam crosses the polygon's edges an **odd** number of times (1, 3, 5...), the pixel is **inside**; if **even** (0, 2, 4...), it is **outside**. We also include pixels sitting directly on an edge (`distance <= 1e-9`) so integer boundary pixels are never lost.
  - *Justification:* Checking all `1,000,000` pixels of a `1000×1000` slide for each of 1,391 nuclei would check `1.39 billion` pixel-polygon pairs! By first cropping to each nucleus's tiny bounding box (typically `~25×25` pixels) and vectorizing edge checks in chunks of 64 edges in NumPy, we follow the project's **100% pure-NumPy classical DIP rule** (no OpenCV `cv2.fillPoly` needed) while finishing a 1,391-nucleus slide in ~4 seconds.
- **Why "Unassigned-Pixels-First" Overlap Resolution?**
  - *Problem:* When doctors trace two touching nuclei freehand with a stylus, Polygon #2's border occasionally overlaps Polygon #1 by 1–2 pixels. If a large nucleus drawn later blindly overwrote every pixel, it could completely erase a tiny lymphocyte drawn earlier.
  - *Justification:* Assigning `instance_labels` to unassigned (`0`) pixels first guarantees that **two touching nuclei keep distinct integer IDs** and no valid nucleus is accidentally erased (`480/480`, `359/359`, and `1391/1391` polygons preserved on our slides).
- **Why Save Instance Masks as 16-bit PNG (`uint16`) + `.npy` Instead of Standard 8-bit PNG (`uint8`)?**
  - *Problem:* A standard 8-bit grayscale PNG can only store integers from `0` to `255`. However, slide `TCGA-KB-A93J-01A-01-TS1` contains **1,391 nuclei**! Saving IDs `1..1391` into an 8-bit PNG clips or wraps every ID above `255`, destroying the ground truth.
  - *Justification:* Using lossless **16-bit PNG (`uint16`, `0..65,535`)** alongside `int32` `.npy` and an 8-bit **RGB Colored PNG** satisfies the PNG requirement without losing a single nucleus ID.

---

### Step 2.2: Exact 2D Euclidean Distance Transform ([distance_transform.py](./src/stage4_analysis/distance_transform.py))

#### Intuitive Explanation (The "Island & Coastline" Analogy)
Imagine every white foreground pixel in Member 3's binary mask is **dry land** and every black background pixel is **the ocean**.
For every pixel on land, the **Euclidean Distance Transform (EDT)** calculates the straight-line distance:
$$D(y, x) = \min_{(y', x') \in \text{Background}} \sqrt{(y - y')^2 + (x - x')^2}$$

- Pixels right on the nuclear membrane border have $D = 1.0$.
- Pixels right at the **center** of a round nucleus are farthest from the ocean, forming a **bright mountain peak** (e.g., $D = 12.0$).
- When **two round nuclei touch**, their combined outline looks like a **peanut / figure-8**. Because the black background pinches inward at the "waist" of the peanut, the distance map forms **two separate mountain peaks** separated by a lower **pass / saddle** across the waist!

#### Justifications for Our Design Decisions
- **Why Separable Two-Pass Exact EDT (Meijster Algorithm) Instead of 3-4 Chamfer Approximation?**
  - *Justification:* Simple 3×3 chamfer masks only approximate Euclidean distance and create octagon/diamond distortions that shift peak centers on diagonal nuclei. By decomposing squared distance into an exact 1D vertical column sweep followed by a vectorized 1D horizontal minimization $D^2(y,x) = \min_u \big((x-u)^2 + G(y,u)\big)$ with early stopping once $\Delta x^2 \ge \max(D^2)$, we get **100% mathematically exact Euclidean distances** in ~20 milliseconds on a `1000×1000` image using pure NumPy.
- **Why Fill Small Internal Holes ($\le 64\text{ px}^2$) Before Running EDT?**
  - *Biological Problem:* Many cancer nuclei have **vesicular chromatin** (a pale center with a dark purple rim). After Stage 3 thresholding, a single nucleus often has a tiny 2–10 pixel black hole right in its center!
  - *What Goes Wrong Without Hole-Filling:* EDT treats that tiny center hole as "ocean" ($D = 0$), turning one mountain peak into a **volcano crater** with 6–8 small peaks around the rim—causing watershed to shatter **1 cell into 8 wedges**!
  - *Justification:* Filling only small enclosed holes ($\le 64\text{ px}^2$, reusing Member 3's `fill_holes`) eliminates intra-nuclear chromatin holes so each nucleus forms **one clean central peak**, while leaving large genuine background spaces between rings of separate cells untouched.

---

### Step 2.3: Seed Marker Detection & Marker-Controlled Watershed ([watershed.py](./src/stage4_analysis/watershed.py))

![Step-by-Step Watershed Walkthrough on Crowded Tissue](./results/member4/figures/TCGA-KB-A93J-01A-01-TS1_watershed_walkthrough_crop.png)

![8-Panel Report & TP/FP/FN Error Map on Crowded Slide](./results/member4/figures/TCGA-KB-A93J-01A-01-TS1_8panel_crop_report.png)

#### Intuitive Explanation (Flooding Valleys with Colored Water)
1. **Flip the Mountains into Valleys:** We negate the smoothed distance map (`relief = -smoothed_distance`). Now every high nucleus center peak (`+12`) becomes a **deep valley floor (`-12`)**, and the narrow waist between two touching nuclei becomes a **high ridge/dam** between the two valleys.
2. **Why *Marker-Controlled* Watershed Instead of Naive Raw Watershed?**
   - In *naive* watershed, **every** tiny 0.01-pixel local dip becomes its own water basin, splitting a `1000×1000` image into 15,000 tiny mosaic shards (classic **over-segmentation**).
   - In **marker-controlled** watershed, water is **only** allowed to rise from verified **seed markers** (`1, 2, ..., M`) placed at genuine nucleus centers!
3. **Flooding (Meyer's Priority-Queue Algorithm):** Using a min-heap priority queue (`heapq`), water rises from the deepest valley markers first (`-12`, `-11`, ..., `-1`), flooding outward only inside Member 3's foreground mask. Where Basin #1 and Basin #2 meet along the narrow waist ridge, flooding stops—cleanly cutting the touching clump right along the biological constriction!

#### Justification for Every Watershed Parameter
| Parameter | Default | Exact DIP & Biological Justification |
|---|---:|---|
| **`smooth_sigma`** | `1.2` | Pixelated masks have staircase edges that create tiny 1-pixel ripples on the distance ridge. Smoothing the distance map with Member 2's Gaussian kernel (`gaussian_kernel`) melts away 1-px digitization ripples while keeping real nuclear centers intact. |
| **`min_peak_distance`** | `9 px` | At MoNuSeg's $40\times$ magnification ($\approx 0.25\,\mu\text{m/px}$), typical nuclei are $20\text{--}35\text{ px}$ wide (radius $10\text{--}17\text{ px}$). Two real nucleus centers cannot sit 2 pixels apart. Ranking peaks from tallest to shortest and suppressing neighbors within a `9 px` Euclidean disk ensures flat plateaus get **1 seed** instead of multiple seeds, while still splitting tightly touching neighbors. |
| **`min_peak_value` + Fallback** | `2.5 px` | Requiring distance $\ge 2.5\text{ px}$ prevents thin 1–2 px boundary bumps attached to a big cell from spawning false splits. **Crucially**, our *isolated-component fallback* checks every connected component afterward: if a small standalone cell (like a lymphocyte) got `0` seeds, it automatically receives `1` seed at its highest-distance pixel so valid small nuclei are **never lost**. |
| **`min_area_px`** | `20 px` | Connected regions smaller than `20 pixels` ($\approx 4\times5\text{ px}$, or $\approx 1.25\,\mu\text{m}^2$) are sub-nuclear stain dust or chromatin noise rather than whole nuclei; removing them prevents false-positive instance penalties. |

---

## Chapter 3: Understanding Every Evaluation Metric (And Why Both Levels Are Required)

### 3.1 Why Pixel-Level Metrics Alone Are Misleading!
Imagine two touching $10\times10$ square nuclei (200 white pixels total). Suppose an algorithm fails to split them and outputs **one merged $10\times20$ white rectangle** (200 white pixels):
- **Pixel-Level Dice = `1.000` (100% perfect!)** because every white pixel is in the right place!
- Yet the algorithm counted **1 cell instead of 2 cells**!
That is why your implementation in [evaluation.py](./src/stage4_analysis/evaluation.py) separates **Pixel-Level** metrics (how well foreground vs. background pixels match) from **Instance-Level** metrics (how well individual cells are separated and counted).

### 3.2 Pixel-Level Metrics (`evaluate_pixel_level`)
Every pixel in the `1000×1000` image falls into one of 4 categories (shown in your **Error Map**):
- **TP (True Positive — Green):** Predicted Nucleus AND Ground-Truth Nucleus.
- **FP (False Positive — Red):** Predicted Nucleus, but Ground Truth is Background (*extra noise/stroma*).
- **FN (False Negative — Blue):** Predicted Background, but Ground Truth is Nucleus (*missed nucleus pixels*).
- **TN (True Negative — Dark Gray):** Both agree it is Background.

From these counts:
- **Pixel Precision** $= \frac{\text{TP}}{\text{TP} + \text{FP}}$ — *"When our mask says a pixel is nucleus, how often is it right?"* (Drops when background noise leaks into the mask.)
- **Pixel Recall** $= \frac{\text{TP}}{\text{TP} + \text{FN}}$ — *"Out of all real nucleus pixels, what fraction did we catch?"* (Drops when thresholding misses pale nuclei.)
- **Dice Coefficient / Pixel F1** $= \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}}$ — Harmonic balance of Precision and Recall.
- **Pixel IoU (Jaccard)** $= \frac{\text{TP}}{\text{TP} + \text{FP} + \text{FN}}$ — Strict overlap divided by combined union area (always slightly lower and stricter than Dice).

### 3.3 Instance-Level Metrics (`match_instances` & `compute_aji`)
1. **1-to-1 Instance Matching (`IoU >= 0.5`):**
   - Each predicted nucleus ID is paired one-to-one with a Ground-Truth nucleus ID **only if** their individual pixel overlap $\text{IoU}(G_i, S_j) \ge 0.50$.
   - If two GT nuclei are merged into 1 giant predicted blob, that 1 blob usually has $\text{IoU} \le 0.5$ with each cell (or can match at most 1 of them!), turning merged clumps into **False Negatives** and **False Positives**!
   - Gives **Instance Precision**, **Instance Recall**, and **Instance F1-Score**.
2. **Aggregated Jaccard Index (AJI) — The Official MoNuSeg Gold Standard (Kumar et al., 2017):**
   - For every Ground-Truth nucleus $G_i$, find its single best-matching predicted instance $S_{j^*}$:
     - Add $|G_i \cap S_{j^*}|$ to the **numerator** (total matched intersection).
     - Add $|G_i \cup S_{j^*}|$ to the **denominator** (total union), and mark $S_{j^*}$ as *used*.
   - **Why AJI Punishes Under-Segmentation (Merged Clumps):** If 4 touching GT nuclei all pick the same giant merged Member 3 clump $S_1$, then $S_1$'s huge area gets added to the denominator **4 separate times**, crashing Member 3's AJI!
   - **Why AJI Punishes Over-Segmentation & Noise:** At the end, every *unused* predicted fragment (extra split pieces or false-positive noise blobs) has its area $|S_k|$ added directly to the denominator with `0` added to the numerator!
   - Therefore, **AJI only rises when touching clumps are genuinely separated into clean 1-to-1 nuclei without creating false fragments.**

---

## Chapter 4: Justification Behind EVERY Experimental Result (For Your Report & Defense)

![11-Candidate Benchmark Comparison](./results/member4/figures/candidate_benchmark_comparison.png)

### Result 1: Watershed Improved AJI on EVERY SINGLE ONE of Member 3's 11 Candidates!
- **Measured Result:** Across all 11 candidates (averaged over the 3 slides), Member 3's Connected-Component AJI ranged from `0.0739` to `0.3209`, while Member 4's Watershed raised Mean AJI to **`0.3659`–`0.5422`** (gains of **`+0.2213` to `+0.3309`** on average, and up to **`+0.4582`** on crowded tissue!).
- **Justification:** Note that **Pixel Dice barely changed** (e.g., `0.8829 -> 0.8837`, changing slightly only because `min_area_px=20` removed tiny `<20 px` dust specks), because watershed partitions the *existing* foreground rather than inventing new pixels. The massive **+22% to +45% jump in AJI and Instance F1** proves directly that connected components suffered from severe multi-nucleus clumping and that EDT + marker-controlled watershed successfully resolved touching nuclei boundaries.

---

### Result 2: Why Did Raw Hematoxylin + Otsu (`0.5422` Mean AJI) Beat CLAHE Hematoxylin + Otsu (`0.4274` Mean AJI)?
Look closely at the per-slide numbers in [handover_evaluation_per_image.csv](./results/member4/handover_evaluation_per_image.csv):

| Slide | Tissue Character | CLAHE H + Otsu + WS | Raw H + Otsu + WS | Why? |
|---|---|---:|---:|---|
| `TCGA-KB-A93J` | Crowded nuclei (36.7% GT FG) | Dice `0.846`, AJI `0.568` | **Dice `0.884`, AJI `0.679`** | CLAHE brightened perinuclear halos, slightly thickening masks and fusing gaps; Raw H kept cleaner gaps. |
| `TCGA-B0-5710` | Sparse nuclei, 88.3% empty stroma | Dice `0.509`, Prec `0.347`, AJI `0.291` | **Dice `0.767`, Prec `0.727`, AJI `0.538`** | **Huge difference!** See explanation below. |
| `TCGA-18-5592` | Dense large tumor nuclei (40.2% GT FG) | **Dice `0.805`, AJI `0.423`** | Dice `0.794`, AJI `0.409` | CLAHE helped slightly on pale interior chromatin of large tumor nuclei (`Recall 0.798 vs 0.721`). |

- **Exact DIP Justification:**
  Stage 1's CLAHE divides each `1000×1000` slide into an $8 \times 8$ grid of local tiles and stretches contrast inside *every* tile independently. On `TCGA-B0-5710-01Z-00-DX1` (where 88.3% of the slide is pale background/stroma), tiles containing almost no nuclei had their faint background H fluctuations stretched up to bright intensities (`150–220`). Global Otsu then classified huge patches of empty stroma as foreground (**Pixel Precision collapsed to `34.7%`!**). Unenhanced Raw Hematoxylin (already stain-normalized in Stage 1!) preserved true optical-density ratios across empty stroma, **doubling Pixel Precision to `72.7%`** and raising AJI on that slide from `0.291` to `0.538`.
  *(Bonus point for your presentation: Member 3 specifically kept Raw H as Candidate #2 to test whether CLAHE might amplify background texture—and your Stage 4 evaluation empirically proved that hypothesis right!)*

---

### Result 3: Why Did Each of the Other Candidate Recipes Behave the Way It Did?

1. **Why Hematoxylin (#1, #2) Beat RGB Grayscale (#3 — `0.3776` Mean AJI, `0.6947` Dice):**
   - *Justification:* In standard RGB grayscale ($0.299R + 0.587G + 0.114B$), **pink Eosin** (cytoplasm, red blood cells, dense collagen) is also darker than white glass background! Otsu on RGB grayscale therefore segmented pink collagen/cytoplasm alongside purple nuclei, lowering precision (`0.6185`) and AJI (`0.3776`). This quantitatively validates **Member 1's Beer-Lambert H&E stain deconvolution**.
2. **Why Fixed Global Threshold `128` (#4 — `0.4732` AJI) Beat Otsu on CLAHE H (#1 — `0.4274` AJI):**
   - *Justification:* On sparse slide `TCGA-B0-5710`, Otsu tries to split the histogram into two balanced variance classes and chose a low threshold (`104.5`), letting in faint CLAHE stroma noise. Fixing the threshold higher at `128.0` rejected faint stroma (`Precision` jumped from `0.347` to `0.448`, AJI from `0.291` to `0.380`).
3. **Why Local Adaptive Thresholding (#5, Window 31, Offset 8) Scored Lowest (`0.3659` Mean AJI, `0.6198` Dice):**
   - *Justification:* A $31 \times 31$ pixel window is roughly the size of **one single nucleus**! Inside empty background tissue, `adaptive_threshold` still marks every pixel brighter than `local_mean - 8` as foreground, peppering background stroma with thousands of false-positive noise blobs (`2,042` predicted instances on a slide with only `359` real nuclei!). Conversely, inside the interior of a large bright nucleus (>31 px wide), the local mean itself becomes bright, hollowing out the nucleus interior.
4. **Why Member 2's Median $3\times3$ (#6 — `0.4278` AJI) and Gaussian $3\times3, \sigma=0.8$ (#7 — `0.4306` AJI) Slightly Outperformed Unfiltered CLAHE (#1 — `0.4274` AJI):**
   - *Justification:* Both filters slightly smoothed pixel-level CLAHE graininess before Otsu thresholding, cutting noisy raw connected components nearly in half (e.g., `1,666 -> 800` on `TCGA-18-5592`) and nudging Pixel Dice (`0.7200 -> 0.7230`) and Watershed AJI (`0.4274 -> 0.4306`) upward, without blurring nuclear edges enough to hurt segmentation.
5. **Why Morphology Candidates (#8 `fill_holes`, #9 `opening`, #10 `closing`, #11 `opening_closing`) Trade Off by Tissue Type:**
   - **`fill_holes` (#8):** Achieved the **#1 highest score of all 11 candidates on `TCGA-18-5592-01Z-00-DX1` (`Dice = 0.8269`, `AJI = 0.5032`, `Inst F1 = 0.4723`)**! Why? Because `TCGA-18-5592` has large **vesicular tumor nuclei** with pale interiors (>64 px holes) that Otsu left hollow; filling those holes restored solid nuclear masks matching the doctors' solid XML polygons!
   - **`opening 3x3` (#9 — `0.4375` Mean AJI):** Erosion followed by dilation shaved off thin 1–2 px noise bridges and background speckles on CLAHE images, improving CLAHE Mean AJI from `0.4274` to `0.4375`.
   - **`closing 3x3` (#10 — `0.0764` Member 3 AJI $\rightarrow$ `0.4073` Watershed AJI):** Dilation followed by erosion **bridged narrow gaps between neighboring nuclei**, fusing almost the entire crowded slide into giant connected webs (crashing Member 3's CC AJI to `0.0764`!). Member 4's Watershed then cut those bridged necks back apart, delivering the **largest single AJI rescue (`+0.3309`)** in the benchmark.

---

### Result 4: Why Did Slide `TCGA-18-5592` Have High Pixel Dice (`~0.81`) Yet Moderate Instance Precision (`~0.23–0.37`)?
![8-Panel Report on Reference Slide TCGA-18-5592](./results/member4/figures/TCGA-18-5592-01Z-00-DX1_8panel_crop_report.png)

- **Justification (Scale & Pleomorphism Trade-Off):**
  Look at Panel 1 and Panel 6 of `TCGA-18-5592` above compared to `TCGA-KB-A93J`:
  - `TCGA-KB-A93J` has **1,391 small, round, uniform nuclei** (~15–22 px diameter). `min_peak_distance = 9 px` matches their radius, yielding **`1,462` predicted vs `1,391` GT (`Instance F1 = 0.832`, `AJI = 0.679`)**!
  - `TCGA-18-5592` has only **480 large, elongated, pleomorphic tumor nuclei** (many $30\text{--}45\text{ px}$ long!) plus small unannotated chromatin/stromal fragments. Because a single elongated $36\text{ px}$ tumor nucleus is wider than $2 \times 9 = 18\text{ px}$, its distance ridge can hold **two local maxima** $> 9\text{ px}$ apart, causing watershed with `min_peak_distance = 9` to split one large elongated tumor cell into 2 halves (**over-segmentation**).
  - **You can demonstrate this live in the GUI!** If you load `TCGA-18-5592-01Z-00-DX1` in the GUI and increase `Min Peak Distance` from `9` up to `16–18` (and select `fill_holes`), over-splitting drops sharply and `TCGA-18-5592`'s AJI rises! Showing that trade-off live in front of your professor shows true mastery of classical DIP.

---

## Chapter 5: How to Use the Upgraded Desktop GUI (Step-by-Step)

### Why It Felt Stuck Earlier (And What I Fixed for You!)
Earlier, the left panel had **two separate image sections** (`1A` only had the 3 handover slides, while `1B` had all 37 slides), and changing numbers in the Watershed parameter boxes did not automatically re-run until you clicked one of the upper buttons—and if you changed `Stage 2 Filter` while clicking the `1A Handover` button, nothing changed because `1A` loads Member 3's fixed pre-saved mask!

**I have upgraded [src/gui/app.py](./src/gui/app.py) so everything is unified and updates automatically:**
1. **All 37 MoNuSeg slides** are now in **one single dropdown** at the very top (`Step 1`).
2. **Instant Auto-Update:** Selecting any slide, changing any dropdown (`Input Channel`, `Filter`, `Threshold`, `Morphology`, `Handover Recipe`), clicking the up/down arrows on any Watershed parameter, pressing `Enter`, **or** clicking the big blue **`▶ APPLY & UPDATE RESULTS`** button immediately recalculates and redraws all 3 image tabs and the metrics table!
3. **Smart Graying-Out:** When you are in `Live Pipeline` mode (default, works on all 37 slides), the Live dropdowns are active; when you switch to `Member 3 Saved Handover Mask`, the Live dropdowns gray out so it is 100% obvious which settings are controlling the screen.

### Launch Command
Open **PowerShell** (or Command Prompt with `cd /d`) and run:
```bat
python -m src.gui.app
```

### 2-Minute Live Demo Script (To Show Your Professor / TA)
1. **Show Touching-Nuclei Splitting (Tab 1 — Main View):**
   - On launch, `TCGA-KB-A93J-01A-01-TS1` opens automatically.
   - Point to Panel 1 (`Stage 3 Binary Mask: Connected Comps = 992`) vs. Panel 4 (`Separated Colored Nuclei: Instances = 1462`, right next to `GT = 1391` in the bottom table) and show how **AJI jumps from `0.2559` to `0.6794` (`+0.4235`)**!
   - Click the **Magnifying Glass icon** on the toolbar above the image and drag a box around a cluster of nuclei to zoom right into the red watershed split lines! (Click the **Home icon** to zoom back out.)
2. **Show Ground Truth & Error Map (Click Tab 2 at Top-Right):**
   - Show the pathologist XML Ground Truth (`GT Nuclei = 1391`), the **Green vs. Cyan Contour Overlay**, and the **Pixel Error Map** (**Green = True Positive**, **Red = False Positive**, **Blue = False Negative**).
3. **Show Live Parameter Tuning (Step 3 Box on the Left):**
   - Change **`Min Peak Distance (px)`** from `9` to `18` and click **`▶ APPLY & UPDATE RESULTS`** (or press `Enter`).
   - Watch the `Live Status` box, the Colored Nuclei count (`1462 -> ~1190`), and the `AJI` row in the bottom table update in ~1.5 seconds!
4. **Switch Across Any of the 37 Slides (Step 1 Dropdown at Top-Left):**
   - Open the `Step 1` dropdown and click any of the 37 TCGA slides (for example, `TCGA-18-5592-01Z-00-DX1` or `TCGA-21-5784-01Z-00-DX1`). It automatically loads the slide, runs Stages 1–4, loads that slide's matching `.xml` Ground Truth from `Dataset/`, and updates all 3 tabs and the evaluation table!
   - Try changing **`Input Channel`** between `hematoxylin`, `enhanced_hematoxylin`, and `normalized_rgb_gray`, or **`Stage 3 Morphology`** to `fill_holes` — the screen updates immediately!
   *(Note: If you set `Stage 2 Filter` to `gaussian` or `median`, wait ~6–12 seconds while the watch cursor spins, because Member 2's filter uses manual Python `for` loops over 1,000,000 pixels.)*
5. **Export Deliverables:**
   - Click **`Export All Masks, Figures & CSV/JSON...`**, choose a folder, and it saves the binary mask PNG, 16-bit instance PNG, colored nuclei PNG, overlay PNG, error map PNG, 8-panel report PNG, and `.csv`/`.json` metrics!
