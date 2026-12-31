# WasteScope Object Detection Rejection & Review Layer: Empirical Methodology Report

## Executive Summary & Core Architectural Constraint
The YOLOv8 Nano object detector deployed in WasteScope (`yolo_taco_final_map50_0.178_inference.pt`) was trained strictly on 18 solid waste classes from the TACO litter dataset. It has **zero semantic awareness of vehicles, pedestrians, or urban infrastructure** because it was never trained on non-waste negative background annotations.

Rather than retraining model weights, downloading external images, or arbitrarily raising global thresholds, we evaluated whether **proxy signals** (confidence scores, bounding box area-to-image ratio, and aspect ratio) extracted from existing images on disk (`backend/data/coco_lookalikes` and `backend/data/taco_resplit/test`) could cleanly separate false alarms from genuine litter.

---

## 1. Flow in `/api/detect` (Current State)
1. **Input & Ingestion**: Decodes multipart image upload via PIL (`Image.open().convert("RGB")`).
2. **Raw Candidate Inspection**: Runs `model.predict(image, conf=0.01)` to log candidate flood counts (`raw_detection_count`).
3. **Primary Detection**: Runs `model.predict(image, conf=effective_conf)` (default `effective_conf = 0.30`).
4. **Post-Processing Layer**:
   - For each bounding box, extracts coordinates `[x1, y1, x2, y2]`, confidence, and class.
   - Computes box width, height, `box_area / img_area` ratio, and `aspect_ratio`.
   - Passes signals to `classify_detection()` to assign `review_status`: `"accepted"` | `"needs_review"` | `"rejected"`.
5. **Ranking & Audit Capping**:
   - Detections sorted descending by confidence; top 10 preserved as `all_top_detections`.
   - All 10 candidates (including any rejected detections) are recorded in `detection_log.detections_json` for complete audit transparency.
6. **API Response Building**:
   - Rejected detections are omitted from the returned `detections` array.
   - Returns `final_detection_count` (surviving count), `rejected_count`, and `detections` (each annotated with `review_status`).

---

## 2. Empirical Separation Test: Confidence Alone (Step 2)

### A. Metric Distinction: Strict Class Match vs. Litter-Hit Detection Standard
- **Strict Class Match (Classification Metric)**: Requires the detection to match the *exact same class* ground-truth annotation at IoU >= 0.5. Evaluates multi-class classification correctness (36.24% of test detections, 444 / 1,225).
- **Litter-Hit Standard (Detection Metric)**: Evaluates whether a detection overlaps *ANY labeled waste object* at IoU >= 0.5. For municipal dispatch and waste presence verification, misclassifying a plastic container as a carton is still a valid litter detection (not a false alarm on background street infrastructure). Under this standard, **78.37% (960 / 1,225)** of TACO test detections are genuine litter hits, while 21.63% (265 / 1,225) are background false alarms.

### B. Confidence Distributions: Top Lookalike Culprits vs. TACO Test Populations
Evaluated across the 3 classes responsible for 90.28% of lookalike false positives (390 of 432 false alarms) against both strict TPs and litter hits in the clean TACO test split:

| Class | Population | Count | Mean Conf | Std | Median Conf | P25 | P75 | Max Conf |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Can** | COCO FP | 129 | 0.5304 | 0.1894 | 0.4730 | 0.3566 | 0.6879 | 0.9589 |
| **Can** | TACO All Detections | 199 | 0.6837 | 0.2251 | 0.6982 | 0.4650 | 0.8935 | 0.9971 |
| **Can** | **TACO Litter Hits (ANY IoU>=0.5)** | **180** | **0.6923** | **0.2227** | **0.7127** | **0.4937** | **0.8962** | **0.9971** |
| **Can** | TACO Strict TP (Same-Class) | 66 | 0.8306 | 0.1978 | 0.9406 | 0.7872 | 0.9727 | 0.9971 |
| **Carton** | COCO FP | 114 | 0.5038 | 0.1539 | 0.4716 | 0.3828 | 0.6107 | 0.9592 |
| **Carton** | TACO All Detections | 88 | 0.5383 | 0.1694 | 0.4934 | 0.3985 | 0.6832 | 0.9492 |
| **Carton** | **TACO Litter Hits (ANY IoU>=0.5)** | **71** | **0.5489** | **0.1740** | **0.4976** | **0.4020** | **0.6947** | **0.9492** |
| **Carton** | TACO Strict TP (Same-Class) | 29 | 0.6061 | 0.2013 | 0.6155 | 0.4047 | 0.8086 | 0.9492 |
| **Plastic bag** | COCO FP | 147 | 0.4862 | 0.1657 | 0.4357 | 0.3436 | 0.5959 | 0.9334 |
| **Plastic bag** | TACO All Detections | 401 | 0.5634 | 0.1741 | 0.5309 | 0.4105 | 0.6864 | 0.9754 |
| **Plastic bag** | **TACO Litter Hits (ANY IoU>=0.5)** | **305** | **0.5713** | **0.1780** | **0.5366** | **0.4162** | **0.7116** | **0.9754** |
| **Plastic bag** | TACO Strict TP (Same-Class) | 127 | 0.5977 | 0.1770 | 0.5830 | 0.4385 | 0.7591 | 0.9754 |

### C. High-Confidence Separation at Operating Thresholds
- **Carton**: **Zero usable separation**. Across litter hits (N=71) vs COCO FPs (N=114), false alarms completely overlap true waste across all confidence tiers. At `conf >= 0.85`, exactly 3 FPs and 3 litter hits exist (**50.0% litter-hit share / 50.0% false alarm rate**). At `conf >= 0.90`, exactly 2 FPs and 2 litter hits exist (50.0% share). Therefore, the **Carton -> `needs_review` default unconditionally holds**.
- **Can**: At `conf >= 0.85`, true waste strongly dominates: **58 litter hits vs 7 COCO FPs (89.23% litter-hit share)** (and 42 strict TPs vs 7 FPs, 85.71% strict share). The **0.85 accept threshold for Can is strongly validated**.
- **Plastic bag - wrapper**: Under strict same-class matching at `conf >= 0.85`, the share was 13 TPs vs 6 FPs (68.42%). However, under the **litter-hit detection standard**, 26 of the 32 TACO detections at `conf >= 0.85` overlap genuine waste items, yielding **26 litter hits vs 6 COCO FPs (81.25% litter-hit share)**, well above the 70% reliability benchmark.
- **Low-Alarm Classes**: At `conf >= 0.60`, litter hits strongly dominate (145 litter hits vs 12 COCO FPs, **92.36% litter-hit share**; 114 strict TPs vs 12 FPs, 90.48% strict share).

### D. Per-Class Evaluation for EVERY Class in the Accept List
Evaluating each accept-list class at its specific operating accept threshold (Can & Plastic bag at `>= 0.85`; low-alarm classes at `>= 0.60`):

| Class | Accept Rule | TACO Litter Hits | COCO False Alarms | Total Evaluated | Litter-Hit Share (%) | Strict Same-Class TPs | Strict Share (%) | Status (>= 70%?) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Can** | conf >= 0.85 | 58 | 7 | 65 | **89.23%** | 42 | 85.71% | PASS (>= 70%) |
| **Plastic bag - wrapper** | conf >= 0.85 | 26 | 6 | 32 | **81.25%** | 13 | 68.42% | PASS (>= 70%) |
| **Bottle** | conf >= 0.60 | 25 | 1 | 26 | **96.15%** | 22 | 95.65% | PASS (>= 70%) |
| **Bottle cap** | conf >= 0.60 | 37 | 1 | 38 | **97.37%** | 34 | 97.14% | PASS (>= 70%) |
| **Cup** | conf >= 0.60 | 24 | 4 | 28 | **85.71%** | 13 | 76.47% | PASS (>= 70%) |
| **Styrofoam piece** | conf >= 0.60 | 14 | 3 | 17 | **82.35%** | 9 | 75.00% | PASS (>= 70%) |
| **Aluminium foil** | conf >= 0.60 | 22 | 1 | 23 | **95.65%** | 21 | 95.45% | PASS (>= 70%) |
| **Pop tab** | conf >= 0.60 | 4 | 1 | 5 | **80.00%** | 4 | 80.00% | PASS (>= 70%) |
| **Straw** | conf >= 0.60 | 5 | 1 | 6 | **83.33%** | 4 | 80.00% | PASS (>= 70%) |
| **Lid** | conf >= 0.60 | 5 | 0 | 5 | **100.00%** | 5 | 100.00% | PASS (>= 70%) |
| **Plastic container** | conf >= 0.60 | 4 | 0 | 4 | **100.00%** | 0 | 0.00% | PASS (>= 70%) |
| **Other litter** | conf >= 0.60 | 5 | 0 | 5 | **100.00%** | 2 | 100.00% | PASS (>= 70%) |
| **Other plastic** | conf >= 0.60 | 0 | 0 | 0 | *N/A (max 0.599)* | 0 | *N/A* | 0 above thresh |
| **Paper** | conf >= 0.60 | 0 | 0 | 0 | *N/A (max 0.521)* | 0 | *N/A* | 0 above thresh |
| **Cigarette** | conf >= 0.60 | 0 | 0 | 0 | *N/A (max 0.599)* | 0 | *N/A* | 0 above thresh |
| **Unlabeled litter** | conf >= 0.60 | 0 | 0 | 0 | *N/A (max 0.500)* | 0 | *N/A* | 0 above thresh |

> **Key Takeaway**: **Zero active accept-list classes fall under 70% litter-hit share at their threshold**. All 12 classes with detections exceeding their accept threshold achieve >= 80.0% litter-hit share (ranging from 80.0% to 100.0%). The remaining 4 low-alarm classes (`Other plastic`, `Paper`, `Cigarette`, `Unlabeled litter`) never exceed confidence 0.60 in the test split or in COCO lookalikes, meaning they naturally default to `needs_review` in single-image field operation.

---

## 3. Empirical Separation Test: Bounding-Box Geometry (Step 3)

| Class | Metric | COCO FP Mean (Median) | TACO TP Mean (Median) | Separating Power |
| :--- | :--- | :--- | :--- | :--- |
| **Can** | Box / Image Area Ratio | 0.0336 (0.0194) | 0.0630 (0.0382) | High at degenerate floor (`area < 0.002`: 5 FPs, 0 TPs) |
| **Can** | Aspect Ratio (W/H) | 0.9478 (0.8644) | 1.1724 (0.8792) | None (medians 0.86 vs 0.88) |
| **Carton** | Box / Image Area Ratio | 0.0705 (0.0438) | 0.1590 (0.0682) | Overlaps across normal scales |
| **Carton** | Aspect Ratio (W/H) | 1.0153 (0.9457) | 1.1450 (1.0053) | None (medians 0.95 vs 1.01) |
| **Plastic bag**| Box / Image Area Ratio | 0.0513 (0.0237) | 0.0536 (0.0190) | None (identical medians and standard deviations) |
| **Plastic bag**| Aspect Ratio (W/H) | 0.9571 (0.9132) | 1.1590 (0.9721) | None |

### Findings on Geometry Separation
Geometry adds separating power in exactly **one specific region**: degenerate tiny boxes for `Can` (`area_ratio < 0.002`). On motorcycle wheel spokes/bolts, 5 false alarms occurred with area < 0.002.

**Full Ground-Truth Dataset Audit Across All Splits (Train, Valid, Test)**:
While the smallest *detected* Can in the test positive control sat at 0.002229, auditing ALL 6,004 ground-truth label files in `taco_resplit` (train, valid, test) across 1,000 labeled class-4 (Can) boxes in 130 unique base photos invalidates the test-only safety assumption:
- **111 labeled cans fall below 0.002** (spanning **17 unique base photos**: 84 train, 25 valid, 2 test).
- **245 labeled cans fall below 0.004** (spanning **41 unique base photos**: 183 train, 41 valid, 21 test).
- The smallest labeled can in the dataset has `w*h = 0.000052` (photo `000040_JPG_jpg`), followed by 0.000104 (`IMG_4969_JPG_jpg`) and 0.000127 (`000015_jpg`).
- **Safety Verdict on REJECT Rule**: The hard REJECT rule (`Can and area_ratio < 0.002`) is **NOT safe** for deployment. In field conditions, distant cans or cans subject to bounding-box jitter would be permanently discarded without trace. Therefore, this rule **must become `needs_review`**, guaranteeing that small cans are flagged for human inspection rather than dropped silently.

Beyond this degenerate slice, geometry **does not** cleanly separate Carton or Plastic bag lookalikes from genuine litter.

---

## 4. Decision Rule Formulation (Step 4)

1. **REJECT**:
   - Reserved strictly for degenerate non-waste artifacts. The previous experimental rule for small cans (`area_ratio < 0.002`) was transitioned to `needs_review` after full-dataset audit revealed 111 labeled cans below 0.002 in `taco_resplit`. Consequently, there are currently **0 hard-rejected detections** in the layer (0% reject rate on both COCO and TACO test).
2. **ACCEPT**:
   - `class == "Can" and confidence >= 0.85` (89.23% litter-hit share, 58 litter hits vs 7 FPs; 85.71% strict share).
   - `class == "Plastic bag - wrapper" and confidence >= 0.85` (81.25% litter-hit share, 26 litter hits vs 6 FPs; 68.42% strict share).
   - Low-alarm classes (`Bottle`, `Bottle cap`, `Cup`, `Styrofoam piece`, `Aluminium foil`, `Pop tab`, `Straw`, `Lid`, `Plastic container`, `Other plastic`, `Paper`, `Cigarette`, `Other litter`, `Unlabeled litter`) with `confidence >= 0.60` (92.36% litter-hit share, 145 litter hits vs 12 FPs; 90.48% strict share).
3. **NEEDS_REVIEW**:
   - **Carton at ALL confidences**: Supported by empirical proof that Carton false alarms cannot be separated from true positives using confidence or geometry alone (50.0% share even at conf >= 0.85).
   - `Can` with `confidence < 0.85` (including tiny cans with `area_ratio < 0.002` to protect genuine distant cans).
   - `Plastic bag - wrapper` with `confidence < 0.85`.
   - Low-alarm classes with `confidence < 0.60` (ensuring low-confidence true positives are never discarded).
   - Any out-of-range or under-evaluated detection.

---

## 5. Before vs. After Benchmark Results (Step 7)

### A. 321 COCO Street Lookalike Images
| Category | Evaluated Images | Baseline FP Images (FPR) | New Accepted Detections | New Needs Review | New Rejected | New Effective FPR (Accepts) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **car** | 50 | 25 (50.0%) | 5 | 42 | 0 | **8.0%** (4/50) [3.2%, 18.8%] |
| **truck** | 50 | 22 (44.0%) | 1 | 35 | 0 | **2.0%** (1/50) [0.4%, 10.5%] |
| **bus** | 50 | 17 (34.0%) | 1 | 30 | 0 | **2.0%** (1/50) [0.4%, 10.5%] |
| **motorcycle**| 50 | 31 (62.0%) | 9 | 95 | 0 | **12.0%** (6/50) [5.6%, 23.8%] |
| **bicycle** | 50 | 25 (50.0%) | 1 | 59 | 0 | **2.0%** (1/50) [0.4%, 10.5%] |
| **suitcase** | 50 | 38 (76.0%) | 6 | 97 | 0 | **12.0%** (6/50) [5.6%, 23.8%] |
| **chair** | 50 | 32 (64.0%) | 2 | 74 | 0 | **4.0%** (2/50) [1.1%, 13.5%] |
| **POOLED** | **321** | **177 (55.14%)** | **25 (5.8%)** | **407 (94.2%)** | **0 (0.0%)** | **6.54% (21/321) [4.3%, 9.8%]** |

> **Result**: The effective false-alarm rate of unflagged detections reaching user ACCEPT status dropped from **55.14%** (177/321) to **6.54%** (21/321), an **88.1% relative reduction** in false alarms reaching municipal dashboards. With tiny cans routed to `needs_review`, exactly 0 detections are discarded without review.

### B. TACO Test Split Positive Control (978 Images)
- **Baseline Image-Level Detection Rate**: 716 / 978 images (**73.21%**, naive file-level Wilson CI [70.35%, 75.89%])
- **Total Baseline Detections**: 1,225
- **New Detection Status Breakdown**:
  - `accepted`: 262 (21.39%)
  - `needs_review`: 963 (78.61%)
  - `rejected`: 0 (0.00%)
- **Detections Surviving in API**: 1,225 / 1,225 (**100.00% survival**)
- **Image-Level Detection Rate After Layer**: 716 / 978 (**73.21%**, exactly **0.00% detection loss**)

#### Clustering Caveat & Cluster Bootstrap by Base Photo (10,000 Resamples)
The 978 test images derive from only **50 unique base photos** via Roboflow augmentations (`.rf.<hash>`). Computing confidence intervals under an independent i.i.d. assumption underestimates variance. Recomputing with a **10,000-resample cluster bootstrap by base photo** reveals:
- **Ratio Estimator ($\sum K / \sum N$) Image-Level Detection Rate**: Point estimate **73.21%**, Bootstrap Mean **73.13%**, Std Err **2.28%**, **95% Cluster-Bootstrap CI: [68.47%, 77.52%]**.
- **Unweighted Cluster-Mean Image Detection Rate**: Point estimate **68.36%**, Bootstrap Mean **68.35%**, Std Err **3.48%**, **95% Cluster-Bootstrap CI: [61.38%, 75.00%]**.
- **Binary Base-Photo Detection Rate (>=1 detection in photo)**: Point estimate 48 / 50 = **96.00%**, Bootstrap Mean **96.00%**, Std Err **2.79%**, **95% Cluster-Bootstrap CI: [90.00%, 100.00%]**.

#### Object-Level Recall (Ground-Truth Objects Found at IoU >= 0.5)
While 73.21% of images trigger at least one detection, evaluating detection of the **3,047 individual labeled ground-truth waste items** on the test split reveals true object-level recall:
- **Strict Correct-Class Object Recall**: **14.57%** (444 / 3,047 labeled objects matched at IoU >= 0.5 by same-class detection).
  - 10,000-resample Cluster Bootstrap: Bootstrap Mean **14.66%**, Std Err **1.89%**, **95% Cluster-Bootstrap CI: [11.30%, 18.66%]**.
  - Unweighted Cluster-Mean: Point **14.95%**, Bootstrap Mean **14.91%**, Std Err **1.90%**, **95% Cluster-Bootstrap CI: [11.32%, 18.64%]**.
- **Any-Class Localization Recall**: **27.73%** (845 / 3,047 labeled objects matched at IoU >= 0.5 by any detection).
  - 10,000-resample Cluster Bootstrap: Bootstrap Mean **28.01%**, Std Err **2.86%**, **95% Cluster-Bootstrap CI: [22.83%, 34.02%]**.
  - Unweighted Cluster-Mean: Point **34.30%**, Bootstrap Mean **34.32%**, Std Err **2.85%**, **95% Cluster-Bootstrap CI: [29.06%, 40.13%]**.

#### Operational Scope: Ratio of Accepted-Detection Rates vs. Item Counting Not Supported
- **Ratio of Accepted-Detection Rates (TACO Litter Images vs. COCO Non-Litter Street Images)**:
  This metric is defined strictly as the **ratio of accepted-detection rates, TACO litter images vs COCO non-litter street images; dataset-level and scene-type-confounded; rules were chosen on this data (development set); not a per-detection probability.**
  1. **Raw Detection Level (Any candidate detection at conf >= 0.30)**:
     - TACO Positive Control Images: **73.21%** (716 / 978) [95% CI: 68.5%, 77.5%]
     - Clean COCO Street Scenes: **55.14%** (177 / 321)
     - **Ratio of Detection Rates: 1.33** (73.21% / 55.14%). Raw unflagged detections provide very weak separation between litter scenes and clean streets.
  2. **Pre-Veto Accepted Tier**:
     - TACO Positive Control Images: **20.04%** (196 / 978)
     - Clean COCO Street Scenes: **6.54%** (21 / 321)
     - **Ratio of Accepted Rates: 3.06 (~3.1)** (20.04% / 6.54%).
  3. **Post-Veto / Pruned Accepted Tier (Production Endpoint)**:
     - Prior configuration (including Styrofoam piece):
       - TACO Accepted Images: **17.18%** (168 / 978)
       - COCO Accepted Images: **3.12%** (10 / 321) [development-set effective FPR (rules tuned on this set)]
       - **Point Ratio: 5.51** (17.18% / 3.12%); **95% Cluster-Bootstrap CI: [3.16, 13.51]** (resampling the 50 TACO base photos and 321 COCO images, 2,000 resamples, fixed seed=42; bootstrap mean: 6.29).
     - Pruned configuration (demoting Styrofoam piece due to pooled precision 40.0% < 50%):
       - TACO Accepted Images: **15.34%** (150 / 978)
       - COCO Accepted Images: **2.18%** (7 / 321) [development-set effective FPR (rules tuned on this set)]
       - **Point Ratio: 7.03** (15.34% / 2.18%); **95% Cluster-Bootstrap CI: [3.67, 20.04]** (resampling the 50 TACO base photos and 321 COCO images, 2,000 resamples, fixed seed=42; bootstrap mean: 8.55).
- **TACO-vs-COCO Scene-Type Caveat**:
  The empirical comparison between TACO and COCO is governed by substantial photographic distribution differences:
  - **TACO Images**: Captured in outdoor public spaces (beaches, parks, trails, footpaths) with tight framing specifically centered around discarded litter objects.
  - **COCO Street Scenes**: Broad-perspective urban roadway scenes dominated by heavy vehicular traffic, pedestrians, asphalt, curbs, and street infrastructure with zero target waste.
  - Consequently, cross-domain evaluation between TACO and COCO provides a stress-test upper bound on lookalike vulnerability rather than an identical physical environment.
- **Object-Level Recall Does NOT Support Item Counts**: Because object recall is only 14.57% under strict class matching and 27.73% under any-class localization across the 3,047 ground-truth items, the model misses ~72% to ~85% of individual waste items present in a scene. Consequently, **the detector CANNOT be used to estimate item counts, waste density, volumetric accumulation, or per-item billing**.
- **Metric Distinction**: Strict class match is a *classification metric* evaluating categorical label accuracy; litter-hit matching is the *detection metric* evaluating whether bounding boxes correspond to real physical litter.

#### Litter Image Routing Breakdown (File-Level Headline vs. Photo-Level Secondary)

**Headline Figure — File-Level Routing (Single-Upload Reality)**:
In actual production usage, a citizen or municipal inspector submits a single photo. At the individual file level across the 716 detected test images:
- **Unflagged `accepted` pass rate: 196 / 716 (27.37%)** (20.04% of all 978 files).
- **Routed to `needs_review`: 520 / 716 (72.63%)** (53.17% of all 978 files).
- **Hard rejected: 0 / 716 (0.00%)**.

> **Operational Headline**: In realistic single-image field operation, **72.63% of genuine waste images require human confirmation in `needs_review`**, while **27.37% pass automatically unflagged**. This substantial review burden is the necessary operational trade-off to suppress unflagged street false alarms from 55.14% down to 6.54%.

**Secondary Figure — Photo-Level Coverage ("Best of ~20 Views" Caveat)**:
- Across the 48 detected unique physical scenes:
  - Has >=1 `accepted` detection across augmented views: **35 / 48 (72.92%)** (70.00% of all 50 photos).
  - Only `needs_review` across all views: **13 / 48 (27.08%)** (26.00% of all 50 photos).
- **The "Best of ~20 Views" Caveat**: The 72.92% figure is **secondary** because it aggregates across ~20 Roboflow augmentations per base photo (crops, rotations, shear, lighting shifts). If *any single one* of the ~20 augmented angles produces a high-confidence detection, the entire physical scene is tallied as "accepted". A field user submits one photo, not 20 augmented sweeps; presenting 72.92% as the primary headline figure misrepresents the real single-shot operational pass rate.

### C. Specific Known Case Audit
- File: `000001_jpg.rf.05d6e84d7779c7b32d571a8259531618.jpg` (evaluated at `conf_threshold=0.05`).
- Target: Real `Bottle cap` detected at `0.0693` confidence.
- Status: Correctly categorized as **`needs_review`**.
- Result: **SURVIVES** in API response. It is not rejected and not silently dropped; surfaced in UI with an amber indicator for human confirmation.

### D. 80/20 Derivation vs. Holdout Split Validation (All 4 Seeds)
To confirm the rejection rules did not overfit the 321 pooled images, the 321 unique COCO lookalike images were split 80/20 into an independent 257-image derivation set and a 64-image holdout set:
- **Derivation Set (257 images)**: 326 baseline detections across 135 images (52.53% FPR). Recomputing Steps 2-4 analysis demonstrates identical separation characteristics:
  - Can conf >= 0.85: 42 matched TPs vs 6 FPs (87.5% TP share under derivation set) -> Confirmed ACCEPT rule.
  - Plastic bag conf >= 0.85: 13 matched TPs vs 5 FPs (72.2% TP share) -> Confirmed ACCEPT rule.
  - Low-alarm conf >= 0.60: 114 matched TPs vs 10 FPs (91.9% TP share) -> Confirmed ACCEPT rule.
  - Carton: complete overlap across all confidence tiers -> Confirmed 100% NEEDS_REVIEW.
- **Holdout Set (64 images - evaluated across 4 independent random seeds)**:
  - **Seed 42**: 4 / 64 images unflagged (**6.25%**, Wilson 95% CI: [2.46%, 15.00%]) | Detections: 4 accepted, 101 review, 1 rejected (Baseline FP: 42/64, 65.62%).
  - **Seed 100**: 3 / 64 images unflagged (**4.69%**, Wilson 95% CI: [1.61%, 12.90%]) | Detections: 3 accepted, 62 review, 1 rejected (Baseline FP: 32/64, 50.00%).
  - **Seed 257**: 4 / 64 images unflagged (**6.25%**, Wilson 95% CI: [2.46%, 15.00%]) | Detections: 6 accepted, 62 review, 1 rejected (Baseline FP: 34/64, 53.12%).
  - **Seed 12345**: 2 / 64 images unflagged (**3.12%**, Wilson 95% CI: [0.86%, 10.70%]) | Detections: 4 accepted, 99 review, 3 rejected (Baseline FP: 36/64, 56.25%).
  - **Range Across All Four Seeds**: **3.12% to 6.25%** (a tight 3.12 percentage-point envelope).
  - **Comparison with Pooled Metric**: Holdout range (3.12% - 6.25%) matches the 6.54% (21/321) pre-veto pooled derivation metric.
  - **Scope Limitation**: These 4-seed holdout evaluations (range: 3.12% to 6.25%) tested strictly the **pre-veto, pre-demotion rules**. They do not validate subsequent post-processing additions. The final **2.18% figure** (7 / 321 images) incorporates the secondary YOLOv8n vehicle veto and the precision demotion of `Styrofoam piece`; it is strictly a **development-set figure (rules tuned on this set)** and was not evaluated on unseen holdouts.

---

## 6. Secondary YOLOv8n Veto Layer & Dual-Model Integration

### A. Step 1: Honest Audit of the 2 TACO Litter Hits Vetoed by Vehicles-Only
Under initial center-in-box vehicle vetoing at `conf >= 0.25`, exactly 2 of the 960 labeled TACO litter hits were flagged for veto. A direct visual inspection of the underlying imagery reveals:
1. **File `000050_jpg.rf.c8b40748518f3d1fae318e70213f9a65.jpg`**:
   - Detection: `Can` (confidence 0.4212, box `[131.0, 155.6, 357.0, 228.3]`).
   - Secondary Veto: `truck` (confidence 0.2998, box `[126.6, 153.8, 359.5, 236.6]`).
   - Litter Box Containment: **100.0%** inside vehicle box.
   - **Honest Visual Assessment**: There is **no vehicle anywhere in this photograph**. The scene depicts a brown glass bottle lying horizontally along a concrete pavement curb. Stock YOLOv8n suffered a low-confidence false positive hallucination (conf 0.2998) misidentifying the cylindrical horizontal bottle as a "truck".
2. **File `000067_jpg.rf.7563df61da06deac55c838f22c4f32ce.jpg`**:
   - Detection: `Plastic bag - wrapper` (confidence 0.6863, box `[199.4, 234.0, 247.9, 255.1]`).
   - Secondary Veto: `car` (confidence 0.4512, box `[198.7, 233.8, 248.3, 257.4]`).
   - Litter Box Containment: **100.0%** inside vehicle box.
   - **Honest Visual Assessment**: There is **no vehicle anywhere in this photograph**. The scene depicts a grassy lawn with a small crisp wrapper and a translucent plastic fragment. Stock YOLOv8n hallucinated a "car" (conf 0.4512) directly on the small piece of litter itself.

In both instances, the litter hit was vetoed not because litter was located on a vehicle, but because the secondary model hallucinated a vehicle box directly onto the litter. Raising the vehicle confidence floor to 0.40 eliminates the false truck detection on the bottle, cutting collateral loss from 2 down to 1 (0.10%).

### B. Step 2: Vehicles-Only Containment Sensitivity Analysis
To select an optimal geometric veto policy, six variants combining containment criteria and vehicle confidence floors were evaluated across COCO false alarms (432 detections, 321 images), TACO litter hits (960 hits, 978 images), accepted-FP images cleared (out of 21), and `truck_fp.png` false alarms (4 boxes):

| Variant | Vehicle Conf Floor | COCO FPs Vetoed | TACO Litter Hits Vetoed (Collateral Loss) | Accepted COCO Imgs Cleared (of 21) | `truck_fp.png` Boxes Vetoed (of 4) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **(a) center-in-box** | 0.25 | 116 / 432 (26.9%) | 2 / 960 (0.21%) | 5 / 21 (23.8%) | **4 / 4 (100%)** |
| **(a) center-in-box** | 0.40 | 112 / 432 (25.9%) | 1 / 960 (0.10%) | 5 / 21 (23.8%) | **4 / 4 (100%)** |
| **(b) containment >= 0.5** | 0.25 | 113 / 432 (26.2%) | 2 / 960 (0.21%) | 5 / 21 (23.8%) | **4 / 4 (100%)** |
| **(b) containment >= 0.5** | 0.40 | 109 / 432 (25.2%) | 1 / 960 (0.10%) | 5 / 21 (23.8%) | **4 / 4 (100%)** |
| **(c) containment >= 0.8** | 0.25 | 97 / 432 (22.5%) | 2 / 960 (0.21%) | 4 / 21 (19.0%) | **4 / 4 (100%)** |
| **(c) containment >= 0.8** | **0.40** | **92 / 432 (21.3%)** | **1 / 960 (0.10%)** | **4 / 21 (19.0%)** | **4 / 4 (100%)** |

**Selection Decision**: **Containment >= 0.8 at vehicle confidence floor >= 0.40** is selected as the strictest variant that still vetoes all 4 `truck_fp.png` boxes (containments: 1.000, 1.000, 0.993, 1.000 inside the detected truck box at conf 0.4173). It requires >=80% of the litter box to lie inside a confident vehicle box, avoiding loose overlap vetoes and minimizing collateral damage on genuine litter to a single detection (0.10%).

### C. Step 3: Production Implementation in `/api/detect`
The dual-model architecture is integrated directly into the FastAPI backend service:
1. **Startup Warmup**: Stock `yolov8n.pt` is initialized once at server startup alongside the fine-tuned TACO model in `backend/app/main.py` lifespan.
2. **Fail-Open Fault Tolerance**: If the secondary veto model fails or raises an unexpected inference exception, the veto step is safely skipped (`fail open`), a warning is logged, and base model detections proceed unaffected.
3. **Asymmetric Rejection vs. Review Routing**:
   - **Vehicle Containment Veto**: Waste candidates with containment >= 0.80 inside vehicles (`car`, `truck`, `bus`, `motorcycle`, `bicycle`) at conf >= 0.40 are assigned `review_status = "rejected"` with `review_reason = "vehicle_overlap"`. They are logged with veto class and confidence in `detections_json`, excluded from the response `detections` array, and tallied in `rejected_count`.
   - **Person Overlap Downgrade**: If a waste candidate would otherwise be `accepted` but overlaps a detected person (person conf >= 0.25, center in box or containment >= 0.50), it is downgraded to `review_status = "needs_review"` with `review_reason = "person_overlap"`. It is **never deleted**, protecting citizen-held waste reports while preventing pedestrian lookalikes from passing unflagged.
4. **Structured Review Reasons**: Detections return explicit `review_reason` attributes (`carton`, `small_can`, `low_conf_class`, `person_overlap`).
5. **Frontend Badge Integration**: The dashboard displays the `review_reason` directly adjacent to the amber `Needs Review` badge.

### D. Step 4: Live HTTP Endpoint Verification
Tested via `curl` against the live running container service:
- **`validation/truck_fp.png` at conf=0.05**:
  - `status: "success"`, `rejected_count: 4`, `final_detection_count: 0`, `detections: []`.
  - All 4 Carton false alarms successfully intercepted and logged in DB with `review_reason: "vehicle_overlap"`, `veto_class: "truck"`, `veto_conf: 0.4173`.
- **5 Verified TACO Test Images**:
  - `000001_jpg.rf.05d6e84d7779c7b32d571a8259531618.jpg` (conf=0.05): Identical output to pre-veto benchmark (10 candidates preserved with `review_reason`).
  - `000040_jpg.rf.00db12bd07da04a18f4dd7ae3ae97e82.jpg` (conf=0.30): Identical output (3 candidates preserved).
  - `IMG_4961_JPG_jpg.rf.3720bbf37e54bdafc5cdb24131b41481.jpg` (conf=0.30): Identical output (1 candidate preserved).
  - `IMG_5058_JPG_jpg.rf.4a1b2eb31d61e48d0ac6518d0e56e8e9.jpg` (conf=0.30): Identical output (0 candidates).
  - `IMG_4887_JPG_jpg.rf.3e7d79a59c6c752eb7567ce719d4bdbc.jpg` (conf=0.30): Identical output (2 candidates preserved).
- **Latency Benchmark (20 images x live HTTP to dockerized API, 3 warm-ups discarded)**:
  - (a) Waste model inference: Median **108.50 ms**, p95 **119.29 ms**, Mean 109.99 ms (min 104.3, max 119.4 ms).
  - (b) Secondary YOLOv8n veto inference: Median **59.00 ms**, p95 **61.95 ms**, Mean 59.20 ms (min 55.9, max 63.4 ms).
  - (c) Server total processing time: Median **177.06 ms**, p95 **188.63 ms**, Mean 178.06 ms (min 170.8, max 189.8 ms).
  - Client live HTTP roundtrip: Median **181.55 ms**, p95 **194.13 ms**, Mean 183.02 ms (min 175.3, max 195.6 ms).
  - All measured under identical conditions with `perf_counter` inside `/api/detect`.

### E. Step 5 & 6: Benchmark Re-run & Accept-Tier Pruning
Re-evaluating the full benchmark with the integrated veto layer and accept-tier precision pruning:
- **Accept-Tier Pruning Criteria**: Demote any class to `needs_review` with pooled precision < 50.0% OR <10 litter hits OR <5 distinct base photos in the positive control.
  - **Pooled Precision Formulation**: `hits / (hits + TACO background + COCO false alarms)`
  - **Pruned Classes (Demoted to `needs_review`)**:
    - `Styrofoam piece`: Pooled precision **40.0%** (14 hits / [14 hits + 18 TACO BG + 3 COCO FP] = 14/35 < 50.0%).
    - Demoted for <10 hits or <5 photos: Aluminium foil (2 photos), Lid (5 hits, 1 photo), Other litter (5 hits, 2 photos), Plastic container (4 hits, 2 photos), Pop tab (4 hits, 1 photo), Straw (5 hits, 3 photos), Cigarette (0 hits), Other plastic (0 hits), Paper (0 hits), Unlabeled litter (0 hits).
  - **Retained in Accept Tier**:
    - `Can`: 58 hits, 15 photos, pooled precision **82.9%** (58/70), conf >= 0.85, area >= 0.002.
    - `Plastic bag - wrapper`: 26 hits, 11 photos, pooled precision **68.4%** (26/38), conf >= 0.85.
    - `Bottle`: 25 hits, 9 photos, pooled precision **92.6%** (25/27), conf >= 0.60.
    - `Bottle cap`: 37 hits, 14 photos, pooled precision **97.4%** (37/38), conf >= 0.60.
    - `Cup`: 24 hits, 11 photos, pooled precision **82.8%** (24/29), conf >= 0.60.
- **COCO Street Lookalikes (321 images, 432 baseline detections)**:
  - Accepted detections: **7 (1.6%)** (was 25 pre-veto, 10 pre-Styrofoam demotion)
  - Needs review detections: **333 (77.1%)**
  - Rejected detections: **92 (21.3%)**
  - Images with >=1 ACCEPT: **7 / 321**
  - **Development-set effective FPR (rules tuned on this set)**: **2.18%** [95% CI: 1.1%, 4.4%] (dropped from 55.14% baseline, 6.54% pre-veto, and 3.12% prior accept tier).
- **TACO Positive Control (978 clean test images, 1,225 detections)**:
  - Accepted detections: **171 (14.0%)** (was 203 prior to Styrofoam demotion)
  - Needs review detections: **1,053 (86.0%)**
  - Rejected detections: **1 (0.1%)**
  - Litter hits rejected: **1 / 960 (0.10%)**
  - **Baseline detected images**: **716 / 978 (73.21%)**
  - **Post-layer detected images**: **716 / 978 (73.21%)**
  - **Image-level detection rate change**: **+0.00% (EXACTLY UNCHANGED)**.

---

## 7. Core Architectural Takeaways
1. **Ratio of Accepted-Detection Rates**: Raw detection rate ratio between TACO waste scenes and clean streets is 1.33 (73.21% vs 55.14%). Pre-veto accept filtering increases the ratio to 3.06 (20.04% vs 6.54%). Full post-veto filtering raises the ratio of accepted-detection rates to **5.51** (95% Cluster-Bootstrap CI: [3.16, 13.51]) with Styrofoam, and to **7.03** (95% Cluster-Bootstrap CI: [3.67, 20.04]) post-Styrofoam demotion (cluster bootstrap resampling 50 base photos and 321 COCO images, 2,000 resamples).
2. **Review Burden Reality & Operational Role**: The accept tier fires on 150/978 (15.3%) of litter image files and 7/321 COCO images; the rest go to human review, so this is a triage aid and not an autonomous flagger. Because Carton false alarms completely overlap true positives, and 86.0% of detections route to `needs_review`, human confirmation remains intrinsic to operational safety.
3. **Veto Computational Cost**: The secondary YOLOv8n veto layer incurs a median 59 ms of 177 ms server time per image (measured across live HTTP requests; p95 61.95 ms for veto out of 188.63 ms server total).
4. **Asymmetric Fail-Open Safety**: Hard rejection is reserved strictly for confident vehicle overlap (containment >= 0.80, conf >= 0.40); pedestrian overlap downgrades to review rather than discarding, preventing loss of legitimate citizen reports. Fail-open exception handling ensures the endpoint remains operational even if secondary models error.

---

## 8. Blackspot Feature Engineering & Indicator Governance

### A. Momentum Indicator Baseline Volume Floor
The monthly trend indicator `momentum_pct` is computed for ward historical profiling and API visualization (not included in the 13 baseline XGBoost or 7 GNN input feature sets):
$$\text{momentum\_pct} = \frac{\text{garbage\_complaints} - \text{garbage\_complaints\_3mo\_avg}}{\max(\text{garbage\_complaints\_3mo\_avg}, 5)}$$
- **Previous Unfloored Formulation**: $\frac{\text{garbage\_complaints} - \text{garbage\_complaints\_3mo\_avg}}{\text{NULLIF}(\text{garbage\_complaints\_3mo\_avg}, 0)}$ produced 210 rows with $\ge +200\%$ surge alerts, driven by fractional baselines (e.g. 1 complaint against a 0.33 average yielding $+200\%$ surge).
- **Enacted Governance**: Adding a denominator floor of 5 complaints/month (via Alembic migration 018 and synchronized in `build_ward_monthly_features.py`) reduced extreme $\ge +200\%$ surges from 210 to 86 genuine high-volume events, while reducing Padarayanapura's noisy $+200\%$ spikes down to an unalarming $+13.3\%$ to $+40.0\%$. Max momentum dropped from $+26.00$ to $+8.11$ (Ward 85 Dodda Nekkundi in 2024-01: 747 complaints vs 82.0 3-month average).

### B. Gridded Population Density Spatial Resolution & Small-Ward Undercounting
Ward population totals and derived `population_density` features were ingested via `ingest_population.py` using the 1 km $\times$ 1 km UN-adjusted WorldPop 2020 raster (`ind_pd_2020_1km_unadj.tif`) through zonal averaging (`rasterstats.zonal_stats(..., all_touched=True)`).
- **Resolution Mismatch & Observed Anomaly**: A 1 km grid pixel ($\approx 1.0\text{ km}^2$) exceeds the spatial extent of many compact central BBMP wards (e.g. Padarayanapura at $0.32\text{ km}^2$, Chalavadipalya at $0.39\text{ km}^2$, Gurappanapalya at $0.68\text{ km}^2$). Across the 198 wards, 37 show < 5,000 estimated residents (clustering heavily in South/Bommanahalli [26 wards] and Mahadevapura [8 wards]), while 15 sprawling outer wards show > 150,000 residents.
- **Empirical Read-Only Test on 9 Wards**: An audit of 6 undercounted wards and 3 dense inner wards was conducted:
  - *Centroids & Geodesic Areas Validated*: Centroid coordinates match their true physical positions across Bengaluru (e.g., Gurappanapalya at 12.92287, 77.60462; BTM Layout at 12.91184, 77.60935; J P Nagar at 12.91088, 77.59451; Padarayanapura at 12.96370, 77.54881), and PostGIS geodesic areas match official BBMP delimitation (0.6802 km², 2.1247 km², 1.7994 km², 0.3181 km²). The polygons are not misplaced, and calculated areas are not wrong.
  - *Touched Raster Density Deficit*: In South Bengaluru wards, the zonal call returned low densities (Gurappanapalya: 2,175.7 people/km²; Yelchenahalli: 1,385.8; J P Nagar: 1,929.0; BTM Layout: 1,719.8; Gottigere: 592.8; Uttarahalli: 638.6), whereas central-west wards returned >43,000–51,000 people/km² (Padarayanapura: 51,693.3; Kempapura Agrahara: 50,322.8; Shivaji Nagar: 43,056.8).
  - *Cause Labeled as Hypothesis*: Because `all_touched=True` was used, coarse resolution smoothing alone does not explain why compact southern wards did not pick up adjacent high-density cells. The root cause is maintained strictly as an unverified **hypothesis** (potential drivers: suppressed baseline weights in WorldPop's 2011 dasymetric downscaling model for southern suburban-fringe census blocks, crop-window/nodata edge effects in the historical ingestion script, or census-tract to 2015 BBMP boundary crosswalk discrepancies).
- **Correlation & Limitation**: The correlation between ward area and estimated population is weak (Pearson $r = 0.2636$, Spearman $\rho = 0.1743$). This generates extreme artifactual per-capita complaint rates ($>650$ complaints per 1,000 residents) exclusively in the undercounted wards (e.g. Gottigere at 1,084 / 1,000, Ramamurthy Nagar at 940 / 1,000).
- **Treatment**: Maintained as an empirical observational limitation. The UI surfaces a caveat tag (`* modelled estimate; unreliable for small wards`) in the SHAP explanation panel whenever population density is inspected. No synthetic data modifications or model retraining were performed, preserving model reproducibility.

### C. Statistical Significance of Locked XGBoost Baseline Results

> **Note on Training-Period Cross-Validation (~0.33 PR-AUC)**: The ~0.33 PR-AUC figure cited from model development (mean 0.3317 across 3 expanding-window folds) is a mean over three validation folds with base rates of 0.2955 (Fold 1, M13-M14), 0.2475 (Fold 2, M15-M16), and 0.2626 (Fold 3, M17-M18), corresponding to lifts of 1.26x, 1.33x, and 1.12x. It is a cross-validation result from model selection, not a test result; the locked test set exhibits a lower base rate of 0.1061 (lift 1.13x), which is why raw PR-AUCs are not directly comparable.

To establish the statistical skill of the frozen tabular XGBoost model (`tabular_baseline_xgb.joblib`) on the locked Oct–Nov 2024 test period (396 ward-months; 42 true blackspot positives; random baseline base rate = $42 / 396 \approx 0.1061$ or 10.61%), non-parametric inference was conducted with fixed seed 42:
- **Observed Locked Test Metrics**: PR-AUC = 0.1195 (0.119457), ROC-AUC = 0.5400 (0.539952), True Positives = 13 (under period-relative top-25% rule; 50 flagged per month; FP = 87, FN = 29, TN = 267).
- **(a) Ward-Cluster Bootstrap (2,000 Resamples, Seed 42)**: Resampling entire wards (keeping both Oct and Nov features paired):
  - PR-AUC: **0.1195** [95% Cluster-Bootstrap CI: **0.0825, 0.1855**]
  - ROC-AUC: **0.5400** [95% Cluster-Bootstrap CI: **0.4519, 0.6358**]
- **(b) Permutation Test (5,000 Shuffles Within Month, Seed 42)**:
  - Shuffles with PR-AUC $\ge 0.1195$: 981 / 5,000 $\to$ Empirical $p$-value: **$p = 0.1964$** (earlier reported value $p = 0.4867$ is superseded; it arose from a row-order bug that mixed months during permutation).
  - Shuffles with $\text{TP} \ge 13$: 1,245 / 5,000 $\to$ Empirical $p$-value: **$p = 0.2492$** (earlier reported value $p = 0.2739$ is superseded; it arose from the same row-order bug).
- **Interpretive Finding**: The ward-cluster bootstrap confidence intervals span the random baseline (PR-AUC 95% CI: [0.0825, 0.1855] vs. base rate 0.1061; ROC-AUC 95% CI: [0.4519, 0.6358] vs. chance 0.5000), and within-month permutation tests yield $p = 0.1964$ for PR-AUC and $p = 0.2492$ for TP $\ge 13$ (superseding earlier erroneous values $p = 0.4867$ and $p = 0.2739$ caused by the row-order bug), indicating that the locked XGBoost tabular model's skill on the Oct–Nov 2024 test period is modest and not statistically distinguishable from chance at conventional significance levels ($p > 0.05$).

### D. GNN Multi-Seed Baseline Reconciliation
The spatial graph baseline model (`HybridRoadGNNClassifier`, 7,649 parameters) documented in `backend/data/gnn_baseline_final.json` was trained via `diagnose_and_improve_gnn.py` over 15 epochs (re-derived as optimal across 3-fold expanding CV under determinism) and evaluated across 5 random seeds (`[1, 2, 3, 4, 5]`) on the locked Oct–Nov 2024 test set:
- **Canonical Stored Evaluation Metrics (5-Seed Distribution)**:
  - **PR-AUC**: Mean **0.1134 $\pm$ 0.0096** (population std; range: 0.1001 to 0.1289)
  - **ROC-AUC**: Mean **0.4524 $\pm$ 0.0152** (range: 0.4359 to 0.4733)
  - **True Positives (Top 25% Rule)**: Mean **9.0 $\pm$ 1.26** (range: **8 to 11**; Seed 1: 8, Seed 2: 11, Seed 3: 10, Seed 4: 8, Seed 5: 8)
  - **Precision**: 0.0900 $\pm$ 0.0126 (range: 0.08 to 0.11)
  - **Recall**: 0.2143 $\pm$ 0.0301 (range: 0.1905 to 0.2619)
  - **F1-Score**: 0.1268 $\pm$ 0.0178 (range: 0.1127 to 0.1549)
- **Note on Untraceable Figures**: Earlier draft citations of GNN metrics (PR-AUC $0.113 \pm 0.015$, TP $9.6 \pm 2.8$, range 7–15) could not be traced to any stored result file or log in the repository. They are hereby superseded across all project documentation by the verified stored figures above from `gnn_baseline_final.json`.
- **Architectural Conclusion**: The substantive conclusion remains unchanged: the GNN model underperforms the deterministic XGBoost tabular baseline (PR-AUC 0.1134 vs. 0.1195; ROC-AUC 0.4524 vs. 0.5400; TP 9.0 vs. 13), exhibits ROC-AUC below 0.5000, and displays sensitivity to random weight initializations across seeds.

### E. Exploratory Rolling-Origin Backtest and Baselines (Run 14)

To evaluate whether the frozen XGBoost baseline exhibits predictive skill over a broader temporal horizon than the 2-month locked test (Oct-Nov 2024, 42 positives), an exploratory rolling-origin backtest was conducted across 12 consecutive evaluation months: **M7 to M18 (October 2023 to September 2024)**. Model hyperparameters remained strictly frozen as configured in `build_tabular_baseline_cv.py` (n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42, eval_metric='logloss', scale_pos_weight recomputed per training fold, 13 feature columns, no hyperparameter tuning).

> **Exploratory Status & Protocol Limitations**:
> - This evaluation is strictly exploratory and retrospective; it is not part of the locked prospective evaluation and does not replace or alter the locked test result ($p = 0.1964$).
> - **Development-Period Exposure**: Model settings (n_estimators=100, learning_rate=0.1, max_depth=6) are fixed values with no hyperparameter search across the repository. However, the model family (XGBoost vs. Random Forest vs. Ensemble) was chosen using 3-fold expanding cross-validation whose validation folds covered months M13-M18, and the feature set and target definition were developed on training-period data. This backtest is therefore a development-period check rather than an independent out-of-sample test, and any positive result may be somewhat optimistic.
> - **Headline Metric**: The primary headline evaluation metric is **hit-count lift** (true positive blackspots identified in the top 25% flagged wards per month divided by the expected true positives under random flagging). Pooled PR-AUC lift is reported strictly as a secondary figure, because it aggregates evaluation months whose underlying surge base rates swing widely from 4.04% to 48.48%.
> - **No Causal Claims**: The rankings indicate empirical statistical association with future blackspot surges, not causal mechanisms.

#### 1. Month-by-Month Rolling-Origin Results (M7-M18)
| Eval Month | Year-Month | Training Window | Eval Rows | Positives | Base Rate | Flagged (Top 25%) | Observed TP | Expected TP | Hit-Count Lift | PR-AUC | ROC-AUC |
|:-----------|:-----------|:----------------|:----------|:----------|:----------|:------------------|:------------|:------------|:---------------|:-------|:--------|
| M7 | 2023-10 | M1-M6 | 198 | 14 | 0.0707 (7.1%) | 50 | **3** | 3.54 | **0.85x** | 0.1534 | 0.5221 |
| M8 | 2023-11 | M1-M7 | 197 | 8 | 0.0406 (4.1%) | 50 | **6** | 2.03 | **2.96x** | 0.1055 | 0.6971 |
| M9 | 2023-12 | M1-M8 | 197 | 19 | 0.0964 (9.6%) | 50 | **5** | 4.82 | **1.04x** | 0.2212 | 0.5914 |
| M10 | 2024-01 | M1-M9 | 197 | 64 | 0.3249 (32.5%) | 50 | **20** | 16.24 | **1.23x** | 0.4092 | 0.6254 |
| M11 | 2024-02 | M1-M10 | 197 | 64 | 0.3249 (32.5%) | 50 | **30** | 16.24 | **1.85x** | 0.5565 | 0.7331 |
| M12 | 2024-03 | M1-M11 | 198 | 37 | 0.1869 (18.7%) | 50 | **14** | 9.34 | **1.50x** | 0.2338 | 0.5887 |
| M13 | 2024-04 | M1-M12 | 198 | 61 | 0.3081 (30.8%) | 50 | **21** | 15.40 | **1.36x** | 0.4606 | 0.6280 |
| M14 | 2024-05 | M1-M13 | 198 | 56 | 0.2828 (28.3%) | 50 | **16** | 14.14 | **1.13x** | 0.3659 | 0.5655 |
| M15 | 2024-06 | M1-M14 | 198 | 67 | 0.3384 (33.8%) | 50 | **24** | 16.92 | **1.42x** | 0.4653 | 0.6593 |
| M16 | 2024-07 | M1-M15 | 198 | 31 | 0.1566 (15.7%) | 50 | **17** | 7.83 | **2.17x** | 0.2807 | 0.6709 |
| M17 | 2024-08 | M1-M16 | 198 | 8 | 0.0404 (4.0%) | 50 | **6** | 2.02 | **2.97x** | 0.1912 | 0.7579 |
| M18 | 2024-09 | M1-M17 | 198 | 96 | 0.4848 (48.5%) | 50 | **33** | 24.24 | **1.36x** | 0.6613 | 0.6830 |

#### 2. Pooled Evaluation & Sub-Period Stratification
| Metric | Pooled M7-M18 (12 months) | First Half M7-M12 (6 months) | Second Half M13-M18 (6 months; overlaps model-selection CV) |
|:-------|:--------------------------|:--------------------------|:---------------------------|
| Evaluation Rows | 2372 | 1184 | 1188 |
| Surge Positives | 525 | 206 | 319 |
| Base Rate | 0.2213 (22.13%) | 0.1740 (17.40%) | 0.2685 (26.85%) |
| Total Wards Flagged | 600 | 300 | 300 |
| **Observed True Positives (Hits)** | **195** | **78** | **117** |
| Expected Hits by Chance | 132.80 | 52.20 | 80.56 |
| **Headline Hit-Count Lift** | **1.468x** [95% CI: 1.313, 1.634] | **1.494x** | **1.452x** |
| Months with Hits > Chance | **11 of 12** (M7 below: 3 vs 3.54) | 5 of 6 | 6 of 6 |
| Permutation Test (5,000 Shuffles) | **no permutation reached the observed value (0 of 5,000; p < 0.001)** | - | - |
| Secondary: Mean Monthly PR-AUC | 0.3420 ± 0.1650 | 0.2799 ± 0.1556 | 0.4042 ± 0.1501 |
| Secondary: Pooled PR-AUC Lift | 1.512x [95% CI: 1.385, 1.668]* | 1.899x | 1.251x |
| Mean Monthly ROC-AUC | 0.6435 ± 0.0669 | 0.6263 ± 0.0706 | 0.6608 ± 0.0580 |

\* *Note: Pooled PR-AUC aggregates predictions across months whose positive base rates range from 4.04% to 48.48%, so monthly-standardized hit-count lift is the preferred headline metric.*

#### 3. Comparison with Pre-Registered Naive Baselines (Rolling-Origin M7-M18)
Three naive baselines with fixed formulas were evaluated on the same 12-month rolling-origin period:
- **B1 Persistence**: Rank wards by current-month `garbage_complaints` (higher = flagged).
- **B2 Momentum**: Rank wards by $\frac{\text{garbage\_complaints}}{\max(\text{garbage\_complaints\_3mo\_avg}, 1)}$.
- **B3 Chance**: Analytic expectation (flag fraction $\times$ positives).

| Model / Baseline | Wards Flagged | Observed Hits | Expected Hits | Hit-Count Lift | Paired Hit Diff vs Model [95% CI] | PR-AUC | ROC-AUC |
|:-----------------|:--------------|:--------------|:--------------|:---------------|:-----------------------------------|:-------|:--------|
| **XGBoost Tabular (13 features)** | 600 | **195** | 132.80 | **1.47x** | — | 0.3347 | 0.6446 |
| **B1 Persistence** | 600 | 157 | 132.80 | 1.18x | +38 [+0, +77] | 0.2691 | 0.6000 |
| **B2 Momentum** | 600 | **205** | 132.80 | **1.54x** | -10 [-31, +12] | 0.3203 | 0.6553 |
| **B3 Chance** | 600 | 132.8 | 132.80 | 1.00x | +62.2 [+41.1, +83.4] | 0.2213 | 0.5000 |

#### 4. Sensitivity Variant (GAP-07: Excluding `population_density`) & Locked Test Reference Row
Due to documented spatial resolution artifacts in UN-adjusted WorldPop 2020 zonal averages (GAP-07), a 12-feature sensitivity variant excluding `population_density` was trained with identical hyperparameters across both windows:

| Evaluation Window | Model Configuration | Hits (TP) | Expected Hits | Hit Lift | PR-AUC | ROC-AUC |
|:-------------------|:--------------------|:----------|:--------------|:---------|:-------|:--------|
| **Rolling-Origin (M7-M18)** | 13-feature baseline | 195 | 132.80 | 1.47x | 0.3347 | 0.6446 |
| **Rolling-Origin (M7-M18)** | 12-feature (no pop density) | 203 | 132.80 | 1.53x | 0.3346 | 0.6440 |
| **Locked Test (M19-M20)**\* | 13-feature baseline | 13 | 10.61 | 1.23x | 0.1195 | 0.5400 |
| **Locked Test (M19-M20)**\* | 12-feature (no pop density) | 14 | 10.61 | 1.32x | 0.1190 | 0.5316 |
| **Locked Test (M19-M20)**\* | B2 Momentum rule | 18 | 10.61 | 1.70x | 0.2045 | 0.6966 |

\* *Reference row note: Baselines and sensitivity variants on the locked test period were added after the locked evaluation had occurred; formulas were fixed prior to running, with no parameter tuning.*

#### 5. What This Shows and What This Does Not Show

**What This Shows**:
1. **Consistent Performance Above Chance Across 12 Historical Origins**: Across 12 consecutive evaluation months, the frozen XGBoost baseline identified 195 blackspot surges within the top 25% flagged wards versus 132.80 expected under random flagging (hit-count lift 1.468, 95% ward-cluster bootstrap CI [1.313, 1.634]). In monthly breakdowns, observed hits exceeded chance in 11 of 12 months (all except M7: 3 vs 3.54).
2. **Separation from Null Permutations**: Under 5,000 within-month label shuffles preserving each month's exact positive count, no permutation reached the observed value of 195 hits (no permutation reached the observed value (0 of 5,000; p < 0.001)).
3. **Consistent Lift Across Both Halves**: In the first half (M7-M12), the model achieved 78 hits vs 52.20 expected (lift 1.49x, pooled PR-AUC 0.3304 vs base rate 0.1740). In the second half (M13-M18, which overlaps the CV folds used to choose the model family), it achieved 117 hits vs 80.56 expected (lift 1.45x, pooled PR-AUC 0.3358 vs base rate 0.2685).
4. **Higher hit count than complaint-volume persistence (B1)**: 195 vs 157 hits, paired difference +38 (95% CI [0, 77], so the hit-count evidence is borderline); PR-AUC 0.3347 vs 0.2691 (paired difference +0.066, 95% CI [0.035, 0.097]).
5. **Insensitivity to Population Density (GAP-07)**: Removing `population_density` changed almost nothing (PR-AUC 0.3346 vs 0.3347, hits 203 vs 195), so the backtest result does not rely on that feature; this does not validate the population values themselves.

**What This Does Not Show**:
1. **No Demonstrated Advantage Over a Simple Momentum Rule**: A simple 1-month momentum ratio (complaints / 3-month average) performed about the same in the backtest (205 hits vs 195; paired difference -10, 95% CI [-31, 12]) and achieved higher PR-AUC on the locked test (0.2045 vs 0.1195). The momentum baseline was defined before it was run, but after the locked test had been seen. An advantage of the multi-feature machine learning model over simple complaint momentum is therefore not demonstrated.
2. **No Overwrite of Locked Evaluation**: This analysis does not alter, replace, or overturn the locked Oct-Nov 2024 test finding ($p = 0.1964$). The locked test remains inconclusive due to low sample positive counts (42 positives).
3. **No Causal Mechanism**: Predictions reflect historical correlations and do not demonstrate that complaint volume, POI density, or weather variables causally create blackspots.

