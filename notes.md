# FYP Notes - Progress Summary

## Step-by-Step Progress

### 1 - Project Setup

- Created the project structure and Python environment.
- Organized folders for datasets, detector, roles, depth, perturbations, metrics, experiments, and results.

### 2 - KINS Loader

- Implemented loading of KINS annotations.
- Added helpers for images, annotations, categories, and occlusion ratio calculation.

### 3 - Target Filtering

- Filtered suitable partially occluded vehicle targets.
- Focused on useful visible size and moderate occlusion.

### 4 - Sample Visualization

- Visualized targets, visible regions, amodal regions, and occluders.
- Used this to verify KINS annotation interpretation.

### 5 - YOLO Detector Wrapper

- Added a YOLO11n wrapper.
- Returned class, confidence, and bounding box for each detection.

### 6 - Target Matching

- Matched KINS targets to YOLO detections using class consistency and bbox IoU.
- Used a minimum IoU threshold of about 0.30.

### 7 - Scene Role Construction

- Built target, foreground occluder, and context masks.
- Used KINS annotations for the original role construction.

### 8 - Occluder Selection Refinement

- Improved foreground occluder selection.
- Used visible/hidden target geometry and occlusion relationships.

### 9 - Perturbation Functions

- Implemented black masking and Gaussian blur.

### 10 - Detection Metrics

- Added confidence change, bbox IoU comparison, and target survival/disappearance tracking.

### 11 - Single-Target Experiment

- Ran the complete perturbation workflow on one target.
- Tested target, occluder, and context using mask and blur.

### 12 - Structured CSV Output

- Saved perturbation results in CSV format.

### 13 - Batch Experiment

- Extended the experiment to multiple targets.

### 14 - Manual Validation

- Manually checked selected examples.
- Removed unsuitable or incorrect cases.

### 15 - Final Validated Set

- Finalized a set of 40 validated targets.

### 16 - Aggregate Role Analysis

- Compared target, occluder, and context perturbations across all 40 targets.
- Target masking produced the strongest average effect.
- Context also showed meaningful influence.
- Occluder perturbation was weaker and more mixed.

### 17 - Per-Target Analysis

- Examined role effects target-by-target.
- Confirmed that role influence varies by scene.

### 18 - Random Mask Baseline

- Compared semantic target masking with random local masking.
- Target masking was stronger on average than random masking.

### 19 - Synthetic Occlusion

- Added controlled target occlusion at increasing levels.
- Observed monotonic degradation in confidence, localization, and survival.

### 20 - D-RISE Comparison

- Added a simplified D-RISE baseline.
- D-RISE usually ranked the target as most salient.
- Role perturbation and D-RISE showed partial agreement but measure different things.

---

## 21 - Depth Anything V2 Integration

- Integrated **Depth Anything V2 Small**.
- Generated monocular relative depth maps.
- Measured median depth inside target and occluder masks.
- In the current output convention, larger raw depth value means closer object.
- Relative depth ordering matched the expected KINS front/back relationship for all 40 selected validated pairs.
- This showed monocular depth could potentially replace explicit KINS occlusion-order annotations.

---

## 22 - Automatic Role Inference Using Depth

- Created automatic foreground-occluder inference using KINS visible masks/boxes plus predicted monocular depth.
- Removed direct dependency on KINS `oco_id` and `ico_id`.
- Candidate occluders were selected using spatial overlap and positive depth difference.
- Batch result:
  - 38 / 40 correct
  - 95% role-inference accuracy
- When the correct physical occluder was inferred, downstream perturbation results matched the original KINS-role results exactly.
- Conclusion: predicted depth could recover occlusion relationships well when geometry was still supplied by KINS.

---

## 23 - Fully Predicted Role Inference

### 23A - YOLO11n-seg Integration

- Added YOLO11n-seg.
- Predicted instance masks, bounding boxes, classes, and confidence scores.

### 23B - Predicted Target Matching

- Matched the known evaluation target to a YOLO11n-seg instance.
- KINS was only used to identify the target during validation.
- Role inference no longer depended on KINS target/occluder geometry.

### 23C - Predicted Role Inference

- Built target, occluder, and context roles from predicted masks, boxes, and depth.
- Removed KINS geometry from occluder selection.

### 23D - Instance Deduplication

- Found duplicate YOLO segmentation predictions for the same physical object.
- Added class-independent deduplication using bbox IoU and mask IoU.
- Retained the higher-confidence instance.

### 23E - Physical Occluder Validation

- Compared predicted occluders with KINS reference occluders.
- Used physical geometry rather than exact class agreement.
- A prediction was considered correct when:
  - bbox IoU >= 0.50
  - OR mask IoU >= 0.50

### 23F - Initial Fully Predicted Batch Evaluation

- Initial result:
  - 36 correct
  - 2 wrong
  - 2 no prediction
  - 90% overall accuracy
- Main failure cases:
  - 1873
  - 4042
  - 5605
  - 7543

### 23G - Failure Analysis

- Investigated each failed target in detail.
- Identified:
  - segmentation/localization issues
  - depth-order issues
  - candidate geometry issues
  - ranking issues

### 23H - Expanded Target Region

- Expanded the predicted target box to include nearby candidate occluders.
- This helped but did not solve all cases.

### 23I - Distance-Aware Candidate Geometry

- Replaced strict visible-box overlap with a proximity-aware rule.
- Candidate acceptance became:
  - sufficient overlap
  - OR sufficiently small normalized spatial gap
- Kept positive depth difference as a foreground constraint.
- Final ranking used:
  - proximity
  - depth advantage
  - detection confidence
- Final normalized-gap threshold:
  - `0.36`
- This fixed previous failures such as:
  - target 5605
  - target 7543

### 23 - Final Result

- 37 / 40 correct physical occluders
- 2 wrong
- 1 no prediction
- 0 target segmentation match failures
- **92.5% overall accuracy**
- **94.87% accuracy when a prediction exists**
- Median predicted occluder bbox IoU:
  - **0.9317**
- Median predicted occluder mask IoU:
  - **0.7836**
- These figures are from the original (Windows/NVIDIA) machine. See 23R for the Mac result.

---

## Moving to the Mac

### Environment Setup

- Cloned the repo to the Mac and created a `.venv` (Python 3.14).
- `requirements.txt` was UTF-16 (PowerShell `pip freeze`); converted it to plain UTF-8.
- Added the two missing packages the code imports:
  - `scipy`
  - `transformers`
- Dataset goes in `data/` at the repo root (ignored by git).
- Model weights (`yolo11n.pt`, `yolo11n-seg.pt`) and Depth Anything V2 download on first run.
- Depth maps are rebuilt with `python -m src.experiments.validate_depth_occluders_batch` (saved in `results/depth_batch/`, ignored by git).

### 23R - Re-baseline on the Mac

- Rerunning step 23 on the Mac gave a different result from the original machine:
  - **35 / 40 correct** (was 37 / 40)
  - 4 wrong, 1 no prediction
  - **87.5% overall accuracy**
  - **89.74% when a prediction exists**
- Two targets flipped from correct to wrong:
  - 3312
  - 5605 (the borderline case: gap 0.3561 vs threshold 0.36)
- The result is stable: two Mac runs were identical.
- Cause: the models run on the NVIDIA GPU on the original machine and on the CPU on the Mac.
  - Floating-point results differ slightly between devices.
  - Depth maps matched to within 0.01%, with no change in depth order.
  - YOLO11n-seg confidences differed by up to ~2%, enough to flip borderline threshold decisions.
- Decision: **re-baseline everything on the Mac** and run all new steps there.
- Also reran steps 13, 16 and 22 on the Mac:
  - same 40 targets and same occluders
  - 3 / 240 survival outcomes flipped in each batch
  - mean confidence-change difference 0.003
- Committed result CSVs now hold the Mac values.

### 23S - Segmentation Mask Alignment Fix

- Found a bug in `YOLOSegmenter` (flagged as a possible issue in 23A):
  - YOLO returns masks at model resolution (224 x 640), including letterbox padding.
  - The code stretched that whole mask to the image size (375 x 1242), so every predicted mask was shifted and distorted.
- Fix: request masks in original image coordinates with `retina_masks=True` and remove the resize.
- Effect on target masks (all 40 targets):
  - mean IoU with the KINS visible mask **0.702 -> 0.768**
  - improved for 36 / 40 targets
- Step 23 rerun after the fix:
  - **same occluder choices and outcome (35 / 40)**
  - median occluder mask IoU **0.785 -> 0.921**
- This is a coordinate bug fix, not threshold tuning. The frozen rule is unchanged.

---

## 24 - Fully Predicted Role Perturbation

- New script: `src/experiments/run_batch_predicted_roles.py`
- Output: `results/batch_results_predicted_roles.csv`
- Roles come entirely from predictions:
  - YOLO11n-seg masks (deduplicated)
  - Depth Anything V2 depth
  - frozen distance-aware occluder rule
- The explained detector (YOLO11n), target matching and mask/blur perturbations are unchanged.
- All 240 slots (40 targets x 3 roles x 2 perturbations) are kept:
  - 238 evaluated
  - 2 marked **unavailable** (target 4042 has no predicted occluder), not counted as zero effect
- Built-in checks: roles match the step 23 run, masks have the right shape, the original image is never modified, no missing or duplicate slots.
- Results with aligned masks (Mac), with the Mac KINS-role reference in brackets:

| Role | Perturbation | Survival | Mean confidence drop |
|---|---|---:|---:|
| Target | Mask | **65%** (80%) | **0.227** (0.131) |
| Target | Blur | 87.5% (85%) | 0.054 (0.032) |
| Occluder | Mask | 94.9% (97.5%) | -0.002 (0.004) |
| Occluder | Blur | 97.4% (92.5%) | -0.024 (-0.019) |
| Context | Mask | 95% (92.5%) | 0.043 (0.078) |
| Context | Blur | 97.5% (100%) | -0.032 (-0.018) |

- Same overall pattern as the KINS roles: **target > context > occluder**.
- Target masking has a stronger effect with predicted masks; context masking a weaker one.
- Before the alignment fix the target effect was weaker (0.183) and the context effect stronger (0.092), because the shifted target mask covered part of the context.

---

## 25 - Predicted vs KINS Explanation Comparison

- New script: `src/experiments/compare_predicted_vs_kins_roles.py`
- Output: `results/predicted_vs_kins_comparison/`
- Pairs each step 24 slot with the same target / role / perturbation in:
  - step 16 (KINS roles)
  - step 22 (depth + KINS geometry)
- Survival is compared only where both sides were evaluated; numeric differences only where both survived.
- Results are split by occluder outcome (correct / wrong / no prediction).
- Results vs KINS roles (aligned masks):
  - survival agreement **92.0%**
  - mean absolute confidence-change difference **0.065** (median 0.032)
  - mean absolute bbox IoU difference 0.059
- Results vs step 22 are almost the same, so the difference comes from **replacing KINS geometry with predicted masks**, not from depth-based occluder choice (22 vs 16 differed by only 0.0025).
- Target masking agrees least on survival (80%), because predicted target masks make the target disappear more often.
- Context differs most when the occluder is wrong (0.182 vs 0.061 when correct), since the wrong object is excluded from the context.
- Role ranking agreement (rank roles by confidence drop; only targets where all three roles survive in both):

| Perturbation | Comparable targets | Same top role | Same full order | Mean Spearman |
|---|---:|---:|---:|---:|
| Blur | 32 | **81%** | 62.5% | 0.70 |
| Mask | 24 | 62.5% | 33% | 0.48 |

- Chance levels: 33% (top role) and 17% (full order).
- Mask leaves 16 targets out, mostly where target masking made the detection disappear, so the mask ranking excludes the strongest-effect cases.

---

## 26 - Final Aggregate Analysis

- New script: `src/experiments/analyze_final_aggregate.py`
- Output: `results/final_aggregate_analysis/`
- Puts three role sources side by side, mask and blur kept separate:
  - KINS roles (16)
  - depth + KINS geometry (22)
  - fully predicted roles (24)
- Mask results:

| Role | KINS survival | Predicted survival | KINS mean drop | Predicted mean drop |
|---|---:|---:|---:|---:|
| Target | 80% | **65%** | 0.131 | **0.227** |
| Context | 92.5% | 95% | 0.078 | **0.043** |
| Occluder | 97.5% | 94.9% | 0.004 | -0.002 |

- **target > context > occluder** holds for mask in all three sources.
- Blur: target is still strongest; occluder and context are both slightly negative (blur raises confidence a little), so their order is not meaningful.
- KINS and depth + KINS geometry (22) give almost identical results.
- Per target (a lost detection counts as the strongest effect), mask:
  - target is the top role in **23 / 40** (KINS) vs **33 / 40** (predicted)
  - context is the top role in **11 / 40** vs **2 / 40**
  - predicted top role matches KINS in 27 / 40 targets (mask) and 31 / 40 (blur)
- Why the context effect shrinks (partly; see 27B):
  - predicted context regions are only **~75% the size** of KINS context regions
  - the context window is built from the predicted *visible* target box, while KINS uses the larger *amodal* box
  - predicted target masks are about the same size at the median, larger on average
- Conclusion:
  - The fully predicted method **supports the main finding**: the target dominates and the occluder has little effect on average.
  - It **does not reproduce the strength of context effects** or the targets where context was most influential.
  - This comes from how context is defined, not only from prediction error.

---

## 27 - Sensitivity and Robustness

- Mask alignment was already fixed (23S); hardware sensitivity is covered in 23R.

### 27A - Role Inference Threshold Sensitivity

- New script: `src/experiments/run_role_inference_sensitivity.py`
- Varied one setting at a time around the frozen values; the frozen run reproduces step 23 exactly.
- **Stable** (stays at 35 / 40):
  - candidate region scale 1.0 - 2.0
  - dedup thresholds
  - depth threshold 0 - 0.25
  - overlap ratio 0.01 - 0.10
  - target match IoU 0.2 - 0.3
- **Sensitive**:
  - normalized gap: no value fixes every case
    - 0.25 -> 36 / 40 (fixes 3501)
    - 0.37 - 0.45 -> fixes 5605 but breaks 4293
    - on the Mac, 0.36 is not the best value; it was fitted to the original machine
    - kept frozen, not re-tuned
  - depth threshold 1.0 -> 27 / 40, 2.0 -> 18 / 40
  - overlap ratio 0.0 -> 25 / 40 (distant candidates get accepted)
  - correctness threshold 0.3 - 0.4 -> 37 / 40 (3312 is at bbox IoU 0.499, right on the 0.50 line)

### 27B - Context Window Scale Sensitivity

- New script: `src/experiments/run_context_scale_sensitivity.py`
- Context perturbed at window scales 1.0, 1.25, 1.5, 2.0, 2.5 for KINS and predicted roles.
- Mean confidence drop from context masking (KINS / predicted):

| Scale | KINS | Predicted |
|---|---:|---:|
| 1.0 | -0.032 | -0.050 |
| 1.25 | 0.043 | 0.005 |
| **1.5 (frozen)** | **0.078** | **0.043** |
| 2.0 | 0.030 | -0.011 |
| 2.5 | 0.008 | -0.025 |

- The context effect **peaks at the frozen 1.5** and is about zero or negative at other sizes.
- So "context matters" holds **for the chosen window**, not for context in general.
- **Correction to 26:** smaller area is not the whole explanation for the weaker predicted context. Predicted context at 2.0 is larger than KINS at 1.5 but still has no effect. Where the window is centred (visible vs amodal box) matters too.

### 27C - Held-Out Targets

- New scripts:
  - `src/experiments/select_heldout_targets.py` (pick targets, draw review images)
  - `src/experiments/run_heldout_evaluation.py` (run the frozen pipeline on targets marked Valid)
- Held-out targets come from images that contain **none** of the original 50 screened targets; one target per image; fixed seed.
- 50 occluded candidates (same filter as step 13) + 20 unoccluded candidates (correct answer: no occluder).
- Manual review: **68 Valid** (48 occluded, 20 unoccluded), **2 Invalid**:
  - 29576: the KINS occluder is the car two ahead, not the one hiding the target
  - 41081: YOLO's box covers half the target and half the car behind it (checked at full resolution)
- Review criteria (written down because step 14's were not recorded): Invalid if the boxes are on different objects, the red mask misses the car, the yellow occluder is not what hides the car, or (unoccluded group) something is actually in front of the car.
- Ran once with the frozen settings; nothing changed afterwards.
- **Occluder selection on new images:**

| Group | Targets | Correct | Wrong | No prediction | Target not matched |
|---|---:|---:|---:|---:|---:|
| Occluded | 48 | **36 (75%)** | 10 | 1 | 1 |
| Unoccluded | 20 | **17** no occluder | 2 false occluder | - | 1 |

- Occluded: **75% overall, 78% when a prediction exists**, vs 87.5% / 89.7% on the 40 development targets.
  - About 12 points lower on new images: the thresholds were tuned on the development set, so the 35 / 40 was optimistic.
  - Wrong picks are almost all a different nearby car (one bicycle).
- Unoccluded: the method correctly finds no occluder for 17 / 20 cars; it invents one (a nearby car) for 2.
- **Perturbation on new occluded targets (mask, KINS roles | predicted roles):**

| Role | Survival | Mean confidence drop |
|---|---:|---:|
| Target | 71% \| 68% | 0.182 \| 0.205 |
| Context | 83% \| 94% | 0.065 \| 0.116 |
| Occluder | 98% \| 96% | 0.028 \| 0.011 |

- **target > context > occluder still holds** on new images, for both role sources and for mask and blur.
- Context matters more here than on the development set (KINS context masking loses 17% of detections vs 7.5%).
- The step 26 finding that predicted roles weaken context does not clearly repeat: predicted context loses fewer detections but has a larger drop when the car survives.
- Unoccluded cars: masking the target removes the detection 75-84% of the time; masking context does almost nothing (median about zero).

### 27D - Area-Matched Random Baseline

- New script: `src/experiments/run_area_matched_baseline.py`
- Fixes the step 18 weaknesses: random masks now have the **same pixel area** as the role mask, sit in the same local window, and use a **fixed seed**.
- 10 random rectangles per target / role / source; black masking only.
- **Target vs same-size random patch:**

| Source | Target beats random | Target mean drop | Random mean drop | Wilcoxon p |
|---|---:|---:|---:|---:|
| KINS | 26 / 40 | 0.131 | 0.079 | 0.050 |
| Predicted | 29 / 40 | 0.227 | 0.105 | 0.002 |

- The step 18 conclusion **still holds with area matching**: masking the target hurts more than masking a random patch of the same size (clearer for predicted masks).
- **Occluder and context lose to random patches**: random patches of the same size are much more damaging.
  - Reason: a big random patch in the target window usually covers the target, while the occluder and context roles never include target pixels.
  - So this shows the detector is not sensitive to these regions, not that they matter.
  - A random baseline that avoids target pixels would be needed to test whether context is special.

### 27E - D-RISE Implementation Check

- New script: `src/experiments/run_drise_faithful.py`
- The step 20 D-RISE was simplified compared with the original paper:
  - 8 x 8 grid (paper: 16 x 16), no random shift of the masks, 500 masks (paper: 5000)
  - score = box IoU x confidence (paper also uses class probabilities and objectness, which YOLO11n does not give)
- Reran with the paper's settings, two scoring versions ("paper" = IoU x same class; "confidence" = IoU x same class x confidence):

| Version | Target on top | Positive Spearman | Mean Spearman | Exact order match |
|---|---:|---:|---:|---:|
| Simplified (step 20) | 37 / 40 | 32 / 40 | 0.46 | 15 / 40 |
| Paper | 37 / 40 | 32 / 40 | 0.45 | 14 / 40 |
| Confidence | 37 / 40 | 32 / 40 | 0.41 | 12 / 40 |

- **The step 20 conclusions still hold**: D-RISE ranks the target first in 37/40; agreement with perturbation is moderate (median Spearman 0.5).
- Same 3 targets (1873, 4042, 4293) put the occluder on top in every version.
- Step 20 reported 34/40 positive and mean 0.5; against the Mac re-baseline of step 16 this is 32/40 and 0.46.

---

## 28 - Final Figures and Tables (in progress)

- New scripts:
  - `src/experiments/make_final_figures.py`: all charts and tables from the committed CSVs, no models run
  - `src/experiments/make_example_figures.py`: example images (roles + depth, the six interventions, failures, D-RISE)
- Outputs: `results/final_figures/` (PNG + PDF, committed) and `results/final_tables/tables.md`
- Same colour for each role in every figure: **target blue, occluder orange, context green**.
- Every panel shows its n; confidence drops are labelled as averages over detections that survived; missing slots are left out, never drawn as zero.
- Reran step 17 (synthetic occlusion) on the Mac so all figures use the same machine: no survival changes, confidence change differs by 0.003 on average.
- Found while drawing failure examples: for **4042** the segmenter matched the car in front (the occluder) as the target, so "no occluder" is really a target-matching failure.
- Still to do: pipeline diagram.

---

## 29 - Final Interpretation

- New document: `FYP_interpretation.md`
- Answers the three research questions with the numbers, plus D-RISE, failure causes, limitations, a claim-to-evidence table and future work.
- Answers in short:
  - Roles differ: **target > context > occluder**, on development and held-out targets.
  - More occlusion means worse detection, steadily (survival 100% -> 37.5%).
  - Predicted depth + segmentation **partly** replace annotations: 75% occluder accuracy on new images, same ordering, but context effects differ.
- Corrected two findings below that overstated things (context in general; annotations not needed).
- Open question found: masking the visible part of an occluded car often does not remove the detection (71% held-out survival), but masking a fully visible car usually does (25%). Not yet explained.

---

## 30 - Thesis Integration

- New `README.md`: how to set up, where the data and models go, and the order to run every script to rebuild the results.
- New `FYP_methodology.md`: exact definitions of target / occluder / context for all three role sources, pseudocode for the fully predicted pipeline, the experiments with their n, and the frozen settings with the file each comes from. Written from the code.
- Rewrote the old "Main findings / limitations" at the end of the roadmap, which still said 92.5% and "no independent test yet".
- Not done: the standalone demo (optional) and the hand-drawn pipeline diagram.

---

# Main Findings So Far

- The **target region is usually the strongest contributor** to detector confidence.
- **Context can also have a noticeable effect**, but only for the chosen 1.5 x window (27B).
- **Foreground occluder influence is weak or mixed on average**.
- The project should not claim that occluders are always highly important.
- Increasing synthetic target occlusion causes:
  - lower confidence
  - lower survival
  - lower bbox stability
- Random masking has a weaker average effect than semantic target masking.
- D-RISE usually identifies the target as most salient.
- D-RISE and role perturbation measure different things:
  - D-RISE = saliency / evidence preservation
  - role perturbation = intervention-based influence
- Monocular depth is useful for recovering foreground/background order.
- Depth ordering matched all 40 selected validated target/occluder pairs.
- 22 automatic depth-based role inference achieved **95% accuracy**.
- 23 fully predicted role inference achieved **92.5% overall accuracy** and **94.87% accuracy when a prediction exists** on the original machine; **87.5% / 89.74%** on the Mac (23R).
- Borderline threshold decisions are sensitive to the hardware the models run on (23R).
- Fully predicted roles (24) keep the same **target > context > occluder** pattern as KINS roles.
- With predicted roles, mask explanations concentrate on the target and lose most context-dominant cases (26).
- The context effect depends strongly on the context window size and peaks at the chosen 1.5 (27B).
- Occluder selection is stable for most settings; the normalized gap and the evaluation threshold are the sensitive ones (27A).
- Predicted and KINS role explanations agree on survival in 92% of slots and usually agree on the most influential role under blur (81%), less so under mask (62.5%).
- Target masking beats a random patch of the same size (26-29 / 40 targets); occluder and context do not, because random patches in the window usually cover the target (27D).
- D-RISE conclusions are the same with the paper's settings: target on top in 37 / 40, median Spearman 0.5 (27E).
- On 48 new occluded targets the frozen occluder rule is correct in **75%** (78% when it predicts), about 12 points below the development set; it correctly reports no occluder for 17 / 20 unoccluded cars (27C).
- The **target > context > occluder** ordering holds on the held-out targets (27C).
- The fully predicted method infers occluders without KINS occlusion labels with useful but imperfect accuracy (75% on new images) and keeps the main ordering; it does not reproduce per-target context effects, so annotations are not shown to be unnecessary in general.

---

# Important Methodological Changes Made

- Moved from **KINS annotation-defined roles** toward **predicted roles**.
- Removed dependency on KINS `oco_id` and `ico_id` in 22.
- Removed KINS mask/box dependency from role inference in 23.
- Added monocular depth as the main foreground/background cue.
- Added YOLO11n-seg to obtain predicted masks and boxes.
- Changed occluder evaluation from exact class matching to **physical object matching using geometry**.
- Added instance deduplication because YOLO11n-seg sometimes predicts the same physical object more than once.
- Replaced strict target/occluder overlap with **distance-aware geometry**.
- Added normalized bbox gap as a spatial cue.
- Changed candidate ranking to combine:
  - proximity
  - depth difference
  - confidence
- Avoided forcing candidate class to match target class, because real occluders can belong to any class.
- Froze the normalized-gap threshold at `0.36` after failure analysis to avoid continuous overfitting.
- Kept KINS only as an evaluation reference in 23.
- In a final real-image system, the target can be selected directly from detector predictions instead of KINS.

## Changes Made on the Mac and Why (23R onwards)

- **Re-baselined steps 13, 16, 22 and 23 on the Mac.**
  - Why: the same code gave 35 / 40 on the Mac vs 37 / 40 on the original GPU machine (23R). Small floating-point differences flip borderline threshold decisions. All new steps run on the Mac, so the comparison numbers must come from the Mac too, or differences would mix method effects with hardware effects.
- **Fixed segmentation mask alignment (`retina_masks=True`, no resize).**
  - Why: the old code stretched a letterboxed 224 x 640 mask to the image size, so every predicted mask was shifted. Any result built on predicted masks (23-25) measured the wrong pixels. This is a bug fix, not tuning: occluder choices did not change.
- **Reran 23-25 after the fix, each on its own branch.**
  - Why: the bug changed predicted mask pixels, so the perturbation results had to be recomputed. Separate branches keep the before and after results side by side.
- **Kept the frozen thresholds (e.g. normalized gap 0.36) after the Mac re-baseline, even though 0.25 scores better on the Mac.**
  - Why: re-tuning on the same 40 targets after seeing results is overfitting. 27A reports the sensitivity instead.
- **Missing role predictions are recorded as unavailable, never as zero effect or survival.**
  - Why: "no occluder found" is not the same as "masking the occluder had no effect". Counting it as zero would make the occluder look weaker than it is.
- **Role ranking only compared when all three roles survive (25); a lost detection counts as the strongest effect (26, 27D).**
  - Why: a lost detection has no confidence to compare, so a rule is needed. The rule is declared before looking at results, and both versions are reported, so the mask figures in 25 are known to exclude the strongest cases.
- **Context window scale tested at 1.0-2.5 (27B).**
  - Why: 1.5 was chosen once and never checked. The test showed the context effect only appears around 1.5, so the context claim must be limited to that window. It also corrected the 26 explanation (area alone does not explain the weaker predicted context).
- **Held-out targets chosen from new images, with unoccluded cases (27C).**
  - Why: all thresholds were set on the same 40 targets, so the 35 / 40 result is optimistic. New images test whether the frozen rule generalises; unoccluded cars test whether it invents occluders that are not there. Manual review comes first, as in step 14, so the reference occluders can be trusted.
- **Area-matched, seeded random baseline (27D).**
  - Why: the step 18 random masks were a different size from the role masks and were not seeded, so "target beats random" might have only meant "bigger mask beats smaller mask". Matching area and fixing the seed removes that and makes the result repeatable.
- **Paper-faithful D-RISE rerun (27E).**
  - Why: step 20 used a reduced D-RISE (8 x 8 grid, no shift, 500 masks, IoU x confidence). The thesis compares against D-RISE, so the comparison must hold for the method as published. It does: same top-role counts and similar correlation.
- **One git branch per step or rerun.**
  - Why: each step's code and results can be reviewed, compared or rolled back on their own.
- **Wrote down the manual review criteria before the held-out review (27C).**
  - Why: step 14's criteria were never recorded, so the held-out screening could not be described or repeated. Written rules make it reproducible and stop the review drifting between images.
- **Marked held-out target 41081 Invalid.**
  - Why: the reviewer was unsure about its boxes. At full resolution, YOLO's matched box (confidence 0.26) covers half the target and half the car behind it, so the detection being explained is not cleanly the target. This was decided before running the evaluation, so it could not be influenced by the results.
- **Ran the held-out evaluation once, with nothing changed afterwards.**
  - Why: a held-out test is only fair if the method cannot be adjusted after seeing it. The lower held-out accuracy (75% vs 87.5%) is reported as the honest estimate rather than tuned away.
- **Ignored `.DS_Store` and `.numbers` files under `results/`.**
  - Why: the review sheet was saved from Numbers, and macOS adds `.DS_Store` files. Neither is a result, and an earlier `.gitignore` rule re-includes everything under `results/`, so they had to be ignored after that rule.
- **Reran step 17 (synthetic occlusion) on the Mac.**
  - Why: it was the last result still from the original machine. Without the rerun, one figure would mix hardware with method differences. It matched closely (no survival changes, 0.003 mean confidence difference).
- **Built all final figures and tables with scripts that read the committed CSVs (28).**
  - Why: older figures in `results/` were made before the Mac re-baseline or the mask fix. Regenerating from the committed CSVs guarantees every thesis figure matches the reported numbers and can be rebuilt with one command.
- **Same colour per role in every figure, n on every panel, missing results left out (28).**
  - Why: the roadmap asks for consistent roles and denominators. Fixed colours stop readers misreading roles between figures, and plotting missing slots as zero would understate effects (e.g. a lost detection is the strongest effect, not zero).
- **Committed the final figure PNGs (with PDFs) despite PNGs normally being ignored in `results/`.**
  - Why: these are thesis deliverables, not scratch output; the PDFs are vector copies for print.
- **Relabelled the 4042 failure as a target-matching failure (28).**
  - Why: drawing it showed the segmenter matched the occluding car as the target (mask IoU 0.91 with the occluder). Calling it a missing occluder or a depth failure would misdescribe the cause, and its step 24 "target" rows actually mask the occluder.
- **Wrote the interpretation as a separate document, `FYP_interpretation.md` (29).**
  - Why: the roadmap and notes are a step-by-step log; the thesis needs the results organised by research question. A separate document can be lifted into the results and discussion chapters without the log's history.
- **Used the held-out results as the headline accuracy (75%), with the development figure (87.5%) beside it (29).**
  - Why: the thresholds were tuned on the 40 development targets, so their accuracy is optimistic. The held-out set is the fair estimate of how the method does on new images.
- **Every claim states what it does not support, and a claim-to-evidence table links each one to its step and figure (29).**
  - Why: the roadmap warns against claiming causal proof, that occluders always matter, or superiority over D-RISE. Writing the limits next to each claim, and tracing every claim to a result, stops the thesis saying more than the experiments show.
- **Corrected two findings in this file that overstated the results (29).**
  - "Context has a noticeable effect" now says it holds only for the 1.5 x window. Why: 27B showed the effect is about zero or negative at other window sizes.
  - "Ground-truth occlusion annotations are not required" now says predicted roles work but imperfectly. Why: 75% held-out accuracy and the context differences (26, 27C) do not show annotations are unnecessary.
- **Toned down three explanations in the draft interpretation before committing (29).**
  - Why: they described why D-RISE ranks the occluder first, why the wrong occluder is chosen, and why false occluders are accepted, but had not been checked case by case. They now state only what was observed.
- **Reported the masked-occluded-target survival gap as an open question, not explained (29).**
  - Why: masked occluded cars stay detected far more often than masked fully visible cars (71% vs 25% held-out). The existing results cannot tell whether this comes from the black silhouette, the surrounding objects or the matching rule, so guessing would be an unsupported claim. It is listed under limitations and future work instead.
