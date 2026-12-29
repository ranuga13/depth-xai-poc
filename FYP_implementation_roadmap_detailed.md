# FYP POC - Implementation Roadmap and Decision Log

Project: Depth-Consistent and Occlusion-Aware Explanation of 2D Object Detectors (DORP-XAI).

Status: 1-30 completed according to the reported experiments, except the hand-drawn pipeline diagram (28) and the optional standalone demo (30). The remaining roadmap is proposed, not completed. This record summarizes the conversation rather than an independent audit of the repository.

## Research objective and experimental logic

The POC investigates whether physical scene roles and relative depth can provide structured black-box explanations of 2D detections under partial occlusion. The detector being explained remains YOLO11n. The progression deliberately replaces annotation-based inputs in stages so that the effect of predicted depth and then predicted geometry can be examined separately. D-RISE is an external comparison baseline.

## Completed work (1-20)

### 1 - Project setup

-   Implemented: Python environment, repository structure, data, source, experiments and results folders.
-   Decision: Keep detector, dataset, roles, depth, perturbation and metrics in separate modules; run experiments from the repository root.


- Repository: `depth-xai-poc-02/`; use `src/datasets`, `src/detector`, `src/roles`, `src/depth`, `src/perturbation`, `src/metrics`, `src/experiments`, `data`, and `results`.
- Execution convention: `python -m src.experiments.<script>` from the repository root; absolute package imports beginning with `src`.
- Dependencies used across the POC include Ultralytics, OpenCV, NumPy, pandas and Hugging Face Transformers. Exact pinned versions should be recovered from the repository for reproducibility.

### 2 - KINS loader

-   Implemented: JSON loading, image/annotation/category lookup and occlusion ratio calculation.
-   Decision: Use KINS/KITTI because visible and amodal annotations support physical occlusion analysis. Occlusion ratio = `1 - i_area/a_area`.


- Input: `data/annotations/update_train_2020.json`; images under `data/images/training/image_2/`.
- Dataset inventory reported: 7,476 images, 95,460 annotations, eight categories (cyclist, pedestrian, rider, car, tram, truck, van, misc).
- `KINSLoader` in `src/datasets/kins_loader.py` indexes images by ID, annotations by image, and category names by ID; it also retrieves annotations by ID.
- Relevant fields: `i_segm`, `a_segm`, `i_bbox`, `a_bbox`, `i_area`, `a_area`, `oco_id`, `ico_id`. Visible geometry describes observable pixels; amodal geometry estimates the full object including hidden parts. Guard against zero amodal area.

### 3 - Target filtering

-   Implemented: Select moderately occluded cars with usable visible geometry.
-   Decision: Start with a controlled target class and suitable examples rather than all object classes.


- Use `sample_filter.py` to identify car targets with partial occlusion and sufficient observable geometry. The exact original filter cutoffs are not confirmed here.
- The initial goal is to isolate the effect of scene roles without mixing many object categories or severe target-matching failures. Selection bias must be acknowledged later.

### 4 - Visualization

-   Implemented: Visualize visible and amodal target regions and nearby objects.
-   Decision: Manually verify annotation interpretation before automated experiments.


- Inspect the original image alongside visible and amodal polygons and bounding boxes; check the hidden region as amodal minus visible mask.
- Verify that the annotation and image dimensions correspond, and that the foreground object is plausible visually. These checks establish a reference for later automated inference.

### 5 - Detector wrapper

-   Implemented: YOLO11n inference wrapper returning class, confidence and bbox.
-   Decision: Use a pretrained detector as a black box; no detector retraining required.


- Module: `src/detector/yolo_detector.py`; default weights `yolo11n.pt`.
- For each prediction return `class_id`, `class_name`, `confidence`, and `bbox` in xyxy coordinates. The same detector is used on original and perturbed images.
- The detector is not trained on the selected examples as part of this POC. Its internal activations are not required.

### 6 - Target matching

-   Implemented: Associate the KINS target with a YOLO detection using class and bbox IoU.
-   Decision: Use visible target bbox and minimum IoU of 0.30; retain the same target identity across perturbations through matching.


- Module: `src/detector/target_matcher.py`; convert KINS xywh boxes to xyxy before computing intersection over union.
- Select the highest-IoU same-class prediction meeting the threshold. IoU = intersection area / union area.
- A low threshold permits partial-occlusion cases but can admit weak associations. Record matching IoU for diagnosis rather than treating every accepted match as equally reliable.

### 7 - Scene roles

-   Implemented: Target, foreground occluder and local context masks.
-   Decision: Separate physical roles instead of treating every image region equally. Initially use KINS geometry; context is a local region excluding target and selected occluder.


- Module: `src/roles/scene_roles.py`; rasterize annotation polygons into image-sized binary masks.
- Target role: visible target pixels, not the invisible amodal region. Occluder role: visible pixels of the selected foreground instance. Context role: local window around the target (1.5 times amodal bbox) excluding both selected masks.
- Context may include other objects; it is not synonymous with pure background. This role definition is an explicit design choice.

### 8 - Occluder selection refinement

-   Implemented: Refine the KINS reference occluder using occlusion ordering and overlap between candidate visible mask and hidden target region.
-   Decision: Select the physical foreground object rather than merely any nearby object.


- Compute the hidden target region as amodal mask minus visible mask. Use annotation ordering and candidate visible overlap with this hidden region (at least 10 pixels in the reported implementation); select the candidate with maximum overlap.
- This produces the annotation-assisted reference occluder. It is not an inference mechanism suitable for an ordinary unannotated image.

### 9 - Perturbations

-   Implemented: Black masking and Gaussian blur for each role.
-   Decision: Use two interventions to examine sensitivity to different types of image alteration.


- For each role create separate altered copies of the original image. Black masking removes the original pixel content in that mask; Gaussian blur suppresses local detail while retaining coarse appearance.
- Preserve pixels outside the selected mask. Do not apply perturbations cumulatively. Exact blur kernel settings should be checked in code before reproducing the experiment.
- These interventions measure sensitivity to specific alterations, not an exact simulation of physically removing an object.

### 10 - Detection metrics

-   Implemented: Confidence change, bbox IoU against the original detection and survival.
-   Decision: Define confidence change as original minus perturbed confidence. Survival requires a same-class match above the IoU threshold; unmatched cases are not automatically assigned zero confidence.


- Delta confidence = original confidence - matched perturbed confidence. Positive values indicate a drop; negative values indicate an increase.
- Localization metric = IoU between the original detection bbox and the matched perturbed bbox, not IoU against KINS ground truth.
- If no eligible same-class match exists, record survival failure and missing numeric metrics. A failure can mean localization/class change or confidence falling below the detector threshold, not necessarily literal disappearance.

### 11 - Single-target experiment

-   Implemented: End-to-end test of three roles and two perturbations on one target.
-   Decision: Validate the workflow before scaling up.


- Workflow: load image and target, find original YOLO match, construct three masks, generate six independent altered images, rerun detector, match the target and compute metrics.
- Inspect original/altered images and output values before proceeding. This verifies integration rather than general performance.

### 12 - Structured results

-   Implemented: CSV output for experiment results.
-   Decision: Preserve per-target, role and perturbation records for paired comparisons.


- Keep target annotation ID, role, perturbation type, original/perturbed detection information and metric values identifiable in the CSV. These identifiers enable joins across later experiments.
- Keep missing values distinct from zero. Preserve raw per-target rows rather than only aggregate summaries.

### 13 - Batch experiment

-   Implemented: Run role perturbations across multiple targets.
-   Decision: Reuse the same workflow and metrics for consistent comparisons.


- Reuse a single detector and identical metric definitions across the batch. Record failures explicitly rather than silently dropping them.
- Each eligible target has six planned interventions (3 roles x 2 perturbations); aggregate only after per-target results are available.

### 14 - Manual validation

-   Implemented: Inspect target matches and reference occluders; exclude unreliable examples.
-   Decision: Prioritize reliable reference cases for the initial POC.


- Review original target detection alignment and whether the reference foreground object actually corresponds to the target's occlusion.
- Manual screening reduces ambiguous reference labels but makes the resulting sample selected rather than random. Exact exclusion log should be recovered if needed.

### 15 - Validated evaluation set

-   Implemented: Finalize 40 validated targets.
-   Decision: Reuse the same set across experiments for paired comparisons. This is a selected POC sample, not a representative independent test set.


- Freeze the 40-target set for subsequent random masking, synthetic occlusion, D-RISE, depth ordering and automatic role experiments.
- Six interventions per target produce 240 reference rows. Repeated targets from the same image may be statistically dependent.

### 16 - Aggregate role analysis

-   Implemented: Summarize 240 role/perturbation results.
-   Decision: Report survival alongside confidence and localization, since unmatched detections have missing numeric metrics.
-   Result: Target masking mean confidence drop 0.1309, survival 80%; context masking 0.0883, survival 97.5%; occluder masking 0.0026, survival 97.5%.


- Reported reference results (confidence means conditional on surviving matches):

| Role | Intervention | Survival | Mean delta confidence | Mean bbox IoU |
|---|---|---:|---:|---:|
| Target | Mask | 80% | 0.130902 | 0.819093 |
| Target | Blur | 85% | 0.031144 | 0.867379 |
| Occluder | Mask | 97.5% | 0.002586 | 0.872165 |
| Occluder | Blur | 95% | -0.011540 | 0.917830 |
| Context | Mask | 97.5% | 0.088250 | 0.802251 |
| Context | Blur | 100% | -0.018351 | 0.871438 |

- Interpret confidence and survival together. Context masking can substantially affect localization even when the detection survives. Negative mean changes are possible and should not be clipped.

- macOS re-baseline (with 23R): `run_batch`, `filter_validated_results` and `analyze_batch` were rerun on macOS. Same 40 targets and same reference occluders; 3/240 survival outcomes flipped; mean absolute delta-confidence difference 0.0029 (max 0.0224). The committed CSVs now hold the macOS values:

| Role | Intervention | Survival | Mean delta confidence | Mean bbox IoU |
|---|---|---:|---:|---:|
| Target | Mask | 80% | 0.131140 | 0.819629 |
| Target | Blur | 85% | 0.031926 | 0.868603 |
| Occluder | Mask | 97.5% | 0.003618 | 0.872787 |
| Occluder | Blur | 92.5% | -0.018855 | 0.937174 |
| Context | Mask | 92.5% | 0.077997 | 0.816288 |
| Context | Blur | 100% | -0.017604 | 0.870410 |

### 17 - Per-target analysis

-   Implemented: Inspect role effects individually.
-   Decision: Do not infer that every scene follows the aggregate ranking.


- Compare role effects within the same target, not just across aggregate groups. Examine cases where context or occluder effects differ from the typical target-dominant pattern.
- Preserve individual cases for qualitative figures; distinguish a scene-specific explanation from a dataset-wide average.

### 18 - Random masking baseline

-   Implemented: 10 random local masks per target (400 perturbations).
-   Decision: Compare semantic masking with arbitrary local masking.
-   Result: Random mean confidence drop 0.0515 and survival 88.75%, versus target masking 0.1309 and 80%.
-   Limitation: Random masks were not area-matched; this is an exploratory baseline, not a controlled proof of superiority.


- Generate ten random local rectangular black masks per target. Reported rectangle width and height fractions were 0.25, implying roughly 6.25% of the sampling-window area before clipping, not 25% area.
- Random median delta confidence 0.028558; mean bbox IoU 0.870856. Target masking exceeded random masking in 65.625% of reported numeric paired comparisons.
- Initial randomness was not fixed by a seed. A stronger future comparison should match pixel area and local sampling region, use fixed seeds and handle disappearance separately.

### 19 - Synthetic occlusion

-   Implemented: Increasing black rectangular target coverage at 10%, 30%, 50% and 70%.
-   Decision: Use controlled coverage levels to test detector degradation, not to simulate realistic occluders exactly.
-   Result: Survival decreased from 100% to 37.5%; mean confidence drop increased from 0.0276 to 0.2810.


- Apply controlled black rectangle coverage to the target bounding region; rerun the detector at each coverage level independently.

| Coverage | Survival | Mean delta confidence | Mean bbox IoU |
|---|---:|---:|---:|
| 10% | 100% | 0.027642 | 0.909399 |
| 30% | 85% | 0.085989 | 0.788917 |
| 50% | 62.5% | 0.172541 | 0.682662 |
| 70% | 37.5% | 0.280973 | 0.514114 |

- The monotonic aggregate degradation supports detector sensitivity to increasing coverage, but the percentages describe artificial bbox coverage rather than measured real-world occlusion ratios.

### 20 - D-RISE comparison

-   Implemented: Simplified D-RISE with 500 random masks; similarity uses same-class confidence multiplied by bbox IoU. Aggregate saliency within the target, occluder and context roles and compare role rankings with perturbation rankings.
-   Decision: D-RISE is a separate comparison baseline, not part of the proposed inference pipeline. Compare saliency-based evidence with intervention-based detector sensitivity, not raw scores as though they were equivalent.
-   Result: Target ranked first by D-RISE in 37/40 cases; positive rank correlation in 34/40; mean Spearman correlation 0.5; exact ranking agreement in 15/40.
-   Limitation: The simplified implementation needs verification against the original method for publication-level claims.


- For each random mask, rerun YOLO and weight the mask using target similarity (same-class confidence times IoU with the original target detection). Accumulate weighted masks to produce a saliency map.
- Aggregate the saliency map over the same three reference roles and compare the resulting ordering with role-mask intervention ordering. Exact saliency normalization should be verified in code.
- D-RISE top role: target 37/40, occluder 3/40, context 0/40. Median Spearman correlation 0.5. These comparisons concern relative ordering, not numerical equality of saliency and confidence drop.
- D-RISE asks where evidence supporting the detection is concentrated; the proposed method asks how the detection responds to altering a defined physical role. Disagreement does not prove either explanation wrong.

## Completed work (21-23)

### 21 - Monocular depth integration

-   Implemented: Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`), relative depth maps and median depth within visible instance masks.
-   Decision: Use predicted relative depth as a foreground/background cue rather than metric distance. Larger raw values indicate closer objects in the current model output convention.
-   Validation: All 40 selected KINS target/occluder pairs had the expected depth ordering.
-   Important distinction: This validates ordering on known pairs, not automatic occluder selection or general depth accuracy.


- Module: `src/depth/depth_estimator.py`; Hugging Face depth-estimation pipeline. Save depth maps for reuse across experiments, e.g. `results/depth_batch/target_<id>_depth.npy`.
- Align depth map to image dimensions; use median depth inside visible masks rather than sampling bbox centers or hidden pixels.
- Example target 68: target median 2.9129, occluder median 4.8625. The positive difference supports foreground ordering for this model convention.
- The 40/40 check uses already-known target/occluder pairs. It does not test whether depth alone can choose the correct object among multiple candidates.

### 22 - Automatic role inference with KINS geometry

-   Implemented: `src/roles/depth_role_inference.py`; infer occluders using candidate visible geometry, target amodal geometry and predicted depth.
-   Decision: Remove `oco_id` and `ico_id` from inference while retaining KINS geometry to isolate the usefulness of depth. Rank candidates using overlap and positive depth difference (threshold 0.05).
-   Validation: 38/40 correct (95%), two wrong, no missing predictions.
-   Downstream experiment: Run 240 role perturbations using inferred roles and compare with original KINS roles.
-   Result: For the 38 correctly inferred cases, downstream metrics matched exactly. Overall survival agreement was 100%; mean absolute confidence-change difference was 0.002454 across numeric paired rows.
-   Limitation: Still dependent on KINS masks and boxes; not yet ordinary-image inference.


- Candidate geometry: target amodal bbox, candidate visible bbox and visible mask; reject candidates with insufficient spatial overlap or depth advantage <= 0.05. Rank by overlap times depth difference.
- Wrong selections: target IDs 1873 and 4293. This stage isolates the effect of removing explicit occlusion-order annotations while retaining reliable geometry.
- Output: `results/batch_results_auto_roles.csv`, 240 rows. Of 240 paired records, 222 had numeric confidence values; median absolute difference was zero. All survival outcomes agreed.
- Automatic context-mask mean confidence drop 0.091990 vs reference 0.088250; automatic occluder-mask mean -0.000789 vs reference 0.002586. Target metrics remain identical because target geometry is unchanged.
- macOS re-baseline: `run_batch_auto_roles` rerun on macOS; same inferred occluders (38/40), 3/240 survival outcomes flipped versus the original-machine CSV.

### 23A - Instance segmentation

-   Implemented: `src/detector/yolo_segmenter.py` using `yolo11n-seg.pt`; return predicted masks, boxes, classes and confidence.
-   Decision: Keep YOLO11n as the detector being explained and use YOLO11n-seg as a separate geometry provider.


- Output each instance with `instance_id`, class, confidence, xyxy bbox and binary mask. Resize masks to original image size using nearest-neighbor interpolation in the reported wrapper.
- Verify Ultralytics mask padding/letterboxing alignment before final evaluation; naive resizing may misalign masks. This is a potential issue, not a confirmed failure.

### 23B - Predicted target association

-   Implemented: `src/detector/segmentation_matcher.py`; match known evaluation target to predicted segmentation instance.
-   Decision: Same-class bbox IoU matching with minimum 0.30. KINS identifies the evaluation target but does not supply its geometry to role inference after association.


- Example target 68 in image 006090 matched instance 0 (car), confidence 0.7907, bbox IoU 0.8912, mask area 6,120 pixels.
- Standalone deployment would instead start from a user-selected YOLO detection and associate it with a segmentation instance. That integration has not been established by the reported evaluation.

### 23C - Predicted role construction

-   Implemented: `src/roles/predicted_role_inference.py`; use predicted masks, boxes and depth to select foreground occluder and construct context.
-   Decision: No KINS amodal geometry or occlusion IDs during role inference. Use a local context window (scale 1.5) excluding target and occluder. Initially use visible-box overlap and positive depth advantage.


- Initially require candidate overlap relative to the visible target bbox >= 0.01 and candidate median depth advantage > 0.05. Score by overlap times depth difference.
- Target 68 initially selected a duplicate car prediction rather than the higher-confidence truck prediction of the same physical occluder. This motivated deduplication.

### 23D - Deduplication

-   Implemented: `src/detector/instance_deduplicator.py`; remove duplicate predicted instances.
-   Decision: Class-independent deduplication when bbox IoU >= 0.80 AND mask IoU >= 0.70; retain higher-confidence instance. Different class labels may represent the same physical object.


- Sort candidates by confidence, compare against already-kept instances, and record removed instance and duplicate-of identifiers with both IoUs.
- Example target 68: 10 predictions reduced to 9; instance 5 (car) removed as duplicate of instance 4 (truck), bbox IoU 0.9023, mask IoU 0.9135.
- Risk: distinct heavily overlapping objects may be merged. Both thresholds should be tested for sensitivity.

### 23E - Physical occluder validation

-   Implemented: Compare predicted occluder against KINS reference using bbox and mask IoU.
-   Decision: Count as correct if bbox IoU >= 0.50 OR mask IoU >= 0.50, regardless of class label. This is an operational evaluation criterion, not proof of exact mask agreement.


- Example target 68: predicted truck vs KINS van, bbox IoU 0.9852 and mask IoU 0.7857. Physical correspondence is strong despite label disagreement.
- Report both IoUs as continuous measures alongside the binary correctness label. A missing occluder is a separate outcome.

### 23F - Initial batch validation

-   Implemented: `src/experiments/validate_predicted_roles_batch.py` over 40 targets.
-   Result: 36 correct, two wrong, two no prediction; 90% overall and 94.74% conditional accuracy.
-   Decision: Investigate failure mechanisms before modifying inference.


- Initial mean target match IoU 0.8385; mean occluder bbox IoU 0.8911, median 0.9330; mean mask IoU 0.7415, median 0.7847.
- Initial failure IDs: 1873, 4042, 5605, 7543. Save validation rows for targeted diagnostics rather than changing the heuristic blindly.

### 23G - Failure analysis

-   Implemented: `src/experiments/analyze_predicted_role_failures.py`; inspect candidate geometry, depth, KINS IoU and ranking diagnostics.
-   Findings: 1873 had poor segmentation/localization; 4042 had weak target association and inconsistent depth; 5605 and 7543 had plausible true occluders excluded by strict spatial overlap.
-   Decision: Improve geometry rather than relax depth ordering or impose a same-class occluder constraint.


- 1873: selected candidate bbox IoU 0.4200 and mask IoU 0.0308 against reference; likely poor localization/segmentation.
- 4042: target match IoU 0.3558; best reference-like candidate had negative depth advantage and poor reference overlap. Cannot isolate a pure depth failure.
- 5605: plausible true candidate bbox IoU 0.7056, mask IoU 0.5107, depth advantage 4.8316, but zero direct target-box overlap.
- 7543: plausible true candidate bbox IoU 0.7127, mask IoU 0.6192, depth advantage 2.4301, also zero direct overlap.
- Save diagnostic candidate records and inspect rejected as well as accepted candidates.

### 23H - Expanded candidate region

-   Implemented: Expand target bbox for candidate selection (scale 1.35 in the initial refinement).
-   Decision: Visible target and occluder boxes need not overlap directly. Expansion alone did not resolve all failures.


- Expansion allows spatial adjacency around a partially visible target without requiring amodal prediction. Candidate overlap is measured relative to the expanded box.
- Include candidate confidence in ranking. The initial expansion experiment did not fix the four failure cases, motivating explicit distance-aware geometry.

### 23I - Distance-aware geometry and ranking

-   Implemented: Normalized bbox gap and proximity-aware ranking; accept candidates with sufficient expanded overlap OR sufficiently small normalized gap, while retaining positive depth advantage.
-   Decision: Rank using proximity x depth advantage x confidence. Allow occluders of any class.
-   Refinement: Gap threshold 0.35 initially excluded the true candidate for 5605 (gap 0.3561); changed to 0.36 and froze the rule after batch validation.
-   Important limitation: This threshold was tuned on the same 40 targets, so final accuracy is exploratory rather than held-out performance.


- Candidate diagnostics include normalized gap, expanded overlap, proximity score, candidate depth, depth difference, confidence, geometry-valid flag and final score.
- At gap threshold 0.35, target 7543 was fixed but 5605 still selected a person. At 0.36, the true candidate for 5605 became eligible and scored 2.5809; 7543 remained fixed.
- This diagnostic-driven threshold refinement is sometimes referred to as 23J. Exact normalized-gap and proximity formulas should be recovered from code rather than reconstructed from memory.

### 23 - Final validation

-   Result: 37/40 correct (92.5%), two wrong, one no prediction, zero target match failures; 37/39 correct among predictions (94.87%).
-   Geometry: Mean target match IoU 0.8408; median occluder bbox IoU 0.9317; median mask IoU 0.7836.
-   Fixed: 5605 and 7543. Remaining failures: 1873, 4042 and new regression 3501.
-   Decision: Stop tuning on these 40 examples. The wider candidate rule improved net accuracy but introduced a trade-off.
-   Status: Predicted role inference validated; downstream fully predicted perturbation experiment still pending.


- Final outcome table: correct 37, wrong 2, no prediction 1, target match failure 0. Overall denominator 40; conditional denominator 39.
- The two original geometry failures were corrected, but target 3501 became a new wrong selection. Net improvement was one correct case over the initial 36/40.
- The reported final batch is a validation of physical occluder selection, not yet a validation of downstream explanation agreement.

### 23R - Re-baseline on macOS

-   Result: Rerunning the frozen 23 pipeline on macOS (Apple Silicon, CPU inference, same pinned package versions) gives 35/40 correct, 4 wrong, 1 no prediction (87.5%; 89.74% when a prediction exists). Two consecutive runs were identical.
-   Cause: Depth maps match the original values to within 0.01% relative difference, with no ordering change; YOLO11n-seg outputs differ slightly from the original machine (confidence up to ~2%, instance count in 4/40 images). Targets 3312 and 5605 flip from correct to wrong; 5605 was the borderline gap case (0.3561 vs 0.36).
-   Decision: Steps 24 onward run on macOS against this baseline; `results/predicted_role_validation/predicted_role_validation.csv` now holds the macOS result. The 37/40 figure is the original-machine result. Report the drift as hardware sensitivity in 27.

## Completed work (24-30)

### 23S - Segmentation mask alignment fix

-   Bug: `YOLOSegmenter` resized the letterboxed model-resolution mask (224x640, padding included) directly to the image size, shifting and stretching every predicted mask.
-   Fix: request masks in original image coordinates (`retina_masks=True`) and drop the resize. Over all 40 targets, mean IoU between the predicted target mask and the KINS visible mask rises from 0.702 to 0.768; 36/40 improve.
-   Step 23 rerun (macOS): same occluder selections and outcomes as 23R (35 correct, 4 wrong, 1 no prediction); mean occluder mask IoU 0.7009 -> 0.8070, median 0.7851 -> 0.9209. Bbox-based quantities are unchanged.
-   This is a coordinate bug fix, not threshold tuning; the frozen inference rule is unchanged.

### 24 - Fully predicted perturbation explanation

-   Completed (macOS): `src/experiments/run_batch_predicted_roles.py` -> `results/batch_results_predicted_roles.csv`, 240 rows; 238 evaluated, 2 occluder slots unavailable (no occluder prediction, target 4042). Roles match the 23R validation run (asserted per target).
-   Result (means conditional on survival):

| Role | Intervention | Evaluated | Survival | Mean delta confidence | Median delta confidence | Mean bbox IoU |
|---|---|---:|---:|---:|---:|---:|
| Target | Mask | 40 | 77.5% | 0.183008 | 0.191974 | 0.830616 |
| Target | Blur | 40 | 92.5% | 0.031189 | 0.029030 | 0.871753 |
| Occluder | Mask | 39 | 94.87% | 0.017182 | 0.012347 | 0.837248 |
| Occluder | Blur | 39 | 94.87% | -0.006828 | -0.000591 | 0.896498 |
| Context | Mask | 40 | 97.5% | 0.091782 | 0.100342 | 0.768659 |
| Context | Blur | 40 | 95% | 0.007633 | 0.014375 | 0.852094 |

-   Note for 25: the 16 KINS-role results were produced on the original machine. YOLO11n original confidences on macOS differ by at most 0.0085 (mean 0.0020) per target, so a same-machine comparison may require rerunning the KINS-role batch on macOS.
-   Rerun after the 23S mask alignment fix (supersedes the table above): same 240 slots, 238 evaluated, same 2 unavailable.

| Role | Intervention | Evaluated | Survival | Mean delta confidence | Median delta confidence | Mean bbox IoU |
|---|---|---:|---:|---:|---:|---:|
| Target | Mask | 40 | 65% | 0.227211 | 0.254664 | 0.817778 |
| Target | Blur | 40 | 87.5% | 0.054182 | 0.028341 | 0.872051 |
| Occluder | Mask | 39 | 94.87% | -0.001596 | 0.003579 | 0.896950 |
| Occluder | Blur | 39 | 97.44% | -0.023647 | -0.011241 | 0.916885 |
| Context | Mask | 40 | 95% | 0.043378 | 0.025969 | 0.834966 |
| Context | Blur | 40 | 97.5% | -0.032322 | -0.010744 | 0.860935 |

-   With aligned masks the target effect is stronger and the context effect weaker: the misaligned target mask had covered part of the context and missed part of the car. The macOS KINS-role reference (16) is target mask 80% / 0.1311, context mask 92.5% / 0.0780.

The original plan follows.

-   Implement: Use YOLO11n-seg masks/boxes, deduplication, Depth Anything V2 and frozen distance-aware role inference. Apply mask and blur to each role, rerun YOLO11n and record confidence change, bbox IoU and survival.
-   Planned output: `results/batch_results_predicted_roles.csv`, up to 240 role/perturbation records (40 x 3 x 2).
-   Proposed decision: Keep the original detector, matching rules and perturbation settings consistent. Explicitly mark missing occluder predictions as unavailable rather than treating an empty-mask no-op as evidence of zero influence.
-   Goal: Validate the full predicted explanation workflow, not just occluder selection.


- Planned sequence: load each validated image; get original detector target; predict segmentation instances; deduplicate; associate target; load or compute aligned depth; infer occluder and context; generate six interventions; rerun detector and compute metrics.
- Suggested output fields: target ID, role, intervention, inference status, mask area, original confidence, perturbed confidence, delta confidence, bbox IoU, survival, missing reason. Keep 240 planned slots if practical, with unavailable slots explicitly flagged.
- If no occluder is predicted, target and context may still be evaluated if their definitions are valid; document that context exclusion differs. Do not interpret missing occluder intervention as survival success or zero effect.
- Acceptance checks: mask shapes match image, roles are constructed consistently, original image is unchanged, perturbations are independent, rows are unique, failures are accounted for, and a few successful and failed scenes are visually inspected.

### 25 - Predicted vs KINS explanation comparison

-   Completed (macOS): `src/experiments/compare_predicted_vs_kins_roles.py` -> `results/predicted_vs_kins_comparison/`. Compared step 24 against KINS roles (16) and depth-with-KINS-geometry roles (22), both rerun on macOS. 238 evaluated slots paired; 2 unavailable (4042 occluder).
-   Result vs KINS: survival agreement 92.0%; 209 numeric pairs, mean absolute delta-confidence difference 0.0752 (median 0.0433); mean absolute bbox IoU difference 0.0708. Results vs 22 are almost the same (0.0737 / 0.0401), so the gap comes from replacing KINS geometry, not from depth-based occluder choice (22 vs 16 was 0.0025).
-   Target mask has the lowest survival agreement (82.5%). Differences are similar for targets with a correct occluder (35) and the wrong ones (4), so the target and context masks, not occluder identity, drive most of the disagreement.
-   Role ranking (declared rule: rank by delta confidence, comparable only if all three roles survive in both sources): blur 32 comparable, top-role agreement 59.4%, exact order 40.6%, mean Spearman 0.53; mask 27 comparable, 55.6%, 37.0%, 0.43. Chance levels are 33% (top role) and 17% (exact order). Non-survival excludes 8 (blur) and 13 (mask) target/perturbation pairs, which removes many of the strongest-effect cases.
-   Mask alignment check (from 23A and 27): `YOLOSegmenter` resizes the letterboxed mask (224x640, padding included) directly to the image size. On 10 sampled targets, mean IoU with the KINS visible mask is 0.776 this way, against 0.845 using Ultralytics' correctly scaled polygons (`masks.xy`). This is a confirmed misalignment affecting 23-25 results; the fix and rerun are pending a decision.
-   Superseded: the mask alignment fix (23S) changes the step 23-25 results above; see 23S and the reruns of 24 and 25.
-   Rerun after the 23S fix (supersedes the figures above): vs KINS, survival agreement 92.0%; 206 numeric pairs, mean absolute delta-confidence difference 0.0655 (median 0.0323); mean absolute bbox IoU difference 0.0590. Vs 22: 0.0646 / 0.0314.
-   Target mask still agrees least on survival (80%), because predicted masks make the target disappear more often (65% vs 80% survival). Context differs most when the occluder is wrong (mean 0.182 vs 0.061 for correct), as expected, since the wrong occluder is excluded from context instead of the true one.
-   Role ranking vs KINS: blur 32 comparable, top-role agreement 81.3%, exact order 62.5%, mean Spearman 0.70 (median 1.0); mask 24 comparable, 62.5%, 33.3%, 0.48. Mask leaves 16 non-comparable pairs, mostly target-mask disappearances, so the mask ranking figures exclude the strongest-effect cases.

The original plan follows.

-   Implement: Pair results by target ID, role and perturbation. Measure absolute confidence and IoU differences, survival agreement and role ranking agreement.
-   Proposed decision: Report valid paired counts and missing cases; separate correct, wrong and missing occluder predictions. Predicted masks and context may differ even when the correct physical occluder is selected.
-   Goal: Determine how predicted geometry changes downstream explanations.


- Join on target annotation ID + role + perturbation. For numeric pairs compute absolute difference in delta confidence and absolute difference in bbox IoU; summarize mean, median and valid count. Compare survival only when both interventions were actually evaluated.
- Compare within-target role rankings separately for mask and blur, using a declared tie/missing-value rule. Consider Spearman and exact-order agreement where all three roles are comparable.
- Stratify by correct (37), wrong (2) and missing (1) occluder selection from the reported validation, subject to any pipeline changes. Inspect mask area and mask IoU as possible explanations for downstream differences.
- Compare both KINS reference and intermediate depth-with-KINS-geometry results to identify the effect of replacing geometry.

### 26 - Final aggregate analysis

-   Completed (macOS, aligned masks): `src/experiments/analyze_final_aggregate.py` -> `results/final_aggregate_analysis/`. Compares KINS roles (16), depth with KINS geometry (22) and fully predicted roles (24). Survival is over evaluated slots; confidence and IoU over surviving slots (denominators in `aggregate_by_source.csv`).
-   Aggregate, mask:

| Role | KINS survival | Predicted survival | KINS mean delta | Predicted mean delta |
|---|---:|---:|---:|---:|
| Target | 32/40 (80%) | 26/40 (65%) | 0.1311 | 0.2272 |
| Context | 37/40 (92.5%) | 38/40 (95%) | 0.0780 | 0.0434 |
| Occluder | 39/40 (97.5%) | 37/39 (94.9%) | 0.0036 | -0.0016 |

-   Aggregate, blur: target remains strongest (KINS 0.0319, predicted 0.0542). Occluder and context means are both negative in every source (blur tends to raise confidence slightly), and their order flips for predicted roles (-0.0236 vs -0.0323); a difference between two small negative means is not treated as a change in pattern.
-   Pattern: by mean drop, target > context > occluder persists for mask in all three sources. KINS and 22 are almost identical, so depth-based occluder choice does not change the findings.
-   Per target (declared rule: lost detection = strongest effect; several lost = tie), mask: target is top role in 23/40 (KINS) vs 33/40 (predicted); context 11 vs 2; occluder 5 vs 2. Blur: target 23 vs 24; context 6 vs 8; occluder 9 vs 6. Predicted top role matches KINS in 27/40 (mask) and 31/40 (blur) targets.
-   Disagreement: with predicted roles the mask explanation concentrates on the target and largely loses the context-dominant cases. Mask areas contribute (27B shows area is not the whole explanation): predicted context is about 75% of the KINS context area (median ratio 0.761), because the context window is built from the predicted visible box rather than the KINS amodal box; predicted target masks are similar at the median (1.05) but larger on average (1.46).
-   Conclusion on this sample: the fully predicted method supports the main finding that the target dominates and the occluder has little effect on average. It does not reproduce the strength of context effects or the per-target context-dominant cases. This is a consequence of the context definition, not only of prediction error.

The original plan follows.

-   Implement: Summarize predicted-role metrics and compare the main conclusions with earlier KINS-role experiments.
-   Proposed decision: Check whether target, context and occluder patterns persist; report disagreements rather than assume equivalence. Keep mask and blur results separate.
-   Goal: Establish whether the fully predicted method supports the same findings on this sample.


- Produce a six-row aggregate table analogous to 16 with sample counts, survival, mean/median delta confidence and bbox IoU. Report valid denominators per metric.
- Compare target/context/occluder patterns and individual exceptions. Correct occluder identity does not guarantee identical perturbation effects because predicted masks and context windows differ.
- A useful outcome is quantified agreement or disagreement; no predetermined numerical acceptance threshold has been established.

### 27 - Sensitivity and robustness

-   Started (macOS, aligned masks). Mask alignment (first priority) was fixed in 23S. Hardware sensitivity is recorded in 23R.
-   Frozen configuration (steps 23-26): target match IoU 0.30; dedup bbox IoU 0.80 AND mask IoU 0.70; min bbox overlap ratio 0.01; max normalized gap 0.36; min depth difference 0.05; candidate region scale 1.35; context scale 1.5; occluder correctness bbox IoU OR mask IoU >= 0.50 (evaluation only); blur kernel 31x31.

#### 27A - Role inference threshold sensitivity

-   `src/experiments/run_role_inference_sensitivity.py` -> `results/role_inference_sensitivity/`. One setting varied at a time around the frozen configuration; the frozen run reproduces the committed 23 statuses (asserted). Tuned on the same 40 targets, so this measures stability, not generalization.
-   Stable (35/40 across the tested range): candidate region scale 1.0-2.0, dedup bbox IoU 0.7-0.9, dedup mask IoU 0.6-0.8, min depth difference 0-0.25, min overlap ratio 0.01-0.10, target match IoU 0.2-0.3.
-   Normalized gap: no value gets every case right. 0.25 gives 36/40 (fixes 3501); 0.37-0.45 fix 5605 but break 4293 (35/40); 0.50 gives 34/40. On macOS the 0.36 point chosen in 23I is not the best value, which shows it was fitted to the original machine's outputs. It stays frozen; it is not re-tuned on this sample.
-   Depth threshold: harmless up to 0.25; 0.5 loses one case, 1.0 drops to 27/40 and 2.0 to 18/40 (mostly no prediction). The foreground cue is robust because typical depth advantages are well above the threshold.
-   Overlap ratio 0.0 drops to 25/40: without a minimum overlap, distant candidates pass the geometry check.
-   Target match IoU 0.4/0.5 loses 2/4 targets to association failure.
-   Evaluation threshold: at 0.3-0.4, 1873 and 3312 count as correct (37/40); at 0.7, 4581 becomes wrong (34/40). 3312 sits at bbox IoU 0.499 against 0.50, so one of the 23R hardware flips is an evaluation-threshold edge case rather than a clearly wrong occluder.

#### 27B - Context window scale sensitivity

-   `src/experiments/run_context_scale_sensitivity.py` -> `results/context_scale_sensitivity/`. Context role perturbed at scales 1.0, 1.25, 1.5, 2.0, 2.5 for KINS and predicted roles; the 1.5 rows reproduce the committed 16 and 24 context results (asserted).
-   Mask, mean delta confidence (KINS / predicted): 1.0: -0.032 / -0.050; 1.25: 0.043 / 0.005; 1.5: 0.078 / 0.043; 2.0: 0.030 / -0.011; 2.5: 0.008 / -0.025. Blur stays near zero or negative at every scale.
-   The context effect is not monotonic in window size and is largest at the frozen 1.5. At 1.0 and at 2.0 and above, masking context changes confidence by about zero or raises it. The claim that context materially influences detection therefore holds for the chosen window, not for context in general.
-   Correction to 26: area alone does not explain the weaker predicted context effect. Predicted context at 2.0 (median area 20,771 px) is larger than KINS context at 1.5 (12,446 px) but gives -0.011 vs 0.078. Window placement (centred on the predicted visible box vs the KINS amodal box) matters as well as size.

#### 27C - Held-out targets

-   `src/experiments/select_heldout_targets.py` -> `results/heldout/heldout_candidates.csv`, `heldout_review.csv`, review images in `results/heldout/review/` (not committed). Image-level hold-out: no image containing any of the 50 targets screened in 13. One target per image, seed 27.
-   50 occluded candidates (step 13 filter; KINS reference occluder exists; YOLO11n matches the target) and 20 unoccluded candidates (occlusion <= 0.02, same size limits, no KINS reference occluder; the correct output is no occluder).
-   `src/experiments/run_heldout_evaluation.py` runs the frozen 23 selection and the 24 perturbations (predicted and KINS roles) on targets marked Valid -> `heldout_role_validation.csv`, `heldout_perturbation_results.csv`, `heldout_perturbation_summary.csv`. Run once, on the Mac, with the frozen configuration; nothing was changed after seeing results.
-   Manual review (written criteria, since 14's were not recorded): Invalid if the KINS and YOLO boxes are on different objects, the target mask does not cover the visible car, the KINS occluder is not what hides the target (or an unannotated object/image edge hides most of it), or, for unoccluded cars, something is actually in front. Context was not a rejection reason. Result: 68 Valid (48 occluded, 20 unoccluded), 2 Invalid: 29576 (KINS occluder is the car two ahead, not the one hiding the target) and 41081 (YOLO's matched box, conf 0.26, IoU 0.37, covers half the target and half the car behind it; flagged by the reviewer, confirmed at full resolution with AI assistance).
-   Occluder selection (KINS reference, same correctness rule as 23):

| Group | Targets | Correct | Wrong | No prediction | Target match failed |
|---|---:|---:|---:|---:|---:|
| Occluded | 48 | 36 (75.0%) | 10 | 1 | 1 |
| Unoccluded | 20 | 17 no occluder | 2 false occluder | - | 1 |

-   Occluded: 75.0% overall and 78.3% (36/46) when a prediction exists, against 87.5% / 89.7% on the 40 development targets (Mac). The frozen rule loses about 12 points on new images, consistent with its thresholds having been fitted on the development set. 9 of the 10 wrong picks are another car, mostly with mask IoU 0 against the reference (a different vehicle, not a boundary disagreement); one is a bicycle. 16858 fails segmentation matching (target IoU 0.21 < 0.30).
-   Unoccluded: 17/20 correctly get no occluder (17/19 when the target is matched); 52962 and 38390 get a nearby car as a false occluder; 93288 is not matched by the segmenter.
-   Perturbation, occluded targets, mask (survival / mean delta confidence over surviving detections; KINS roles | predicted roles): target 70.8% / 0.182 | 68.1% / 0.205; context 83.3% / 0.065 | 93.6% / 0.116; occluder 97.9% / 0.028 | 95.7% / 0.011. Blur: target 0.100 | 0.073, context 0.034 | 0.007, occluder -0.010 | -0.004.
-   The development-set ordering target > context > occluder holds on held-out targets for both role sources and both perturbations. Context matters more on held-out targets than on the development set (KINS context mask survival 83% vs 92.5%). The 26 finding that predicted roles weaken the context effect does not replicate cleanly: predicted context loses fewer detections (94% vs 83%) but has a larger mean drop among survivors (0.116 vs 0.065), so the two sources are not directly comparable on this measure.
-   Unoccluded targets: masking the target removes the detection in 75% (KINS) / 84% (predicted) of cases; context masking has a median effect of about zero.

#### 27D - Area-matched, seeded random baseline

-   `src/experiments/run_area_matched_baseline.py` -> `results/area_matched_baseline/`. For each target, role source (KINS, predicted) and role, 10 random rectangles with the role mask's pixel area and bounding-box aspect ratio, centred uniformly in the step 18 window (1.5 x KINS amodal box), seed fixed per (target, role); black masking only. Realised area matches well (median ratio 0.997). Rule: lost detection = strongest effect; a role beats random when its effect exceeds the median of its draws. Wilcoxon signed-rank on numeric pairs (both survived).
-   Target: beats area-matched random in 26/40 (KINS) and 29/40 (predicted) targets. Mean delta confidence 0.131 vs 0.079 random (KINS, p = 0.050) and 0.227 vs 0.105 (predicted, p = 0.002). Survival is similar for KINS (80% vs 81% random) and lower for predicted (65% vs 78%). The step 18 conclusion (semantic target masking is stronger than random) survives area matching, more clearly for predicted target masks than for KINS masks.
-   Occluder and context: same-area random rectangles are far more damaging than the role regions themselves (random survival 33-64% vs role 93-98%; random mean delta 0.11-0.14). Confound: large random rectangles in the target window usually cover the target, while the occluder and context roles exclude it by construction. So this baseline shows the detector is insensitive to these regions compared with arbitrary nearby regions of the same size, not that they matter. A target-excluding random baseline would be needed to test whether context is special among non-target pixels.

#### 27E - D-RISE implementation check

-   Step 20 (`run_drise_batch.py`) deviates from D-RISE (Petsiuk et al., CVPR 2021) in: 8 x 8 grid instead of 16 x 16; no random mask shift; N = 500 instead of 5000; similarity IoU x confidence instead of IoU x class-probability cosine x objectness; only proposals with confidence >= 0.25. Correct as implemented: masking I x M, max over proposals, and ranking roles by mean saliency (min-max normalisation does not change the order).
-   `src/experiments/run_drise_faithful.py` -> `results/drise_faithful/` (maps cached, not committed). Paper settings: 16 x 16 grid, p = 0.5, bilinear upsampling with random shift, N = 5000, proposals >= 0.01, seed 27. YOLO11n gives only a label and one confidence (no class-probability vector or objectness), so two weights are computed from the same masks: "paper" = max IoU x [same class]; "confidence" = max IoU x [same class] x confidence.
-   Compared with KINS-role mask perturbation (step 20 rule, lost = original confidence; Mac re-baseline of 16):

| Variant | Target top | Occluder top | Positive Spearman | Mean / median Spearman | Exact order | Top-role agreement |
|---|---:|---:|---:|---:|---:|---:|
| Simplified (step 20) | 37 | 3 | 32 | 0.46 / 0.5 | 15 | 26 |
| Paper | 37 | 3 | 32 | 0.45 / 0.5 | 14 | 26 |
| Confidence | 37 | 3 | 32 | 0.41 / 0.5 | 12 | 26 |

-   The same three targets (1873, 4042, 4293) have the occluder on top in every variant. The paper variant gives the same role order as the simplified one in 31/40 targets. The step 20 conclusions hold under the faithful implementation: D-RISE puts the target first in 37/40, and agreement with perturbation is moderate (median Spearman 0.5). The step 20 figures of 34/40 positive and mean 0.5 become 32/40 and 0.46 against the Mac re-baseline perturbation CSV; the D-RISE maps themselves were not rerun.

The original plan follows.

-   Planned checks: Target matching IoU, normalized gap, dedup thresholds and physical-occluder correctness thresholds. If feasible, use a held-out image-level sample, including non-occluded cases, and an area-matched seeded random baseline.
-   Proposed decision: Separate tuning from evaluation; report sensitivity rather than choose thresholds solely to maximize the existing 40-case result. Verify mask alignment with original image coordinates and check D-RISE implementation details.
-   Goal: Assess stability and generalization. Scope depends on time and available data.


- Proposed priority: verify mask alignment first; freeze configuration; evaluate a separate image-level holdout if feasible; then run limited threshold sensitivity.
- Test how candidate gap, depth threshold, target matching and deduplication affect correct/wrong/missing outcomes and downstream metrics. Vary one setting at a time or document a small grid.
- Consider an area-matched random baseline, fixed seeds, non-occluded targets and additional classes. These are proposed extensions, not completed work.
- Avoid selecting the best holdout result after repeated tuning. If time prevents independent evaluation, state that limitation explicitly.

### 28 - Final figures and tables

-   Prepare: Pipeline diagram, role masks, depth maps, perturbation examples, role metrics, synthetic occlusion curves, D-RISE ranking comparison and predicted-vs-KINS results.
-   Proposed decision: Include successful and failed examples, denominators and missing-result handling. Clearly distinguish completed results from planned outputs.


- Suggested figure sequence: reference vs predicted pipeline; example role overlays and relative depth; six perturbation examples; aggregate role effects; synthetic coverage curves; D-RISE saliency/ranking; predicted vs reference paired differences; failure examples.
- Suggested tables: dataset/sample selection, model and threshold configuration, role inference accuracy, six intervention metrics, paired agreement and robustness.
- Use consistent role colors, units, legends and denominators. Mark missing observations and avoid charts that imply unmatched confidence values were zero.

#### 28 - Implemented

-   `src/experiments/make_final_figures.py` builds every chart and table from the committed CSVs (no model runs) -> `results/final_figures/` (PNG 200 dpi + vector PDF, committed) and `results/final_tables/` (`tables.md` plus one CSV per table).
-   `src/experiments/make_example_figures.py` builds the image figures (runs YOLO11n / YOLO11n-seg on the Mac; depth and D-RISE maps from the 16, 27C and 27E caches).
-   Charts: role survival and mean confidence drop for five role sources (dev KINS, dev depth + KINS geometry, dev predicted, held-out KINS, held-out predicted), synthetic occlusion curves, occluder selection outcomes (dev and held-out), context window scale, threshold sensitivity, predicted-minus-KINS paired differences.
-   Image figures: KINS vs predicted roles with relative depth (68, 148); the six interventions on 68; failures (36732 wrong occluder, 52962 false occluder, 4042, 93288 target not segmented); paper-faithful D-RISE maps with role outlines (68, and 4293 where D-RISE ranks the occluder first).
-   Tables: sample selection, frozen configuration, occluder selection accuracy, role intervention metrics, predicted vs KINS agreement and ranking, robustness (27A-E).
-   Conventions: one colour per role in every figure (target blue, occluder orange, context green; validated colour-blind-safe), denominators on every panel, confidence drops labelled as means over surviving detections, unavailable slots excluded rather than plotted as zero, failures shown alongside successes.
-   Step 17 rerun on the Mac so all figures share one baseline: 0/160 survival changes, mean absolute confidence-change difference 0.003.
-   Finding while drawing failures: in 4042 the segmenter's matched "target" is the KINS occluder (mask IoU 0.91 with the occluder, 0.04 with the 1,996-pixel visible target; bbox IoU 0.356 passes the 0.30 match threshold). The "no occluder" outcome is a target association failure, which pins down the 23G explanation. The step 24 predicted-role rows for 4042 therefore perturb the occluder as if it were the target.
-   Outstanding: pipeline diagram (better drawn by hand than generated).

### 29 - Final interpretation

-   Planned: Interpret the results against the research questions and discuss failure mechanisms and limitations.
-   Proposed decision: Frame the contribution as semantic role-aware, depth-informed black-box explanation. Do not claim causal proof, universal occluder importance or superiority over D-RISE based only on ranking disagreement.


- Address three questions: do physical roles have different intervention effects; does increasing occlusion degrade detection; can predicted depth and geometry recover useful role explanations without reference geometry?
- Explain D-RISE as a complementary baseline, not a component of the proposed pipeline. Discuss saliency vs intervention sensitivity without equating their scores.
- Separate evidence already observed from conclusions contingent on 24-26. Discuss selected sample, threshold tuning, relative depth ambiguity, segmentation error and perturbation artifacts.

#### 29 - Implemented

-   `FYP_interpretation.md`: answers to the three research questions with figures and table references, D-RISE as a complementary baseline, failure mechanisms, limitations, a claim-evidence map and future work.
-   RQ1: target > context > occluder holds across role sources, perturbations, and dev and held-out targets; the context claim is limited to the 1.5 window; the occluder has little average effect.
-   RQ2: synthetic occlusion degrades survival monotonically (100% -> 37.5% from 10% to 70%).
-   RQ3: partly. Fully predicted occluder inference reaches 75% on held-out targets (87.5% dev), 17/20 correct no-occluder; the ordering is preserved but per-target context effects are not.
-   Corrected two overstated findings in notes.md (context in general; annotations not required).
-   Open issue: masked occluded targets survive far more often than masked unoccluded ones (71% vs 25% held-out). This is unexplained (silhouette, context/occluder or matching rule) and is listed as a limitation and future work.

### 30 - Thesis/report integration

-   Planned: Document methodology, experimental setup, results, discussion, limitations, future work and conclusion. Preserve reproducible configurations and experiment outputs.
-   Proposed decision: Distinguish the annotation-assisted experiments from fully predicted inference. Ordinary-image target selection from detector outputs remains an integration task if a standalone demo is required.


- Methodology: formalize role definitions, depth convention, candidate eligibility/ranking, perturbation functions and target matching. Include pseudocode and frozen parameters verified from repository.
- Experiments: document reference, random, synthetic, D-RISE, depth-only ordering, annotation-assisted automatic roles and fully predicted roles. Preserve CSVs and model versions.
- Optional standalone demo: ordinary image -> YOLO detection selection -> segmentation association -> depth/role inference -> perturbation results and role overlays. This is a proposed integration task, not a completed feature.
- Final deliverables: reproducible repository, configuration/dependency record, figures, tables, thesis and limitations. Do not describe planned outputs as completed.

#### 30 - Implemented

-   `README.md`: setup, data layout, model downloads, the order to run the scripts in to rebuild every result, hardware note and scope.
-   `FYP_methodology.md`: role definitions for all three sources, pseudocode for fully predicted role inference, perturbations, target matching and survival, the experiment list with n, the frozen configuration with source files, environment, and the annotation-assisted vs fully predicted distinction. Written from the code, not from memory.
-   The end sections of this file (main findings, methodological changes, limitations) were rewritten to match steps 23-29. They previously reported the pre-held-out 92.5% and said no independent estimate existed.
-   Not implemented: standalone demo (detector-selected targets on arbitrary images); the pipeline diagram is to be drawn by hand.

## Main findings (final)

-   Role effects differ: target > context > occluder for mask and blur, for KINS, depth + KINS geometry and fully predicted roles, on development and held-out targets. The occluder has little average effect.
-   Target masking beats an area-matched seeded random baseline (26/40 KINS, p = 0.050; 29/40 predicted, p = 0.002). Occluder and context comparisons with this baseline are confounded by target overlap.
-   The context effect holds for the 1.5 x window and is about zero or negative at 1.0 and at 2.0 and above.
-   Increasing synthetic coverage degrades survival (100% -> 37.5%), confidence and localisation monotonically.
-   Predicted depth recovers occlusion order for 40/40 validated pairs; with KINS geometry, automatic occluder selection reaches 38/40.
-   Fully predicted occluder inference: 35/40 on the development set (Mac), **36/48 (75%) on held-out targets**, and 17/20 correct no-occluder decisions on unoccluded cars.
-   Predicted-role explanations agree with KINS-role explanations on survival in 92% of slots and preserve the ordering, but not the per-target context effects.
-   D-RISE ranks the target first in 37/40 targets, with median Spearman 0.5 against perturbation rankings; this holds with the paper's settings (27E). The two methods are complementary.

## Important methodological changes

-   KINS-defined roles -\> predicted depth with KINS geometry -\> predicted masks, boxes and depth.
-   Explicit occlusion IDs -\> relative depth ordering.
-   Strict visible-box overlap -\> expanded neighbourhood and normalised spatial gap.
-   Geometry/depth ranking -\> proximity, depth advantage and confidence ranking.
-   Class-independent deduplication and physical-object evaluation instead of requiring identical occluder labels.
-   Separate saliency comparison (D-RISE) from the proposed intervention pipeline.
-   Freeze inference after exploratory refinement; no tuning after the Mac re-baseline, the mask fix or the held-out results.
-   Mac CPU re-baseline of all results (23R); segmentation mask alignment fix (23S); held-out evaluation (27C); area-matched seeded baseline (27D); paper-faithful D-RISE check (27E).

## Key limitations to retain

-   Development targets were manually selected and used for tuning; the held-out set is the generalisation estimate but is also manually screened. One dataset, one class (car), one detector.
-   KINS still identifies evaluation targets and provides reference occluders; detector-selected targets on arbitrary images are not implemented.
-   Perturbations are out-of-distribution edits; black masks keep the object's silhouette. Masked occluded targets survive far more often than masked unoccluded ones (71% vs 25% held-out), which is unexplained.
-   Confidence means exclude lost detections; survival is always reported alongside them.
-   Relative depth has no metric scale; segmentation and target association can fail (4042).
-   Results differ slightly between GPU and CPU; all reported numbers are Mac CPU re-baselines.
-   The POC measures detector sensitivity to interventions, not causal attribution or explanation correctness in an absolute sense.
