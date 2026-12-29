# DORP-XAI POC - Methodology and Experimental Setup (step 30)

Draft source text for the thesis methodology and experiments chapters. It describes what the committed code does, checked against `src/`, and names the file behind each definition.

## 1. Overview

The explained model is a fixed, black-box 2D detector, YOLO11n. For a chosen detection of a car *t* in image *I*, the method:

1. builds three binary pixel masks, the **roles**: target *T*, foreground occluder *O* and local context *C*
2. applies a perturbation (black mask or Gaussian blur) to one role at a time
3. re-runs the detector and records whether *t* is still detected and how its confidence and box change

Roles are built in three ways, which progressively remove dependence on annotations:

| Role source | Target geometry | Occluder choice | Used in |
|---|---|---|---|
| KINS reference | KINS visible mask | KINS occlusion order (`oco_id`, `ico_id`) | 16 |
| Depth + KINS geometry | KINS visible mask | monocular depth among KINS instances | 22 |
| Fully predicted | YOLO11n-seg mask | monocular depth + geometry among YOLO11n-seg instances | 23, 24, 27C |

In every source, KINS is used only to choose which car to explain and, for evaluation, as the reference occluder.

## 2. Data and target selection

- **Dataset.** KINS amodal annotations on KITTI (`update_train_2020.json`): 7,476 annotated images, 95,460 instances, 8 categories. Each instance has a visible mask and box (`i_segm`, `i_bbox`), an amodal mask and box (`a_segm`, `a_bbox`), an occlusion group `oco_id` and a depth order `ico_id` (lower = nearer).
- **Occlusion ratio.** occ(t) = 1 - area_visible / area_amodal (`kins_loader.py`).
- **Eligible targets** (`sample_filter.find_suitable_targets`):
  - class car
  - 0.20 <= occ <= 0.60
  - amodal box width >= 100 px, height >= 60 px, area >= 6,000 px^2
  - taken in annotation order
- **Development set.**
  - The first 50 eligible targets.
  - 42 are matched by YOLO11n (Section 3).
  - After manual review (step 14: correct target match, reference occluder actually hides the target), 4492 and 7367 are removed, leaving **40**.
  - All thresholds below were set on these 40.
- **Held-out set** (`select_heldout_targets.py`).
  - Images containing none of the 50 development candidates, one target per image, seed 27.
  - 50 occluded targets (same filter, a KINS occluder exists, matched by YOLO11n).
  - 20 unoccluded targets (occ <= 0.02, no KINS occluder, same size limits, matched).
  - Manual review used written criteria (`notes.md`, 27C), leaving **48 occluded + 20 unoccluded**.
  - Run once with the frozen configuration.

## 3. Detector, target matching and survival

- **Detector.** YOLO11n (`yolo11n.pt`, Ultralytics 8.4.163, default confidence threshold 0.25 and NMS). Each detection is (class, confidence, box).
- **Target matching** (`target_matcher.match_target`).
  - Among detections of the target's class, take the one with the highest box IoU with the KINS visible box `i_bbox`.
  - It matches if IoU >= 0.30.
  - The matched detection d0 is the detection being explained.
- **After perturbation** (`detection_metrics.py`), the same matching gives d':
  - survived = (d' exists)
  - confidence drop Δc = conf(d0) - conf(d') (positive = confidence fell)
  - bbox IoU = IoU(box(d0), box(d'))
  - If the target is not matched, Δc and IoU are undefined, not zero.

## 4. Role definitions

### 4.1 KINS reference roles (`scene_roles.build_scene_roles`)

- **T** = the target's KINS visible mask.
- **O** = the visible mask of the KINS instance that:
  - shares the target's `oco_id` and has a smaller `ico_id` (in front), and
  - covers the most pixels of the target's hidden region (amodal mask AND NOT visible mask), at least 10 px.
  - Ties go to the larger `ico_id`. If there is no such instance, O is empty.
- **C** = the axis-aligned window of 1.5 x the target's *amodal* box, with the same centre and clipped to the image, minus T and minus O.

### 4.2 Depth + KINS geometry roles (`depth_role_inference.infer_scene_roles_from_depth`)

- Depth source: as in 4.3.
- For each other KINS instance *k*:
  - overlap(k) = area(amodal box(t) ∩ visible box(k)) / area(amodal box(t))
  - Δd(k) = median depth over its visible mask - median depth over T
- *k* is a candidate if overlap >= 0.01 and Δd > 0.05.
- O is the candidate maximising overlap x Δd.
- T and C are as in 4.1. `oco_id` and `ico_id` are not used.

### 4.3 Fully predicted roles (`predicted_role_inference.infer_roles_from_predicted_instances`)

Inputs:
- YOLO11n-seg instances with `retina_masks=True`, so masks are in original image coordinates.
- A Depth Anything V2 Small relative depth map *D*, resized to the image with bicubic interpolation.
- *D* is the model's raw output, in which **larger = closer**.

```
instances <- deduplicate(YOLO11n-seg(I))            # class-agnostic: drop the lower-confidence instance
                                                    # when bbox IoU >= 0.80 AND mask IoU >= 0.70
s_t <- argmax over instances of class(t) of IoU(box(s), KINS i_bbox(t)); require IoU >= 0.30
T   <- mask(s_t);  B_t <- box(s_t);  d_t <- median(D[T])
B_x <- B_t scaled by 1.35 about its centre (clipped)

for each other instance s with a mask:
    overlap  <- area(B_x ∩ box(s)) / area(B_x)
    gap      <- min Euclidean distance between B_t and box(s) / diagonal(B_t)   # 0 if touching
    if overlap < 0.01 and gap > 0.36: reject                                    # geometry
    Δd       <- median(D[mask(s)]) - d_t
    if Δd <= 0.05: reject                                                       # must be closer
    proximity <- max( min(1, overlap / 0.01), 1 / (1 + gap) )
    score(s)  <- proximity x Δd x conf(s)

O <- mask of the highest-scoring candidate, or empty if none
C <- window of 1.5 x B_t (centred, clipped) minus T minus O
```

- The occluder may be of any class. Requiring the target's class would miss real occluders such as trucks, vans and pedestrians.
- **Two differences from 4.1 matter for the results.**
  - T is the segmenter's mask, not the KINS mask.
  - The context window is centred on the predicted *visible* box, not the KINS *amodal* box, so it is smaller and shifted (27B).
- **Occluder correctness** (evaluation only):
  - correct if bbox IoU >= 0.50 OR mask IoU >= 0.50 against the KINS reference occluder's visible geometry
  - for unoccluded targets, correct = no occluder predicted
  - Outcomes: correct, wrong, no prediction, target not segmented (s_t not found), false occluder.

## 5. Perturbations (`perturbation/perturb.py`)

Each perturbation replaces only the pixels inside one role mask M. All other pixels stay unchanged, and roles are never combined.

- **Mask:** I'(p) = 0 (black) for p in M.
- **Blur:** I'(p) = (G * I)(p) for p in M, where G is a 31 x 31 Gaussian (OpenCV, sigma derived from the kernel size).

Each target has 6 interventions (3 roles x 2 perturbations), or 240 slots for 40 targets. If a role is unavailable (for example, no predicted occluder), the slot is recorded as unavailable and never counted as zero effect.

## 6. Experiments

| Step | Experiment | Setup | n |
|---|---|---|---|
| 16 | Role perturbation, KINS roles | Section 4.1 + Section 5 | 40 targets, 240 slots |
| 17 | Synthetic occlusion | Black vertical strip from the left edge of the amodal box, covering 10/30/50/70% of its width at full height | 40 x 4 |
| 18 | Random baseline | 10 random rectangles per target (1/4 x 1/4 of the 1.5 x amodal window), black, unseeded | 400 |
| 20 | D-RISE (simplified) | 500 masks, 8 x 8 grid, p = 0.5, no shift, seed 42; weight = max IoU x confidence over same-class proposals with conf >= 0.25 | 40 |
| 21 | Depth order | Median depth of KINS target vs reference occluder | 40 pairs |
| 22 | Depth + KINS geometry roles | Section 4.2, then Section 5 | 40 |
| 23 | Fully predicted occluder selection | Section 4.3 | 40 |
| 24 | Fully predicted role perturbation | Section 4.3 + Section 5 | 240 slots (2 unavailable) |
| 25-26 | Predicted vs KINS comparison | Paired by target / role / perturbation; survival agreement, absolute Δc difference, role ranking (only when all three roles survive in both) | 40 |
| 27A | Threshold sensitivity | One parameter varied at a time around the frozen values | 40 per setting |
| 27B | Context window scale | 1.0, 1.25, 1.5, 2.0, 2.5 | 40 per scale |
| 27C | Held-out evaluation | Frozen Section 4.3, plus Section 5 with KINS and predicted roles | 48 + 20 |
| 27D | Area-matched random baseline | 10 seeded rectangles per role with the role's pixel area and box aspect, centred uniformly in the 1.5 x amodal window; black | 40 x 3 roles x 2 sources |
| 27E | D-RISE (paper settings) | 5,000 masks, 16 x 16 grid, p = 0.5, bilinear upsampling with random shift, proposals >= 0.01, seed 27; weight = max IoU x [same class] (and x confidence) | 40 |

**Role ranking.** Roles are ranked by Δc. A lost detection counts as the strongest effect (steps 20, 26, 27D) or makes the target non-comparable (step 25), as stated in each step.

**D-RISE role saliency.** The mean saliency over each KINS role mask, compared with the perturbation ranking by Spearman correlation, exact order and top role.

**Statistics.** Survival rates and means/medians of Δc over surviving detections, with n shown. In 27D, a Wilcoxon signed-rank test compares role vs median random effect over targets where both survived.

## 7. Frozen configuration

| Setting | Value | Where |
|---|---|---|
| Target match IoU (detector, segmenter) | 0.30 | `target_matcher.py`, `segmentation_matcher.py` |
| Instance deduplication | bbox IoU >= 0.80 AND mask IoU >= 0.70 | `instance_deduplicator.py` |
| Candidate region scale | 1.35 | `predicted_role_inference.py` |
| Min overlap ratio | 0.01 | `predicted_role_inference.py` |
| Max normalised gap | 0.36 | `predicted_role_inference.py` |
| Min depth difference (raw relative depth) | 0.05 | `predicted_role_inference.py` |
| Context scale | 1.5 | `scene_roles.py`, `predicted_role_inference.py` |
| Blur kernel | 31 x 31 Gaussian | `perturb.py` |
| Occluder correctness (evaluation) | bbox or mask IoU >= 0.50 | `run_heldout_evaluation.py` |

The configuration was frozen after the step 23 refinement on the development set. It was not changed after the Mac re-baseline (23R), the mask alignment fix (23S) or the held-out results (27C).

## 8. Models and environment

- **YOLO11n and YOLO11n-seg:** Ultralytics 8.4.163 COCO weights.
- **Depth Anything V2 Small:** `depth-anything/Depth-Anything-V2-Small-hf` through the transformers 5.27.1 `depth-estimation` pipeline.
- **Environment:** Python 3.14.7, torch 2.14.0 and macOS CPU inference for all reported results. The original development used an NVIDIA GPU, and results differ slightly between the two (23R). All numbers in the thesis are the Mac re-baselines.
- **Committed per-step results:** every CSV is in `results/`. Run order: `README.md`.

## 9. Annotation-assisted vs fully predicted

This distinction must stay explicit in the thesis.

**Annotation-assisted (steps 16-22).** These use KINS for target geometry and, in step 16, for occluder choice. They show what the explanation looks like with reference roles. They do not show that the roles can be inferred.

**Fully predicted (steps 23, 24 and 27C predicted rows).** These use KINS only:
- to choose which car to explain (KINS visible box -> detection / segmentation match)
- to evaluate occluder correctness

The pipeline would need detector-based target selection to run on arbitrary images. That integration (a standalone demo) is not implemented.
