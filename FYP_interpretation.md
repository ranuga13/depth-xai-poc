# DORP-XAI POC - Final Interpretation (step 29)

Interpretation of steps 1-28 against the research questions. All numbers are from the committed results, run on the Mac (CPU) baseline. Figures and tables are in `results/final_figures/` and `results/final_tables/tables.md`.

**Development set**: 40 manually validated, partly occluded KINS cars. Every threshold was set on these 40, so results on them are optimistic.

**Held-out set**: 48 occluded and 20 unoccluded cars from images that contain none of the development targets. They were reviewed manually before evaluation and run once with the frozen configuration. These are the unbiased estimates.

## Contribution

The POC shows a semantic-role-aware, depth-informed, black-box explanation of a 2D detector. It splits a detection's surroundings into three physical roles:
- the target's visible pixels
- the foreground object hiding it
- the nearby context

It then measures how the detector responds when each role is masked or blurred. The roles can come from annotations or be inferred entirely from predicted segmentation and monocular depth, without KINS occlusion labels at inference time.

This is an intervention-sensitivity explanation. It is not proof of causal mechanism inside the network, and it is not a replacement for or improvement on saliency methods such as D-RISE.

## RQ1 - Do physical roles have different intervention effects?

**Answer: yes. The ordering is target > context > occluder, and the occluder has little effect on average.**

| Evidence | Development (KINS roles) | Held-out (KINS roles) | Held-out (predicted roles) |
|---|---|---|---|
| Target mask: survival / mean drop | 80% / 0.131 | 71% / 0.182 | 68% / 0.205 |
| Context mask | 92.5% / 0.078 | 83% / 0.065 | 94% / 0.116 |
| Occluder mask | 97.5% / 0.004 | 98% / 0.028 | 96% / 0.011 |

Mean drop is the mean confidence drop over surviving detections. Figures: `fig_role_survival`, `fig_role_confidence_drop`; table: intervention metrics.

- The ordering holds:
  - for mask and for blur
  - for KINS, depth + KINS geometry and fully predicted roles
  - on the development and held-out sets
- **Per target, the target is not always the strongest role.** Under KINS-role masking it is strongest in 23/40 development targets, and context is strongest in 11/40 (step 26). Context can dominate individual detections.
- **The target result survives an area-matched control.** Masking the target beats a same-area random patch in 26/40 (KINS, p = 0.050) and 29/40 (predicted, p = 0.002) targets (27D).
- **The occluder and context results are weaker than they look.**
  - Same-area random patches are more damaging than either role (27D). This is because a random patch in the target window usually covers the target, while these roles exclude it by construction. The baseline therefore cannot show that context is special among non-target pixels.
  - The context effect depends on the window. At the frozen 1.5 x target box the mean drop is 0.078 (KINS). It is negative or about zero at 1.0, and smaller at 2.0 and 2.5 (27B, `fig_context_scale`).

**Supported claim:** the detector's confidence is most sensitive to the target's visible pixels, and sensitive to a local context window of about 1.5 x the target box. On average it is barely sensitive to the foreground occluder.

**Not supported:** that context matters in general (only for the chosen window), or that occluders are important.

## RQ2 - Does increasing occlusion degrade detection?

**Answer: yes, monotonically** (step 17, `fig_synthetic_occlusion`).

| Synthetic occlusion of the target | 10% | 30% | 50% | 70% |
|---|---|---|---|---|
| Detection survival | 100% | 85% | 62.5% | 37.5% |
| Mean confidence drop (survivors) | 0.027 | 0.086 | 0.176 | 0.281 |
| Mean bbox IoU vs original (survivors) | 0.91 | 0.79 | 0.69 | 0.51 |

- The occluder is a black rectangle over the target, applied to the same 40 targets. This is a controlled dose-response test, not a simulation of real occluders.
- Survivor-only means understate degradation at high occlusion, because the weakest detections drop out first.

## RQ3 - Can predicted depth and geometry recover useful role explanations without reference geometry?

**Answer: partly.** Predicted roles reproduce the main finding, but occluder selection is imperfect and context effects are not reproduced faithfully.

### Occluder selection (`fig_occluder_selection`, table: occluder selection accuracy)

| Setting | Correct |
|---|---|
| Depth order alone, validated pairs (21) | 40/40 |
| Depth + KINS geometry, dev (22) | 38/40 (95%) |
| Fully predicted, dev (23) | 35/40 (87.5%); 35/39 when a prediction exists |
| Fully predicted, held-out occluded | **36/48 (75%)**; 36/46 (78%) when a prediction exists |
| Fully predicted, held-out unoccluded (correctly no occluder) | **17/20** (2 false occluders, 1 target not segmented) |

- **Accuracy drops about 12 points on new images.** This is the expected cost of setting thresholds on the development set. The held-out figure is the one to report.
- **Depth is not the main source of error.**
  - Depth ordering is correct for every validated pair.
  - Replacing KINS occlusion order with depth loses only 2/40.
  - Most errors appear when KINS geometry is replaced by predicted masks and candidate selection.

### Explanations from predicted roles (25, 26, 27C; `fig_predicted_vs_kins_paired`)

- Survival agrees with KINS-role results in 92% of paired slots.
- Rankings agree:
  - top role: 81% (blur) and 62.5% (mask)
  - full order: 62.5% and 33%
  - chance: 33% for top role, 17% for full order
- **Predicted target masks have a stronger effect** (development mask drop 0.227 vs 0.131), and the target becomes the top role for 33/40 targets instead of 23/40.
- **Context differs most, and not consistently.**
  - On the development set, predicted context is weaker (0.043 vs 0.078). Context is the top role for only 2/40 targets, against 11/40 with KINS roles.
  - On held-out targets, predicted context loses fewer detections (94% vs 83% survival) but has a larger drop among survivors (0.116 vs 0.065).
  - The window is placed from the predicted visible box rather than the KINS amodal box. This changes both its size and position (26, 27B).

**Supported claim:** a fully predicted pipeline (segmentation + monocular depth) can infer occluders with useful but imperfect accuracy (75% on new images) and preserves the target > context > occluder ordering.

**Not supported:**
- that ground-truth occlusion annotations are unnecessary in general
- that predicted roles reproduce per-target context explanations

## D-RISE as a complementary baseline

- D-RISE was rerun with the original paper's settings (27E): 16 x 16 grid, random shifts, 5,000 masks, and every proposal kept down to confidence 0.01.
- It ranks the target as most salient in 37/40 targets, with a median Spearman correlation of 0.5 against perturbation rankings. The step 20 simplified version gives the same conclusions.
- **The two methods measure different things.**
  - D-RISE measures which pixels preserve the detection when kept.
  - Role perturbation measures what changes when a physical region is removed.
  - Moderate agreement is expected. Disagreement does not show that either method is wrong.
- D-RISE ranks the occluder first in 3 targets (1873, 4042, 4293). In 4293 (`fig_example_drise`) the saliency peak lies on the occluder where it meets the target. Pixel saliency does not separate adjacent objects, while a role-based intervention removes one physical object at a time.
- D-RISE is a comparison, not part of the proposed pipeline. No claim of superiority over D-RISE is made.

## Failure mechanisms (`fig_example_failures`)

| Mechanism | Example | What happens |
|---|---|---|
| Wrong nearby object chosen as occluder | 36732; 10 held-out cases | 9 of 10 are another car and 1 is a bicycle, all with mask IoU of about 0 against the reference. The cause was not diagnosed case by case. |
| False occluder on an unoccluded car | 52962, 38390 | A nearby car that is closer to the camera is accepted as the occluder, although nothing hides the target. |
| Target matched to the wrong instance | 4042 | The segmenter's "target" is the occluding car (mask IoU 0.91 with the occluder), so no occluder can be found and the predicted "target" perturbation actually masks the occluder. |
| Target not segmented | 16858, 93288 | No segmentation instance overlaps the target box enough. |
| Borderline thresholds | 5605 (gap 0.356 vs 0.36), 3312 (bbox IoU 0.499 vs 0.50) | Outcomes flip with small numeric changes, including between CPU and GPU (23R). |

The common mechanisms are geometric (which neighbour is chosen) and associative (which instance is the target). None is a depth-ordering error.

## Limitations

- **Selected sample.** The 40 development targets were screened manually and used for all tuning. The held-out set is larger and unseen, but still manually screened, from one dataset (KINS/KITTI), one class (car) and one detector (YOLO11n).
- **Thresholds fitted on the development set.** The normalized gap of 0.36 was chosen after failure analysis on the original machine. It is not optimal on the Mac, and no single value fixes every case (27A).
- **Relative monocular depth.** There is no metric scale, and differences between neighbouring objects can be small. The depth threshold matters above 0.25 (27A).
- **Segmentation error.** Predicted masks differ from KINS masks, which changes perturbation areas. One letterbox alignment bug was found and fixed (23S). Instance association can fail (4042).
- **Perturbation artefacts.** Black masks and blur are out-of-distribution edits, not physical removal.
  - Black masking keeps the object's silhouette. Masking a fully visible car removes its detection in 75% of held-out cases, but masking the visible part of an occluded car does so in only 29% (dev: 20%). Surviving development boxes stay close to the original (median bbox IoU 0.88). Why masked occluded targets are still detected is not resolved. Possible reasons are the black silhouette, the occluder or context, or the matching rule. It should be investigated before strong claims about occluded targets.
  - Blur leaves low-frequency evidence and often raises confidence slightly for occluder and context.
- **Survivor-only confidence means.** These exclude lost detections, which are the strongest effects. Survival is therefore always reported alongside the mean.
- **Context definition.** Context is a fixed-scale rectangle minus the target and occluder. Its effect depends on the scale (27B) and the box it is centred on.
- **Hardware sensitivity.** The same code gives 37/40 on the original GPU machine and 35/40 on the Mac. All reported results are Mac re-baselines.
- **Random baseline confound.** The 27D occluder and context comparisons are confounded by target overlap. A target-excluding random baseline was not run.

## Claim-evidence map

| Claim | Evidence | Where |
|---|---|---|
| Target > context > occluder for detection confidence | Holds across 3 role sources, 2 perturbations, dev and held-out | 16, 22, 24, 26, 27C; `fig_role_*` |
| Target masking beats same-area random masking | 26/40 (p = 0.050), 29/40 (p = 0.002) | 27D |
| Context effect depends on window size | Peak at 1.5; about 0 or negative at 1.0 and 2.5 | 27B; `fig_context_scale` |
| Occluder has little average effect | Mean drop 0.004 dev, 0.028 held-out; survival 96-98% | 16, 27C |
| Occlusion degrades detection monotonically | Survival 100% -> 37.5% from 10% to 70% | 17; `fig_synthetic_occlusion` |
| Monocular depth recovers occlusion order | 40/40 validated pairs; 38/40 with KINS geometry | 21, 22 |
| Fully predicted occluder inference generalises with a drop | 75% held-out vs 87.5% dev; 17/20 correct no-occluder | 23, 27C; `fig_occluder_selection` |
| Predicted roles preserve the ordering but not per-target context | 92% survival agreement; context top role 2/40 vs 11/40 | 25, 26 |
| D-RISE mostly agrees on the top role | Target top 37/40; median Spearman 0.5; holds with paper settings | 20, 27E; `fig_example_drise` |
| Occluder selection is robust to most thresholds | Stable for dedup, region scale, small overlap and depth; sensitive to gap, large depth and zero overlap | 27A; `fig_threshold_sensitivity` |

## Future work

- A target-excluding random baseline, to test whether context is special among non-target pixels.
- A study of why masked occluded targets are still detected (silhouette-preserving vs shape-free masks, inpainting).
- Better target-instance association. Use mask overlap with the detection, not only bbox IoU, to avoid cases like 4042.
- Other classes (pedestrians, cyclists), other detectors, and metric depth.
- An end-to-end demo on arbitrary images, selecting the target from detector output instead of KINS.
