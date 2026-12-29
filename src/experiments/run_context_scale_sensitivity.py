"""
Step 27: sensitivity of the context role to the context window scale.

Step 26 found that predicted context regions are ~75% of the KINS context
area (window built from the predicted visible box, not the KINS amodal box)
and that predicted context effects are weaker. This script perturbs the
context role at several window scales for both role sources:

    kins       build_scene_roles (KINS masks, amodal box window)
    predicted  infer_roles_from_predicted_instances (frozen step 23 rule)

Only the context role changes with the scale; target and occluder do not.
At the frozen scale (1.5) the rows must reproduce the committed step 16 and
step 24 context results (asserted).

Run from the repository root:
    python -m src.experiments.run_context_scale_sensitivity
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path

from src.datasets.kins_loader import KINSLoader
from src.detector.yolo_detector import YOLODetector
from src.detector.yolo_segmenter import YOLOSegmenter
from src.detector.target_matcher import match_target
from src.detector.segmentation_matcher import match_target_to_segment_instance
from src.detector.instance_deduplicator import deduplicate_instances
from src.roles.predicted_role_inference import infer_roles_from_predicted_instances
from src.roles.scene_roles import build_scene_roles
from src.perturbation.perturb import mask_region, blur_region
from src.metrics.detection_metrics import calculate_detection_metrics


ANNOTATION_PATH = "data/annotations/update_train_2020.json"
IMAGE_DIR = Path("data/images/training/image_2")
VALIDATED_RESULTS_PATH = "results/batch_results_validated.csv"
PREDICTED_RESULTS_PATH = "results/batch_results_predicted_roles.csv"
DEPTH_DIR = Path("results/depth_batch")
OUTPUT_DIR = Path("results/context_scale_sensitivity")

MATCH_IOU_THRESHOLD = 0.30
FROZEN_SCALE = 1.5
SCALES = [1.0, 1.25, 1.5, 2.0, 2.5]
PERTURBATIONS = {"mask": mask_region, "blur": blur_region}


loader = KINSLoader(ANNOTATION_PATH)
detector = YOLODetector("yolo11n.pt")
segmenter = YOLOSegmenter("yolo11n-seg.pt")

target_ids = sorted(pd.read_csv(VALIDATED_RESULTS_PATH)["target_ann_id"].unique().tolist())
rows = []

for index, target_id in enumerate(target_ids):
    print(f"TARGET {index + 1}/{len(target_ids)} | ID {target_id}")

    target_ann = loader.get_annotation_by_id(target_id)
    target_class = loader.get_category_name(target_ann["category_id"])
    image_annotations = loader.get_annotations_for_image(target_ann["image_id"])
    image = cv2.imread(str(IMAGE_DIR / loader.get_image(target_ann["image_id"])["file_name"]))
    height, width = image.shape[:2]

    original_match, _ = match_target(target_ann, target_class, detector.detect(image), MATCH_IOU_THRESHOLD)
    assert original_match is not None, f"{target_id}: original detection unmatched"

    instances, _ = deduplicate_instances(segmenter.segment(image))
    target_instance, _ = match_target_to_segment_instance(target_ann, target_class, instances, MATCH_IOU_THRESHOLD)
    assert target_instance is not None, f"{target_id}: target segmentation unmatched"

    depth_map = np.load(DEPTH_DIR / f"target_{target_id}_depth.npy")
    if depth_map.shape != (height, width):
        depth_map = cv2.resize(depth_map, (width, height), interpolation=cv2.INTER_CUBIC)

    for scale in SCALES:
        context_masks = {
            "kins": build_scene_roles(target_ann, image_annotations, height, width, context_scale=scale)["context_mask"],
            "predicted": infer_roles_from_predicted_instances(
                target_instance, instances, depth_map, height, width, context_scale=scale
            )["context_mask"],
        }

        for source, mask in context_masks.items():
            for perturbation_type, perturb in PERTURBATIONS.items():
                perturbed_match, _ = match_target(
                    target_ann, target_class, detector.detect(perturb(image, mask)), MATCH_IOU_THRESHOLD
                )
                rows.append(
                    {
                        "target_ann_id": target_id,
                        "source": source,
                        "context_scale": scale,
                        "perturbation_type": perturbation_type,
                        "mask_area": int(mask.sum()),
                        **calculate_detection_metrics(original_match, perturbed_match),
                    }
                )

result_df = pd.DataFrame(rows)

# Self-check: frozen scale reproduces committed step 16 / step 24 context rows.
for source, path in {"kins": VALIDATED_RESULTS_PATH, "predicted": PREDICTED_RESULTS_PATH}.items():
    committed = pd.read_csv(path).query("role == 'context'").set_index(["target_ann_id", "perturbation_type"])
    ours = result_df.query("source == @source and context_scale == @FROZEN_SCALE").set_index(
        ["target_ann_id", "perturbation_type"]
    )
    joined = ours.join(committed, rsuffix="_committed")
    assert (joined["survived"] == joined["survived_committed"].astype(bool)).all(), f"{source}: survival differs"
    assert np.allclose(
        joined["confidence_change"], joined["confidence_change_committed"], equal_nan=True
    ), f"{source}: confidence change differs"
print("Frozen scale reproduces committed step 16 and step 24 context results.")

summary = (
    result_df.groupby(["perturbation_type", "context_scale", "source"])
    .agg(
        evaluated=("survived", "size"),
        survival_rate=("survived", "mean"),
        numeric=("confidence_change", "count"),
        mean_confidence_change=("confidence_change", "mean"),
        median_confidence_change=("confidence_change", "median"),
        mean_bbox_iou=("bbox_iou", "mean"),
        median_mask_area=("mask_area", "median"),
    )
    .reset_index()
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
result_df.to_csv(OUTPUT_DIR / "context_scale_results.csv", index=False)
summary.to_csv(OUTPUT_DIR / "context_scale_summary.csv", index=False)

pd.set_option("display.width", 200)
print()
print("=" * 100)
print("CONTEXT SCALE SENSITIVITY")
print("=" * 100)
print(summary.round(4).to_string(index=False))
print()
print(f"Saved to: {OUTPUT_DIR}")
