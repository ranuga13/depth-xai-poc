"""
Step 27C: evaluate the frozen pipeline on manually validated held-out targets.

Reads results/heldout/heldout_review.csv and keeps rows with overall = Valid.
For each target:
    - occluder selection as in step 23 (frozen configuration)
        occluded group:   correct / wrong / no_prediction / target_match_failed
        unoccluded group: no_occluder (correct) / false_occluder / target_match_failed
    - role perturbation as in step 24 for predicted roles, and with KINS roles
      for comparison; slots without an occluder are kept as unavailable

Depth maps are cached in results/depth_heldout/ (not committed).

Run from the repository root after filling in the review sheet:
    python -m src.experiments.run_heldout_evaluation
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path

from src.datasets.kins_loader import KINSLoader
from src.depth.depth_estimator import DepthEstimator
from src.detector.yolo_detector import YOLODetector
from src.detector.yolo_segmenter import YOLOSegmenter
from src.detector.target_matcher import match_target, calculate_iou, xywh_to_xyxy
from src.detector.segmentation_matcher import match_target_to_segment_instance
from src.detector.instance_deduplicator import deduplicate_instances, calculate_mask_iou
from src.roles.predicted_role_inference import infer_roles_from_predicted_instances
from src.roles.scene_roles import build_scene_roles, polygon_to_mask
from src.perturbation.perturb import mask_region, blur_region
from src.metrics.detection_metrics import calculate_detection_metrics


ANNOTATION_PATH = "data/annotations/update_train_2020.json"
IMAGE_DIR = Path("data/images/training/image_2")
HELDOUT_DIR = Path("results/heldout")
DEPTH_DIR = Path("results/depth_heldout")

MATCH_IOU_THRESHOLD = 0.30
CORRECTNESS_IOU = 0.50
ROLES = ["target", "occluder", "context"]
PERTURBATIONS = {"mask": mask_region, "blur": blur_region}


def load_depth(target_id, image):
    path = DEPTH_DIR / f"target_{target_id}_depth.npy"
    if path.exists():
        depth_map = np.load(path)
    else:
        depth_map = depth_estimator.predict(image)
        np.save(path, depth_map)
    height, width = image.shape[:2]
    if depth_map.shape != (height, width):
        depth_map = cv2.resize(depth_map, (width, height), interpolation=cv2.INTER_CUBIC)
    return depth_map


def occluder_status(group, predicted_occluder, kins_occluder, height, width):
    if group == "unoccluded":
        return "no_occluder" if predicted_occluder is None else "false_occluder", np.nan, np.nan
    if predicted_occluder is None:
        return "no_prediction", 0.0, 0.0
    bbox_iou = calculate_iou(predicted_occluder["bbox"], xywh_to_xyxy(kins_occluder["i_bbox"]))
    mask_iou = calculate_mask_iou(predicted_occluder["mask"], polygon_to_mask(kins_occluder["i_segm"], height, width))
    correct = bbox_iou >= CORRECTNESS_IOU or mask_iou >= CORRECTNESS_IOU
    return ("correct" if correct else "wrong"), bbox_iou, mask_iou


def perturbation_rows(base, source, image, target_ann, target_class, original_match, masks):
    rows = []
    for role in ROLES:
        mask = masks.get(role)
        for perturbation_type, perturb in PERTURBATIONS.items():
            row = {**base, "source": source, "role": role, "perturbation_type": perturbation_type}
            if mask is None:
                rows.append({**row, "inference_status": "unavailable", "missing_reason": "no_occluder"})
                continue
            perturbed_match, _ = match_target(
                target_ann, target_class, detector.detect(perturb(image, mask)), MATCH_IOU_THRESHOLD
            )
            rows.append(
                {
                    **row,
                    "inference_status": "evaluated",
                    "mask_area": int(mask.sum()),
                    **calculate_detection_metrics(original_match, perturbed_match),
                }
            )
    return rows


review = pd.read_csv(HELDOUT_DIR / "heldout_review.csv")
valid_ids = set(review.loc[review["overall"].astype(str).str.strip().str.lower() == "valid", "target_ann_id"])
candidates = pd.read_csv(HELDOUT_DIR / "heldout_candidates.csv")
candidates = candidates[candidates["target_ann_id"].isin(valid_ids)]

if candidates.empty:
    raise SystemExit("No targets marked Valid in heldout_review.csv; complete the manual review first.")

print(candidates["group"].value_counts().to_string())

loader = KINSLoader(ANNOTATION_PATH)
detector = YOLODetector("yolo11n.pt")
segmenter = YOLOSegmenter("yolo11n-seg.pt")
depth_estimator = DepthEstimator()
DEPTH_DIR.mkdir(parents=True, exist_ok=True)

validation_rows = []
perturbation_results = []

for index, candidate in enumerate(candidates.itertuples(index=False)):
    target_id, group = candidate.target_ann_id, candidate.group
    print(f"TARGET {index + 1}/{len(candidates)} | ID {target_id} | {group}")

    target_ann = loader.get_annotation_by_id(target_id)
    target_class = loader.get_category_name(target_ann["category_id"])
    image = cv2.imread(str(IMAGE_DIR / candidate.file_name))
    height, width = image.shape[:2]

    original_match, original_match_iou = match_target(
        target_ann, target_class, detector.detect(image), MATCH_IOU_THRESHOLD
    )
    assert original_match is not None, f"{target_id}: original detection unmatched (checked at selection)"

    kins_roles = build_scene_roles(target_ann, loader.get_annotations_for_image(target_ann["image_id"]), height, width)
    base = {"target_ann_id": target_id, "group": group, "original_match_iou": original_match_iou}

    perturbation_results += perturbation_rows(
        base, "kins", image, target_ann, target_class, original_match,
        {
            "target": kins_roles["target_mask"],
            "occluder": kins_roles["occluder_mask"] if kins_roles["occluder_annotation"] is not None else None,
            "context": kins_roles["context_mask"],
        },
    )

    instances, _ = deduplicate_instances(segmenter.segment(image))
    target_instance, target_match_iou = match_target_to_segment_instance(
        target_ann, target_class, instances, MATCH_IOU_THRESHOLD
    )

    if target_instance is None:
        validation_rows.append({**base, "target_match_iou": target_match_iou, "status": "target_match_failed"})
        perturbation_results += [
            {**base, "source": "predicted", "role": role, "perturbation_type": p,
             "inference_status": "unavailable", "missing_reason": "target_segmentation_unmatched"}
            for role in ROLES for p in PERTURBATIONS
        ]
        continue

    roles = infer_roles_from_predicted_instances(
        target_instance, instances, load_depth(target_id, image), height, width
    )
    occluder = roles["predicted_occluder"]
    status, bbox_iou, mask_iou = occluder_status(group, occluder, kins_roles["occluder_annotation"], height, width)

    validation_rows.append(
        {
            **base,
            "target_match_iou": target_match_iou,
            "kins_occluder_id": candidate.kins_occluder_id,
            "predicted_occluder_instance_id": occluder["instance_id"] if occluder else None,
            "predicted_occluder_class": occluder["class_name"] if occluder else None,
            "occluder_bbox_iou": bbox_iou,
            "occluder_mask_iou": mask_iou,
            "status": status,
        }
    )
    print(f"  occluder: {status}")

    perturbation_results += perturbation_rows(
        {**base, "occluder_status": status}, "predicted", image, target_ann, target_class, original_match,
        {
            "target": roles["target_mask"],
            "occluder": roles["occluder_mask"] if occluder is not None else None,
            "context": roles["context_mask"],
        },
    )

validation_df = pd.DataFrame(validation_rows)
perturbation_df = pd.DataFrame(perturbation_results)
assert not perturbation_df.duplicated(["target_ann_id", "source", "role", "perturbation_type"]).any()
assert len(perturbation_df) == len(candidates) * 2 * len(ROLES) * len(PERTURBATIONS)

validation_df.to_csv(HELDOUT_DIR / "heldout_role_validation.csv", index=False)
perturbation_df.to_csv(HELDOUT_DIR / "heldout_perturbation_results.csv", index=False)

evaluated = perturbation_df[perturbation_df["inference_status"] == "evaluated"].copy()
evaluated["survived"] = evaluated["survived"].astype(bool)
summary = (
    evaluated.groupby(["group", "perturbation_type", "role", "source"])
    .agg(
        evaluated=("survived", "size"),
        survival_rate=("survived", "mean"),
        numeric=("confidence_change", "count"),
        mean_confidence_change=("confidence_change", "mean"),
        median_confidence_change=("confidence_change", "median"),
        mean_bbox_iou=("bbox_iou", "mean"),
    )
    .reset_index()
)
summary.to_csv(HELDOUT_DIR / "heldout_perturbation_summary.csv", index=False)

pd.set_option("display.width", 200)
print()
print("=" * 100)
print("HELD-OUT OCCLUDER SELECTION")
print("=" * 100)
print(validation_df.groupby("group")["status"].value_counts().to_string())
print()
print("=" * 100)
print("HELD-OUT ROLE PERTURBATION")
print("=" * 100)
print(summary.round(4).to_string(index=False))
print()
print(f"Saved to: {HELDOUT_DIR}")
