"""
Step 27: threshold sensitivity of fully predicted occluder selection.

Varies one setting at a time around the frozen step 23 configuration and
records correct / wrong / no_prediction / target_match_failed counts on the
40 validated targets, and which targets change outcome against the frozen run.

YOLO11n-seg and depth are computed once per target; only deduplication,
target association, role inference and evaluation are repeated.
The frozen configuration must reproduce the committed step 23 statuses
(asserted), so this script evaluates the same pipeline as 23.

The settings were tuned on these same 40 targets (23I), so this measures
stability around the chosen point, not held-out performance.

Run from the repository root:
    python -m src.experiments.run_role_inference_sensitivity
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path

from src.datasets.kins_loader import KINSLoader
from src.detector.yolo_segmenter import YOLOSegmenter
from src.detector.segmentation_matcher import match_target_to_segment_instance
from src.detector.instance_deduplicator import deduplicate_instances, calculate_mask_iou
from src.detector.target_matcher import calculate_iou, xywh_to_xyxy
from src.roles.predicted_role_inference import infer_roles_from_predicted_instances
from src.roles.scene_roles import find_foreground_occluder, polygon_to_mask


ANNOTATION_PATH = "data/annotations/update_train_2020.json"
IMAGE_DIR = Path("data/images/training/image_2")
VALIDATED_RESULTS_PATH = "results/batch_results_validated.csv"
ROLE_VALIDATION_PATH = "results/predicted_role_validation/predicted_role_validation.csv"
DEPTH_DIR = Path("results/depth_batch")
OUTPUT_DIR = Path("results/role_inference_sensitivity")

# Frozen step 23 configuration.
FROZEN = {
    "target_match_iou": 0.30,
    "dedup_bbox_iou": 0.80,
    "dedup_mask_iou": 0.70,
    "min_bbox_overlap_ratio": 0.01,
    "max_normalized_gap": 0.36,
    "min_depth_difference": 0.05,
    "candidate_region_scale": 1.35,
    "correctness_iou": 0.50,  # evaluation only: bbox IoU OR mask IoU vs KINS occluder
}

GRID = {
    "max_normalized_gap": [0.25, 0.30, 0.35, 0.36, 0.37, 0.40, 0.45, 0.50],
    "min_depth_difference": [0.0, 0.025, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0],
    "candidate_region_scale": [1.0, 1.2, 1.35, 1.5, 1.75, 2.0],
    "min_bbox_overlap_ratio": [0.0, 0.01, 0.05, 0.10],
    "dedup_bbox_iou": [0.70, 0.80, 0.90],
    "dedup_mask_iou": [0.60, 0.70, 0.80],
    "target_match_iou": [0.20, 0.30, 0.40, 0.50],
    "correctness_iou": [0.30, 0.40, 0.50, 0.60, 0.70],
}


def prepare_target(target_id):
    target_ann = loader.get_annotation_by_id(target_id)
    file_name = loader.get_image(target_ann["image_id"])["file_name"]
    image = cv2.imread(str(IMAGE_DIR / file_name))
    height, width = image.shape[:2]

    depth_map = np.load(DEPTH_DIR / f"target_{target_id}_depth.npy")
    if depth_map.shape != (height, width):
        depth_map = cv2.resize(depth_map, (width, height), interpolation=cv2.INTER_CUBIC)

    kins_occluder = find_foreground_occluder(
        target_annotation=target_ann,
        image_annotations=loader.get_annotations_for_image(target_ann["image_id"]),
        height=height,
        width=width,
    )
    assert kins_occluder is not None, f"{target_id}: no KINS reference occluder"

    return {
        "target_ann": target_ann,
        "target_class": loader.get_category_name(target_ann["category_id"]),
        "height": height,
        "width": width,
        "instances": segmenter.segment(image),
        "depth_map": depth_map,
        "kins_box": xywh_to_xyxy(kins_occluder["i_bbox"]),
        "kins_mask": polygon_to_mask(kins_occluder["i_segm"], height, width),
    }


def evaluate(target, config):
    instances, _ = deduplicate_instances(
        target["instances"],
        bbox_iou_threshold=config["dedup_bbox_iou"],
        mask_iou_threshold=config["dedup_mask_iou"],
    )

    target_instance, _ = match_target_to_segment_instance(
        target_annotation=target["target_ann"],
        target_class=target["target_class"],
        instances=instances,
        min_iou=config["target_match_iou"],
    )
    if target_instance is None:
        return "target_match_failed", None

    roles = infer_roles_from_predicted_instances(
        target_instance=target_instance,
        instances=instances,
        depth_map=target["depth_map"],
        height=target["height"],
        width=target["width"],
        min_bbox_overlap_ratio=config["min_bbox_overlap_ratio"],
        max_normalized_gap=config["max_normalized_gap"],
        min_depth_difference=config["min_depth_difference"],
        candidate_region_scale=config["candidate_region_scale"],
    )

    occluder = roles["predicted_occluder"]
    if occluder is None:
        return "no_prediction", None

    correct = (
        calculate_iou(occluder["bbox"], target["kins_box"]) >= config["correctness_iou"]
        or calculate_mask_iou(occluder["mask"], target["kins_mask"]) >= config["correctness_iou"]
    )
    return ("correct" if correct else "wrong"), occluder["instance_id"]


loader = KINSLoader(ANNOTATION_PATH)
segmenter = YOLOSegmenter("yolo11n-seg.pt")

target_ids = sorted(pd.read_csv(VALIDATED_RESULTS_PATH)["target_ann_id"].unique().tolist())
committed = pd.read_csv(ROLE_VALIDATION_PATH).set_index("target_ann_id")["status"]

print(f"Preparing {len(target_ids)} targets (segmentation runs once per target)...")
targets = {target_id: prepare_target(target_id) for target_id in target_ids}

frozen_status = {target_id: evaluate(target, FROZEN)[0] for target_id, target in targets.items()}
mismatch = [t for t in target_ids if frozen_status[t] != committed[t]]
assert not mismatch, f"frozen configuration does not reproduce step 23 for {mismatch}"
print("Frozen configuration reproduces the committed step 23 statuses.")

per_target_rows = []
summary_rows = []

for parameter, values in GRID.items():
    for value in values:
        config = {**FROZEN, parameter: value}
        statuses = {}

        for target_id, target in targets.items():
            status, occluder_id = evaluate(target, config)
            statuses[target_id] = status
            per_target_rows.append(
                {
                    "parameter": parameter,
                    "value": value,
                    "target_ann_id": target_id,
                    "status": status,
                    "predicted_occluder_instance_id": occluder_id,
                }
            )

        counts = pd.Series(statuses).value_counts()
        became_correct = [t for t in target_ids if statuses[t] == "correct" and frozen_status[t] != "correct"]
        became_incorrect = [t for t in target_ids if statuses[t] != "correct" and frozen_status[t] == "correct"]

        summary_rows.append(
            {
                "parameter": parameter,
                "value": value,
                "is_frozen": value == FROZEN[parameter],
                "correct": counts.get("correct", 0),
                "wrong": counts.get("wrong", 0),
                "no_prediction": counts.get("no_prediction", 0),
                "target_match_failed": counts.get("target_match_failed", 0),
                "accuracy": counts.get("correct", 0) / len(target_ids),
                "became_correct": " ".join(map(str, became_correct)),
                "became_incorrect": " ".join(map(str, became_incorrect)),
            }
        )

summary_df = pd.DataFrame(summary_rows)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
summary_df.to_csv(OUTPUT_DIR / "sensitivity_summary.csv", index=False)
pd.DataFrame(per_target_rows).to_csv(OUTPUT_DIR / "sensitivity_per_target.csv", index=False)

pd.set_option("display.width", 200)
print()
print("=" * 100)
print("ROLE INFERENCE SENSITIVITY (one setting varied at a time; * = frozen)")
print("=" * 100)
for parameter, group in summary_df.groupby("parameter", sort=False):
    print()
    print(parameter)
    print(
        group.assign(value=group["value"].astype(str) + np.where(group["is_frozen"], " *", ""))
        .drop(columns=["parameter", "is_frozen"])
        .to_string(index=False)
    )

print()
print(f"Saved to: {OUTPUT_DIR}")
