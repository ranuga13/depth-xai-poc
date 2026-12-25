"""
Step 24: role perturbation with fully predicted roles.

Roles come from YOLO11n-seg masks (deduplicated), Depth Anything V2 depth and
the frozen distance-aware occluder rule. The explained detector, target
matching and perturbations are the same as the KINS-role batch (step 13/16).

KINS is used only to identify the evaluation target and to look up the
step 23R occluder validation status for stratification in step 25.

Every target gets 6 slots (3 roles x 2 perturbations). Slots that cannot be
evaluated are kept with inference_status="unavailable" and a missing_reason,
so a missing occluder is never read as zero effect or as survival.

Run from the repository root:
    python -m src.experiments.run_batch_predicted_roles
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
from src.perturbation.perturb import mask_region, blur_region
from src.metrics.detection_metrics import calculate_detection_metrics


ANNOTATION_PATH = "data/annotations/update_train_2020.json"
IMAGE_DIR = Path("data/images/training/image_2")
VALIDATED_RESULTS_PATH = "results/batch_results_validated.csv"
ROLE_VALIDATION_PATH = "results/predicted_role_validation/predicted_role_validation.csv"
DEPTH_DIR = Path("results/depth_batch")
OUTPUT_PATH = Path("results/batch_results_predicted_roles.csv")

DETECTOR_MODEL = "yolo11n.pt"
SEGMENTATION_MODEL = "yolo11n-seg.pt"

# Same values as steps 13 and 23; do not tune here.
MATCH_IOU_THRESHOLD = 0.30
DEDUP_BBOX_IOU_THRESHOLD = 0.80
DEDUP_MASK_IOU_THRESHOLD = 0.70

ROLES = ["target", "occluder", "context"]
PERTURBATIONS = {"mask": mask_region, "blur": blur_region}


def unavailable_rows(base, reason, roles=ROLES):
    return [
        {
            **base,
            "role": role,
            "perturbation_type": perturbation_type,
            "inference_status": "unavailable",
            "missing_reason": reason,
        }
        for role in roles
        for perturbation_type in PERTURBATIONS
    ]


loader = KINSLoader(ANNOTATION_PATH)
detector = YOLODetector(DETECTOR_MODEL)
segmenter = YOLOSegmenter(SEGMENTATION_MODEL)

target_ids = sorted(pd.read_csv(VALIDATED_RESULTS_PATH)["target_ann_id"].unique().tolist())
role_validation = pd.read_csv(ROLE_VALIDATION_PATH).set_index("target_ann_id")

print(f"Validated targets: {len(target_ids)}")

rows = []

for index, target_id in enumerate(target_ids):

    print()
    print("=" * 80)
    print(f"TARGET {index + 1}/{len(target_ids)} | ID {target_id}")
    print("=" * 80)

    target_ann = loader.get_annotation_by_id(target_id)
    target_class = loader.get_category_name(target_ann["category_id"])
    file_name = loader.get_image(target_ann["image_id"])["file_name"]

    base = {
        "image_id": target_ann["image_id"],
        "file_name": file_name,
        "target_ann_id": target_id,
        "target_class": target_class,
        "occlusion_ratio": loader.calculate_occlusion_ratio(target_ann),
        "occluder_validation_status": role_validation.loc[target_id, "status"],
    }

    image = cv2.imread(str(IMAGE_DIR / file_name))

    if image is None:
        print("Image could not be loaded.")
        rows += unavailable_rows(base, "image_load_failed")
        continue

    original_image = image.copy()
    height, width = image.shape[:2]

    # Explained detector: YOLO11n
    original_match, original_match_iou = match_target(
        target_annotation=target_ann,
        target_class=target_class,
        detections=detector.detect(image),
        min_iou=MATCH_IOU_THRESHOLD,
    )

    if original_match is None:
        print("Original target not matched.")
        rows += unavailable_rows(base, "original_detection_unmatched")
        continue

    base["original_match_iou"] = original_match_iou

    # Geometry provider: YOLO11n-seg
    instances, _ = deduplicate_instances(
        segmenter.segment(image),
        bbox_iou_threshold=DEDUP_BBOX_IOU_THRESHOLD,
        mask_iou_threshold=DEDUP_MASK_IOU_THRESHOLD,
    )

    target_instance, target_segmentation_iou = match_target_to_segment_instance(
        target_annotation=target_ann,
        target_class=target_class,
        instances=instances,
        min_iou=MATCH_IOU_THRESHOLD,
    )

    base["target_segmentation_match_iou"] = target_segmentation_iou

    if target_instance is None:
        print("Target segmentation match failed.")
        rows += unavailable_rows(base, "target_segmentation_unmatched")
        continue

    depth_path = DEPTH_DIR / f"target_{target_id}_depth.npy"

    if not depth_path.exists():
        print("Depth map missing.")
        rows += unavailable_rows(base, "depth_missing")
        continue

    depth_map = np.load(depth_path)

    if depth_map.shape != (height, width):
        depth_map = cv2.resize(depth_map, (width, height), interpolation=cv2.INTER_CUBIC)

    roles = infer_roles_from_predicted_instances(
        target_instance=target_instance,
        instances=instances,
        depth_map=depth_map,
        height=height,
        width=width,
    )

    occluder = roles["predicted_occluder"]

    # Self-check: roles must match the committed step 23R validation run.
    expected_occluder_id = role_validation.loc[target_id, "predicted_occluder_instance_id"]
    if occluder is None:
        assert pd.isna(expected_occluder_id), f"{target_id}: occluder differs from 23R"
    else:
        assert occluder["instance_id"] == expected_occluder_id, f"{target_id}: occluder differs from 23R"

    base["predicted_occluder_instance_id"] = occluder["instance_id"] if occluder else None
    base["predicted_occluder_class"] = occluder["class_name"] if occluder else None

    print(
        f"Predicted occluder: {base['predicted_occluder_instance_id']} "
        f"({base['predicted_occluder_class']}) | 23R status: {base['occluder_validation_status']}"
    )

    for role in ROLES:

        if role == "occluder" and occluder is None:
            rows += unavailable_rows(base, "no_occluder_prediction", roles=[role])
            print(f"{role:10} unavailable (no occluder prediction)")
            continue

        mask = roles[f"{role}_mask"]
        assert mask.shape == (height, width) and mask.dtype == bool, f"{target_id}: bad {role} mask"

        for perturbation_type, perturb in PERTURBATIONS.items():

            perturbed_match, _ = match_target(
                target_annotation=target_ann,
                target_class=target_class,
                detections=detector.detect(perturb(image, mask)),
                min_iou=MATCH_IOU_THRESHOLD,
            )

            metrics = calculate_detection_metrics(
                original_detection=original_match,
                perturbed_detection=perturbed_match,
            )

            rows.append(
                {
                    **base,
                    "role": role,
                    "perturbation_type": perturbation_type,
                    "inference_status": "evaluated",
                    "missing_reason": None,
                    "mask_area": int(mask.sum()),
                    **metrics,
                }
            )

            print(
                f"{role:10} {perturbation_type:5} | survived={metrics['survived']} "
                f"| delta={metrics['confidence_change']}"
            )

    assert np.array_equal(image, original_image), f"{target_id}: original image was modified"


result_df = pd.DataFrame(rows)

assert len(result_df) == len(target_ids) * len(ROLES) * len(PERTURBATIONS), "missing slots"
assert not result_df.duplicated(["target_ann_id", "role", "perturbation_type"]).any(), "duplicate slots"

result_df.to_csv(OUTPUT_PATH, index=False)

evaluated = result_df[result_df["inference_status"] == "evaluated"]

summary = evaluated.groupby(["role", "perturbation_type"]).agg(
    evaluated=("survived", "size"),
    survival_rate=("survived", "mean"),
    mean_confidence_change=("confidence_change", "mean"),
    median_confidence_change=("confidence_change", "median"),
    mean_bbox_iou=("bbox_iou", "mean"),
)

print()
print("=" * 80)
print("PREDICTED-ROLE PERTURBATION COMPLETE")
print("=" * 80)
print(f"Rows: {len(result_df)} | evaluated: {len(evaluated)} | unavailable: {len(result_df) - len(evaluated)}")
print(result_df[result_df["inference_status"] == "unavailable"]["missing_reason"].value_counts().to_string())
print()
print(summary.round(6).to_string())
print()
print(f"Saved to: {OUTPUT_PATH}")
