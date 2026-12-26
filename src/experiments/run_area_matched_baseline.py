"""
Step 27D: area-matched, seeded random masking baseline.

Step 18 used random rectangles of fixed relative size (not area-matched) and
no seed. Here, for every target, role source (kins, predicted) and role
(target, occluder, context), N_DRAWS random rectangles are drawn with:
    - the same pixel area as the role mask
    - the aspect ratio of the role mask's bounding box
    - centres sampled uniformly in the step 18 sampling window
      (1.5 x KINS amodal box around the target)
    - a fixed seed per (target, role)
Rectangles are clipped to the image; the realised area is recorded.
Only black masking is used, as in step 18.

Comparison rule (declared): the effect of a perturbation is its
confidence_change, and a lost detection counts as the strongest effect.
A role "beats random" for a target when its effect exceeds the median effect
of its random draws. Survival is compared separately. Numeric differences
use draws where the target survived.

Run from the repository root:
    python -m src.experiments.run_area_matched_baseline
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon

from src.datasets.kins_loader import KINSLoader
from src.detector.yolo_detector import YOLODetector
from src.detector.yolo_segmenter import YOLOSegmenter
from src.detector.target_matcher import match_target
from src.detector.segmentation_matcher import match_target_to_segment_instance
from src.detector.instance_deduplicator import deduplicate_instances
from src.roles.predicted_role_inference import infer_roles_from_predicted_instances
from src.roles.scene_roles import build_scene_roles
from src.perturbation.perturb import mask_region
from src.metrics.detection_metrics import calculate_detection_metrics


ANNOTATION_PATH = "data/annotations/update_train_2020.json"
IMAGE_DIR = Path("data/images/training/image_2")
VALIDATED_RESULTS_PATH = "results/batch_results_validated.csv"
PREDICTED_RESULTS_PATH = "results/batch_results_predicted_roles.csv"
DEPTH_DIR = Path("results/depth_batch")
OUTPUT_DIR = Path("results/area_matched_baseline")

SEED = 27
N_DRAWS = 10
WINDOW_SCALE = 1.5
MATCH_IOU_THRESHOLD = 0.30
ROLES = ["target", "occluder", "context"]


def sampling_window(target_ann, height, width):
    x, y, w, h = target_ann["a_bbox"]
    cx, cy = x + w / 2, y + h / 2
    half_w, half_h = w * WINDOW_SCALE / 2, h * WINDOW_SCALE / 2
    return max(0, cx - half_w), max(0, cy - half_h), min(width, cx + half_w), min(height, cy + half_h)


def random_rectangle(rng, area, aspect, window, height, width):
    rect_w = min(width, max(1, int(round(np.sqrt(area * aspect)))))
    rect_h = min(height, max(1, int(round(area / rect_w))))
    cx = rng.uniform(window[0], window[2])
    cy = rng.uniform(window[1], window[3])
    x1, y1 = int(round(cx - rect_w / 2)), int(round(cy - rect_h / 2))
    mask = np.zeros((height, width), dtype=bool)
    mask[max(0, y1):max(0, y1 + rect_h), max(0, x1):max(0, x1 + rect_w)] = True
    return mask


def bbox_aspect(mask):
    ys, xs = np.nonzero(mask)
    return (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)


def effect(row):
    return row["confidence_change"] if row["survived"] else np.inf


loader = KINSLoader(ANNOTATION_PATH)
detector = YOLODetector("yolo11n.pt")
segmenter = YOLOSegmenter("yolo11n-seg.pt")

target_ids = sorted(pd.read_csv(VALIDATED_RESULTS_PATH)["target_ann_id"].unique().tolist())
committed_areas = (
    pd.read_csv(PREDICTED_RESULTS_PATH)
    .query("perturbation_type == 'mask' and inference_status == 'evaluated'")
    .set_index(["target_ann_id", "role"])["mask_area"]
)

rows = []

for index, target_id in enumerate(target_ids):
    print(f"TARGET {index + 1}/{len(target_ids)} | ID {target_id}")

    target_ann = loader.get_annotation_by_id(target_id)
    target_class = loader.get_category_name(target_ann["category_id"])
    image = cv2.imread(str(IMAGE_DIR / loader.get_image(target_ann["image_id"])["file_name"]))
    height, width = image.shape[:2]

    original_match, _ = match_target(target_ann, target_class, detector.detect(image), MATCH_IOU_THRESHOLD)
    assert original_match is not None, f"{target_id}: original detection unmatched"

    kins = build_scene_roles(target_ann, loader.get_annotations_for_image(target_ann["image_id"]), height, width)

    instances, _ = deduplicate_instances(segmenter.segment(image))
    target_instance, _ = match_target_to_segment_instance(target_ann, target_class, instances, MATCH_IOU_THRESHOLD)
    depth_map = np.load(DEPTH_DIR / f"target_{target_id}_depth.npy")
    if depth_map.shape != (height, width):
        depth_map = cv2.resize(depth_map, (width, height), interpolation=cv2.INTER_CUBIC)
    predicted = infer_roles_from_predicted_instances(target_instance, instances, depth_map, height, width)

    sources = {
        "kins": {r: kins[f"{r}_mask"] for r in ROLES},
        "predicted": {r: predicted[f"{r}_mask"] for r in ROLES},
    }
    if predicted["predicted_occluder"] is None:
        sources["predicted"]["occluder"] = None

    window = sampling_window(target_ann, height, width)

    for source, masks in sources.items():
        for role_index, role in enumerate(ROLES):
            mask = masks[role]
            if mask is None or not mask.any():
                continue

            area = int(mask.sum())
            if source == "predicted":
                assert area == committed_areas[(target_id, role)], f"{target_id} {role}: mask differs from step 24"

            role_match, _ = match_target(
                target_ann, target_class, detector.detect(mask_region(image, mask)), MATCH_IOU_THRESHOLD
            )
            base = {"target_ann_id": target_id, "source": source, "role": role, "role_area": area}
            rows.append({**base, "kind": "role", "draw": -1, "mask_area": area,
                         **calculate_detection_metrics(original_match, role_match)})

            rng = np.random.default_rng([SEED, target_id, role_index])
            aspect = bbox_aspect(mask)
            for draw in range(N_DRAWS):
                random_mask = random_rectangle(rng, area, aspect, window, height, width)
                random_match, _ = match_target(
                    target_ann, target_class, detector.detect(mask_region(image, random_mask)), MATCH_IOU_THRESHOLD
                )
                rows.append({**base, "kind": "random", "draw": draw, "mask_area": int(random_mask.sum()),
                             **calculate_detection_metrics(original_match, random_match)})

result_df = pd.DataFrame(rows)
result_df["survived"] = result_df["survived"].astype(bool)
result_df["effect"] = result_df.apply(effect, axis=1)

# Per target: role vs its random draws.
per_target = []
for (target_id, source, role), group in result_df.groupby(["target_ann_id", "source", "role"]):
    role_row = group[group["kind"] == "role"].iloc[0]
    draws = group[group["kind"] == "random"]
    survived_draws = draws[draws["survived"]]
    per_target.append(
        {
            "target_ann_id": target_id,
            "source": source,
            "role": role,
            "role_area": role_row["role_area"],
            "random_area_ratio": draws["mask_area"].mean() / role_row["role_area"],
            "role_survived": role_row["survived"],
            "random_survival_rate": draws["survived"].mean(),
            "role_confidence_change": role_row["confidence_change"],
            "random_mean_confidence_change": survived_draws["confidence_change"].mean(),
            "role_effect": role_row["effect"],
            "random_median_effect": draws["effect"].median(),
        }
    )
per_target_df = pd.DataFrame(per_target)
per_target_df["role_beats_random"] = per_target_df["role_effect"] > per_target_df["random_median_effect"]
per_target_df["tie"] = per_target_df["role_effect"] == per_target_df["random_median_effect"]

summary_rows = []
for (source, role), group in per_target_df.groupby(["source", "role"]):
    numeric = group.dropna(subset=["role_confidence_change", "random_mean_confidence_change"])
    p_value = (
        wilcoxon(numeric["role_confidence_change"], numeric["random_mean_confidence_change"]).pvalue
        if len(numeric) >= 10 else np.nan
    )
    summary_rows.append(
        {
            "source": source,
            "role": role,
            "targets": len(group),
            "median_random_area_ratio": group["random_area_ratio"].median(),
            "role_survival_rate": group["role_survived"].mean(),
            "random_survival_rate": group["random_survival_rate"].mean(),
            "role_mean_confidence_change": group["role_confidence_change"].mean(),
            "random_mean_confidence_change": group["random_mean_confidence_change"].mean(),
            "role_beats_random": group["role_beats_random"].sum(),
            "ties": group["tie"].sum(),
            "numeric_pairs": len(numeric),
            "wilcoxon_p": p_value,
        }
    )
summary_df = pd.DataFrame(summary_rows)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
result_df.to_csv(OUTPUT_DIR / "area_matched_results.csv", index=False)
per_target_df.to_csv(OUTPUT_DIR / "area_matched_per_target.csv", index=False)
summary_df.to_csv(OUTPUT_DIR / "area_matched_summary.csv", index=False)

pd.set_option("display.width", 220)
print()
print("=" * 110)
print(f"AREA-MATCHED RANDOM BASELINE (mask only, {N_DRAWS} seeded draws per role)")
print("=" * 110)
print(summary_df.round(4).to_string(index=False))
print()
print(f"Saved to: {OUTPUT_DIR}")
