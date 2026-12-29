"""
Step 27C: select held-out targets and draw review images for manual validation.

Image-level hold-out: no image that contains any of the 50 targets screened in
step 13 (and so none of the 40 validated targets) is used. One target per
image, sampled with a fixed seed.

Groups:
    occluded    same filter as step 13 (car, occlusion 0.20-0.60, size limits),
                KINS reference occluder exists, YOLO11n matches the target
    unoccluded  car, occlusion <= 0.02, same size limits, no KINS reference
                occluder, YOLO11n matches the target; correct output is
                "no occluder"

Review images (results/heldout/review/, not committed) use the step 14
layout: KINS (green) and YOLO (blue) boxes, target mask (red), KINS
reference occluder (yellow), context (blue). Fill in
results/heldout/heldout_review.csv (overall = Valid / Invalid) before running
run_heldout_evaluation.

Run from the repository root:
    python -m src.experiments.select_heldout_targets
"""

import random

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from src.datasets.kins_loader import KINSLoader
from src.datasets.sample_filter import find_suitable_targets
from src.detector.yolo_detector import YOLODetector
from src.detector.target_matcher import match_target, xywh_to_xyxy
from src.roles.scene_roles import build_scene_roles


ANNOTATION_PATH = "data/annotations/update_train_2020.json"
IMAGE_DIR = Path("data/images/training/image_2")
OUTPUT_DIR = Path("results/heldout")
REVIEW_DIR = OUTPUT_DIR / "review"

SEED = 27
QUOTAS = {"occluded": 50, "unoccluded": 20}
MATCH_IOU_THRESHOLD = 0.30
SIZE_FILTER = dict(target_class="car", min_width=100, min_height=60, min_area=6000)


def draw_review(target, image, roles, match, path):
    ann = target["annotation"]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(2, 2, figsize=(20, 7))

    def overlay(ax, mask, color, title):
        shown = rgb.copy()
        shown[mask] = (0.45 * shown[mask] + 0.55 * pd.Series(color).values).astype("uint8")
        ax.imshow(shown)
        ax.set_title(title)
        ax.axis("off")

    ax = axes[0, 0]
    ax.imshow(rgb)
    for box, color in [(xywh_to_xyxy(ann["i_bbox"]), "lime"), (match["bbox"], "blue")]:
        x1, y1, x2, y2 = box
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=color, linewidth=2))
    ax.set_title(
        f"Target {ann['id']} ({target['group']}) | occlusion {target['occlusion_ratio']:.2f} "
        f"| YOLO IoU={target['original_match_iou']:.3f}\nGreen=KINS | Blue=YOLO"
    )
    ax.axis("off")

    occluder = roles["occluder_annotation"]
    occluder_title = (
        f"Occluder (Yellow)\nAnn {occluder['id']} | {loader.get_category_name(occluder['category_id'])}"
        if occluder is not None
        else "Occluder (Yellow)\nnone"
    )
    overlay(axes[0, 1], roles["target_mask"], (255, 0, 0), "Target Mask (Red)")
    overlay(axes[1, 0], roles["occluder_mask"], (255, 255, 0), occluder_title)
    overlay(axes[1, 1], roles["context_mask"], (0, 0, 255), "Local Context (Blue)")

    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


loader = KINSLoader(ANNOTATION_PATH)
detector = YOLODetector("yolo11n.pt")

screened = find_suitable_targets(loader, min_occlusion=0.20, max_occlusion=0.60, max_targets=50, **SIZE_FILTER)
used_images = {t["annotation"]["image_id"] for t in screened}

pools = {
    "occluded": find_suitable_targets(loader, min_occlusion=0.20, max_occlusion=0.60, **SIZE_FILTER),
    "unoccluded": find_suitable_targets(loader, min_occlusion=0.0, max_occlusion=0.02, **SIZE_FILTER),
}

REVIEW_DIR.mkdir(parents=True, exist_ok=True)
rng = random.Random(SEED)
selected = []

for group, pool in pools.items():
    pool = [t for t in pool if t["annotation"]["image_id"] not in used_images]
    rng.shuffle(pool)
    taken = 0

    for item in pool:
        if taken == QUOTAS[group]:
            break

        ann = item["annotation"]
        if ann["image_id"] in used_images:
            continue

        image_info = loader.get_image(ann["image_id"])
        image = cv2.imread(str(IMAGE_DIR / image_info["file_name"]))
        height, width = image.shape[:2]

        roles = build_scene_roles(ann, loader.get_annotations_for_image(ann["image_id"]), height, width)
        has_occluder = roles["occluder_annotation"] is not None
        if has_occluder != (group == "occluded"):
            continue

        match, match_iou = match_target(ann, item["class_name"], detector.detect(image), MATCH_IOU_THRESHOLD)
        if match is None:
            continue

        target = {
            "target_ann_id": ann["id"],
            "image_id": ann["image_id"],
            "file_name": image_info["file_name"],
            "group": group,
            "occlusion_ratio": item["occlusion_ratio"],
            "kins_occluder_id": roles["occluder_annotation"]["id"] if has_occluder else None,
            "original_match_iou": match_iou,
        }
        draw_review({**target, "annotation": ann}, image, roles, match, REVIEW_DIR / f"target_{ann['id']}.png")

        selected.append(target)
        used_images.add(ann["image_id"])
        taken += 1

    print(f"{group}: selected {taken} (pool after hold-out exclusion: {len(pool)})")

candidates = pd.DataFrame(selected)
candidates.to_csv(OUTPUT_DIR / "heldout_candidates.csv", index=False)

review = candidates[["target_ann_id", "group"]].assign(
    boxes="", target_mask="", occluder="", context="", overall="", notes=""
)
review.to_csv(OUTPUT_DIR / "heldout_review.csv", index=False)

print(f"Review images: {REVIEW_DIR}")
print(f"Fill in: {OUTPUT_DIR / 'heldout_review.csv'} (overall = Valid / Invalid)")
