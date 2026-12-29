"""
Step 27E: D-RISE closer to the original method (Petsiuk et al., CVPR 2021),
and a check of whether the step 20 conclusions hold.

Differences from the simplified step 20 implementation:
    masks        16x16 grid, p = 0.5, bilinear upsampling to (s+1) x cell size,
                 random crop offset (RISE/D-RISE); step 20: 8x8, no shift
    N            5000 masks (paper); step 20: 500
    proposals    YOLO11n detections down to confidence 0.01; step 20: default 0.25

YOLO11n exposes neither class-probability vectors nor objectness. With a
one-hot class the paper's cosine term is 1 for the same class and 0 otherwise,
and the paper drops the objectness term when absent. Two weights are computed
from the same masks:
    paper        max_j IoU(L_t, L_j) * [class_j == class_t]
    confidence   max_j IoU(L_t, L_j) * [class_j == class_t] * conf_j   (step 20 rule)

Saliency H = sum_i w_i * M_i. Roles are the KINS roles used in step 20;
a role's saliency is the mean over its pixels (order is unaffected by scale).
Maps are cached per target in results/drise_faithful/maps/ (not committed),
so an interrupted run resumes.

The comparison with role perturbation uses the step 20 rule: KINS-role mask
perturbation, a lost detection scores the original confidence.

Run from the repository root:
    python -m src.experiments.run_drise_faithful
"""

import math

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

from src.datasets.kins_loader import KINSLoader
from src.detector.yolo_detector import YOLODetector
from src.detector.target_matcher import match_target
from src.roles.scene_roles import build_scene_roles


ANNOTATION_PATH = "data/annotations/update_train_2020.json"
IMAGE_DIR = Path("data/images/training/image_2")
ROLE_RESULTS_PATH = "results/batch_results_validated.csv"
SIMPLIFIED_DIR = Path("results/drise_full")
OUTPUT_DIR = Path("results/drise_faithful")
MAP_DIR = OUTPUT_DIR / "maps"

SEED = 27
N_MASKS = 5000
GRID = 16
PROBABILITY = 0.5
PROPOSAL_CONFIDENCE = 0.01
MATCH_IOU_THRESHOLD = 0.30
ROLES = ["target", "occluder", "context"]
VARIANTS = ["paper", "confidence"]


def generate_mask(rng, height, width):
    # RISE uses ceil for the cell size so the shifted crop always fits.
    cell_h, cell_w = math.ceil(height / GRID), math.ceil(width / GRID)
    grid = (rng.random((GRID, GRID)) < PROBABILITY).astype(np.float32)
    upsampled = cv2.resize(grid, ((GRID + 1) * cell_w, (GRID + 1) * cell_h), interpolation=cv2.INTER_LINEAR)
    dy, dx = rng.integers(0, cell_h), rng.integers(0, cell_w)
    return upsampled[dy:dy + height, dx:dx + width]


def box_iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return intersection / (area + areas - intersection)


def drise_maps(image, original_match, seed):
    height, width = image.shape[:2]
    rng = np.random.default_rng(seed)
    target_box = np.array(original_match["bbox"])
    target_class = original_match["class_id"]
    maps = {variant: np.zeros((height, width), dtype=np.float64) for variant in VARIANTS}

    for _ in range(N_MASKS):
        mask = generate_mask(rng, height, width)
        masked = (image.astype(np.float32) * mask[..., None]).astype(np.uint8)
        boxes = detector.model(masked, verbose=False, conf=PROPOSAL_CONFIDENCE)[0].boxes

        same_class = boxes.cls.cpu().numpy().astype(int) == target_class
        if not same_class.any():
            continue

        iou = box_iou(target_box, boxes.xyxy.cpu().numpy()[same_class])
        maps["paper"] += iou.max() * mask
        maps["confidence"] += (iou * boxes.conf.cpu().numpy()[same_class]).max() * mask

    return maps


def perturbation_scores(role_df, target_id):
    rows = role_df[(role_df["target_ann_id"] == target_id) & (role_df["perturbation_type"] == "mask")]
    scores = {}
    for row in rows.itertuples():
        lost = not row.survived or pd.isna(row.confidence_change)
        scores[row.role] = row.original_confidence if lost else row.confidence_change
    return scores


loader = KINSLoader(ANNOTATION_PATH)
detector = YOLODetector("yolo11n.pt")
role_df = pd.read_csv(ROLE_RESULTS_PATH)
role_df["survived"] = role_df["survived"].astype(bool)
target_ids = sorted(role_df["target_ann_id"].unique().tolist())

MAP_DIR.mkdir(parents=True, exist_ok=True)
rows = []

for index, target_id in enumerate(target_ids):
    target_ann = loader.get_annotation_by_id(target_id)
    target_class = loader.get_category_name(target_ann["category_id"])
    image = cv2.imread(str(IMAGE_DIR / loader.get_image(target_ann["image_id"])["file_name"]))
    height, width = image.shape[:2]

    original_match, _ = match_target(target_ann, target_class, detector.detect(image), MATCH_IOU_THRESHOLD)
    assert original_match is not None, f"{target_id}: original detection unmatched"

    paths = {variant: MAP_DIR / f"target_{target_id}_{variant}.npy" for variant in VARIANTS}
    if all(path.exists() for path in paths.values()):
        maps = {variant: np.load(path) for variant, path in paths.items()}
        print(f"TARGET {index + 1}/{len(target_ids)} | ID {target_id} | cached")
    else:
        print(f"TARGET {index + 1}/{len(target_ids)} | ID {target_id} | running {N_MASKS} masks", flush=True)
        maps = drise_maps(image, original_match, [SEED, target_id])
        for variant, path in paths.items():
            np.save(path, maps[variant].astype(np.float32))

    maps["simplified"] = np.load(SIMPLIFIED_DIR / f"target_{target_id}_drise.npy")

    roles = build_scene_roles(target_ann, loader.get_annotations_for_image(target_ann["image_id"]), height, width)
    scores = perturbation_scores(role_df, target_id)

    for variant, saliency in maps.items():
        role_saliency = {role: float(saliency[roles[f"{role}_mask"]].mean()) for role in ROLES}
        drise_order = sorted(ROLES, key=role_saliency.get, reverse=True)
        perturbation_order = sorted(ROLES, key=scores.get, reverse=True)
        rows.append(
            {
                "target_ann_id": target_id,
                "variant": variant,
                **{f"drise_{role}": role_saliency[role] for role in ROLES},
                **{f"perturbation_{role}": scores[role] for role in ROLES},
                "drise_order": ">".join(drise_order),
                "perturbation_order": ">".join(perturbation_order),
                "drise_top_role": drise_order[0],
                "spearman": spearmanr([role_saliency[r] for r in ROLES], [scores[r] for r in ROLES]).statistic,
                "exact_order_agreement": drise_order == perturbation_order,
                "top_role_agreement": drise_order[0] == perturbation_order[0],
            }
        )

result_df = pd.DataFrame(rows)

summary = (
    result_df.groupby("variant")
    .agg(
        targets=("target_ann_id", "size"),
        drise_top_target=("drise_top_role", lambda s: (s == "target").sum()),
        drise_top_occluder=("drise_top_role", lambda s: (s == "occluder").sum()),
        drise_top_context=("drise_top_role", lambda s: (s == "context").sum()),
        positive_spearman=("spearman", lambda s: (s > 0).sum()),
        mean_spearman=("spearman", "mean"),
        median_spearman=("spearman", "median"),
        exact_order_agreement=("exact_order_agreement", "sum"),
        top_role_agreement=("top_role_agreement", "sum"),
    )
    .reindex(["simplified", "paper", "confidence"])
    .reset_index()
)

# How far the variants agree with each other on role order.
wide = result_df.pivot(index="target_ann_id", columns="variant", values="drise_order")
between = pd.DataFrame(
    [
        {"a": a, "b": b, "same_order": (wide[a] == wide[b]).sum(), "targets": len(wide)}
        for a, b in [("simplified", "paper"), ("simplified", "confidence"), ("paper", "confidence")]
    ]
)

result_df.to_csv(OUTPUT_DIR / "drise_faithful_per_target.csv", index=False)
summary.to_csv(OUTPUT_DIR / "drise_faithful_summary.csv", index=False)
between.to_csv(OUTPUT_DIR / "drise_variant_agreement.csv", index=False)

pd.set_option("display.width", 200)
print()
print("=" * 100)
print("D-RISE: SIMPLIFIED (step 20) vs PAPER-FAITHFUL VARIANTS, compared with KINS-role mask perturbation")
print("=" * 100)
print(summary.round(4).to_string(index=False))
print()
print(between.to_string(index=False))
print()
print(f"Saved to: {OUTPUT_DIR}")
