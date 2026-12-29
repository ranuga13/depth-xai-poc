"""
Step 28: example image figures for the thesis.

    fig_example_roles          KINS vs fully predicted roles, with relative depth
    fig_example_perturbations  the six interventions on one target, with confidence
    fig_example_failures       wrong occluder, false occluder, no occluder, target not segmented
    fig_example_drise          paper-faithful D-RISE saliency with KINS role outlines

Runs YOLO11n / YOLO11n-seg on the chosen images (Mac). Depth and D-RISE maps
come from the caches written in steps 16, 27C and 27E.
Outputs: results/final_figures/*.png and *.pdf
"""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.datasets.kins_loader import KINSLoader
from src.detector.instance_deduplicator import deduplicate_instances
from src.detector.segmentation_matcher import match_target_to_segment_instance
from src.detector.target_matcher import match_target, xywh_to_xyxy
from src.detector.yolo_detector import YOLODetector
from src.detector.yolo_segmenter import YOLOSegmenter
from src.perturbation.perturb import blur_region, mask_region
from src.roles.predicted_role_inference import infer_roles_from_predicted_instances
from src.roles.scene_roles import build_scene_roles, polygon_to_mask

ANNOTATION_PATH = "data/annotations/update_train_2020.json"
IMAGE_DIR = Path("data/images/training/image_2")
DEPTH_DIRS = [Path("results/depth_batch"), Path("results/depth_heldout")]
DRISE_DIR = Path("results/drise_faithful/maps")
FIGURE_DIR = Path("results/final_figures")
MATCH_IOU = 0.30

ROLES = ["target", "occluder", "context"]
# Same role colours as make_final_figures.py.
ROLE_COLORS = {"target": "#257de0", "occluder": "#f47230", "context": "#00b894"}
REFERENCE_OUTLINE = "#191919"

ROLE_EXAMPLES = [68, 148]
PERTURBATION_EXAMPLE = 68
DRISE_EXAMPLES = [68, 4293]  # 4293: D-RISE ranks the occluder first
FAILURE_EXAMPLES = [
    (36732, "Wrong occluder (held-out)"),
    (52962, "False occluder on an unoccluded car (held-out)"),
    (4042, "No occluder: segmenter matched the occluder as the target (development)"),
    (93288, "Target not segmented (held-out)"),
]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "pdf.fonttype": 42})

loader = KINSLoader(ANNOTATION_PATH)
detector = YOLODetector("yolo11n.pt")
segmenter = YOLOSegmenter("yolo11n-seg.pt")


def hex_rgb(color):
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)


def load_target(target_id):
    ann = loader.get_annotation_by_id(target_id)
    image = cv2.imread(str(IMAGE_DIR / loader.get_image(ann["image_id"])["file_name"]))
    assert image is not None, target_id
    target_class = loader.get_category_name(ann["category_id"])
    match, _ = match_target(ann, target_class, detector.detect(image), MATCH_IOU)
    assert match is not None, f"{target_id}: no original detection"
    height, width = image.shape[:2]
    kins = build_scene_roles(ann, loader.get_annotations_for_image(ann["image_id"]), height, width)
    return ann, target_class, image, match, kins


def load_depth(target_id, shape):
    for directory in DEPTH_DIRS:
        path = directory / f"target_{target_id}_depth.npy"
        if path.exists():
            depth = np.load(path)
            return depth if depth.shape == shape else cv2.resize(depth, shape[::-1], interpolation=cv2.INTER_CUBIC)
    raise FileNotFoundError(f"no cached depth for {target_id}; run steps 16/27C first")


def predicted_roles(target_id, ann, target_class, image):
    instances, _ = deduplicate_instances(segmenter.segment(image))
    target_instance, _ = match_target_to_segment_instance(ann, target_class, instances, MATCH_IOU)
    if target_instance is None:
        return None
    height, width = image.shape[:2]
    return infer_roles_from_predicted_instances(target_instance, instances, load_depth(target_id, (height, width)), height, width)


def crop_box(ann, shape, scale=2.4):
    x1, y1, x2, y2 = xywh_to_xyxy(ann["a_bbox"])
    cx, cy, half_w, half_h = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * scale / 2, (y2 - y1) * scale / 2
    half_w = max(half_w, half_h * 1.6)  # keep panels landscape
    height, width = shape[:2]
    return (int(max(cx - half_w, 0)), int(max(cy - half_h, 0)), int(min(cx + half_w, width)), int(min(cy + half_h, height)))


def overlay(image, masks):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(float)
    for role, mask in masks.items():
        if mask is not None:
            rgb[mask] = 0.45 * rgb[mask] + 0.55 * hex_rgb(ROLE_COLORS[role])
    return rgb.astype(np.uint8)


def show(ax, rgb, box, title):
    x1, y1, x2, y2 = box
    ax.imshow(rgb[y1:y2, x1:x2])
    ax.set_title(title, loc="left")
    ax.axis("off")


def outline(ax, mask, box, color=REFERENCE_OUTLINE, style="--"):
    x1, y1, x2, y2 = box
    ax.contour(mask[y1:y2, x1:x2].astype(float), levels=[0.5], colors=[color], linewidths=1.4, linestyles=style)


def role_legend(fig, extra=()):
    handles = [matplotlib.patches.Patch(color=ROLE_COLORS[r], label=r) for r in ROLES] + list(extra)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.02))


def save(fig, name):
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"figure: {name}")


# ---------------------------------------------------------------- roles + depth

fig, axes = plt.subplots(len(ROLE_EXAMPLES), 4, figsize=(15, 2.3 * len(ROLE_EXAMPLES)))
for row, target_id in zip(axes, ROLE_EXAMPLES):
    ann, target_class, image, match, kins = load_target(target_id)
    predicted = predicted_roles(target_id, ann, target_class, image)
    assert predicted is not None and predicted["predicted_occluder"] is not None, target_id
    box = crop_box(ann, image.shape)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    show(row[0], rgb, box, f"Target {target_id}: YOLO11n detection (conf {match['confidence']:.2f})")
    x1, y1, x2, y2 = match["bbox"]
    row[0].add_patch(plt.Rectangle((x1 - box[0], y1 - box[1]), x2 - x1, y2 - y1, fill=False, color="white", linewidth=1.5))

    depth = load_depth(target_id, image.shape[:2])[box[1]:box[3], box[0]:box[2]]
    row[1].imshow(depth, cmap="Greys")
    row[1].set_title("Relative depth (darker = closer)", loc="left")
    row[1].axis("off")
    show(row[2], overlay(image, {"context": kins["context_mask"], "occluder": kins["occluder_mask"], "target": kins["target_mask"]}),
         box, "KINS roles (reference)")
    show(row[3], overlay(image, {"context": predicted["context_mask"], "occluder": predicted["occluder_mask"], "target": predicted["target_mask"]}),
         box, f"Fully predicted roles (occluder: {predicted['predicted_occluder']['class_name']})")
role_legend(fig)
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "fig_example_roles")

# ---------------------------------------------------------------- six interventions

ann, target_class, image, match, kins = load_target(PERTURBATION_EXAMPLE)
box = crop_box(ann, image.shape)
fig, axes = plt.subplots(3, 3, figsize=(13, 6.4))
show(axes[0, 0], cv2.cvtColor(image, cv2.COLOR_BGR2RGB), box, f"Original (conf {match['confidence']:.2f})")
show(axes[1, 0], overlay(image, {"context": kins["context_mask"], "occluder": kins["occluder_mask"], "target": kins["target_mask"]}),
     box, "KINS roles")
axes[2, 0].axis("off")
for column, (name, perturb) in enumerate([("mask", mask_region), ("blur", blur_region)], start=1):
    for row_index, role in enumerate(ROLES):
        perturbed = perturb(image, kins[f"{role}_mask"])
        new_match, _ = match_target(ann, target_class, detector.detect(perturbed), MATCH_IOU)
        result = f"conf {match['confidence']:.2f} -> {new_match['confidence']:.2f}" if new_match else "detection lost"
        ax = axes[row_index, column]
        show(ax, cv2.cvtColor(perturbed, cv2.COLOR_BGR2RGB), box, f"{role} {name}: {result}")
        outline(ax, kins[f"{role}_mask"], box, color=ROLE_COLORS[role], style="-")
fig.tight_layout()
save(fig, "fig_example_perturbations")

# ---------------------------------------------------------------- failures

fig, axes = plt.subplots(2, 2, figsize=(13, 5.6))
for ax, (target_id, label) in zip(axes.flat, FAILURE_EXAMPLES):
    ann, target_class, image, match, kins = load_target(target_id)
    box = crop_box(ann, image.shape, scale=3.0)
    predicted = predicted_roles(target_id, ann, target_class, image)
    if predicted is None:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()
        show(ax, rgb, box, f"{label}: {target_id}")
        x1, y1, x2, y2 = match["bbox"]
        ax.add_patch(plt.Rectangle((x1 - box[0], y1 - box[1]), x2 - x1, y2 - y1, fill=False, color="white", linewidth=1.5))
        continue
    show(ax, overlay(image, {"context": predicted["context_mask"], "occluder": predicted["occluder_mask"] if predicted["predicted_occluder"] else None,
                             "target": predicted["target_mask"]}), box, f"{label}: {target_id}")
    if kins["occluder_annotation"] is not None:
        height, width = image.shape[:2]
        outline(ax, polygon_to_mask(kins["occluder_annotation"]["i_segm"], height, width), box)
reference = matplotlib.lines.Line2D([], [], color=REFERENCE_OUTLINE, linestyle="--", label="KINS reference occluder")
role_legend(fig, [reference])
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, "fig_example_failures")

# ---------------------------------------------------------------- D-RISE

per_target = pd.read_csv("results/drise_faithful/drise_faithful_per_target.csv")
fig, axes = plt.subplots(1, len(DRISE_EXAMPLES), figsize=(13, 2.9))
for ax, target_id in zip(axes, DRISE_EXAMPLES):
    ann, target_class, image, match, kins = load_target(target_id)
    box = crop_box(ann, image.shape, scale=3.0)
    saliency = np.load(DRISE_DIR / f"target_{target_id}_paper.npy")
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min())
    row = per_target[(per_target["target_ann_id"] == target_id) & (per_target["variant"] == "paper")].iloc[0]
    show(ax, cv2.cvtColor(image, cv2.COLOR_BGR2RGB), box,
         f"Target {target_id}: D-RISE order {row['drise_order']}\nperturbation order {row['perturbation_order']}")
    ax.imshow(saliency[box[1]:box[3], box[0]:box[2]], cmap="Purples", alpha=0.6)
    for role in reversed(ROLES):  # target last: the context border runs along it
        outline(ax, kins[f"{role}_mask"], box, color=ROLE_COLORS[role], style="-")
role_legend(fig)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "fig_example_drise")
