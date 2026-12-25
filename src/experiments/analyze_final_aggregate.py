"""
Step 26: final aggregate analysis.

Puts the role-perturbation results of the three role sources side by side:
    kins       KINS roles (step 16)
    auto       depth with KINS geometry (step 22)
    predicted  fully predicted roles (step 24)

and checks whether the target / context / occluder pattern persists,
in aggregate and per target. Mask and blur are always kept separate.

Denominators: "evaluated" counts slots that were run; survival is over
evaluated slots; confidence and bbox IoU are over surviving slots only.

Per-target effect rule (declared): the effect of a role is its
confidence_change; a lost detection counts as the strongest possible effect.
The top role is the role with the largest effect. Two or more lost
detections for the same target/perturbation make the top role a "tie".
Unavailable slots (step 24, no occluder prediction) are left out.

Run from the repository root:
    python -m src.experiments.analyze_final_aggregate
"""

import numpy as np
import pandas as pd
from pathlib import Path

from src.datasets.kins_loader import KINSLoader
from src.roles.scene_roles import build_scene_roles


SOURCES = {
    "kins": "results/batch_results_validated.csv",
    "auto": "results/batch_results_auto_roles.csv",
    "predicted": "results/batch_results_predicted_roles.csv",
}
ANNOTATION_PATH = "data/annotations/update_train_2020.json"
OUTPUT_DIR = Path("results/final_aggregate_analysis")

ROLES = ["target", "context", "occluder"]


def load(path):
    df = pd.read_csv(path)
    if "inference_status" in df:
        df = df[df["inference_status"] == "evaluated"].copy()
    df["survived"] = df["survived"].astype(bool)
    return df


def aggregate(df):
    return (
        df.groupby(["role", "perturbation_type"])
        .agg(
            evaluated=("survived", "size"),
            survived=("survived", "sum"),
            survival_rate=("survived", "mean"),
            numeric=("confidence_change", "count"),
            mean_confidence_change=("confidence_change", "mean"),
            median_confidence_change=("confidence_change", "median"),
            mean_bbox_iou=("bbox_iou", "mean"),
            median_bbox_iou=("bbox_iou", "median"),
        )
        .reindex(pd.MultiIndex.from_product([ROLES, ["mask", "blur"]], names=["role", "perturbation_type"]))
        .reset_index()
    )


def top_roles(df):
    effect = df["confidence_change"].where(df["survived"], np.inf)
    df = df.assign(effect=effect)
    rows = []

    for (target_id, perturbation_type), group in df.groupby(["target_ann_id", "perturbation_type"]):
        best = group[group["effect"] == group["effect"].max()]
        lost = group.loc[~group["survived"], "role"].tolist()
        rows.append(
            {
                "target_ann_id": target_id,
                "perturbation_type": perturbation_type,
                "roles_evaluated": len(group),
                "lost_roles": ",".join(lost),
                "top_role": best["role"].iloc[0] if len(best) == 1 else "tie",
            }
        )

    return pd.DataFrame(rows)


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

aggregates = []
tops = []

for name, path in SOURCES.items():
    df = load(path)
    aggregates.append(aggregate(df).assign(source=name))
    tops.append(top_roles(df).assign(source=name))

aggregate_df = pd.concat(aggregates, ignore_index=True)
top_df = pd.concat(tops, ignore_index=True)

# Role order by mean confidence change, per source and perturbation.
order_df = (
    aggregate_df.sort_values("mean_confidence_change", ascending=False)
    .groupby(["source", "perturbation_type"])["role"]
    .agg(">".join)
    .rename("role_order_by_mean_drop")
    .reset_index()
)

top_summary = (
    top_df.groupby(["source", "perturbation_type"])["top_role"]
    .value_counts()
    .unstack(fill_value=0)
    .reindex(columns=ROLES + ["tie"], fill_value=0)
    .reset_index()
)

# Per-target top role: predicted vs KINS, to list individual exceptions.
top_wide = top_df.pivot_table(
    index=["target_ann_id", "perturbation_type"], columns="source", values="top_role", aggfunc="first"
).reset_index()
top_wide["predicted_matches_kins"] = top_wide["predicted"] == top_wide["kins"]
exceptions = top_wide[(top_wide["kins"] != "target") | (top_wide["predicted"] != "target")]

# Mask area, predicted vs KINS: explains differences in role effects.
loader = KINSLoader(ANNOTATION_PATH)
predicted_areas = (
    load(SOURCES["predicted"])
    .query("perturbation_type == 'mask'")
    .pivot(index="target_ann_id", columns="role", values="mask_area")
)
kins_area_rows = []
for target_id in predicted_areas.index:
    target_ann = loader.get_annotation_by_id(target_id)
    image_info = loader.get_image(target_ann["image_id"])
    roles = build_scene_roles(
        target_ann,
        loader.get_annotations_for_image(target_ann["image_id"]),
        image_info["height"],
        image_info["width"],
    )
    kins_area_rows.append({"target_ann_id": target_id, **{r: int(roles[f"{r}_mask"].sum()) for r in ROLES}})
kins_areas = pd.DataFrame(kins_area_rows).set_index("target_ann_id")
area_ratio = (predicted_areas[ROLES] / kins_areas[ROLES]).add_suffix("_area_ratio")

aggregate_df.to_csv(OUTPUT_DIR / "aggregate_by_source.csv", index=False)
area_ratio.to_csv(OUTPUT_DIR / "mask_area_ratio_predicted_vs_kins.csv")
order_df.to_csv(OUTPUT_DIR / "role_order_by_source.csv", index=False)
top_df.to_csv(OUTPUT_DIR / "top_role_per_target.csv", index=False)
top_summary.to_csv(OUTPUT_DIR / "top_role_summary.csv", index=False)
top_wide.to_csv(OUTPUT_DIR / "top_role_kins_vs_predicted.csv", index=False)

pd.set_option("display.width", 200)

print("=" * 100)
print("AGGREGATE BY SOURCE")
print("=" * 100)
for perturbation_type in ["mask", "blur"]:
    print()
    print(
        aggregate_df[aggregate_df["perturbation_type"] == perturbation_type]
        .set_index(["role", "source"])
        .drop(columns="perturbation_type")
        .sort_index()
        .round(4)
        .to_string()
    )

print()
print("=" * 100)
print("ROLE ORDER BY MEAN CONFIDENCE DROP")
print("=" * 100)
print(order_df.to_string(index=False))

print()
print("=" * 100)
print("TOP ROLE PER TARGET (lost detection = strongest effect)")
print("=" * 100)
print(top_summary.to_string(index=False))

print()
for perturbation_type in ["mask", "blur"]:
    subset = top_wide[top_wide["perturbation_type"] == perturbation_type]
    print(
        f"{perturbation_type}: predicted top role matches KINS in "
        f"{subset['predicted_matches_kins'].sum()}/{len(subset)} targets"
    )

print()
print("=" * 100)
print("EXCEPTIONS (top role is not the target in KINS or predicted)")
print("=" * 100)
print(exceptions[["target_ann_id", "perturbation_type", "kins", "auto", "predicted"]].to_string(index=False))

print()
print("=" * 100)
print("MASK AREA RATIO, PREDICTED / KINS")
print("=" * 100)
print(area_ratio.agg(["median", "mean"]).round(3).to_string())

print()
print(f"Saved to: {OUTPUT_DIR}")
