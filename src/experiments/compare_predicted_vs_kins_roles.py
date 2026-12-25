"""
Step 25: compare fully predicted role explanations (step 24) with
KINS reference roles (step 16) and depth-with-KINS-geometry roles (step 22).

Pairs on target_ann_id + role + perturbation_type. Only slots that were
evaluated in step 24 are paired; unavailable slots are counted, not compared.
Numeric differences use rows where both sides have a value (both survived).

Results are stratified by the step 23R occluder status (correct / wrong /
no_prediction), since target and context masks also depend on the predicted
geometry.

Ranking rule (declared): within a target and perturbation, roles are ranked
by confidence_change, largest drop first. A target/perturbation is comparable
only if all three roles have a numeric confidence_change in both sources;
rows where the detection did not survive make it non-comparable.

Run from the repository root:
    python -m src.experiments.compare_predicted_vs_kins_roles
"""

import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr


PREDICTED_PATH = "results/batch_results_predicted_roles.csv"
REFERENCES = {
    "kins": "results/batch_results_validated.csv",
    "auto": "results/batch_results_auto_roles.csv",
}
OUTPUT_DIR = Path("results/predicted_vs_kins_comparison")

KEYS = ["target_ann_id", "role", "perturbation_type"]
METRICS = ["confidence_change", "bbox_iou", "survived"]
ROLES = ["target", "occluder", "context"]


def pair_with_reference(predicted, reference):
    paired = predicted.merge(reference[KEYS + METRICS], on=KEYS, how="left", suffixes=("", "_ref"))
    assert paired["survived_ref"].notna().all(), "reference is missing slots"

    paired["abs_confidence_difference"] = (paired["confidence_change"] - paired["confidence_change_ref"]).abs()
    paired["abs_bbox_iou_difference"] = (paired["bbox_iou"] - paired["bbox_iou_ref"]).abs()
    paired["survival_agreement"] = paired["survived"] == paired["survived_ref"]
    return paired


def summarize(paired, by):
    return (
        paired.groupby(by)
        .agg(
            paired_slots=("survival_agreement", "size"),
            survival_agreement=("survival_agreement", "mean"),
            numeric_pairs=("abs_confidence_difference", "count"),
            mean_abs_confidence_difference=("abs_confidence_difference", "mean"),
            median_abs_confidence_difference=("abs_confidence_difference", "median"),
            mean_abs_bbox_iou_difference=("abs_bbox_iou_difference", "mean"),
        )
        .reset_index()
    )


def ranking_agreement(paired):
    rows = []

    for (target_id, perturbation_type), group in paired.groupby(["target_ann_id", "perturbation_type"]):
        group = group.set_index("role").reindex(ROLES)
        ours = group["confidence_change"]
        ref = group["confidence_change_ref"]
        comparable = ours.notna().all() and ref.notna().all()

        row = {
            "target_ann_id": target_id,
            "perturbation_type": perturbation_type,
            "occluder_validation_status": group["occluder_validation_status"].dropna().iloc[0],
            "comparable": comparable,
        }

        if comparable:
            row.update(
                predicted_order=">".join(ours.sort_values(ascending=False).index),
                reference_order=">".join(ref.sort_values(ascending=False).index),
                spearman=spearmanr(ours, ref).statistic,
            )
            row["top_role_agreement"] = row["predicted_order"].split(">")[0] == row["reference_order"].split(">")[0]
            row["exact_order_agreement"] = row["predicted_order"] == row["reference_order"]

        rows.append(row)

    return pd.DataFrame(rows)


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

predicted_all = pd.read_csv(PREDICTED_PATH)
predicted = predicted_all[predicted_all["inference_status"] == "evaluated"].copy()
predicted["survived"] = predicted["survived"].astype(bool)

unavailable = predicted_all[predicted_all["inference_status"] != "evaluated"]
print(f"Step 24 slots: {len(predicted_all)} | evaluated: {len(predicted)} | unavailable: {len(unavailable)}")
print(unavailable[KEYS + ["missing_reason"]].to_string(index=False))

for name, path in REFERENCES.items():

    paired = pair_with_reference(predicted, pd.read_csv(path))
    rankings = ranking_agreement(paired)

    by_role = summarize(paired, ["role", "perturbation_type"])
    by_status = summarize(paired, ["occluder_validation_status", "role"])
    overall = summarize(paired.assign(all="all"), ["all"]).drop(columns="all")

    comparable = rankings[rankings["comparable"]]
    ranking_summary = (
        comparable.groupby("perturbation_type")
        .agg(
            comparable=("comparable", "size"),
            top_role_agreement=("top_role_agreement", "mean"),
            exact_order_agreement=("exact_order_agreement", "mean"),
            mean_spearman=("spearman", "mean"),
            median_spearman=("spearman", "median"),
        )
        .reset_index()
    )
    ranking_summary["not_comparable"] = (
        rankings.groupby("perturbation_type")["comparable"].apply(lambda c: (~c).sum()).values
    )

    paired.to_csv(OUTPUT_DIR / f"paired_results_vs_{name}.csv", index=False)
    by_role.to_csv(OUTPUT_DIR / f"summary_by_role_vs_{name}.csv", index=False)
    by_status.to_csv(OUTPUT_DIR / f"summary_by_occluder_status_vs_{name}.csv", index=False)
    rankings.to_csv(OUTPUT_DIR / f"ranking_per_target_vs_{name}.csv", index=False)
    ranking_summary.to_csv(OUTPUT_DIR / f"ranking_summary_vs_{name}.csv", index=False)

    print()
    print("=" * 90)
    print(f"PREDICTED vs {name.upper()}")
    print("=" * 90)
    print(overall.round(6).to_string(index=False))
    print()
    print(by_role.round(6).to_string(index=False))
    print()
    print(by_status.round(6).to_string(index=False))
    print()
    print(ranking_summary.round(4).to_string(index=False))

print()
print(f"Saved to: {OUTPUT_DIR}")
