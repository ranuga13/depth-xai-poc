"""
Step 28: final figures and tables from the committed result CSVs.

No model is run here. Every number comes from a CSV written by an earlier step,
so the figures always match the committed results.

Rules (roadmap 28):
- one colour per role in every figure (target / occluder / context)
- denominators shown; unavailable or lost detections are never plotted as zero
- confidence drops are means over detections that survived, and say so

Outputs:
- results/final_figures/*.png (200 dpi) and *.pdf (vector)
- results/final_tables/tables.md and one CSV per table
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

FIGURE_DIR = Path("results/final_figures")
TABLE_DIR = Path("results/final_tables")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

ROLES = ["target", "occluder", "context"]
# Validated categorical slots 1-3 (dataviz reference palette); two are below 3:1
# contrast on white, so every bar carries a text label.
ROLE_COLORS = {"target": "#257de0", "occluder": "#f47230", "context": "#00b894"}
STATUS_COLORS = {"good": "#0aac23", "critical": "#dc3c3d", "warning": "#fbb315", "neutral": "#9c9c9c"}
NEUTRAL_SERIES = "#4a4a4a"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def save(fig, name):
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"figure: {name}")


tables = []


def add_table(name, title, df, note=""):
    df.to_csv(TABLE_DIR / f"{name}.csv", index=False)
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    tables.append("\n".join([f"## {title}", "", header, rule, *rows, "", note]).rstrip() + "\n")
    print(f"table: {name}")


def pct(x):
    return f"{100 * x:.1f}%"


# ---------------------------------------------------------------- inputs

aggregate = pd.read_csv("results/final_aggregate_analysis/aggregate_by_source.csv")
heldout_summary = pd.read_csv("results/heldout/heldout_perturbation_summary.csv")
heldout_roles = pd.read_csv("results/heldout/heldout_role_validation.csv")
heldout_review = pd.read_csv("results/heldout/heldout_review.csv", dtype=str)
synthetic = pd.read_csv("results/synthetic_occlusion_analysis/synthetic_occlusion_summary.csv")
dev_predicted_roles = pd.read_csv("results/predicted_role_validation/predicted_role_validation.csv")
dev_auto_roles = pd.read_csv("results/automatic_role_validation/automatic_role_validation.csv")
context_scale = pd.read_csv("results/context_scale_sensitivity/context_scale_summary.csv")
sensitivity = pd.read_csv("results/role_inference_sensitivity/sensitivity_summary.csv")
paired = pd.read_csv("results/predicted_vs_kins_comparison/paired_results_vs_kins.csv")
paired_summary = pd.read_csv("results/predicted_vs_kins_comparison/summary_by_role_vs_kins.csv")
ranking_summary = pd.read_csv("results/predicted_vs_kins_comparison/ranking_summary_vs_kins.csv")
area_matched = pd.read_csv("results/area_matched_baseline/area_matched_summary.csv")
drise = pd.read_csv("results/drise_faithful/drise_faithful_summary.csv")

heldout_occluded = heldout_summary[heldout_summary["group"] == "occluded"].drop(columns="group")
SOURCES = [
    ("Dev: KINS roles (16)", aggregate[aggregate["source"] == "kins"]),
    ("Dev: depth + KINS geometry (22)", aggregate[aggregate["source"] == "auto"]),
    ("Dev: fully predicted (24)", aggregate[aggregate["source"] == "predicted"]),
    ("Held-out: KINS roles (27C)", heldout_occluded[heldout_occluded["source"] == "kins"]),
    ("Held-out: fully predicted (27C)", heldout_occluded[heldout_occluded["source"] == "predicted"]),
]
for label, frame in SOURCES:
    assert len(frame) == 6, f"{label}: expected 6 role x perturbation rows, got {len(frame)}"


def lookup(frame, role, perturbation):
    row = frame[(frame["role"] == role) & (frame["perturbation_type"] == perturbation)]
    assert len(row) == 1
    return row.iloc[0]


# ---------------------------------------------------------------- figure: role effects

def role_effect_figure(name, value_column, ylabel, fmt, ylim, count_column, count_label):
    fig, axes = plt.subplots(2, len(SOURCES), figsize=(13, 5.4), sharey=True)
    for row_index, perturbation in enumerate(["mask", "blur"]):
        for col_index, (label, frame) in enumerate(SOURCES):
            ax = axes[row_index, col_index]
            rows = [lookup(frame, role, perturbation) for role in ROLES]
            values = [r[value_column] for r in rows]
            x = np.arange(len(ROLES))
            ax.bar(x, values, width=0.62, color=[ROLE_COLORS[r] for r in ROLES], edgecolor="white", linewidth=2)
            ax.axhline(0, color="#9c9c9c", linewidth=0.8)
            for xi, value in zip(x, values):
                offset = 0.012 * (ylim[1] - ylim[0])
                ax.text(xi, value + offset if value >= 0 else value - offset, fmt(value),
                        ha="center", va="bottom" if value >= 0 else "top", fontsize=8, color=TEXT)
            ax.set_xticks(x, [f"{role}\n{count_label}={int(r[count_column])}" for role, r in zip(ROLES, rows)], fontsize=7.5)
            ax.set_ylim(*ylim)
            if row_index == 0:
                ax.set_title(label, fontsize=8.5)
            if col_index == 0:
                ax.set_ylabel(f"{perturbation.upper()}\n{ylabel}")
    fig.tight_layout()
    save(fig, name)


role_effect_figure(
    "fig_role_survival",
    "survival_rate",
    "detection survival",
    lambda v: f"{100 * v:.0f}%",
    (0, 1.12),
    "evaluated",
    "n",
)
role_effect_figure(
    "fig_role_confidence_drop",
    "mean_confidence_change",
    "mean confidence drop\n(surviving detections)",
    lambda v: f"{v:.3f}",
    (-0.06, 0.27),
    "numeric",
    "n",
)

# ---------------------------------------------------------------- figure: synthetic occlusion

fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
x = synthetic["synthetic_occlusion_percent"]
for ax, column, label, scale in [
    (axes[0], "survival_rate", "detection survival (%)", 1),
    (axes[1], "mean_confidence_change", "mean confidence drop\n(surviving detections)", 1),
    (axes[2], "mean_bbox_iou", "mean bbox IoU vs original\n(surviving detections)", 1),
]:
    ax.plot(x, synthetic[column] * scale, color=NEUTRAL_SERIES, linewidth=2, marker="o", markersize=5)
    for xi, yi in zip(x, synthetic[column] * scale):
        ax.annotate(f"{yi:.0f}" if column == "survival_rate" else f"{yi:.2f}", (xi, yi),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [f"{v:.0f}%" for v in x])
    ax.set_xlabel("synthetic occlusion of the target")
    ax.set_ylabel(label)
    ax.margins(y=0.2)
axes[0].set_title(f"n = {int(synthetic['num_samples'].iloc[0])} targets per level", loc="left", fontsize=8.5, color=TEXT_SECONDARY)
fig.tight_layout()
save(fig, "fig_synthetic_occlusion")

# ---------------------------------------------------------------- figure + table: occluder selection

def status_counts(frame, order):
    counts = frame["status"].value_counts()
    unexpected = set(counts.index) - set(order)
    assert not unexpected, unexpected
    return [int(counts.get(s, 0)) for s in order]


OCCLUDED_ORDER = ["correct", "wrong", "no_prediction", "target_match_failed"]
UNOCCLUDED_ORDER = ["no_occluder", "false_occluder", "target_match_failed"]
STATUS_STYLE = {
    "correct": ("correct occluder", "good"),
    "no_occluder": ("correctly no occluder", "good"),
    "wrong": ("wrong occluder", "critical"),
    "false_occluder": ("false occluder", "critical"),
    "no_prediction": ("no occluder predicted", "warning"),
    "target_match_failed": ("target not segmented", "neutral"),
}
selection_rows = [
    ("Dev, depth + KINS geometry (22)", dev_auto_roles, ["correct", "wrong"]),
    ("Dev, fully predicted (23)", dev_predicted_roles, OCCLUDED_ORDER),
    ("Held-out occluded (27C)", heldout_roles[heldout_roles["group"] == "occluded"], OCCLUDED_ORDER),
    ("Held-out unoccluded (27C)", heldout_roles[heldout_roles["group"] == "unoccluded"], UNOCCLUDED_ORDER),
]

fig, ax = plt.subplots(figsize=(9, 2.9))
ax.grid(axis="x")
ax.grid(axis="y", visible=False)
for y, (label, frame, order) in enumerate(reversed(selection_rows)):
    counts = status_counts(frame, order)
    total = sum(counts)
    left = 0
    for status, count in zip(order, counts):
        if count == 0:
            continue
        text, style = STATUS_STYLE[status]
        share = count / total
        ax.barh(y, share, left=left, height=0.6, color=STATUS_COLORS[style], edgecolor="white", linewidth=2)
        if share >= 0.035:
            ax.text(left + share / 2, y, str(count), ha="center", va="center", fontsize=8,
                    color="white" if style in ("good", "critical") else TEXT)
        left += share
    ax.text(1.01, y, f"n = {total}", va="center", fontsize=8, color=TEXT_SECONDARY)
ax.set_yticks(range(len(selection_rows)), [r[0] for r in reversed(selection_rows)])
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("share of targets")
legend_items = [("good", "correct (occluder, or no occluder when unoccluded)"), ("critical", "wrong / false occluder"),
                ("warning", "no occluder predicted"), ("neutral", "target not segmented")]
ax.legend([matplotlib.patches.Patch(color=STATUS_COLORS[k]) for k, _ in legend_items], [t for _, t in legend_items],
          ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, handlelength=1)
fig.tight_layout()
save(fig, "fig_occluder_selection")

selection_table = []
for label, frame, order in selection_rows:
    counts = dict(zip(order, status_counts(frame, order)))
    total = sum(counts.values())
    good = counts.get("correct", counts.get("no_occluder", 0))
    predicted = total - counts.get("no_prediction", 0) - counts.get("target_match_failed", 0)
    selection_table.append(
        {
            "evaluation set": label,
            "targets": total,
            "correct": f"{good} ({pct(good / total)})",
            "correct when a prediction exists": f"{good}/{predicted} ({pct(good / predicted)})",
            "other outcomes": ", ".join(f"{STATUS_STYLE[s][0]} {c}" for s, c in counts.items() if s not in ("correct", "no_occluder") and c),
        }
    )
add_table(
    "table_role_inference_accuracy",
    "Occluder selection accuracy",
    pd.DataFrame(selection_table),
    "Correct = bbox IoU or mask IoU >= 0.50 against the KINS reference occluder. Unoccluded: correct = no occluder predicted. "
    "Development targets (40) were used to set the thresholds; the held-out figures are the unbiased estimate. "
    "For the unoccluded row, the second column excludes only targets that were not segmented.",
)

# ---------------------------------------------------------------- figure: context window scale

fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
for ax, perturbation in zip(axes, ["mask", "blur"]):
    frame = context_scale[context_scale["perturbation_type"] == perturbation]
    for source, style, label in [("kins", "-", "KINS roles"), ("predicted", "--", "fully predicted")]:
        series = frame[frame["source"] == source].sort_values("context_scale")
        ax.plot(series["context_scale"], series["mean_confidence_change"], linestyle=style, color=ROLE_COLORS["context"],
                linewidth=2, marker="o", markersize=5)
        last = series.iloc[-1]
        ax.annotate(label, (last["context_scale"], last["mean_confidence_change"]), textcoords="offset points",
                    xytext=(6, 0), va="center", fontsize=8, color=TEXT)
    ax.axhline(0, color="#9c9c9c", linewidth=0.8)
    ax.axvline(1.5, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
    ax.text(1.5, 0.095, " frozen 1.5", fontsize=8, color=TEXT_SECONDARY)
    ax.set_title(f"Context {perturbation}", loc="left")
    ax.set_xlabel("context window scale (x target box)")
    ax.set_xticks(sorted(context_scale["context_scale"].unique()))
    ax.set_xlim(0.9, 3.0)
axes[0].set_ylabel("mean confidence drop\n(surviving detections)")
axes[0].set_ylim(-0.07, 0.11)
fig.tight_layout()
save(fig, "fig_context_scale")

# ---------------------------------------------------------------- figure: threshold sensitivity

parameters = list(sensitivity["parameter"].unique())
fig, axes = plt.subplots(2, 4, figsize=(12, 5), sharey=True)
for ax, parameter in zip(axes.flat, parameters):
    frame = sensitivity[sensitivity["parameter"] == parameter].reset_index(drop=True)
    x = np.arange(len(frame))
    ax.plot(x, frame["correct"], color=NEUTRAL_SERIES, linewidth=2, marker="o", markersize=4)
    frozen = frame.index[frame["is_frozen"]]
    ax.plot(x[frozen], frame.loc[frozen, "correct"], linestyle="none", marker="o", markersize=8,
            markerfacecolor="white", markeredgecolor=TEXT, markeredgewidth=1.5)
    ax.set_xticks(x, [f"{v:g}" for v in frame["value"]], rotation=45, fontsize=7)
    ax.set_title(parameter, fontsize=8.5)
    ax.set_ylim(0, 42)
for ax in axes[:, 0]:
    ax.set_ylabel("correct occluders (of 40)")
fig.text(0.01, -0.01, "Open circle = frozen value. One setting varied at a time; development targets (Mac).",
         fontsize=8, color=TEXT_SECONDARY)
fig.tight_layout()
save(fig, "fig_threshold_sensitivity")

# ---------------------------------------------------------------- figure: predicted minus KINS, paired

both = paired[(paired["survived"] == True) & (paired["survived_ref"] == True)].copy()  # noqa: E712
both["difference"] = both["confidence_change"] - both["confidence_change_ref"]
rng = np.random.default_rng(28)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, perturbation in zip(axes, ["mask", "blur"]):
    medians = {}
    for xi, role in enumerate(ROLES):
        values = both[(both["role"] == role) & (both["perturbation_type"] == perturbation)]["difference"].to_numpy()
        ax.scatter(xi + rng.uniform(-0.18, 0.18, len(values)), values, s=16, color=ROLE_COLORS[role], alpha=0.75,
                   edgecolor="white", linewidth=0.5)
        medians[role] = np.median(values)
        ax.plot([xi - 0.28, xi + 0.28], [medians[role]] * 2, color=TEXT, linewidth=2)
    total_slots = paired[(paired["perturbation_type"] == perturbation)].groupby("role").size()
    counts = both[both["perturbation_type"] == perturbation].groupby("role").size()
    ax.set_xticks(range(3), [f"{r}\nmedian {medians[r]:+.3f}\n{counts.get(r, 0)} of {total_slots[r]} paired" for r in ROLES], fontsize=8)
    ax.axhline(0, color="#9c9c9c", linewidth=0.8)
    ax.set_title(f"{perturbation} (black bar = median; above 0 = predicted roles drop confidence more)", loc="left", fontsize=8.5)
    ax.set_xlim(-0.5, 2.5)
axes[0].set_ylabel("confidence drop: predicted - KINS roles\n(both detections survived)")
fig.tight_layout()
save(fig, "fig_predicted_vs_kins_paired")

# ---------------------------------------------------------------- tables

heldout_valid = heldout_review["overall"].str.strip().str.lower() == "valid"
sample_table = pd.DataFrame(
    [
        {"set": "Development", "screened": 50, "YOLO11n matched": pd.read_csv("results/batch_results.csv")["target_ann_id"].nunique(),
         "manually validated": pd.read_csv("results/batch_results_validated.csv")["target_ann_id"].nunique(),
         "selection": "step 13 filter: car, occlusion 0.20-0.60, size limits; first 50 by annotation order"},
        {"set": "Held-out, occluded", "screened": int((heldout_review["group"] == "occluded").sum()), "YOLO11n matched": int((heldout_review["group"] == "occluded").sum()),
         "manually validated": int((heldout_valid & (heldout_review["group"] == "occluded")).sum()),
         "selection": "same filter, images with none of the 50 development targets, one per image, seed 27"},
        {"set": "Held-out, unoccluded", "screened": int((heldout_review["group"] == "unoccluded").sum()), "YOLO11n matched": int((heldout_review["group"] == "unoccluded").sum()),
         "manually validated": int((heldout_valid & (heldout_review["group"] == "unoccluded")).sum()),
         "selection": "occlusion <= 0.02, no KINS occluder, same size limits"},
    ]
)
add_table("table_sample_selection", "Sample selection", sample_table,
          "Held-out candidates were drawn only among targets YOLO11n matches, so the two columns are equal there.")

# shortcut: copied from FROZEN in run_role_inference_sensitivity.py (importing it would run the sweep); update both together.
config_table = pd.DataFrame(
    [
        ("Explained detector", "YOLO11n (yolo11n.pt)"),
        ("Geometry provider", "YOLO11n-seg (yolo11n-seg.pt), retina_masks=True"),
        ("Depth", "Depth Anything V2 Small (relative; larger = closer)"),
        ("Target match IoU (detector and segmenter)", "0.30"),
        ("Instance deduplication", "bbox IoU 0.80 and mask IoU 0.70"),
        ("Candidate region scale", "1.35 x target box"),
        ("Min bbox overlap ratio", "0.01"),
        ("Max normalized gap", "0.36"),
        ("Min depth difference", "0.05"),
        ("Context window", "1.5 x target box, excluding target and occluder"),
        ("Perturbations", "black mask; Gaussian blur 31 x 31"),
        ("Survival", "same-class detection with IoU >= 0.30 against the target box"),
        ("Occluder correctness (evaluation only)", "bbox IoU or mask IoU >= 0.50 vs KINS occluder"),
        ("Hardware", "Apple Mac, CPU inference (all reported results re-baselined there)"),
    ],
    columns=["setting", "value"],
)
add_table("table_configuration", "Frozen configuration", config_table)

intervention_rows = []
for role in ROLES:
    for perturbation in ["mask", "blur"]:
        row = {"role": role, "perturbation": perturbation}
        for label, frame in SOURCES:
            r = lookup(frame, role, perturbation)
            row[label] = f"{pct(r['survival_rate'])} / {r['mean_confidence_change']:.3f} (n={int(r['evaluated'])})"
        intervention_rows.append(row)
add_table("table_intervention_metrics", "Role intervention metrics", pd.DataFrame(intervention_rows),
          "Cell = detection survival / mean confidence drop over surviving detections (n = evaluated slots). "
          "Unavailable slots (no predicted occluder) are excluded from n, not counted as zero.")

agreement = paired_summary.merge(ranking_summary, on="perturbation_type", how="left")
agreement_table = pd.DataFrame(
    {
        "role": paired_summary["role"],
        "perturbation": paired_summary["perturbation_type"],
        "paired slots": paired_summary["paired_slots"],
        "survival agreement": paired_summary["survival_agreement"].map(pct),
        "mean abs confidence difference": paired_summary["mean_abs_confidence_difference"].map("{:.3f}".format),
        "numeric pairs": paired_summary["numeric_pairs"],
    }
)
add_table("table_predicted_vs_kins_agreement", "Predicted vs KINS roles: paired agreement", agreement_table)
add_table(
    "table_predicted_vs_kins_ranking",
    "Predicted vs KINS roles: role ranking agreement",
    pd.DataFrame(
        {
            "perturbation": ranking_summary["perturbation_type"],
            "comparable targets": ranking_summary["comparable"],
            "same top role": ranking_summary["top_role_agreement"].map(pct),
            "same full order": ranking_summary["exact_order_agreement"].map(pct),
            "mean Spearman": ranking_summary["mean_spearman"].map("{:.2f}".format),
            "not comparable": ranking_summary["not_comparable"],
        }
    ),
    "Comparable = all three roles survive in both sources. Chance: 33% top role, 17% full order.",
)

robustness = []
for parameter in parameters:
    frame = sensitivity[sensitivity["parameter"] == parameter]
    frozen = frame[frame["is_frozen"]]["correct"].iloc[0]
    robustness.append(
        {"check": f"27A {parameter}", "range tested": f"{frame['value'].min():g}-{frame['value'].max():g}",
         "result": f"correct occluders {frame['correct'].min()}-{frame['correct'].max()} of 40 (frozen {frozen})"}
    )
mask_scale = context_scale[context_scale["perturbation_type"] == "mask"]
for source in ["kins", "predicted"]:
    s = mask_scale[mask_scale["source"] == source].set_index("context_scale")["mean_confidence_change"]
    robustness.append(
        {"check": f"27B context scale, mask, {source}", "range tested": "1.0-2.5",
         "result": "; ".join(f"{k:g}: {v:+.3f}" for k, v in s.items())}
    )
for r in area_matched.itertuples():
    robustness.append(
        {"check": f"27D area-matched random, {r.source} {r.role}", "range tested": "10 seeded draws per target",
         "result": f"role beats random {r.role_beats_random}/{r.targets}; mean drop {r.role_mean_confidence_change:.3f} vs {r.random_mean_confidence_change:.3f}; p={r.wilcoxon_p:.3f}"}
    )
for r in drise.itertuples():
    robustness.append(
        {"check": f"27E D-RISE {r.variant}", "range tested": "40 targets",
         "result": f"target top {r.drise_top_target}/40; positive Spearman {r.positive_spearman}/40; mean Spearman {r.mean_spearman:.2f}; exact order {r.exact_order_agreement}/40"}
    )
add_table("table_robustness", "Robustness checks (step 27)", pd.DataFrame(robustness),
          "27D occluder and context comparisons are confounded: same-area random patches usually cover the target.")

(TABLE_DIR / "tables.md").write_text(
    "# Final tables (generated by src/experiments/make_final_figures.py)\n\n" + "\n".join(tables)
)
print(f"Saved to: {FIGURE_DIR} and {TABLE_DIR}")
