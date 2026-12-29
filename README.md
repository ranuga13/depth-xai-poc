# DORP-XAI proof of concept

Depth-consistent and occlusion-aware explanation of 2D object detectors.

The POC explains why **YOLO11n** detects partly occluded cars in KINS/KITTI. Each detection's surroundings are split into three physical roles:
- **target**: the car's visible pixels
- **occluder**: the foreground object hiding it
- **context**: a local window around it

The POC then measures how detection confidence and survival change when each role is masked or blurred. Roles come either from KINS annotations or entirely from predictions (YOLO11n-seg masks + Depth Anything V2 relative depth).

Documents:
- `FYP_interpretation.md`: results against the research questions, limitations and the claim-evidence map
- `FYP_methodology.md`: method definitions, pseudocode, frozen settings and the experiment list
- `FYP_implementation_roadmap_detailed.md`: step-by-step decision log (steps 1-30)
- `notes.md`: short progress notes, plus the changes made and why
- `results/final_figures/`, `results/final_tables/tables.md`: thesis figures and tables

## Setup

Python 3.14 on macOS, CPU. The reported results come from this setup (see Hardware below).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Main pinned packages: ultralytics 8.4.163, torch 2.14.0, transformers 5.27.1, opencv-python 5.0.0.93, numpy 2.4.6, pandas 3.0.6, scipy 1.18.1, pycocotools 2.0.11.

### Data (not in git)

```
data/
  annotations/update_train_2020.json   # KINS train annotations
  images/training/image_2/*.png        # KITTI left colour images
```

### Models (downloaded on first run, not in git)

- `yolo11n.pt` (detector being explained) and `yolo11n-seg.pt` (geometry): fetched by Ultralytics into the repo root.
- `depth-anything/Depth-Anything-V2-Small-hf`: fetched by Hugging Face into its cache.

## Running

Run every script from the repository root as a module: `python -m src.experiments.<script>`. Outputs go to `results/`.

Rebuild the results in this order. Later steps read earlier CSVs and caches.

| Step | Scripts | Main output |
|---|---|---|
| 13/16 KINS-role perturbation | `run_batch` | `results/batch_results.csv` |
| 14 manual review images | `validate_batch` | `results/batch_validation/` |
| 15 validated set (drops 4492, 7367) | `filter_validated_results` | `results/batch_results_validated.csv` |
| 16 analysis | `analyze_batch`, `analyze_per_target` | `results/aggregate_analysis/`, `results/per_target_analysis/` |
| 17 synthetic occlusion | `run_synthetic_occlusion`, `analyze_synthetic_occlusion` | `results/synthetic_occlusion_*` |
| 18 random baseline | `run_baseline`, `analyze_baseline_comparison`, `analyze_paired_baseline` | `results/random_baseline_results.csv` |
| 20 D-RISE (simplified) | `run_drise_batch`, `analyze_drise_batch_roles`, `analyze_drise_rank_correlation` | `results/drise_full/`, `results/drise_rank_analysis/` |
| 21 depth maps + depth order | `validate_depth_occluders_batch`, `validate_depth_order_pairs` | `results/depth_batch/` (cache, needed by 22-27) |
| 22 depth + KINS geometry roles | `validate_automatic_roles_batch`, `run_batch_auto_roles`, `compare_auto_vs_kins_roles` | `results/batch_results_auto_roles.csv` |
| 23 fully predicted roles | `validate_predicted_roles_batch` | `results/predicted_role_validation/` |
| 24 predicted-role perturbation | `run_batch_predicted_roles` | `results/batch_results_predicted_roles.csv` |
| 25 predicted vs KINS | `compare_predicted_vs_kins_roles` | `results/predicted_vs_kins_comparison/` |
| 26 aggregate | `analyze_final_aggregate` | `results/final_aggregate_analysis/` |
| 27A/B sensitivity | `run_role_inference_sensitivity`, `run_context_scale_sensitivity` | `results/role_inference_sensitivity/`, `results/context_scale_sensitivity/` |
| 27C held-out | `select_heldout_targets`, then manual review of `results/heldout/heldout_review.csv`, then `run_heldout_evaluation` | `results/heldout/` |
| 27D area-matched baseline | `run_area_matched_baseline` | `results/area_matched_baseline/` |
| 27E D-RISE (paper settings) | `run_drise_faithful` (about 1 h on CPU; maps cached) | `results/drise_faithful/` |
| 28 figures and tables | `make_final_figures` (CSV only), `make_example_figures` | `results/final_figures/`, `results/final_tables/` |

`src/experiments/test_*.py` and `run_single_target.py` are single-target development scripts, not part of the reported results.

## Hardware

- Results depend slightly on the device. The same code gives 37/40 correct occluders on the original NVIDIA GPU machine and 35/40 on the Mac CPU, because borderline threshold decisions flip (roadmap 23R).
- All committed results are Mac CPU re-baselines.
- Depth maps agree within 0.01% between devices. YOLO11n-seg confidences differ by up to about 2%.

## Scope

- One dataset (KINS/KITTI), one class (car) and one detector (YOLO11n).
- KINS is used to pick evaluation targets and as the reference for occluder correctness. The fully predicted pipeline does not use KINS geometry or occlusion order to infer roles.
- Picking targets directly from detector output on arbitrary images (a standalone demo) is not implemented.
