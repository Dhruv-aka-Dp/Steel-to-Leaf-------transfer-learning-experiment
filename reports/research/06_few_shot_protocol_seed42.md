# Few-Shot Transfer Protocol — Seed 42

## Status — A, B, C1 and C2 complete

All four pathways are complete for 10, 25, 50 and 100 examples per class,
seed 42. The complete 16-run few-shot matrix has been validated with all
checkpoints, result JSON files, fixed 10,704-image test sets and 38-class
per-class metrics. C2 completed in 2026-11-27.

| A training samples per class | Total training images | Test accuracy | Balanced accuracy | Test macro-F1 | Best validation macro-F1 |
|---:|---:|---:|---:|---:|---:|
| 10 | 380 | 0.398075 | 0.395714 | 0.335822 | 0.322973 |
| 25 | 950 | 0.499253 | 0.457918 | 0.433698 | 0.428074 |
| 50 | 1,900 | 0.667788 | 0.652384 | 0.602708 | 0.569744 |
| 100 | 3,800 | 0.754951 | 0.751528 | 0.716778 | 0.709362 |

These are exploratory results from one seed on the original PlantVillage
split; they inherit the documented fallback leaf-group overlap caveat. The
test set was fixed and evaluated after validation-based checkpoint selection.
The per-run JSON files retain full per-class metrics and confusion matrices.

| B training samples per class | Total training images | Test accuracy | Balanced accuracy | Test macro-F1 | Best validation macro-F1 | Macro-F1 Δ vs A |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 380 | 0.765228 | 0.741274 | 0.718241 | 0.709929 | +0.382419 |
| 25 | 950 | 0.786528 | 0.787858 | 0.766113 | 0.754930 | +0.332415 |
| 50 | 1,900 | 0.892377 | 0.879152 | 0.873899 | 0.873037 | +0.271192 |
| 100 | 3,800 | 0.918442 | 0.911554 | 0.901325 | 0.894615 | +0.184548 |

On this fixed seed and split, B had higher macro-F1 than A at each sample
size, with the observed gap narrowing as more training samples were available.
This is descriptive, not a significance or multi-seed claim.

Paired comparison artifacts:

- [Overall A/B metrics CSV](../metrics/fewshot_AB_overall_metrics_seed_42.csv)
- [Per-class A/B metrics CSV](../metrics/fewshot_AB_per_class_metrics_seed_42.csv)
- [A/B comparison JSON](../metrics/fewshot_AB_comparison_seed_42.json)
- [Macro-F1 by shot count](../figures/fewshot_AB_macro_f1_seed_42.png)
- [Accuracy and balanced accuracy](../figures/fewshot_AB_accuracy_seed_42.png)
- [Per-class F1 heatmap](../figures/fewshot_AB_per_class_f1_seed_42.png)

| C1 training samples per class | Total training images | Test accuracy | Balanced accuracy | Test macro-F1 | Best validation macro-F1 | Macro-F1 Δ vs A | Macro-F1 Δ vs B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 380 | 0.316704 | 0.301628 | 0.243241 | 0.247238 | −0.092581 | −0.475000 |
| 25 | 950 | 0.542788 | 0.525922 | 0.493118 | 0.468187 | +0.059420 | −0.272995 |
| 50 | 1,900 | 0.520179 | 0.546198 | 0.501120 | 0.499434 | −0.101588 | −0.372779 |
| 100 | 3,800 | 0.731315 | 0.743331 | 0.691494 | 0.662040 | −0.025284 | −0.209832 |

With one seed, these results are noisy and non-monotonic across the 25- and
50-example settings. C1 is below B on macro-F1 at all sample sizes, and does
not show a consistent advantage over random initialization A. Treat these
outcomes as descriptive only; they do not establish that steel pretraining
harms few-shot transfer.

The full per-run JSON outputs contain all class metrics and confusion
matrices. An A/B/C1 aggregate is now generated for direct visual comparison:

- [A/B/C1 overall metrics CSV](../metrics/fewshot_ABC1_overall_metrics_seed_42.csv)
- [A/B/C1 per-class metrics CSV](../metrics/fewshot_ABC1_per_class_metrics_seed_42.csv)
- [A/B/C1 comparison JSON](../metrics/fewshot_ABC1_comparison_seed_42.json)
- [A/B/C1 macro-F1 by shot count](../figures/fewshot_ABC1_macro_f1_seed_42.png)
- [A/B/C1 accuracy and balanced accuracy](../figures/fewshot_ABC1_accuracy_seed_42.png)
- [A/B/C1 per-class F1 heatmap](../figures/fewshot_ABC1_per_class_f1_seed_42.png)

| C2 training samples per class | Total training images | Test accuracy | Balanced accuracy | Test macro-F1 | Best validation macro-F1 | Macro-F1 Δ vs A | Macro-F1 Δ vs B | Macro-F1 Δ vs C1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 380 | 0.395086 | 0.361621 | 0.326368 | 0.324966 | −0.009454 | −0.391873 | +0.083127 |
| 25 | 950 | 0.717582 | 0.713581 | 0.665135 | 0.669994 | +0.231437 | −0.100978 | +0.172017 |
| 50 | 1,900 | 0.830064 | 0.832771 | 0.800355 | 0.791722 | +0.197647 | −0.073544 | +0.299235 |
| 100 | 3,800 | 0.875374 | 0.872489 | 0.857906 | 0.844798 | +0.141128 | −0.043419 | +0.166412 |

C2 is below B at all four sizes, but above C1 at every size and above A at 25,
50 and 100 examples per class. This is consistent with steel pretraining being
helpful relative to random initialization C1/A, while ImageNet initialization
B remains strongest. These differences are descriptive and one-seed only.

Complete four-pathway artifacts:

- [Overall A/B/C1/C2 metrics CSV](../metrics/fewshot_overall_metrics_seed_42.csv)
- [Per-class A/B/C1/C2 metrics CSV](../metrics/fewshot_per_class_metrics_seed_42.csv)
- [A/B/C1/C2 comparison JSON](../metrics/fewshot_comparison_seed_42.json)
- [A/B/C1/C2 macro-F1 by shot count](../figures/fewshot_macro_f1_seed_42.png)
- [A/B/C1/C2 accuracy and balanced accuracy](../figures/fewshot_accuracy_seed_42.png)
- [A/B/C1/C2 per-class F1 heatmap](../figures/fewshot_per_class_f1_seed_42.png)

## Planned status before execution

The protocol was prepared for a 16-run matrix:
four pathways (A, B, C1, C2) crossed with 10, 25, 50, and 100 training images
per class. One seed (42) is used, matching the current exploratory scope; this
does not estimate between-seed variation.

## Locked design

- **Task:** all 38 PlantVillage classes.
- **Pathways:** random → PlantVillage (A); ImageNet → PlantVillage (B);
  random → NEU-CLS → PlantVillage (C1); ImageNet → NEU-CLS → PlantVillage (C2).
- **Sampling:** deterministic, class-wise, nested subsets from the training
  split. The 10-image subset is contained in the 25-image subset, and so on.
  The exact selected paths and SHA-256 values are saved in one sample manifest,
  shared across pathways.
- **Validation and test:** unchanged from the existing PlantVillage manifest;
  neither is sampled or used to select training images. Validation macro-F1
  selects the checkpoint; the test set is evaluated once after selection.
- **Training:** full fine-tuning, ResNet18, 224-pixel inputs, existing
  augmentation and ImageNet normalization; Adam, learning rate 0.001, weight
  decay 0.0001, batch size 64; maximum 10 epochs and patience 5; seed 42.
- **Steel initialization:** C1 and C2 load the saved seed-42 NEU-CLS backbone
  checkpoints and replace the six-class head with a newly initialized
  38-class head. A/B initialize from random/ImageNet respectively.
- **Metrics:** accuracy, balanced accuracy, macro precision/recall/F1,
  per-class metrics, and confusion matrix.

## Caveat and interpretation

The user elected to defer the candidate split-integrity remediation to
post-project work and continue with the original split. These few-shot results
will therefore be exploratory and inherit the documented fallback leaf-group
overlap caveat. Single-seed results also do not support claims about variability
or statistical significance.

## Reproducibility and outputs

- Configuration: `configs/experiments/few_shot.yaml`
- Deterministic runner: `src/steel_to_leaf/train_fewshot.py`
- Matrix launcher: `scripts/run_fewshot_matrix.sh`
- C2 sequential launcher: `scripts/run_fewshot_C2_seed42.sh`
- Selected training samples: `data/processed/few_shot_sample_manifest_seed_42.csv`
- Per-run logs: `experiments/logs/fewshot_{A,B,C1,C2}_{10,25,50,100}perclass_seed_42.log`
- Per-run checkpoints/results: `experiments/checkpoints/` and `reports/metrics/`
- Comparison tables/figures: generated by `scripts/compare_fewshot.py` for selected completed pathways.

The launcher is sequential, records progress, skips fully completed runs, and
stops on partial outputs rather than silently overwriting them. All 16 few-shot
runs and their complete checkpoint/result pairs have now been validated.

### Completed A artifacts

- Results: `reports/metrics/fewshot_A_{10,25,50,100}perclass_seed_42.json`
- Checkpoints: `experiments/checkpoints/fewshot_A_{10,25,50,100}perclass_seed_42.pt`
- Logs: `experiments/logs/fewshot_A_{10,25,50,100}perclass_seed_42.log`

### Completed B artifacts

- Results: `reports/metrics/fewshot_B_{10,25,50,100}perclass_seed_42.json`
- Checkpoints: `experiments/checkpoints/fewshot_B_{10,25,50,100}perclass_seed_42.pt`
- Logs: `experiments/logs/fewshot_B_{10,25,50,100}perclass_seed_42.log`
- The prior partial B/10 log was replaced by the completed run's log.
- C1 and C2 have completed.

### Completed C1 artifacts

- Results: `reports/metrics/fewshot_C1_{10,25,50,100}perclass_seed_42.json`
- Checkpoints: `experiments/checkpoints/fewshot_C1_{10,25,50,100}perclass_seed_42.pt`
- Logs: `experiments/logs/fewshot_C1_{10,25,50,100}perclass_seed_42.log`

### Completed C2 artifacts

- Results: `reports/metrics/fewshot_C2_{10,25,50,100}perclass_seed_42.json`
- Checkpoints: `experiments/checkpoints/fewshot_C2_{10,25,50,100}perclass_seed_42.pt`
- Logs: `experiments/logs/fewshot_C2_{10,25,50,100}perclass_seed_42.log`
