# Four-Pathway PlantVillage Comparison — Seed 42

## Scope and protocol

This report compares the four primary ResNet18 pathways on the PlantVillage target task:

- **A:** random initialization → PlantVillage
- **B:** ImageNet initialization → PlantVillage
- **C1:** random initialization → NEU-CLS steel pretraining → PlantVillage
- **C2:** ImageNet initialization → NEU-CLS steel pretraining → PlantVillage

All four use seed 42 and the same 38-class PlantVillage test partition. The comparison script verified equal per-class test support across reports: **10,704 images and 38 classes**. Model checkpoints were selected by validation macro-F1, and test results were generated after selection.

This is a **single-seed exploratory comparison**. It has no across-seed uncertainty estimate and does not establish statistical significance.

## Overall PlantVillage test metrics

| Pathway | Initialization and source training | Accuracy | Balanced accuracy | Macro precision | Macro recall | **Macro-F1** |
|---|---|---:|---:|---:|---:|---:|
| A | Random; no source training | 0.942358 | 0.914210 | 0.935061 | 0.914210 | 0.916304 |
| B | ImageNet; no steel training | **0.969638** | **0.957347** | **0.965230** | **0.957347** | **0.959446** |
| C1 | Random → NEU-CLS | 0.957119 | 0.944802 | 0.948813 | 0.944802 | 0.945460 |
| C2 | ImageNet → NEU-CLS | 0.966087 | 0.952053 | 0.957005 | 0.952053 | 0.949312 |

## Planned contrasts

Macro-F1 is the primary metric. Differences below are absolute percentage points:

| Contrast | Macro-F1 comparison | Difference | Seed-42 observation |
|---|---:|---:|---|
| Steel pretraining from random initialization: C1 − A | 0.945460 − 0.916304 | **+2.92 pp** | Higher for C1 |
| Steel pretraining after ImageNet initialization: C2 − B | 0.949312 − 0.959446 | **−1.01 pp** | Lower for C2 |
| ImageNet initialization without steel: B − A | 0.959446 − 0.916304 | **+4.31 pp** | Higher for B |
| ImageNet initialization after steel pretraining: C2 − C1 | 0.949312 − 0.945460 | **+0.39 pp** | Slightly higher for C2 |

On this seed, steel pretraining is associated with a higher score from random initialization, but not after ImageNet initialization. That pattern is descriptive only; it is not evidence that steel pretraining generally helps or harms.

## Per-class notes

- C1 had higher F1 than A on 25 of 38 classes; lower on 13.
- C2 had higher F1 than B on 15 classes; lower on 22; one was unchanged.
- For C1 − A, the largest changes included Potato healthy (+0.442), Tomato mosaic virus (+0.112), Pepper bell bacterial spot (+0.090), and Tomato early blight (+0.085).
- For C2 − B, the largest gains included Potato early blight (+0.062), Tomato leaf mold (+0.056), and Tomato Septoria leaf spot (+0.056). The largest drops included Raspberry healthy (−0.292), Cherry healthy (−0.139), and Potato healthy (−0.074).

Potato healthy has only 32 test examples, so its relatively large per-class swings should be interpreted especially cautiously.

## Plots

![Overall test metrics for all four pathways](../figures/four_pathway_overall_metrics_seed_42.png)

![Per-class F1 scores for all four pathways](../figures/four_pathway_per_class_f1_seed_42.png)

![Steel-pretraining effect from random initialization, C1 minus A](../figures/four_pathway_steel_effect_random_seed_42.png)

![Steel-pretraining effect from ImageNet initialization, C2 minus B](../figures/four_pathway_steel_effect_imagenet_seed_42.png)

![Row-normalized PlantVillage confusion matrices for all four pathways](../figures/four_pathway_confusion_matrices_seed_42.png)

Confusion-matrix axes use the sorted class order recorded in the comparison JSON.

## Complete machine-readable outputs

- `reports/metrics/four_pathway_comparison_seed_42.json` — overall metrics, contrasts, validation-best epochs, and confusion-matrix class order.
- `reports/metrics/four_pathway_overall_metrics_seed_42.csv` — overall test metrics.
- `reports/metrics/four_pathway_per_class_metrics_seed_42.csv` — support, precision, recall and F1 for all 38 classes across all four runs, plus C1 − A and C2 − B F1 differences.
- `scripts/compare_four_pathways.py` — reproducible plot/table generation.

## Source experiment records

- A: `reports/metrics/experiment_A_seed_42.json`
- B: `reports/metrics/experiment_B_seed_42.json`
- C1: `reports/metrics/experiment_C1_seed_42.json`
- C2: `reports/metrics/experiment_C2_seed_42.json`

Each source report contains its training history, per-class test metrics, and confusion matrix.

## Subsequent dataset-integrity finding

A follow-up audit after this comparison found **222 fallback leaf-ID groups (523 images) crossing the train/validation/test partitions**, including groups shared by the published test set and training or validation. The earlier zero-overlap check covered only IDs present in the leaf map, not the fallback IDs. Some of these source-name groups contain highly similar repeated images; their effect is not resolved.

The user elected to defer retraining because the candidate split changes 301 of 54,300 records overall. These seed-42 results remain the current **exploratory** comparison, not a confirmed leakage-free, independent-leaf test estimate. The metric impact is unknown without a matched rerun; the small record-count difference alone cannot establish that the effect is negligible. The candidate split is preserved for possible future confirmatory work. See [the dataset-integrity follow-up](./05_dataset_integrity_followup.md) and its review artifacts.

## Interpretation limitations

- This is one seed only; there is no across-seed uncertainty estimate or significance test.
- The test results are conditional on this split and training configuration.
- Fallback leaf-ID groups cross from published test to training/validation, and 16 exact duplicate groups remain inside individual partitions. See [the integrity follow-up](./05_dataset_integrity_followup.md).
- A higher metric in this benchmark should not be generalized to field conditions or other datasets without external evaluation.
