# STEEL → LEAF — Research Design v1

## Historical status

This is the original design record from 2026-11-26. Its implementation
subsequently progressed to the seed-42 exploratory experiments and analyses;
see the [portfolio research summary](./portfolio_summary.md) for current
results and limitations.

This document defines the initial scientific design and should not be read as
the current project status.

## Objective

Determine whether visual representations learned through six-class supervised steel surface-defect classification transfer to PlantVillage plant-disease classification.

## Primary model

- Architecture: ResNet18
- Input: three-channel RGB
- Target task: all 38 PlantVillage crop-disease classes
- Primary metric: macro-F1
- Required secondary metrics: accuracy, balanced accuracy, macro precision, macro recall, per-class precision/recall/F1, confusion matrix

## Four primary pathways

| ID | Target initialization | Source training | Target task |
|---|---|---|---|
| A | Random | None | PlantVillage |
| B | ImageNet | None | PlantVillage |
| C1 | Random | NEU-CLS | PlantVillage |
| C2 | ImageNet | NEU-CLS | PlantVillage |

C1 and C2 replace the steel classification head before target training. The four pathways are compared on comparable target partitions, preprocessing, budgets, and seeds.

## Dataset roles

- NEU-CLS: source domain; six defect classes; 1,800 expected images.
- PlantVillage: primary target benchmark; all 38 classes; natural class distribution.
- PlantDoc: external evaluation only after label mapping, duplicate detection, and split audits.

## Evaluation rules

1. Preserve the natural PlantVillage class distribution in the primary full-data benchmark.
2. Do not restrict the primary benchmark to tomato or another crop subset.
3. Keep training, validation, and test data physically separate.
4. Never use test data for model selection, few-shot sampling, or hyperparameter decisions.
5. Audit exact and near duplicates before partitioning and between every dataset pair that could leak.
6. Prefer fixed seeds and multiple independent runs; report mean and variability.
7. Separate the natural-distribution benchmark from balanced/few-shot investigations.

## Few-shot settings

Later experiments use 10, 25, 50, and 100 images per class. Validation and test sets remain fixed and the sampling process must use only reproducible target-training data.

## Later analyses

Frozen-feature and fine-tuning comparisons, Grad-CAM, CKA, and layer-wise representation analysis are valid follow-on studies. They do not replace the four-pathway baseline comparison.

## Initial completion criteria (historical)

The initial design required versioned datasets, a leakage-safe split
protocol, valid configurations, a tested training entry point, and baselines
using all 38 target classes. The implementation and exploratory runs were
completed, but the later PlantVillage split audit means the integrity
criterion was not satisfied for the reported runs. See the
[integrity follow-up](./05_dataset_integrity_followup.md) and
[portfolio research summary](./portfolio_summary.md).
