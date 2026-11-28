# PlantVillage Baseline Comparison: A vs B (Seed 42)

## Status and scope

This report compares the completed single-seed baseline runs:

- **A:** ResNet18 with random initialization.
- **B:** ResNet18 initialized with ImageNet weights.

Both runs used seed 42, MPS, the same PlantVillage train/validation/test manifest, and 10 training epochs. Best checkpoints were selected using validation macro-F1. The test set was evaluated after checkpoint selection.

This is a preliminary single-seed comparison, not a statistical significance claim.

## Overall test metrics

Both models were evaluated on the same 10,704-image test partition.

| Metric | A: Random | B: ImageNet | B − A |
|---|---:|---:|---:|
| Accuracy | 0.942358 | 0.969638 | +0.027280 |
| Balanced accuracy | 0.914210 | 0.957347 | +0.043137 |
| Macro precision | 0.935061 | 0.965230 | +0.030169 |
| Macro recall | 0.914210 | 0.957347 | +0.043137 |
| **Macro-F1** | **0.916304** | **0.959446** | **+0.043142** |

Validation macro-F1 was highest at epoch 7 for both runs:

- A: 0.903172
- B: 0.961461

Across the 38 classes, B had a higher F1-score in 30 classes and a lower F1-score in 8 classes.

## Per-class test metrics

`P` is precision, `R` is recall, and `F1` is F1-score. The support is the number of test images for that class.

| Class | Support | P A | P B | R A | R B | F1 A | F1 B | Δ F1 (B − A) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple / Apple_scab | 127 | 0.864 | 0.991 | 0.898 | 0.898 | 0.880 | 0.942 | +0.062 |
| Apple / Black_rot | 146 | 0.978 | 0.973 | 0.918 | 0.973 | 0.947 | 0.973 | +0.026 |
| Apple / Cedar_apple_rust | 52 | 0.897 | 0.981 | 1.000 | 1.000 | 0.945 | 0.990 | +0.045 |
| Apple / healthy | 286 | 0.952 | 0.966 | 0.902 | 0.993 | 0.926 | 0.979 | +0.053 |
| Blueberry / healthy | 324 | 0.961 | 0.994 | 0.985 | 0.994 | 0.973 | 0.994 | +0.021 |
| Cherry (including sour) / Powdery_mildew | 219 | 0.940 | 0.991 | 0.995 | 0.995 | 0.967 | 0.993 | +0.026 |
| Cherry (including sour) / healthy | 123 | 0.976 | 0.820 | 0.992 | 1.000 | 0.984 | 0.901 | -0.083 |
| Corn (maize) / Cercospora_leaf_spot Gray_leaf_spot | 107 | 0.913 | 0.878 | 0.879 | 0.944 | 0.895 | 0.910 | +0.015 |
| Corn (maize) / Common_rust_ | 217 | 0.991 | 0.982 | 0.972 | 1.000 | 0.981 | 0.991 | +0.009 |
| Corn (maize) / Northern_Leaf_Blight | 220 | 0.918 | 0.953 | 0.964 | 0.927 | 0.940 | 0.940 | -0.000 |
| Corn (maize) / healthy | 250 | 0.984 | 0.996 | 0.980 | 1.000 | 0.982 | 0.998 | +0.016 |
| Grape / Black_rot | 168 | 0.886 | 0.994 | 0.970 | 0.911 | 0.926 | 0.950 | +0.024 |
| Grape / Esca_(Black_Measles) | 284 | 0.989 | 0.966 | 0.986 | 1.000 | 0.988 | 0.983 | -0.005 |
| Grape / Leaf_blight_(Isariopsis_Leaf_Spot) | 204 | 0.949 | 0.976 | 0.995 | 1.000 | 0.971 | 0.988 | +0.017 |
| Grape / healthy | 100 | 0.951 | 1.000 | 0.980 | 1.000 | 0.966 | 1.000 | +0.034 |
| Orange / Haunglongbing_(Citrus_greening) | 980 | 0.978 | 0.998 | 0.987 | 1.000 | 0.982 | 0.999 | +0.017 |
| Peach / Bacterial_spot | 542 | 0.998 | 1.000 | 0.815 | 0.982 | 0.897 | 0.991 | +0.093 |
| Peach / healthy | 71 | 0.956 | 0.887 | 0.915 | 1.000 | 0.935 | 0.940 | +0.005 |
| Pepper, bell / Bacterial_spot | 166 | 0.813 | 0.994 | 0.916 | 0.928 | 0.861 | 0.960 | +0.098 |
| Pepper, bell / healthy | 283 | 0.922 | 0.989 | 0.961 | 0.979 | 0.941 | 0.984 | +0.043 |
| Potato / Early_blight | 164 | 0.811 | 1.000 | 0.994 | 0.835 | 0.893 | 0.910 | +0.017 |
| Potato / Late_blight | 212 | 0.872 | 0.995 | 0.901 | 0.873 | 0.886 | 0.930 | +0.043 |
| Potato / healthy | 32 | 1.000 | 0.967 | 0.250 | 0.906 | 0.400 | 0.935 | +0.535 |
| Raspberry / healthy | 162 | 0.993 | 1.000 | 0.889 | 0.821 | 0.938 | 0.902 | -0.036 |
| Soybean / healthy | 973 | 0.959 | 0.997 | 0.986 | 0.992 | 0.972 | 0.994 | +0.022 |
| Squash / Powdery_mildew | 378 | 0.913 | 1.000 | 0.997 | 1.000 | 0.953 | 1.000 | +0.047 |
| Strawberry / Leaf_scorch | 200 | 0.980 | 0.961 | 0.985 | 0.995 | 0.983 | 0.978 | -0.005 |
| Strawberry / healthy | 80 | 0.887 | 0.952 | 0.887 | 1.000 | 0.887 | 0.976 | +0.088 |
| Tomato / Bacterial_spot | 436 | 0.899 | 0.961 | 0.961 | 0.968 | 0.929 | 0.965 | +0.036 |
| Tomato / Early_blight | 215 | 0.911 | 0.980 | 0.665 | 0.912 | 0.769 | 0.945 | +0.176 |
| Tomato / Late_blight | 372 | 0.917 | 0.937 | 0.858 | 0.954 | 0.886 | 0.945 | +0.059 |
| Tomato / Leaf_Mold | 172 | 0.937 | 0.974 | 0.953 | 0.878 | 0.945 | 0.924 | -0.022 |
| Tomato / Septoria_leaf_spot | 337 | 0.882 | 0.776 | 0.935 | 0.985 | 0.908 | 0.868 | -0.040 |
| Tomato / Spider_mites Two-spotted_spider_mite | 320 | 0.996 | 0.970 | 0.822 | 0.997 | 0.901 | 0.983 | +0.082 |
| Tomato / Target_Spot | 288 | 0.805 | 0.978 | 0.944 | 0.788 | 0.869 | 0.873 | +0.004 |
| Tomato / Tomato_Yellow_Leaf_Curl_Virus | 1100 | 0.983 | 0.986 | 0.991 | 0.998 | 0.987 | 0.992 | +0.005 |
| Tomato / Tomato_mosaic_virus | 66 | 0.980 | 0.984 | 0.727 | 0.955 | 0.835 | 0.969 | +0.134 |
| Tomato / healthy | 328 | 0.994 | 0.932 | 0.985 | 1.000 | 0.989 | 0.965 | -0.025 |

The largest F1 increase was Potato healthy (+0.535), which has only 32 test examples and should be treated cautiously. Other large gains were Tomato early blight (+0.176), Tomato mosaic virus (+0.134), Pepper bell bacterial spot (+0.098), and Peach bacterial spot (+0.093). The largest decreases were Cherry healthy (-0.083), Tomato Septoria leaf spot (-0.040), and Raspberry healthy (-0.036).

## Generated plots

![Overall test metrics](../figures/experiment_A_vs_B_overall_metrics.png)

![Per-class F1 scores](../figures/experiment_A_vs_B_per_class_f1.png)

![Per-class F1 difference, B minus A](../figures/experiment_A_vs_B_per_class_f1_delta.png)

![Row-normalized confusion matrices](../figures/experiment_A_vs_B_confusion_matrices.png)

The confusion matrix class order and all values are available in the machine-readable comparison outputs below.

## Saved comparison files

- Overall metrics plot: `reports/figures/experiment_A_vs_B_overall_metrics.png`
- Per-class F1 plot: `reports/figures/experiment_A_vs_B_per_class_f1.png`
- Per-class F1 difference plot: `reports/figures/experiment_A_vs_B_per_class_f1_delta.png`
- Confusion matrix plot: `reports/figures/experiment_A_vs_B_confusion_matrices.png`
- Full precision/recall/F1 per-class table: `reports/metrics/experiment_A_vs_B_per_class_seed_42.csv`
- Machine-readable summary and confusion class order: `reports/metrics/experiment_A_vs_B_seed_42.json`
- Plot-generation script: `scripts/compare_experiments.py`

## Original experiment artifacts

| Artifact | Experiment A | Experiment B |
|---|---|---|
| Checkpoint | `experiments/checkpoints/experiment_A_seed_42.pt` | `experiments/checkpoints/experiment_B_seed_42.pt` |
| Full results and epoch history | `reports/metrics/experiment_A_seed_42.json` | `reports/metrics/experiment_B_seed_42.json` |
| Training log | `experiments/logs/experiment_A.log` | `experiments/logs/experiment_B.log` |

## Interpretation limitations

- This is one matched seed (42) per initialization; no across-seed uncertainty or significance estimate is available.
- The test results are conditional on this split and training configuration.
- The dataset audit identified within-partition exact duplicates and some fallback leaf IDs; see `reports/metrics/final_dataset_audit.json`.
- A higher metric in this benchmark should not be generalized to field conditions or other datasets without external evaluation.
