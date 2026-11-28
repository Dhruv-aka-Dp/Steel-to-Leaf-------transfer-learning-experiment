# PlantDoc External Evaluation — Seed 42

- Checkpoints were trained and selected using PlantVillage only.
- PlantDoc was used only for this external evaluation; no fitting or model selection occurred.
- Audited candidates: 114 images across 15 mapped classes.
- Metric: strict full 38-way checkpoint argmax. Predictions in the 23 unmapped PlantVillage classes count as incorrect.
- Balanced accuracy and macro precision/recall/F1 average over the 15 mapped true classes.
- The external candidate set is small and imbalanced; it does not cover all PlantVillage classes.
- Results are single-seed and descriptive; they are not a claim of field-wide generalization.
- The primary PlantVillage split caveat and PlantDoc source-image rights caveat remain.
- Device: mps; elapsed for all four checkpoints: 60.0 seconds.
- Temperature telemetry unavailable because macOS powermetrics requires root access.

| Pathway | Accuracy (38-way) | Balanced accuracy | Macro-F1 | Outside mapped-label predictions |
|---|---:|---:|---:|---:|
| A | 0.0965 | 0.1104 | 0.0936 | 53/114 |
| B | 0.1842 | 0.1963 | 0.1468 | 29/114 |
| C1 | 0.1228 | 0.1259 | 0.1033 | 44/114 |
| C2 | 0.1667 | 0.1607 | 0.1706 | 45/114 |

## Per-class metrics

| Pathway | PlantVillage class | Support | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| A | Apple___Apple_scab | 10 | 0.0000 | 0.0000 | 0.0000 |
| A | Apple___Cedar_apple_rust | 10 | 0.0000 | 0.0000 | 0.0000 |
| A | Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 3 | 0.1667 | 0.3333 | 0.2222 |
| A | Corn_(maize)___Common_rust_ | 10 | 0.1875 | 0.3000 | 0.2308 |
| A | Grape___Black_rot | 8 | 0.0000 | 0.0000 | 0.0000 |
| A | Potato___Early_blight | 6 | 0.0000 | 0.0000 | 0.0000 |
| A | Potato___Late_blight | 5 | 0.0000 | 0.0000 | 0.0000 |
| A | Squash___Powdery_mildew | 6 | 0.2727 | 0.5000 | 0.3529 |
| A | Tomato___Bacterial_spot | 7 | 0.0000 | 0.0000 | 0.0000 |
| A | Tomato___Early_blight | 9 | 0.0000 | 0.0000 | 0.0000 |
| A | Tomato___Late_blight | 9 | 0.1538 | 0.2222 | 0.1818 |
| A | Tomato___Leaf_Mold | 6 | 0.0000 | 0.0000 | 0.0000 |
| A | Tomato___Septoria_leaf_spot | 10 | 0.5000 | 0.1000 | 0.1667 |
| A | Tomato___Tomato_Yellow_Leaf_Curl_Virus | 5 | 0.3333 | 0.2000 | 0.2500 |
| A | Tomato___Tomato_mosaic_virus | 10 | 0.0000 | 0.0000 | 0.0000 |
| B | Apple___Apple_scab | 10 | 0.0000 | 0.0000 | 0.0000 |
| B | Apple___Cedar_apple_rust | 10 | 0.0000 | 0.0000 | 0.0000 |
| B | Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 3 | 0.2500 | 0.6667 | 0.3636 |
| B | Corn_(maize)___Common_rust_ | 10 | 0.2381 | 0.5000 | 0.3226 |
| B | Grape___Black_rot | 8 | 0.0000 | 0.0000 | 0.0000 |
| B | Potato___Early_blight | 6 | 0.0000 | 0.0000 | 0.0000 |
| B | Potato___Late_blight | 5 | 0.0000 | 0.0000 | 0.0000 |
| B | Squash___Powdery_mildew | 6 | 0.4286 | 0.5000 | 0.4615 |
| B | Tomato___Bacterial_spot | 7 | 0.0000 | 0.0000 | 0.0000 |
| B | Tomato___Early_blight | 9 | 0.1111 | 0.1111 | 0.1111 |
| B | Tomato___Late_blight | 9 | 0.2143 | 0.6667 | 0.3243 |
| B | Tomato___Leaf_Mold | 6 | 0.0000 | 0.0000 | 0.0000 |
| B | Tomato___Septoria_leaf_spot | 10 | 0.3750 | 0.3000 | 0.3333 |
| B | Tomato___Tomato_Yellow_Leaf_Curl_Virus | 5 | 0.5000 | 0.2000 | 0.2857 |
| B | Tomato___Tomato_mosaic_virus | 10 | 0.0000 | 0.0000 | 0.0000 |
| C1 | Apple___Apple_scab | 10 | 0.4000 | 0.2000 | 0.2667 |
| C1 | Apple___Cedar_apple_rust | 10 | 0.0000 | 0.0000 | 0.0000 |
| C1 | Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 3 | 0.1111 | 0.3333 | 0.1667 |
| C1 | Corn_(maize)___Common_rust_ | 10 | 0.1765 | 0.3000 | 0.2222 |
| C1 | Grape___Black_rot | 8 | 0.0000 | 0.0000 | 0.0000 |
| C1 | Potato___Early_blight | 6 | 0.0000 | 0.0000 | 0.0000 |
| C1 | Potato___Late_blight | 5 | 0.0000 | 0.0000 | 0.0000 |
| C1 | Squash___Powdery_mildew | 6 | 0.4286 | 0.5000 | 0.4615 |
| C1 | Tomato___Bacterial_spot | 7 | 0.0000 | 0.0000 | 0.0000 |
| C1 | Tomato___Early_blight | 9 | 0.2000 | 0.2222 | 0.2105 |
| C1 | Tomato___Late_blight | 9 | 0.1667 | 0.3333 | 0.2222 |
| C1 | Tomato___Leaf_Mold | 6 | 0.0000 | 0.0000 | 0.0000 |
| C1 | Tomato___Septoria_leaf_spot | 10 | 0.0000 | 0.0000 | 0.0000 |
| C1 | Tomato___Tomato_Yellow_Leaf_Curl_Virus | 5 | 0.0000 | 0.0000 | 0.0000 |
| C1 | Tomato___Tomato_mosaic_virus | 10 | 0.0000 | 0.0000 | 0.0000 |
| C2 | Apple___Apple_scab | 10 | 0.4000 | 0.2000 | 0.2667 |
| C2 | Apple___Cedar_apple_rust | 10 | 0.5000 | 0.1000 | 0.1667 |
| C2 | Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 3 | 0.5000 | 0.3333 | 0.4000 |
| C2 | Corn_(maize)___Common_rust_ | 10 | 0.3750 | 0.3000 | 0.3333 |
| C2 | Grape___Black_rot | 8 | 0.0000 | 0.0000 | 0.0000 |
| C2 | Potato___Early_blight | 6 | 0.0000 | 0.0000 | 0.0000 |
| C2 | Potato___Late_blight | 5 | 0.0000 | 0.0000 | 0.0000 |
| C2 | Squash___Powdery_mildew | 6 | 0.6667 | 0.3333 | 0.4444 |
| C2 | Tomato___Bacterial_spot | 7 | 0.0000 | 0.0000 | 0.0000 |
| C2 | Tomato___Early_blight | 9 | 0.1667 | 0.1111 | 0.1333 |
| C2 | Tomato___Late_blight | 9 | 0.1765 | 0.6667 | 0.2791 |
| C2 | Tomato___Leaf_Mold | 6 | 0.5000 | 0.1667 | 0.2500 |
| C2 | Tomato___Septoria_leaf_spot | 10 | 0.5000 | 0.2000 | 0.2857 |
| C2 | Tomato___Tomato_Yellow_Leaf_Curl_Virus | 5 | 0.0000 | 0.0000 | 0.0000 |
| C2 | Tomato___Tomato_mosaic_virus | 10 | 0.0000 | 0.0000 | 0.0000 |

## Interpretation

These metrics estimate performance on the mapped, duplicate-screened subset only. Unequal class support, 15-class coverage, small per-class counts, and possible annotation ambiguity limit comparisons. This external set did not influence training, checkpoint selection, or hyperparameter decisions.
