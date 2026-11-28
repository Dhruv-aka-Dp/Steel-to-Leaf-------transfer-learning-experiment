# PlantDoc External Dataset Audit

- Repository snapshot: `5467f6012d78d1c446145d5f582da6096f852ae8` (https://github.com/pratikkayal/PlantDoc-Dataset)
- Archive SHA-256: `9cfc8e56b0655e1e66a28c69f0f2d4a157117ffbbe8fb1dd035da7ea7fdc33b2`
- Repository declares CC BY 4.0. Its README says images were internet-scraped; individual underlying image rights are not independently verified.
- Decodable images: 2,572; classes found: 28 (repository README reports 2,598 images and up to 17 disease classes).
- Difference from README image count: -26.
- Image integrity failures: 0.
- Mapped PlantDoc test examples before duplicate exclusions: 125 across 15 target labels.
- Exact PlantDoc train/test duplicate groups: 11; conflicting-label groups: 8.
- Exact PlantDoc test-to-PlantVillage matches: 0.
- Mapped test examples remaining after exact-duplicate exclusions: 117.
- Additional mapped test examples excluded after exact-duplicate filtering by pHash review: 3.
- Candidate test manifest after duplicate exclusions: 114 images.
- pHash candidates: 17 total; unreviewed: 0; status: `candidate_ready_not_yet_evaluated`.

## Candidate test support after duplicate screening

| PlantVillage class | Images |
|---|---:|
| Apple___Apple_scab | 10 |
| Apple___Cedar_apple_rust | 10 |
| Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 3 |
| Corn_(maize)___Common_rust_ | 10 |
| Grape___Black_rot | 8 |
| Potato___Early_blight | 6 |
| Potato___Late_blight | 5 |
| Squash___Powdery_mildew | 6 |
| Tomato___Bacterial_spot | 7 |
| Tomato___Early_blight | 9 |
| Tomato___Late_blight | 9 |
| Tomato___Leaf_Mold | 6 |
| Tomato___Septoria_leaf_spot | 10 |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 5 |
| Tomato___Tomato_mosaic_virus | 10 |

## Conservative label mapping

| PlantDoc label | PlantVillage label | Split | Images |
|---|---|---|---:|
| Apple Scab Leaf | Apple___Apple_scab | test | 10 |
| Apple leaf | Excluded | test | 9 |
| Apple rust leaf | Apple___Cedar_apple_rust | test | 10 |
| Bell_pepper leaf | Excluded | test | 8 |
| Bell_pepper leaf spot | Excluded | test | 9 |
| Blueberry leaf | Excluded | test | 11 |
| Cherry leaf | Excluded | test | 10 |
| Corn Gray leaf spot | Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | test | 4 |
| Corn leaf blight | Excluded | test | 12 |
| Corn rust leaf | Corn_(maize)___Common_rust_ | test | 10 |
| Peach leaf | Excluded | test | 9 |
| Potato leaf early blight | Potato___Early_blight | test | 8 |
| Potato leaf late blight | Potato___Late_blight | test | 8 |
| Raspberry leaf | Excluded | test | 7 |
| Soyabean leaf | Excluded | test | 8 |
| Squash Powdery mildew leaf | Squash___Powdery_mildew | test | 6 |
| Strawberry leaf | Excluded | test | 8 |
| Tomato Early blight leaf | Tomato___Early_blight | test | 9 |
| Tomato Septoria leaf spot | Tomato___Septoria_leaf_spot | test | 11 |
| Tomato leaf | Excluded | test | 8 |
| Tomato leaf bacterial spot | Tomato___Bacterial_spot | test | 9 |
| Tomato leaf late blight | Tomato___Late_blight | test | 10 |
| Tomato leaf mosaic virus | Tomato___Tomato_mosaic_virus | test | 10 |
| Tomato leaf yellow virus | Tomato___Tomato_Yellow_Leaf_Curl_Virus | test | 6 |
| Tomato mold leaf | Tomato___Leaf_Mold | test | 6 |
| grape leaf | Excluded | test | 12 |
| grape leaf black rot | Grape___Black_rot | test | 8 |
| Apple Scab Leaf | Apple___Apple_scab | train | 83 |
| Apple leaf | Excluded | train | 82 |
| Apple rust leaf | Apple___Cedar_apple_rust | train | 78 |
| Bell_pepper leaf | Excluded | train | 53 |
| Bell_pepper leaf spot | Excluded | train | 62 |
| Blueberry leaf | Excluded | train | 104 |
| Cherry leaf | Excluded | train | 47 |
| Corn Gray leaf spot | Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | train | 64 |
| Corn leaf blight | Excluded | train | 179 |
| Corn rust leaf | Corn_(maize)___Common_rust_ | train | 106 |
| Peach leaf | Excluded | train | 102 |
| Potato leaf early blight | Potato___Early_blight | train | 108 |
| Potato leaf late blight | Potato___Late_blight | train | 97 |
| Raspberry leaf | Excluded | train | 112 |
| Soyabean leaf | Excluded | train | 57 |
| Squash Powdery mildew leaf | Squash___Powdery_mildew | train | 124 |
| Strawberry leaf | Excluded | train | 88 |
| Tomato Early blight leaf | Tomato___Early_blight | train | 79 |
| Tomato Septoria leaf spot | Tomato___Septoria_leaf_spot | train | 140 |
| Tomato leaf | Excluded | train | 55 |
| Tomato leaf bacterial spot | Tomato___Bacterial_spot | train | 101 |
| Tomato leaf late blight | Tomato___Late_blight | train | 101 |
| Tomato leaf mosaic virus | Tomato___Tomato_mosaic_virus | train | 44 |
| Tomato leaf yellow virus | Tomato___Tomato_Yellow_Leaf_Curl_Virus | train | 70 |
| Tomato mold leaf | Tomato___Leaf_Mold | train | 85 |
| Tomato two spotted spider mites leaf | Tomato___Spider_mites Two-spotted_spider_mite | train | 2 |
| grape leaf | Excluded | train | 57 |
| grape leaf black rot | Grape___Black_rot | train | 56 |

Generic leaf folders without a stated disease or explicit healthy label remain unmapped. See `label_mapping_counts.csv` and the mapping configuration for rationale.

Perceptual-hash candidates received visual review: exact SHA-256 matches and near-identical cross-split images were excluded; two visually distinct pairs were retained. One same-class pair remains conservatively excluded pending source-image provenance.

## Interpretation and limitations

- This is an external-data audit only; no model inference or external metrics were run.
- Exact and visually reviewed duplicate candidates are excluded from the generated test-candidate manifest.
- The repository-level CC BY 4.0 declaration does not confirm rights for every internet-sourced image. Do not redistribute raw images without rights review.
- PlantDoc class labels are not treated as ground truth beyond the explicitly mapped categories; ambiguous labels are excluded rather than guessed.
