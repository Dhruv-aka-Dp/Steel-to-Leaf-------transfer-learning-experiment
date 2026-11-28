# Dataset Registry

Status: NEU-CLS, PlantVillage, and the pinned PlantDoc snapshot are acquired. PlantDoc audit and seed-42 external evaluation are complete. The PlantDoc snapshot contains 2,572 decodable images in 28 folder labels (the repository README documents 2,598 images and up to 17 disease classes). A conservative mapping yields 114 duplicate-screened test candidates across 15 PlantVillage labels. See the [audit report](../reports/plantdoc/plantdoc_audit_report.md) and [external evaluation report](../reports/plantdoc/plantdoc_external_evaluation_seed_42.md). Individual rights for internet-sourced images remain unverified.

# 1. Source domain: NEU Surface Defect Database

Official source:
https://faculty.neu.edu.cn/songkc/en/zdylm/263265/

Selected version: NEU-CLS.

Expected characteristics:
- 1,800 images
- 200 x 200 pixels
- Six classes
- 300 images per class
- Grayscale images

Classes:
- RS: Rolled-in scale
- Pa: Patches
- Cr: Crazing
- PS: Pitted surface
- In: Inclusion
- Sc: Scratches

NEU-DET is not the primary dataset because this project uses
image classification rather than object detection.

Citation:
K. Song and Y. Yan, "A noise robust method based on completed local
binary patterns for hot-rolled steel strip surface defects,"
Applied Surface Science, vol. 285, pp. 858-864, 2013.

License:
A clear dataset licence has not yet been verified.
Do not redistribute the dataset until its terms are established.

# 2. Primary target: PlantVillage

Original research:
https://doi.org/10.3389/fpls.2016.01419

Dataset distribution:
https://huggingface.co/datasets/mohanty/PlantVillage

Expected characteristics:
- 54,306 images
- 38 crop-disease categories
- 14 crop species
- Color, grayscale, and segmented dataset variants

Selected configuration: COLOR.

All 38 original categories are the intended target task.

Do not restrict the primary experiment to tomato categories.

Split policy:
- Preserve the published color train/test assignments.
- Create validation data from the published training partition only.
- Preserve physical-leaf grouping wherever reliable metadata is available.
- Audit grouping coverage and duplicate images.
- Record any classes without verified leaf grouping.
- Never use test data for model selection.

Class imbalance:
- Preserve the natural class distribution for the primary full-data experiment.
- Report class counts.
- Use macro-F1 and per-class metrics.
- Evaluate class-weighted loss or balanced sampling as a separate
  controlled experiment if necessary.

Few-shot evaluation:
- 10 images per class
- 25 images per class
- 50 images per class
- 100 images per class

Use reproducible sampling and verify that each class has enough
training examples.

License:
The Hugging Face dataset card declares CC BY-SA 3.0.
Verify the applicable source and redistribution terms before
redistributing images or dataset archives.

# 3. External evaluation: PlantDoc

Original paper:
https://doi.org/10.1145/3371158.3371196

Repository:
https://github.com/pratikkayal/PlantDoc-Dataset

Paper:
https://arxiv.org/abs/1911.10317

Expected characteristics:
- Approximately 2,600 images
- Approximately 13 plant species
- Multiple disease and healthy categories
- Images captured in less controlled conditions

Pinned local snapshot:
- Repository commit: `5467f6012d78d1c446145d5f582da6096f852ae8`
- Audited: 2,572 decodable images (2,336 train, 236 test), 28 folder labels.
- The repository README documents 2,598 images and up to 17 disease classes; the local snapshot differs by 26 images and its folder count differs from that documentation.
- Sixteen PlantDoc folder labels have conservative PlantVillage mappings; 15 mapped target labels occur in the test split.
- Eleven exact train/test duplicate groups were found, eight with conflicting folder labels. Exact duplicates and manually reviewed perceptual-duplicate candidates are excluded from the test-candidate manifest.
- The resulting candidate manifest contains 114 images across 15 PlantVillage target labels.
- Seed-42 A/B/C1/C2 checkpoints were evaluated once on that fixed manifest; no tuning or model selection used PlantDoc.
- Strict 38-way accuracy: A 0.0965, B 0.1842, C1 0.1228, C2 0.1667. Macro-F1 over the 15 mapped labels: A 0.0936, B 0.1468, C1 0.1033, C2 0.1706.
- The result is a small, imbalanced, single-seed external evaluation; it does not support field-wide generalization claims.
- Re-run the acquisition and audit with `bash scripts/run_plantdoc_audit.sh`.

Purpose:
Evaluate whether models trained on PlantVillage retain useful
performance on a different image collection.

This is an external evaluation, not an additional training dataset
for the primary experiment.

Audit findings and remaining constraints:
- Inspect actual released class folders.
- The conservative mapping is in `configs/data/plantdoc_label_mapping.yaml`; generic labels without disease or healthy status are excluded.
- The 114-image candidate manifest is retained locally and excluded from the
  public repository because it contains source dataset paths and hashes.
- Image decoding passed; no exact PlantDoc test-to-PlantVillage matches were found.
- Eleven exact cross-split PlantDoc duplicate groups were found, including eight label-conflicting groups; test copies are excluded.
- pHash candidates were visually reviewed; possible duplicates are
  conservatively excluded. The path-level review tables remain local and are
  excluded from the public repository.
- Seed-42 A/B/C1/C2 inference and external metrics have been run on the fixed
  114-image candidate manifest. See the [external evaluation report](../reports/plantdoc/plantdoc_external_evaluation_seed_42.md).

The GitHub repository declares CC BY 4.0, but its README says the images were internet-scraped. The repository-level declaration does not verify rights for every underlying image. Do not redistribute raw images without rights review.

License:
The repository declares a dataset licence, but internet-sourced
images may have underlying third-party copyright restrictions.
Verify individual terms before redistribution.

# 4. Data integrity requirements

- Preserve original downloaded files.
- Never silently relabel images.
- Record source, version, class, and file counts.
- Audit exact and near-duplicate images.
- Prevent physical-leaf leakage where metadata permits.
- Keep training, validation, and test partitions separate.
- Never augment validation or test data.
- Store manifests and split assignments.
- Do not commit raw datasets to Git.
