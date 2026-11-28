# STEEL → LEAF

### Can steel-defect pretraining transfer to plant-disease classification?

An exploratory computer-vision portfolio project comparing four ResNet18
training pathways across industrial steel inspection and plant-leaf disease
classification.

> **Read this before the scores:** all experiments use one seed and the
> original PlantVillage split. A later audit found source-derived fallback
> leaf groups crossing train, validation, and test partitions. The reported
> test metrics may be optimistic; they are **not leakage-free independent-leaf
> estimates**. Split adjudication and retraining were deferred. These results
> are an exploratory record, not a confirmatory benchmark or a field-ready
> diagnostic.

## Project at a glance

| | |
|---|---|
| **Question** | Do representations learned on steel-surface defects help a plant-disease classification task? |
| **Backbone** | ResNet18 |
| **Source domain** | NEU-CLS: six steel surface-defect classes |
| **Primary target** | PlantVillage: all 38 classes |
| **External evaluation** | Audited PlantDoc subset: 114 images across 15 mapped labels |
| **Compute** | Apple M2, PyTorch MPS; seed 42 |
| **Project type** | Reproducible engineering and research portfolio; not a paper or diagnostic product |

## The four pathways

| ID | Initialization and training |
|---|---|
| **A** | Random initialization → PlantVillage |
| **B** | ImageNet initialization → PlantVillage |
| **C1** | Random initialization → NEU-CLS steel → PlantVillage |
| **C2** | ImageNet initialization → NEU-CLS steel → PlantVillage |

All four were evaluated on the same 38-class PlantVillage split.
Macro-F1 is the primary comparison metric; accuracy, balanced accuracy,
per-class metrics, and confusion matrices are also reported.

### Experimental protocol

The four comparisons use ResNet18 and seed 42. Inputs are RGB, resized and
center-cropped to 224 × 224 for evaluation, then normalized with ImageNet
channel means and standard deviations. Training uses random resized crops
(scale 0.8–1.0) and random horizontal flips. The baseline configuration uses
batch size 64, Adam with learning rate 0.001 and weight decay 0.0001, and
up to 10 epochs with validation-macro-F1 early stopping (patience 5,
minimum improvement 0.0001). The steel-transfer configuration applies the
same target training schedule after up to 10 steel-pretraining epochs.

The training scripts choose Apple MPS when available and otherwise CPU.
Validation macro-F1 selects checkpoints; the held-out test partition is
evaluated after selection. The target-label vocabulary is all 38
PlantVillage classes. The four pathways share the same target manifest and
schedule, but this design does not isolate every possible interaction between
initialization and source-domain training. In particular, results compare
complete sequential training pathways, not a causal measure of feature
provenance.

## Main result

| Pathway | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| A · Random | 0.9424 | 0.9142 | 0.9351 | 0.9142 | 0.9163 |
| **B · ImageNet** | **0.9696** | **0.9573** | **0.9652** | **0.9573** | **0.9594** |
| C1 · Random → steel | 0.9571 | 0.9448 | 0.9488 | 0.9448 | 0.9455 |
| C2 · ImageNet → steel | 0.9661 | 0.9521 | 0.9570 | 0.9521 | 0.9493 |

![PlantVillage test metrics across the four training pathways](reports/figures/four_pathway_overall_metrics_seed_42.png)

**What this run suggests:** steel pretraining was associated with a
**+2.92 percentage-point** macro-F1 difference from random initialization
(C1 − A), but a **−1.01 point** difference after ImageNet initialization
(C2 − B). ImageNet-only pathway B had the highest macro-F1. The contrasts
point in different directions: this one seed does not support a general
claim that steel pretraining either helps or harms transfer. These are
absolute differences in one exploratory run, not statistical estimates.

The test set contains 10,704 images and all 38 classes. However, the later
source-group audit found overlap between original partitions; the size of
that issue and its impact are detailed under
[Dataset integrity and limitations](#dataset-integrity-and-limitations).
The table therefore must not be read as a leakage-free independent-leaf
estimate.

![Steel pretraining contrast after random initialization: C1 minus A](reports/figures/four_pathway_steel_effect_random_seed_42.png)

![Steel pretraining contrast after ImageNet initialization: C2 minus B](reports/figures/four_pathway_steel_effect_imagenet_seed_42.png)

## Additional results

### Few-shot target learning

Test macro-F1 for each number of PlantVillage training examples per class:

| Examples per class | A · Random | B · ImageNet | C1 · Random → steel | C2 · ImageNet → steel |
|---:|---:|---:|---:|---:|
| 10 | 0.3358 | **0.7182** | 0.2432 | 0.3264 |
| 25 | 0.4337 | **0.7661** | 0.4931 | 0.6651 |
| 50 | 0.6027 | **0.8739** | 0.5011 | 0.8004 |
| 100 | 0.7168 | **0.9013** | 0.6915 | 0.8579 |

![Few-shot PlantVillage macro-F1 by number of examples per class](reports/figures/fewshot_macro_f1_seed_42.png)

<details>
<summary>Full few-shot metrics (accuracy, balanced accuracy, macro-F1)</summary>

| Examples per class | Pathway | Accuracy | Balanced accuracy | Macro-F1 |
|---:|---|---:|---:|---:|
| 10 | A | 0.3981 | 0.3957 | 0.3358 |
| 10 | B | 0.7652 | 0.7413 | 0.7182 |
| 10 | C1 | 0.3167 | 0.3016 | 0.2432 |
| 10 | C2 | 0.3951 | 0.3616 | 0.3264 |
| 25 | A | 0.4993 | 0.4579 | 0.4337 |
| 25 | B | 0.7865 | 0.7879 | 0.7661 |
| 25 | C1 | 0.5428 | 0.5259 | 0.4931 |
| 25 | C2 | 0.7176 | 0.7136 | 0.6651 |
| 50 | A | 0.6678 | 0.6524 | 0.6027 |
| 50 | B | 0.8924 | 0.8792 | 0.8739 |
| 50 | C1 | 0.5202 | 0.5462 | 0.5011 |
| 50 | C2 | 0.8301 | 0.8328 | 0.8004 |
| 100 | A | 0.7550 | 0.7515 | 0.7168 |
| 100 | B | 0.9184 | 0.9116 | 0.9013 |
| 100 | C1 | 0.7313 | 0.7433 | 0.6915 |
| 100 | C2 | 0.8754 | 0.8725 | 0.8579 |

</details>

B had the highest macro-F1 at all four sample sizes in this run. Some results
are non-monotonic across the other pathways. These small-data comparisons are
descriptive, single-seed results and inherit the original split caveat.
See the [few-shot report](reports/research/06_few_shot_protocol_seed42.md)
for accuracy, balanced accuracy, per-class results, and protocol.

### Frozen features and partial adaptation

| Pathway | Full fine-tuning | Frozen linear probe | Train layer4 + classifier |
|---|---:|---:|---:|
| A | 0.9163 | 0.3034 | 0.6795 |
| B | 0.9594 | 0.9157 | **0.9670** |
| C1 | 0.9455 | 0.2747 | 0.6544 |
| C2 | 0.9493 | 0.2976 | 0.8793 |

![PlantVillage macro-F1 under full fine-tuning, frozen linear probe and layer4-only adaptation](reports/figures/freezing_comparison_seed_42.png)

The large differences between frozen probing and fine-tuning show that
performance depends on the adaptation protocol. A linear probe measures
target-label separability of frozen features; it is not the same question as
end-to-end transfer performance.

### External evaluation on PlantDoc

PlantDoc was kept separate from training, tuning, and checkpoint selection.
The evaluation contains 114 audited candidates across 15 mapped labels.
Accuracy uses the full 38-class model output; a prediction outside the
mapped labels counts as incorrect.

| Pathway | Strict 38-way accuracy | Balanced accuracy | Macro precision | Macro recall | Macro-F1 over 15 mapped labels |
|---|---:|---:|---:|---:|---:|
| A | 0.0965 | 0.1104 | 0.1076 | 0.1104 | 0.0936 |
| B | **0.1842** | **0.1963** | 0.1411 | **0.1963** | 0.1468 |
| C1 | 0.1228 | 0.1259 | 0.0989 | 0.1259 | 0.1033 |
| C2 | 0.1667 | 0.1607 | **0.2523** | 0.1607 | **0.1706** |

Scores were low on this small, imbalanced set. B had the highest accuracy
and C2 the highest macro-F1; neither result establishes field-wide
generalization. See the [PlantDoc evaluation report](reports/plantdoc/plantdoc_external_evaluation_seed_42.md)
for per-class support, mapping, and caveats.

The mapped class supports were small (3–10 images each). The table below
shows every mapped class's support and F1; the full report contains precision,
recall, support, and confusion-matrix details for every pathway.

<details>
<summary>PlantDoc per-class F1 (15 mapped classes)</summary>

| Mapped PlantVillage class | N | A | B | C1 | C2 |
|---|---:|---:|---:|---:|---:|
| Apple · Apple scab | 10 | 0.000 | 0.000 | 0.267 | 0.267 |
| Apple · Cedar apple rust | 10 | 0.000 | 0.000 | 0.000 | 0.167 |
| Corn · Cercospora leaf spot / Gray leaf spot | 3 | 0.222 | 0.364 | 0.167 | 0.400 |
| Corn · Common rust | 10 | 0.231 | 0.323 | 0.222 | 0.333 |
| Grape · Black rot | 8 | 0.000 | 0.000 | 0.000 | 0.000 |
| Potato · Early blight | 6 | 0.000 | 0.000 | 0.000 | 0.000 |
| Potato · Late blight | 5 | 0.000 | 0.000 | 0.000 | 0.000 |
| Squash · Powdery mildew | 6 | 0.353 | 0.462 | 0.462 | 0.444 |
| Tomato · Bacterial spot | 7 | 0.000 | 0.000 | 0.000 | 0.000 |
| Tomato · Early blight | 9 | 0.000 | 0.111 | 0.211 | 0.133 |
| Tomato · Late blight | 9 | 0.182 | 0.324 | 0.222 | 0.279 |
| Tomato · Leaf Mold | 6 | 0.000 | 0.000 | 0.000 | 0.250 |
| Tomato · Septoria leaf spot | 10 | 0.167 | 0.333 | 0.000 | 0.286 |
| Tomato · Tomato Yellow Leaf Curl Virus | 5 | 0.250 | 0.286 | 0.000 | 0.000 |
| Tomato · Tomato mosaic virus | 10 | 0.000 | 0.000 | 0.000 | 0.000 |

</details>

## What the explanations and feature analyses say

The project includes Grad-CAM, SHAP, LIME, layer-wise activations, CKA, and
parameter comparisons. These methods provide complementary views of model
behavior and representation similarity; **they do not prove which semantic
features originated in steel pretraining**.

- Grad-CAM provides selected, class-specific localization examples.
- SHAP and LIME provide local attribution examples; attribution scales are
  method-dependent and should not be compared as one shared score.
- CKA compares activation geometry for specified inputs and layers.
- Parameter cosine compares aligned weights, not visual feature identity.

On the selected Grad-CAM cases, mean top-10% heatmap concentration was
0.8383 (A), 0.8593 (B), 0.8081 (C1), and 0.8683 (C2). B–C2 had the strongest
mean heatmap agreement in this analysis (Pearson 0.6537; top-10% IoU 0.2824).
These descriptive image-level summaries are not measures of explanation
faithfulness or generalization. SHAP attribution L1 means were
1986.80/2175.29/2385.57/2153.85 for A/B/C1/C2; LIME means were
25548.72/25768.47/25332.63/24248.43. The attribution scales are
method-specific and should not be compared across methods as if they were
the same quantity.

In the earlier representation export, steel-transfer parameter cosine was
0.4962 for C1 versus its steel checkpoint and 0.7053 for C2 versus its steel
checkpoint (100 shared tensors). A separate, stratified 608-image analysis
reports the layer-wise CKA matrix below. The earlier CKA export uses a
different input protocol and does not record its actual sample count; do not
combine its values with this table.

<details>
<summary>Layer-wise CKA on the stratified 608-image subset</summary>

| Stage | A–B | A–C1 | A–C2 | B–C1 | B–C2 | C1–C2 |
|---|---:|---:|---:|---:|---:|---:|
| stem | 0.7617 | 0.9836 | 0.8353 | 0.7891 | 0.9784 | 0.8506 |
| layer1 | 0.7781 | 0.9503 | 0.7974 | 0.8262 | 0.9124 | 0.8231 |
| layer2 | 0.6720 | 0.8461 | 0.7354 | 0.7744 | 0.9000 | 0.7974 |
| layer3 | 0.7565 | 0.9195 | 0.7677 | 0.7569 | 0.8186 | 0.7402 |
| layer4 | 0.6775 | 0.8562 | 0.6966 | 0.6694 | 0.7795 | 0.7193 |

</details>

The earlier CKA export uses its own input selection and should be read
separately. Its CSV does not record the actual sample count used; the runner
default is 128.

<details>
<summary>Earlier-protocol CKA matrix (separate input subset)</summary>

| Stage | A–B | A–C1 | A–C2 | B–C1 | B–C2 | C1–C2 |
|---|---:|---:|---:|---:|---:|---:|
| conv1 | 0.9380 | 0.9913 | 0.9588 | 0.9613 | 0.9965 | 0.9722 |
| layer1 | 0.8346 | 0.9545 | 0.8427 | 0.8755 | 0.9462 | 0.8706 |
| layer2 | 0.6110 | 0.8801 | 0.7089 | 0.7638 | 0.9038 | 0.8259 |
| layer3 | 0.7105 | 0.9177 | 0.7224 | 0.7347 | 0.8523 | 0.7063 |
| layer4 | 0.5427 | 0.7967 | 0.6030 | 0.5283 | 0.6721 | 0.6168 |

</details>

The following activation summaries are from the documented stratified
608-image subset. Effective rank summarizes the spread of representation
variance; near-zero fraction is the fraction of pooled activation values
equal to zero under the report's calculation. Neither measure assigns
semantic meaning to units.

<details>
<summary>Layer activation summaries (all pathways and stages)</summary>

| Pathway | Stage | Effective rank | Mean absolute activation | RMS | Near-zero fraction |
|---|---|---:|---:|---:|---:|
| A | stem | 6.32 | 0.66345 | 1.00705 | 0.3344 |
| A | layer1 | 8.82 | 0.97311 | 1.49020 | 0.3013 |
| A | layer2 | 11.99 | 0.61773 | 1.10353 | 0.3976 |
| A | layer3 | 19.18 | 0.44614 | 0.84898 | 0.3941 |
| A | layer4 | 19.32 | 0.78505 | 1.57466 | 0.5006 |
| B | stem | 4.51 | 0.37903 | 0.52869 | 0.2652 |
| B | layer1 | 11.40 | 0.42936 | 0.66874 | 0.3150 |
| B | layer2 | 17.25 | 0.10439 | 0.25257 | 0.6485 |
| B | layer3 | 22.06 | 0.07954 | 0.21058 | 0.7111 |
| B | layer4 | 25.18 | 0.54381 | 1.02644 | 0.4670 |
| C1 | stem | 6.40 | 0.60740 | 0.95204 | 0.3533 |
| C1 | layer1 | 10.26 | 0.87546 | 1.33633 | 0.2675 |
| C1 | layer2 | 14.78 | 0.51771 | 0.99586 | 0.3613 |
| C1 | layer3 | 21.25 | 0.32426 | 0.71253 | 0.4978 |
| C1 | layer4 | 20.75 | 0.69135 | 1.44954 | 0.5255 |
| C2 | stem | 4.97 | 0.35540 | 0.49968 | 0.2514 |
| C2 | layer1 | 11.60 | 0.40547 | 0.65054 | 0.3272 |
| C2 | layer2 | 17.92 | 0.08904 | 0.23805 | 0.6919 |
| C2 | layer3 | 20.23 | 0.09137 | 0.23163 | 0.6968 |
| C2 | layer4 | 21.75 | 0.60068 | 1.12613 | 0.4762 |

</details>

The two CKA analyses use different input protocols: the earlier runner
selects the first `--cka-count` test records (default 128; the CSV does not
store the actual count used), while the later layer-wise analysis uses a
class-stratified 608-image subset. Different values are expected across
different input subsets; they are results for separate analyses, not a
like-for-like discrepancy. Interpret each within its own protocol and avoid
collapsing them into one headline CKA score.

**Source-image examples are intentionally not embedded here.** Image-level
explanations and duplicate-review sheets contain dataset imagery and remain
local until the relevant dataset and individual image rights are reviewed.
The aggregate plots below contain metrics/representations, not the underlying
leaf photographs.

## Complete aggregate-figure gallery

All aggregate plots are included in the repository. Open a section to inspect
the complete set; detailed captions and result records are in the linked
reports.

<details>
<summary>Four-pathway metrics, class-level results, and confusion matrices</summary>

![Overall metrics](reports/figures/four_pathway_overall_metrics_seed_42.png)

![Per-class F1 across the four pathways](reports/figures/four_pathway_per_class_f1_seed_42.png)

![Steel-pretraining effect from random initialization](reports/figures/four_pathway_steel_effect_random_seed_42.png)

![Steel-pretraining effect after ImageNet initialization](reports/figures/four_pathway_steel_effect_imagenet_seed_42.png)

![Four-pathway confusion matrices](reports/figures/four_pathway_confusion_matrices_seed_42.png)

</details>

<details>
<summary>Few-shot comparisons</summary>

![Four-pathway few-shot macro-F1](reports/figures/fewshot_macro_f1_seed_42.png)

![Four-pathway few-shot accuracy and balanced accuracy](reports/figures/fewshot_accuracy_seed_42.png)

![Four-pathway few-shot per-class F1](reports/figures/fewshot_per_class_f1_seed_42.png)

![A/B few-shot macro-F1](reports/figures/fewshot_AB_macro_f1_seed_42.png)

![A/B few-shot accuracy](reports/figures/fewshot_AB_accuracy_seed_42.png)

![A/B few-shot per-class F1](reports/figures/fewshot_AB_per_class_f1_seed_42.png)

![A/B/C1 few-shot macro-F1](reports/figures/fewshot_ABC1_macro_f1_seed_42.png)

![A/B/C1 few-shot accuracy](reports/figures/fewshot_ABC1_accuracy_seed_42.png)

![A/B/C1 few-shot per-class F1](reports/figures/fewshot_ABC1_per_class_f1_seed_42.png)

</details>

<details>
<summary>Baseline and adaptation comparisons</summary>

![A/B baseline confusion matrices](reports/figures/experiment_A_vs_B_confusion_matrices.png)

![A/B baseline overall metrics](reports/figures/experiment_A_vs_B_overall_metrics.png)

![A/B baseline per-class F1](reports/figures/experiment_A_vs_B_per_class_f1.png)

![A/B baseline per-class F1 difference](reports/figures/experiment_A_vs_B_per_class_f1_delta.png)

![Full fine-tuning, linear probe and layer4 adaptation](reports/figures/freezing_comparison_seed_42.png)

</details>

<details>
<summary>Layer-wise activation and representation analysis</summary>

![Layer-wise activation diagnostics](reports/layerwise/activation_diagnostics_seed_42.png)

![Stratified layer-wise CKA](reports/layerwise/stratified_cka_by_stage_seed_42.png)

</details>

## Dataset integrity and limitations

### Dataset snapshots and audits

| Dataset | Recorded snapshot / scope | Audit facts | Role and boundary |
|---|---|---|---|
| NEU-CLS | 1,800 grayscale 200 × 200 images; six classes, 300 each | One exact duplicate pair was found in the Pa class (`Pa_101.bmp`, `Pa_105.bmp`); no unreadable files were recorded in the audit | Source-domain training only; dataset terms remain unverified |
| PlantVillage | Registry expects 54,306 images; the actual experiment manifest contains 54,300 across 38 classes (39,207 train / 4,389 validation / 10,704 test) | Original split has fallback source-leaf ID groups crossing partitions; see below | Primary target benchmark; every result shown here uses the original manifest |
| PlantDoc | Pinned repository revision `5467f6012d78d1c446145d5f582da6096f852ae8`; 2,572 decodable images found vs. 2,598 documented upstream | 28 folder labels; 125 mapped test images before duplicate exclusions, 114 remaining after exact/perceptual review; 15 target labels present | Held-out external evaluation only; no training or checkpoint selection |

PlantVillage split counts are the counts in the local experiment manifest, not
a claim that the upstream dataset distribution or snapshot is identical to
all other releases. The source data, manifests, exclusion ledgers, checkpoints,
and per-image explanation images are not distributed in this repository.

### PlantVillage partition overlap and candidate remediation

The follow-up audit found **222 fallback leaf-ID groups covering 523 images**
crossing original partitions: 196 groups were shared by train and published
test, and 26 by validation and published test. These fallback IDs were
derived from source filenames; the earlier zero-overlap check covered only
IDs present in the leaf map and did not verify fallback IDs. Some reviewed
groups contain highly similar repeated images, so the current test scores
may be optimistic.

A separate, non-destructive candidate manifest preserves published test
membership except exact duplicate copies, removes non-test images whose
source-derived leaf group also appears in test, and removes remaining exact
SHA-256 duplicates:

| Partition | Original manifest | Candidate manifest |
|---|---:|---:|
| Train | 39,207 | 38,944 |
| Validation | 4,389 | 4,353 |
| Test | 10,704 | 10,702 |
| **Total** | **54,300** | **53,999** |

The candidate excludes 285 non-test images with groups represented in test
and 16 exact duplicate copies. It has zero repeated SHA-256 values and zero
manifest leaf-ID groups crossing partitions. This is not a finalized
benchmark: perceptual-hash candidates have not all been adjudicated and the
candidate was not used to train these models. Retraining was deferred; the
direction and size of any resulting metric change are unknown. See the
[complete integrity follow-up](reports/research/05_dataset_integrity_followup.md)
and [candidate split summary](reports/metrics/plantvillage_leakage_safe_split_seed_42.json).

Other important limits:

1. **One seed:** no between-seed uncertainty estimate or significance test.
2. **PlantVillage split overlap:** metrics are not leakage-free independent-leaf
   estimates.
3. **Small external set:** PlantDoc has 114 candidates across 15 mapped
   labels, with low and uneven support.
4. **No causal attribution:** Grad-CAM, SHAP, LIME, CKA, and parameter
   similarity do not prove feature provenance.
5. **Dataset rights:** NEU-CLS terms and individual rights for internet-sourced
   PlantDoc imagery have not been independently verified.
6. **No deployment claim:** this project is not a validated plant-disease
   diagnostic tool.
7. **Source version and rights:** the PlantDoc audit differs from the
   repository's documented image count by 26 files. The repository declares
   CC BY 4.0, but its images were scraped from the internet; that declaration
   does not independently verify every underlying image right.

## Reproducibility

The recorded environment is Python 3.13.1, PyTorch with Apple MPS, and an
Apple M2 MacBook Air with 8 GB unified memory. The training scripts select
MPS when available and fall back to CPU. Temperature telemetry was not
collected because macOS `powermetrics` requires elevated access. Exact
versions and environment setup are recorded in the project requirements and
bootstrap script.

From the project root:

```bash
bash scripts/bootstrap_steel_to_leaf.sh
```

The script creates `.venv` only if absent, installs pinned dependencies,
validates YAML configuration, reports MPS availability, and runs tests. It
does **not** download datasets or model checkpoints. See the
[dataset registry](docs/dataset_registry.md) and
[research protocol](docs/research_protocol.md) before attempting to reproduce
training.

The public project contains source code, configurations, tests, reports,
literature notes, and aggregate figures. It intentionally excludes raw
datasets, processed manifests, checkpoints, training logs, and image-level
explanations. To reproduce training, first obtain each dataset from its
official source, review its terms, arrange it according to
`configs/data/datasets.yaml`, audit it, and build the local manifests. Do not
assume that running the bootstrap script downloads any data or reproduces
the original checkpoint outputs by itself.

### Method-specific caveats

- Few-shot sample counts are 10, 25, 50, and 100 examples per class. These
  runs use one seed and inherit the original split caveat; the complete
  overall metric matrix is in the collapsible table above and all per-class
  values are in the linked report/CSV.
- The frozen linear probe and layer4-only adaptation use the same test
  partition as the full fine-tuning comparison. They measure distinct
  adaptation protocols and should not be described as equivalent to full
  fine-tuning.
- PlantDoc uses strict 38-way argmax. Predictions assigned to any of the 23
  classes absent from its mapped test subset count as incorrect. Its 114
  samples cover 15 mapped labels only.
- Layer-wise CKA uses 16 test images per class (608 total), globally
  average-pooled activations, and pairwise linear CKA. CKA and parameter
  cosine are similarity summaries, not causal evidence.

## Repository guide

| Start here | What it contains |
|---|---|
| [Portfolio summary](reports/research/portfolio_summary.md) | Concise findings and claims the evidence does not support |
| [Four-pathway results](reports/research/04_four_pathway_comparison_seed42.md) | Main comparison, per-class results, figures, and caveat |
| [Split-integrity follow-up](reports/research/05_dataset_integrity_followup.md) | Leakage audit, candidate split, and deferred rerun decision |
| [Few-shot protocol/results](reports/research/06_few_shot_protocol_seed42.md) | Sampling protocol and full few-shot matrix |
| [Freezing comparison](reports/research/07_freezing_comparison_seed42.md) | Linear-probe and partial-adaptation findings |
| [Interpretability report](reports/interpretability/analysis_report.md) | Grad-CAM, SHAP/LIME, CKA, and weight-comparison evidence |
| [Layer-wise report](reports/layerwise/layerwise_analysis_seed_42.md) | Activation summaries and stratified CKA |
| [PlantDoc audit](reports/plantdoc/plantdoc_audit_report.md) | Dataset audit and conservative label mapping |
| [PlantDoc evaluation](reports/plantdoc/plantdoc_external_evaluation_seed_42.md) | External evaluation metrics and per-class support |
| [Results index](reports/README.md) | Navigation for reports and machine-readable outputs |
| [Literature review](docs/literature_review.md) | Focused references on transfer, datasets, XAI, and CKA |
| [Portfolio posting kit](docs/portfolio_posting_kit.md) | Consolidated posting copy, visuals index, and publication checklist |
| [Social post draft](docs/social_post_draft.md) | Draft public post; not published |
| [Data configuration](configs/data/datasets.yaml) | Dataset locations, expected formats, class counts, and intended roles |
| [Baseline configuration](configs/experiments/ab_baseline.yaml) | A/B initialization, target training schedule, and output paths |
| [Steel-transfer configuration](configs/experiments/steel_transfer.yaml) | C1/C2 source/target stages and training schedule |
| [Results index](reports/README.md) | Reports, figures, and machine-readable result files |

### Main code areas

| Area | Purpose |
|---|---|
| `src/steel_to_leaf/` | Reusable dataset, model, training, transfer, and evaluation code |
| `configs/` | Dataset definitions and experiment settings |
| `scripts/` | Dataset audits, manifest construction, analysis, and report utilities |
| `tests/` | Focused checks for data handling and project behavior |
| `notebooks/` | Research exploration and analysis interface |
| `reports/` | Human-readable findings, aggregate figures, and machine-readable metrics |
| `docs/` | Research protocol, data notes, literature context, and posting material |

### Complete per-class PlantVillage F1

Support is the number of examples in the original 10,704-image test
partition. These values are descriptive and retain the split-overlap
caveat. The full precision, recall, F1, support, and planned contrast columns
for every class are available in
[`four_pathway_per_class_metrics_seed_42.csv`](reports/metrics/four_pathway_per_class_metrics_seed_42.csv).

<details>
<summary>Per-class F1 for all 38 target labels</summary>

| PlantVillage class | N | A | B | C1 | C2 |
|---|---:|---:|---:|---:|---:|
| Apple · Apple scab | 127 | 0.880 | 0.942 | 0.862 | 0.976 |
| Apple · Black rot | 146 | 0.947 | 0.973 | 0.940 | 0.993 |
| Apple · Cedar apple rust | 52 | 0.945 | 0.990 | 0.971 | 0.990 |
| Apple · healthy | 286 | 0.926 | 0.979 | 0.942 | 0.937 |
| Blueberry · healthy | 324 | 0.973 | 0.994 | 0.965 | 0.992 |
| Cherry · Powdery mildew | 219 | 0.967 | 0.993 | 0.986 | 0.993 |
| Cherry · healthy | 123 | 0.984 | 0.901 | 0.976 | 0.762 |
| Corn · Cercospora leaf spot / Gray leaf spot | 107 | 0.895 | 0.910 | 0.863 | 0.878 |
| Corn · Common rust | 217 | 0.981 | 0.991 | 0.982 | 0.986 |
| Corn · Northern Leaf Blight | 220 | 0.940 | 0.940 | 0.929 | 0.939 |
| Corn · healthy | 250 | 0.982 | 0.998 | 0.992 | 0.996 |
| Grape · Black rot | 168 | 0.926 | 0.950 | 0.971 | 0.968 |
| Grape · Esca (Black Measles) | 284 | 0.988 | 0.983 | 0.982 | 0.993 |
| Grape · Leaf blight (Isariopsis Leaf Spot) | 204 | 0.971 | 0.988 | 0.976 | 0.974 |
| Grape · healthy | 100 | 0.966 | 1.000 | 0.943 | 0.985 |
| Orange · Haunglongbing (Citrus greening) | 980 | 0.982 | 0.999 | 0.980 | 0.993 |
| Peach · Bacterial spot | 542 | 0.897 | 0.991 | 0.955 | 0.985 |
| Peach · healthy | 71 | 0.935 | 0.940 | 0.957 | 0.882 |
| Pepper, bell · Bacterial spot | 166 | 0.861 | 0.960 | 0.951 | 0.951 |
| Pepper, bell · healthy | 283 | 0.941 | 0.984 | 0.924 | 0.979 |
| Potato · Early blight | 164 | 0.893 | 0.910 | 0.966 | 0.972 |
| Potato · Late blight | 212 | 0.886 | 0.930 | 0.918 | 0.933 |
| Potato · healthy | 32 | 0.400 | 0.935 | 0.842 | 0.861 |
| Raspberry · healthy | 162 | 0.938 | 0.902 | 0.959 | 0.609 |
| Soybean · healthy | 973 | 0.972 | 0.994 | 0.981 | 0.989 |
| Squash · Powdery mildew | 378 | 0.953 | 1.000 | 0.986 | 0.993 |
| Strawberry · Leaf scorch | 200 | 0.983 | 0.978 | 0.973 | 0.983 |
| Strawberry · healthy | 80 | 0.887 | 0.976 | 0.952 | 0.981 |
| Tomato · Bacterial spot | 436 | 0.929 | 0.965 | 0.968 | 0.972 |
| Tomato · Early blight | 215 | 0.769 | 0.945 | 0.854 | 0.922 |
| Tomato · Late blight | 372 | 0.886 | 0.945 | 0.897 | 0.952 |
| Tomato · Leaf Mold | 172 | 0.945 | 0.924 | 0.918 | 0.980 |
| Tomato · Septoria leaf spot | 337 | 0.908 | 0.868 | 0.921 | 0.924 |
| Tomato · Spider mites / Two-spotted spider mite | 320 | 0.901 | 0.983 | 0.967 | 0.983 |
| Tomato · Target Spot | 288 | 0.869 | 0.873 | 0.895 | 0.909 |
| Tomato · Tomato Yellow Leaf Curl Virus | 1,100 | 0.987 | 0.992 | 0.988 | 0.989 |
| Tomato · Tomato mosaic virus | 66 | 0.835 | 0.969 | 0.947 | 1.000 |
| Tomato · healthy | 328 | 0.989 | 0.965 | 0.949 | 0.970 |

</details>

### Complete per-class precision, recall, and F1

Each pathway cell contains precision / recall / F1 rounded to three decimal
places. This is the complete 38-class test metric table; exact floating-point
values and the C1−A / C2−B F1 contrasts are in the linked CSV.

<details>
<summary>All per-class PlantVillage metrics (152 pathway/class rows)</summary>

| PlantVillage class | N | A (P / R / F1) | B (P / R / F1) | C1 (P / R / F1) | C2 (P / R / F1) |
|---|---:|---:|---:|---:|---:|
| Apple · Apple scab | 127 | 0.864 / 0.898 / 0.880 | 0.991 / 0.898 / 0.942 | 0.799 / 0.937 / 0.862 | 0.984 / 0.969 / 0.976 |
| Apple · Black rot | 146 | 0.978 / 0.918 / 0.947 | 0.973 / 0.973 / 0.973 | 0.978 / 0.904 / 0.940 | 0.986 / 1.000 / 0.993 |
| Apple · Cedar apple rust | 52 | 0.897 / 1.000 / 0.945 | 0.981 / 1.000 / 0.990 | 0.962 / 0.981 / 0.971 | 0.981 / 1.000 / 0.990 |
| Apple · healthy | 286 | 0.952 / 0.902 / 0.926 | 0.966 / 0.993 / 0.979 | 0.923 / 0.962 / 0.942 | 0.919 / 0.955 / 0.937 |
| Blueberry · healthy | 324 | 0.961 / 0.985 / 0.973 | 0.994 / 0.994 / 0.994 | 0.949 / 0.981 / 0.965 | 0.994 / 0.991 / 0.992 |
| Cherry (including sour) · Powdery mildew | 219 | 0.940 / 0.995 / 0.967 | 0.991 / 0.995 / 0.993 | 0.986 / 0.986 / 0.986 | 1.000 / 0.986 / 0.993 |
| Cherry (including sour) · healthy | 123 | 0.976 / 0.992 / 0.984 | 0.820 / 1.000 / 0.901 | 0.961 / 0.992 / 0.976 | 0.615 / 1.000 / 0.762 |
| Corn (maize) · Cercospora leaf spot / Gray leaf spot | 107 | 0.913 / 0.879 / 0.895 | 0.878 / 0.944 / 0.910 | 0.907 / 0.822 / 0.863 | 0.966 / 0.804 / 0.878 |
| Corn (maize) · Common rust | 217 | 0.991 / 0.972 / 0.981 | 0.982 / 1.000 / 0.991 | 0.977 / 0.986 / 0.982 | 0.995 / 0.977 / 0.986 |
| Corn (maize) · Northern Leaf Blight | 220 | 0.918 / 0.964 / 0.940 | 0.953 / 0.927 / 0.940 | 0.909 / 0.950 / 0.929 | 0.907 / 0.973 / 0.939 |
| Corn (maize) · healthy | 250 | 0.984 / 0.980 / 0.982 | 0.996 / 1.000 / 0.998 | 0.996 / 0.988 / 0.992 | 0.992 / 1.000 / 0.996 |
| Grape · Black rot | 168 | 0.886 / 0.970 / 0.926 | 0.994 / 0.911 / 0.950 | 0.954 / 0.988 / 0.971 | 0.944 / 0.994 / 0.968 |
| Grape · Esca (Black Measles) | 284 | 0.989 / 0.986 / 0.988 | 0.966 / 1.000 / 0.983 | 0.989 / 0.975 / 0.982 | 0.986 / 1.000 / 0.993 |
| Grape · Leaf blight (Isariopsis Leaf Spot) | 204 | 0.949 / 0.995 / 0.971 | 0.976 / 1.000 / 0.988 | 0.966 / 0.985 / 0.976 | 0.949 / 1.000 / 0.974 |
| Grape · healthy | 100 | 0.951 / 0.980 / 0.966 | 1.000 / 1.000 / 1.000 | 0.893 / 1.000 / 0.943 | 0.971 / 1.000 / 0.985 |
| Orange · Haunglongbing (Citrus greening) | 980 | 0.978 / 0.987 / 0.982 | 0.998 / 1.000 / 0.999 | 0.961 / 1.000 / 0.980 | 0.995 / 0.991 / 0.993 |
| Peach · Bacterial spot | 542 | 0.998 / 0.815 / 0.897 | 1.000 / 0.982 / 0.991 | 0.992 / 0.921 / 0.955 | 0.985 / 0.985 / 0.985 |
| Peach · healthy | 71 | 0.956 / 0.915 / 0.935 | 0.887 / 1.000 / 0.940 | 0.985 / 0.930 / 0.957 | 1.000 / 0.789 / 0.882 |
| Pepper, bell · Bacterial spot | 166 | 0.813 / 0.916 / 0.861 | 0.994 / 0.928 / 0.960 | 0.963 / 0.940 / 0.951 | 0.963 / 0.940 / 0.951 |
| Pepper, bell · healthy | 283 | 0.922 / 0.961 / 0.941 | 0.989 / 0.979 / 0.984 | 1.000 / 0.859 / 0.924 | 0.966 / 0.993 / 0.979 |
| Potato · Early blight | 164 | 0.811 / 0.994 / 0.893 | 1.000 / 0.835 / 0.910 | 0.994 / 0.939 / 0.966 | 0.981 / 0.963 / 0.972 |
| Potato · Late blight | 212 | 0.872 / 0.901 / 0.886 | 0.995 / 0.873 / 0.930 | 0.889 / 0.948 / 0.918 | 0.984 / 0.887 / 0.933 |
| Potato · healthy | 32 | 1.000 / 0.250 / 0.400 | 0.967 / 0.906 / 0.935 | 0.960 / 0.750 / 0.842 | 0.775 / 0.969 / 0.861 |
| Raspberry · healthy | 162 | 0.993 / 0.889 / 0.938 | 1.000 / 0.821 / 0.902 | 0.981 / 0.938 / 0.959 | 1.000 / 0.438 / 0.609 |
| Soybean · healthy | 973 | 0.959 / 0.986 / 0.972 | 0.997 / 0.992 / 0.994 | 0.974 / 0.989 / 0.981 | 0.992 / 0.987 / 0.989 |
| Squash · Powdery mildew | 378 | 0.913 / 0.997 / 0.953 | 1.000 / 1.000 / 1.000 | 0.974 / 0.997 / 0.986 | 0.997 / 0.989 / 0.993 |
| Strawberry · Leaf scorch | 200 | 0.980 / 0.985 / 0.983 | 0.961 / 0.995 / 0.978 | 0.952 / 0.995 / 0.973 | 0.966 / 1.000 / 0.983 |
| Strawberry · healthy | 80 | 0.887 / 0.887 / 0.887 | 0.952 / 1.000 / 0.976 | 0.919 / 0.988 / 0.952 | 0.975 / 0.988 / 0.981 |
| Tomato · Bacterial spot | 436 | 0.899 / 0.961 / 0.929 | 0.961 / 0.968 / 0.965 | 0.988 / 0.950 / 0.968 | 0.962 / 0.982 / 0.972 |
| Tomato · Early blight | 215 | 0.911 / 0.665 / 0.769 | 0.980 / 0.912 / 0.945 | 0.897 / 0.814 / 0.854 | 0.942 / 0.902 / 0.922 |
| Tomato · Late blight | 372 | 0.917 / 0.858 / 0.886 | 0.937 / 0.954 / 0.945 | 0.902 / 0.892 / 0.897 | 0.926 / 0.978 / 0.952 |
| Tomato · Leaf Mold | 172 | 0.937 / 0.953 / 0.945 | 0.974 / 0.878 / 0.924 | 0.862 / 0.983 / 0.918 | 0.982 / 0.977 / 0.980 |
| Tomato · Septoria leaf spot | 337 | 0.882 / 0.935 / 0.908 | 0.776 / 0.985 / 0.868 | 0.964 / 0.881 / 0.921 | 0.897 / 0.953 / 0.924 |
| Tomato · Spider mites / Two-spotted spider mite | 320 | 0.996 / 0.822 / 0.901 | 0.970 / 0.997 / 0.983 | 0.969 / 0.966 / 0.967 | 0.997 / 0.969 / 0.983 |
| Tomato · Target Spot | 288 | 0.805 / 0.944 / 0.869 | 0.978 / 0.788 / 0.873 | 0.932 / 0.861 / 0.895 | 0.954 / 0.868 / 0.909 |
| Tomato · Tomato Yellow Leaf Curl Virus | 1,100 | 0.983 / 0.991 / 0.987 | 0.986 / 0.998 / 0.992 | 0.990 / 0.985 / 0.988 | 0.994 / 0.984 / 0.989 |
| Tomato · Tomato mosaic virus | 66 | 0.980 / 0.727 / 0.835 | 0.984 / 0.955 / 0.969 | 0.954 / 0.939 / 0.947 | 1.000 / 1.000 / 1.000 |
| Tomato · healthy | 328 | 0.994 / 0.985 / 0.989 | 0.932 / 1.000 / 0.965 | 0.904 / 1.000 / 0.949 | 0.943 / 1.000 / 0.970 |

</details>

## References

The project is informed by the focused [literature review](docs/literature_review.md).
Key sources include:

1. Pan & Yang, “A Survey on Transfer Learning,” *IEEE TKDE*, 2010.
   [doi:10.1109/TKDE.2009.191](https://doi.org/10.1109/TKDE.2009.191)
2. Yosinski et al., “How transferable are features in deep neural networks?”
   *NeurIPS*, 2014.
   [Paper](https://papers.neurips.cc/paper/5347-how-transferable-are-features-in-deep-neural-networks)
3. He et al., “Deep Residual Learning for Image Recognition,” *CVPR*, 2016.
   [Paper](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)
4. Hughes & Salathé, “An open access repository of images on plant health,”
   2015. [arXiv:1511.08060](https://arxiv.org/abs/1511.08060)
5. Singh et al., “PlantDoc: A Dataset for Visual Plant Disease Detection,”
   *ACM India Joint International Conference on Data Science and Management
   of Data*, 2020. [doi:10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196)
6. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via
   Gradient-Based Localization,” *ICCV*, 2017.
   [Paper](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
7. Kornblith et al., “Similarity of Neural Network Representations
   Revisited,” *ICML*, 2019.
   [PMLR](https://proceedings.mlr.press/v97/kornblith19a.html)

## Reuse, licensing, and media

No open-source code license is granted. In the absence of a license, the code
is all rights reserved; public visibility does not grant permission to reuse,
modify, or redistribute it. NEU-CLS terms are unverified, PlantVillage terms
must be checked against the applicable source, and the PlantDoc repository's
license declaration does not independently clear every internet-sourced
image.

The aggregate plots in this README contain metrics or representations, not
dataset photographs. Raw datasets, checkpoints, logs, processed manifests,
and image-level Grad-CAM/SHAP/LIME or duplicate-review imagery are excluded
pending rights review. Do not infer permission to redistribute dataset
images from this code repository.

---

This project is a portfolio study of experimental design, implementation,
auditing, and careful interpretation—not a confirmatory scientific claim.
