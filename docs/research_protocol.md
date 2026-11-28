# Research Protocol

## Current implementation status (2026-11-28)

The four seed-42 pathways, few-shot matrix, freezing comparisons,
interpretability and representation analyses, and PlantDoc external
evaluation have been run. This protocol records the intended methodology;
the actual scope and deviations are documented in the
[portfolio research summary](../reports/research/portfolio_summary.md) and
[decision log](../reports/research/decision_log.md).

Important deviation: the original PlantVillage split was later found to have
source-derived fallback leaf-ID groups crossing partitions. A candidate
remediated manifest exists, but it was not fully adjudicated or used for
retraining. All current results using the original split remain exploratory
and inherit this limitation. Multi-seed runs were also deferred.

## 1. Research objective

Investigate cross-domain visual representation transfer from
industrial steel surface defects to plant disease classification.

The main objective is to determine whether steel-domain supervised
pretraining improves downstream classification compared with
random initialization and ImageNet initialization.

## 2. Research questions

RQ1:
Does steel-domain pretraining improve plant disease classification
compared with random initialization?

RQ2:
Does steel-domain pretraining provide benefits over ImageNet
initialization?

RQ3:
Do transfer benefits differ across crop species and disease categories?

RQ4:
Does steel-domain pretraining improve few-shot target learning?

RQ5:
Do representations learned through steel pretraining retain useful
performance on an external real-world plant image dataset?

## 3. Hypotheses

H1:
Steel-domain pretraining may provide useful transferable visual features
for plant disease classification.

H2:
The benefit may vary across crop species and disease categories.

H3:
Transfer may be more beneficial when target training data is limited.

H4:
Performance on controlled PlantVillage images may not translate
directly to real-world field images.

These hypotheses will be tested rather than assumed.

## 4. Datasets

Source:
NEU-CLS, six steel surface defect categories.

Primary target:
PlantVillage, all 38 crop-disease categories.

External evaluation:
PlantDoc, using only audited and compatible categories.

## 5. Experimental pathways

A:
Random initialization -> PlantVillage.

B:
ImageNet initialization -> PlantVillage.

C1:
Random initialization -> NEU-CLS -> PlantVillage.

C2:
ImageNet initialization -> NEU-CLS -> PlantVillage.

All pathways must use comparable target partitions, preprocessing,
evaluation metrics, and target training budgets.

For C1 and C2, the steel classification head must be replaced
when moving to the plant target task.

## 6. Model and preprocessing

Architecture: ResNet18.

Input:
- Three-channel RGB input.
- Consistent target resolution.
- Documented normalization.
- Steel grayscale images converted to three channels for compatibility.

Image preprocessing must be consistent across comparable experiments.

Any difference between source-domain and target-domain preprocessing
must be explicitly documented.

## 7. Primary evaluation

Evaluate all 38 PlantVillage categories.

Metrics:
- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Per-class precision, recall, and F1-score
- Confusion matrix

Additional reporting:
- Crop-wise performance
- Disease-wise performance
- Healthy versus diseased performance
- Class support and imbalance
- Training time
- Inference time
- Resource consumption

Macro-F1 is a key metric because class frequencies are unequal.

## 8. Few-shot experiments

Samples per class:
- 10
- 25
- 50
- 100

Run few-shot sampling independently for each class.

Use multiple reproducible random seeds.

Keep validation and test sets fixed across few-shot conditions.

Do not allow test images or test labels to influence sampling,
hyperparameter selection, or training.

## 9. External evaluation

Train and select models using PlantVillage only.

Evaluate selected models on audited PlantDoc images with compatible
labels and a documented class mapping.

Do not silently merge different disease labels.

Report:
- Number of mapped categories
- Number of retained images
- Per-class support
- Macro-F1
- Accuracy
- Confusion matrix
- Excluded categories and reasons

This measures cross-dataset robustness, not universal field performance.

## 10. Additional analyses

- Layer freezing versus full fine-tuning
- Grad-CAM
- Layer-wise representation analysis
- Centered Kernel Alignment (CKA)
- Few-shot transfer
- Crop-level transfer analysis

These analyses follow the main experimental comparison.

## 11. Statistical and reproducibility requirements

For future confirmatory work, use consistent random seeds and report
variation across independent runs. The current portfolio experiments use
seed 42 only and do not estimate this variation.

Record:
- Dataset versions
- Dataset manifests
- Split assignments
- Random seeds
- Initialization strategy
- Hyperparameters
- Training schedules
- Software versions
- Hardware and device
- Training logs
- Checkpoints
- Evaluation outputs

Avoid selecting the best run without reporting the variability.

## 12. Decisions and deviations

The initial design decisions were resolved for the seed-42 exploratory runs;
see the [decision log](../reports/research/decision_log.md) for the recorded
protocol and subsequent decisions. The following limits remain relevant:

- The original PlantVillage split has unresolved fallback leaf-group overlap.
  Remediation and retraining were deferred.
- Results use one seed and do not estimate between-seed variability.
- PlantDoc was audited and used only for external evaluation on 114 candidate
  images across 15 mapped labels.
- NEU-CLS licensing and rights for individual internet-sourced PlantDoc
  images remain unverified; review terms before redistribution.
