# STEEL → LEAF: Portfolio Research Summary

## Project framing

This exploratory computer-vision project asks whether supervised learning on
industrial steel-surface defects can provide useful initialization for plant
disease classification. It is presented as a reproducible portfolio study of
experimental design, model training, auditing, and interpretation—not as a
confirmatory scientific claim or a deployable plant-diagnosis system.

## Research question

How do random initialization, ImageNet initialization, and sequential
steel-domain pretraining compare when fine-tuned to classify all 38
PlantVillage crop-disease categories?

## Experimental design

ResNet18 was evaluated through four pathways using seed 42:

| ID | Pathway |
|---|---|
| A | Random initialization → PlantVillage |
| B | ImageNet initialization → PlantVillage |
| C1 | Random initialization → NEU-CLS → PlantVillage |
| C2 | ImageNet initialization → NEU-CLS → PlantVillage |

The primary comparison uses the original PlantVillage split, 38 output
classes, and macro-F1 as the primary metric. Accuracy, balanced accuracy,
per-class metrics, and confusion matrices are also recorded. The same
checkpoints were used for the follow-on analyses; PlantDoc was not used for
training, tuning, or checkpoint selection.

## Main results

| Pathway | PlantVillage accuracy | PlantVillage macro-F1 |
|---|---:|---:|
| A | 0.9424 | 0.9163 |
| B | **0.9696** | **0.9594** |
| C1 | 0.9571 | 0.9455 |
| C2 | 0.9661 | 0.9493 |

For the planned steel-pretraining contrasts, C1 exceeded A by 2.92 macro-F1
points, while C2 was 1.01 points below B. ImageNet-only B had the highest
macro-F1 in this run. The two steel-pretraining contrasts point in different
directions, so this run does not support a simple claim that steel
pretraining consistently improves transfer.

### Few-shot and adaptation analyses

The four pathways were also compared using 10, 25, 50, and 100 training
examples per class. ImageNet-only B had the highest macro-F1 at all four
sample sizes in this seed-42 run. The results are non-monotonic for some
pathways and remain descriptive, not estimates of between-seed variability.

In the frozen linear-probe comparison, B reached macro-F1 0.9157, while C1
and C2 reached 0.2747 and 0.2976. With layer4 and the classifier trainable,
B reached 0.9670 and C2 reached 0.8793. These results show that outcomes
depend on the adaptation protocol; they do not establish that one domain's
features are universally more useful.

### External PlantDoc evaluation

The audited external candidate set contained 114 images across 15 mapped
classes. It was not used for fitting or selection.

| Pathway | Accuracy (strict 38-way prediction) | Macro-F1 (15 mapped true classes) |
|---|---:|---:|
| A | 0.0965 | 0.0936 |
| B | **0.1842** | 0.1468 |
| C1 | 0.1228 | 0.1033 |
| C2 | 0.1667 | **0.1706** |

These scores are low and based on limited, imbalanced class support. B had
the highest accuracy and C2 the highest macro-F1 on this candidate set.
Neither result establishes field-wide generalization.

## Additional work

- **Explainability:** Grad-CAM for selected cases and SHAP/LIME local
  explanations. These are model-behavior probes, not causal provenance tests.
- **Representation analysis:** layer-wise activation summaries and CKA on a
  fixed 608-image stratified subset. CKA indicates similarity on those inputs;
  it does not identify semantic features or prove steel-feature retention.
- **Weight comparison:** parameter cosine similarities describe weight
  alignment, not direct visual feature identity.
- **Data integrity:** acquisition provenance, image-decoding checks, duplicate
  review, conservative PlantDoc label mapping, and split-overlap investigation.

See the [four-pathway report](./04_four_pathway_comparison_seed42.md),
[few-shot report](./06_few_shot_protocol_seed42.md),
[freezing report](./07_freezing_comparison_seed42.md),
[interpretability report](../interpretability/analysis_report.md),
[layer-wise report](../layerwise/layerwise_analysis_seed_42.md), and
[PlantDoc report](../plantdoc/plantdoc_external_evaluation_seed_42.md) for
details and machine-readable outputs.

## Limitations that define the claim

1. **One seed:** all reported model pathways use seed 42. There is no
   across-seed uncertainty estimate or statistical significance analysis.
2. **PlantVillage split overlap:** a follow-up audit identified 222
   source-derived fallback leaf-ID groups crossing partitions, including
   groups shared by test and training/validation. Existing test scores may
   be optimistic and must not be described as leakage-free independent-leaf
   estimates. The audit produced a candidate manifest, but it was not fully
   adjudicated or used for retraining.
3. **Small external evaluation:** PlantDoc contributes 114 candidates across
   15 mapped classes with low and uneven support.
4. **Dataset rights:** NEU-CLS terms and individual rights for internet-sourced
   PlantDoc images are not fully verified. Do not redistribute raw images
   without appropriate rights review.
5. **No causal feature attribution:** Grad-CAM, SHAP, LIME, CKA, and parameter
   similarities cannot prove that a particular visual feature originated in
   steel pretraining.

Accordingly, the results should be read as exploratory engineering baselines
and a record of what happened under one documented setup. The uncertainty
about split integrity is material; the fact that the candidate manifest
changes a modest fraction of records does not establish that the metric
impact is negligible.

## Reproducibility and scope

The project records configurations, manifests, checkpoints, and analysis
outputs. The local environment used Python 3.13.1, PyTorch MPS on an Apple M2
MacBook Air with 8 GB unified memory.

The current portfolio scope is the completed seed-42 experiments and their
carefully qualified analysis. Split remediation and multi-seed reruns were
deferred. This summary does not claim that they have been completed.
