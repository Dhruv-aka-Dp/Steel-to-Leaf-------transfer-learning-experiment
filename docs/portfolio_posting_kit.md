# Portfolio posting notes

The public-facing results, shareable aggregate figures, interpretation, and
limitations are consolidated in the [main README](../README.md). This file
keeps the short post copy and a final publication checklist.

## Draft post

I’ve been building **STEEL → LEAF**, a computer-vision portfolio project
exploring a cross-domain transfer-learning question: can a ResNet18 pretrained
on steel-surface defects help classify plant diseases?

I compared four pathways on all 38 PlantVillage classes: random
initialization, ImageNet initialization, and each initialization followed
by NEU-CLS steel pretraining. I also explored few-shot learning, frozen and
partially fine-tuned features, model explanations, layer-wise representation
analysis, and a small PlantDoc external evaluation.

The result was more nuanced than “domain transfer works.” In this
single-seed run, ImageNet-only initialization had the highest PlantVillage
macro-F1. Steel pretraining was associated with a higher score from random
initialization, but not after ImageNet initialization. Performance on the
small PlantDoc candidate set was much lower.

The most important lesson came from the data audit: source-derived
leaf-groups crossed partitions in the original PlantVillage split. So these
results are exploratory and may be optimistic—not leakage-free estimates or
evidence of field performance. I documented the issue rather than presenting
the scores as definitive.

This project has been an exercise in controlled comparisons, reproducibility,
dataset auditing, and honest communication—not just chasing a higher score.

**Repository link:** https://github.com/Dhruv-aka-Dp/Steel-to-Leaf-------transfer-learning-experiment

Keep this draft unpublished until the expanded README is reviewed and the
repository history and commit author attribution have been corrected and
verified under the project owner's GitHub account.

#ComputerVision #TransferLearning #MachineLearning #ReproducibleResearch

## Publication checklist

- [ ] Keep the original PlantVillage split-overlap and single-seed caveats
  visible with any headline results.
- [ ] Keep CKA values tied to their analysis protocols: one export omits the
  actual `--cka-count` used (runner default 128), while the later
  class-stratified analysis uses 608 test images.
- [ ] Do not claim statistical significance, causal feature provenance,
  leakage-free evaluation, or field-wide generalization.
- [ ] Review dataset/source-image rights before attaching Grad-CAM, SHAP,
  LIME, or duplicate-review examples. These images are local and excluded
  from the public README.
- [ ] Keep code all-rights-reserved unless the owner later decides to grant
  an open-source license; public visibility alone does not grant reuse rights.
- [ ] Review the final upload file list and verify the `.gitignore`
  protections for datasets, manifests, environments, checkpoints, logs, and
  image-level explanation assets.
- [ ] Verify the remote commit is attributed to `Dhruv-aka-Dp` and that the
  previously misattributed root upload is no longer the published history.
- [ ] Get explicit authorization before any upload, push, or publication.
- [ ] Confirm the public repository URL and rendered README after the
  attribution/history correction.
