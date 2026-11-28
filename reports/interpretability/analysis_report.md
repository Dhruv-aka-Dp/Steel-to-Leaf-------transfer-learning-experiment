# Interpretability and Feature-Transfer Analysis

## Scope
- Full-data checkpoints A, B, C1 and C2, seed 42
- Fixed test set: 10704 PlantVillage images
- Grad-CAM representative cases: 24
- SHAP/LIME local cases: 8
- Feature-transfer evidence: linear CKA and parameter cosine similarity

## Methods
- Grad-CAM: final ResNet18 layer4 spatial attribution for each pathway's predicted class.
- SHAP: GradientExplainer with 32 fixed test-set backgrounds.
- LIME: 50 superpixels and 100 perturbed samples per local explanation.
- CKA: activation similarity across conv1, layer1, layer2, layer3 and layer4.
- Parameter cosine: shared tensor alignment for C1/C1-Steel and C2/C2-Steel.

## Interpretation
CKA and parameter similarity describe representation and weight alignment. They do not prove that individual steel features remain visually identical after target fine-tuning.
Grad-CAM, SHAP and LIME describe target-model behavior for selected cases; they are not causal evidence of training-data origin.

## Aggregate Findings

### Grad-CAM heatmap concentration
- A mean top-10% concentration: 0.8383; mean center: (0.4851, 0.4767)
- B mean top-10% concentration: 0.8593; mean center: (0.5572, 0.4966)
- C1 mean top-10% concentration: 0.8081; mean center: (0.4936, 0.4974)
- C2 mean top-10% concentration: 0.8683; mean center: (0.5175, 0.5013)

The strongest mean heatmap agreement is B-C2 (Pearson 0.6537; top-10% IoU 0.2824), while A-B is weaker (Pearson 0.2890; top-10% IoU 0.1281). A-C1 is moderately aligned (Pearson 0.5911), and C1-C2 is moderate (Pearson 0.5278). This suggests that target fine-tuning and initialization influence localization, but it is not direct evidence of steel-feature provenance.

### Representation and transferred-weight evidence
- C2/C2-Steel parameter cosine similarity is 0.7053 across 100 shared tensors, higher than C1/C1-Steel at 0.4962.
- C2's relationship with B is comparatively strong at layer4 CKA (0.6721), while C1 retains relatively high CKA with A and C2 in several early/middle stages.
- B-C1 layer4 CKA is 0.5283, lower than C1-C2 at 0.6168 and C2-B at 0.6721.

The later [stratified layer-wise analysis](../layerwise/layerwise_analysis_seed_42.md)
is a separate CKA export and reports different layer4 values (B-C2 0.7795;
B-C1 0.6694) on a documented 608-image subset. The earlier export does not
record a comparable sample count in its summary. Do not combine these values
or select one for a public claim until their provenance and input samples are
reconciled.

### SHAP and LIME
- SHAP attribution L1 means: A 1986.80, B 2175.29, C1 2385.57, C2 2153.85.
- LIME attribution L1 means: A 25548.72, B 25768.47, C1 25332.63, C2 24248.43.

These local explanation magnitudes are pathway-specific and scale-dependent; they support visual case review rather than statistical claims about the source-domain feature origin.

## Reproducibility
- Seed: 42
- Device preference: MPS for Grad-CAM/CKA; CPU for SHAP and LIME
- Original PlantVillage manifest and split caveat apply
-   The selected overlays are retained locally under `gradcam/`, `shap/`, and
  `lime/`, along with per-image attribution tables. They contain source
  dataset imagery or image paths and are excluded from the public repository.
  Their current counts correspond to the 24 Grad-CAM cases and 8 SHAP/LIME
  cases recorded above; unreferenced images from earlier runs are preserved
  under `archive/unreferenced/`.
