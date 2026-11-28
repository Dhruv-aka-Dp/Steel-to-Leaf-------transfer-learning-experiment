# Frozen-Feature and Layer-Freezing Comparison — Seed 42

## Protocol
- Same PlantVillage manifest, augmentation, optimizer, batch size, seed and early-stopping rule as full fine-tuning.
- `linear_probe`: freeze the complete backbone and train only the new 38-class classifier.
- `layer4`: freeze stem and layers 1–3; train layer4 and the classifier.
- A starts from seeded random weights, B from ImageNet, C1 from NEU-CLS/random, and C2 from NEU-CLS/ImageNet.
- Best validation macro-F1 checkpoint is selected; test metrics are evaluated after selection.
- Results are single-seed and retain the original PlantVillage split caveat.
- The fixed splits contain 39,207 training, 4,389 validation and 10,704 test images.

## Results
| Pathway | Initialization | Full fine-tune | Frozen linear probe | Train layer4 + classifier |
|---|---|---:|---:|---:|
| A | random | 0.916304 | 0.303435 | 0.679543 |
| B | ImageNet | 0.959446 | 0.915675 | 0.967009 |
| C1 | NEU-CLS from random | 0.945460 | 0.274696 | 0.654445 |
| C2 | NEU-CLS from ImageNet | 0.949312 | 0.297582 | 0.879348 |

![Full fine-tuning, frozen linear probe and layer4-only results](../figures/freezing_comparison_seed_42.png)

## Findings

- The ImageNet-only linear probe reached macro-F1 0.9157, close to its full-fine-tuning baseline (0.9594).
- Training layer4 and the classifier with ImageNet initialization reached 0.9670, comparable to the full-fine-tuning baseline (0.9594) on this seed.
- The C1 and C2 frozen linear probes were much lower (0.2747 and 0.2976), despite strong full-fine-tuning scores. Their steel-pretrained representations were not linearly separable for all 38 target classes under this protocol.
- Training layer4 improved every pathway over its frozen linear probe. It reached 0.6795 for random initialization, 0.6544 for C1 and 0.8793 for C2, still below their respective full-fine-tuning baselines.
- In this restricted adaptation setup, the ImageNet-only layer4 model outperformed the ImageNet→steel C2 layer4 model. This does not isolate a causal steel-pretraining effect: one seed, optimization variation and the original split caveat apply.

## Interpretation cautions
- Linear-probe results assess the separability of frozen features, not end-to-end transfer performance.
- Layer4-only fine-tuning tests whether adapting the final residual stage is sufficient; it does not isolate a single semantic feature.
- The four pathways and two freezing strategies are compared on one seed; no variability or significance claims are supported.
- The PlantVillage fallback leaf-group cross-partition issue documented in the integrity follow-up remains unresolved by design.

## Artifacts
- `reports/metrics/freezing_comparison_seed_42.csv`
- `reports/metrics/freezing_comparison_seed_42.json`
- `reports/figures/freezing_comparison_seed_42.png`
