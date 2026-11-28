# Extended Layer-wise Representation Analysis — Seed 42

## Protocol
- Stratified fixed-test subset: 16 images per class × 38 classes = 608 images.
- Same test images are forwarded through full-data checkpoints A, B, C1 and C2.
- Stage features are globally average pooled; report effective rank, activation magnitude, RMS and near-zero fraction.
- Linear CKA compares aligned pooled features between pathway pairs at each stage.
- MPS is used when available; macOS temperature telemetry is unavailable without root access.
- Results are descriptive, single-seed, and retain the original split caveat.

## Activation summaries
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

## CKA and freezing results
| Stage | A-B | A-C1 | A-C2 | B-C1 | B-C2 | C1-C2 |
|---|---:|---:|---:|---:|---:|---:|
| stem | 0.7617 | 0.9836 | 0.8353 | 0.7891 | 0.9784 | 0.8506 |
| layer1 | 0.7781 | 0.9503 | 0.7974 | 0.8262 | 0.9124 | 0.8231 |
| layer2 | 0.6720 | 0.8461 | 0.7354 | 0.7744 | 0.9000 | 0.7974 |
| layer3 | 0.7565 | 0.9195 | 0.7677 | 0.7569 | 0.8186 | 0.7402 |
| layer4 | 0.6775 | 0.8562 | 0.6966 | 0.6694 | 0.7795 | 0.7193 |

| Pathway | Frozen linear-probe macro-F1 | Layer4-only macro-F1 |
|---|---:|---:|
| A | 0.3034 | 0.6795 |
| B | 0.9157 | 0.9670 |
| C1 | 0.2747 | 0.6544 |
| C2 | 0.2976 | 0.8793 |

The linear-probe scores measure target-label separability of the frozen backbone; the layer4-only scores reflect adaptation of the final residual stage and head. Neither metric nor CKA assigns visual semantics to a channel or proves steel-feature provenance. Similarity values describe representations on this stratified test subset.

## Figures
![Effective rank and activation sparsity](activation_diagnostics_seed_42.png)

![Stage-wise CKA](stratified_cka_by_stage_seed_42.png)

## Machine-readable outputs
- `activation_summary_seed_42.csv`
- `cka_stratified_seed_42.csv`
- `summary_seed_42.json`

The per-image activation export and stratified sample manifest are retained
locally and excluded from the public repository because they contain source
image paths. Aggregate results above remain available in the included files.
