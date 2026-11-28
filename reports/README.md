# Results guide

This folder keeps the complete local result record. Start with the short
portfolio summary; open detailed reports only when you want to inspect a
specific experiment.

## Read in this order

1. [Portfolio summary](research/portfolio_summary.md) — question, headline
   results, and the limitations that govern their interpretation.
2. [Four-pathway comparison](research/04_four_pathway_comparison_seed42.md) —
   primary PlantVillage comparison and per-class findings.
3. [PlantVillage integrity follow-up](research/05_dataset_integrity_followup.md)
   — split-overlap audit and why the current scores remain exploratory.
4. [PlantDoc external evaluation](plantdoc/plantdoc_external_evaluation_seed_42.md)
   — external results, label coverage, and small-sample caveats.
5. Use the other reports below for specific follow-up analyses.

## Folder map

| Folder | What belongs here | Start with |
|---|---|---|
| `research/` | Human-readable project decisions, protocols, and experiment reports | [Portfolio summary](research/portfolio_summary.md) |
| `plantdoc/` | PlantDoc audit, label mapping evidence, predictions, and external metrics | [Evaluation](plantdoc/plantdoc_external_evaluation_seed_42.md) |
| `figures/` | Compact aggregate plots for the main comparisons | [Four-pathway report](research/04_four_pathway_comparison_seed42.md) |
| `metrics/` | Machine-readable overall/per-class results, audit summaries, and per-run JSON | See the experiment-specific report linked above |
| `metrics/near_duplicate_audit/` | Local-only PlantVillage source-group and perceptual-hash audit evidence; candidate tables contain dataset paths | [Integrity follow-up](research/05_dataset_integrity_followup.md) |
| `interpretability/` | Aggregate explainability, CKA, and parameter-similarity outputs | [Analysis report](interpretability/analysis_report.md) |
| `interpretability/gradcam/` | Selected Grad-CAM overlays for A/B/C1/C2 | [Analysis report](interpretability/analysis_report.md) |
| `interpretability/shap/` | Selected SHAP overlays | [Analysis report](interpretability/analysis_report.md) |
| `interpretability/lime/` | Selected LIME overlays | [Analysis report](interpretability/analysis_report.md) |
| `layerwise/` | Activation summaries, stage-wise CKA, and stratified subset evidence | [Layer-wise report](layerwise/layerwise_analysis_seed_42.md) |

## Result types

- Markdown files are the human-facing interpretation and limitations.
- CSV files contain tabular or per-image measurements.
- JSON files contain machine-readable run summaries and audit details.
- PNG files are plots or selected image-level explanations.
- Paths stored in report tables and summaries are relative to the project root.

The image-level explanation directories may contain source dataset imagery.
The project `.gitignore` keeps them local because redistribution rights have
not been established. Raw datasets, processed manifests, checkpoints, and
training logs also remain local and are not intended for repository upload.
Nothing in this index implies those files have been uploaded.

Per-image predictions, attribution tables, activation exports, duplicate
candidate pairs, and image manifests can contain source paths or hashes. These
are also kept local and ignored; only aggregate metrics and summaries are
included in the public repository.
