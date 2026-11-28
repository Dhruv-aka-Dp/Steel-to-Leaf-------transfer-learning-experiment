# STEEL → LEAF — Dataset Integrity Protocol v1

## Scope

This protocol governs acquisition, auditing, preparation, splitting, and external evaluation. Raw datasets are never silently modified or relabeled.

## Acquisition record

For every dataset, record:

- canonical name and selected version/configuration;
- source URL and download date;
- archive/file hashes;
- license status;
- image format and decoder validity;
- class inventory and original file count;
- provenance for every generated manifest or split.

## Class and image audit

Before training:

1. Decode every image and reject unreadable or truncated files.
2. Verify supported image modes and dimensions.
3. Record class-folder counts and compare with expected counts.
4. Detect exact duplicates using cryptographic hashes.
5. Detect near duplicates using perceptual hashes or a documented embedding method.
6. Audit duplicates within partitions and across train/validation/test and external-dataset sets.
7. Inspect conflicts and document every exclusion or merge.

The initial `scripts/audit_datasets.py` tool implements exact-hash, image-integrity, and class-count checks. Near-duplicate detection remains an explicit follow-on step until image-derived perceptual signatures are enabled and audited.

## Leakage controls

- Keep physical-leaf groups together wherever reliable metadata exists.
- Preserve published PlantVillage test assignments when authentic and verified.
- Create the PlantVillage validation partition only from the published training partition.
- Never tune on test data or external data.
- Record overlap findings and resolution decisions in the audit report.
- Re-audit after any split regeneration.

## PlantVillage

- Use the COLOR configuration.
- Retain all 38 crop-disease categories for the primary benchmark.
- Preserve natural class distribution.
- Keep a fixed held-out test set and a fixed validation set.
- Record class counts and support for every split.
- Report macro-F1 and per-class metrics.

## PlantDoc

PlantDoc is external only. Before use:

1. Verify the actual released folder structure.
2. Document a compatible PlantVillage-to-PlantDoc label mapping.
3. Exclude ambiguous or incompatible labels rather than silently merging them.
4. Detect duplicate and near-duplicate overlap with PlantVillage and other evaluation partitions.
5. Audit every split or preserve original partition evidence.
6. Report retained count, mapped category count, exclusions, and per-class support.

## Audit artifacts

Required outputs:

- machine-readable image manifest;
- SHA-256 digest inventory;
- class-count report;
- unreadable-image report;
- exact- and near-duplicate reports;
- partition overlap report;
- manifest and split hashes;
- random seed and audit code/version record.

## Stopping rule

No training is approved if integrity checks reveal unresolved in-partition duplication, cross-split overlap, unknown provenance, unreadable images, or uncertain external label compatibility.
