# PlantVillage Integrity Follow-up — Seed 42 Split

## Summary

A follow-up audit of the existing PlantVillage manifest found source-derived fallback leaf identifiers appearing in more than one partition. The earlier audit's zero-overlap statement covered only IDs present in the leaf map; it did **not** establish zero overlap for fallback IDs.

| Finding | Count |
|---|---:|
| PlantVillage manifest images | 54,300 |
| Records with fallback leaf IDs | 13,189 |
| Fallback leaf-ID groups crossing partitions | **222** |
| Images in those cross-partition groups | **523** |
| Groups shared by published test and training | 196 |
| Groups shared by published test and validation | 26 |
| Known, non-fallback leaf-ID groups crossing partitions | 0 |

The split-crossing fallback identifiers are derived from the image name suffixes. Examples include `fallback_RS_GLSp 4378` and `fallback_RS_NLB 4044`. These repeated source identifiers can indicate the same physical leaf or repeated/copy images despite different file hashes. Visual inspection confirmed highly similar examples among these groups. This makes the current split unsuitable for claiming a strictly independent-leaf test estimate until the groups are resolved.

## Perceptual-hash screen

The read-only pHash screen used 64-bit hashes and reported pairs at Hamming distance ≤6 as **candidates**, not confirmed duplicates:

- 10,622 candidate pairs overall.
- 4,372 candidate pairs cross a partition boundary.
- 16 candidates are known exact-SHA matches; these belong to within-partition duplicate groups.
- At distance ≤2, 25 cross-partition pairs were placed in visual-review sheets. The sample includes both highly similar/repeated images and clearly distinct leaves with similar appearance. Therefore, pHash distance alone is not an exclusion rule; threshold ≤6 is too broad for automatic adjudication.

### Review artifacts

The pHash candidate-pair table, fallback leaf-overlap details and summaries,
and visual review sheets are retained locally under
`reports/metrics/near_duplicate_audit/` and excluded from the public
repository. The tables contain source image paths or hashes, and the review
sheets contain dataset imagery. Aggregate audit counts and decisions are
summarized in this report.
- Audit implementation: [perceptual-hash audit script](../../scripts/audit_near_duplicates.py)

No raw image, original manifest, or trained artifact was modified during screening. A separate candidate manifest was then generated from the original manifest.

## Corrected candidate manifest

Following the source-group policy, a non-destructive candidate manifest now preserves the published test membership except for duplicate exact-file copies, removes non-test images whose class/leaf ID also appears in test, and removes remaining exact SHA-256 duplicates. The original manifest and all experiment artifacts remain untouched.

| Partition | Original | Candidate |
|---|---:|---:|
| Train | 39,207 | 38,944 |
| Validation | 4,389 | 4,353 |
| Test | 10,704 | 10,702 |
| **Total** | **54,300** | **53,999** |

- **285** train/validation images were excluded because their source-derived leaf group also appeared in the published test partition.
- **16** exact duplicate copies were removed (14 train, 2 test).
- The candidate has all 38 classes, zero repeated SHA-256 values, and zero manifest leaf-ID groups crossing partitions.
- The candidate test partition retains the original test membership except for the two exact duplicate copies.

Artifacts:

- The candidate manifest and exclusion ledger are retained locally under
  `data/processed/` and are excluded from public uploads with the source
  dataset. They can be regenerated with the
  [manifest builder](../../scripts/build_leakage_safe_manifest.py).
- [Split summary and hashes](../metrics/plantvillage_leakage_safe_split_seed_42.json)

The focused manifest-builder tests pass (3 passed). This is **not yet final split sign-off**: pHash candidates remain unadjudicated, and pHash alone produced substantial false positives. Do not start the four retraining runs yet.

## Consequence for completed experiments

The A/B/C1/C2 runs remain useful as exploratory engineering baselines, but their reported test metrics may be optimistic because source-derived leaf groups cross from training or validation into the published test partition. Do not describe the current values as leakage-free independent-leaf generalization. The user elected to continue the planned exploratory analyses on this split; any few-shot or external-validation results inherit this limitation.

The candidate manifest removes the 16 exact duplicate copies from the new benchmark data. The existing experiment reports and checkpoints remain tied to the original manifest.

## Decision: defer retraining

The user chose not to rerun the four pathways on the candidate manifest because the change affects 301 of 54,300 manifest records overall. No retraining was started. The original seed-42 runs remain the results used for the current exploratory comparison; the corrected candidate and its audit artifacts are retained in case the work later advances to confirmatory claims.

The number of removed records alone does not establish that the metric impact is negligible: 285 are training/validation images whose source-derived leaf IDs also occur in published test, and the 16 exact duplicates are within-partition copies. The direction and size of any score change are unknown without a controlled rerun. Accordingly, continue to label the existing metrics as exploratory and disclose the unresolved split-group caveat.

The user has elected to set this remediation aside as post-project work and continue the planned analysis on the original split. The same caveat applies to any follow-on results generated from that split.

## If a confirmatory benchmark is needed later

1. Adjudicate the remaining high-priority perceptual-hash candidates, without treating pHash distance alone as proof of duplication.
2. Update the exclusion ledger and regenerate the candidate manifest if manual review identifies additional cross-partition related images.
3. Re-verify zero exact and source-group overlap, then promote the corrected manifest to the primary benchmark input.
4. Rerun A, B, C1, and C2 on the corrected split with the already locked seed-42 settings. The existing checkpoints and reports must remain preserved as exploratory runs.
5. Only then proceed to few-shot experiments or treat the primary four-way comparison as final.

The retraining cost is substantial on the current laptop (historical runs took roughly 1.5–2 hours per pathway); no rerun is currently scheduled.
