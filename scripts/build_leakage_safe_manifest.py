#!/usr/bin/env python3
"""Build a non-destructive PlantVillage manifest without known group overlap."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/plantvillage_manifest.csv"
OUTPUT = ROOT / "data/processed/plantvillage_manifest_leakage_safe_seed_42.csv"
EXCLUSIONS = ROOT / "data/processed/plantvillage_exclusions_leakage_safe_seed_42.csv"
SUMMARY = ROOT / "reports/metrics/plantvillage_leakage_safe_split_seed_42.json"
FIELDS = [
    "path", "class", "split", "leaf_id", "sha256", "width", "height", "mode",
]
SPLIT_PRIORITY = {"test": 0, "validation": 1, "train": 2}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_path(value: str) -> str:
    path = Path(value)
    if path.is_absolute():
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)
    return str(path)


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    missing = set(FIELDS) - set(rows[0])
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    for row in rows:
        row["path"] = relative_path(row["path"])
        if row["split"] not in SPLIT_PRIORITY:
            raise ValueError(f"Unexpected split {row['split']!r} in {row['path']}")
    return rows


def build_manifest(rows: list[dict]) -> tuple[list[dict], list[dict], dict]:
    source_groups = defaultdict(list)
    for row in rows:
        source_groups[(row["class"], row["leaf_id"])].append(row)

    test_overlap_groups = {
        key
        for key, members in source_groups.items()
        if "test" in {member["split"] for member in members}
        and len({member["split"] for member in members}) > 1
    }

    retained = []
    exclusions = []
    for row in rows:
        group_key = (row["class"], row["leaf_id"])
        if group_key in test_overlap_groups and row["split"] != "test":
            exclusions.append({
                **row,
                "exclusion_reason": "fallback_or_leaf_group_overlaps_published_test",
                "retained_duplicate_path": "",
            })
        else:
            retained.append(row)

    hash_groups = defaultdict(list)
    for row in retained:
        hash_groups[row["sha256"]].append(row)

    unique_rows = []
    for digest, members in hash_groups.items():
        classes = {member["class"] for member in members}
        if len(classes) > 1:
            paths = [member["path"] for member in members]
            raise ValueError(
                f"Exact duplicate hash has conflicting labels ({digest}): {paths}"
            )
        ordered = sorted(
            members,
            key=lambda row: (SPLIT_PRIORITY[row["split"]], row["path"]),
        )
        keep = ordered[0]
        unique_rows.append(keep)
        for duplicate in ordered[1:]:
            exclusions.append({
                **duplicate,
                "exclusion_reason": (
                    "exact_sha256_duplicate_within_or_across_partitions"
                ),
                "retained_duplicate_path": keep["path"],
            })

    unique_rows.sort(key=lambda row: row["path"])
    exclusions.sort(key=lambda row: (row["split"], row["class"], row["path"]))
    remaining_groups = defaultdict(set)
    for row in unique_rows:
        remaining_groups[(row["class"], row["leaf_id"])].add(row["split"])
    overlapping_groups = {
        key: sorted(splits)
        for key, splits in remaining_groups.items()
        if len(splits) > 1
    }
    if overlapping_groups:
        raise ValueError(
            "Source leaf identifiers still cross partitions: "
            f"{len(overlapping_groups)} groups"
        )
    hashes = [row["sha256"] for row in unique_rows]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Exact duplicate SHA-256 values remain in the output.")

    before_counts = Counter(row["split"] for row in rows)
    after_counts = Counter(row["split"] for row in unique_rows)
    excluded_counts = Counter(row["split"] for row in exclusions)
    class_splits = defaultdict(Counter)
    for row in unique_rows:
        class_splits[row["class"]][row["split"]] += 1
    empty_class_splits = [
        {"class": class_name, "split": split}
        for class_name, counts in class_splits.items()
        for split in SPLIT_PRIORITY
        if counts[split] == 0
    ]
    if empty_class_splits:
        raise ValueError(f"One or more classes have empty partitions: {empty_class_splits}")

    summary = {
        "dataset": "PlantVillage",
        "seed": 42,
        "input_image_count": len(rows),
        "output_image_count": len(unique_rows),
        "excluded_image_count": len(exclusions),
        "input_split_counts": dict(sorted(before_counts.items())),
        "output_split_counts": dict(sorted(after_counts.items())),
        "excluded_split_counts": dict(sorted(excluded_counts.items())),
        "source_leaf_groups_crossing_test_before": len(test_overlap_groups),
        "source_leaf_non_test_images_removed": sum(
            row["exclusion_reason"] == "fallback_or_leaf_group_overlaps_published_test"
            for row in exclusions
        ),
        "exact_duplicate_images_removed": sum(
            row["exclusion_reason"] == "exact_sha256_duplicate_within_or_across_partitions"
            for row in exclusions
        ),
        "source_leaf_groups_crossing_partitions_after": len(overlapping_groups),
        "unique_sha256_count_after": len(set(hashes)),
        "class_count_after": len(class_splits),
        "test_images_preserved_except_exact_duplicates": (
            after_counts["test"]
            == before_counts["test"] - sum(
                row["split"] == "test"
                and row["exclusion_reason"]
                == "exact_sha256_duplicate_within_or_across_partitions"
                for row in exclusions
            )
        ),
        "scope_note": (
            "Removes non-test images sharing a manifest leaf_id with the published "
            "test split and exact SHA-256 duplicate copies. Perceptual-hash candidates "
            "are not automatically excluded and still require adjudication."
        ),
    }
    return unique_rows, exclusions, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--exclusions", type=Path, default=EXCLUSIONS)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the explicitly named generated outputs if they exist.",
    )
    args = parser.parse_args()
    output_paths = (args.output, args.exclusions, args.summary)
    existing = [path for path in output_paths if path.exists()]
    if existing and not args.force:
        parser.error(
            "Refusing to overwrite existing output(s); choose new paths or pass "
            f"--force: {existing}"
        )

    rows = read_manifest(args.input)
    cleaned, exclusions, summary = build_manifest(rows)
    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({field: row[field] for field in FIELDS} for row in cleaned)

    exclusion_fields = FIELDS + ["exclusion_reason", "retained_duplicate_path"]
    with args.exclusions.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=exclusion_fields)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in exclusion_fields}
            for row in exclusions
        )

    summary.update({
        "input_manifest": relative_path(str(args.input)),
        "input_manifest_sha256": file_sha256(args.input),
        "output_manifest": relative_path(str(args.output)),
        "output_manifest_sha256": file_sha256(args.output),
        "exclusion_ledger": relative_path(str(args.exclusions)),
        "exclusion_ledger_sha256": file_sha256(args.exclusions),
        "status": "candidate_split_built; perceptual candidates not yet adjudicated",
    })
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Input images: {len(rows):,}")
    print(f"Output images: {len(cleaned):,}")
    print(f"Excluded images: {len(exclusions):,}")
    print(f"Output split counts: {summary['output_split_counts']}")
    print(f"Manifest: {args.output}")
    print(f"Exclusion ledger: {args.exclusions}")
    print(f"Summary: {args.summary}")
    print("Status: candidate split built; perceptual candidates remain unadjudicated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
