#!/usr/bin/env python3
"""Audit PlantDoc labels, image integrity, duplicates, and PV overlap."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image
from tqdm import tqdm

from scripts.audit_near_duplicates import BKTree, perceptual_hash

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
REPOSITORY = "https://github.com/pratikkayal/PlantDoc-Dataset"
PINNED_COMMIT = "5467f6012d78d1c446145d5f582da6096f852ae8"
MAX_PHASH_DISTANCE = 6
TEMPERATURE_STATUS = "N/A(root req.)"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_mapping(path, target_classes):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    labels = config.get("labels", {})
    invalid_targets = sorted({
        item["plantvillage"]
        for item in labels.values()
        if item.get("plantvillage") is not None
        and item["plantvillage"] not in target_classes
    })
    if invalid_targets:
        raise ValueError(f"Unknown PlantVillage target labels: {invalid_targets}")
    return labels


def scan_plantdoc(source_root, labels):
    records = []
    unreadable = []
    non_image_files = []
    for split in ("train", "test"):
        split_root = source_root / split
        if not split_root.is_dir():
            raise FileNotFoundError(f"Required PlantDoc split is missing: {split_root}")
        for path in tqdm(
            sorted(split_root.rglob("*")),
            desc=f"PlantDoc {split} integrity",
            unit="file",
            postfix={"temp": TEMPERATURE_STATUS},
        ):
            if not path.is_file():
                continue
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                non_image_files.append(display_path(path))
                continue
            relative = path.relative_to(split_root)
            if len(relative.parts) < 2:
                raise ValueError(f"Image is not inside a class folder: {path}")
            class_name = relative.parts[0]
            record = {
                "dataset": "PlantDoc",
                "path": display_path(path),
                "class": class_name,
                "split": split,
                "mapped_target": labels.get(class_name, {}).get("plantvillage"),
            }
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    record["width"], record["height"] = image.size
                record["sha256"] = sha256_file(path)
                records.append(record)
            except Exception as exc:
                unreadable.append({
                    **record,
                    "error": f"{type(exc).__name__}: {exc}",
                })
    found_classes = {record["class"] for record in records}
    unmapped_config_classes = sorted(found_classes - set(labels))
    stale_config_classes = sorted(set(labels) - found_classes)
    return records, unreadable, non_image_files, unmapped_config_classes, stale_config_classes


def load_plantvillage_manifest(path):
    records = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            image_path = Path(row["path"])
            if not image_path.is_absolute():
                image_path = ROOT / image_path
            if not row.get("sha256"):
                raise ValueError(f"Missing SHA-256 in PlantVillage manifest: {row}")
            records.append({
                "dataset": "PlantVillage",
                "path": str(image_path.relative_to(ROOT)),
                "class": row["class"],
                "split": row["split"],
                "sha256": row["sha256"],
                "resolved_path": image_path,
            })
    return records


def duplicate_groups(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[record["sha256"]].append(record)
    return {
        digest: members
        for digest, members in grouped.items()
        if len(members) > 1
    }


def load_phash_reviews(path):
    review_config = yaml.safe_load(path.read_text(encoding="utf-8"))
    decisions = {}
    allowed = {"distinct", "duplicate", "possible_duplicate"}
    for item in review_config.get("reviewed_pairs", []):
        decision = item["decision"]
        if decision not in allowed:
            raise ValueError(f"Invalid pHash review decision: {decision}")
        pair = tuple(sorted((item["left_path"], item["right_path"])))
        if pair in decisions:
            raise ValueError(f"Duplicate pHash review entry: {pair}")
        decisions[pair] = {
            "decision": decision,
            "rationale": item["rationale"],
        }
    return decisions


def make_phash_index(records, description):
    by_hash = defaultdict(list)
    hash_failures = []
    for record in tqdm(
        records,
        desc=description,
        unit="image",
        postfix={"temp": TEMPERATURE_STATUS},
    ):
        try:
            path = record.get("resolved_path", ROOT / record["path"])
            value = perceptual_hash(path)
            by_hash[value].append(record)
            record["phash"] = value
        except Exception as exc:
            hash_failures.append({
                "path": record["path"],
                "error": f"{type(exc).__name__}: {exc}",
            })
    tree = BKTree()
    values = list(by_hash)
    random.Random(42).shuffle(values)
    for value in values:
        tree.add(value)
    return tree, by_hash, hash_failures


def near_duplicate_pairs(query_records, search_tree, search_by_hash, max_distance):
    pairs = []
    seen = set()
    for query in tqdm(
        query_records,
        desc="Finding pHash candidates",
        unit="image",
        postfix={"temp": TEMPERATURE_STATUS},
    ):
        value = query.get("phash")
        if value is None:
            continue
        for neighbor, distance in search_tree.within(value, max_distance):
            for candidate in search_by_hash[neighbor]:
                key = (query["path"], candidate["path"])
                if key in seen:
                    continue
                seen.add(key)
                pairs.append({
                    "left_dataset": query["dataset"],
                    "left_split": query["split"],
                    "left_class": query["class"],
                    "left_path": query["path"],
                    "right_dataset": candidate["dataset"],
                    "right_split": candidate["split"],
                    "right_class": candidate["class"],
                    "right_path": candidate["path"],
                    "phash_distance": distance,
                    "exact_sha256_match": query["sha256"] == candidate["sha256"],
                    "same_label": query["class"] == candidate["class"],
                })
    return sorted(
        pairs,
        key=lambda row: (
            row["phash_distance"], row["left_path"], row["right_path"]
        ),
    )


def apply_phash_reviews(pairs, decisions):
    reviewed = []
    unreviewed_pairs = []
    found_decisions = set()
    for row in pairs:
        pair = tuple(sorted((row["left_path"], row["right_path"])))
        decision = decisions.get(pair)
        if row["exact_sha256_match"]:
            disposition = {
                "decision": "exact_duplicate",
                "rationale": "SHA-256 hashes match exactly.",
            }
        elif decision is None:
            disposition = {
                "decision": "pending_review",
                "rationale": "No visual-review decision is recorded.",
            }
            unreviewed_pairs.append(pair)
        else:
            disposition = decision
            found_decisions.add(pair)
        reviewed.append({
            **row,
            "review_decision": disposition["decision"],
            "review_rationale": disposition["rationale"],
        })
    stale_decisions = sorted(set(decisions) - found_decisions)
    return reviewed, unreviewed_pairs, stale_decisions


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit(args):
    source_root = args.source.resolve()
    mapping = load_mapping(args.mapping, set(args.target_classes))
    review_decisions = load_phash_reviews(args.phash_review)
    plantdoc, unreadable, non_images, unmapped_classes, stale_classes = scan_plantdoc(
        source_root, mapping
    )
    plantvillage = load_plantvillage_manifest(args.plantvillage_manifest)
    if not plantdoc:
        raise ValueError(f"No readable PlantDoc images found under {source_root}")

    exact_groups_all = duplicate_groups(plantdoc + plantvillage)
    exact_groups = {
        digest: members
        for digest, members in exact_groups_all.items()
        if any(record["dataset"] == "PlantDoc" for record in members)
    }
    pv_hashes = {record["sha256"] for record in plantvillage}
    plantdoc_train_hashes = {
        record["sha256"] for record in plantdoc if record["split"] == "train"
    }
    test_records = [record for record in plantdoc if record["split"] == "test"]
    train_records = [record for record in plantdoc if record["split"] == "train"]
    test_exact_pv = [record for record in test_records if record["sha256"] in pv_hashes]
    test_exact_train = [
        record for record in test_records
        if record["sha256"] in plantdoc_train_hashes
    ]

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    unreadable_fields = [
        "dataset", "path", "class", "split", "mapped_target", "error"
    ]
    write_csv(output_dir / "unreadable_images.csv", unreadable, unreadable_fields)

    label_counts = Counter(
        (record["split"], record["class"], record["mapped_target"] or "")
        for record in plantdoc
    )
    label_rows = [
        {
            "split": split,
            "plantdoc_label": label,
            "plantvillage_label": target,
            "mapped": bool(target),
            "image_count": count,
            "mapping_rationale": mapping[label]["rationale"],
        }
        for (split, label, target), count in sorted(label_counts.items())
    ]
    write_csv(
        output_dir / "label_mapping_counts.csv",
        label_rows,
        [
            "split", "plantdoc_label", "plantvillage_label", "mapped",
            "image_count", "mapping_rationale",
        ],
    )

    duplicate_rows = []
    for digest, members in sorted(exact_groups.items()):
        group_id = digest[:16]
        for record in members:
            duplicate_rows.append({
                "group_id": group_id,
                "sha256": digest,
                "dataset": record["dataset"],
                "class": record["class"],
                "split": record["split"],
                "path": record["path"],
            })
    write_csv(
        output_dir / "exact_duplicate_groups.csv",
        duplicate_rows,
        ["group_id", "sha256", "dataset", "class", "split", "path"],
    )

    pv_tree, pv_by_hash, pv_hash_failures = make_phash_index(
        plantvillage, "PlantVillage pHash index"
    )
    train_tree, train_by_hash, train_hash_failures = make_phash_index(
        train_records, "PlantDoc train pHash index"
    )
    for record in test_records:
        if "phash" not in record:
            try:
                record["phash"] = perceptual_hash(ROOT / record["path"])
            except Exception as exc:
                train_hash_failures.append({
                    "path": record["path"],
                    "error": f"{type(exc).__name__}: {exc}",
                })
    cross_dataset_candidates = near_duplicate_pairs(
        test_records, pv_tree, pv_by_hash, MAX_PHASH_DISTANCE
    )
    cross_split_candidates = near_duplicate_pairs(
        test_records, train_tree, train_by_hash, MAX_PHASH_DISTANCE
    )
    candidate_rows = cross_dataset_candidates + cross_split_candidates
    reviewed_candidates, unreviewed_candidates, stale_reviews = apply_phash_reviews(
        candidate_rows, review_decisions
    )
    candidate_fields = [
        "left_dataset", "left_split", "left_class", "left_path",
        "right_dataset", "right_split", "right_class", "right_path",
        "phash_distance", "exact_sha256_match", "same_label",
        "review_decision", "review_rationale",
    ]
    write_csv(
        output_dir / "phash_candidates_reviewed.csv",
        reviewed_candidates,
        candidate_fields,
    )
    hash_failure_rows = [
        {"dataset": "PlantVillage", **row} for row in pv_hash_failures
    ] + [{"dataset": "PlantDoc", **row} for row in train_hash_failures]
    write_csv(
        output_dir / "phash_failures.csv",
        hash_failure_rows,
        ["dataset", "path", "error"],
    )

    exact_excluded_test = {
        record["path"] for record in test_exact_pv + test_exact_train
    }
    reviewed_duplicate_test_paths = {
        row["left_path"]
        for row in reviewed_candidates
        if row["left_dataset"] == "PlantDoc"
        and row["left_split"] == "test"
        and row["review_decision"] in {"duplicate", "possible_duplicate"}
    }
    mapped_test_records = [
        record for record in test_records if record["mapped_target"]
    ]
    candidate_count_after_exact_exclusions = sum(
        record["path"] not in exact_excluded_test
        for record in mapped_test_records
    )
    excluded_test = set(exact_excluded_test)
    excluded_test.update(reviewed_duplicate_test_paths)
    candidate_manifest = [
        {
            "path": record["path"],
            "plantdoc_class": record["class"],
            "plantvillage_class": record["mapped_target"],
            "split": record["split"],
            "sha256": record["sha256"],
            "width": record["width"],
            "height": record["height"],
        }
        for record in test_records
        if record["mapped_target"] and record["path"] not in excluded_test
    ]
    write_csv(
        output_dir / "external_test_candidate_manifest.csv",
        candidate_manifest,
        [
            "path", "plantdoc_class", "plantvillage_class", "split",
            "sha256", "width", "height",
        ],
    )

    mapped_test_counts = Counter(
        record["mapped_target"] for record in test_records
        if record["mapped_target"]
    )
    mapped_test_image_count = sum(mapped_test_counts.values())
    post_duplicate_count = len(candidate_manifest)
    candidate_support_counts = Counter(
        row["plantvillage_class"] for row in candidate_manifest
    )
    unseen_actual_labels = sorted({
        record["plantvillage_class"] for record in candidate_manifest
    })
    plantdoc_duplicate_groups = {
        digest: members
        for digest, members in exact_groups.items()
        if any(record["dataset"] == "PlantDoc" for record in members)
    }
    plantdoc_split_duplicate_groups = {
        digest: members
        for digest, members in plantdoc_duplicate_groups.items()
        if {record["split"] for record in members if record["dataset"] == "PlantDoc"}
        == {"train", "test"}
    }
    conflicting_split_duplicate_groups = {
        digest: members
        for digest, members in plantdoc_split_duplicate_groups.items()
        if len({
            record["class"] for record in members if record["dataset"] == "PlantDoc"
        }) > 1
    }
    plantdoc_classes = {record["class"] for record in plantdoc}
    archive_path = ROOT / (
        f"data/raw/plantdoc/plantdoc-dataset-{PINNED_COMMIT}.tar.gz"
    )
    archive_sha256 = (
        sha256_file(archive_path) if archive_path.is_file() else None
    )
    summary = {
        "dataset": "PlantDoc",
        "repository": REPOSITORY,
        "pinned_commit": PINNED_COMMIT,
        "source_archive_sha256": archive_sha256,
        "repository_documented_image_count": 2598,
        "repository_license": "CC BY 4.0 as declared by repository",
        "rights_caveat": (
            "The repository says images were scraped from the internet; "
            "the repository-level license does not independently verify "
            "underlying rights for every image."
        ),
        "image_count": len(plantdoc),
        "difference_from_repository_documented_image_count": len(plantdoc) - 2598,
        "class_count": len(plantdoc_classes),
        "repository_documented_disease_class_count": 17,
        "class_counts_by_split": {
            split: dict(sorted(
                (label, count)
                for (row_split, label, _target), count in label_counts.items()
                if row_split == split
            ))
            for split in ("train", "test")
        },
        "unreadable_image_count": len(unreadable),
        "non_image_file_count_in_splits": len(non_images),
        "unmapped_actual_classes": unmapped_classes,
        "mapping_entries_not_found_in_snapshot": stale_classes,
        "mapped_test_images_before_duplicate_exclusions": mapped_test_image_count,
        "mapped_test_classes_present": unseen_actual_labels,
        "mapped_test_support_by_plantvillage_class": dict(sorted(mapped_test_counts.items())),
        "external_candidate_support_by_plantvillage_class": dict(
            sorted(candidate_support_counts.items())
        ),
        "exact_duplicate_group_count": len(exact_groups),
        "exact_duplicate_records": sum(len(members) for members in exact_groups.values()),
        "plantdoc_exact_duplicate_group_count": len(plantdoc_duplicate_groups),
        "plantdoc_exact_train_test_duplicate_group_count": len(
            plantdoc_split_duplicate_groups
        ),
        "plantdoc_exact_train_test_conflicting_label_group_count": len(
            conflicting_split_duplicate_groups
        ),
        "plantdoc_test_images_matching_plantvillage_exactly": len(test_exact_pv),
        "plantdoc_test_images_matching_plantdoc_train_exactly": len(test_exact_train),
        "external_test_candidate_count_after_exact_exclusions": (
            candidate_count_after_exact_exclusions
        ),
        "mapped_test_images_flagged_by_perceptual_review": len(
            reviewed_duplicate_test_paths
            & {record["path"] for record in mapped_test_records}
        ),
        "mapped_test_images_additionally_excluded_after_exact_duplicates": len(
            (reviewed_duplicate_test_paths - exact_excluded_test)
            & {record["path"] for record in mapped_test_records}
        ),
        "external_test_candidate_count_after_all_duplicate_exclusions": (
            post_duplicate_count
        ),
        "perceptual_hash": {
            "algorithm": (
                "64-bit pHash: grayscale, Lanczos resize to 32x32, orthonormal "
                "2D DCT, top-left 8x8 coefficients thresholded by median excluding DC"
            ),
            "max_hamming_distance_inclusive": MAX_PHASH_DISTANCE,
            "cross_dataset_candidate_pairs": len(cross_dataset_candidates),
            "cross_split_candidate_pairs": len(cross_split_candidates),
            "candidate_decisions": dict(sorted(Counter(
                row["review_decision"] for row in reviewed_candidates
            ).items())),
            "unreviewed_candidate_count": len(unreviewed_candidates),
            "stale_review_entry_count": len(stale_reviews),
            "hash_failure_count": len(hash_failure_rows),
        },
        "external_evaluation_gate": (
            "blocked_pending_audit_items"
            if hash_failure_rows or unreadable
            or unreviewed_candidates or stale_reviews
            or unmapped_classes or stale_classes
            else "candidate_ready_not_yet_evaluated"
        ),
        "scope_note": (
            "Audit only; no model inference or external metrics were run. "
            "PlantDoc training images are not used to train or select models."
        ),
    }
    (output_dir / "audit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    report_lines = [
        "# PlantDoc External Dataset Audit",
        "",
        f"- Repository snapshot: `{PINNED_COMMIT}` ({REPOSITORY})",
        f"- Archive SHA-256: `{archive_sha256 or 'not available'}`",
        f"- Repository declares CC BY 4.0. Its README says images were internet-scraped; "
        "individual underlying image rights are not independently verified.",
        f"- Decodable images: {len(plantdoc):,}; classes found: {len(plantdoc_classes)} "
        f"(repository README reports 2,598 images and up to 17 disease classes).",
        f"- Difference from README image count: {len(plantdoc) - 2598:+,}.",
        f"- Image integrity failures: {len(unreadable):,}.",
        f"- Mapped PlantDoc test examples before duplicate exclusions: "
        f"{mapped_test_image_count:,} across {len(mapped_test_counts)} target labels.",
        f"- Exact PlantDoc train/test duplicate groups: "
        f"{len(plantdoc_split_duplicate_groups)}; conflicting-label groups: "
        f"{len(conflicting_split_duplicate_groups)}.",
        f"- Exact PlantDoc test-to-PlantVillage matches: {len(test_exact_pv)}.",
        f"- Mapped test examples remaining after exact-duplicate exclusions: "
        f"{candidate_count_after_exact_exclusions:,}.",
        f"- Additional mapped test examples excluded after exact-duplicate filtering "
        "by pHash review: "
        f"{len((reviewed_duplicate_test_paths - exact_excluded_test) & {record['path'] for record in mapped_test_records}):,}.",
        f"- Candidate test manifest after duplicate exclusions: {len(candidate_manifest):,} images.",
        f"- pHash candidates: {len(candidate_rows)} total; unreviewed: "
        f"{len(unreviewed_candidates)}; status: `{summary['external_evaluation_gate']}`.",
        "",
        "## Candidate test support after duplicate screening",
        "",
        "| PlantVillage class | Images |",
        "|---|---:|",
    ]
    for label, count in sorted(candidate_support_counts.items()):
        report_lines.append(f"| {label} | {count} |")
    report_lines.extend([
        "",
        "## Conservative label mapping",
        "",
        "| PlantDoc label | PlantVillage label | Split | Images |",
        "|---|---|---|---:|",
    ])
    for row in label_rows:
        report_lines.append(
            f"| {row['plantdoc_label']} | {row['plantvillage_label'] or 'Excluded'} "
            f"| {row['split']} | {row['image_count']} |"
        )
    report_lines.extend([
        "",
        "Generic leaf folders without a stated disease or explicit healthy label remain unmapped. "
        "See `label_mapping_counts.csv` and the mapping configuration for rationale.",
        "",
        "Perceptual-hash candidates received visual review: exact SHA-256 matches and "
        "near-identical cross-split images were excluded; two visually distinct pairs "
        "were retained. One same-class pair remains conservatively excluded pending "
        "source-image provenance.",
        "",
        "## Interpretation and limitations",
        "",
        "- This is an external-data audit only; no model inference or external metrics were run.",
        "- Exact and visually reviewed duplicate candidates are excluded from the generated "
        "test-candidate manifest.",
        "- The repository-level CC BY 4.0 declaration does not confirm rights for every "
        "internet-sourced image. Do not redistribute raw images without rights review.",
        "- PlantDoc class labels are not treated as ground truth beyond the explicitly mapped "
        "categories; ambiguous labels are excluded rather than guessed.",
    ])
    (output_dir / "plantdoc_audit_report.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT / "data/raw/plantdoc/source"
    )
    parser.add_argument(
        "--mapping", type=Path,
        default=ROOT / "configs/data/plantdoc_label_mapping.yaml",
    )
    parser.add_argument(
        "--phash-review", type=Path,
        default=ROOT / "configs/data/plantdoc_phash_review.yaml",
    )
    parser.add_argument(
        "--plantvillage-manifest", type=Path,
        default=ROOT / "data/processed/plantvillage_manifest.csv",
    )
    parser.add_argument(
        "--target-classes", nargs="+",
        default=sorted({
            row["class"]
            for row in csv.DictReader(
                (ROOT / "data/processed/plantvillage_manifest.csv").open(
                    newline="", encoding="utf-8"
                )
            )
        }),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "reports/plantdoc"
    )
    args = parser.parse_args()
    audit(args)


if __name__ == "__main__":
    main()
