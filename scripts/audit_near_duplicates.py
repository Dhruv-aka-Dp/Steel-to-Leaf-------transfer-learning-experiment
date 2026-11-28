#!/usr/bin/env python3
"""Screen a manifest for likely near-duplicate images using perceptual hashes.

This is a read-only candidate generator. Perceptual matches require visual
review and are never removed or used to change a split automatically.
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dctn

if __package__:
    from scripts._paths import portable_path
else:
    from _paths import portable_path

ROOT = Path(__file__).resolve().parents[1]


def perceptual_hash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = np.asarray(
            ImageOps.grayscale(image).resize((32, 32), Image.Resampling.LANCZOS),
            dtype=np.float64,
        )
    low_frequencies = dctn(pixels, norm="ortho")[:8, :8]
    coefficients = low_frequencies.flatten()
    median = np.median(coefficients[1:])
    bits = coefficients > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


@dataclass
class BKNode:
    value: int
    children: dict[int, "BKNode"] = field(default_factory=dict)


class BKTree:
    def __init__(self) -> None:
        self.root: BKNode | None = None

    def add(self, value: int) -> None:
        if self.root is None:
            self.root = BKNode(value)
            return
        node = self.root
        while True:
            distance = hamming_distance(value, node.value)
            if distance == 0:
                return
            child = node.children.get(distance)
            if child is None:
                node.children[distance] = BKNode(value)
                return
            node = child

    def within(self, value: int, radius: int) -> list[tuple[int, int]]:
        if self.root is None:
            return []
        found = []
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = hamming_distance(value, node.value)
            if distance <= radius:
                found.append((node.value, distance))
            lower = distance - radius
            upper = distance + radius
            pending.extend(
                child
                for edge_distance, child in node.children.items()
                if lower <= edge_distance <= upper
            )
        return found


def write_review_sheets(
    pairs: list[dict], output_dir: Path, review_distance: int = 2
) -> list[str]:
    review_pairs = [
        pair for pair in pairs
        if not pair["same_split"] and pair["phash_distance"] <= review_distance
    ]
    sheet_paths = []
    pairs_per_sheet = 12
    row_height = 190
    image_size = 150
    column_width = 400
    for sheet_index, start in enumerate(
        range(0, len(review_pairs), pairs_per_sheet), start=1
    ):
        page = review_pairs[start:start + pairs_per_sheet]
        sheet = Image.new("RGB", (column_width * 2, row_height * len(page)), "white")
        draw = ImageDraw.Draw(sheet)
        for row_index, pair in enumerate(page):
            top = row_index * row_height
            draw.text(
                (8, top + 4),
                f"pHash distance {pair['phash_distance']} | "
                f"{pair['left_class']} | {pair['left_split']} vs {pair['right_split']}",
                fill="black",
            )
            for column, side in enumerate(("left", "right")):
                path = ROOT / pair[f"{side}_path"]
                label_x = column * column_width + 8
                image_x = column * column_width + 8
                try:
                    with Image.open(path) as source:
                        thumbnail = source.convert("RGB")
                        thumbnail.thumbnail((image_size, image_size))
                        sheet.paste(thumbnail, (image_x, top + 26))
                except Exception as exc:
                    draw.text(
                        (label_x, top + 30),
                        f"Image unavailable: {exc}",
                        fill="red",
                    )
                filename = path.name
                if len(filename) > 48:
                    filename = filename[:45] + "..."
                draw.text(
                    (label_x, top + 178),
                    filename,
                    fill="black",
                )
        sheet_path = output_dir / (
            f"plantvillage_phash_cross_split_review_{sheet_index:02d}.png"
        )
        sheet.save(sheet_path)
        sheet_paths.append(str(sheet_path))
    return sheet_paths


def audit_fallback_leaf_groups(records: list[dict], output_dir: Path) -> dict:
    groups = defaultdict(list)
    for record in records:
        groups[(record.get("class", ""), record.get("leaf_id", ""))].append(record)

    overlaps = []
    for (class_name, leaf_id), members in groups.items():
        if not leaf_id.startswith("fallback_"):
            continue
        splits = sorted({member.get("split", "") for member in members})
        if len(splits) > 1:
            overlaps.append((class_name, leaf_id, splits, members))

    csv_path = output_dir / "plantvillage_fallback_leaf_split_overlaps.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "class", "leaf_id", "group_splits", "group_image_count",
            "split", "sha256", "path",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for class_name, leaf_id, splits, members in sorted(overlaps):
            for member in sorted(members, key=lambda item: (item.get("split", ""), item["path"])):
                path = Path(member["path"])
                if not path.is_absolute():
                    path = ROOT / path
                try:
                    path = path.relative_to(ROOT)
                except ValueError:
                    pass
                writer.writerow({
                    "class": class_name,
                    "leaf_id": leaf_id,
                    "group_splits": "+".join(splits),
                    "group_image_count": len(members),
                    "split": member.get("split", ""),
                    "sha256": member.get("sha256", ""),
                    "path": str(path),
                })

    split_combinations = Counter(
        "+".join(splits) for _, _, splits, _ in overlaps
    )
    report = {
        "dataset": "PlantVillage",
        "manifest": str(records[0].get("manifest_path", "")) if records else "",
        "fallback_records": sum(
            record.get("leaf_id", "").startswith("fallback_")
            for record in records
        ),
        "fallback_leaf_groups_crossing_splits": len(overlaps),
        "images_in_cross_split_fallback_leaf_groups": sum(
            len(members) for _, _, _, members in overlaps
        ),
        "cross_split_group_combinations": dict(sorted(split_combinations.items())),
        "known_leaf_id_cross_split_groups": sum(
            len({member.get("split", "") for member in members}) > 1
            for (class_name, leaf_id), members in groups.items()
            if not leaf_id.startswith("fallback_")
        ),
        "review_status": (
            "source-derived fallback IDs overlap partitions; determine a "
            "leakage-safe policy before future benchmark runs"
        ),
        "overlap_csv": str(csv_path),
    }
    report_path = output_dir / "plantvillage_fallback_leaf_split_overlaps.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["summary_json"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/processed/plantvillage_manifest.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports/metrics/near_duplicate_audit",
    )
    parser.add_argument(
        "--max-distance",
        type=int,
        default=6,
        help="Maximum 64-bit pHash Hamming distance to report (default: 6).",
    )
    parser.add_argument(
        "--leaf-only",
        action="store_true",
        help="Audit fallback leaf-ID partition overlaps without hashing images.",
    )
    args = parser.parse_args()
    if not 0 <= args.max_distance <= 64:
        parser.error("--max-distance must be between 0 and 64")
    if not args.manifest.is_file():
        parser.error(f"Manifest does not exist: {args.manifest}")

    records = []
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = Path(row["path"])
            if not path.is_absolute():
                path = ROOT / path
            records.append({
                **row,
                "manifest_path": str(args.manifest),
                "resolved_path": path,
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    leaf_report = audit_fallback_leaf_groups(records, args.output_dir)
    if args.leaf_only:
        print(
            "Fallback leaf-ID groups crossing partitions: "
            f"{leaf_report['fallback_leaf_groups_crossing_splits']:,}"
        )
        print(
            "Images in those groups: "
            f"{leaf_report['images_in_cross_split_fallback_leaf_groups']:,}"
        )
        print(f"Details: {leaf_report['overlap_csv']}")
        return 0

    print(f"Hashing {len(records):,} manifest images with 64-bit pHash...")
    hashes: dict[int, list[int]] = {}
    for index, record in enumerate(records, start=1):
        try:
            value = perceptual_hash(record["resolved_path"])
        except Exception as exc:
            raise RuntimeError(
                f"Could not hash image {record['resolved_path']}: {exc}"
            ) from exc
        record["phash"] = value
        hashes.setdefault(value, []).append(index - 1)
        if index % 5000 == 0 or index == len(records):
            print(f"  Hashed {index:,}/{len(records):,}")

    tree = BKTree()
    hash_values = list(hashes)
    random.Random(42).shuffle(hash_values)
    for value in hash_values:
        tree.add(value)

    pairs = []
    seen_hash_pairs = set()
    for value in hash_values:
        for neighbor, distance in tree.within(value, args.max_distance):
            key = (min(value, neighbor), max(value, neighbor))
            if key in seen_hash_pairs:
                continue
            seen_hash_pairs.add(key)
            left_records = hashes[value]
            right_records = hashes[neighbor]
            if value == neighbor:
                index_pairs = (
                    (left_records[i], left_records[j])
                    for i in range(len(left_records))
                    for j in range(i + 1, len(left_records))
                )
            else:
                index_pairs = (
                    (left_index, right_index)
                    for left_index in left_records
                    for right_index in right_records
                )
            for left_index, right_index in index_pairs:
                left = records[left_index]
                right = records[right_index]
                left_path = left["resolved_path"]
                right_path = right["resolved_path"]
                try:
                    left_path = left_path.relative_to(ROOT)
                except ValueError:
                    pass
                try:
                    right_path = right_path.relative_to(ROOT)
                except ValueError:
                    pass
                pairs.append({
                    "phash_distance": distance,
                    "exact_sha256_match": bool(
                        left.get("sha256") and left["sha256"] == right.get("sha256")
                    ),
                    "same_class": left.get("class") == right.get("class"),
                    "same_split": left.get("split") == right.get("split"),
                    "left_split": left.get("split", ""),
                    "right_split": right.get("split", ""),
                    "left_class": left.get("class", ""),
                    "right_class": right.get("class", ""),
                    "left_leaf_id": left.get("leaf_id", ""),
                    "right_leaf_id": right.get("leaf_id", ""),
                    "left_path": str(left_path),
                    "right_path": str(right_path),
                })

    pairs.sort(key=lambda pair: (
        pair["phash_distance"], pair["left_path"], pair["right_path"]
    ))
    csv_path = args.output_dir / "plantvillage_phash_candidates.csv"
    fields = list(pairs[0]) if pairs else [
        "phash_distance", "exact_sha256_match", "same_class", "same_split",
        "left_split", "right_split", "left_class", "right_class",
        "left_leaf_id", "right_leaf_id", "left_path", "right_path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(pairs)

    review_sheets = write_review_sheets(pairs, args.output_dir)
    split_pairs = Counter(
        "same_split" if pair["same_split"] else "cross_split" for pair in pairs
    )
    distance_counts = Counter(pair["phash_distance"] for pair in pairs)
    summary = {
        "dataset": "PlantVillage",
        "manifest": portable_path(args.manifest, ROOT),
        "fallback_leaf_group_audit": leaf_report,
        "image_count": len(records),
        "algorithm": (
            "64-bit pHash: grayscale, Lanczos resize to 32x32, orthonormal 2D DCT, "
            "top-left 8x8 coefficients thresholded by median excluding DC"
        ),
        "max_hamming_distance_inclusive": args.max_distance,
        "candidate_pair_count": len(pairs),
        "candidate_pairs_by_split_relation": dict(sorted(split_pairs.items())),
        "candidate_pairs_by_distance": {
            str(distance): distance_counts[distance]
            for distance in sorted(distance_counts)
        },
        "cross_split_candidates": sum(
            not pair["same_split"] for pair in pairs
        ),
        "exact_sha256_matches_in_candidates": sum(
            pair["exact_sha256_match"] for pair in pairs
        ),
        "cross_split_candidates_at_distance_2_or_less": sum(
            not pair["same_split"] and pair["phash_distance"] <= 2
            for pair in pairs
        ),
        "cross_split_visual_review_sheets": [
            portable_path(path, ROOT) for path in review_sheets
        ],
        "review_status": "candidate screening only; no automatic exclusions",
        "candidate_csv": portable_path(csv_path, ROOT),
    }
    summary_path = args.output_dir / "plantvillage_phash_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Candidate pairs: {len(pairs):,}")
    print(f"Cross-split candidates: {summary['cross_split_candidates']:,}")
    print(f"Exact SHA-256 matches: {summary['exact_sha256_matches_in_candidates']:,}")
    print(f"Candidates: {csv_path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
