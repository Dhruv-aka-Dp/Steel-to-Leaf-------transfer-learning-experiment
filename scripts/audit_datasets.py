#!/usr/bin/env python3
"""Initial STEEL → LEAF dataset integrity audit.

This tool performs local, read-only checks: configuration loading, folder layout,
image decoding, SHA-256 exact duplicates, and class counts. It deliberately does
not infer labels or create dataset splits.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from PIL import Image
except Exception as exc:
    print(f"ERROR: Pillow is required: {exc}", file=sys.stderr)
    raise SystemExit(2)

try:
    import yaml
except Exception:
    yaml = None

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def audit_dataset(root: Path) -> dict:
    report = {
        "root": str(root),
        "exists": root.exists(),
        "images": 0,
        "classes": {},
        "unreadable_images": [],
        "duplicate_groups": [],
        "digest_count": 0,
    }
    if not root.exists():
        return report

    digest_to_paths = defaultdict(list)
    unreadable = []
    class_counts = Counter()

    for path in sorted((p for p in root.rglob("*") if is_image(p)), key=str):
        report["images"] += 1
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            unreadable.append({"path": str(path), "error": str(exc)})

        relative = path.relative_to(root)
        class_name = relative.parts[0] if len(relative.parts) > 1 else "__unclassified__"
        class_counts[class_name] += 1

        try:
            digest_to_paths[sha256(path)].append(str(path))
        except OSError as exc:
            unreadable.append({"path": str(path), "error": str(exc)})

    duplicates = [paths for paths in digest_to_paths.values() if len(paths) > 1]
    report["classes"] = dict(sorted(class_counts.items()))
    report["unreadable_images"] = unreadable
    report["duplicate_groups"] = duplicates
    report["digest_count"] = len(digest_to_paths)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit STEEL → LEAF datasets")
    parser.add_argument("--root", type=Path, default=Path("data/raw"), help="Dataset root")
    parser.add_argument("--config", type=Path, default=Path("configs/data/datasets.yaml"))
    parser.add_argument("--json-out", type=Path, help="Optional JSON report path")
    args = parser.parse_args()

    print("STEEL → LEAF DATASET INTEGRITY AUDIT")
    print("===================================")

    if args.config.exists():
        if yaml is None:
            print("WARNING: PyYAML unavailable; configuration will not be parsed.")
        else:
            with args.config.open("r", encoding="utf-8") as handle:
                config = yaml.safe_load(handle)
            print(f"Config: {args.config} ({len(config.get('datasets', {}))} registered datasets)")
    else:
        print(f"WARNING: config not found: {args.config}")

    roots = []
    for child in sorted(args.root.iterdir()) if args.root.exists() else []:
        if child.is_dir():
            roots.append(child)
    if not roots:
        roots = [args.root]

    combined = {"datasets": []}
    failures = 0
    for root in roots:
        report = audit_dataset(root)
        combined["datasets"].append(report)
        print(f"\nDataset root: {root}")
        print(f"  Exists: {'yes' if report['exists'] else 'no'}")
        print(f"  Images: {report['images']}")
        print(f"  Classes: {report['classes']}")
        print(f"  Unreadable: {len(report['unreadable_images'])}")
        print(f"  Exact duplicate groups: {len(report['duplicate_groups'])}")
        if not report["exists"]:
            failures += 1
        if report["unreadable_images"]:
            failures += 1
        if report["duplicate_groups"]:
            failures += 1

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
        print(f"\nJSON report: {args.json_out}")

    if failures:
        print("\nAUDIT RESULT: REVIEW REQUIRED")
        print("Missing, unreadable, or duplicated data must be investigated before training.")
        return 1

    print("\nAUDIT RESULT: NO LOCAL INTEGRITY DEFECTS DETECTED")
    print("No datasets acquired: this is not approval to train.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
