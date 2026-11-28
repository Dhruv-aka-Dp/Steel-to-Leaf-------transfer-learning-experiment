#!/usr/bin/env python3
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PLANT = ROOT / "data/raw/plantvillage"
NEU = ROOT / "data/raw/steel"
OUTPUT = ROOT / "data/processed"
OUTPUT.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def leaf_id_for(path: Path, leaf_map: dict) -> str:
    identifier = path.name
    if "___" in identifier:
        identifier = identifier.split("___")[-1]
    identifier = identifier.split("copy")[0]
    for suffix in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"):
        if identifier.endswith(suffix):
            identifier = identifier[:-len(suffix)]
    identifier = identifier.strip()
    key = identifier.lower()
    suggestions = leaf_map.get(key, [])
    class_name = path.parent.name
    for suggestion in suggestions:
        if class_name in suggestion:
            return suggestion
    if len(suggestions) == 1:
        return suggestions[0]
    return f"fallback_{identifier}"


leaf_map = json.loads((PLANT / "leaf_grouping/leaf-map.json").read_text())
train_lines = (PLANT / "audited_splits/color_train.txt").read_text().splitlines()
test_lines = (PLANT / "audited_splits/color_test.txt").read_text().splitlines()
train_paths = [PLANT / "data-does-not-exist" for _ in ()]
train_paths = [(PLANT / "color") / line.split("raw/color/", 1)[-1] for line in train_lines]
test_paths = [(PLANT / "color") / line.split("raw/color/", 1)[-1] for line in test_lines]

records = []
for path in train_paths:
    records.append({"path": str(path), "class": path.parent.name, "published_split": "train", "leaf_id": leaf_id_for(path, leaf_map)})
for path in test_paths:
    records.append({"path": str(path), "class": path.parent.name, "published_split": "test", "leaf_id": leaf_id_for(path, leaf_map)})

train_records = [record for record in records if record["published_split"] == "train"]
by_class_leaf = defaultdict(list)
for record in train_records:
    by_class_leaf[(record["class"], record["leaf_id"])].append(record)

rng = random.Random(42)
validation_keys = set()
for class_name in sorted({record["class"] for record in train_records}):
    leaf_ids = sorted({record["leaf_id"] for record in train_records if record["class"] == class_name})
    rng.shuffle(leaf_ids)
    count = max(1, round(len(leaf_ids) * 0.10))
    validation_keys.update((class_name, leaf_id) for leaf_id in leaf_ids[:count])

with (OUTPUT / "plantvillage_manifest.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["path", "class", "split", "leaf_id", "sha256", "width", "height", "mode"])
    writer.writeheader()
    for record in sorted(records, key=lambda item: item["path"]):
        path = Path(record["path"])
        split = record["published_split"]
        if split == "train" and (record["class"], record["leaf_id"]) in validation_keys:
            split = "validation"
        with Image.open(path) as image:
            width, height = image.size
            mode = image.mode
        writer.writerow({"path": record["path"], "class": record["class"], "split": split, "leaf_id": record["leaf_id"], "sha256": sha256(path), "width": width, "height": height, "mode": mode})

neu_records = []
neu_paths = sorted(path for path in (NEU / "images").rglob("*") if path.is_file())
excluded_neu_duplicates = []
for class_name in sorted({path.parent.name for path in neu_paths}):
    class_paths = [path for path in neu_paths if path.parent.name == class_name]
    unique_paths = []
    seen_hashes = {}
    for path in class_paths:
        image_hash = sha256(path)
        if image_hash in seen_hashes:
            excluded_neu_duplicates.append({
                "excluded_path": str(path),
                "retained_path": str(seen_hashes[image_hash]),
                "sha256": image_hash,
            })
            continue
        seen_hashes[image_hash] = path
        unique_paths.append(path)

    rng = random.Random(42)
    shuffled = unique_paths.copy()
    rng.shuffle(shuffled)
    train_end = int(len(shuffled) * 0.70)
    validation_end = int(len(shuffled) * 0.85)
    for index, path in enumerate(shuffled):
        split = "train" if index < train_end else ("validation" if index < validation_end else "test")
        with Image.open(path) as image:
            width, height, mode = image.width, image.height, image.mode
        neu_records.append({"path": str(path), "class": path.parent.name, "split": split, "leaf_id": "", "sha256": sha256(path), "width": width, "height": height, "mode": mode})
with (OUTPUT / "neu_cls_manifest.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["path", "class", "split", "leaf_id", "sha256", "width", "height", "mode"])
    writer.writeheader()
    writer.writerows(neu_records)

with (OUTPUT / "neu_cls_duplicate_audit.json").open("w", encoding="utf-8") as handle:
    json.dump({
        "original_image_count": len(neu_paths),
        "unique_image_count": len(neu_records),
        "excluded_exact_duplicate_copies": excluded_neu_duplicates,
        "policy": "Keep the lexicographically first exact image copy; remove duplicate copies before assigning splits.",
    }, handle, indent=2)
    handle.write("\n")

print("Wrote", OUTPUT / "plantvillage_manifest.csv", "with", len(records), "records")
print("Wrote", OUTPUT / "neu_cls_manifest.csv", "with", len(neu_records), "records")
