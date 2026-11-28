import csv
import hashlib
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image

import scripts.audit_plantdoc as audit_module
from scripts.audit_plantdoc import (
    audit,
    duplicate_groups,
    load_mapping,
    scan_plantdoc,
)


def test_mapping_rejects_nonexistent_target_class(tmp_path):
    mapping = tmp_path / "mapping.yaml"
    mapping.write_text(
        yaml.safe_dump({
            "labels": {
                "Tomato leaf": {
                    "plantvillage": "Tomato___Unknown",
                    "rationale": "invalid target",
                }
            }
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unknown PlantVillage target labels"):
        load_mapping(mapping, {"Tomato___healthy"})


def test_scan_records_train_and_test_image_labels(tmp_path):
    source = tmp_path / "source"
    for split in ("train", "test"):
        class_dir = source / split / "Tomato leaf"
        class_dir.mkdir(parents=True)
        Image.new("RGB", (4, 3), color=(1, 2, 3)).save(class_dir / "sample.png")
    labels = {
        "Tomato leaf": {
            "plantvillage": None,
            "rationale": "Disease status unspecified.",
        }
    }

    records, unreadable, non_images, unmapped, stale = scan_plantdoc(source, labels)

    assert len(records) == 2
    assert {record["split"] for record in records} == {"train", "test"}
    assert all(record["mapped_target"] is None for record in records)
    assert unreadable == []
    assert non_images == []
    assert unmapped == []
    assert stale == []


def test_duplicate_groups_groups_by_exact_digest():
    rows = [
        {"sha256": "same", "path": "one"},
        {"sha256": "same", "path": "two"},
        {"sha256": "unique", "path": "three"},
    ]

    groups = duplicate_groups(rows)

    assert list(groups) == ["same"]
    assert [row["path"] for row in groups["same"]] == ["one", "two"]


def test_audit_writes_candidate_manifest_and_summary(tmp_path, monkeypatch):
    root = tmp_path
    monkeypatch.setattr(audit_module, "ROOT", root)
    source = root / "data/raw/plantdoc/source"
    train_image = source / "train" / "Example disease" / "train.png"
    test_image = source / "test" / "Example disease" / "test.png"
    train_image.parent.mkdir(parents=True)
    test_image.parent.mkdir(parents=True)
    image = Image.new("RGB", (16, 16), color=(12, 40, 80))
    image.save(train_image)
    image.save(test_image)

    pv_image = root / "data/raw/plantvillage/pv.png"
    pv_image.parent.mkdir(parents=True)
    Image.new("RGB", (16, 16), color=(210, 170, 20)).save(pv_image)
    digest = hashlib.sha256(pv_image.read_bytes()).hexdigest()
    pv_manifest = root / "data/processed/pv.csv"
    pv_manifest.parent.mkdir(parents=True)
    with pv_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["path", "class", "split", "sha256"]
        )
        writer.writeheader()
        writer.writerow({
            "path": str(pv_image.relative_to(root)),
            "class": "Example___disease",
            "split": "train",
            "sha256": digest,
        })

    mapping = root / "mapping.yaml"
    mapping.write_text(
        yaml.safe_dump({
            "labels": {
                "Example disease": {
                    "plantvillage": "Example___disease",
                    "rationale": "Same disease.",
                }
            }
        }),
        encoding="utf-8",
    )
    reviews = root / "reviews.yaml"
    reviews.write_text(yaml.safe_dump({"reviewed_pairs": []}), encoding="utf-8")
    output = root / "reports/plantdoc"

    audit(SimpleNamespace(
        source=source,
        mapping=mapping,
        phash_review=reviews,
        plantvillage_manifest=pv_manifest,
        target_classes=["Example___disease"],
        output_dir=output,
    ))

    summary = yaml.safe_load((output / "audit_summary.json").read_text())
    with (output / "external_test_candidate_manifest.csv").open() as handle:
        candidates = list(csv.DictReader(handle))
    assert summary["image_count"] == 2
    assert summary["plantdoc_exact_train_test_duplicate_group_count"] == 1
    assert summary["external_test_candidate_count_after_all_duplicate_exclusions"] == 0
    assert candidates == []
