import pytest

from scripts.build_leakage_safe_manifest import build_manifest


def record(path, split, leaf_id, digest, class_name="Plant___healthy"):
    return {
        "path": path,
        "class": class_name,
        "split": split,
        "leaf_id": leaf_id,
        "sha256": digest,
        "width": "256",
        "height": "256",
        "mode": "RGB",
    }


def test_build_manifest_removes_test_group_overlap_and_exact_duplicates():
    rows = [
        record("train/related.jpg", "train", "fallback_leaf_1", "a" * 64),
        record("test/related.jpg", "test", "fallback_leaf_1", "b" * 64),
        record("train/duplicate_a.jpg", "train", "fallback_train", "c" * 64),
        record("train/duplicate_b.jpg", "train", "fallback_train", "c" * 64),
        record("train/cross_split_hash.jpg", "train", "fallback_train_hash", "d" * 64),
        record("test/cross_split_hash.jpg", "test", "fallback_test_hash", "d" * 64),
        record("train/unique.jpg", "train", "fallback_unique_train", "e" * 64),
        record("validation/unique.jpg", "validation", "fallback_unique_val", "f" * 64),
        record("test/unique.jpg", "test", "fallback_unique_test", "g" * 64),
    ]

    kept, excluded, summary = build_manifest(rows)

    assert {row["path"] for row in kept} == {
        "test/related.jpg",
        "train/duplicate_a.jpg",
        "test/cross_split_hash.jpg",
        "train/unique.jpg",
        "validation/unique.jpg",
        "test/unique.jpg",
    }
    assert len({row["sha256"] for row in kept}) == len(kept)
    assert summary["source_leaf_groups_crossing_partitions_after"] == 0
    assert summary["source_leaf_groups_crossing_test_before"] == 1
    assert summary["source_leaf_non_test_images_removed"] == 1
    assert summary["exact_duplicate_images_removed"] == 2
    assert {row["path"] for row in excluded} == {
        "train/related.jpg",
        "train/duplicate_b.jpg",
        "train/cross_split_hash.jpg",
    }


def test_build_manifest_rejects_exact_hashes_with_conflicting_classes():
    rows = [
        record("train/a.jpg", "train", "leaf_a", "a" * 64),
        record("test/b.jpg", "test", "leaf_b", "a" * 64, "Plant___disease"),
    ]

    with pytest.raises(ValueError, match="conflicting labels"):
        build_manifest(rows)


def test_build_manifest_rejects_train_validation_leaf_overlap():
    rows = [
        record("train/a.jpg", "train", "fallback_leaf", "a" * 64),
        record("validation/b.jpg", "validation", "fallback_leaf", "b" * 64),
    ]

    with pytest.raises(ValueError, match="still cross partitions"):
        build_manifest(rows)
