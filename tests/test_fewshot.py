import csv

import pytest
import torch

from src.steel_to_leaf.model import create_resnet18
from src.steel_to_leaf.train_fewshot import (
    initialize_model,
    select_few_shot_rows,
    write_sample_manifest,
)


def rows_for(classes, count=12):
    return [
        {
            "path": f"data/{class_name}/{index:03}.jpg",
            "class": class_name,
            "sha256": f"{class_name}-{index}",
        }
        for class_name in classes
        for index in range(count)
    ]


def test_few_shot_selection_is_reproducible_balanced_and_nested():
    classes = ["Class_A", "Class_B"]
    train_rows = rows_for(classes)

    first = select_few_shot_rows(train_rows, classes, [2, 4], seed=42)
    second = select_few_shot_rows(train_rows, classes, [2, 4], seed=42)

    assert first == second
    assert len(first[2]) == 4
    assert len(first[4]) == 8
    for class_name in classes:
        smaller = {
            row["path"] for row in first[2] if row["class"] == class_name
        }
        larger = {
            row["path"] for row in first[4] if row["class"] == class_name
        }
        assert len(smaller) == 2
        assert len(larger) == 4
        assert smaller <= larger


def test_few_shot_selection_rejects_insufficient_class_support():
    rows = rows_for(["Class_A"], count=2)

    with pytest.raises(ValueError, match="required"):
        select_few_shot_rows(rows, ["Class_A", "Class_B"], [3], seed=42)


def test_sample_manifest_is_valid_csv_and_refuses_different_replacement(tmp_path):
    selections = {
        1: [
            {"path": "images/class,a/image.jpg", "class": "Class,A", "sha256": "abc"},
            {"path": "images/class_b/image.jpg", "class": "Class_B", "sha256": "def"},
        ],
    }
    output = tmp_path / "samples.csv"

    write_sample_manifest(output, selections)
    write_sample_manifest(output, selections)
    with output.open(newline="") as handle:
        loaded = list(csv.DictReader(handle))
    assert loaded[0]["class"] == "Class,A"
    assert loaded[0]["path"] == "images/class,a/image.jpg"

    changed = {
        1: [
            {"path": "images/other.jpg", "class": "Class,A", "sha256": "xyz"},
            selections[1][1],
        ],
    }
    with pytest.raises(FileExistsError, match="refusing to replace"):
        write_sample_manifest(output, changed)


def test_steel_initialization_transfers_backbone_and_replaces_head(tmp_path):
    source = create_resnet18(num_classes=6, pretrained=False)
    source_path = tmp_path / "source.pt"
    torch.save({"model_state_dict": source.state_dict()}, source_path)

    transferred = initialize_model(
        "C1",
        num_classes=38,
        source_checkpoints={"C1": str(source_path)},
        device=torch.device("cpu"),
    )

    assert transferred.fc.out_features == 38
    assert torch.equal(transferred.conv1.weight, source.conv1.weight)
    assert transferred.fc.weight.shape[0] == 38
