import pytest

from scripts.evaluate_plantdoc import read_candidate_manifest, summarize_predictions


def test_summarize_predictions_counts_out_of_scope_labels_as_errors():
    summary = summarize_predictions(
        ["Apple___Apple_scab", "Tomato___Early_blight"],
        [0, 0, 1, 1],
        [0, 2, 1, 2],
    )

    assert summary["sample_count"] == 4
    assert summary["accuracy"] == 0.5
    assert summary["balanced_accuracy"] == 0.5
    assert summary["macro_f1"] == pytest.approx(2 / 3)
    assert summary["predictions_outside_mapped_label_count"] == 2
    assert summary["confusion_matrix"] == [
        [1, 0, 1],
        [0, 1, 1],
        [0, 0, 0],
    ]
    assert summary["per_class"]["Apple___Apple_scab"]["support"] == 2
    assert summary["per_class"]["outside_mapped_labels"]["support"] == 0


def test_summarize_predictions_rejects_empty_or_mismatched_data():
    with pytest.raises(ValueError, match="non-empty"):
        summarize_predictions(["class"], [], [])
    with pytest.raises(ValueError, match="equal length"):
        summarize_predictions(["class"], [0], [0, 0])


def test_manifest_rejects_non_test_or_unmapped_rows(tmp_path):
    manifest = tmp_path / "candidates.csv"
    manifest.write_text(
        "path,plantvillage_class,split,sha256\n"
        "missing.png,Class___disease,train,abc\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-test record"):
        read_candidate_manifest(manifest)
