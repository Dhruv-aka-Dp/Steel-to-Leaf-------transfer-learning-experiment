from pathlib import Path

from steel_to_leaf.data import folder_manifest


def test_folder_manifest_collects_nested_images_and_ignores_other_files(tmp_path: Path) -> None:
    healthy = tmp_path / "train" / "healthy"
    diseased = tmp_path / "validation" / "diseased"
    healthy.mkdir(parents=True)
    diseased.mkdir(parents=True)
    healthy_image = healthy / "leaf.jpg"
    diseased_image = diseased / "leaf.png"
    healthy_image.write_bytes(b"image")
    diseased_image.write_bytes(b"image")
    (healthy / "notes.txt").write_text("not an image")

    assert folder_manifest(tmp_path) == [
        (healthy_image, "healthy"),
        (diseased_image, "diseased"),
    ]
