from pathlib import Path

from scripts._paths import portable_path


def test_portable_path_makes_project_paths_relative(tmp_path: Path):
    source = tmp_path / "data" / "images" / "leaf.jpg"

    assert portable_path(source, tmp_path) == "data/images/leaf.jpg"


def test_portable_path_preserves_relative_paths():
    assert (
        portable_path("data/images/leaf.jpg", "/project")
        == "data/images/leaf.jpg"
    )


def test_portable_path_keeps_external_paths_absolute(tmp_path: Path):
    external_path = tmp_path.parent / "outside" / "image.jpg"

    assert portable_path(external_path, tmp_path) == external_path.as_posix()
