from pathlib import Path


def portable_path(path: str | Path, project_root: str | Path) -> str:
    """Return project files relative to the project root for saved reports."""
    candidate = Path(path)
    if not candidate.is_absolute():
        return candidate.as_posix()

    try:
        return (
            candidate.resolve()
            .relative_to(Path(project_root).resolve())
            .as_posix()
        )
    except ValueError:
        return candidate.as_posix()
