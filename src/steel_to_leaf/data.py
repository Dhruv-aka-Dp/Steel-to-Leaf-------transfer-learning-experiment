from pathlib import Path
from typing import Iterable

import torch
from PIL import Image
from torch.utils.data import Dataset


class ImageClassDataset(Dataset):
    def __init__(self, image_paths: Iterable[Path], class_to_idx: dict[str, int], transform=None):
        self.samples = [(Path(path), class_to_idx[Path(path).parent.name]) for path in image_paths]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def folder_manifest(root: Path) -> list[tuple[Path, str]]:
    root = Path(root)
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in suffixes:
            records.append((path, path.parent.name))
    return records
