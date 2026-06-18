"""PyTorch datasets for manifest-based image loading."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .splits import ManifestRow


class ManifestImageDataset(Dataset):
    def __init__(self, rows: list[ManifestRow], transform=None) -> None:
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(Path(row.path)).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return {
            "image": image,
            "label": torch.tensor(row.label, dtype=torch.long),
            "family": row.family,
            "client_id": row.client_id,
        }


def build_transform(image_size: int = 224):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def make_loader(
    rows: list[ManifestRow],
    image_size: int = 224,
    batch_size: int = 16,
    shuffle: bool = False,
    num_workers: int = 2,
) -> DataLoader:
    dataset = ManifestImageDataset(rows, transform=build_transform(image_size))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

