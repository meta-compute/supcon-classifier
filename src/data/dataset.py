"""Image datasets for two-view contrastive batches and single-view evaluation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import Compose


class FractureDataset(Dataset):
    """Load SEM images listed in a split manifest.

    With ``two_views=True`` each item is two independent augmentations of the
    same image, sharing one class label. Evaluation uses one deterministic view.
    """

    def __init__(self, frame: pd.DataFrame, transform: Compose, two_views: bool = False):
        if frame.empty:
            raise ValueError("Cannot build a dataset from an empty manifest")
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.two_views = two_views
        self.paths = self.frame["image_path"].tolist()
        self.labels = [int(value) for value in self.frame["label"].tolist()]
        self.class_names = self.frame["class_name"].tolist()

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        path = Path(self.paths[index])
        image = _open_rgb(path)
        label = self.labels[index]
        if self.two_views:
            return self.transform(image), self.transform(image), label, str(path)
        return self.transform(image), label, str(path)


def _open_rgb(path: Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except Exception as exc:
        raise RuntimeError(f"Could not read image: {path}") from exc


def training_frames(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return train and validation rows.

    The test split is discarded here so model selection cannot read it.
    """
    train = manifest[manifest["split"] == "train"].reset_index(drop=True)
    validation = manifest[manifest["split"] == "val"].reset_index(drop=True)
    test_paths = set(manifest.loc[manifest["split"] == "test", "image_path"])
    if set(train["image_path"]) & set(validation["image_path"]):
        raise RuntimeError("Train and validation manifests overlap")
    if set(train["image_path"]) & test_paths or set(validation["image_path"]) & test_paths:
        raise RuntimeError("Train or validation manifests overlap the test split")
    if train.empty or validation.empty:
        raise RuntimeError("Train and validation splits must both be non-empty")
    return train, validation
