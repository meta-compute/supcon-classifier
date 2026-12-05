"""Shared builders for dataset tests."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.utils.config import Config


def write_image(path: Path, colour: tuple[int, int, int] = (80, 80, 80)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 12), colour).save(path)


def make_config(root: Path, image_root: Path, manifest_dir: Path, **data_overrides) -> Config:
    data_section = {
        "image_root": str(image_root),
        "min_expected_per_class": 1,
        "balance_seed": 42,
        "split_seed": 42,
        "train_ratio": 0.70,
        "val_ratio": 0.15,
        "test_ratio": 0.15,
        "group_regex": None,
        "manifest_dir": str(manifest_dir),
    }
    data_section.update(data_overrides)
    return Config(
        {"classes": ["brittle", "mixed", "ductile"], "data": data_section},
        root,
    )


def populate_classes(image_root: Path, counts: dict[str, int]) -> None:
    for class_name, count in counts.items():
        (image_root / class_name).mkdir(parents=True, exist_ok=True)
        for index in range(count):
            write_image(image_root / class_name / f"{class_name}_{index:03d}.png", (index, index, index))
