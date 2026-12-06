"""Save extra mixed-class views without editing the original SEM files."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from src.utils.config import Config


def augmentation_quotas(n_sources: int, n_needed: int) -> list[int]:
    """Split ``n_needed`` copies across sources. Earlier sources get one extra."""
    if n_sources < 1:
        raise ValueError("At least one source image is required")
    if n_needed < 0:
        raise ValueError("n_needed cannot be negative")
    base, extra = divmod(n_needed, n_sources)
    return [base + (1 if index < extra else 0) for index in range(n_sources)]


def ensure_mixed_augmentations(
    sources: list[Path],
    output_dir: Path,
    quotas: list[int],
    seed: int,
    config: Config,
) -> list[list[Path]]:
    """Create up to ``quotas[i]`` augmented files for each source.

    Files already on disk for that source are reused. Originals are only read.
    """
    if len(sources) != len(quotas):
        raise ValueError("Each source image needs one augmentation quota")
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = _index_existing(output_dir)
    created: list[list[Path]] = []
    for index, (source, quota) in enumerate(zip(sources, quotas)):
        stem = source.stem
        found = existing.get(stem, [])
        while len(found) < quota:
            copy_index = _next_copy_index(found)
            destination = output_dir / f"train_{stem}_aug_{copy_index:03d}.png"
            image = _read_rgb(source)
            generator = np.random.default_rng(_copy_seed(seed, stem, copy_index))
            _augment_pil(image, generator, config).save(destination)
            found.append(destination)
        created.append(found[:quota])
    return created


def _index_existing(output_dir: Path) -> dict[str, list[Path]]:
    pattern = re.compile(r"^(?:\d+_|train_)(?P<stem>.+)_aug_(?P<index>\d+)$")
    grouped: dict[str, list[tuple[int, Path]]] = {}
    for path in output_dir.iterdir():
        if not path.is_file() or path.suffix.lower() != ".png":
            continue
        match = pattern.match(path.stem)
        if match is None:
            continue
        grouped.setdefault(match.group("stem"), []).append((int(match.group("index")), path))
    return {
        stem: [path for _index, path in sorted(items)]
        for stem, items in grouped.items()
    }


def _next_copy_index(paths: list[Path]) -> int:
    pattern = re.compile(r"_aug_(\d+)$")
    used = []
    for path in paths:
        match = pattern.search(path.stem)
        if match is not None:
            used.append(int(match.group(1)))
    return (max(used) + 1) if used else 0


def _copy_seed(seed: int, stem: str, copy_index: int) -> int:
    digest = sum(ord(character) * (position + 1) for position, character in enumerate(stem))
    return int(seed) + digest + copy_index * 10007


def _read_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _augment_pil(image: Image.Image, generator: np.random.Generator, config: Config) -> Image.Image:
    settings = _settings(config)
    result = image
    if settings["horizontal_flip"] and generator.random() < 0.5:
        result = result.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if settings["vertical_flip"] and generator.random() < 0.5:
        result = result.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if settings["rotation_degrees"] > 0:
        angle = float(generator.uniform(-settings["rotation_degrees"], settings["rotation_degrees"]))
        result = result.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0))
    result = _resized_crop(result, generator, settings["crop_scale_min"], settings["crop_scale_max"])
    if settings["brightness"] > 0:
        factor = 1.0 + float(generator.uniform(-settings["brightness"], settings["brightness"]))
        result = ImageEnhance.Brightness(result).enhance(max(0.0, factor))
    if settings["contrast"] > 0:
        factor = 1.0 + float(generator.uniform(-settings["contrast"], settings["contrast"]))
        result = ImageEnhance.Contrast(result).enhance(max(0.0, factor))
    if settings["gaussian_noise_std"] > 0:
        array = np.asarray(result).astype(np.float32)
        array += generator.normal(0.0, settings["gaussian_noise_std"] * 255.0, array.shape)
        result = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
    return result


def _resized_crop(image: Image.Image, generator: np.random.Generator, scale_min: float, scale_max: float) -> Image.Image:
    width, height = image.size
    scale = float(generator.uniform(scale_min, scale_max))
    crop_width = max(1, int(round(width * scale)))
    crop_height = max(1, int(round(height * scale)))
    left = int(generator.integers(0, max(1, width - crop_width + 1)))
    top = int(generator.integers(0, max(1, height - crop_height + 1)))
    cropped = image.crop((left, top, left + crop_width, top + crop_height))
    return cropped.resize((width, height), Image.Resampling.BICUBIC)


def _settings(config: Config) -> dict[str, float | bool]:
    if hasattr(config, "augmentation"):
        augmentation = config.augmentation
        return {
            "horizontal_flip": bool(augmentation.horizontal_flip),
            "vertical_flip": bool(augmentation.vertical_flip),
            "rotation_degrees": float(augmentation.rotation_degrees),
            "crop_scale_min": float(augmentation.crop_scale_min),
            "crop_scale_max": float(augmentation.crop_scale_max),
            "brightness": float(augmentation.brightness),
            "contrast": float(augmentation.contrast),
            "gaussian_noise_std": float(augmentation.gaussian_noise_std),
        }
    return {
        "horizontal_flip": True,
        "vertical_flip": True,
        "rotation_degrees": 15.0,
        "crop_scale_min": 0.8,
        "crop_scale_max": 1.0,
        "brightness": 0.1,
        "contrast": 0.1,
        "gaussian_noise_std": 0.02,
    }
