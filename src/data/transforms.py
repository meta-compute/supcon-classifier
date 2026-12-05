"""Morphology-preserving views for contrastive training and deterministic evaluation."""

from __future__ import annotations

import torch
from torchvision.transforms import (
    CenterCrop,
    ColorJitter,
    Compose,
    InterpolationMode,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    RandomRotation,
    RandomVerticalFlip,
    Resize,
    ToTensor,
)

from src.utils.config import Config


class GaussianNoise:
    """Add mild pixel noise on the 0-1 tensor, before normalisation."""

    def __init__(self, std: float):
        self.std = float(std)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.std <= 0:
            return tensor
        return tensor + torch.randn_like(tensor) * self.std


def normalisation_stats(config: Config) -> tuple[tuple[float, ...], tuple[float, ...]]:
    mean = tuple(float(value) for value in config.normalization.mean)
    std = tuple(float(value) for value in config.normalization.std)
    return mean, std


def build_transforms(config: Config, train: bool) -> Compose:
    """Build the train or evaluation transform.

    Training draws two independent calls of the returned transform per image.
    Evaluation uses resize and centre crop only, so it is deterministic.
    """
    image_size = int(config.image_size)
    mean, std = normalisation_stats(config)
    if train:
        augmentation = config.augmentation
        operations = [
            RandomResizedCrop(
                image_size,
                scale=(float(augmentation.crop_scale_min), float(augmentation.crop_scale_max)),
                interpolation=InterpolationMode.BICUBIC,
            )
        ]
        if bool(augmentation.horizontal_flip):
            operations.append(RandomHorizontalFlip())
        if bool(augmentation.vertical_flip):
            operations.append(RandomVerticalFlip())
        rotation = float(augmentation.rotation_degrees)
        if rotation > 0:
            operations.append(RandomRotation(rotation, interpolation=InterpolationMode.BILINEAR))
        brightness = float(augmentation.brightness)
        contrast = float(augmentation.contrast)
        if brightness > 0 or contrast > 0:
            operations.append(ColorJitter(brightness=brightness, contrast=contrast))
        operations.append(ToTensor())
        noise_std = float(augmentation.gaussian_noise_std)
        if noise_std > 0:
            operations.append(GaussianNoise(noise_std))
        operations.append(Normalize(mean, std))
        return Compose(operations)

    crop_pct = float(config.normalization.crop_pct)
    resize_to = max(image_size, int(round(image_size / crop_pct)))
    return Compose(
        [
            Resize(resize_to, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(image_size),
            ToTensor(),
            Normalize(mean, std),
        ]
    )
