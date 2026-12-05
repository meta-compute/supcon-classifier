"""Balanced mini-batches with a fixed number of images from each class."""

from __future__ import annotations

import numpy as np
from torch.utils.data import Sampler


class ClassBalancedBatchSampler(Sampler[list[int]]):
    """Yield batches that contain ``samples_per_class`` indices from each class.

    Sampling is without replacement inside an epoch. Call ``set_epoch`` so each
    epoch reshuffles while remaining reproducible from the original seed.
    """

    def __init__(self, class_names: list[str], samples_per_class: int, seed: int):
        if samples_per_class < 1:
            raise ValueError("samples_per_class must be at least 1")
        self.class_names = list(class_names)
        self.samples_per_class = int(samples_per_class)
        self.seed = int(seed)
        self.epoch = 0
        self.classes = list(dict.fromkeys(self.class_names))
        self._pools = {
            class_name: np.flatnonzero(np.asarray(self.class_names) == class_name)
            for class_name in self.classes
        }
        counts = {class_name: int(len(pool)) for class_name, pool in self._pools.items()}
        short = {name: count for name, count in counts.items() if count < self.samples_per_class}
        if short:
            raise ValueError(
                "Not enough images to build a balanced batch. "
                f"Need {self.samples_per_class} per class, found {short}."
            )
        self.num_batches = min(len(pool) // self.samples_per_class for pool in self._pools.values())

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        generator = np.random.default_rng(self.seed + self.epoch)
        class_batches = []
        for class_name in self.classes:
            pool = self._pools[class_name].copy()
            generator.shuffle(pool)
            usable = pool[: self.num_batches * self.samples_per_class]
            class_batches.append(usable.reshape(self.num_batches, self.samples_per_class))
        order = generator.permutation(self.num_batches)
        for batch_index in order:
            parts = [batches[int(batch_index)] for batches in class_batches]
            yield np.concatenate(parts).astype(int).tolist()
