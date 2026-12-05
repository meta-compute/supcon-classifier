"""Select the torch device used for training and inference."""

from __future__ import annotations

import torch


def get_device(preference: str = "auto") -> torch.device:
    """Return a torch device.

    ``auto`` uses CUDA when it is available and otherwise uses CPU.
    Mixed precision is enabled by the trainer only on CUDA.
    """
    if preference in (None, "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(preference)
