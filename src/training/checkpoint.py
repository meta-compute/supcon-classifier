"""Save and load contrastive checkpoints without touching the pretrained file."""

from __future__ import annotations

from pathlib import Path

import torch

from src.models.tinyvit_encoder import TIMM_NAME, TinyViTEncoder


def assert_not_protected(path: str | Path, protected_path: str | Path | None) -> None:
    """Refuse to write the original pretrained checkpoint path."""
    if protected_path is None:
        return
    if Path(path).resolve() == Path(protected_path).resolve():
        raise RuntimeError(
            f"Refusing to overwrite the original pretrained checkpoint: {Path(protected_path).resolve()}"
        )


def save_training_checkpoint(
    path: str | Path,
    model: TinyViTEncoder,
    epoch: int,
    val_loss: float,
    protected_checkpoint: str | Path | None,
    metadata: dict,
) -> None:
    """Atomically save a contrastive checkpoint."""
    destination = Path(path)
    assert_not_protected(destination, protected_checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "training_method": "supervised_contrastive",
        "timm_name": model.timm_name,
        "embedding_dim": int(model.embedding_dim),
        "projection_dim": int(model.projection_dim),
        "projection_hidden_dim": int(model.projection_hidden_dim),
    }
    payload.update(metadata)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def load_training_checkpoint(path: str | Path, device: torch.device | str = "cpu"):
    """Rebuild the encoder and load backbone plus projection weights."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Contrastive checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location="cpu")
    required = ["model_state_dict", "embedding_dim", "projection_dim"]
    missing = [key for key in required if key not in payload]
    if missing:
        raise KeyError(f"Checkpoint {checkpoint_path} is missing keys: {missing}")
    model = TinyViTEncoder(
        checkpoint_path=None,
        timm_name=payload.get("timm_name", TIMM_NAME),
        projection_dim=int(payload["projection_dim"]),
        projection_hidden_dim=payload.get("projection_hidden_dim"),
        freeze_backbone=False,
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload
