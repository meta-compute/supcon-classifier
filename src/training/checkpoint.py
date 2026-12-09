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
    training_method: str = "supervised_contrastive",
) -> None:
    """Atomically save a training checkpoint."""
    destination = Path(path)
    assert_not_protected(destination, protected_checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "training_method": training_method,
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
        raise FileNotFoundError(f"Training checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location="cpu")
    required = ["model_state_dict", "embedding_dim", "projection_dim"]
    missing = [key for key in required if key not in payload]
    if missing:
        raise KeyError(f"Checkpoint {checkpoint_path} is missing keys: {missing}")
    class_names = payload.get("class_names")
    model = TinyViTEncoder(
        checkpoint_path=None,
        timm_name=payload.get("timm_name", TIMM_NAME),
        projection_dim=int(payload["projection_dim"]),
        projection_hidden_dim=payload.get("projection_hidden_dim"),
        freeze_backbone=False,
        num_classes=len(class_names) if class_names else 3,
        class_names=list(class_names) if class_names else None,
    )
    state = payload["model_state_dict"]
    incompatible = model.load_state_dict(state, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    missing = [key for key in incompatible.missing_keys if not str(key).startswith("classifier.")]
    if unexpected or missing:
        raise RuntimeError(
            f"Checkpoint {checkpoint_path} does not match the encoder. "
            f"Missing keys: {missing[:12]}. Unexpected keys: {unexpected[:12]}."
        )
    model.has_trained_classifier = any(str(key).startswith("classifier.") for key in state)
    model.to(device)
    model.eval()
    return model, payload
