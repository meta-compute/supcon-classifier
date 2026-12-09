"""Load TinyViT-21M and expose backbone and projection embeddings."""

from __future__ import annotations

from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from torch import nn

from src.models.projection_head import ProjectionHead

TIMM_NAME = "tiny_vit_21m_224.in1k"
CHECKPOINT_HELP = (
    "Set model.checkpoint_path to a TinyViT-21M weight file. "
    "The loader accepts a timm state dict for tiny_vit_21m_224.in1k, or a dict "
    "with a model_state_dict key. Weights named head.fc.* are the classification "
    "head and are ignored. Backbone features are the pre-logit vector after "
    "head.norm. For this architecture that vector has 576 dimensions. "
    "The original checkpoint is opened read-only and is never overwritten."
)


class TinyViTEncoder(nn.Module):
    """TinyViT-21M backbone plus a separate contrastive projection head.

    ``extract`` returns both the backbone pre-logits and the normalised
    projection. The original classifier is not used.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        timm_name: str = TIMM_NAME,
        projection_dim: int = 128,
        projection_hidden_dim: int | None = None,
        freeze_backbone: bool = False,
        num_classes: int = 3,
        class_names: list[str] | None = None,
    ):
        super().__init__()
        self.timm_name = timm_name
        self.backbone = timm.create_model(timm_name, pretrained=False, num_classes=0)
        self.embedding_dim = int(self.backbone.num_features)
        hidden_dim = self.embedding_dim if projection_hidden_dim is None else int(projection_hidden_dim)
        self.projection = ProjectionHead(self.embedding_dim, hidden_dim, int(projection_dim))
        self.projection_dim = int(projection_dim)
        self.projection_hidden_dim = hidden_dim
        self.classifier = nn.Linear(self.embedding_dim, int(num_classes))
        self.class_names = [str(name) for name in (class_names or ["brittle", "mixed", "ductile"])]
        self.freeze_backbone = bool(freeze_backbone)
        self.has_trained_classifier = False
        self.pretrained_checkpoint_path = None
        if checkpoint_path is not None:
            report = load_backbone_weights(self.backbone, checkpoint_path)
            self.pretrained_checkpoint_path = report["path"]
            if load_classifier_weights(self.classifier, checkpoint_path, self.class_names):
                self.has_trained_classifier = True
        if self.freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def extract(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        backbone = self.backbone(images)
        projection = self.projection(backbone)
        return backbone, projection

    def embed(self, images: torch.Tensor, embedding_type: str = "projection") -> torch.Tensor:
        backbone, projection = self.extract(images)
        if embedding_type == "backbone":
            return F.normalize(backbone, dim=-1)
        if embedding_type == "projection":
            return projection
        raise ValueError("embedding_type must be 'backbone' or 'projection'")


def backbone_state_dict(payload) -> dict[str, torch.Tensor]:
    """Keep TinyViT backbone tensors and drop the classifier and projection."""
    if isinstance(payload, dict) and isinstance(payload.get("model_state_dict"), dict):
        state = payload["model_state_dict"]
    elif isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
        state = payload["state_dict"]
    elif isinstance(payload, dict):
        state = payload
    else:
        raise TypeError("Checkpoint must be a state dict or a dict containing model_state_dict")
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        name = str(key)
        if name.startswith("module."):
            name = name[len("module.") :]
        if name.startswith("backbone."):
            name = name[len("backbone.") :]
        if name.startswith("projection.") or name.startswith("head.fc"):
            continue
        cleaned[name] = value
    return cleaned


def load_classifier_weights(
    classifier: nn.Linear,
    checkpoint_path: str | Path,
    class_names: list[str],
) -> bool:
    """Copy ``head.fc`` into our classifier, in this project's class order.

    The supplied TinyViT file orders its rows brittle, ductile, mixed.
    Training labels here are brittle, mixed, ductile. The rows are permuted
    to match ``class_names`` when the checkpoint stores ``class_to_idx``.
    """
    path = Path(checkpoint_path)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else None
    if not isinstance(state, dict):
        return False
    weight = state.get("head.fc.weight")
    bias = state.get("head.fc.bias")
    if not torch.is_tensor(weight) or not torch.is_tensor(bias):
        return False
    if weight.ndim != 2 or weight.shape[1] != classifier.in_features:
        raise RuntimeError(
            f"Classifier weight in {path} has shape {tuple(weight.shape)}; "
            f"expected [classes, {classifier.in_features}]."
        )
    if weight.shape[0] != classifier.out_features:
        raise RuntimeError(
            f"Classifier in {path} has {weight.shape[0]} classes; "
            f"this model expects {classifier.out_features}."
        )
    index = payload.get("class_to_idx") if isinstance(payload, dict) else None
    if isinstance(index, dict):
        lookup = {str(name).casefold(): int(row) for name, row in index.items()}
        missing = [name for name in class_names if name.casefold() not in lookup]
        if missing:
            raise KeyError(f"Checkpoint class_to_idx has no row for {missing}")
        order = [lookup[name.casefold()] for name in class_names]
        weight = weight[order]
        bias = bias[order]
    with torch.no_grad():
        classifier.weight.copy_(weight)
        classifier.bias.copy_(bias)
    return True


def load_backbone_weights(backbone: nn.Module, checkpoint_path: str | Path) -> dict:
    """Load backbone weights, ignoring ``head.fc`` if the file still has one."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Could not find the TinyViT-21M checkpoint at {path}. {CHECKPOINT_HELP}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    state = backbone_state_dict(payload)
    if not state:
        raise RuntimeError(f"No backbone tensors found in {path}. {CHECKPOINT_HELP}")
    incompatible = backbone.load_state_dict(state, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError(
            "Backbone weights do not match "
            f"{getattr(backbone, 'pretrained_cfg', None) and TIMM_NAME or TIMM_NAME} "
            f"with the classifier removed. Missing keys: {missing[:12]}. "
            f"Unexpected keys: {unexpected[:12]}."
        )
    return {"loaded": len(state), "path": str(path.resolve())}
