"""Nearest-reference image search using a CE + Triplet projection checkpoint."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from src.data.transforms import build_transforms
from src.inference.predictor import _match_training_field
from src.training.checkpoint import load_training_checkpoint
from src.utils.device import get_device

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@torch.no_grad()
def retrieve_images(query_image, reference_dir, checkpoint, config, top_k=5):
    """Return paths, cosine similarities and predicted labels for nearest refs."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    query_path = Path(query_image).resolve()
    references = sorted(path.resolve() for path in Path(reference_dir).rglob("*")
                        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    references = [path for path in references if path != query_path]
    if not references:
        raise ValueError(f"No reference images found in {reference_dir}")
    device = get_device(getattr(config, "device", "auto"))
    model, payload = load_training_checkpoint(checkpoint, device)
    if payload.get("training_method") != "ce_triplet":
        raise ValueError("The checkpoint must be from the CE + Triplet experiment")
    transform = build_transforms(config, train=False)
    field_size = int(getattr(getattr(config, "inference", None), "field_size", 500))
    paths = [query_path, *references]
    tensors = []
    for path in paths:
        with Image.open(path) as image:
            matched = _match_training_field(image.convert("RGB"), field_size)
            tensors.append(transform(matched))
    vectors, predictions = [], []
    for start in range(0, len(tensors), int(config.evaluation.batch_size)):
        batch = torch.stack(tensors[start:start + int(config.evaluation.batch_size)]).to(device)
        backbone, projected = model.extract(batch)
        vectors.append(F.normalize(projected.float(), dim=-1))
        predictions.extend(model.classifier(backbone).argmax(dim=-1).cpu().tolist())
    vectors = torch.cat(vectors)
    scores = vectors[1:] @ vectors[0]
    ordered = torch.argsort(scores, descending=True)[:min(top_k, len(references))]
    class_names = payload.get("class_names", model.class_names)
    return [
        {"path": str(references[int(index)]), "cosine_similarity": float(scores[index]),
         "predicted_class": class_names[predictions[int(index) + 1]]}
        for index in ordered
    ]
