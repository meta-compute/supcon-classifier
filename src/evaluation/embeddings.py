"""Extract backbone and projection embeddings for the held-out test set."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import FractureDataset
from src.data.preparation import load_split_manifest
from src.data.transforms import build_transforms
from src.evaluation.metrics import distance_table, embedding_geometry, geometry_row
from src.evaluation.visualization import save_embedding_figure
from src.models.tinyvit_encoder import TinyViTEncoder
from src.training.checkpoint import load_training_checkpoint
from src.utils.config import Config
from src.utils.device import get_device


class EmbeddingResults:
    """Metric tables and the embedding figure for notebook display."""

    def __init__(self, metrics: pd.DataFrame, distances: pd.DataFrame, figure_path: str, notes: list[str]):
        self.metrics = metrics
        self.distances = distances
        self.figure_path = figure_path
        self.notes = notes

    def _repr_html_(self) -> str:
        html = "".join(f"<p>{note}</p>" for note in self.notes)
        html += "<h4>Embedding metrics</h4>" + self.metrics.to_html(index=False)
        html += "<h4>Class distances</h4>" + self.distances.to_html(index=False)
        figure = Path(self.figure_path)
        if figure.is_file():
            encoded = base64.b64encode(figure.read_bytes()).decode("ascii")
            html += f'<img alt="embedding projection" src="data:image/png;base64,{encoded}"/>'
        return html

    def __repr__(self) -> str:
        return self.metrics.to_string(index=False)


def evaluate_embeddings(config: Config) -> EmbeddingResults:
    """Compare the original TinyViT with the contrastively fine-tuned model.

    Both models are scored on the same test split. Nearest-neighbour accuracy
    uses the training split as the gallery and the test split as the queries.
    The original checkpoint has no contrastive projection head, so only its
    backbone embedding is reported.
    """
    device = get_device(getattr(config, "device", "auto"))
    manifest = load_split_manifest(config)
    classes = [str(name) for name in config.classes]
    train = manifest[manifest["split"] == "train"].reset_index(drop=True)
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    if test.empty:
        raise RuntimeError("The test split is empty")
    transform = build_transforms(config, train=False)
    pretrained_path = config.resolve(config.model.checkpoint_path)
    finetuned_path = Path(config.best_checkpoint)
    if not finetuned_path.is_file():
        raise FileNotFoundError(
            f"Fine-tuned checkpoint not found at {finetuned_path}. Run ContrastiveTrainer.fit() first."
        )

    original = TinyViTEncoder(
        checkpoint_path=pretrained_path,
        timm_name=str(config.model.timm_name),
        projection_dim=int(config.model.projection_dim),
        projection_hidden_dim=config.model.projection_hidden_dim,
    ).to(device)
    finetuned, _payload = load_training_checkpoint(finetuned_path, device)
    spaces = {
        "original_backbone": _collect(original, "backbone", train, test, transform, device, config),
        "finetuned_backbone": _collect(finetuned, "backbone", train, test, transform, device, config),
        "finetuned_projection": _collect(finetuned, "projection", train, test, transform, device, config),
    }
    rows = []
    distance_frames = []
    panels = []
    for name, bundle in spaces.items():
        geometry = embedding_geometry(
            bundle["test"],
            bundle["test_labels"],
            classes,
            gallery=bundle["train"],
            gallery_labels=bundle["train_labels"],
        )
        model_name, embedding_name = name.split("_", 1)
        rows.append(geometry_row(model_name, embedding_name, geometry, classes))
        distance_frames.append(distance_table(model_name, embedding_name, geometry["distance_matrix"], classes))
        panels.append(
            {
                "embeddings": bundle["test"],
                "labels": bundle["test_labels"],
                "class_names": classes,
                "title": name.replace("_", " "),
            }
        )
    figure_path = config.resolve(config.output_dir) / "figures" / "embedding_spaces.png"
    method = "tsne" if bool(config.evaluation.tsne) and not bool(config.evaluation.umap) else "umap"
    figure_info = save_embedding_figure(panels, figure_path, seed=int(config.seed), method=method)
    notes = [
        "Nearest-neighbour accuracy uses training embeddings as the gallery and test embeddings as queries.",
        "The pretrained checkpoint has a classification head, not a contrastive projection. "
        "Its row uses backbone features only.",
        f"The figure uses {figure_info['method']}. "
        "Mixed is plotted with its own colour and is not assumed to be compact.",
        "Distances are cosine distances on L2-normalised embeddings.",
    ]
    if figure_info["method"] != "umap":
        notes.append("UMAP was not used. Install umap-learn or set evaluation.umap to true when it is available.")
    return EmbeddingResults(pd.DataFrame(rows), pd.concat(distance_frames, ignore_index=True), figure_info["path"], notes)


def _collect(model, embedding_type, train, test, transform, device, config):
    train_embeddings, train_labels = extract_frame(model, train, transform, device, embedding_type, config)
    test_embeddings, test_labels = extract_frame(model, test, transform, device, embedding_type, config)
    return {
        "train": train_embeddings,
        "train_labels": train_labels,
        "test": test_embeddings,
        "test_labels": test_labels,
    }


@torch.no_grad()
def extract_frame(model, frame, transform, device, embedding_type: str, config: Config):
    dataset = FractureDataset(frame, transform, two_views=False)
    loader = DataLoader(
        dataset,
        batch_size=int(config.evaluation.batch_size),
        shuffle=False,
        num_workers=int(config.training.num_workers),
    )
    model.eval()
    features = []
    labels = []
    for images, batch_labels, _paths in loader:
        embedded = model.embed(images.to(device), embedding_type=embedding_type)
        features.append(embedded.detach().cpu().numpy())
        labels.append(batch_labels.numpy())
    return np.concatenate(features), np.concatenate(labels)
