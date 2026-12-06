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
    """Report embedding geometry for the validation split and the test split.

    Training images are not embedded. Within-split nearest-neighbour accuracy
    uses only the other images in that same split.
    """
    device = get_device(getattr(config, "device", "auto"))
    classes = [str(name) for name in config.classes]
    validation, test = heldout_frames(config)
    transform = build_transforms(config, train=False)
    model, _payload = load_finetuned_model(config, device)
    rows = []
    distance_frames = []
    panels = []
    for embedding_type in ("backbone", "projection"):
        for split_name, frame in (("val", validation), ("test", test)):
            embeddings, labels = extract_frame(model, frame, transform, device, embedding_type, config)
            geometry = embedding_geometry(embeddings, labels, classes)
            row = geometry_row("finetuned", embedding_type, geometry, classes)
            row["split"] = split_name
            row["n_images"] = int(len(labels))
            rows.append(row)
            distance_frames.append(distance_table(split_name, embedding_type, geometry["distance_matrix"], classes))
            panels.append(
                {
                    "embeddings": embeddings,
                    "labels": labels,
                    "class_names": classes,
                    "title": f"{split_name} {embedding_type}",
                }
            )
    figure_path = config.resolve(config.output_dir) / "figures" / "embedding_spaces.png"
    method = "tsne" if bool(config.evaluation.tsne) and not bool(config.evaluation.umap) else "umap"
    figure_info = save_embedding_figure(panels, figure_path, seed=int(config.seed), method=method)
    table = pd.DataFrame(rows).rename(columns={"nn_accuracy": "within_split_nn_accuracy"})
    leading = ["split", "embedding", "n_images"]
    column_order = leading + [column for column in table.columns if column not in set(leading) | {"model"}]
    notes = [
        "Only the validation and test splits are shown. Training images are not included.",
        "Within-split nearest-neighbour accuracy compares each image with the other images in that same split.",
        "Distances are cosine distances. A smaller intra-class distance means the class is tighter.",
        f"The figure uses {figure_info['method']}. Mixed has its own colour and is not assumed to form one cluster.",
    ]
    if figure_info["method"] != "umap":
        notes.append("UMAP was not used. Install umap-learn or set evaluation.umap to true when it is available.")
    distances = pd.concat(distance_frames, ignore_index=True).rename(columns={"model": "split"})
    return EmbeddingResults(table[column_order], distances, figure_info["path"], notes)


def heldout_frames(config: Config):
    """Return the real validation and test rows. Training rows are dropped."""
    manifest = load_split_manifest(config)
    if "augmented" in manifest.columns:
        is_augmented = manifest["augmented"].map(lambda value: str(value).lower() == "true")
        manifest = manifest.loc[~is_augmented].copy()
    validation = manifest[manifest["split"] == "val"].reset_index(drop=True)
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    if validation.empty or test.empty:
        raise RuntimeError("Validation and test splits must both contain real images")
    overlap = set(validation["image_path"]) & set(test["image_path"])
    if overlap:
        raise RuntimeError(f"Validation and test share {len(overlap)} images")
    return validation, test


def load_finetuned_model(config: Config, device: torch.device):
    """Load the contrastive checkpoint selected on the validation loss."""
    checkpoint = Path(config.best_checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Fine-tuned checkpoint not found at {checkpoint}. Run ContrastiveTrainer.fit() first."
        )
    return load_training_checkpoint(checkpoint, device)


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
