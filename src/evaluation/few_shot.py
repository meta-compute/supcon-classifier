"""Episodic prototypical classification from frozen embeddings."""

from __future__ import annotations

import base64
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from src.utils.config import Config


def class_prototypes(support: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Average L2-normalised support embeddings and normalise the result."""
    prototypes = {}
    for class_name, embeddings in support.items():
        vectors = embeddings.float()
        if vectors.ndim == 1:
            vectors = vectors.unsqueeze(0)
        if len(vectors) == 0:
            raise ValueError(f"No support embeddings for {class_name}")
        vectors = F.normalize(vectors, dim=-1)
        prototypes[class_name] = F.normalize(vectors.mean(dim=0), dim=0)
    return prototypes


def cosine_to_prototypes(query: torch.Tensor, prototypes: dict[str, torch.Tensor], class_names: list[str]) -> torch.Tensor:
    """Return a [queries, classes] matrix of cosine similarities."""
    query_vectors = F.normalize(query.float(), dim=-1)
    prototype_matrix = torch.stack([prototypes[name] for name in class_names], dim=0)
    return query_vectors @ prototype_matrix.T


def predict_from_similarities(
    similarities: torch.Tensor,
    class_names: list[str],
    rejection_threshold: float | None = None,
) -> list[str]:
    """Assign each row to the nearest prototype, or Unknown below the threshold."""
    best_scores, best_indices = similarities.max(dim=1)
    predictions = []
    for score, index in zip(best_scores.tolist(), best_indices.tolist()):
        if rejection_threshold is not None and score < rejection_threshold:
            predictions.append("Unknown")
        else:
            predictions.append(class_names[index])
    return predictions


def build_episode_plan(
    train_labels: np.ndarray,
    shots: list[int],
    episodes: int,
    seed: int,
    class_names: list[str],
) -> dict[int, list[dict[str, np.ndarray]]]:
    """Sample support indices. The same plan is reused for every model."""
    plan = {}
    for shot in shots:
        generator = np.random.default_rng(seed + int(shot) * 10007)
        shot_episodes = []
        for _ in range(episodes):
            support = {}
            for class_index, class_name in enumerate(class_names):
                pool = np.flatnonzero(train_labels == class_index)
                if len(pool) < shot:
                    raise ValueError(
                        f"Cannot draw {shot} support images for {class_name}; "
                        f"the training split has {len(pool)}."
                    )
                support[class_name] = generator.choice(pool, size=shot, replace=False)
            shot_episodes.append(support)
        plan[int(shot)] = shot_episodes
    return plan


def run_episode(support_embeddings, query_embeddings, query_labels, class_names: list[str]) -> dict:
    prototypes = class_prototypes(support_embeddings)
    scores = cosine_to_prototypes(query_embeddings, prototypes, class_names)
    predicted_index = scores.argmax(dim=1).cpu().numpy()
    predicted = np.asarray([class_names[int(index)] for index in predicted_index])
    truth = np.asarray([class_names[int(index)] for index in query_labels])
    accuracy = float((predicted == truth).mean())
    macro_f1 = float(f1_score(truth, predicted, labels=class_names, average="macro", zero_division=0))
    precision, recall, _f1, _support = precision_recall_fscore_support(
        truth, predicted, labels=class_names, zero_division=0
    )
    matrix = confusion_matrix(truth, predicted, labels=class_names)
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "precision": precision,
        "recall": recall,
        "confusion": matrix,
    }


class FewShotResults:
    """Comparison tables and summed confusion matrices."""

    def __init__(self, overall: pd.DataFrame, per_class: pd.DataFrame, figure_path: str, notes: list[str]):
        self.overall = overall
        self.per_class = per_class
        self.figure_path = figure_path
        self.notes = notes

    def _repr_html_(self) -> str:
        html = "".join(f"<p>{note}</p>" for note in self.notes)
        html += "<h4>Few-shot summary</h4>" + self.overall.to_html(index=False)
        html += "<h4>Per-class precision and recall</h4>" + self.per_class.to_html(index=False)
        figure = Path(self.figure_path)
        if figure.is_file():
            encoded = base64.b64encode(figure.read_bytes()).decode("ascii")
            html += f'<img alt="confusion matrices" src="data:image/png;base64,{encoded}"/>'
        return html

    def __repr__(self) -> str:
        return self.overall.to_string(index=False)


def evaluate_few_shot(config: Config, shots: list[int] | None = None, episodes: int | None = None) -> FewShotResults:
    """Run the same support episodes for the original and fine-tuned embeddings.

    Support images come from the training split. Query images are the full
    held-out test split. Test images are never used as support.
    """
    from src.data.preparation import load_split_manifest
    from src.data.transforms import build_transforms
    from src.models.tinyvit_encoder import TinyViTEncoder
    from src.training.checkpoint import load_training_checkpoint
    from src.utils.device import get_device

    shots = [int(value) for value in (shots if shots is not None else config.evaluation.shots)]
    episodes = int(config.evaluation.episodes if episodes is None else episodes)
    device = get_device(getattr(config, "device", "auto"))
    manifest = load_split_manifest(config)
    classes = [str(name) for name in config.classes]
    train = manifest[manifest["split"] == "train"].reset_index(drop=True)
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    if set(train["image_path"]) & set(test["image_path"]):
        raise RuntimeError("Training and test images overlap")
    transform = build_transforms(config, train=False)
    original = TinyViTEncoder(
        checkpoint_path=config.resolve(config.model.checkpoint_path),
        timm_name=str(config.model.timm_name),
        projection_dim=int(config.model.projection_dim),
        projection_hidden_dim=config.model.projection_hidden_dim,
    ).to(device)
    finetuned, _payload = load_training_checkpoint(config.best_checkpoint, device)
    banks = {
        "original_backbone": _bank(original, "backbone", train, test, transform, device, config),
        "finetuned_backbone": _bank(finetuned, "backbone", train, test, transform, device, config),
        "finetuned_projection": _bank(finetuned, "projection", train, test, transform, device, config),
    }
    plan = build_episode_plan(
        banks["original_backbone"]["train_labels"],
        shots,
        episodes,
        int(config.evaluation.episode_seed),
        classes,
    )
    overall_rows = []
    class_rows = []
    matrices = {}
    for embedding_name, bank in banks.items():
        for shot, shot_plan in plan.items():
            episode_metrics = [
                run_episode(
                    {name: torch.tensor(bank["train"][indices]) for name, indices in support.items()},
                    torch.tensor(bank["test"]),
                    bank["test_labels"],
                    classes,
                )
                for support in shot_plan
            ]
            accuracies = [item["accuracy"] for item in episode_metrics]
            f1_values = [item["macro_f1"] for item in episode_metrics]
            overall_rows.append(
                {
                    "embedding": embedding_name,
                    "shot": shot,
                    "episodes": episodes,
                    "accuracy_mean": float(np.mean(accuracies)),
                    "accuracy_std": float(np.std(accuracies)),
                    "macro_f1_mean": float(np.mean(f1_values)),
                    "macro_f1_std": float(np.std(f1_values)),
                }
            )
            summed = np.sum([item["confusion"] for item in episode_metrics], axis=0)
            matrices[(embedding_name, shot)] = summed
            for class_index, class_name in enumerate(classes):
                precision = [item["precision"][class_index] for item in episode_metrics]
                recall = [item["recall"][class_index] for item in episode_metrics]
                class_rows.append(
                    {
                        "embedding": embedding_name,
                        "shot": shot,
                        "class_name": class_name,
                        "precision_mean": float(np.mean(precision)),
                        "precision_std": float(np.std(precision)),
                        "recall_mean": float(np.mean(recall)),
                        "recall_std": float(np.std(recall)),
                    }
                )
    figure_path = config.resolve(config.output_dir) / "figures" / "few_shot_confusion.png"
    _save_confusion_grid(matrices, classes, shots, figure_path)
    notes = [
        "Each episode draws support images from the training split only.",
        "Every test image is a query. The same episodes are used for all three embedding spaces.",
        "Confusion matrices sum predictions over episodes.",
        "Mean and standard deviation are across episodes.",
    ]
    return FewShotResults(pd.DataFrame(overall_rows), pd.DataFrame(class_rows), str(figure_path), notes)


def _bank(model, embedding_type, train, test, transform, device, config):
    from src.evaluation.embeddings import extract_frame

    train_embeddings, train_labels = extract_frame(model, train, transform, device, embedding_type, config)
    test_embeddings, test_labels = extract_frame(model, test, transform, device, embedding_type, config)
    return {
        "train": train_embeddings,
        "train_labels": train_labels,
        "test": test_embeddings,
        "test_labels": test_labels,
    }


def _save_confusion_grid(matrices, class_names, shots, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    embedding_names = list(dict.fromkeys(name for name, _shot in matrices))
    figure, axes = plt.subplots(
        len(embedding_names),
        len(shots),
        figsize=(4 * len(shots), 3.4 * len(embedding_names)),
        squeeze=False,
    )
    labels = [name.capitalize() for name in class_names]
    for row, embedding_name in enumerate(embedding_names):
        for column, shot in enumerate(shots):
            axis = axes[row][column]
            matrix = matrices[(embedding_name, shot)]
            axis.imshow(matrix, cmap="Blues")
            axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
            axis.set_yticks(range(len(labels)), labels)
            axis.set_title(f"{embedding_name} {shot}-shot")
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    axis.text(j, i, str(int(matrix[i, j])), ha="center", va="center", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
