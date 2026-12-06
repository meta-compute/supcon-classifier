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
    """Validation and test classification tables."""

    def __init__(self, overall: pd.DataFrame, per_class: pd.DataFrame, figure_path: str, notes: list[str]):
        self.overall = overall
        self.per_class = per_class
        self.figure_path = figure_path
        self.notes = notes

    def _repr_html_(self) -> str:
        html = "".join(f"<p>{note}</p>" for note in self.notes)
        html += "<h4>Validation and test accuracy</h4>" + self.overall.to_html(index=False)
        html += "<h4>Per-class precision and recall</h4>" + self.per_class.to_html(index=False)
        figure = Path(self.figure_path)
        if figure.is_file():
            encoded = base64.b64encode(figure.read_bytes()).decode("ascii")
            html += f'<img alt="confusion matrices" src="data:image/png;base64,{encoded}"/>'
        return html

    def __repr__(self) -> str:
        return self.overall.to_string(index=False)


def loo_prototype_predictions(
    embeddings: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
) -> np.ndarray:
    """Predict each image from prototypes of the other images in the same split."""
    features = np.asarray(embeddings, dtype=np.float32)
    label_ids = np.asarray(labels)
    predictions = []
    for index in range(len(features)):
        mask = np.ones(len(features), dtype=bool)
        mask[index] = False
        prototypes = prototypes_from_labeled(features[mask], label_ids[mask], class_names)
        predictions.append(predict_from_prototypes(features[index : index + 1], prototypes, class_names)[0])
    return np.asarray(predictions)


def prototypes_from_labeled(
    embeddings: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
) -> dict[str, torch.Tensor]:
    """Average the embeddings of each class. The query image must not be included."""
    features = np.asarray(embeddings, dtype=np.float32)
    label_ids = np.asarray(labels)
    support = {}
    for class_index, class_name in enumerate(class_names):
        members = features[label_ids == class_index]
        if len(members) == 0:
            raise ValueError(f"No {class_name} images are available to build a prototype")
        support[class_name] = torch.tensor(members)
    return class_prototypes(support)


def predict_from_prototypes(
    embeddings: np.ndarray,
    prototypes: dict[str, torch.Tensor],
    class_names: list[str],
) -> np.ndarray:
    scores = cosine_to_prototypes(torch.tensor(np.asarray(embeddings, dtype=np.float32)), prototypes, class_names)
    return np.asarray([class_names[int(index)] for index in scores.argmax(dim=1).tolist()])


def score_predictions(labels: np.ndarray, predicted: np.ndarray, class_names: list[str]) -> dict:
    truth = np.asarray([class_names[int(index)] for index in np.asarray(labels)])
    precision, recall, _f1, support = precision_recall_fscore_support(
        truth, predicted, labels=class_names, zero_division=0
    )
    return {
        "accuracy": float((predicted == truth).mean()),
        "macro_f1": float(f1_score(truth, predicted, labels=class_names, average="macro", zero_division=0)),
        "precision": precision,
        "recall": recall,
        "support": support,
        "confusion": confusion_matrix(truth, predicted, labels=class_names),
    }


def evaluate_few_shot(config: Config, shots: list[int] | None = None, episodes: int | None = None) -> FewShotResults:
    """Classify the validation and test images. The training split is not used.

    ``shots`` and ``episodes`` are accepted so an older notebook cell still
    runs, but they are not used. The result is one validation score and one
    test score, not a sweep over the training set.
    """
    del shots, episodes
    return evaluate_heldout(config)


def evaluate_heldout(config: Config) -> FewShotResults:
    """Score validation by leave-one-out and test against validation prototypes.

    There is no classification head. A class prototype is the average embedding
    of that class in the validation split. Training images are not read.
    """
    from src.evaluation.embeddings import extract_frame, heldout_frames, load_finetuned_model
    from src.data.transforms import build_transforms
    from src.utils.device import get_device

    device = get_device(getattr(config, "device", "auto"))
    classes = [str(name) for name in config.classes]
    validation, test = heldout_frames(config)
    transform = build_transforms(config, train=False)
    model, _payload = load_finetuned_model(config, device)
    overall_rows = []
    class_rows = []
    matrices = {}
    for embedding_type in ("backbone", "projection"):
        val_embeddings, val_labels = extract_frame(model, validation, transform, device, embedding_type, config)
        test_embeddings, test_labels = extract_frame(model, test, transform, device, embedding_type, config)
        val_predicted = loo_prototype_predictions(val_embeddings, val_labels, classes)
        test_prototypes = prototypes_from_labeled(val_embeddings, val_labels, classes)
        test_predicted = predict_from_prototypes(test_embeddings, test_prototypes, classes)
        for split_name, labels, predicted in (
            ("val", val_labels, val_predicted),
            ("test", test_labels, test_predicted),
        ):
            scores = score_predictions(labels, predicted, classes)
            overall_rows.append(
                {
                    "split": split_name,
                    "embedding": embedding_type,
                    "n_images": int(len(labels)),
                    "accuracy": scores["accuracy"],
                    "macro_f1": scores["macro_f1"],
                }
            )
            matrices[(embedding_type, split_name)] = scores["confusion"]
            for class_index, class_name in enumerate(classes):
                class_rows.append(
                    {
                        "split": split_name,
                        "embedding": embedding_type,
                        "class_name": class_name,
                        "precision": float(scores["precision"][class_index]),
                        "recall": float(scores["recall"][class_index]),
                        "n_images": int(scores["support"][class_index]),
                    }
                )
    figure_path = config.resolve(config.output_dir) / "figures" / "heldout_confusion.png"
    _save_split_confusion(matrices, classes, figure_path)
    notes = [
        "Training images are not included.",
        "Validation accuracy is leave-one-out: each validation image is compared with prototypes built from the other validation images.",
        "Test accuracy compares every test image with prototypes built from all validation images.",
        "Accuracy is the fraction of images assigned to the correct class. It is not a probability.",
    ]
    return FewShotResults(pd.DataFrame(overall_rows), pd.DataFrame(class_rows), str(figure_path), notes)


def _save_split_confusion(matrices, class_names, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    embedding_names = list(dict.fromkeys(name for name, _split in matrices))
    splits = ("val", "test")
    figure, axes = plt.subplots(len(embedding_names), len(splits), figsize=(8, 3.4 * len(embedding_names)), squeeze=False)
    labels = [name.capitalize() for name in class_names]
    for row, embedding_name in enumerate(embedding_names):
        for column, split_name in enumerate(splits):
            axis = axes[row][column]
            matrix = matrices[(embedding_name, split_name)]
            axis.imshow(matrix, cmap="Blues")
            axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
            axis.set_yticks(range(len(labels)), labels)
            axis.set_title(f"{split_name} {embedding_name}")
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    axis.text(j, i, str(int(matrix[i, j])), ha="center", va="center", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
